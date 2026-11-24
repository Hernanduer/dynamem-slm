"""Unit tests for v6/arch upgrades:
  1. --lane-k (xHC sparse-update multi-lane residuals + lanes widening with warm carry_partial).
  2. --pass-attn (Pass-AttnRes right-aligned ring depth attention over [x_pre, last 5 passes]).
Checks param counts, exact 0.0 identity warm-start, sparsity & straight-through router grads,
ring slot-0 retention past max_loops, fp64 parity across ALL paths (dense == thin == split == rows
== rows_tail == beyond == step == prefill+step < 1e-10), and end-to-end CLI warm-start + save/load.
"""
from dataclasses import replace

import pytest
import torch

import train
from slm.model import Config, SLM, load
from slm.tasks import SLOTS, STEPS
from slm.tok import ASST, EOT, PAD, USER, Vocab


def _tiny_cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, head=8, mlp=64, loop_mlp=64, coda_mlp=64,
        n_pre=2, n_loop=2, coda=1, max_loops=3, cap=10, chunk=8,
        dk=16, dv=16, expand=32, active=4, slots=2, feed=True, point=8,
        ahead=True, nowhere=True, no_m=True, small_emb=True, in_proj=True,
        words=32, dw=16, id_dim=8, qk_norm=True, fed_once=True, mem_gate=True,
        near=True, relu2=True, anchor=True, lanes=4,
        halt_best=True, halt_delta=True, step_gate=8, step_gate_dx=True,
        attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
        explore_mode="p2", calm_focus=True, rand_is=8.0, gate_drop=0.5,
        point_mid=True,
    )
    base.update(kw)
    return Config(**base)


def _rand_nonzero(m, seed=31):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if (any(name.startswith(k) for k in ("anchor", "mhc_in", "mhc_gate", "halt_delta", "halt_mag",
                                                 "step_up", "step_dx", "fed", "aimed", "ares_"))
                    or ".agate." in name or name.endswith((".v_lam", ".canon"))):
                p.normal_(0, 0.25, generator=g)


def test_v6_param_counts_and_exact_identity_warmstart():
    v5_base = Config(
        **train.BASE, **train.TABLE, small_emb=True, expand=4096, words=16384, in_proj=True,
        head=32, kv_heads=2, mlp=384, max_loops=STEPS + 1, cap=100, slots=SLOTS,
        feed=True, point=32, ahead=True, nowhere=True, anchor=True, lanes=4,
        halt_best=True, halt_delta=True, step_gate=16, step_gate_dx=True,
        attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
        calm_focus=True, rand_is=8.0, gate_drop=0.5, point_mid=True,
    )
    m_v5 = SLM(v5_base)
    assert m_v5.n_params() == 1_420_696

    # xHC lanes=8, lane_k=3: +10,800 over lanes=4, 0 extra for lane_k
    m_l8 = SLM(replace(v5_base, lanes=8, lane_k=0))
    m_xhc = SLM(replace(v5_base, lanes=8, lane_k=3))
    assert m_l8.n_params() == m_xhc.n_params() == 1_420_696 + 10_800 == 1_431_496

    # Pass-AttnRes R=32: +2*192*32 + 192 = +12,480
    m_ares = SLM(replace(v5_base, pass_attn=32))
    assert m_ares.n_params() == 1_420_696 + 12_480 == 1_433_176

    # 2x MLPs + xHC + Pass-AttnRes exact count
    m_2x = SLM(replace(v5_base, mlp=768, loop_mlp=1024, coda_mlp=768))
    assert m_2x.n_params() == 2_256_280
    m_2x_v6 = SLM(replace(v5_base, mlp=768, loop_mlp=1024, coda_mlp=768, lanes=8, lane_k=3, pass_attn=32))
    assert m_2x_v6.n_params() == 2_256_280 + 10_800 + 12_480 == 2_279_560

    # Exact 0.0 identity warm-start from v5 -> Pass-AttnRes
    torch.manual_seed(0)
    c0 = _tiny_cfg(pass_attn=0)
    a = SLM(c0).double().eval()
    _rand_nonzero(a, seed=5)
    b = SLM(replace(c0, pass_attn=8)).double().eval()
    st_a = a.state_dict()
    b.load_state_dict({k: st_a[k] if k in st_a else v for k, v in b.state_dict().items()})
    idx = torch.tensor([[USER, 20, 21, 22, 23, 24, ASST, 25, 26, EOT, PAD, PAD, PAD, PAD, PAD, PAD]])
    la, ia = a(idx, thr=0.5)
    lb, ib = b(idx, thr=0.5)
    assert (la - lb).abs().max().item() == 0.0
    assert ia["passes"].item() == ib["passes"].item()


def test_xhc_sparse_write_and_straight_through_router_grads():
    """Verify xHC (lanes=8, lane_k=3) writes strictly <= 3 of 7 lanes in forward AND sends
    non-zero straight-through routing gradients into ALL 7 lanes' gate logits."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(lanes=8, lane_k=3)
    m = SLM(cfg).double()
    _rand_nonzero(m, seed=19)
    N, d = 12, cfg.d
    h = torch.randn(N, d, dtype=torch.double)
    delta = torch.randn(N, d, dtype=torch.double)

    s0 = m._mhc_first_2d(h, delta)  # (N, 7, d)
    active_lanes = (s0.abs().max(-1).values > 0).sum(-1)
    assert (active_lanes == 3).all(), active_lanes

    # Backward through _mhc_write_2d must produce non-zero gradients for all S=7 g_w bias entries
    s1 = m._mhc_write_2d(h, delta, s0)
    (s1 * torch.randn_like(s1)).sum().backward()
    S = cfg.lanes - 1
    gw_bias_grad = m.mhc_gate.bias.grad[S:2 * S]
    assert torch.isfinite(gw_bias_grad).all()
    assert (gw_bias_grad.abs() > 0).all(), gw_bias_grad


def test_pass_attn_ring_retains_x_pre_and_grads():
    """Verify right-aligned cached ring keeps norm(x_pre) in slot 0 even after 10 passes and ares_out wakes on step 1."""
    torch.manual_seed(21)
    cfg = _tiny_cfg(pass_attn=8)
    m = SLM(cfg).double()
    x_pre = torch.randn(2, cfg.d, dtype=torch.double)
    hs = [m.norm(torch.randn(2, cfg.d, dtype=torch.double)) for _ in range(10)]
    h_pre = m.norm(x_pre)
    ph = m._phist_init(x_pre, hs[0])
    assert ph.shape == (2, m.PASS_HIST, cfg.d + cfg.pass_attn)
    for r in range(1, 10):
        hm = m._phist_mask(r, x_pre.device)
        expected_valid = min(r + 1, m.PASS_HIST)
        assert int(hm.sum().item()) == expected_valid
        assert hm[0].item() is True
        assert torch.equal(ph[:, 0, :cfg.d], h_pre)
        assert torch.equal(ph[:, -1, :cfg.d], hs[r - 1])
        ph = m._phist_push(ph, hs[r])
    # After pushing h_9: slot 0 == h_pre, slots 1..H-1 == last H-1 states
    assert torch.equal(ph[:, 0, :cfg.d], h_pre)
    tail = m.PASS_HIST - 1
    for j in range(tail):
        assert torch.equal(ph[:, 1 + j, :cfg.d], hs[10 - tail + j])

    # Step-1 grad wakes ares_out even from exact 0.0 init!
    m.zero_grad(set_to_none=True)
    out = m._ares_read_2d(torch.randn(2, cfg.d, dtype=torch.double), ph, m._phist_mask(9, x_pre.device))
    assert out.abs().max().item() == 0.0
    (out * torch.randn_like(out)).sum().backward()
    assert m.ares_out.grad is not None and m.ares_out.grad.abs().max().item() > 0


@pytest.mark.parametrize("lanes,lane_k,pass_attn", [
    (8, 3, 0),
    (4, 0, 8),
    (1, 0, 8),
    (8, 3, 8),
])
def test_v6_all_paths_and_step_prefill_exact_fp64(lanes, lane_k, pass_attn):
    """Exact fp64 parity (< 1e-10) across dense, _rows_pass, step, prefill+step, and training
    dense == thin == split == rows == story _rows_tail + beyond() for every v6 combination."""
    torch.manual_seed(41)
    cfg = _tiny_cfg(lanes=lanes, lane_k=lane_k, pass_attn=pass_attn)
    m = SLM(cfg).double()
    m.mem.fast_crowd = m.mem.fast_near = True
    _rand_nonzero(m, seed=53)
    with torch.no_grad():
        m.says.bias.fill_(1.5)
        m.halt.bias.fill_(-1.0)
    m.eval()

    idx = torch.tensor([
        [USER, 20, 21, 22, 23, 24, ASST, 25, 26, EOT, USER, 27, 28, 29, ASST, 30, 31, EOT, USER, 20, 22, ASST, 23, EOT],
        [USER, 29, 30, 31, 32, ASST, 33, 34, EOT, USER, 21, 22, 23, 24, ASST, 25, 26, 27, EOT, USER, 28, ASST, 29, EOT],
    ])
    m.alone = m.alone_fed = 0.0
    m.thin_fed = m.split = False
    ref_logits, ref_info = m(idx, thr=0.6)

    # _rows_pass
    m.alone = 1.0
    rows_logits, rows_info = m(idx, thr=0.6)
    assert (ref_logits - rows_logits).abs().max().item() < 1e-10
    assert ref_info["passes"].item() == rows_info["passes"].item()

    # step()
    m.alone = 0.0
    st = m.init_state(2, idx.device)
    step_logits = torch.stack([m.step(idx[:, t], st, thr=0.6) for t in range(idx.shape[1])], 1)
    assert (ref_logits - step_logits).abs().max().item() < 1e-10
    assert ref_info["passes"].item() == st["passes"].item()

    # prefill() + step()
    st2 = m.init_state(2, idx.device)
    pref_out, t = [], 0
    while t < idx.shape[1]:
        n = m.prefill(idx[:, t:], st2)
        if n:
            t += n
            pref_out.extend([None] * n)
        else:
            pref_out.append(m.step(idx[:, t], st2, thr=0.6))
            t += 1
    for t, lg in enumerate(pref_out):
        if lg is not None:
            assert (ref_logits[:, t] - lg).abs().max().item() < 1e-10

    # Training dense == thin == split == rows (with beyond() chains reaching pass 7 > PASS_HIST!)
    m.train()
    w = torch.ones_like(idx, dtype=torch.double)
    think = torch.zeros_like(idx, dtype=torch.bool)
    think[:, [6, 7, 8, 14, 15, 16]] = True
    thoughts = torch.full((2, 7, 2, 24), -1, dtype=torch.long)
    thoughts[0, :7, 0, 7] = torch.tensor([20, 21, 22, 23, 24, 25, 26])
    thoughts[1, :5, 0, 15] = torch.tensor([21, 22, 23, 24, 25])
    points = torch.full((2, 7, 2, 24), -1, dtype=torch.long)
    points[0, 0, :, 7] = torch.tensor([1, 5])
    points[0, 4, :, 7] = torch.tensor([2, 4])
    points[1, 0, :, 15] = torch.tensor([10, 13])

    def run_loss(thin=False, split=False, alone_fed=0.0):
        m.thin_fed, m.thin_once, m.thin_mlp = thin, thin, thin
        m.split, m.alone_fed, m.alone = split, alone_fed, 0.0
        torch.manual_seed(99)
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx, w, think, p_seq=0.5, p_think=0.5, thoughts=thoughts, points=points)
        loss.backward()
        if pass_attn:
            for nm in ("ares_q.weight", "ares_k.weight", "ares_out"):
                g = dict(m.named_parameters())[nm].grad
                assert g is not None and torch.isfinite(g).all() and g.abs().max().item() > 0, nm
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    l_dense, g_dense = run_loss(thin=False, split=False)
    for tag, kw in (("thin", dict(thin=True)), ("split", dict(split=True)), ("rows", dict(alone_fed=1.0))):
        lv, gv = run_loss(**kw)
        assert abs(l_dense - lv) < 1e-10, f"{tag} loss diff {abs(l_dense - lv)}"
        md = max((g_dense[k] - gv[k]).abs().max().item() for k in g_dense)
        assert md < 1e-10, f"{tag} max grad diff {md}"

    # Story rest=True batch: verify dense == _rows_tail parity
    calm = torch.ones_like(idx, dtype=torch.bool)
    def run_story(alone_val):
        m.alone, m.alone_fed, m.thin_fed, m.split = alone_val, 0.0, False, False
        torch.manual_seed(123)
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, calm_cost=0.05)
        loss.backward()
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    ls_d, gs_d = run_story(0.0)
    ls_r, gs_r = run_story(1.0)
    assert abs(ls_d - ls_r) < 1e-10, f"story _rows_tail loss diff {abs(ls_d - ls_r)}"
    md_s = max((gs_d[k] - gs_r[k]).abs().max().item() for k in gs_d)
    assert md_s < 1e-10, f"story _rows_tail grad diff {md_s}"


def test_v6_cli_warmstart_carry_partial_and_lane_widening(tmp_path, monkeypatch):
    """End-to-end CLI warm-start from v5 (lanes=4, pass_attn=0) into v6 (lanes=8, lane_k=3, pass_attn=16)
    with warm carry_partial on all existing Muon + AdamW weights and clean save/load round-trip."""
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)

    base_args = [
        "--steps", "4", "--second-at", "2", "--fall", "2", "--eval-every", "4",
        "--batch-tokens", "512", "--lens", "256", "--workers", "1", "--stories", "", "--words", "",
        "--no-compile", "--seed", "0",
        "--anchor", "--halt-best", "--halt-delta", "--step-gate", "16", "--step-gate-dx", "--point-mid",
    ]
    out_v5 = tmp_path / "v5"
    train.main(["--out", str(out_v5), "--stop-at", "2", "--lanes", "4"] + base_args)
    m_v5 = load(str(out_v5 / "model.pt"), "cpu")
    assert m_v5.c.lanes == 4 and m_v5.c.lane_k == 0 and m_v5.c.pass_attn == 0

    out_v6 = tmp_path / "v6"
    train.main(["--out", str(out_v6), "--resume", str(out_v5 / "model.pt"), "--start-step", "2",
                "--lanes", "8", "--lane-k", "3", "--pass-attn", "16"] + base_args)
    m_v6 = load(str(out_v6 / "model.pt"), "cpu")
    assert m_v6.c.lanes == 8 and m_v6.c.lane_k == 3 and m_v6.c.pass_attn == 16
    assert m_v6.mhc_in.shape == (7, m_v6.c.d)
    assert m_v6.ares_q.weight.shape == (16, m_v6.c.d)
    assert m_v6.ares_out.shape == (m_v6.c.d,)
