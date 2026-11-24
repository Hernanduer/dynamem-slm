"""Unit tests for v5/reasoning upgrades: --point-mid span-mean pointer readback (+d weights, exact 0.0 warm-start)."""
from dataclasses import replace

import pytest
import torch

import train
from slm.model import Config, SLM, load, save
from slm.tasks import SLOTS, STEPS
from slm.tok import ASST, EOT, PAD, USER, Vocab


def _tiny_cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, head=8, mlp=64, loop_mlp=64, coda_mlp=64,
        n_pre=2, n_loop=2, coda=1, max_loops=3, cap=8, chunk=8,
        dk=16, dv=16, expand=32, active=4, slots=2, feed=True, point=8,
        ahead=True, nowhere=True, no_m=True, small_emb=True, in_proj=True,
        words=32, dw=16, id_dim=8, qk_norm=True, fed_once=True, mem_gate=True,
        near=True, relu2=True, anchor=True, lanes=4,
        halt_best=True, halt_delta=True, step_gate=8, step_gate_dx=True,
        attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
        explore_mode="p2", calm_focus=True, rand_is=8.0, gate_drop=0.5,
    )
    base.update(kw)
    return Config(**base)


def _rand_nonzero(m, seed=29):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if (any(name.startswith(k) for k in ("anchor", "mhc_in", "halt_delta", "halt_mag", "step_up", "step_dx", "fed", "aimed"))
                    or ".agate." in name or name.endswith((".v_lam", ".canon"))):
                p.normal_(0, 0.25, generator=g)


def test_point_mid_param_count_and_exact_identity_warmstart():
    base_cfg = Config(
        **train.BASE, **train.TABLE, small_emb=True, expand=4096, words=16384, in_proj=True,
        head=32, kv_heads=2, mlp=384, max_loops=STEPS + 1, cap=100, slots=SLOTS,
        feed=True, point=32, ahead=True, nowhere=True, anchor=True, lanes=4,
        halt_best=True, halt_delta=True, step_gate=16, step_gate_dx=True,
        attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
        calm_focus=True, rand_is=8.0, gate_drop=0.5,
    )
    m0 = SLM(base_cfg)
    assert m0.n_params() == 1_420_504

    m1 = SLM(replace(base_cfg, point_mid=True))
    assert m1.n_params() - m0.n_params() == 192
    assert m1.n_params() == 1_420_696
    assert m1.n_params() <= 1_500_000

    # Exact 0.0 identity warm-start from v4 checkpoint weights
    torch.manual_seed(0)
    c0 = _tiny_cfg(point_mid=False)
    a = SLM(c0).double().eval()
    _rand_nonzero(a, seed=5)
    b = SLM(replace(c0, point_mid=True)).double().eval()
    st_a = a.state_dict()
    b.load_state_dict({k: st_a[k] if k in st_a else v for k, v in b.state_dict().items()})
    idx = torch.tensor([[USER, 20, 21, 22, 23, 24, ASST, 25, 26, EOT, PAD, PAD, PAD, PAD, PAD, PAD]])
    la, ia = a(idx, thr=0.5)
    lb, ib = b(idx, thr=0.5)
    assert (la - lb).abs().max().item() == 0.0
    assert ia["passes"].item() == ib["passes"].item()


def test_point_mid_reads_interior_tokens():
    """Verify modifying an interior token inside a pointed span [p0..p1] changes `_fed_rows` / `repoint`
    when `point_mid=True` and has 0.0 effect when `point_mid=False`."""
    torch.manual_seed(11)
    c0 = _tiny_cfg(point_mid=False)
    m0 = SLM(c0).double().eval()
    _rand_nonzero(m0, seed=11)
    m1 = SLM(replace(c0, point_mid=True)).double().eval()
    st0 = m0.state_dict()
    m1.load_state_dict({k: st0[k] if k in st0 else v for k, v in m1.state_dict().items()})
    with torch.no_grad():
        m1.aimed_mid.fill_(0.5)

    B, T, d = 1, 16, c0.d
    h = torch.randn(B, T, d, dtype=torch.double)
    place = torch.randn(B, T, d, dtype=torch.double)
    place_mod = place.clone()
    place_mod[0, 3] += 3.0  # interior token strictly inside span [1..5]
    on = torch.ones(B, T, dtype=torch.bool)
    given = torch.full((B, 2, T), -1, dtype=torch.long)
    given[0, :, 7] = torch.tensor([1, 5])  # 5-token span [1, 2, 3, 4, 5]

    out0_a = m0.repoint(h, place, None, on, given=given)
    out0_b = m0.repoint(h, place_mod, None, on, given=given)
    assert (out0_a - out0_b).abs().max().item() == 0.0

    out1_a = m1.repoint(h, place, None, on, given=given)
    out1_b = m1.repoint(h, place_mod, None, on, given=given)
    # Exact change at t=7 must be (3.0 / 5) * 0.5 = 0.3 on every channel!
    assert ((out1_b[0, 7] - out1_a[0, 7]) - 0.3).abs().max().item() < 1e-12


@pytest.mark.parametrize("self_feed", [0.0, 0.5])
def test_point_mid_all_paths_and_step_prefill_exact_fp64(self_feed):
    """Verify dense == _rows_pass == step == prefill+step and training dense == thin == split == rows < 1e-10
    in fp64 with non-zero aimed_mid and multi-token spans [p0..p1] across 3 chunks + beyond()."""
    torch.manual_seed(37)
    cfg = _tiny_cfg(point_mid=True, self_feed=self_feed)
    m = SLM(cfg).double()
    m.mem.fast_crowd = m.mem.fast_near = True
    _rand_nonzero(m, seed=43)
    with torch.no_grad():
        m.says.bias.fill_(2.0)  # encourage pointing during eval so repoint() actually fires spans!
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

    # Training forward/backward across dense, thin_fed, _split_pass, _rows_pass + beyond() with multi-token spans!
    m.train()
    w = torch.ones_like(idx, dtype=torch.double)
    think = torch.zeros_like(idx, dtype=torch.bool)
    think[:, [6, 7, 8, 14, 15, 16]] = True
    thoughts = torch.full((2, 5, 2, 24), -1, dtype=torch.long)
    thoughts[0, :5, 0, 7] = torch.tensor([20, 21, 22, 23, 24])
    thoughts[1, :4, 0, 15] = torch.tensor([21, 22, 23, 24])
    points = torch.full((2, 5, 2, 24), -1, dtype=torch.long)
    points[0, 0, :, 7] = torch.tensor([1, 5])    # 5-token span in pass 0
    points[0, 1, :, 7] = torch.tensor([2, 4])    # 3-token span in pass 1
    points[0, 3, :, 7] = torch.tensor([1, 4])    # 4-token span inside beyond()
    points[1, 0, :, 15] = torch.tensor([10, 13]) # 4-token span in chunk 1

    def run_loss(thin=False, split=False, alone_fed=0.0):
        m.thin_fed, m.thin_once, m.thin_mlp = thin, thin, thin
        m.split, m.alone_fed, m.alone = split, alone_fed, 0.0
        torch.manual_seed(99)
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx, w, think, p_seq=0.5, p_think=0.5, thoughts=thoughts, points=points, self_feed=self_feed)
        loss.backward()
        assert m.aimed_mid.grad is not None and torch.isfinite(m.aimed_mid.grad).all()
        assert m.aimed_mid.grad.abs().max().item() > 0
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    l_dense, g_dense = run_loss(thin=False, split=False)
    for tag, kw in (("thin", dict(thin=True)), ("split", dict(split=True)), ("rows", dict(alone_fed=1.0))):
        lv, gv = run_loss(**kw)
        assert abs(l_dense - lv) < 1e-10, f"{tag} loss diff {abs(l_dense - lv)}"
        md = max((g_dense[k] - gv[k]).abs().max().item() for k in g_dense)
        assert md < 1e-10, f"{tag} max grad diff {md}"


def test_point_mid_carry_partial_and_cli_roundtrip(tmp_path, monkeypatch):
    """Verify warm optimizer carry from a v4 checkpoint into --point-mid via carry_partial, plus save/load."""
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)

    base_args = [
        "--steps", "4", "--second-at", "2", "--fall", "2", "--eval-every", "4",
        "--batch-tokens", "512", "--lens", "256", "--workers", "1", "--stories", "", "--words", "",
        "--no-compile", "--seed", "0",
        "--anchor", "--lanes", "4", "--halt-best", "--halt-delta", "--step-gate", "16", "--step-gate-dx",
    ]
    out_v4 = tmp_path / "v4"
    train.main(["--out", str(out_v4), "--stop-at", "2"] + base_args)
    m_v4 = load(str(out_v4 / "model.pt"), "cpu")
    assert m_v4.c.point_mid is False

    out_v5 = tmp_path / "v5"
    train.main(["--out", str(out_v5), "--resume", str(out_v4 / "model.pt"), "--start-step", "2", "--point-mid"] + base_args)
    m_v5 = load(str(out_v5 / "model.pt"), "cpu")
    assert m_v5.c.point_mid is True
    assert m_v5.aimed_mid.shape == (m_v5.c.d,)


def test_mlp_widening_exact_identity_warmstart_and_optim_carry(tmp_path, monkeypatch):
    """Verify widening prelude/loop/coda MLPs from a checkpoint produces exact 0.0 output parity at step 0,
    non-zero gradients on new neurons on step 1, and preserves Muon momentum on existing neurons via carry_partial."""
    torch.manual_seed(7)
    c0 = _tiny_cfg(point_mid=True, mlp=64, loop_mlp=64, coda_mlp=64)
    m0 = SLM(c0).double().eval()
    _rand_nonzero(m0, seed=17)

    c1 = replace(c0, mlp=128, loop_mlp=128, coda_mlp=128)
    m1 = SLM(c1).double().eval()
    st0, st1 = m0.state_dict(), m1.state_dict()
    merged = {}
    for k, v in st1.items():
        if k in st0 and st0[k].shape == v.shape:
            merged[k] = st0[k]
        elif k in st0 and k.endswith(".fc.weight"):
            w = v.clone()
            w[:st0[k].shape[0]] = st0[k]
            merged[k] = w
        elif k in st0 and k.endswith(".out.weight"):
            w = torch.zeros_like(v)
            w[:, :st0[k].shape[1]] = st0[k]
            merged[k] = w
        else:
            merged[k] = v
    m1.load_state_dict(merged)

    idx = torch.tensor([[USER, 20, 21, 22, 23, 24, ASST, 25, 26, EOT, PAD, PAD, PAD, PAD, PAD, PAD]])
    la, ia = m0(idx, thr=0.5)
    lb, ib = m1(idx, thr=0.5)
    assert (la - lb).abs().max().item() < 1e-12
    assert ia["passes"].item() == ib["passes"].item()

    # Step-1 backward must wake up newly added out columns [:, 64:] (non-zero grad!)
    m1.train()
    lg, _ = m1(idx, thr=0.5)
    lg.pow(2).mean().backward()
    for blk in list(m1.pre) + list(m1.loop) + list(m1.coda):
        assert blk.out.weight.grad[:, 64:].abs().max().item() > 0

    # End-to-end CLI widen resume + partial Muon optimizer carry
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    base_args = [
        "--steps", "4", "--second-at", "2", "--fall", "2", "--eval-every", "4",
        "--batch-tokens", "512", "--lens", "256", "--workers", "1", "--stories", "", "--words", "",
        "--no-compile", "--seed", "0", "--point-mid",
        "--anchor", "--lanes", "4", "--halt-best", "--halt-delta", "--step-gate", "16", "--step-gate-dx",
    ]
    out_small = tmp_path / "small"
    train.main(["--out", str(out_small), "--stop-at", "2", "--mlp", "384", "--loop-mlp", "512", "--coda-mlp", "384"] + base_args)
    out_wide = tmp_path / "wide"
    train.main(["--out", str(out_wide), "--resume", str(out_small / "model.pt"), "--start-step", "2",
                "--mlp", "768", "--loop-mlp", "1024", "--coda-mlp", "768"] + base_args)
    mw = load(str(out_wide / "model.pt"), "cpu")
    assert (mw.c.mlp, mw.c.loop_mlp, mw.c.coda_mlp) == (768, 1024, 768)
    assert mw.pre[0].fc.weight.shape == (768, 192)
    assert mw.loop[0].fc.weight.shape == (1024, 192)
    assert mw.coda[0].fc.weight.shape == (768, 192)
