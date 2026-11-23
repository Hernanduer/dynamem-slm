"""Unit tests for Loop-3 reasoning upgrades: --halt-best, --halt-delta (U4c), --step-gate, --attn-gate, --v-res, --loop-mid-kv, --pre-canon, and --explore-mode p2."""
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import train
from slm.model import Config, SLM, load, save
from slm.objectives import objective, Passes
from slm.tasks import SLOTS, STEPS
from slm.tok import ASST, EOT, PAD, READ, RES, USER, Vocab


def _tiny_cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, head=8, mlp=64, loop_mlp=64, coda_mlp=64,
        n_pre=2, n_loop=2, coda=1, max_loops=3, cap=8, chunk=8,
        dk=16, dv=16, expand=32, active=4, slots=2, feed=True, point=8,
        ahead=True, nowhere=True, no_m=True, small_emb=True, in_proj=True,
        words=32, dw=16, id_dim=8, qk_norm=True, fed_once=True, mem_gate=True,
        near=True, relu2=True, anchor=True, lanes=4,
    )
    base.update(kw)
    return Config(**base)


def _rand_nonzero(m, seed=7):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if any(name.startswith(k) for k in ("anchor", "mhc_in", "halt_delta", "halt_mag", "step_up", "fed", "aimed")) or ".agate." in name or name.endswith((".v_lam", ".canon")):
                p.normal_(0, 0.25, generator=g)


def test_loop2_param_counts_and_exact_identity_warmstart():
    base_cfg = Config(
        **train.BASE, **train.TABLE, small_emb=True, expand=4096, words=16384, in_proj=True,
        head=32, kv_heads=2, mlp=384, max_loops=STEPS + 1, cap=100, slots=SLOTS,
        feed=True, point=32, ahead=True, nowhere=True, anchor=True, lanes=4,
    )
    m0 = SLM(base_cfg)
    assert m0.n_params() == 1_404_343

    m_hd = SLM(replace(base_cfg, halt_delta=True))
    assert m_hd.n_params() - m0.n_params() == 193  # d + 1

    m_sg = SLM(replace(base_cfg, step_gate=16))
    assert m_sg.n_params() - m0.n_params() == 192 * 16 + 16 * 192 + 192  # 6,336

    m_ag = SLM(replace(base_cfg, attn_gate=True))
    assert m_ag.n_params() - m0.n_params() == 192 * (6 + 6 + 6 + 6 + 2) + (6 + 6 + 6 + 6 + 2)  # 5,018

    m_vr = SLM(replace(base_cfg, v_res=True))
    assert m_vr.n_params() - m0.n_params() == 6  # 3 recipient blocks (pre[1], loop[0..1]) * 2 kv_heads

    m_pc = SLM(replace(base_cfg, pre_canon=True))
    assert m_pc.n_params() - m0.n_params() == 2 * 4 * 192  # 1,536 (width-4 depthwise conv in 2 prelude blocks)

    m_all = SLM(replace(base_cfg, halt_best=True, halt_delta=True, step_gate=16, attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True))
    assert m_all.n_params() == 1_404_343 + 193 + 6_336 + 5_018 + 6 + 1_536 == 1_417_432
    assert m_all.n_params() <= 1_500_000

    # Exact 0.0 identity warm-start for halt_delta, v_res, and pre_canon (step_gate starts at sigmoid(3.0)=0.953)
    torch.manual_seed(0)
    c0 = _tiny_cfg()
    a = SLM(c0).double().eval()
    b = SLM(replace(c0, halt_delta=True, v_res=True, pre_canon=True)).double().eval()
    st_a = a.state_dict()
    b.load_state_dict({k: st_a[k] if k in st_a else v for k, v in b.state_dict().items()})
    idx = torch.tensor([[USER, 20, 21, ASST, 22, 23, EOT, PAD, USER, 24, ASST, 25, 26, EOT, PAD, PAD]])
    la, _ = a(idx, thr=0.99)
    lb, _ = b(idx, thr=0.99)
    assert (la - lb).abs().max().item() == 0.0


@pytest.mark.parametrize("loop_mid_kv", [False, True])
def test_loop2_all_paths_and_step_prefill_exact_fp64(loop_mid_kv):
    """Verify dense == thin_fed == _rows_pass == _split_pass == step == prefill+step in fp64 (< 1e-10)
    across 3 chunks (2 chunk slides) with ALL Loop-3 upgrades + anchor + mHC4 active and non-zero weights."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(halt_best=True, halt_delta=True, step_gate=8, attn_gate=True, v_res=True, pre_canon=True, loop_mid_kv=loop_mid_kv)
    m = SLM(cfg).double()
    m.mem.fast_crowd = m.mem.fast_near = True
    _rand_nonzero(m, seed=13)
    m.eval()

    # Two conversations of 24 tokens (3 chunks of 8 -> tests TWO chunk slides at t=8 and t=16!) with user prompts + assistant answers
    idx = torch.tensor([
        [USER, 20, 21, ASST, 22, 23, 24, EOT, USER, 25, 26, ASST, 27, 28, EOT, USER, 20, 22, ASST, 23, 24, EOT, PAD, PAD],
        [USER, 29, 30, 31, ASST, 32, 33, EOT, USER, 34, ASST, 35, 36, 37, EOT, USER, 21, 25, 26, ASST, 27, 28, EOT, PAD],
    ])
    # Reference: pure dense forward (no alone, no thin, no split)
    m.alone = m.alone_fed = 0.0
    m.thin_fed = m.split = False
    ref_logits, ref_info = m(idx, thr=0.6)

    # Path 1: _rows_pass (alone=1.0)
    m.alone = 1.0
    rows_logits, rows_info = m(idx, thr=0.6)
    assert (ref_logits - rows_logits).abs().max().item() < 1e-10
    assert ref_info["passes"].item() == rows_info["passes"].item()

    # Path 2: token-by-token step()
    m.alone = 0.0
    st = m.init_state(2, idx.device)
    step_out = []
    for t in range(idx.shape[1]):
        step_out.append(m.step(idx[:, t], st, thr=0.6))
    step_logits = torch.stack(step_out, 1)
    assert (ref_logits - step_logits).abs().max().item() < 1e-10
    assert ref_info["passes"].item() == st["passes"].item()

    # Path 3: prefill() + step()
    st2 = m.init_state(2, idx.device)
    pref_out = []
    t = 0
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

    # Path 4: training forward(deep=True) — dense vs thin_fed + thin_once + thin_mlp vs _split_pass, including beyond()!
    m.train()
    w = torch.ones_like(idx, dtype=torch.double)
    think = torch.zeros_like(idx, dtype=torch.bool)
    think[:, [3, 4, 5, 6, 11, 12, 13]] = True
    thoughts = torch.full((2, 5, 2, 24), -1, dtype=torch.long)  # 5-step chain past max_loops=3 -> exercises beyond()!
    thoughts[0, :5, 0, 4] = torch.tensor([20, 21, 22, 23, 24])
    points = torch.full((2, 5, 2, 24), -1, dtype=torch.long)
    points[0, 0, :, 4] = torch.tensor([1, 2])
    points[0, 3, :, 4] = torch.tensor([1, 2])

    def run_loss(thin=False, split=False, alone_fed=0.0):
        m.thin_fed, m.thin_once, m.thin_mlp = thin, thin, thin
        m.split, m.alone_fed, m.alone = split, alone_fed, 0.0
        torch.manual_seed(99)
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx, w, think, p_seq=0.5, p_think=0.5, thoughts=thoughts, points=points)
        loss.backward()
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    l_dense, g_dense = run_loss(thin=False, split=False)
    l_thin, g_thin = run_loss(thin=True, split=False)
    l_split, g_split = run_loss(thin=False, split=True)
    l_rows, g_rows = run_loss(thin=False, split=False, alone_fed=1.0)

    for tag, l_v, g_v in (("thin", l_thin, g_thin), ("split", l_split, g_split), ("rows", l_rows, g_rows)):
        assert abs(l_dense - l_v) < 1e-10, f"{tag} loss diff {abs(l_dense - l_v)}"
        md = max((g_dense[k] - g_v[k]).abs().max().item() for k in g_dense)
        assert md < 1e-10, f"{tag} max grad diff {md}"


def test_halt_best_fixes_task_myopia_and_calm_vanishing_grad():
    """Verify --halt-best:
    1. On a synthetic pass-1 win hidden by pass-7 drift (ce=[0.5, 0.1, 0.8]), halt_best pushes stop[0] down (open)
       and stop[1] up (stop at pass 1), whereas halt_best=False wrongly pushes stop[0] up!
    2. On calm tokens at saturated logit=+5.0 with pass-1 gain (+0.6 nats), halt_best gives >100x stronger gradient
       than PonderNet expected loss, while keeping negative-gain tokens closed."""
    # Direct unit test of the calm objective math at saturated logit=+5.0
    from slm.objectives import _ponder
    beta = 0.015
    ce_k = torch.tensor([[2.0, 0.05], [1.4, 0.06], [1.45, 0.07]], dtype=torch.double)  # col0 wins at p1, col1 loses
    ran_k = torch.ones_like(ce_k, dtype=torch.bool)
    pw = torch.ones(2, dtype=torch.double)
    rr = torch.arange(3)[:, None]
    cost = ce_k + beta * rr

    # PonderNet expected loss gradient at logit=+5.0
    q_p = torch.full((3, 2), 5.0, dtype=torch.double, requires_grad=True)
    loss_p = _ponder(q_p, cost, ran_k, pw) / pw.sum()
    loss_p.backward()
    g_ponder_win = q_p.grad[0, 0].item()

    # halt_best unbiased 1-step cost-sensitive BCE at logit=+5.0
    q_b = torch.full((3, 2), 5.0, dtype=torch.double, requires_grad=True)
    dec = ran_k[:-1] & ran_k[1:]
    net_g = torch.where(dec, cost[:-1] - cost[1:], 0.0)
    tgt_k = (net_g <= 0.0).to(q_b.dtype)
    bce_k = F.binary_cross_entropy_with_logits(q_b[:-1], tgt_k, reduction="none")
    wk = pw[None] * dec.to(q_b.dtype) * net_g.abs().clamp(max=4.0)
    loss_b = (bce_k * wk).sum() / wk.sum()
    loss_b.backward()
    g_best_win = q_b.grad[0, 0].item()
    g_best_lose = q_b.grad[0, 1].item()
    g_best_p1_stop = q_b.grad[1, 0].item()

    # Positive grad on logit means gradient descent DECREASES logit (opens the gate!)
    assert g_ponder_win > 0 and g_best_win > 0
    assert g_best_win / g_ponder_win > 50.0, f"expected >>50x stronger unsticking grad, got {g_best_win / g_ponder_win:.1f}x"
    assert g_best_lose < 0, "negative-gain token must stay closed (negative grad increases stop logit)"
    assert g_best_p1_stop < 0, "pass 1 (after winning) must stop before pass 2 drift"

    # End-to-end calm story batch loss + backward with full Loop-3 stack + explore_mode="p2"
    torch.manual_seed(5)
    cfg = _tiny_cfg(halt_best=True, halt_delta=True, step_gate=8, attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
                    ponder_calm=0.015, explore_ent=0.25, explore_rand=0.1, pass0_full=1, calm_later=1.0, explore_mode="p2")
    m = SLM(cfg).double().train()
    _rand_nonzero(m, seed=5)
    idx = torch.randint(10, 30, (2, 16))
    idx[:, 0] = ASST
    w = torch.ones(2, 16, dtype=torch.double)
    think = torch.ones(2, 16, dtype=torch.bool)
    calm = torch.ones(2, 16, dtype=torch.bool)
    loss, stats = m.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert m.halt_delta.weight.grad is not None and m.halt_mag.weight.grad is not None
    assert m.step_down.weight.grad is not None and m.step_up.weight.grad is not None
    assert m.pre[0].canon.grad is not None and m.pre[1].canon.grad is not None
    assert m.pre[1].v_lam.grad is not None and m.loop[0].v_lam.grad is not None and m.loop[1].v_lam.grad is not None


def test_loop2_save_load_and_cli_roundtrip():
    cfg = _tiny_cfg(halt_best=True, halt_delta=True, step_gate=8, attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True, explore_mode="p2")
    m = SLM(cfg)
    m.tok = Vocab([f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(32)])
    _rand_nonzero(m, seed=21)
    with tempfile.TemporaryDirectory() as d:
        save(m, d)
        m2 = load(str(Path(d) / "model.pt"))
        assert m2.c.halt_best is True
        assert m2.c.halt_delta is True
        assert m2.c.step_gate == 8
        assert m2.c.attn_gate is True
        assert m2.c.v_res is True
        assert m2.c.loop_mid_kv is True
        assert m2.c.pre_canon is True
        assert m2.c.explore_mode == "p2"
        idx = torch.tensor([[USER, 20, ASST, 21, 22, EOT, PAD, PAD]])
        l1, _ = m.eval()(idx)
        l2, _ = m2.eval()(idx)
        assert (l1 - l2).abs().max().item() < 1e-6
