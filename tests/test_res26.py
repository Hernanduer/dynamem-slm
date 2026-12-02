"""Tests for 2026 residual-handling upgrades: MHAR, InfiLoop, Loopback, SimpleHC, and n_loop=3 kv_mids."""
import math
import pytest
import torch
import torch.nn.functional as F

from slm.model import SLM, Config, fed_next
from slm.tok import ASST, BOS, USER, VOCAB


def _cfg(**kw):
    base = dict(
        vocab=VOCAB, d=64, n_head=4, kv_heads=2, mlp=128, n_pre=1, n_loop=3,
        max_loops=4, cap=10, chunk=16, dk=32, dv=16, expand=64, active=4,
        no_m=True, near=True, qk_norm=True, fed_once=True, mem_gate=True,
        relu2=True, coda=1, anchor=True, lanes=4, lane_k=2, pass_attn=16,
        feed=True, slots=2, point=16, ahead=True, nowhere=True,
        point_mid=True, point_ctx=True, aim_mlp=16, point_pos=True, point_pos_cap=1.5,
        point_span=True, point_span_mono=True,
        halt_best=True, halt_delta=True, step_gate=8, step_gate_dx=True,
        attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
        lex_ent=64, retro_bind=16, retro_heads=1, mem_read_heads=2,
    )
    base.update(kw)
    return Config(**base)


def _activate_residuals(m):
    """Give non-zero weights to zero-initialized residual scales so every code path is exercised."""
    g = torch.Generator().manual_seed(777)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name in ("mhc_in", "ares_out", "lb_pre"):
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.25)
            elif name in ("mhc_gate.weight", "infiloop_r.weight"):
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.1)


def test_infiloop_streaming_matches_exact_full_history_softmax():
    """InfiLoop's O(d) streaming merge must match full-history softmax with exponential decay to 1e-14 over 15 passes."""
    torch.manual_seed(0)
    m = SLM(_cfg(pass_attn=0, infiloop=True, pass_attn_heads=4)).double().eval()
    _activate_residuals(m)
    N, d, nh = 6, 64, 4
    dh = d // nh
    x_pre = torch.randn(N, d, dtype=torch.float64)
    hs = [torch.randn(N, d, dtype=torch.float64) for _ in range(15)]

    # Streaming recurrence
    ph = m._phist_init(x_pre, hs[0])
    assert ph.shape == (N, 1, d + nh)
    for r in range(1, len(hs)):
        ph = m._phist_push(ph, hs[r])
    stream_bar = ph[:, 0, :d]

    # Exact brute-force softmax over all 16 states [norm(x_pre), hs[0], ..., hs[14]]
    all_h = torch.stack([m.norm(x_pre)] + hs, dim=1)  # (N, 16, d)
    T_len = all_h.shape[1]
    scores = m.infiloop_s(all_h)  # (N, 16, nh)
    gamma = -F.softplus(m.infiloop_decay)  # (nh,)
    ages = torch.arange(T_len - 1, -1, -1, dtype=torch.float64)  # [15, 14, ..., 0]
    logits = scores + ages[None, :, None] * gamma[None, None, :]
    w = torch.softmax(logits, dim=1)  # (N, 16, nh)
    exact_bar = (w[:, :, :, None] * all_h.view(N, T_len, nh, dh)).sum(1).reshape(N, d)

    diff = (stream_bar - exact_bar).abs().max().item()
    assert diff < 1e-14, f"InfiLoop streaming vs exact full-history softmax diff={diff:.3e}"


@pytest.mark.parametrize("name,kw", [
    ("MHAR_H4", dict(pass_attn=16, pass_attn_heads=4)),
    ("InfiLoop_H1", dict(pass_attn=0, infiloop=True, pass_attn_heads=1)),
    ("InfiLoop_H4", dict(pass_attn=0, infiloop=True, pass_attn_heads=4)),
    ("Loopback_H1", dict(pass_attn=16, loopback=True, pass_attn_heads=1)),
    ("Loopback_H4", dict(pass_attn=16, loopback=True, pass_attn_heads=4)),
    ("SimpleHC", dict(simple_hc=True, pass_attn=16, pass_attn_heads=1)),
    ("SimpleHC_InfiLoop_H4", dict(simple_hc=True, pass_attn=0, infiloop=True, pass_attn_heads=4)),
    ("SimpleHC_Loopback_H4", dict(simple_hc=True, pass_attn=16, loopback=True, pass_attn_heads=4)),
])
def test_forward_equals_prefill_step_fp64(name, kw):
    """Exact fp64 parity between forward() (including beyond()) and prefill()+step() across multi-chunk loops."""
    torch.manual_seed(11)
    m = SLM(_cfg(**kw)).double().eval()
    _activate_residuals(m)
    m.mem.fast_crowd = True; m.mem.fast_near = True; m.mem.near_half = True; m.mem.near_reuse = True
    B, T = 2, 48
    torch.manual_seed(22)
    x = torch.randint(4, 200, (B, T))
    with torch.no_grad():
        lg_fwd, _ = m(x, overlay=True, thr=0.95)
        st = m.init_state(B, x.device)
        outs = [m.step(x[:, t], st, overlay=True, thr=0.95) for t in range(T)]
        lg_step = torch.stack(outs, 1)
    diff = (lg_fwd - lg_step).abs().max().item()
    assert diff < 1e-11, f"{name}: forward vs step(thr=0.95) diff={diff:.3e}"
    # Also verify prefill(prompt) + step(reply) with thr=0.95 matches forward(once=fed_next(x2)) and step-by-step
    with torch.no_grad():
        x2 = x.clone()
        x2[:, 0], x2[:, 1], x2[:, 20] = BOS, USER, ASST
        once = fed_next(x2)
        assert once[:, :20].all() and not once[:, 20:].any()
        lg_f2, _ = m(x2, overlay=True, thr=0.95, once=once)
        st2 = m.init_state(B, x.device)
        n_pre = m.prefill(x2[:, :25], st2, overlay=True)
        assert n_pre == 20, f"{name}: prefill took {n_pre}, expected 20"
        outs2 = [m.step(x2[:, t], st2, overlay=True, thr=0.95) for t in range(20, T)]
        lg_s2 = torch.stack(outs2, 1)
    diff2 = (lg_f2[:, 20:] - lg_s2).abs().max().item()
    assert diff2 < 1e-11, f"{name}: forward(once) vs prefill+step diff={diff2:.3e}"


@pytest.mark.parametrize("name,kw", [
    ("MHAR_H4", dict(pass_attn=16, pass_attn_heads=4)),
    ("InfiLoop_H4", dict(pass_attn=0, infiloop=True, pass_attn_heads=4)),
    ("Loopback_H4", dict(pass_attn=16, loopback=True, pass_attn_heads=4)),
    ("SimpleHC", dict(simple_hc=True, pass_attn=16, pass_attn_heads=1)),
    ("SimpleHC_InfiLoop_H4", dict(simple_hc=True, pass_attn=0, infiloop=True, pass_attn_heads=4)),
])
def test_dense_thin_rows_split_train_parity_fp64(name, kw):
    """Exact fp64 loss + gradient parity across dense, thin_fed+thin_mlp, alone/rows, and split paths (with stopped tokens)."""
    torch.manual_seed(33)
    m = SLM(_cfg(**kw)).double().train()
    _activate_residuals(m)
    m.mem.fast_crowd = True; m.mem.fast_near = True; m.mem.one_back = True
    m.mem.near_half = True; m.mem.near_reuse = True; m.back_reuse = True

    B, T = 2, 64
    torch.manual_seed(44)
    x = torch.randint(4, 200, (B, T))
    w = torch.ones(B, T, dtype=torch.float64)
    think = torch.zeros(B, T, dtype=torch.bool); think[:, 10:28] = True  # <50% active -> exercises thin_fed + stopped tokens
    sheets = torch.randint(4, 200, (B, 1, 32))
    load_at = torch.tensor([[8], [12]], dtype=torch.long)
    thoughts = torch.full((B, 8, 2, T), -1, dtype=torch.long)
    points = torch.full((B, 8, 2, T), -1, dtype=torch.long)
    for bi in range(B):
        for ti in (14, 22):
            for r in range(6):
                thoughts[bi, r, 0, ti] = 20 + r
                points[bi, r, 0, ti] = max(0, ti - 4)
                points[bi, r, 1, ti] = max(0, ti - 1)

    def run_mode(thin, alone, split):
        m.zero_grad(set_to_none=True)
        m.thin_fed = thin; m.thin_once = thin; m.thin_mlp = thin
        m.alone = alone; m.alone_fed = alone; m.split = split
        torch.manual_seed(99)
        loss, _ = m.loss(x, w, think, sheets, load_at, p_seq=0.5, p_think=0.25,
                         thoughts=thoughts, points=points, p_chain=0.25)
        loss.backward()
        grads = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}
        for k, g in grads.items():
            assert torch.isfinite(g).all(), f"{name}: non-finite grad in {k}"
        return loss.detach().clone(), grads

    l_dense, g_dense = run_mode(False, 0.0, False)
    for label, args in (("thin", (True, 0.0, False)), ("rows", (False, 1.0, False)), ("split", (False, 0.0, True))):
        l_m, g_m = run_mode(*args)
        dl = (l_dense - l_m).abs().item()
        assert dl < 1e-11, f"{name} ({label}): loss diff={dl:.3e}"
        assert set(g_dense) == set(g_m), f"{name} ({label}): grad key mismatch"
        mg = max((g_dense[k] - g_m[k]).abs().max().item() for k in g_dense)
        assert mg < 1e-11, f"{name} ({label}): grad diff={mg:.3e}"


def test_simple_hc_and_infiloop_param_savings():
    """Verify exact base weight deltas of MHAR (+0), SimpleHC (<0), InfiLoop (<0), Loopback (+2H)."""
    c0 = _cfg(d=192, n_head=6, mlp=768, loop_mlp=1024, coda_mlp=768, lanes=8, lane_k=4, pass_attn=32)
    n0 = SLM(c0).n_params()
    n_mhar = SLM(_cfg(d=192, n_head=6, mlp=768, loop_mlp=1024, coda_mlp=768, lanes=8, lane_k=4, pass_attn=32, pass_attn_heads=4)).n_params()
    n_lb = SLM(_cfg(d=192, n_head=6, mlp=768, loop_mlp=1024, coda_mlp=768, lanes=8, lane_k=4, pass_attn=32, pass_attn_heads=4, loopback=True)).n_params()
    n_infi = SLM(_cfg(d=192, n_head=6, mlp=768, loop_mlp=1024, coda_mlp=768, lanes=8, lane_k=4, pass_attn=0, pass_attn_heads=4, infiloop=True)).n_params()
    n_shc = SLM(_cfg(d=192, n_head=6, mlp=768, loop_mlp=1024, coda_mlp=768, lanes=8, lane_k=4, pass_attn=32, simple_hc=True)).n_params()
    assert n_mhar == n0
    assert n_lb == n0 + 8
    assert n_infi < n0  # replaces 2*192*32=12,288 ares_q/k with 2*(192*4+4)+4=1,548
    assert n_shc == n0 - (192 * 49 + 49)  # drops 7x7 Sinkhorn logits
