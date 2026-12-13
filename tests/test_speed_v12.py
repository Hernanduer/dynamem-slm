"""Exact parity and CUDA/Triton verification tests for the pre-v12 speed pass.

Covers:
  - Tiled & pre-summed `SLM.aims()` (exact `< 1e-11` fp64 fwd + bwd across K=1..64, T=1..32, t=0..T-1).
  - No-copy read-only `win` GQA attention in `_rows_blocks` (`< 1e-12` fp64 fwd + bwd).
  - 4-pass unrolled `_rows_step_beyond4` vs 4x `_rows_step_full` and `_rows_step_tail` (`< 1e-12` fp64 fwd + bwd).
  - `SLM.step()` decode fast paths (1-pass zero-sync, multi-pass `loop_mid_kv` KV reuse, `ran_deep`,
    `left == D` dedup, shared `says` gate, fused `Pending.read/pick`) vs `SLM.forward()` (`< 1e-10` fp64).
  - CUDA Triton kernels (`span_pent_read_shared`, `mhc_write_fused`, `step_kernel`), `_phist_mask`
    zero `storage_offset`, and distinct `_coda_rows_run_eval`.
"""
import copy
import math
import pytest
import torch
import torch.nn.functional as F

from slm.model import Config, SLM, rope, wide


def _v12_cfg(**over):
    kw = dict(
        vocab=64, d=64, n_head=4, kv_heads=2, mlp=128, n_pre=2, n_loop=2, chunk=8,
        max_loops=4, cap=12, dk=32, dv=32, expand=128, active=8,
        near=True, coda=1, feed=True, slots=2, point=16, ahead=True, nowhere=True,
        point_mid=True, point_ctx=True, point_pos=True, point_pos_cap=4.0, point_span=True,
        aim_mlp=64, qk_norm=True, v_res=True, pre_canon=True, anchor=True,
        lanes=5, lane_k=2, pass_attn=8, step_gate=16, step_gate_dx=True,
        halt_delta=True, mem_gate=True, loop_mid_kv=True, attn_gate=True,
    )
    kw.update(over)
    return Config(**kw)


def _naive_aims(model, h, keys, b, t, with_null=False, first_at=None):
    """Independent unoptimized reference matching pre-v12 `SLM.aims()`."""
    C, P = model.c.chunk, model.c.point
    base = (t // C - 1).clamp(min=0) * C
    at = base[:, None] + torch.arange(2 * C, device=t.device)
    hq = model._aim_h(h)
    ask = model.aim(hq).unflatten(-1, (2, P))
    ask_n = model.sharp(ask) if model.c.qk_norm else ask
    mine = keys[b[:, None], at.clamp(max=keys.shape[1] - 1)]
    if model.c.ahead:
        mine = mine[..., :P]
        for j in (1, 2):
            on = at + j
            more = keys[b[:, None], on.clamp(max=keys.shape[1] - 1)][..., j * P:(j + 1) * P]
            mine = mine + more * (on <= t[:, None])[..., None]
    if model.c.qk_norm:
        mine = model.keyed_norm(mine)
    score = torch.einsum("kap,kwp->kaw", ask_n, mine.to(ask_n.dtype)) / math.sqrt(P)
    out = model._aim_post(score, hq, ask_n, t, base, first_at=first_at, with_null=with_null)
    if with_null:
        return out[0], base, out[1]
    return out, base


def _ref_rows_blocks(model, xk, lift, ck, wins, sees, wi, wj, ww, on=None, v0k=None, midk=None):
    """Reference `win.index_put((wi, ww), ...)` GQA attention."""
    y = xk + lift
    new_midk = [] if midk is not None else None
    K_r = len(xk)
    for i, (blk, win) in enumerate(zip(model.loop, wins)):
        q, new, gate = blk.qkv_gate(y[None], ck, v0k)
        k, v = win.index_put((wi, ww), new[0].transpose(0, 1)[wj].to(win.dtype)).transpose(1, 2).chunk(2, -1)
        grp = blk.h // blk.g
        qg = q[0].transpose(0, 1).view(K_r, blk.g, grp, blk.hd)
        sc = wide(torch.matmul(qg, k.transpose(-1, -2)) / math.sqrt(blk.hd)).masked_fill(~sees, -1e9)
        att = torch.matmul(torch.softmax(sc, dim=-1).to(v.dtype), v).view(K_r, blk.h, 1, blk.hd)
        out = blk.finish(y[:, None], att, None if gate is None else gate[0].transpose(0, 1)[:, :, None])[:, 0]
        if midk is not None and i < len(model.loop) - 1:
            y = out if on is None else torch.where(on[:, None], out, midk[i])
            new_midk.append(y)
        else:
            y = out if on is None else torch.where(on[:, None], out, y)
    return (y, new_midk) if midk is not None else y


@pytest.mark.parametrize("B,T,K", [(2, 32, 64), (2, 16, 17), (1, 16, 1), (2, 1, 2), (2, 2, 4)])
@pytest.mark.parametrize("use_first_at", [False, True])
def test_aims_tiled_and_small_fp64(B, T, K, use_first_at):
    torch.manual_seed(17)
    m = SLM(_v12_cfg(chunk=8)).double().train()
    # Non-zero init for pos/span/aim_mlp weights so every branch contributes gradients
    with torch.no_grad():
        for name in ("aim_pos", "aim_span", "aim_down"):
            if hasattr(m, name):
                getattr(m, name).weight.normal_(0, 0.2)
    h1 = torch.randn(K, m.c.d, dtype=torch.float64, requires_grad=True)
    keys1 = torch.randn(B, T, 3 * m.c.point, dtype=torch.float64, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    keys2 = keys1.detach().clone().requires_grad_(True)
    b = torch.randint(0, B, (K,))
    t = torch.randint(0, T, (K,))
    # Explicitly force boundary t values when K >= 4
    if K >= 4 and T >= 16:
        t[0], t[1], t[2], t[3] = 0, 1, m.c.chunk, T - 1
    first_at = None
    if use_first_at:
        base = (t // m.c.chunk - 1).clamp(min=0) * m.c.chunk
        first_at = base + (t - base) // 2
        if K >= 2:
            first_at[-1] = -1

    m_ref = copy.deepcopy(m)
    s_new, base_new, null_new = m.aims(h1, keys1, b, t, with_null=True, first_at=first_at)
    s_ref, base_ref, null_ref = _naive_aims(m_ref, h2, keys2, b, t, with_null=True, first_at=first_at)

    assert torch.equal(base_new, base_ref)
    finite = torch.isfinite(s_ref)
    assert torch.equal(torch.isfinite(s_new), finite)
    assert (s_new[finite] - s_ref[finite]).abs().max().item() < 1e-12
    assert (null_new - null_ref).abs().max().item() < 1e-12

    w = torch.randn_like(s_new)
    wn = torch.randn_like(null_new)
    loss_new = (torch.where(finite, s_new, 0.0) * w).sum() + (null_new * wn).sum()
    loss_ref = (torch.where(finite, s_ref, 0.0) * w).sum() + (null_ref * wn).sum()
    loss_new.backward()
    loss_ref.backward()

    assert (h1.grad - h2.grad).abs().max().item() < 1e-11
    assert (keys1.grad - keys2.grad).abs().max().item() < 1e-11
    for (n1, p1), (_, p2) in zip(m.named_parameters(), m_ref.named_parameters()):
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None, f"grad presence mismatch on {n1}"
            assert (p1.grad - p2.grad).abs().max().item() < 1e-11, f"grad mismatch on {n1}"


@pytest.mark.parametrize("use_on", [False, True])
def test_rows_blocks_nocopy_fp64(use_on):
    torch.manual_seed(23)
    m = SLM(_v12_cfg(chunk=8)).double().train()
    m_ref = copy.deepcopy(m)
    B, T, K = 2, 24, 9
    x = torch.randn(B, T, m.c.d, dtype=torch.float64, requires_grad=True)
    mid0 = torch.randn(B, T, m.c.d, dtype=torch.float64, requires_grad=True)
    v0 = torch.randn(B, m.c.kv_heads, T, m.c.hd, dtype=torch.float64, requires_grad=True)
    # Distinct (b, t) rows with multiple rows sharing same window to exercise E > K!
    pairs = [(0, 1), (0, 5), (0, 7), (0, 12), (0, 15), (1, 0), (1, 9), (1, 14), (1, 23)]
    b = torch.tensor([p[0] for p in pairs])
    t = torch.tensor([p[1] for p in pairs])
    cis = rope(0, T, m.c.hd, x.device).double()
    lift = m.passes[2]

    wins1, sees, wi, wj, ww = m._windows(x, lift, cis, b, t, v0, [mid0])
    xk1 = x[b, t].detach().clone().requires_grad_(True)
    midk1 = [mid0[b, t].detach().clone().requires_grad_(True)]
    v0k1 = v0[b, :, t].transpose(0, 1)[None].detach().clone().requires_grad_(True)
    on = torch.tensor([True, False, True, True, False, True, True, False, True]) if use_on else None

    x2 = x.detach().clone().requires_grad_(True)
    mid0_2 = mid0.detach().clone().requires_grad_(True)
    v0_2 = v0.detach().clone().requires_grad_(True)
    wins2, _, _, _, _ = m_ref._windows(x2, m_ref.passes[2], cis, b, t, v0_2, [mid0_2])
    xk2 = xk1.detach().clone().requires_grad_(True)
    midk2 = [midk1[0].detach().clone().requires_grad_(True)]
    v0k2 = v0k1.detach().clone().requires_grad_(True)

    y1, nm1 = m._rows_blocks(xk1, lift, cis[t], wins1, sees, wi, wj, ww, on=on, v0k=v0k1, midk=midk1)
    y2, nm2 = _ref_rows_blocks(m_ref, xk2, m_ref.passes[2], cis[t], wins2, sees, wi, wj, ww, on=on, v0k=v0k2, midk=midk2)

    assert (y1 - y2).abs().max().item() < 1e-12
    assert (nm1[0] - nm2[0]).abs().max().item() < 1e-12

    gy, gm = torch.randn_like(y1), torch.randn_like(nm1[0])
    ((y1 * gy).sum() + (nm1[0] * gm).sum()).backward()
    ((y2 * gy).sum() + (nm2[0] * gm).sum()).backward()

    for name, g1, g2 in [("xk", xk1.grad, xk2.grad), ("x", x.grad, x2.grad), ("mid0", mid0.grad, mid0_2.grad),
                         ("midk", midk1[0].grad, midk2[0].grad), ("v0k", v0k1.grad, v0k2.grad), ("v0", v0.grad, v0_2.grad)]:
        if g1 is None and g2 is None:
            continue
        assert g1 is not None and g2 is not None, f"grad presence mismatch on {name}"
        assert (g1 - g2).abs().max().item() < 1e-11, f"grad mismatch on {name}"


@pytest.mark.parametrize("mode", ["1p", "4p", "gated", "deep"])
def test_step_fast_paths_vs_forward_fp64(mode):
    """Exact fp64 parity of `SLM.step()` fast paths (zero-sync 1p, loop_mid_kv reuse, ran_deep, shared says gate,
    fused Pending.read/pick) against `SLM.forward()` across 2 full chunks."""
    torch.manual_seed(41)
    m = SLM(_v12_cfg(chunk=4, max_loops=4, cap=8)).double().eval()
    with torch.no_grad():
        m.mhc_in.normal_(0, 0.3)
        m.mhc_out.normal_(0, 0.3)
        m.ares_out.normal_(0, 0.3)
        m.aimed.normal_(0, 0.3)
        m.aimed_mid.normal_(0, 0.3)
        m.aimed_ctx.normal_(0, 0.3)
        if mode == "1p":
            m.halt.bias.fill_(10.0)   # all stop at pass 0 -> zero-sync 1-pass fast path
            thr = 0.5
        elif mode == "4p":
            m.halt.bias.fill_(-10.0)  # all run D passes -> loop_mid_kv copy + P>D slot D path
            m.says.bias.fill_(-5.0)   # silent thinking -> shared gate skip
            thr = 0.9999
        elif mode == "gated":
            m.halt.bias.fill_(0.0)    # mixed pass counts across streams & tokens
            m.says.bias.fill_(0.2)    # mix of silent & speaking/pointing passes
            thr = 0.5
        else:  # deep: force some tokens past max_loops (`r >= D`, `ran_deep=True`)
            m.halt.bias.fill_(-10.0)
            m.says.bias.fill_(5.0)    # says thoughts so `onward()` continues into r >= D!
            thr = 0.5

    B, T = 3, 12  # 3 chunks to test chunk folding (`Pending.end`), `Window.slide`, and cross-chunk attention
    idx = torch.randint(4, m.c.vocab, (B, T))
    fwd_logits, fwd_info = m.forward(idx, overlay=True, thr=thr)

    st = m.init_state(B, idx.device)
    step_logits = []
    for pos in range(T):
        step_logits.append(m.step(idx[:, pos], st, overlay=True, thr=thr))
    step_logits = torch.stack(step_logits, 1)

    assert int(st["passes"]) == int(fwd_info["passes"]), f"{mode}: passes {st['passes']} vs {fwd_info['passes']}"
    max_diff = (step_logits - fwd_logits).abs().max().item()
    assert max_diff < 1e-10, f"{mode}: step vs forward max_diff={max_diff:.3e}"


def test_rows_tail_parity_fp64():
    """Verify `_rows_tail` with fused `_rows_step_tail` matches full dense pass in fp64 (both r<3 hm Tensor & r>=3 hm=None)."""
    torch.manual_seed(53)
    m = SLM(_v12_cfg(chunk=8, max_loops=5, cap=5)).double().train()
    with torch.no_grad():
        m.mhc_in.fill_(0.2); m.mhc_out.fill_(0.2); m.ares_out.fill_(0.2)
        m.halt.bias.fill_(0.8)  # most tokens halt quickly, leaving a small tail for `_rows_tail`
    m_ref = copy.deepcopy(m)
    m_ref.alone = 0.0  # force dense passes everywhere on reference
    B, T = 2, 16
    idx = torch.randint(4, m.c.vocab, (B, T))
    w = torch.ones(B, T, dtype=torch.float64)
    think = torch.ones(B, T, dtype=torch.bool)
    calm = torch.ones(B, T, dtype=torch.bool)

    torch.manual_seed(101)
    l_new, st_new = m.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, calm_cost=0.02)
    torch.manual_seed(101)
    l_ref, st_ref = m_ref.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, calm_cost=0.02)

    assert abs(l_new.item() - l_ref.item()) < 1e-10
    l_new.backward(); l_ref.backward()
    for (n1, p1), (_, p2) in zip(m.named_parameters(), m_ref.named_parameters()):
        if p1.grad is not None or p2.grad is not None:
            g1 = torch.zeros_like(p1) if p1.grad is None else p1.grad
            g2 = torch.zeros_like(p2) if p2.grad is None else p2.grad
            assert (g1 - g2).abs().max().item() < 1e-10, f"tail grad mismatch on {n1}"


def test_phist_mask_zero_offset_and_distinct_coda_eval():
    m = SLM(_v12_cfg())
    for r in range(25):
        hm = m._phist_mask(r, torch.device("cpu"))
        assert hm.storage_offset() == 0
        assert hm.is_contiguous()
    assert m._coda_rows_run_eval.__code__ is not m._coda_rows_run.__code__


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_triton_kernels_and_step_parity():
    import slm.layers as layers_mod
    from slm.mhc_kernel import mhc_write_fused
    from slm.span_kernel import shared as span_shared, span_pent_read_shared

    dev = torch.device("cuda")
    torch.manual_seed(71)

    # 1. span_pent_read_shared fwd + bwd exactness
    B, L, d, C, K = 3, 64, 192, 16, 48
    place1 = torch.randn(B, L, d, device=dev, dtype=torch.float32, requires_grad=True)
    place2 = place1.detach().clone().requires_grad_(True)
    b = torch.randint(0, B, (K,), device=dev)
    t = torch.randint(0, L, (K,), device=dev)
    base = (t // C - 1).clamp(min=0) * C
    p0 = base + (torch.rand(K, device=dev) * (t - base + 1)).long().clamp(max=t - base)
    p1 = p0 + (torch.rand(K, device=dev) * (t - p0 + 1)).long().clamp(max=t - p0)
    p0[0], p1[0], t[0] = 0, 0, 0  # boundary: p0 == base and p1 == t

    sh = span_shared(place1)
    v0, v1, vm, vl, vr = span_pent_read_shared(place1, b, p0, p1, t, C, sh)
    # Eager reference
    r0, r1 = place2[b, p0], place2[b, p1]
    cs = F.pad(place2.cumsum(1), (0, 0, 1, 0))
    rm = (cs[b, p1 + 1] - cs[b, p0]) / (p1 - p0 + 1).float()[:, None]
    rl = place2[b, (p0 - 1).clamp(min=0)] * (p0 > base).float()[:, None]
    rr = place2[b, torch.minimum(p1 + 1, t)] * (p1 < t).float()[:, None]
    for got, ref in ((v0, r0), (v1, r1), (vm, rm), (vl, rl), (vr, rr)):
        assert (got - ref).abs().max().item() < 1e-5
    ws = [torch.randn_like(v0) for _ in range(5)]
    sum((a * w).sum() for a, w in zip((v0, v1, vm, vl, vr), ws)).backward()
    sum((a * w).sum() for a, w in zip((r0, r1, rm, rl, rr), ws)).backward()
    assert (place1.grad - place2.grad).abs().max().item() < 1e-4

    # 2. mhc_write_fused (k=4 and k=0, on=None and masked)
    N, S, dm = 37, 7, 192
    for lane_k in (4, 0):
        for use_on in (False, True):
            raw1 = torch.randn(N, S + S * S, device=dev, dtype=torch.float32, requires_grad=True)
            del1 = torch.randn(N, dm, device=dev, dtype=torch.float32, requires_grad=True)
            s1 = torch.randn(N, S, dm, device=dev, dtype=torch.float32, requires_grad=True)
            mo1 = torch.randn(S, dm, device=dev, dtype=torch.float32, requires_grad=True)
            on = (torch.rand(N, device=dev) > 0.4) if use_on else None
            out1 = mhc_write_fused(raw1, del1, s1, mo1, lane_k, on)

            raw2, del2, s2, mo2 = [t_.detach().clone().requires_grad_(True) for t_ in (raw1, del1, s1, mo1)]
            rw = raw2[:, :S]
            gw = torch.sigmoid(rw)
            if 0 < lane_k < S:
                tie = torch.arange(S, device=dev)[None, :] < torch.arange(S, device=dev)[:, None]
                rk = ((rw[:, None, :] > rw[:, :, None]) | ((rw[:, None, :] == rw[:, :, None]) & tie)).sum(-1)
                p = torch.softmax(rw, -1)
                gw = gw * ((rk < lane_k).float() + (p - p.detach()))
            M = SLM._sinkhorn(raw2[:, S:].unflatten(-1, (S, S)))
            out2 = (1.0 - gw)[:, :, None] * torch.bmm(M, s2) + gw[:, :, None] * (del2[:, None, :] * mo2)
            if on is not None:
                out2 = torch.where(on[:, None, None], out2, s2)
            assert (out1 - out2).abs().max().item() < 1e-5
            g = torch.randn_like(out1)
            (out1 * g).sum().backward(); (out2 * g).sum().backward()
            for a, b_ in ((raw1.grad, raw2.grad), (del1.grad, del2.grad), (s1.grad, s2.grad), (mo1.grad, mo2.grad)):
                assert (a - b_).abs().max().item() < 1e-4

    # 3. Full SLM.step() on CUDA with Triton step_kernel (layers + model) vs PyTorch fallback (fp32)
    # CRITICAL: initialize EVERY per-lane/per-head/per-dim weight with non-constant random values
    # (never `.fill_(c)`!) so lane/head/dim indexing bugs like `(S, D)` vs `(D,)` are always caught!
    import slm.model as model_mod
    m = SLM(_v12_cfg(d=192, n_head=6, kv_heads=2, mlp=512, chunk=16, max_loops=4, cap=8, point=32, aim_mlp=128)).to(dev).eval()
    m.kv_half = False
    with torch.no_grad():
        m.mhc_in.normal_(0, 0.3); m.mhc_out.normal_(0, 0.3); m.ares_out.normal_(0, 0.3)
        m.aimed.normal_(0, 0.3); m.aimed_mid.normal_(0, 0.3); m.aimed_ctx.normal_(0, 0.3)
        m.halt_delta.weight.normal_(0, 0.2); m.halt_mag.weight.normal_(0, 0.2)
        for blk in (*m.pre, *m.loop, *m.coda):
            if blk.v_lam is not None:
                blk.v_lam.normal_(0, 0.2)
            if blk.canon is not None:
                blk.canon.normal_(0, 0.1)
    idx = torch.randint(4, m.c.vocab, (4, 20), device=dev)
    for mode_s, hbias, sbias, thr_s in (
        ("1p", 10.0, -5.0, 0.5),
        ("4p", -10.0, -5.0, 0.9999),
        ("gated", 0.0, 0.2, 0.5),
        ("deep", -10.0, 5.0, 0.5),
    ):
        with torch.no_grad():
            m.halt.bias.fill_(hbias); m.says.bias.fill_(sbias)
        st_triton = m.init_state(4, dev)
        out_triton = torch.stack([m.step(idx[:, p], st_triton, thr=thr_s) for p in range(20)], 1)

        orig_sk, orig_msk, orig_mk = layers_mod._step_kernels, model_mod._step_kernels, model_mod._mhc_kernels
        layers_mod._step_kernels = lambda: None
        model_mod._step_kernels = lambda: None
        model_mod._mhc_kernels = lambda: None
        try:
            st_ref = m.init_state(4, dev)
            out_ref = torch.stack([m.step(idx[:, p], st_ref, thr=thr_s) for p in range(20)], 1)
        finally:
            layers_mod._step_kernels = orig_sk
            model_mod._step_kernels = orig_msk
            model_mod._mhc_kernels = orig_mk
        assert int(st_triton["passes"]) == int(st_ref["passes"]), f"{mode_s}: pass count mismatch"
        diff_s = (out_triton - out_ref).abs().max().item()
        assert diff_s < 1e-4, f"{mode_s}: CUDA step_kernel vs fallback max_diff={diff_s:.3e}"

    # 4. SLM.aims() fused Triton kernel vs PyTorch fallback (fwd + bwd under fp32 & bf16 autocast)
    m_t = copy.deepcopy(m).train()
    with torch.no_grad():
        m_t.aim_pos.weight.normal_(0, 0.2); m_t.aim_span.weight.normal_(0, 0.2); m_t.aim_down.weight.normal_(0, 0.2)
    m_r = copy.deepcopy(m_t)
    hp1 = torch.randn(48, m.c.d, device=dev, requires_grad=True)
    kp1 = torch.randn(4, 32, 3 * m.c.point, device=dev, requires_grad=True)
    hp2 = hp1.detach().clone().requires_grad_(True)
    kp2 = kp1.detach().clone().requires_grad_(True)
    ba = torch.randint(0, 4, (48,), device=dev)
    ta = torch.randint(0, 32, (48,), device=dev)
    ta[0], ta[1], ta[2] = 0, 1, 31
    sc1, b1, n1 = m_t.aims(hp1, kp1, ba, ta, with_null=True)
    orig_ak = model_mod._aim_kernels
    model_mod._aim_kernels = lambda: None
    try:
        sc2, b2, n2 = m_r.aims(hp2, kp2, ba, ta, with_null=True)
    finally:
        model_mod._aim_kernels = orig_ak
    fin = torch.isfinite(sc2)
    assert torch.equal(torch.isfinite(sc1), fin)
    assert (sc1[fin] - sc2[fin]).abs().max().item() < 1e-4
    assert (n1 - n2).abs().max().item() < 1e-4
    w_a = torch.randn_like(sc1)
    (torch.where(fin, sc1, 0.0) * w_a).sum().backward()
    (torch.where(fin, sc2, 0.0) * w_a).sum().backward()
    assert (hp1.grad - hp2.grad).abs().max().item() < 1e-3
    assert (kp1.grad - kp2.grad).abs().max().item() < 1e-3
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sc_a, base_a, null_a = m.aims(hp1.detach(), kp1.detach(), ba, ta, with_null=True)
        assert sc_a.shape == (48, 2, 2 * m.c.chunk) and null_a.shape == (48, 2)
        assert torch.isfinite(null_a).all()

    # 5. Direct per-lane (S, D) regression check for `mhc_read_step` (distinct weights per lane!)
    from slm.step_kernel import mhc_read_step
    N_m, S_m, D_m = 13, 7, 192
    raw_m = torch.randn(N_m, S_m, device=dev)
    s_m = torch.randn(N_m, S_m, D_m, device=dev)
    mi_m = torch.randn(S_m, D_m, device=dev)
    got_m = mhc_read_step(raw_m, s_m, mi_m)
    ref_m = (2.0 * torch.sigmoid(raw_m)[:, :, None] * s_m * mi_m).sum(-2)
    assert (got_m - ref_m).abs().max().item() < 1e-4, "mhc_read_step per-lane (S, D) mismatch"
