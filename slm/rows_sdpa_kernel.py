"""O4: Zero-copy fused Triton GQA SDPA with sparse KV overlay (`slm::rows_sdpa_fwd` / `slm::rows_sdpa_bwd`)
for `SLM._rows_blocks` (`BeyondCGPool` `beyond()` and `_rows_tail`).

Replaces `win.index_put((wi, ww), new_kv[wj]).transpose(1, 2)` + GQA matmul + masked_fill + softmax + matmul:
- Eliminates copying the full `(K, 2*C, g, 2*hd)` `win` tensor on every pass (`67 MB` per block at `K=128, g=4`)
  in both forward and backward (~200 MB less CG pool VRAM).
- Shares `win` K/V loads across all `G_MUL = h // g` query heads (`grid = (K, G)`).
- Eliminates `(K, g, G_MUL, 2*C)` fp32 score & probability materialization.
- Deterministic, atomic-free `dwin` store; relaxed fp32 atomic_add only on the few (`1..6`) sparse `dnew_kv` entries.
- Registered via `torch.library.custom_op` so `torch.compile(fullgraph=True, dynamic=True)` and CUDA Graphs trace it cleanly.
"""
import math
import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634


@triton.jit
def _rows_sdpa_fwd_kernel(
    q_ptr, win_ptr, new_ptr, tlim_ptr, bounds_ptr, wj_ptr, ww_ptr, out_ptr, lse_ptr,
    stride_qk, stride_qh,
    stride_wk, stride_wn, stride_wg,
    stride_nk, stride_ng,
    stride_ok, stride_oh,
    stride_lk, stride_lh,
    sm_scale_log2,
    C2: tl.constexpr, H: tl.constexpr, G: tl.constexpr, G_MUL: tl.constexpr, HD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    ki = tl.program_id(0)
    gi = tl.program_id(1)
    t_lim = tl.load(tlim_ptr + ki)
    cs = tl.load(bounds_ptr + ki)
    ce = tl.load(bounds_ptr + ki + 1)

    di = tl.arange(0, HD)
    h0 = gi * G_MUL
    mi = tl.arange(0, G_MUL)
    q = tl.load(q_ptr + ki * stride_qk + (h0 + mi[:, None]) * stride_qh + di[None, :]).to(tl.float32)

    m_i = tl.full((G_MUL,), -1e30, dtype=tl.float32)
    l_i = tl.zeros((G_MUL,), dtype=tl.float32)
    acc = tl.zeros((G_MUL, HD), dtype=tl.float32)

    w_base = win_ptr + ki.to(tl.int64) * stride_wk + gi * stride_wg
    offs_n0 = tl.arange(0, BLOCK_N)
    for start_n in range(0, t_lim + 1, BLOCK_N):
        offs_n = start_n + offs_n0
        mask_n = offs_n <= t_lim
        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            mask_n = mask_n & (offs_n != wwe)
        k = tl.load(w_base + offs_n[:, None] * stride_wn + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        v = tl.load(w_base + offs_n[:, None] * stride_wn + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * sm_scale_log2
        qk = tl.where(mask_n[None, :], qk, -1e30)
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.where(mask_n[None, :], tl.math.exp2(qk - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m_i = m_new

    for e in range(cs, ce):
        wwe = tl.load(ww_ptr + e)
        if wwe <= t_lim:
            wje = tl.load(wj_ptr + e)
            nb = new_ptr + wje * stride_nk + gi * stride_ng
            kn = tl.load(nb + di).to(tl.float32)
            vn = tl.load(nb + HD + di).to(tl.float32)
            qkn = tl.sum(q * kn[None, :], axis=1) * sm_scale_log2
            m_new = tl.maximum(m_i, qkn)
            alpha = tl.math.exp2(m_i - m_new)
            pn = tl.math.exp2(qkn - m_new)
            l_i = l_i * alpha + pn
            acc = acc * alpha[:, None] + pn[:, None] * vn[None, :]
            m_i = m_new

    out = acc * (1.0 / l_i)[:, None]
    lse = m_i + tl.math.log2(l_i)
    tl.store(out_ptr + ki * stride_ok + (h0 + mi[:, None]) * stride_oh + di[None, :], out.to(out_ptr.dtype.element_ty))
    tl.store(lse_ptr + ki * stride_lk + (h0 + mi) * stride_lh, lse)


@triton.jit
def _rows_sdpa_bwd_kernel(
    q_ptr, win_ptr, new_ptr, out_ptr, do_ptr, lse_ptr, tlim_ptr, bounds_ptr, wj_ptr, ww_ptr,
    dq_ptr, dwin_ptr, dnew_ptr,
    stride_qk, stride_qh,
    stride_wk, stride_wn, stride_wg,
    stride_nk, stride_ng,
    stride_ok, stride_oh,
    stride_dok, stride_doh,
    stride_lk, stride_lh,
    stride_dqk, stride_dqh,
    stride_dwk, stride_dwn, stride_dwg,
    stride_dnk, stride_dng,
    sm_scale, sm_scale_log2,
    C2: tl.constexpr, H: tl.constexpr, G: tl.constexpr, G_MUL: tl.constexpr, HD: tl.constexpr,
    BLOCK_N: tl.constexpr, NEED_Q: tl.constexpr, NEED_WIN: tl.constexpr, NEED_NEW: tl.constexpr,
):
    ki = tl.program_id(0)
    gi = tl.program_id(1)
    t_lim = tl.load(tlim_ptr + ki)
    cs = tl.load(bounds_ptr + ki)
    ce = tl.load(bounds_ptr + ki + 1)

    di = tl.arange(0, HD)
    h0 = gi * G_MUL
    mi = tl.arange(0, G_MUL)

    q = tl.load(q_ptr + ki * stride_qk + (h0 + mi[:, None]) * stride_qh + di[None, :]).to(tl.float32)
    o = tl.load(out_ptr + ki * stride_ok + (h0 + mi[:, None]) * stride_oh + di[None, :]).to(tl.float32)
    do = tl.load(do_ptr + ki * stride_dok + (h0 + mi[:, None]) * stride_doh + di[None, :]).to(tl.float32)
    lse = tl.load(lse_ptr + ki * stride_lk + (h0 + mi) * stride_lh)
    delta = tl.sum(do * o, axis=1)

    dq = tl.zeros((G_MUL, HD), dtype=tl.float32)
    w_base = win_ptr + ki.to(tl.int64) * stride_wk + gi * stride_wg
    dw_base = dwin_ptr + ki.to(tl.int64) * stride_dwk + gi * stride_dwg
    offs_n0 = tl.arange(0, BLOCK_N)

    for start_n in range(0, C2, BLOCK_N):
        offs_n = start_n + offs_n0
        if start_n <= t_lim:
            mask_n = offs_n <= t_lim
            for e in range(cs, ce):
                wwe = tl.load(ww_ptr + e)
                mask_n = mask_n & (offs_n != wwe)
            k = tl.load(w_base + offs_n[:, None] * stride_wn + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(w_base + offs_n[:, None] * stride_wn + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * sm_scale_log2
            p = tl.where(mask_n[None, :], tl.math.exp2(qk - lse[:, None]), 0.0)
            dp = tl.sum(do[:, None, :] * v[None, :, :], axis=2)
            ds = p * (dp - delta[:, None]) * sm_scale
            dq += tl.sum(ds[:, :, None] * k[None, :, :], axis=1)
            if NEED_WIN:
                dk = tl.sum(ds[:, :, None] * q[:, None, :], axis=0)
                dv = tl.sum(p[:, :, None] * do[:, None, :], axis=0)
                tl.store(dw_base + offs_n[:, None] * stride_dwn + di[None, :], dk.to(dwin_ptr.dtype.element_ty))
                tl.store(dw_base + offs_n[:, None] * stride_dwn + HD + di[None, :], dv.to(dwin_ptr.dtype.element_ty))
        elif NEED_WIN:
            z = tl.zeros((BLOCK_N, HD), dtype=dwin_ptr.dtype.element_ty)
            tl.store(dw_base + offs_n[:, None] * stride_dwn + di[None, :], z)
            tl.store(dw_base + offs_n[:, None] * stride_dwn + HD + di[None, :], z)

    for e in range(cs, ce):
        wwe = tl.load(ww_ptr + e)
        if wwe <= t_lim:
            wje = tl.load(wj_ptr + e)
            nb = new_ptr + wje * stride_nk + gi * stride_ng
            kn = tl.load(nb + di).to(tl.float32)
            vn = tl.load(nb + HD + di).to(tl.float32)
            qkn = tl.sum(q * kn[None, :], axis=1) * sm_scale_log2
            pn = tl.math.exp2(qkn - lse)
            dpn = tl.sum(do * vn[None, :], axis=1)
            dsn = pn * (dpn - delta) * sm_scale
            dq += dsn[:, None] * kn[None, :]
            if NEED_NEW:
                dkn = tl.sum(dsn[:, None] * q, axis=0)
                dvn = tl.sum(pn[:, None] * do, axis=0)
                dnb = dnew_ptr + wje * stride_dnk + gi * stride_dng
                tl.atomic_add(dnb + di, dkn, sem="relaxed")
                tl.atomic_add(dnb + HD + di, dvn, sem="relaxed")

    if NEED_Q:
        tl.store(dq_ptr + ki * stride_dqk + (h0 + mi[:, None]) * stride_dqh + di[None, :], dq.to(dq_ptr.dtype.element_ty))


@torch.library.custom_op("slm::rows_sdpa_fwd", mutates_args=())
def _rows_sdpa_fwd_op(
    q: torch.Tensor, win: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    K, H, HD = q.shape
    _, C2, G, _ = win.shape
    out = torch.empty((K, H, HD), dtype=win.dtype, device=q.device)
    lse = torch.empty((K, H), dtype=torch.float32, device=q.device)
    if K == 0:
        return out, lse
    qc = q if q.stride(-1) == 1 else q.contiguous()
    wc = win if win.stride(-1) == 1 else win.contiguous()
    nc = new_kv if new_kv.stride(-1) == 1 else new_kv.contiguous()
    tlim_c = tlim.contiguous()
    bnd_c = bounds.contiguous()
    wj_c = wj.contiguous()
    ww_c = ww.contiguous()
    sm_scale_log2 = (1.0 / math.sqrt(HD)) * _LOG2E
    _rows_sdpa_fwd_kernel[(K, G)](
        qc, wc, nc, tlim_c, bnd_c, wj_c, ww_c, out, lse,
        qc.stride(0), qc.stride(1),
        wc.stride(0), wc.stride(1), wc.stride(2),
        nc.stride(0), nc.stride(1),
        out.stride(0), out.stride(1),
        lse.stride(0), lse.stride(1),
        sm_scale_log2,
        C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_N=64, num_warps=4,
    )
    return out, lse


@_rows_sdpa_fwd_op.register_fake
def _(q, win, new_kv, tlim, bounds, wj, ww):
    K, H, HD = q.shape
    return win.new_empty((K, H, HD)), q.new_empty((K, H), dtype=torch.float32)


@torch.library.custom_op("slm::rows_sdpa_bwd", mutates_args=())
def _rows_sdpa_bwd_op(
    go: torch.Tensor, q: torch.Tensor, win: torch.Tensor, new_kv: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
    need_q: bool, need_win: bool, need_new: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K, H, HD = q.shape
    _, C2, G, _ = win.shape
    dq = torch.empty((K, H, HD), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
    dwin = torch.empty((K, C2, G, 2 * HD), dtype=win.dtype, device=win.device) if need_win else win.new_empty(1)
    dnew_f32 = torch.zeros((K, G, 2 * HD), dtype=torch.float32, device=new_kv.device) if need_new else q.new_empty(1, dtype=torch.float32)
    if K == 0 or not (need_q or need_win or need_new):
        return dq, dwin, (dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1))
    goc = go if go.stride(-1) == 1 else go.contiguous()
    qc = q if q.stride(-1) == 1 else q.contiguous()
    wc = win if win.stride(-1) == 1 else win.contiguous()
    nc = new_kv if new_kv.stride(-1) == 1 else new_kv.contiguous()
    oc = out if out.stride(-1) == 1 else out.contiguous()
    lsec = lse if lse.stride(-1) == 1 else lse.contiguous()
    tlim_c = tlim.contiguous()
    bnd_c = bounds.contiguous()
    wj_c = wj.contiguous()
    ww_c = ww.contiguous()
    sm_scale = 1.0 / math.sqrt(HD)
    _rows_sdpa_bwd_kernel[(K, G)](
        qc, wc, nc, oc, goc, lsec, tlim_c, bnd_c, wj_c, ww_c,
        dq, dwin, dnew_f32,
        qc.stride(0), qc.stride(1),
        wc.stride(0), wc.stride(1), wc.stride(2),
        nc.stride(0), nc.stride(1),
        oc.stride(0), oc.stride(1),
        goc.stride(0), goc.stride(1),
        lsec.stride(0), lsec.stride(1),
        dq.stride(0) if need_q else 0, dq.stride(1) if need_q else 0,
        dwin.stride(0) if need_win else 0, dwin.stride(1) if need_win else 0, dwin.stride(2) if need_win else 0,
        dnew_f32.stride(0) if need_new else 0, dnew_f32.stride(1) if need_new else 0,
        sm_scale, sm_scale * _LOG2E,
        C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_N=64,
        NEED_Q=need_q, NEED_WIN=need_win, NEED_NEW=need_new, num_warps=4,
    )
    return dq, dwin, (dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1))


@_rows_sdpa_bwd_op.register_fake
def _(go, q, win, new_kv, out, lse, tlim, bounds, wj, ww, need_q, need_win, need_new):
    return (
        q.new_empty(q.shape) if need_q else q.new_empty(1),
        win.new_empty(win.shape) if need_win else win.new_empty(1),
        new_kv.new_empty(new_kv.shape) if need_new else new_kv.new_empty(1),
    )


def _setup(ctx, inputs, output):
    q, win, new_kv, tlim, bounds, wj, ww = inputs
    out, lse = output
    ctx.save_for_backward(q, win, new_kv, out, lse, tlim, bounds, wj, ww)


def _bwd(ctx, grad_out, grad_lse):
    q, win, new_kv, out, lse, tlim, bounds, wj, ww = ctx.saved_tensors
    nq, nw, nn = ctx.needs_input_grad[:3]
    dq, dwin, dnew = _rows_sdpa_bwd_op(grad_out, q, win, new_kv, out, lse, tlim, bounds, wj, ww, nq, nw, nn)
    return (dq if nq else None), (dwin if nw else None), (dnew if nn else None), None, None, None, None


_rows_sdpa_fwd_op.register_autograd(_bwd, setup_context=_setup)


def can_rows_sdpa(q: torch.Tensor, win: torch.Tensor, new_kv: torch.Tensor) -> bool:
    if not (q.is_cuda and win.is_cuda and new_kv.is_cuda):
        return False
    if q.dtype not in (torch.bfloat16, torch.float32) or win.dtype not in (torch.bfloat16, torch.float32) or new_kv.dtype != win.dtype:
        return False
    K, H, HD = q.shape
    _, C2, G, two_hd = win.shape
    if two_hd != 2 * HD or C2 < 64 or (C2 % 64) != 0:
        return False
    if HD < 16 or HD > 128 or (HD & (HD - 1)) != 0:
        return False
    if H % G != 0 or (H // G) not in (2, 4, 8):
        return False
    return True


def rows_sdpa_overlay(
    q: torch.Tensor, win: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
) -> torch.Tensor:
    """Zero-copy GQA SDPA over `win (K, 2C, G, 2HD)` with sparse `new_kv (K, G, 2HD)` overrides -> `(K, H, HD)`."""
    out, _ = _rows_sdpa_fwd_op(q, win, new_kv, tlim, bounds, wj, ww)
    return out
