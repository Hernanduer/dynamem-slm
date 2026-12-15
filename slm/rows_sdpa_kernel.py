"""O4: Zero-copy fused Triton GQA SDPA with sparse KV overlay (`slm::rows_sdpa_fwd` / `slm::rows_sdpa_bwd`)
and zero-copy unique-spot indexed GQA SDPA (`slm::rows_sdpa_idx_fwd` / `slm::rows_sdpa_idx_bwd`)
for `SLM._rows_blocks` (`BeyondCGPool` `beyond()`, `_rows_tail`, and `_rows_pass`).

- `rows_sdpa_overlay`: reads dense `(K, 2*C, G, 2*HD)` windows (`BeyondCGPool` static CG pool) with sparse `new_kv` overlay.
- `rows_sdpa_indexed`: reads unique-spot KV tables `(U, G, 2*HD)` via `(K, 2*C)` int32 `back` indices with sparse `new_kv`
  overlay, eliminating ALL `(K, 2*C, G, 2*HD)` window copies in forward and backward (`1.8–7.2 GB` saved on multi-pass
  `_rows_tail` / `beyond` at `chunk=512`), and skipping halted/zero-grad rows in backward.
- Supports `G_MUL = H // G in {1, 2, 4, 8}` (`8Q/8KV`, `4Q/4KV`, `8Q/4KV`, `8Q/2KV`, `8Q/1KV`).
- Registered via `torch.library.custom_op` so `torch.compile(fullgraph=True, dynamic=True)` and CUDA Graphs trace cleanly.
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
    ki_64 = ki.to(tl.int64)
    gi_64 = gi.to(tl.int64)
    t_lim = tl.load(tlim_ptr + ki)
    cs = tl.load(bounds_ptr + ki)
    ce = tl.load(bounds_ptr + ki + 1)

    di = tl.arange(0, HD)
    w_base = win_ptr + ki_64 * stride_wk + gi_64 * stride_wg
    offs_n0 = tl.arange(0, BLOCK_N)

    if G_MUL == 1:
        q = tl.load(q_ptr + ki_64 * stride_qk + gi_64 * stride_qh + di).to(tl.float32)
        m_i = tl.full((), -1e30, dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        acc = tl.zeros((HD,), dtype=tl.float32)

        for start_n in range(0, t_lim + 1, BLOCK_N):
            offs_n = start_n + offs_n0
            mask_n = offs_n <= t_lim
            for e in range(cs, ce):
                wwe = tl.load(ww_ptr + e)
                mask_n = mask_n & (offs_n != wwe)
            offs_n64 = offs_n.to(tl.int64)
            k = tl.load(w_base + offs_n64[:, None] * stride_wn + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(w_base + offs_n64[:, None] * stride_wn + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            qk = tl.sum(q[None, :] * k, axis=1) * sm_scale_log2
            qk = tl.where(mask_n, qk, -1e30)
            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(mask_n, tl.math.exp2(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            if wwe <= t_lim:
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
                kn = tl.load(nb + di).to(tl.float32)
                vn = tl.load(nb + HD + di).to(tl.float32)
                qkn = tl.sum(q * kn, axis=0) * sm_scale_log2
                m_new = tl.maximum(m_i, qkn)
                alpha = tl.math.exp2(m_i - m_new)
                pn = tl.math.exp2(qkn - m_new)
                l_i = l_i * alpha + pn
                acc = acc * alpha + pn * vn
                m_i = m_new

        out = acc * (1.0 / l_i)
        lse = m_i + tl.math.log2(l_i)
        tl.store(out_ptr + ki_64 * stride_ok + gi_64 * stride_oh + di, out.to(out_ptr.dtype.element_ty))
        tl.store(lse_ptr + ki_64 * stride_lk + gi_64 * stride_lh, lse)
    else:
        h0 = gi * G_MUL
        mi = tl.arange(0, G_MUL)
        q = tl.load(q_ptr + ki_64 * stride_qk + (h0 + mi[:, None]).to(tl.int64) * stride_qh + di[None, :]).to(tl.float32)

        m_i = tl.full((G_MUL,), -1e30, dtype=tl.float32)
        l_i = tl.zeros((G_MUL,), dtype=tl.float32)
        acc = tl.zeros((G_MUL, HD), dtype=tl.float32)

        for start_n in range(0, t_lim + 1, BLOCK_N):
            offs_n = start_n + offs_n0
            mask_n = offs_n <= t_lim
            for e in range(cs, ce):
                wwe = tl.load(ww_ptr + e)
                mask_n = mask_n & (offs_n != wwe)
            offs_n64 = offs_n.to(tl.int64)
            k = tl.load(w_base + offs_n64[:, None] * stride_wn + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(w_base + offs_n64[:, None] * stride_wn + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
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
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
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
        tl.store(out_ptr + ki_64 * stride_ok + (h0 + mi[:, None]).to(tl.int64) * stride_oh + di[None, :], out.to(out_ptr.dtype.element_ty))
        tl.store(lse_ptr + ki_64 * stride_lk + (h0 + mi).to(tl.int64) * stride_lh, lse)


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
    ki_64 = ki.to(tl.int64)
    gi_64 = gi.to(tl.int64)
    t_lim = tl.load(tlim_ptr + ki)
    cs = tl.load(bounds_ptr + ki)
    ce = tl.load(bounds_ptr + ki + 1)

    di = tl.arange(0, HD)
    w_base = win_ptr + ki_64 * stride_wk + gi_64 * stride_wg
    dw_base = dwin_ptr + ki_64 * stride_dwk + gi_64 * stride_dwg
    offs_n0 = tl.arange(0, BLOCK_N)

    if G_MUL == 1:
        q = tl.load(q_ptr + ki_64 * stride_qk + gi_64 * stride_qh + di).to(tl.float32)
        o = tl.load(out_ptr + ki_64 * stride_ok + gi_64 * stride_oh + di).to(tl.float32)
        do = tl.load(do_ptr + ki_64 * stride_dok + gi_64 * stride_doh + di).to(tl.float32)
        lse = tl.load(lse_ptr + ki_64 * stride_lk + gi_64 * stride_lh)
        delta = tl.sum(do * o, axis=0)
        dq = tl.zeros((HD,), dtype=tl.float32)

        for start_n in range(0, C2, BLOCK_N):
            offs_n = start_n + offs_n0
            offs_n64 = offs_n.to(tl.int64)
            if start_n <= t_lim:
                mask_n = offs_n <= t_lim
                for e in range(cs, ce):
                    wwe = tl.load(ww_ptr + e)
                    mask_n = mask_n & (offs_n != wwe)
                k = tl.load(w_base + offs_n64[:, None] * stride_wn + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                v = tl.load(w_base + offs_n64[:, None] * stride_wn + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                qk = tl.sum(q[None, :] * k, axis=1) * sm_scale_log2
                p = tl.where(mask_n, tl.math.exp2(qk - lse), 0.0)
                dp = tl.sum(do[None, :] * v, axis=1)
                ds = p * (dp - delta) * sm_scale
                dq += tl.sum(ds[:, None] * k, axis=0)
                if NEED_WIN:
                    dk = ds[:, None] * q[None, :]
                    dv = p[:, None] * do[None, :]
                    tl.store(dw_base + offs_n64[:, None] * stride_dwn + di[None, :], dk.to(dwin_ptr.dtype.element_ty))
                    tl.store(dw_base + offs_n64[:, None] * stride_dwn + HD + di[None, :], dv.to(dwin_ptr.dtype.element_ty))
            elif NEED_WIN:
                z = tl.zeros((BLOCK_N, HD), dtype=dwin_ptr.dtype.element_ty)
                tl.store(dw_base + offs_n64[:, None] * stride_dwn + di[None, :], z)
                tl.store(dw_base + offs_n64[:, None] * stride_dwn + HD + di[None, :], z)

        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            if wwe <= t_lim:
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
                kn = tl.load(nb + di).to(tl.float32)
                vn = tl.load(nb + HD + di).to(tl.float32)
                qkn = tl.sum(q * kn, axis=0) * sm_scale_log2
                pn = tl.math.exp2(qkn - lse)
                dpn = tl.sum(do * vn, axis=0)
                dsn = pn * (dpn - delta) * sm_scale
                dq += dsn * kn
                if NEED_NEW:
                    dkn = dsn * q
                    dvn = pn * do
                    dnb = dnew_ptr + wje * stride_dnk + gi_64 * stride_dng
                    tl.atomic_add(dnb + di, dkn, sem="relaxed")
                    tl.atomic_add(dnb + HD + di, dvn, sem="relaxed")

        if NEED_Q:
            tl.store(dq_ptr + ki_64 * stride_dqk + gi_64 * stride_dqh + di, dq.to(dq_ptr.dtype.element_ty))
    else:
        h0 = gi * G_MUL
        mi = tl.arange(0, G_MUL)

        q = tl.load(q_ptr + ki_64 * stride_qk + (h0 + mi[:, None]).to(tl.int64) * stride_qh + di[None, :]).to(tl.float32)
        o = tl.load(out_ptr + ki_64 * stride_ok + (h0 + mi[:, None]).to(tl.int64) * stride_oh + di[None, :]).to(tl.float32)
        do = tl.load(do_ptr + ki_64 * stride_dok + (h0 + mi[:, None]).to(tl.int64) * stride_doh + di[None, :]).to(tl.float32)
        lse = tl.load(lse_ptr + ki_64 * stride_lk + (h0 + mi).to(tl.int64) * stride_lh)
        delta = tl.sum(do * o, axis=1)

        dq = tl.zeros((G_MUL, HD), dtype=tl.float32)

        for start_n in range(0, C2, BLOCK_N):
            offs_n = start_n + offs_n0
            offs_n64 = offs_n.to(tl.int64)
            if start_n <= t_lim:
                mask_n = offs_n <= t_lim
                for e in range(cs, ce):
                    wwe = tl.load(ww_ptr + e)
                    mask_n = mask_n & (offs_n != wwe)
                k = tl.load(w_base + offs_n64[:, None] * stride_wn + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                v = tl.load(w_base + offs_n64[:, None] * stride_wn + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
                qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * sm_scale_log2
                p = tl.where(mask_n[None, :], tl.math.exp2(qk - lse[:, None]), 0.0)
                dp = tl.sum(do[:, None, :] * v[None, :, :], axis=2)
                ds = p * (dp - delta[:, None]) * sm_scale
                dq += tl.sum(ds[:, :, None] * k[None, :, :], axis=1)
                if NEED_WIN:
                    dk = tl.sum(ds[:, :, None] * q[:, None, :], axis=0)
                    dv = tl.sum(p[:, :, None] * do[:, None, :], axis=0)
                    tl.store(dw_base + offs_n64[:, None] * stride_dwn + di[None, :], dk.to(dwin_ptr.dtype.element_ty))
                    tl.store(dw_base + offs_n64[:, None] * stride_dwn + HD + di[None, :], dv.to(dwin_ptr.dtype.element_ty))
            elif NEED_WIN:
                z = tl.zeros((BLOCK_N, HD), dtype=dwin_ptr.dtype.element_ty)
                tl.store(dw_base + offs_n64[:, None] * stride_dwn + di[None, :], z)
                tl.store(dw_base + offs_n64[:, None] * stride_dwn + HD + di[None, :], z)

        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            if wwe <= t_lim:
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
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
                    dnb = dnew_ptr + wje * stride_dnk + gi_64 * stride_dng
                    tl.atomic_add(dnb + di, dkn, sem="relaxed")
                    tl.atomic_add(dnb + HD + di, dvn, sem="relaxed")

        if NEED_Q:
            tl.store(dq_ptr + ki_64 * stride_dqk + (h0 + mi[:, None]).to(tl.int64) * stride_dqh + di[None, :], dq.to(dq_ptr.dtype.element_ty))


@triton.jit
def _rows_sdpa_idx_fwd_kernel(
    q_ptr, kv_ptr, back_ptr, new_ptr, tlim_ptr, bounds_ptr, wj_ptr, ww_ptr, out_ptr, lse_ptr,
    stride_qk, stride_qh,
    stride_ku, stride_kg,
    stride_bk,
    stride_nk, stride_ng,
    stride_ok, stride_oh,
    stride_lk, stride_lh,
    sm_scale_log2,
    C2: tl.constexpr, H: tl.constexpr, G: tl.constexpr, G_MUL: tl.constexpr, HD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    ki = tl.program_id(0)
    gi = tl.program_id(1)
    ki_64 = ki.to(tl.int64)
    gi_64 = gi.to(tl.int64)
    t_lim = tl.load(tlim_ptr + ki)
    cs = tl.load(bounds_ptr + ki)
    ce = tl.load(bounds_ptr + ki + 1)

    di = tl.arange(0, HD)
    kv_base = kv_ptr + gi_64 * stride_kg
    b_base = back_ptr + ki_64 * stride_bk
    offs_n0 = tl.arange(0, BLOCK_N)

    if G_MUL == 1:
        q = tl.load(q_ptr + ki_64 * stride_qk + gi_64 * stride_qh + di).to(tl.float32)
        m_i = tl.full((), -1e30, dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        acc = tl.zeros((HD,), dtype=tl.float32)

        for start_n in range(0, t_lim + 1, BLOCK_N):
            offs_n = start_n + offs_n0
            mask_n = offs_n <= t_lim
            for e in range(cs, ce):
                wwe = tl.load(ww_ptr + e)
                mask_n = mask_n & (offs_n != wwe)
            u_idx = tl.load(b_base + offs_n, mask=mask_n, other=0).to(tl.int64)
            k = tl.load(kv_base + u_idx[:, None] * stride_ku + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(kv_base + u_idx[:, None] * stride_ku + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            qk = tl.sum(q[None, :] * k, axis=1) * sm_scale_log2
            qk = tl.where(mask_n, qk, -1e30)
            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(mask_n, tl.math.exp2(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            if wwe <= t_lim:
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
                kn = tl.load(nb + di).to(tl.float32)
                vn = tl.load(nb + HD + di).to(tl.float32)
                qkn = tl.sum(q * kn, axis=0) * sm_scale_log2
                m_new = tl.maximum(m_i, qkn)
                alpha = tl.math.exp2(m_i - m_new)
                pn = tl.math.exp2(qkn - m_new)
                l_i = l_i * alpha + pn
                acc = acc * alpha + pn * vn
                m_i = m_new

        out = acc * (1.0 / l_i)
        lse = m_i + tl.math.log2(l_i)
        tl.store(out_ptr + ki_64 * stride_ok + gi_64 * stride_oh + di, out.to(out_ptr.dtype.element_ty))
        tl.store(lse_ptr + ki_64 * stride_lk + gi_64 * stride_lh, lse)
    else:
        h0 = gi * G_MUL
        mi = tl.arange(0, G_MUL)
        q = tl.load(q_ptr + ki_64 * stride_qk + (h0 + mi[:, None]).to(tl.int64) * stride_qh + di[None, :]).to(tl.float32)

        m_i = tl.full((G_MUL,), -1e30, dtype=tl.float32)
        l_i = tl.zeros((G_MUL,), dtype=tl.float32)
        acc = tl.zeros((G_MUL, HD), dtype=tl.float32)

        for start_n in range(0, t_lim + 1, BLOCK_N):
            offs_n = start_n + offs_n0
            mask_n = offs_n <= t_lim
            for e in range(cs, ce):
                wwe = tl.load(ww_ptr + e)
                mask_n = mask_n & (offs_n != wwe)
            u_idx = tl.load(b_base + offs_n, mask=mask_n, other=0).to(tl.int64)
            k = tl.load(kv_base + u_idx[:, None] * stride_ku + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(kv_base + u_idx[:, None] * stride_ku + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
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
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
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
        tl.store(out_ptr + ki_64 * stride_ok + (h0 + mi[:, None]).to(tl.int64) * stride_oh + di[None, :], out.to(out_ptr.dtype.element_ty))
        tl.store(lse_ptr + ki_64 * stride_lk + (h0 + mi).to(tl.int64) * stride_lh, lse)


@triton.jit
def _rows_sdpa_idx_bwd_kernel(
    q_ptr, kv_ptr, back_ptr, new_ptr, out_ptr, do_ptr, lse_ptr, tlim_ptr, bounds_ptr, wj_ptr, ww_ptr,
    dq_ptr, dkv_ptr, dnew_ptr,
    stride_qk, stride_qh,
    stride_ku, stride_kg,
    stride_bk,
    stride_nk, stride_ng,
    stride_ok, stride_oh,
    stride_dok, stride_doh,
    stride_lk, stride_lh,
    stride_dqk, stride_dqh,
    stride_dku, stride_dkg,
    stride_dnk, stride_dng,
    sm_scale, sm_scale_log2,
    C2: tl.constexpr, H: tl.constexpr, G: tl.constexpr, G_MUL: tl.constexpr, HD: tl.constexpr,
    BLOCK_N: tl.constexpr, NEED_Q: tl.constexpr, NEED_KV: tl.constexpr, NEED_NEW: tl.constexpr,
):
    ki = tl.program_id(0)
    gi = tl.program_id(1)
    ki_64 = ki.to(tl.int64)
    gi_64 = gi.to(tl.int64)
    di = tl.arange(0, HD)

    if G_MUL == 1:
        do = tl.load(do_ptr + ki_64 * stride_dok + gi_64 * stride_doh + di).to(tl.float32)
        if tl.sum((do != 0.0).to(tl.int32)) == 0:
            if NEED_Q:
                tl.store(dq_ptr + ki_64 * stride_dqk + gi_64 * stride_dqh + di, tl.zeros((HD,), dtype=dq_ptr.dtype.element_ty))
            return

        t_lim = tl.load(tlim_ptr + ki)
        cs = tl.load(bounds_ptr + ki)
        ce = tl.load(bounds_ptr + ki + 1)
        q = tl.load(q_ptr + ki_64 * stride_qk + gi_64 * stride_qh + di).to(tl.float32)
        o = tl.load(out_ptr + ki_64 * stride_ok + gi_64 * stride_oh + di).to(tl.float32)
        lse = tl.load(lse_ptr + ki_64 * stride_lk + gi_64 * stride_lh)
        delta = tl.sum(do * o, axis=0)

        dq = tl.zeros((HD,), dtype=tl.float32)
        kv_base = kv_ptr + gi_64 * stride_kg
        dkv_base = dkv_ptr + gi_64 * stride_dkg
        b_base = back_ptr + ki_64 * stride_bk
        offs_n0 = tl.arange(0, BLOCK_N)

        for start_n in range(0, t_lim + 1, BLOCK_N):
            offs_n = start_n + offs_n0
            mask_n = offs_n <= t_lim
            for e in range(cs, ce):
                wwe = tl.load(ww_ptr + e)
                mask_n = mask_n & (offs_n != wwe)
            u_idx = tl.load(b_base + offs_n, mask=mask_n, other=0).to(tl.int64)
            k = tl.load(kv_base + u_idx[:, None] * stride_ku + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(kv_base + u_idx[:, None] * stride_ku + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            qk = tl.sum(q[None, :] * k, axis=1) * sm_scale_log2
            p = tl.where(mask_n, tl.math.exp2(qk - lse), 0.0)
            dp = tl.sum(do[None, :] * v, axis=1)
            ds = p * (dp - delta) * sm_scale
            dq += tl.sum(ds[:, None] * k, axis=0)
            if NEED_KV:
                dk = ds[:, None] * q[None, :]
                dv = p[:, None] * do[None, :]
                tl.atomic_add(dkv_base + u_idx[:, None] * stride_dku + di[None, :], dk, mask=mask_n[:, None], sem="relaxed")
                tl.atomic_add(dkv_base + u_idx[:, None] * stride_dku + HD + di[None, :], dv, mask=mask_n[:, None], sem="relaxed")

        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            if wwe <= t_lim:
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
                kn = tl.load(nb + di).to(tl.float32)
                vn = tl.load(nb + HD + di).to(tl.float32)
                qkn = tl.sum(q * kn, axis=0) * sm_scale_log2
                pn = tl.math.exp2(qkn - lse)
                dpn = tl.sum(do * vn, axis=0)
                dsn = pn * (dpn - delta) * sm_scale
                dq += dsn * kn
                if NEED_NEW:
                    dkn = dsn * q
                    dvn = pn * do
                    dnb = dnew_ptr + wje * stride_dnk + gi_64 * stride_dng
                    tl.atomic_add(dnb + di, dkn, sem="relaxed")
                    tl.atomic_add(dnb + HD + di, dvn, sem="relaxed")

        if NEED_Q:
            tl.store(dq_ptr + ki_64 * stride_dqk + gi_64 * stride_dqh + di, dq.to(dq_ptr.dtype.element_ty))
    else:
        h0 = gi * G_MUL
        mi = tl.arange(0, G_MUL)
        do = tl.load(do_ptr + ki_64 * stride_dok + (h0 + mi[:, None]).to(tl.int64) * stride_doh + di[None, :]).to(tl.float32)
        if tl.sum((do != 0.0).to(tl.int32)) == 0:
            if NEED_Q:
                tl.store(dq_ptr + ki_64 * stride_dqk + (h0 + mi[:, None]).to(tl.int64) * stride_dqh + di[None, :], tl.zeros((G_MUL, HD), dtype=dq_ptr.dtype.element_ty))
            return

        t_lim = tl.load(tlim_ptr + ki)
        cs = tl.load(bounds_ptr + ki)
        ce = tl.load(bounds_ptr + ki + 1)
        q = tl.load(q_ptr + ki_64 * stride_qk + (h0 + mi[:, None]).to(tl.int64) * stride_qh + di[None, :]).to(tl.float32)
        o = tl.load(out_ptr + ki_64 * stride_ok + (h0 + mi[:, None]).to(tl.int64) * stride_oh + di[None, :]).to(tl.float32)
        lse = tl.load(lse_ptr + ki_64 * stride_lk + (h0 + mi).to(tl.int64) * stride_lh)
        delta = tl.sum(do * o, axis=1)

        dq = tl.zeros((G_MUL, HD), dtype=tl.float32)
        kv_base = kv_ptr + gi_64 * stride_kg
        dkv_base = dkv_ptr + gi_64 * stride_dkg
        b_base = back_ptr + ki_64 * stride_bk
        offs_n0 = tl.arange(0, BLOCK_N)

        for start_n in range(0, t_lim + 1, BLOCK_N):
            offs_n = start_n + offs_n0
            mask_n = offs_n <= t_lim
            for e in range(cs, ce):
                wwe = tl.load(ww_ptr + e)
                mask_n = mask_n & (offs_n != wwe)
            u_idx = tl.load(b_base + offs_n, mask=mask_n, other=0).to(tl.int64)
            k = tl.load(kv_base + u_idx[:, None] * stride_ku + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            v = tl.load(kv_base + u_idx[:, None] * stride_ku + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * sm_scale_log2
            p = tl.where(mask_n[None, :], tl.math.exp2(qk - lse[:, None]), 0.0)
            dp = tl.sum(do[:, None, :] * v[None, :, :], axis=2)
            ds = p * (dp - delta[:, None]) * sm_scale
            dq += tl.sum(ds[:, :, None] * k[None, :, :], axis=1)
            if NEED_KV:
                dk = tl.sum(ds[:, :, None] * q[:, None, :], axis=0)
                dv = tl.sum(p[:, :, None] * do[:, None, :], axis=0)
                tl.atomic_add(dkv_base + u_idx[:, None] * stride_dku + di[None, :], dk, mask=mask_n[:, None], sem="relaxed")
                tl.atomic_add(dkv_base + u_idx[:, None] * stride_dku + HD + di[None, :], dv, mask=mask_n[:, None], sem="relaxed")

        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            if wwe <= t_lim:
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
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
                    dnb = dnew_ptr + wje * stride_dnk + gi_64 * stride_dng
                    tl.atomic_add(dnb + di, dkn, sem="relaxed")
                    tl.atomic_add(dnb + HD + di, dvn, sem="relaxed")

        if NEED_Q:
            tl.store(dq_ptr + ki_64 * stride_dqk + (h0 + mi[:, None]).to(tl.int64) * stride_dqh + di[None, :], dq.to(dq_ptr.dtype.element_ty))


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


def _launch_rows_sdpa_idx_fwd(
    q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    K, H, HD = q.shape
    _, G, _ = kv_u.shape
    _, C2 = back.shape
    out = torch.empty((K, H, HD), dtype=kv_u.dtype, device=q.device)
    lse = torch.empty((K, H), dtype=torch.float32, device=q.device)
    if K == 0:
        return out, lse
    qc = q if q.stride(-1) == 1 else q.contiguous()
    kvc = kv_u if kv_u.stride(-1) == 1 else kv_u.contiguous()
    bc = back if (back.stride(-1) == 1 and back.dtype == torch.int32) else back.to(torch.int32).contiguous()
    nc = new_kv if new_kv.stride(-1) == 1 else new_kv.contiguous()
    tlim_c = tlim.contiguous()
    bnd_c = bounds.contiguous()
    wj_c = wj.contiguous()
    ww_c = ww.contiguous()
    sm_scale_log2 = (1.0 / math.sqrt(HD)) * _LOG2E
    _rows_sdpa_idx_fwd_kernel[(K, G)](
        qc, kvc, bc, nc, tlim_c, bnd_c, wj_c, ww_c, out, lse,
        qc.stride(0), qc.stride(1),
        kvc.stride(0), kvc.stride(1),
        bc.stride(0),
        nc.stride(0), nc.stride(1),
        out.stride(0), out.stride(1),
        lse.stride(0), lse.stride(1),
        sm_scale_log2,
        C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_N=64, num_warps=4,
    )
    return out, lse


@torch.library.custom_op("slm::rows_sdpa_idx_fwd", mutates_args=())
def _rows_sdpa_idx_fwd_op(
    q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_rows_sdpa_idx_fwd(q, kv_u, back, new_kv, tlim, bounds, wj, ww)


@_rows_sdpa_idx_fwd_op.register_fake
def _(q, kv_u, back, new_kv, tlim, bounds, wj, ww):
    K, H, HD = q.shape
    return kv_u.new_empty((K, H, HD)), q.new_empty((K, H), dtype=torch.float32)


@torch.library.custom_op("slm::rows_sdpa_idx_bwd", mutates_args=())
def _rows_sdpa_idx_bwd_op(
    go: torch.Tensor, q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
    need_q: bool, need_kv: bool, need_new: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K, H, HD = q.shape
    U, G, _ = kv_u.shape
    _, C2 = back.shape
    dq = torch.empty((K, H, HD), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
    # Head-major (G, U, 2*HD) transposed to (U, G, 2*HD): zero cross-head cache-line false sharing on atomics.
    dkv_buf = torch.zeros((G, U, 2 * HD), dtype=torch.float32, device=kv_u.device) if need_kv else q.new_empty(1, dtype=torch.float32)
    dkv_f32 = dkv_buf.transpose(0, 1) if need_kv else dkv_buf
    dnew_f32 = torch.zeros((K, G, 2 * HD), dtype=torch.float32, device=new_kv.device) if need_new else q.new_empty(1, dtype=torch.float32)
    if K == 0 or not (need_q or need_kv or need_new):
        return (
            dq,
            dkv_f32.to(dtype=kv_u.dtype, memory_format=torch.contiguous_format) if need_kv else kv_u.new_empty(1),
            dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1),
        )
    goc = go if go.stride(-1) == 1 else go.contiguous()
    qc = q if q.stride(-1) == 1 else q.contiguous()
    kvc = kv_u if kv_u.stride(-1) == 1 else kv_u.contiguous()
    bc = back if (back.stride(-1) == 1 and back.dtype == torch.int32) else back.to(torch.int32).contiguous()
    nc = new_kv if new_kv.stride(-1) == 1 else new_kv.contiguous()
    oc = out if out.stride(-1) == 1 else out.contiguous()
    lsec = lse if lse.stride(-1) == 1 else lse.contiguous()
    tlim_c = tlim.contiguous()
    bnd_c = bounds.contiguous()
    wj_c = wj.contiguous()
    ww_c = ww.contiguous()
    sm_scale = 1.0 / math.sqrt(HD)
    _rows_sdpa_idx_bwd_kernel[(K, G)](
        qc, kvc, bc, nc, oc, goc, lsec, tlim_c, bnd_c, wj_c, ww_c,
        dq, dkv_f32, dnew_f32,
        qc.stride(0), qc.stride(1),
        kvc.stride(0), kvc.stride(1),
        bc.stride(0),
        nc.stride(0), nc.stride(1),
        oc.stride(0), oc.stride(1),
        goc.stride(0), goc.stride(1),
        lsec.stride(0), lsec.stride(1),
        dq.stride(0) if need_q else 0, dq.stride(1) if need_q else 0,
        dkv_f32.stride(0) if need_kv else 0, dkv_f32.stride(1) if need_kv else 0,
        dnew_f32.stride(0) if need_new else 0, dnew_f32.stride(1) if need_new else 0,
        sm_scale, sm_scale * _LOG2E,
        C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_N=64,
        NEED_Q=need_q, NEED_KV=need_kv, NEED_NEW=need_new, num_warps=4,
    )
    return (
        dq,
        dkv_f32.to(dtype=kv_u.dtype, memory_format=torch.contiguous_format) if need_kv else kv_u.new_empty(1),
        dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1),
    )


@_rows_sdpa_idx_bwd_op.register_fake
def _(go, q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww, need_q, need_kv, need_new):
    return (
        q.new_empty(q.shape) if need_q else q.new_empty(1),
        kv_u.new_empty(kv_u.shape) if need_kv else kv_u.new_empty(1),
        new_kv.new_empty(new_kv.shape) if need_new else new_kv.new_empty(1),
    )


def _idx_setup(ctx, inputs, output):
    q, kv_u, back, new_kv, tlim, bounds, wj, ww = inputs
    out, lse = output
    ctx.save_for_backward(q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww)


def _idx_bwd(ctx, grad_out, grad_lse):
    q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww = ctx.saved_tensors
    nq, nk, nn = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[3]
    dq, dkv, dnew = _rows_sdpa_idx_bwd_op(grad_out, q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww, nq, nk, nn)
    return (dq if nq else None), (dkv if nk else None), None, (dnew if nn else None), None, None, None, None


_rows_sdpa_idx_fwd_op.register_autograd(_idx_bwd, setup_context=_idx_setup)


# ---- Shared FP32 `dkv_u` accumulator across multi-pass `beyond()` / `_rows_tail` reads ----
# Eliminates 51x 75 MB `aten::fill_` + `aten::copy_` + `aten::add_` per Stage-2 task micro-batch
# by lazily allocating ONE head-major `(G, U, 2*HD)` fp32 buffer per unique `kv_u` on first backward
# hit, atomic-adding every pass directly into it, and transposing+casting ONCE in `_SharedRowsKV.backward`.
_ROWS_KV_BUCKETS = {}
_ROWS_KV_NEXT_ID = [0]


class _DropRowsKVBucket:
    __slots__ = ("bid",)

    def __init__(self, bid):
        self.bid = bid

    def __del__(self):
        _ROWS_KV_BUCKETS.pop(self.bid, None)


class _SharedRowsKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv_u):
        bid = _ROWS_KV_NEXT_ID[0]
        _ROWS_KV_NEXT_ID[0] += 1
        _ROWS_KV_BUCKETS[bid] = [None]
        ctx.bid = bid
        ctx._drop = _DropRowsKVBucket(bid)
        ctx.kv_dtype = kv_u.dtype
        return kv_u.new_zeros(()), torch.tensor(bid, dtype=torch.int64, device="cpu")

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _, __):
        slot = _ROWS_KV_BUCKETS.get(ctx.bid)
        if slot is None or slot[0] is None:
            return None
        dkv_buf = slot[0]
        slot[0] = None
        return dkv_buf.transpose(0, 1).to(dtype=ctx.kv_dtype, memory_format=torch.contiguous_format)


def rows_sdpa_shared(kv_u: torch.Tensor):
    """Wrap a unique-spot `kv_u (U, G, 2*HD)` table for shared multi-pass fp32 backward accumulation -> `(token, bid)` or None."""
    if not (torch.is_grad_enabled() and kv_u.requires_grad):
        return None
    return _SharedRowsKV.apply(kv_u)


@torch.library.custom_op("slm::rows_sdpa_idx_shared_fwd", mutates_args=())
def _rows_sdpa_idx_shared_fwd_op(
    q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
    token: torch.Tensor, bid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_rows_sdpa_idx_fwd(q, kv_u, back, new_kv, tlim, bounds, wj, ww)


@_rows_sdpa_idx_shared_fwd_op.register_fake
def _(q, kv_u, back, new_kv, tlim, bounds, wj, ww, token, bid):
    K, H, HD = q.shape
    return kv_u.new_empty((K, H, HD)), q.new_empty((K, H), dtype=torch.float32)


@torch.library.custom_op("slm::rows_sdpa_idx_shared_bwd", mutates_args=())
def _rows_sdpa_idx_shared_bwd_op(
    go: torch.Tensor, q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor, bid: torch.Tensor,
    need_q: bool, need_kv: bool, need_new: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K, H, HD = q.shape
    U, G, _ = kv_u.shape
    _, C2 = back.shape
    dq = torch.empty((K, H, HD), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
    dnew_f32 = torch.zeros((K, G, 2 * HD), dtype=torch.float32, device=new_kv.device) if need_new else q.new_empty(1, dtype=torch.float32)
    tok_g = q.new_zeros(())
    if K == 0 or not (need_q or need_kv or need_new):
        return dq, (dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1)), tok_g
    if need_kv:
        slot = _ROWS_KV_BUCKETS.get(int(bid.item()))
        if slot is not None:
            dkv_buf = slot[0]
            if dkv_buf is None:
                dkv_buf = torch.zeros((G, U, 2 * HD), dtype=torch.float32, device=kv_u.device)
                slot[0] = dkv_buf
            dkv_f32 = dkv_buf.transpose(0, 1)
        else:
            need_kv = False
            dkv_f32 = q.new_empty(1, dtype=torch.float32)
    else:
        dkv_f32 = q.new_empty(1, dtype=torch.float32)
    goc = go if go.stride(-1) == 1 else go.contiguous()
    qc = q if q.stride(-1) == 1 else q.contiguous()
    kvc = kv_u if kv_u.stride(-1) == 1 else kv_u.contiguous()
    bc = back if (back.stride(-1) == 1 and back.dtype == torch.int32) else back.to(torch.int32).contiguous()
    nc = new_kv if new_kv.stride(-1) == 1 else new_kv.contiguous()
    oc = out if out.stride(-1) == 1 else out.contiguous()
    lsec = lse if lse.stride(-1) == 1 else lse.contiguous()
    tlim_c = tlim.contiguous()
    bnd_c = bounds.contiguous()
    wj_c = wj.contiguous()
    ww_c = ww.contiguous()
    sm_scale = 1.0 / math.sqrt(HD)
    _rows_sdpa_idx_bwd_kernel[(K, G)](
        qc, kvc, bc, nc, oc, goc, lsec, tlim_c, bnd_c, wj_c, ww_c,
        dq, dkv_f32, dnew_f32,
        qc.stride(0), qc.stride(1),
        kvc.stride(0), kvc.stride(1),
        bc.stride(0),
        nc.stride(0), nc.stride(1),
        oc.stride(0), oc.stride(1),
        goc.stride(0), goc.stride(1),
        lsec.stride(0), lsec.stride(1),
        dq.stride(0) if need_q else 0, dq.stride(1) if need_q else 0,
        dkv_f32.stride(0) if need_kv else 0, dkv_f32.stride(1) if need_kv else 0,
        dnew_f32.stride(0) if need_new else 0, dnew_f32.stride(1) if need_new else 0,
        sm_scale, sm_scale * _LOG2E,
        C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_N=64,
        NEED_Q=need_q, NEED_KV=need_kv, NEED_NEW=need_new, num_warps=4,
    )
    return dq, (dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1)), tok_g


@_rows_sdpa_idx_shared_bwd_op.register_fake
def _(go, q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww, bid, need_q, need_kv, need_new):
    return (
        q.new_empty(q.shape) if need_q else q.new_empty(1),
        new_kv.new_empty(new_kv.shape) if need_new else new_kv.new_empty(1),
        q.new_empty(()),
    )


def _idx_shared_setup(ctx, inputs, output):
    q, kv_u, back, new_kv, tlim, bounds, wj, ww, token, bid = inputs
    out, lse = output
    ctx.save_for_backward(q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww, bid)


def _idx_shared_bwd(ctx, grad_out, grad_lse):
    q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww, bid = ctx.saved_tensors
    nq, nn, nt = ctx.needs_input_grad[0], ctx.needs_input_grad[3], ctx.needs_input_grad[8]
    dq, dnew, tok_g = _rows_sdpa_idx_shared_bwd_op(grad_out, q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww, bid, nq, nt, nn)
    return (dq if nq else None), None, None, (dnew if nn else None), None, None, None, None, (tok_g if nt else None), None


_rows_sdpa_idx_shared_fwd_op.register_autograd(_idx_shared_bwd, setup_context=_idx_shared_setup)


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
    if H % G != 0 or (H // G) not in (1, 2, 4, 8):
        return False
    return True


def can_rows_sdpa_idx(q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor) -> bool:
    if not (q.is_cuda and kv_u.is_cuda and back.is_cuda and new_kv.is_cuda):
        return False
    if q.dtype not in (torch.bfloat16, torch.float32) or kv_u.dtype not in (torch.bfloat16, torch.float32) or new_kv.dtype != kv_u.dtype:
        return False
    if back.ndim != 2 or kv_u.ndim != 3 or back.dtype not in (torch.int32, torch.int64):
        return False
    K, H, HD = q.shape
    _, G, two_hd = kv_u.shape
    Kb, C2 = back.shape
    if Kb != K or two_hd != 2 * HD or C2 < 64 or (C2 % 64) != 0:
        return False
    if HD < 16 or HD > 128 or (HD & (HD - 1)) != 0:
        return False
    if H % G != 0 or (H // G) not in (1, 2, 4, 8):
        return False
    return True


def rows_sdpa_overlay(
    q: torch.Tensor, win: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
) -> torch.Tensor:
    """Zero-copy GQA SDPA over `win (K, 2C, G, 2HD)` with sparse `new_kv (K, G, 2HD)` overrides -> `(K, H, HD)`."""
    out, _ = _rows_sdpa_fwd_op(q, win, new_kv, tlim, bounds, wj, ww)
    return out


def rows_sdpa_indexed(
    q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
    shared_kv=None,
) -> torch.Tensor:
    """Zero-copy indexed GQA SDPA over unique-spot `kv_u (U, G, 2HD)` via `back (K, 2C)` int32 indices with sparse `new_kv (K, G, 2HD)` overrides -> `(K, H, HD)`."""
    if shared_kv is not None:
        token, bid = shared_kv
        out, _ = _rows_sdpa_idx_shared_fwd_op(q, kv_u.detach(), back, new_kv, tlim, bounds, wj, ww, token, bid)
        return out
    out, _ = _rows_sdpa_idx_fwd_op(q, kv_u, back, new_kv, tlim, bounds, wj, ww)
    return out
