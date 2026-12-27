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

from .shared_bwd import BucketRegistry
from .triton_util import cur_stream, dev_idx, run_ck, s_sig

_LOG2E = 1.4426950408889634
_GRP_MAX_G = 128
_GRP_BQ = 16
_GRP_BN = 64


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
    t_raw = tl.load(tlim_ptr + ki)
    t_start = t_raw >> 16
    t_lim = t_raw & 0xFFFF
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

        for start_n in range(t_start, t_lim + 1, BLOCK_N):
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
            if (wwe >= t_start) & (wwe <= t_lim):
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

        for start_n in range(t_start, t_lim + 1, BLOCK_N):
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
            if (wwe >= t_start) & (wwe <= t_lim):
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
    t_raw = tl.load(tlim_ptr + ki)
    t_start = t_raw >> 16
    t_lim = t_raw & 0xFFFF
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
            if (start_n <= t_lim) & (start_n + BLOCK_N > t_start):
                mask_n = (offs_n >= t_start) & (offs_n <= t_lim)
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
            if (wwe >= t_start) & (wwe <= t_lim):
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
            if (start_n <= t_lim) & (start_n + BLOCK_N > t_start):
                mask_n = (offs_n >= t_start) & (offs_n <= t_lim)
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
            if (wwe >= t_start) & (wwe <= t_lim):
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
    t_raw = tl.load(tlim_ptr + ki)
    t_start = t_raw >> 16
    t_lim = t_raw & 0xFFFF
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

        for start_n in range(t_start, t_lim + 1, BLOCK_N):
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
            if (wwe >= t_start) & (wwe <= t_lim):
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

        for start_n in range(t_start, t_lim + 1, BLOCK_N):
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
            if (wwe >= t_start) & (wwe <= t_lim):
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

        t_raw = tl.load(tlim_ptr + ki)
        t_start = t_raw >> 16
        t_lim = t_raw & 0xFFFF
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

        for start_n in range(t_start, t_lim + 1, BLOCK_N):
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
            if (wwe >= t_start) & (wwe <= t_lim):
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

        t_raw = tl.load(tlim_ptr + ki)
        t_start = t_raw >> 16
        t_lim = t_raw & 0xFFFF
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

        for start_n in range(t_start, t_lim + 1, BLOCK_N):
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
            if (wwe >= t_start) & (wwe <= t_lim):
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


def _pick_idx_split_n(K: int, G: int, C2: int, block_n: int) -> int:
    """Choose static CUDA-Graph-safe Split-N factor so small-K GQA `rows_sdpa_idx` saturates high-SM GPUs."""
    n_tiles = C2 // block_n
    kg = K * G
    for s, cap in ((8, 64), (4, 128), (2, 256)):
        if kg <= cap and n_tiles >= s and (n_tiles % s) == 0:
            return s
    return 1


@triton.jit
def _rows_sdpa_idx_tc_fwd_kernel(
    q_ptr, kv_ptr, back_ptr, new_ptr, tlim_ptr, bounds_ptr, wj_ptr, ww_ptr,
    out_ptr, lse_ptr, part_m_ptr, part_l_ptr, part_acc_ptr,
    stride_qk, stride_qh,
    stride_ku, stride_kg,
    stride_bk,
    stride_nk, stride_ng,
    stride_ok, stride_oh,
    stride_lk, stride_lh,
    sm_scale_log2,
    C2: tl.constexpr, H: tl.constexpr, G: tl.constexpr, G_MUL: tl.constexpr, HD: tl.constexpr,
    BLOCK_N: tl.constexpr, SPLIT_N: tl.constexpr, USE_BF16: tl.constexpr,
):
    """Tensor-Core Split-N indexed GQA SDPA forward: pads `G_MUL` heads into 16xHD `tl.dot` tiles
    (eliminating `(G_MUL, BLOCK_N, HD)` 3D FP32 register spilling) and splits `C2` across `SPLIT_N` CTAs."""
    ki = tl.program_id(0)
    gi = tl.program_id(1)
    sn = tl.program_id(2)
    ki_64 = ki.to(tl.int64)
    gi_64 = gi.to(tl.int64)
    h0 = gi * G_MUL
    mi = tl.arange(0, 16)
    m_valid = mi < G_MUL
    di = tl.arange(0, HD)

    t_raw = tl.load(tlim_ptr + ki)
    t_start = t_raw >> 16
    t_lim = t_raw & 0xFFFF
    split_len: tl.constexpr = C2 // SPLIT_N
    split_start = sn * split_len
    split_end = split_start + split_len

    if SPLIT_N > 1:
        if (sn > 0) & ((split_start > t_lim) | (split_end <= t_start)):
            base_ml = (ki_64 * H + (h0 + mi).to(tl.int64)) * SPLIT_N + sn
            tl.store(part_m_ptr + base_ml, tl.full((16,), -1e30, dtype=tl.float32), mask=m_valid)
            tl.store(part_l_ptr + base_ml, tl.zeros((16,), dtype=tl.float32), mask=m_valid)
            return

    cs = tl.load(bounds_ptr + ki)
    ce = tl.load(bounds_ptr + ki + 1)
    q_raw = tl.load(
        q_ptr + ki_64 * stride_qk + (h0 + mi[:, None]).to(tl.int64) * stride_qh + di[None, :],
        mask=m_valid[:, None], other=0.0,
    )
    q_f32 = q_raw.to(tl.float32)
    q_dot = q_raw.to(tl.bfloat16) if USE_BF16 else q_f32

    m_i = tl.full((16,), -1e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, HD), dtype=tl.float32)

    kv_base = kv_ptr + gi_64 * stride_kg
    b_base = back_ptr + ki_64 * stride_bk
    offs_n0 = tl.arange(0, BLOCK_N)
    loop_start = tl.maximum(split_start, t_start)
    loop_end = tl.minimum(split_end, t_lim + 1)

    for start_n in range(loop_start, loop_end, BLOCK_N):
        offs_n = start_n + offs_n0
        mask_n = (offs_n >= t_start) & (offs_n <= t_lim) & (offs_n < split_end)
        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            mask_n = mask_n & (offs_n != wwe)
        u_idx = tl.load(b_base + offs_n, mask=mask_n, other=0).to(tl.int64)
        k_raw = tl.load(kv_base + u_idx[:, None] * stride_ku + di[None, :], mask=mask_n[:, None], other=0.0)
        v_raw = tl.load(kv_base + u_idx[:, None] * stride_ku + HD + di[None, :], mask=mask_n[:, None], other=0.0)
        if USE_BF16:
            k_dot = k_raw.to(tl.bfloat16)
            v_dot = v_raw.to(tl.bfloat16)
            qk = tl.dot(q_dot, tl.trans(k_dot)) * sm_scale_log2
        else:
            k_dot = k_raw.to(tl.float32)
            v_dot = v_raw.to(tl.float32)
            qk = tl.dot(q_dot, tl.trans(k_dot), input_precision="ieee") * sm_scale_log2
        valid_mn = m_valid[:, None] & mask_n[None, :]
        qk = tl.where(valid_mn, qk, -1e30)
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.where(valid_mn, tl.math.exp2(qk - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        if USE_BF16:
            acc = tl.dot(p.to(tl.bfloat16), v_dot, acc)
        else:
            acc = tl.dot(p, v_dot, acc, input_precision="ieee")
        m_i = m_new

    if sn == 0:
        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            if (wwe >= t_start) & (wwe <= t_lim):
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
                kn = tl.load(nb + di).to(tl.float32)
                vn = tl.load(nb + HD + di).to(tl.float32)
                qkn = tl.sum(q_f32 * kn[None, :], axis=1) * sm_scale_log2
                m_new = tl.where(m_valid, tl.maximum(m_i, qkn), m_i)
                alpha = tl.math.exp2(m_i - m_new)
                pn = tl.where(m_valid, tl.math.exp2(qkn - m_new), 0.0)
                l_i = l_i * alpha + pn
                acc = acc * alpha[:, None] + pn[:, None] * vn[None, :]
                m_i = m_new

    if SPLIT_N == 1:
        inv_l = tl.where(m_valid & (l_i > 0.0), 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]
        lse = tl.where(m_valid & (l_i > 0.0), m_i + tl.math.log2(l_i), -1e30)
        tl.store(
            out_ptr + ki_64 * stride_ok + (h0 + mi[:, None]).to(tl.int64) * stride_oh + di[None, :],
            out.to(out_ptr.dtype.element_ty), mask=m_valid[:, None],
        )
        tl.store(lse_ptr + ki_64 * stride_lk + (h0 + mi).to(tl.int64) * stride_lh, lse, mask=m_valid)
    else:
        base_ml = (ki_64 * H + (h0 + mi).to(tl.int64)) * SPLIT_N + sn
        tl.store(part_m_ptr + base_ml, m_i, mask=m_valid)
        tl.store(part_l_ptr + base_ml, l_i, mask=m_valid)
        tl.store(part_acc_ptr + base_ml[:, None] * HD + di[None, :], acc, mask=m_valid[:, None])


@triton.jit
def _rows_sdpa_idx_split_merge_kernel(
    part_m_ptr, part_l_ptr, part_acc_ptr, out_ptr, lse_ptr,
    stride_ok, stride_oh, stride_lk, stride_lh,
    H: tl.constexpr, HD: tl.constexpr, SPLIT_N: tl.constexpr,
):
    """Online-softmax merge of `SPLIT_N` partials -> `(K, H, HD)` out & `(K, H)` lse."""
    ki = tl.program_id(0)
    hi = tl.program_id(1)
    ki_64 = ki.to(tl.int64)
    hi_64 = hi.to(tl.int64)
    base_ml = (ki_64 * H + hi_64) * SPLIT_N
    di = tl.arange(0, HD)

    m_i = tl.full((), -1e30, dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    acc = tl.zeros((HD,), dtype=tl.float32)

    for sn in tl.static_range(SPLIT_N):
        l_s = tl.load(part_l_ptr + base_ml + sn)
        if l_s > 0.0:
            m_s = tl.load(part_m_ptr + base_ml + sn)
            a_s = tl.load(part_acc_ptr + (base_ml + sn) * HD + di)
            m_new = tl.maximum(m_i, m_s)
            alpha = tl.math.exp2(m_i - m_new)
            beta = tl.math.exp2(m_s - m_new)
            l_i = l_i * alpha + l_s * beta
            acc = acc * alpha + a_s * beta
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = acc * inv_l
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -1e30)
    tl.store(out_ptr + ki_64 * stride_ok + hi_64 * stride_oh + di, out.to(out_ptr.dtype.element_ty))
    tl.store(lse_ptr + ki_64 * stride_lk + hi_64 * stride_lh, lse)


@triton.jit
def _rows_sdpa_idx_tc_bwd_kernel(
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
    BLOCK_N: tl.constexpr, SPLIT_N: tl.constexpr, USE_BF16: tl.constexpr,
    NEED_Q: tl.constexpr, NEED_KV: tl.constexpr, NEED_NEW: tl.constexpr,
):
    """Tensor-Core Split-N indexed GQA SDPA backward: 16xHD `tl.dot` tiles (zero 3D FP32 register spilling)
    and `SPLIT_N`-way parallelism across `C2`."""
    ki = tl.program_id(0)
    gi = tl.program_id(1)
    sn = tl.program_id(2)
    ki_64 = ki.to(tl.int64)
    gi_64 = gi.to(tl.int64)
    h0 = gi * G_MUL
    mi = tl.arange(0, 16)
    m_valid = mi < G_MUL
    di = tl.arange(0, HD)

    t_raw = tl.load(tlim_ptr + ki)
    t_start = t_raw >> 16
    t_lim = t_raw & 0xFFFF
    split_len: tl.constexpr = C2 // SPLIT_N
    split_start = sn * split_len
    split_end = split_start + split_len
    if SPLIT_N > 1:
        if (sn > 0) & ((split_start > t_lim) | (split_end <= t_start)):
            return

    do_raw = tl.load(
        do_ptr + ki_64 * stride_dok + (h0 + mi[:, None]).to(tl.int64) * stride_doh + di[None, :],
        mask=m_valid[:, None], other=0.0,
    )
    do_f32 = do_raw.to(tl.float32)
    if tl.sum((do_f32 != 0.0).to(tl.int32)) == 0:
        if (SPLIT_N == 1) and NEED_Q:
            tl.store(
                dq_ptr + ki_64 * stride_dqk + (h0 + mi[:, None]).to(tl.int64) * stride_dqh + di[None, :],
                tl.zeros((16, HD), dtype=dq_ptr.dtype.element_ty), mask=m_valid[:, None],
            )
        return

    cs = tl.load(bounds_ptr + ki)
    ce = tl.load(bounds_ptr + ki + 1)
    q_raw = tl.load(
        q_ptr + ki_64 * stride_qk + (h0 + mi[:, None]).to(tl.int64) * stride_qh + di[None, :],
        mask=m_valid[:, None], other=0.0,
    )
    o_f32 = tl.load(
        out_ptr + ki_64 * stride_ok + (h0 + mi[:, None]).to(tl.int64) * stride_oh + di[None, :],
        mask=m_valid[:, None], other=0.0,
    ).to(tl.float32)
    lse = tl.load(lse_ptr + ki_64 * stride_lk + (h0 + mi).to(tl.int64) * stride_lh, mask=m_valid, other=0.0)
    delta = tl.sum(do_f32 * o_f32, axis=1)

    q_f32 = q_raw.to(tl.float32)
    q_dot = q_raw.to(tl.bfloat16) if USE_BF16 else q_f32
    do_dot = do_raw.to(tl.bfloat16) if USE_BF16 else do_f32

    dq = tl.zeros((16, HD), dtype=tl.float32)
    kv_base = kv_ptr + gi_64 * stride_kg
    dkv_base = dkv_ptr + gi_64 * stride_dkg
    b_base = back_ptr + ki_64 * stride_bk
    offs_n0 = tl.arange(0, BLOCK_N)
    loop_start = tl.maximum(split_start, t_start)
    loop_end = tl.minimum(split_end, t_lim + 1)

    for start_n in range(loop_start, loop_end, BLOCK_N):
        offs_n = start_n + offs_n0
        mask_n = (offs_n >= t_start) & (offs_n <= t_lim) & (offs_n < split_end)
        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            mask_n = mask_n & (offs_n != wwe)
        u_idx = tl.load(b_base + offs_n, mask=mask_n, other=0).to(tl.int64)
        k_raw = tl.load(kv_base + u_idx[:, None] * stride_ku + di[None, :], mask=mask_n[:, None], other=0.0)
        v_raw = tl.load(kv_base + u_idx[:, None] * stride_ku + HD + di[None, :], mask=mask_n[:, None], other=0.0)
        if USE_BF16:
            k_dot = k_raw.to(tl.bfloat16)
            v_dot = v_raw.to(tl.bfloat16)
            qk = tl.dot(q_dot, tl.trans(k_dot)) * sm_scale_log2
            dp = tl.dot(do_dot, tl.trans(v_dot))
        else:
            k_dot = k_raw.to(tl.float32)
            v_dot = v_raw.to(tl.float32)
            qk = tl.dot(q_dot, tl.trans(k_dot), input_precision="ieee") * sm_scale_log2
            dp = tl.dot(do_dot, tl.trans(v_dot), input_precision="ieee")
        valid_mn = m_valid[:, None] & mask_n[None, :]
        p = tl.where(valid_mn, tl.math.exp2(qk - lse[:, None]), 0.0)
        ds_raw = tl.where(valid_mn, p * (dp - delta[:, None]), 0.0)
        if NEED_Q:
            if USE_BF16:
                dq = tl.dot(ds_raw.to(tl.bfloat16), k_dot, dq)
            else:
                dq = tl.dot(ds_raw, k_dot, dq, input_precision="ieee")
        if NEED_KV:
            if USE_BF16:
                dk = tl.dot(tl.trans(ds_raw.to(tl.bfloat16)), q_dot) * sm_scale
                dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do_dot)
            else:
                dk = tl.dot(tl.trans(ds_raw), q_dot, input_precision="ieee") * sm_scale
                dv = tl.dot(tl.trans(p), do_dot, input_precision="ieee")
            tl.atomic_add(dkv_base + u_idx[:, None] * stride_dku + di[None, :], dk, mask=mask_n[:, None], sem="relaxed")
            tl.atomic_add(dkv_base + u_idx[:, None] * stride_dku + HD + di[None, :], dv, mask=mask_n[:, None], sem="relaxed")

    if NEED_Q:
        dq = dq * sm_scale

    if sn == 0:
        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            if (wwe >= t_start) & (wwe <= t_lim):
                wje = tl.load(wj_ptr + e).to(tl.int64)
                nb = new_ptr + wje * stride_nk + gi_64 * stride_ng
                kn = tl.load(nb + di).to(tl.float32)
                vn = tl.load(nb + HD + di).to(tl.float32)
                qkn = tl.sum(q_f32 * kn[None, :], axis=1) * sm_scale_log2
                pn = tl.where(m_valid, tl.math.exp2(qkn - lse), 0.0)
                dpn = tl.sum(do_f32 * vn[None, :], axis=1)
                dsn = tl.where(m_valid, pn * (dpn - delta) * sm_scale, 0.0)
                if NEED_Q:
                    dq += dsn[:, None] * kn[None, :]
                if NEED_NEW:
                    dkn = tl.sum(dsn[:, None] * q_f32, axis=0)
                    dvn = tl.sum(pn[:, None] * do_f32, axis=0)
                    dnb = dnew_ptr + wje * stride_dnk + gi_64 * stride_dng
                    tl.atomic_add(dnb + di, dkn, sem="relaxed")
                    tl.atomic_add(dnb + HD + di, dvn, sem="relaxed")

    if NEED_Q:
        if SPLIT_N == 1:
            tl.store(
                dq_ptr + ki_64 * stride_dqk + (h0 + mi[:, None]).to(tl.int64) * stride_dqh + di[None, :],
                dq.to(dq_ptr.dtype.element_ty), mask=m_valid[:, None],
            )
        else:
            tl.atomic_add(
                dq_ptr + ki_64 * stride_dqk + (h0 + mi[:, None]).to(tl.int64) * stride_dqh + di[None, :],
                dq, mask=m_valid[:, None], sem="relaxed",
            )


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
    use_bf16 = (qc.dtype == torch.bfloat16 and kvc.dtype == torch.bfloat16)
    bn_f = 64
    split_n = _pick_idx_split_n(K, G, C2, bn_f)
    didx = dev_idx(qc.device)
    stream = cur_stream(didx)
    if split_n > 1:
        part_m = torch.empty((K, H, split_n), dtype=torch.float32, device=q.device)
        part_l = torch.empty((K, H, split_n), dtype=torch.float32, device=q.device)
        part_acc = torch.empty((K, H, split_n, HD), dtype=torch.float32, device=q.device)
    else:
        part_m = part_l = part_acc = q.new_empty(1, dtype=torch.float32)
    al = ((qc.data_ptr() | kvc.data_ptr() | bc.data_ptr() | nc.data_ptr() | tlim_c.data_ptr() | bnd_c.data_ptr() | wj_c.data_ptr() | ww_c.data_ptr() | out.data_ptr() | lse.data_ptr() | part_m.data_ptr() | part_l.data_ptr() | part_acc.data_ptr()) & 15) == 0
    s0, s1 = qc.stride(0), qc.stride(1)
    k0, k1 = kvc.stride(0), kvc.stride(1)
    b0 = bc.stride(0)
    n0, n1 = nc.stride(0), nc.stride(1)
    o0, o1 = out.stride(0), out.stride(1)
    l0, l1 = lse.stride(0), lse.stride(1)
    run_ck(
        ("rs_itcf", didx, qc.dtype, kvc.dtype, bc.dtype, tlim_c.dtype, bnd_c.dtype, wj_c.dtype, ww_c.dtype,
         al, s_sig(s0, s1, k0, k1, b0, n0, n1, o0, o1, l0, l1), C2, H, G, HD, bn_f, split_n, use_bf16),
        _rows_sdpa_idx_tc_fwd_kernel, K, G, split_n, stream,
        (qc, kvc, bc, nc, tlim_c, bnd_c, wj_c, ww_c, out, lse, part_m, part_l, part_acc,
         s0, s1, k0, k1, b0, n0, n1, o0, o1, l0, l1, sm_scale_log2),
        dict(C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_N=bn_f, SPLIT_N=split_n, USE_BF16=use_bf16, num_warps=4),
    )
    if split_n > 1:
        alm = ((part_m.data_ptr() | part_l.data_ptr() | part_acc.data_ptr() | out.data_ptr() | lse.data_ptr()) & 15) == 0
        run_ck(
            ("rs_itcm", didx, out.dtype, alm, s_sig(o0, o1, l0, l1), H, HD, split_n),
            _rows_sdpa_idx_split_merge_kernel, K, H, 1, stream,
            (part_m, part_l, part_acc, out, lse, o0, o1, l0, l1),
            dict(H=H, HD=HD, SPLIT_N=split_n, num_warps=4),
        )
    return out, lse


def _launch_rows_sdpa_idx_bwd(
    go: torch.Tensor, q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
    dkv_f32: torch.Tensor, dnew_f32: torch.Tensor,
    need_q: bool, need_kv: bool, need_new: bool,
) -> torch.Tensor:
    K, H, HD = q.shape
    _, G, _ = kv_u.shape
    _, C2 = back.shape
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
    use_bf16 = (qc.dtype == torch.bfloat16 and kvc.dtype == torch.bfloat16)
    bn_b = 32 if HD >= 128 else 64
    split_n = _pick_idx_split_n(K, G, C2, bn_b)
    if need_q:
        dq_buf = torch.zeros((K, H, HD), dtype=torch.float32, device=q.device) if split_n > 1 else torch.empty((K, H, HD), dtype=q.dtype, device=q.device)
    else:
        dq_buf = q.new_empty(1, dtype=torch.float32 if split_n > 1 else q.dtype)
    sm_scale = 1.0 / math.sqrt(HD)
    didx = dev_idx(qc.device)
    stream = cur_stream(didx)
    al = ((qc.data_ptr() | kvc.data_ptr() | bc.data_ptr() | nc.data_ptr() | oc.data_ptr() | goc.data_ptr() | lsec.data_ptr() | tlim_c.data_ptr() | bnd_c.data_ptr() | wj_c.data_ptr() | ww_c.data_ptr() | dq_buf.data_ptr() | dkv_f32.data_ptr() | dnew_f32.data_ptr()) & 15) == 0
    dq0, dq1 = (dq_buf.stride(0), dq_buf.stride(1)) if need_q else (0, 0)
    dk0, dk1 = (dkv_f32.stride(0), dkv_f32.stride(1)) if need_kv else (0, 0)
    dn0, dn1 = (dnew_f32.stride(0), dnew_f32.stride(1)) if need_new else (0, 0)
    run_ck(
        ("rs_itcb", didx, qc.dtype, kvc.dtype, bc.dtype, tlim_c.dtype, bnd_c.dtype, wj_c.dtype, ww_c.dtype,
         al, s_sig(qc.stride(0), qc.stride(1), kvc.stride(0), kvc.stride(1), bc.stride(0), nc.stride(0), nc.stride(1),
                   oc.stride(0), oc.stride(1), goc.stride(0), goc.stride(1), lsec.stride(0), lsec.stride(1),
                   dq0, dq1, dk0, dk1, dn0, dn1),
         C2, H, G, HD, bn_b, split_n, use_bf16, need_q, need_kv, need_new),
        _rows_sdpa_idx_tc_bwd_kernel, K, G, split_n, stream,
        (qc, kvc, bc, nc, oc, goc, lsec, tlim_c, bnd_c, wj_c, ww_c, dq_buf, dkv_f32, dnew_f32,
         qc.stride(0), qc.stride(1), kvc.stride(0), kvc.stride(1), bc.stride(0), nc.stride(0), nc.stride(1),
         oc.stride(0), oc.stride(1), goc.stride(0), goc.stride(1), lsec.stride(0), lsec.stride(1),
         dq0, dq1, dk0, dk1, dn0, dn1, sm_scale, sm_scale * _LOG2E),
        dict(C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_N=bn_b, SPLIT_N=split_n, USE_BF16=use_bf16,
             NEED_Q=need_q, NEED_KV=need_kv, NEED_NEW=need_new, num_warps=4),
    )
    if need_q and split_n > 1:
        return dq_buf.to(q.dtype)
    return dq_buf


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
    # Head-major (G, U, 2*HD) transposed to (U, G, 2*HD): zero cross-head cache-line false sharing on atomics.
    dkv_buf = torch.zeros((G, U, 2 * HD), dtype=torch.float32, device=kv_u.device) if need_kv else q.new_empty(1, dtype=torch.float32)
    dkv_f32 = dkv_buf.transpose(0, 1) if need_kv else dkv_buf
    dnew_f32 = torch.zeros((K, G, 2 * HD), dtype=torch.float32, device=new_kv.device) if need_new else q.new_empty(1, dtype=torch.float32)
    if K == 0 or not (need_q or need_kv or need_new):
        dq = torch.empty((K, H, HD), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
        return (
            dq,
            dkv_f32.to(dtype=kv_u.dtype, memory_format=torch.contiguous_format) if need_kv else kv_u.new_empty(1),
            dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1),
        )
    dq = _launch_rows_sdpa_idx_bwd(
        go, q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww,
        dkv_f32, dnew_f32, need_q, need_kv, need_new,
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
_ROWS_KV_REG = BucketRegistry("slm.rows_sdpa_kernel.shared")
_ROWS_KV_BUCKETS = _ROWS_KV_REG.buckets


def _reset_rows_kv_slot(slot):
    slot[0] = None


class _SharedRowsKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv_u):
        bid, drop, bid_t = _ROWS_KV_REG.alloc([None])
        ctx.bid = bid
        ctx._drop = drop
        ctx.kv_dtype = kv_u.dtype
        return kv_u.new_zeros(()), bid_t

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _, __):
        slot = _ROWS_KV_REG.get(ctx.bid)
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
    dnew_f32 = torch.zeros((K, G, 2 * HD), dtype=torch.float32, device=new_kv.device) if need_new else q.new_empty(1, dtype=torch.float32)
    tok_g = q.new_zeros(())
    if K == 0 or not (need_q or need_kv or need_new):
        dq = torch.empty((K, H, HD), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
        return dq, (dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1)), tok_g
    if need_kv:
        bid_i = int(bid.item())
        slot = _ROWS_KV_REG.require(bid_i)
        dkv_buf = slot[0]
        if dkv_buf is None:
            dkv_buf = torch.zeros((G, U, 2 * HD), dtype=torch.float32, device=kv_u.device)
            slot[0] = dkv_buf
        _ROWS_KV_REG.arm_cleanup(bid_i, _reset_rows_kv_slot)
        dkv_f32 = dkv_buf.transpose(0, 1)
    else:
        dkv_f32 = q.new_empty(1, dtype=torch.float32)
    dq = _launch_rows_sdpa_idx_bwd(
        go, q, kv_u, back, new_kv, out, lse, tlim, bounds, wj, ww,
        dkv_f32, dnew_f32, need_q, need_kv, need_new,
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


@triton.jit(do_not_specialize=["K"])
def _rows_grp_prep_kernel(
    back_ptr, tlim_ptr, bounds_ptr,
    tile_qs_ptr, tile_qe_ptr, tile_grp_ptr,
    grp_gs_ptr, grp_ge_ptr, grp_max_t_ptr, grp_rep_ptr, grp_sorted_ptr,
    n_tiles_ptr, n_groups_ptr,
    stride_bk, K, C2: tl.constexpr, BLOCK_Q: tl.constexpr, MAX_G: tl.constexpr,
):
    """1-CTA zero-sync chunk grouping & BLOCK_Q tile descriptor builder for chunk-consistent `rows_sdpa_idx`."""
    n_g = 0
    n_t = 0
    k = 0
    while k < K:
        b0 = tl.load(back_ptr + k * stride_bk)
        bm = tl.load(back_ptr + k * stride_bk + (C2 >> 1))
        be = tl.load(back_ptr + k * stride_bk + (C2 - 1))
        gs = k
        t_raw0 = tl.load(tlim_ptr + k)
        max_t = t_raw0 & 0xFFFF
        prev_t = max_t
        prev_s = t_raw0 >> 16
        is_sorted = 1
        rep_k = k
        rep_cnt = tl.load(bounds_ptr + k + 1) - tl.load(bounds_ptr + k)
        k += 1
        same = 1
        while (k < K) & (same == 1):
            nb0 = tl.load(back_ptr + k * stride_bk)
            nbm = tl.load(back_ptr + k * stride_bk + (C2 >> 1))
            nbe = tl.load(back_ptr + k * stride_bk + (C2 - 1))
            if (nb0 == b0) & (nbm == bm) & (nbe == be):
                t_raw_k = tl.load(tlim_ptr + k)
                tk = t_raw_k & 0xFFFF
                ts_k = t_raw_k >> 16
                if (tk < prev_t) | (ts_k != prev_s):
                    is_sorted = 0
                prev_t = tk
                if tk > max_t:
                    max_t = tk
                cnt = tl.load(bounds_ptr + k + 1) - tl.load(bounds_ptr + k)
                if cnt >= rep_cnt:
                    rep_cnt = cnt
                    rep_k = k
                k += 1
            else:
                same = 0
        ge = k
        if n_g < MAX_G:
            tl.store(grp_gs_ptr + n_g, gs)
            tl.store(grp_ge_ptr + n_g, ge)
            tl.store(grp_max_t_ptr + n_g, max_t)
            tl.store(grp_rep_ptr + n_g, rep_k)
            tl.store(grp_sorted_ptr + n_g, is_sorted)
            q0 = gs
            while q0 < ge:
                q1 = tl.minimum(q0 + BLOCK_Q, ge)
                tl.store(tile_qs_ptr + n_t, q0)
                tl.store(tile_qe_ptr + n_t, q1)
                tl.store(tile_grp_ptr + n_t, n_g)
                n_t += 1
                q0 = q1
            n_g += 1
    tl.store(n_tiles_ptr, n_t)
    tl.store(n_groups_ptr, n_g)


@triton.jit
def _rows_ov_map_kernel(
    grp_gs_ptr, grp_ge_ptr, grp_rep_ptr, grp_sorted_ptr, n_groups_ptr,
    bounds_ptr, wj_ptr, ww_ptr, ov_map_ptr,
    C2: tl.constexpr,
):
    """Populate `ov_map[g, 0..C2-1]` = overlaid `wj` or `-1` in 1 vectorized pass + O(ov) scatter."""
    g = tl.program_id(0)
    if g >= tl.load(n_groups_ptr):
        return
    offs = tl.arange(0, C2)
    base_ov = ov_map_ptr + g * C2
    tl.store(base_ov + offs, tl.full((C2,), -1, dtype=tl.int32))
    tl.debug_barrier()
    is_sorted = tl.load(grp_sorted_ptr + g)
    if is_sorted == 1:
        rk = tl.load(grp_rep_ptr + g)
        cs = tl.load(bounds_ptr + rk)
        ce = tl.load(bounds_ptr + rk + 1)
        for e in range(cs, ce):
            wwe = tl.load(ww_ptr + e)
            wje = tl.load(wj_ptr + e)
            tl.store(base_ov + wwe, wje)
    else:
        gs = tl.load(grp_gs_ptr + g)
        ge = tl.load(grp_ge_ptr + g)
        for k in range(gs, ge):
            cs = tl.load(bounds_ptr + k)
            ce = tl.load(bounds_ptr + k + 1)
            for e in range(cs, ce):
                wwe = tl.load(ww_ptr + e)
                wje = tl.load(wj_ptr + e)
                tl.store(base_ov + wwe, wje)


@triton.jit
def _rows_sdpa_grp_fwd_kernel(
    q_ptr, kv_ptr, back_ptr, new_ptr, tlim_ptr,
    tile_qs_ptr, tile_qe_ptr, tile_grp_ptr, grp_gs_ptr, n_tiles_ptr, ov_map_ptr,
    out_ptr, lse_ptr,
    stride_qk, stride_qh,
    stride_ku, stride_kg,
    stride_bk,
    stride_nk, stride_ng,
    stride_ok, stride_oh,
    stride_lk, stride_lh,
    sm_scale_log2,
    C2: tl.constexpr, H: tl.constexpr, G: tl.constexpr, G_MUL: tl.constexpr, HD: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr, USE_BF16: tl.constexpr,
):
    tid = tl.program_id(0)
    h = tl.program_id(1)
    if tid >= tl.load(n_tiles_ptr):
        return
    qs = tl.load(tile_qs_ptr + tid)
    qe = tl.load(tile_qe_ptr + tid)
    g = tl.load(tile_grp_ptr + tid)
    gs = tl.load(grp_gs_ptr + g)
    gh = h // G_MUL

    offs_m = qs + tl.arange(0, BLOCK_Q)
    m_mask = offs_m < qe
    t_raw_q = tl.load(tlim_ptr + offs_m, mask=m_mask, other=0)
    tlim_q = tl.where(m_mask, t_raw_q & 0xFFFF, -1)
    tstart_q = tl.where(m_mask, t_raw_q >> 16, C2)
    max_t = tl.max(tlim_q, axis=0)
    min_t = tl.min(tl.where(m_mask, tlim_q, C2), axis=0)
    min_start = tl.min(tstart_q, axis=0)
    max_start = tl.max(tl.where(m_mask, t_raw_q >> 16, 0), axis=0)

    di = tl.arange(0, HD)
    q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * stride_qk + h.to(tl.int64) * stride_qh + di[None, :], mask=m_mask[:, None], other=0.0)
    if USE_BF16:
        q = q.to(tl.bfloat16)

    kv_base = kv_ptr + gh.to(tl.int64) * stride_kg
    new_base = new_ptr + gh.to(tl.int64) * stride_ng
    b_base = back_ptr + gs.to(tl.int64) * stride_bk
    ov_base = ov_map_ptr + g.to(tl.int64) * C2
    offs_n0 = tl.arange(0, BLOCK_N)

    m_i = tl.full((BLOCK_Q,), -1e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q, HD), dtype=tl.float32)

    n_begin = (min_start // BLOCK_N) * BLOCK_N
    for start_n in range(n_begin, max_t + 1, BLOCK_N):
        offs_n = start_n + offs_n0
        n_valid = offs_n <= max_t
        u_idx = tl.load(b_base + offs_n, mask=n_valid, other=0).to(tl.int64)
        ov_wj = tl.load(ov_base + offs_n, mask=n_valid, other=-1)
        is_ov = ov_wj >= 0
        k = tl.load(kv_base + u_idx[:, None] * stride_ku + di[None, :], mask=(n_valid & (~is_ov))[:, None], other=0.0)
        v = tl.load(kv_base + u_idx[:, None] * stride_ku + HD + di[None, :], mask=(n_valid & (~is_ov))[:, None], other=0.0)
        if tl.sum(is_ov.to(tl.int32)) > 0:
            ov64 = tl.where(is_ov, ov_wj, 0).to(tl.int64)
            kn = tl.load(new_base + ov64[:, None] * stride_nk + di[None, :], mask=is_ov[:, None], other=0.0)
            vn = tl.load(new_base + ov64[:, None] * stride_nk + HD + di[None, :], mask=is_ov[:, None], other=0.0)
            k = tl.where(is_ov[:, None], kn, k)
            v = tl.where(is_ov[:, None], vn, v)
        if USE_BF16:
            qk = tl.dot(q, tl.trans(k.to(tl.bfloat16))) * sm_scale_log2
        else:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale_log2
        need_mask = (start_n < max_start) | (start_n + BLOCK_N - 1 > min_t)
        if need_mask:
            vis_qm = (offs_n[None, :] >= tstart_q[:, None]) & (offs_n[None, :] <= tlim_q[:, None])
            qk = tl.where(vis_qm, qk, -1e30)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(qk - m_ij[:, None])
        if need_mask:
            p = tl.where((offs_n[None, :] >= tstart_q[:, None]) & (offs_n[None, :] <= tlim_q[:, None]), p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        if USE_BF16:
            acc = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16), acc)
        else:
            acc = tl.dot(p, v, acc, input_precision="ieee")
        m_i = m_ij

    out = acc * (1.0 / l_i)[:, None]
    lse = m_i + tl.math.log2(l_i)
    tl.store(out_ptr + offs_m[:, None].to(tl.int64) * stride_ok + h.to(tl.int64) * stride_oh + di[None, :], out.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])
    tl.store(lse_ptr + offs_m.to(tl.int64) * stride_lk + h.to(tl.int64) * stride_lh, lse, mask=m_mask)


@triton.jit
def _rows_sdpa_grp_bwd_dq_kernel(
    q_ptr, kv_ptr, back_ptr, new_ptr, o_ptr, do_ptr, lse_ptr, tlim_ptr,
    tile_qs_ptr, tile_qe_ptr, tile_grp_ptr, grp_gs_ptr, n_tiles_ptr, ov_map_ptr,
    dq_ptr, delta_ptr,
    stride_qk, stride_qh,
    stride_ku, stride_kg,
    stride_bk,
    stride_nk, stride_ng,
    stride_ok, stride_oh,
    stride_dok, stride_doh,
    stride_lk, stride_lh,
    stride_dqk, stride_dqh,
    sm_scale, sm_scale_log2,
    C2: tl.constexpr, H: tl.constexpr, G: tl.constexpr, G_MUL: tl.constexpr, HD: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr, USE_BF16: tl.constexpr, NEED_Q: tl.constexpr,
):
    tid = tl.program_id(0)
    h = tl.program_id(1)
    if tid >= tl.load(n_tiles_ptr):
        return
    qs = tl.load(tile_qs_ptr + tid)
    qe = tl.load(tile_qe_ptr + tid)
    g = tl.load(tile_grp_ptr + tid)
    gs = tl.load(grp_gs_ptr + g)
    gh = h // G_MUL

    offs_m = qs + tl.arange(0, BLOCK_Q)
    m_mask = offs_m < qe
    di = tl.arange(0, HD)

    do = tl.load(do_ptr + offs_m[:, None].to(tl.int64) * stride_dok + h.to(tl.int64) * stride_doh + di[None, :], mask=m_mask[:, None], other=0.0)
    o = tl.load(o_ptr + offs_m[:, None].to(tl.int64) * stride_ok + h.to(tl.int64) * stride_oh + di[None, :], mask=m_mask[:, None], other=0.0)
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
    tl.store(delta_ptr + offs_m.to(tl.int64) * stride_lk + h.to(tl.int64) * stride_lh, delta, mask=m_mask)
    if not NEED_Q:
        return
    if tl.sum((do != 0.0).to(tl.int32)) == 0:
        tl.store(dq_ptr + offs_m[:, None].to(tl.int64) * stride_dqk + h.to(tl.int64) * stride_dqh + di[None, :], tl.zeros((BLOCK_Q, HD), dtype=dq_ptr.dtype.element_ty), mask=m_mask[:, None])
        return

    t_raw_q = tl.load(tlim_ptr + offs_m, mask=m_mask, other=0)
    tlim_q = tl.where(m_mask, t_raw_q & 0xFFFF, -1)
    tstart_q = tl.where(m_mask, t_raw_q >> 16, C2)
    max_t = tl.max(tlim_q, axis=0)
    min_t = tl.min(tl.where(m_mask, tlim_q, C2), axis=0)
    min_start = tl.min(tstart_q, axis=0)
    max_start = tl.max(tl.where(m_mask, t_raw_q >> 16, 0), axis=0)
    q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * stride_qk + h.to(tl.int64) * stride_qh + di[None, :], mask=m_mask[:, None], other=0.0)
    lse = tl.load(lse_ptr + offs_m.to(tl.int64) * stride_lk + h.to(tl.int64) * stride_lh, mask=m_mask, other=0.0)
    if USE_BF16:
        q = q.to(tl.bfloat16)
        do = do.to(tl.bfloat16)

    kv_base = kv_ptr + gh.to(tl.int64) * stride_kg
    new_base = new_ptr + gh.to(tl.int64) * stride_ng
    b_base = back_ptr + gs.to(tl.int64) * stride_bk
    ov_base = ov_map_ptr + g.to(tl.int64) * C2
    offs_n0 = tl.arange(0, BLOCK_N)
    dq = tl.zeros((BLOCK_Q, HD), dtype=tl.float32)

    n_begin = (min_start // BLOCK_N) * BLOCK_N
    for start_n in range(n_begin, max_t + 1, BLOCK_N):
        offs_n = start_n + offs_n0
        n_valid = offs_n <= max_t
        u_idx = tl.load(b_base + offs_n, mask=n_valid, other=0).to(tl.int64)
        ov_wj = tl.load(ov_base + offs_n, mask=n_valid, other=-1)
        is_ov = ov_wj >= 0
        k = tl.load(kv_base + u_idx[:, None] * stride_ku + di[None, :], mask=(n_valid & (~is_ov))[:, None], other=0.0)
        v = tl.load(kv_base + u_idx[:, None] * stride_ku + HD + di[None, :], mask=(n_valid & (~is_ov))[:, None], other=0.0)
        if tl.sum(is_ov.to(tl.int32)) > 0:
            ov64 = tl.where(is_ov, ov_wj, 0).to(tl.int64)
            kn = tl.load(new_base + ov64[:, None] * stride_nk + di[None, :], mask=is_ov[:, None], other=0.0)
            vn = tl.load(new_base + ov64[:, None] * stride_nk + HD + di[None, :], mask=is_ov[:, None], other=0.0)
            k = tl.where(is_ov[:, None], kn, k)
            v = tl.where(is_ov[:, None], vn, v)
        if USE_BF16:
            kb, vb = k.to(tl.bfloat16), v.to(tl.bfloat16)
            qk = tl.dot(q, tl.trans(kb)) * sm_scale_log2
            dp = tl.dot(do, tl.trans(vb))
        else:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale_log2
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        if (start_n < max_start) | (start_n + BLOCK_N - 1 > min_t):
            p = tl.where((offs_n[None, :] >= tstart_q[:, None]) & (offs_n[None, :] <= tlim_q[:, None]), tl.math.exp2(qk - lse[:, None]), 0.0)
        else:
            p = tl.math.exp2(qk - lse[:, None])
        ds = p * (dp - delta[:, None])
        if USE_BF16:
            dq = tl.dot(ds.to(tl.bfloat16), kb, dq)
        else:
            dq = tl.dot(ds, k, dq, input_precision="ieee")
    dq = dq * sm_scale
    tl.store(dq_ptr + offs_m[:, None].to(tl.int64) * stride_dqk + h.to(tl.int64) * stride_dqh + di[None, :], dq.to(dq_ptr.dtype.element_ty), mask=m_mask[:, None])


@triton.jit
def _rows_sdpa_grp_bwd_dkv_kernel(
    q_ptr, kv_ptr, back_ptr, new_ptr, do_ptr, lse_ptr, delta_ptr, tlim_ptr,
    grp_gs_ptr, grp_ge_ptr, grp_max_t_ptr, n_groups_ptr, ov_map_ptr,
    dkv_ptr, dnew_ptr,
    stride_qk, stride_qh,
    stride_ku, stride_kg,
    stride_bk,
    stride_nk, stride_ng,
    stride_dok, stride_doh,
    stride_lk, stride_lh,
    stride_dku, stride_dkg,
    stride_dnk, stride_dng,
    sm_scale, sm_scale_log2,
    C2: tl.constexpr, H: tl.constexpr, G: tl.constexpr, G_MUL: tl.constexpr, HD: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr, USE_BF16: tl.constexpr,
    NEED_KV: tl.constexpr, NEED_NEW: tl.constexpr,
):
    g = tl.program_id(0)
    bn = tl.program_id(1)
    gh = tl.program_id(2)
    if g >= tl.load(n_groups_ptr):
        return
    start_n = bn * BLOCK_N
    max_t = tl.load(grp_max_t_ptr + g)
    if start_n > max_t:
        return
    gs = tl.load(grp_gs_ptr + g)
    ge = tl.load(grp_ge_ptr + g)

    offs_n = start_n + tl.arange(0, BLOCK_N)
    n_valid = offs_n <= max_t
    di = tl.arange(0, HD)
    kv_base = kv_ptr + gh.to(tl.int64) * stride_kg
    new_base = new_ptr + gh.to(tl.int64) * stride_ng
    u_idx = tl.load(back_ptr + gs.to(tl.int64) * stride_bk + offs_n, mask=n_valid, other=0).to(tl.int64)
    ov_wj = tl.load(ov_map_ptr + g.to(tl.int64) * C2 + offs_n, mask=n_valid, other=-1)
    is_ov = ov_wj >= 0
    has_ov = tl.sum(is_ov.to(tl.int32)) > 0

    k = tl.load(kv_base + u_idx[:, None] * stride_ku + di[None, :], mask=(n_valid & (~is_ov))[:, None], other=0.0)
    v = tl.load(kv_base + u_idx[:, None] * stride_ku + HD + di[None, :], mask=(n_valid & (~is_ov))[:, None], other=0.0)
    if has_ov:
        ov64 = tl.where(is_ov, ov_wj, 0).to(tl.int64)
        kn = tl.load(new_base + ov64[:, None] * stride_nk + di[None, :], mask=is_ov[:, None], other=0.0)
        vn = tl.load(new_base + ov64[:, None] * stride_nk + HD + di[None, :], mask=is_ov[:, None], other=0.0)
        k = tl.where(is_ov[:, None], kn, k)
        v = tl.where(is_ov[:, None], vn, v)
    if USE_BF16:
        k = k.to(tl.bfloat16)
        v = v.to(tl.bfloat16)

    dk = tl.zeros((BLOCK_N, HD), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, HD), dtype=tl.float32)

    for gm in tl.static_range(G_MUL):
        h = gh * G_MUL + gm
        for q0 in range(gs, ge, BLOCK_Q):
            offs_m = q0 + tl.arange(0, BLOCK_Q)
            m_mask = offs_m < ge
            t_raw_q = tl.load(tlim_ptr + offs_m, mask=m_mask, other=0)
            tlim_q = tl.where(m_mask, t_raw_q & 0xFFFF, -1)
            tstart_q = tl.where(m_mask, t_raw_q >> 16, C2)
            if (tl.max(tlim_q, axis=0) >= start_n) & (tl.min(tstart_q, axis=0) < start_n + BLOCK_N):
                do = tl.load(do_ptr + offs_m[:, None].to(tl.int64) * stride_dok + h.to(tl.int64) * stride_doh + di[None, :], mask=m_mask[:, None], other=0.0)
                if tl.sum((do != 0.0).to(tl.int32)) > 0:
                    q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * stride_qk + h.to(tl.int64) * stride_qh + di[None, :], mask=m_mask[:, None], other=0.0)
                    lse = tl.load(lse_ptr + offs_m.to(tl.int64) * stride_lk + h.to(tl.int64) * stride_lh, mask=m_mask, other=0.0)
                    delta = tl.load(delta_ptr + offs_m.to(tl.int64) * stride_lk + h.to(tl.int64) * stride_lh, mask=m_mask, other=0.0)
                    if USE_BF16:
                        q = q.to(tl.bfloat16)
                        do = do.to(tl.bfloat16)
                        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
                        dp = tl.dot(do, tl.trans(v))
                    else:
                        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale_log2
                        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
                    mask_qm = m_mask[:, None] & (offs_n[None, :] >= tstart_q[:, None]) & (offs_n[None, :] <= tlim_q[:, None])
                    p = tl.where(mask_qm, tl.math.exp2(qk - lse[:, None]), 0.0)
                    ds = p * (dp - delta[:, None])
                    if USE_BF16:
                        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
                        dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)
                    else:
                        dv = tl.dot(tl.trans(p), do, dv, input_precision="ieee")
                        dk = tl.dot(tl.trans(ds), q, dk, input_precision="ieee")
    dk = dk * sm_scale
    if NEED_KV:
        dkv_base = dkv_ptr + gh.to(tl.int64) * stride_dkg
        kv_m = (n_valid & (~is_ov))[:, None]
        tl.atomic_add(dkv_base + u_idx[:, None] * stride_dku + di[None, :], dk, mask=kv_m, sem="relaxed")
        tl.atomic_add(dkv_base + u_idx[:, None] * stride_dku + HD + di[None, :], dv, mask=kv_m, sem="relaxed")
    if NEED_NEW and has_ov:
        dnew_base = dnew_ptr + gh.to(tl.int64) * stride_dng
        ov64 = tl.where(is_ov, ov_wj, 0).to(tl.int64)
        ov_m = (n_valid & is_ov)[:, None]
        tl.atomic_add(dnew_base + ov64[:, None] * stride_dnk + di[None, :], dk, mask=ov_m, sem="relaxed")
        tl.atomic_add(dnew_base + ov64[:, None] * stride_dnk + HD + di[None, :], dv, mask=ov_m, sem="relaxed")


def _launch_rows_sdpa_grp_fwd(
    q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
):
    K, H, HD = q.shape
    _, G, _ = kv_u.shape
    _, C2 = back.shape
    dev = q.device
    out = torch.empty((K, H, HD), dtype=kv_u.dtype, device=dev)
    lse = torch.empty((K, H), dtype=torch.float32, device=dev)
    tile_qs = torch.empty((K,), dtype=torch.int32, device=dev)
    tile_qe = torch.empty((K,), dtype=torch.int32, device=dev)
    tile_grp = torch.empty((K,), dtype=torch.int32, device=dev)
    grp_gs = torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev)
    grp_ge = torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev)
    grp_max_t = torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev)
    n_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
    n_groups = torch.empty((1,), dtype=torch.int32, device=dev)
    ov_map = torch.empty((_GRP_MAX_G, C2), dtype=torch.int32, device=dev)
    if K == 0:
        return out, lse, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map

    qc = q if q.stride(-1) == 1 else q.contiguous()
    kvc = kv_u if kv_u.stride(-1) == 1 else kv_u.contiguous()
    bc = back if (back.stride(-1) == 1 and back.dtype == torch.int32) else back.to(torch.int32).contiguous()
    nc = new_kv if new_kv.stride(-1) == 1 else new_kv.contiguous()
    tlim_c = tlim.contiguous()
    bnd_c = bounds.contiguous()
    wj_c = wj.contiguous()
    ww_c = ww.contiguous()

    grp_rep = torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev)
    grp_sorted = torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev)
    didx = dev_idx(dev)
    stream = cur_stream(didx)

    s_bk = bc.stride(0)
    al_p = ((bc.data_ptr() | tlim_c.data_ptr() | bnd_c.data_ptr() | tile_qs.data_ptr() | tile_qe.data_ptr() | tile_grp.data_ptr() | grp_gs.data_ptr() | grp_ge.data_ptr() | grp_max_t.data_ptr() | grp_rep.data_ptr() | grp_sorted.data_ptr() | n_tiles.data_ptr() | n_groups.data_ptr()) & 15) == 0
    run_ck(
        ("rgrp_prep", didx, al_p, s_sig(s_bk, K), C2, _GRP_BQ, _GRP_MAX_G),
        _rows_grp_prep_kernel, 1, 1, 1, stream,
        (bc, tlim_c, bnd_c, tile_qs, tile_qe, tile_grp,
         grp_gs, grp_ge, grp_max_t, grp_rep, grp_sorted, n_tiles, n_groups, s_bk, K),
        dict(C2=C2, BLOCK_Q=_GRP_BQ, MAX_G=_GRP_MAX_G, num_warps=1),
    )
    al_ov = ((bnd_c.data_ptr() | wj_c.data_ptr() | ww_c.data_ptr() | ov_map.data_ptr()) & 15) == 0
    run_ck(
        ("rgrp_ov", didx, al_ov, C2),
        _rows_ov_map_kernel, _GRP_MAX_G, 1, 1, stream,
        (grp_gs, grp_ge, grp_rep, grp_sorted, n_groups, bnd_c, wj_c, ww_c, ov_map),
        dict(C2=C2, num_warps=4),
    )
    use_bf16 = (qc.dtype == torch.bfloat16 and kvc.dtype == torch.bfloat16)
    max_tiles = min(K, triton.cdiv(K, _GRP_BQ) + _GRP_MAX_G)
    sm_scale_log2 = (1.0 / math.sqrt(HD)) * _LOG2E
    sq0, sq1 = qc.stride(0), qc.stride(1)
    sk0, sk1 = kvc.stride(0), kvc.stride(1)
    sn0, sn1 = nc.stride(0), nc.stride(1)
    so0, so1 = out.stride(0), out.stride(1)
    sl0, sl1 = lse.stride(0), lse.stride(1)
    al_f = ((qc.data_ptr() | kvc.data_ptr() | bc.data_ptr() | nc.data_ptr() | ov_map.data_ptr()) & 15) == 0
    ss_f = (s_sig(sq0), s_sig(sq1), s_sig(sk0), s_sig(sk1), s_sig(s_bk), s_sig(sn0), s_sig(sn1), s_sig(so0), s_sig(so1), s_sig(sl0), s_sig(sl1))
    run_ck(
        ("rgrp_fwd", didx, qc.dtype, kvc.dtype, al_f, ss_f, C2, H, G, HD, _GRP_BQ, _GRP_BN, use_bf16),
        _rows_sdpa_grp_fwd_kernel, max_tiles, H, 1, stream,
        (qc, kvc, bc, nc, tlim_c, tile_qs, tile_qe, tile_grp, grp_gs, n_tiles, ov_map, out, lse,
         sq0, sq1, sk0, sk1, s_bk, sn0, sn1, so0, so1, sl0, sl1, sm_scale_log2),
        dict(C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_Q=_GRP_BQ, BLOCK_N=_GRP_BN, USE_BF16=use_bf16, num_warps=4),
    )
    return out, lse, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map


def _launch_rows_sdpa_grp_bwd(
    go: torch.Tensor, q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor, tlim: torch.Tensor,
    tile_qs: torch.Tensor, tile_qe: torch.Tensor, tile_grp: torch.Tensor,
    grp_gs: torch.Tensor, grp_ge: torch.Tensor, grp_max_t: torch.Tensor,
    n_tiles: torch.Tensor, n_groups: torch.Tensor, ov_map: torch.Tensor,
    dq: torch.Tensor, dkv_f32: torch.Tensor, dnew_f32: torch.Tensor,
    need_q: bool, need_kv: bool, need_new: bool,
):
    K, H, HD = q.shape
    _, G, _ = kv_u.shape
    _, C2 = back.shape
    dev = q.device
    didx = dev_idx(dev)
    stream = cur_stream(didx)
    goc = go if go.stride(-1) == 1 else go.contiguous()
    qc = q if q.stride(-1) == 1 else q.contiguous()
    kvc = kv_u if kv_u.stride(-1) == 1 else kv_u.contiguous()
    bc = back if (back.stride(-1) == 1 and back.dtype == torch.int32) else back.to(torch.int32).contiguous()
    nc = new_kv if new_kv.stride(-1) == 1 else new_kv.contiguous()
    oc = out if out.stride(-1) == 1 else out.contiguous()
    lsec = lse if lse.stride(-1) == 1 else lse.contiguous()
    tlim_c = tlim.contiguous()
    delta_buf = torch.empty((K, H), dtype=torch.float32, device=dev)

    use_bf16 = (qc.dtype == torch.bfloat16 and kvc.dtype == torch.bfloat16)
    max_tiles = min(K, triton.cdiv(K, _GRP_BQ) + _GRP_MAX_G)
    sm_scale = 1.0 / math.sqrt(HD)
    sm_scale_log2 = sm_scale * _LOG2E
    sq0, sq1 = qc.stride(0), qc.stride(1)
    sk0, sk1 = kvc.stride(0), kvc.stride(1)
    s_bk = bc.stride(0)
    sn0, sn1 = nc.stride(0), nc.stride(1)
    so0, so1 = oc.stride(0), oc.stride(1)
    sgo0, sgo1 = goc.stride(0), goc.stride(1)
    sl0, sl1 = lsec.stride(0), lsec.stride(1)
    sdq0, sdq1 = (dq.stride(0), dq.stride(1)) if need_q else (0, 0)

    al_dq = ((qc.data_ptr() | kvc.data_ptr() | bc.data_ptr() | nc.data_ptr() | oc.data_ptr() | goc.data_ptr() | dq.data_ptr()) & 15) == 0
    ss_dq = (s_sig(sq0), s_sig(sq1), s_sig(sk0), s_sig(sk1), s_sig(s_bk), s_sig(sn0), s_sig(sn1),
             s_sig(so0), s_sig(so1), s_sig(sgo0), s_sig(sgo1), s_sig(sl0), s_sig(sl1), s_sig(sdq0), s_sig(sdq1))
    run_ck(
        ("rgrp_dq", didx, qc.dtype, kvc.dtype, goc.dtype, al_dq, ss_dq, C2, H, G, HD, _GRP_BQ, _GRP_BN, use_bf16, need_q),
        _rows_sdpa_grp_bwd_dq_kernel, max_tiles, H, 1, stream,
        (qc, kvc, bc, nc, oc, goc, lsec, tlim_c,
         tile_qs, tile_qe, tile_grp, grp_gs, n_tiles, ov_map, dq, delta_buf,
         sq0, sq1, sk0, sk1, s_bk, sn0, sn1, so0, so1, sgo0, sgo1, sl0, sl1, sdq0, sdq1,
         sm_scale, sm_scale_log2),
        dict(C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_Q=_GRP_BQ, BLOCK_N=_GRP_BN, USE_BF16=use_bf16, NEED_Q=need_q, num_warps=4),
    )
    if need_kv or need_new:
        sdk0, sdk1 = (dkv_f32.stride(0), dkv_f32.stride(1)) if need_kv else (0, 0)
        sdn0, sdn1 = (dnew_f32.stride(0), dnew_f32.stride(1)) if need_new else (0, 0)
        al_kv = ((qc.data_ptr() | kvc.data_ptr() | bc.data_ptr() | nc.data_ptr() | goc.data_ptr() | dkv_f32.data_ptr() | dnew_f32.data_ptr()) & 15) == 0
        ss_kv = (s_sig(sq0), s_sig(sq1), s_sig(sk0), s_sig(sk1), s_sig(s_bk), s_sig(sn0), s_sig(sn1),
                 s_sig(sgo0), s_sig(sgo1), s_sig(sl0), s_sig(sl1), s_sig(sdk0), s_sig(sdk1), s_sig(sdn0), s_sig(sdn1))
        run_ck(
            ("rgrp_dkv", didx, qc.dtype, kvc.dtype, goc.dtype, al_kv, ss_kv, C2, H, G, HD, _GRP_BQ, _GRP_BN, use_bf16, need_kv, need_new),
            _rows_sdpa_grp_bwd_dkv_kernel, _GRP_MAX_G, C2 // _GRP_BN, G, stream,
            (qc, kvc, bc, nc, goc, lsec, delta_buf, tlim_c,
             grp_gs, grp_ge, grp_max_t, n_groups, ov_map, dkv_f32, dnew_f32,
             sq0, sq1, sk0, sk1, s_bk, sn0, sn1, sgo0, sgo1, sl0, sl1, sdk0, sdk1, sdn0, sdn1,
             sm_scale, sm_scale_log2),
            dict(C2=C2, H=H, G=G, G_MUL=H // G, HD=HD, BLOCK_Q=_GRP_BQ, BLOCK_N=_GRP_BN, USE_BF16=use_bf16,
                 NEED_KV=need_kv, NEED_NEW=need_new, num_warps=4),
        )


@torch.library.custom_op("slm::rows_sdpa_idx_grp_fwd", mutates_args=())
def _rows_sdpa_idx_grp_fwd_op(
    q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_rows_sdpa_grp_fwd(q, kv_u, back, new_kv, tlim, bounds, wj, ww)


@_rows_sdpa_idx_grp_fwd_op.register_fake
def _(q, kv_u, back, new_kv, tlim, bounds, wj, ww):
    K, H, HD = q.shape
    C2 = back.shape[1]
    dev = q.device
    return (
        kv_u.new_empty((K, H, HD)),
        torch.empty((K, H), dtype=torch.float32, device=dev),
        torch.empty((K,), dtype=torch.int32, device=dev),
        torch.empty((K,), dtype=torch.int32, device=dev),
        torch.empty((K,), dtype=torch.int32, device=dev),
        torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev),
        torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev),
        torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev),
        torch.empty((1,), dtype=torch.int32, device=dev),
        torch.empty((1,), dtype=torch.int32, device=dev),
        torch.empty((_GRP_MAX_G, C2), dtype=torch.int32, device=dev),
    )


@torch.library.custom_op("slm::rows_sdpa_idx_grp_bwd", mutates_args=())
def _rows_sdpa_idx_grp_bwd_op(
    go: torch.Tensor, q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor, tlim: torch.Tensor,
    tile_qs: torch.Tensor, tile_qe: torch.Tensor, tile_grp: torch.Tensor,
    grp_gs: torch.Tensor, grp_ge: torch.Tensor, grp_max_t: torch.Tensor,
    n_tiles: torch.Tensor, n_groups: torch.Tensor, ov_map: torch.Tensor,
    need_q: bool, need_kv: bool, need_new: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K, H, HD = q.shape
    U, G, _ = kv_u.shape
    dq = torch.empty((K, H, HD), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
    dkv_buf = torch.zeros((G, U, 2 * HD), dtype=torch.float32, device=kv_u.device) if need_kv else q.new_empty(1, dtype=torch.float32)
    dkv_f32 = dkv_buf.transpose(0, 1) if need_kv else dkv_buf
    dnew_f32 = torch.zeros((K, G, 2 * HD), dtype=torch.float32, device=new_kv.device) if need_new else q.new_empty(1, dtype=torch.float32)
    if K == 0 or not (need_q or need_kv or need_new):
        return (
            dq,
            dkv_f32.to(dtype=kv_u.dtype, memory_format=torch.contiguous_format) if need_kv else kv_u.new_empty(1),
            dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1),
        )
    _launch_rows_sdpa_grp_bwd(
        go, q, kv_u, back, new_kv, out, lse, tlim,
        tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map,
        dq, dkv_f32, dnew_f32, need_q, need_kv, need_new,
    )
    return (
        dq,
        dkv_f32.to(dtype=kv_u.dtype, memory_format=torch.contiguous_format) if need_kv else kv_u.new_empty(1),
        dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1),
    )


@_rows_sdpa_idx_grp_bwd_op.register_fake
def _(go, q, kv_u, back, new_kv, out, lse, tlim, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map, need_q, need_kv, need_new):
    return (
        q.new_empty(q.shape) if need_q else q.new_empty(1),
        kv_u.new_empty(kv_u.shape) if need_kv else kv_u.new_empty(1),
        new_kv.new_empty(new_kv.shape) if need_new else new_kv.new_empty(1),
    )


def _idx_grp_setup(ctx, inputs, output):
    q, kv_u, back, new_kv, tlim, _bounds, _wj, _ww = inputs
    out, lse, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map = output
    ctx.save_for_backward(q, kv_u, back, new_kv, out, lse, tlim, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map)


def _idx_grp_bwd(ctx, grad_out, *_unused):
    q, kv_u, back, new_kv, out, lse, tlim, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map = ctx.saved_tensors
    nq, nk, nn = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[3]
    dq, dkv, dnew = _rows_sdpa_idx_grp_bwd_op(
        grad_out, q, kv_u, back, new_kv, out, lse, tlim,
        tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map, nq, nk, nn,
    )
    return (dq if nq else None), (dkv if nk else None), None, (dnew if nn else None), None, None, None, None


_rows_sdpa_idx_grp_fwd_op.register_autograd(_idx_grp_bwd, setup_context=_idx_grp_setup)


@torch.library.custom_op("slm::rows_sdpa_idx_grp_shared_fwd", mutates_args=())
def _rows_sdpa_idx_grp_shared_fwd_op(
    q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
    token: torch.Tensor, bid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_rows_sdpa_grp_fwd(q, kv_u, back, new_kv, tlim, bounds, wj, ww)


@_rows_sdpa_idx_grp_shared_fwd_op.register_fake
def _(q, kv_u, back, new_kv, tlim, bounds, wj, ww, token, bid):
    K, H, HD = q.shape
    C2 = back.shape[1]
    dev = q.device
    return (
        kv_u.new_empty((K, H, HD)),
        torch.empty((K, H), dtype=torch.float32, device=dev),
        torch.empty((K,), dtype=torch.int32, device=dev),
        torch.empty((K,), dtype=torch.int32, device=dev),
        torch.empty((K,), dtype=torch.int32, device=dev),
        torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev),
        torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev),
        torch.empty((_GRP_MAX_G,), dtype=torch.int32, device=dev),
        torch.empty((1,), dtype=torch.int32, device=dev),
        torch.empty((1,), dtype=torch.int32, device=dev),
        torch.empty((_GRP_MAX_G, C2), dtype=torch.int32, device=dev),
    )


@torch.library.custom_op("slm::rows_sdpa_idx_grp_shared_bwd", mutates_args=())
def _rows_sdpa_idx_grp_shared_bwd_op(
    go: torch.Tensor, q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor, tlim: torch.Tensor,
    tile_qs: torch.Tensor, tile_qe: torch.Tensor, tile_grp: torch.Tensor,
    grp_gs: torch.Tensor, grp_ge: torch.Tensor, grp_max_t: torch.Tensor,
    n_tiles: torch.Tensor, n_groups: torch.Tensor, ov_map: torch.Tensor,
    bid: torch.Tensor, need_q: bool, need_kv: bool, need_new: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K, H, HD = q.shape
    U, G, _ = kv_u.shape
    dq = torch.empty((K, H, HD), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
    dnew_f32 = torch.zeros((K, G, 2 * HD), dtype=torch.float32, device=new_kv.device) if need_new else q.new_empty(1, dtype=torch.float32)
    tok_g = q.new_zeros(())
    if K == 0 or not (need_q or need_kv or need_new):
        return dq, (dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1)), tok_g
    if need_kv:
        bid_i = int(bid.item())
        slot = _ROWS_KV_REG.require(bid_i)
        dkv_buf = slot[0]
        if dkv_buf is None:
            dkv_buf = torch.zeros((G, U, 2 * HD), dtype=torch.float32, device=kv_u.device)
            slot[0] = dkv_buf
        _ROWS_KV_REG.arm_cleanup(bid_i, _reset_rows_kv_slot)
        dkv_f32 = dkv_buf.transpose(0, 1)
    else:
        dkv_f32 = q.new_empty(1, dtype=torch.float32)
    _launch_rows_sdpa_grp_bwd(
        go, q, kv_u, back, new_kv, out, lse, tlim,
        tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map,
        dq, dkv_f32, dnew_f32, need_q, need_kv, need_new,
    )
    return dq, (dnew_f32.to(new_kv.dtype) if need_new else new_kv.new_empty(1)), tok_g


@_rows_sdpa_idx_grp_shared_bwd_op.register_fake
def _(go, q, kv_u, back, new_kv, out, lse, tlim, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map, bid, need_q, need_kv, need_new):
    return (
        q.new_empty(q.shape) if need_q else q.new_empty(1),
        new_kv.new_empty(new_kv.shape) if need_new else new_kv.new_empty(1),
        q.new_empty(()),
    )


def _idx_grp_shared_setup(ctx, inputs, output):
    q, kv_u, back, new_kv, tlim, _bounds, _wj, _ww, _tok, bid = inputs
    out, lse, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map = output
    ctx.save_for_backward(q, kv_u, back, new_kv, out, lse, tlim, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map, bid)


def _idx_grp_shared_bwd(ctx, grad_out, *_unused):
    q, kv_u, back, new_kv, out, lse, tlim, tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map, bid = ctx.saved_tensors
    nq, nn, nt = ctx.needs_input_grad[0], ctx.needs_input_grad[3], ctx.needs_input_grad[8]
    dq, dnew, tok_g = _rows_sdpa_idx_grp_shared_bwd_op(
        grad_out, q, kv_u, back, new_kv, out, lse, tlim,
        tile_qs, tile_qe, tile_grp, grp_gs, grp_ge, grp_max_t, n_tiles, n_groups, ov_map, bid, nq, nt, nn,
    )
    return (dq if nq else None), None, None, (dnew if nn else None), None, None, None, None, (tok_g if nt else None), None


_rows_sdpa_idx_grp_shared_fwd_op.register_autograd(_idx_grp_shared_bwd, setup_context=_idx_grp_shared_setup)


def rows_sdpa_indexed(
    q: torch.Tensor, kv_u: torch.Tensor, back: torch.Tensor, new_kv: torch.Tensor,
    tlim: torch.Tensor, bounds: torch.Tensor, wj: torch.Tensor, ww: torch.Tensor,
    shared_kv=None, chunk_grouped: bool = False,
) -> torch.Tensor:
    """Zero-copy indexed GQA SDPA over unique-spot `kv_u (U, G, 2HD)` via `back (K, 2C)` int32 indices with sparse `new_kv (K, G, 2HD)` overrides -> `(K, H, HD)`.
    When `chunk_grouped=True` (guaranteed by `SLM._rows_blocks`), uses 4-10x faster Chunk-Grouped BF16 Tensor-Core kernels."""
    C2 = back.shape[1]
    use_grp = (
        chunk_grouped
        and q.dtype == torch.bfloat16
        and kv_u.dtype == torch.bfloat16
        and C2 <= 2048
        and (C2 & (C2 - 1)) == 0
        and (not torch.compiler.is_compiling())
        and q.shape[0] >= 128
    )
    if use_grp:
        if shared_kv is not None:
            token, bid = shared_kv
            return _rows_sdpa_idx_grp_shared_fwd_op(q, kv_u.detach(), back, new_kv, tlim, bounds, wj, ww, token, bid)[0]
        return _rows_sdpa_idx_grp_fwd_op(q, kv_u, back, new_kv, tlim, bounds, wj, ww)[0]
    if shared_kv is not None:
        token, bid = shared_kv
        out, _ = _rows_sdpa_idx_shared_fwd_op(q, kv_u.detach(), back, new_kv, tlim, bounds, wj, ww, token, bid)
        return out
    out, _ = _rows_sdpa_idx_fwd_op(q, kv_u, back, new_kv, tlim, bounds, wj, ww)
    return out
