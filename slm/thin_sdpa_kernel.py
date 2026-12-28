"""S-9: Chunk-grouped packed gather-Q 2-chunk causal GQA SDPA Triton custom op.

Replaces dense zero-padded `(B, h, T, hd)` Q scatter, `(B*(n-1), g, 2C, 2*hd)` KV window
concatenation, and full-batch FlashAttention in `Block.attn_thin_tail` / `Block.attn_thin_frozen_kv`
for thin passes (`r >= 1`), attending directly over contiguous `(B, g, T, 2*hd)` KV storage.

Requires `(b, t)` sorted in non-decreasing global chunk order `own = b * (T // C) + (t // C)`,
as produced by `nonzero(as_tuple=True)`. `at = t % C` sorted ascending tightens causal skips.
Backward is completely `atomic_add`-free and deterministic.
"""

import math
import weakref
import torch
import triton
import triton.language as tl

from .shared_bwd import BucketRegistry
from .triton_util import cur_stream, dev_idx, run_ck, s_sig

_LOG2E = 1.4426950408889634
USE_DIRECT_SLOT_BWD = True


@triton.jit
def _thin_sdpa_fwd_kernel(
    q_ptr, kv_ptr, at_ptr, bounds_ptr, out_ptr, lse_ptr, doc_ptr,
    n_chunks,
    stride_qk, stride_qh,
    stride_kvb, stride_kvg, stride_kvt,
    stride_ok, stride_oh,
    stride_lk, stride_lh,
    stride_docb,
    sm_scale_log2,
    C: tl.constexpr, HD: tl.constexpr, G_MUL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_BF16: tl.constexpr, HAS_DOC: tl.constexpr = False,
):
    h = tl.program_id(0)
    tm = tl.program_id(1)
    c = tl.program_id(2)

    cs = tl.load(bounds_ptr + c)
    ce = tl.load(bounds_ptr + c + 1)
    m0 = cs + tm * BLOCK_M
    if m0 >= ce:
        return

    gh = h // G_MUL
    bi = c // n_chunks
    ci = c - bi * n_chunks
    c_base = ci * C
    k_start = (ci - 1) * C if ci > 0 else 0

    mi = m0 + tl.arange(0, BLOCK_M)
    mm = mi < ce
    ti = tl.load(at_ptr + mi, mask=mm, other=0)
    t_pos = c_base + ti
    max_t = c_base + tl.max(ti, axis=0)
    min_t = c_base + tl.min(tl.where(mm, ti, C), axis=0)
    k_end = max_t + 1
    if HAS_DOC:
        q_doc = tl.load(doc_ptr + bi.to(tl.int64) * stride_docb + t_pos.to(tl.int64), mask=mm, other=-1)

    di = tl.arange(0, BLOCK_D)
    dm = di < HD

    q = tl.load(
        q_ptr + mi[:, None] * stride_qk + h * stride_qh + di[None, :],
        mask=mm[:, None] & dm[None, :],
        other=0.0,
    )
    kv_base = kv_ptr + bi * stride_kvb + gh * stride_kvg

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    # Full unmasked prefix (only when HAS_DOC is False; doc boundaries can occur anywhere in window).
    n_full_end = k_start if HAS_DOC else (((min_t + 1 - k_start) // BLOCK_N) * BLOCK_N + k_start)
    for p0 in range(k_start, n_full_end, BLOCK_N):
        pi = p0 + tl.arange(0, BLOCK_N)
        k = tl.load(kv_base + pi[:, None] * stride_kvt + di[None, :], mask=dm[None, :], other=0.0)
        if USE_BF16:
            qk = tl.dot(q, tl.trans(k))
        else:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee")
        qk = qk * sm_scale_log2
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(kv_base + pi[:, None] * stride_kvt + (HD + di)[None, :], mask=dm[None, :], other=0.0)
        if USE_BF16:
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
        else:
            acc = tl.dot(p, v, acc, input_precision="ieee")
        m_i = m_ij

    # Causal (and optional doc-boundary) masked range: [n_full_end, k_end).
    for p0 in range(n_full_end, k_end, BLOCK_N):
        pi = p0 + tl.arange(0, BLOCK_N)
        pm = pi < k_end
        k = tl.load(
            kv_base + pi[:, None] * stride_kvt + di[None, :],
            mask=pm[:, None] & dm[None, :],
            other=0.0,
        )
        if USE_BF16:
            qk = tl.dot(q, tl.trans(k))
        else:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee")
        qk = qk * sm_scale_log2
        if HAS_DOC:
            k_doc = tl.load(doc_ptr + bi.to(tl.int64) * stride_docb + pi.to(tl.int64), mask=pm, other=-2)
            qk = tl.where(pm[None, :] & (pi[None, :] <= t_pos[:, None]) & (k_doc[None, :] == q_doc[:, None]), qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_ij > float("-inf"), m_ij, 0.0)
            p = tl.math.exp2(qk - safe_m[:, None])
            alpha = tl.where(m_i > float("-inf"), tl.math.exp2(m_i - safe_m), 0.0)
        else:
            qk = tl.where(pm[None, :] & (pi[None, :] <= t_pos[:, None]), qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(
            kv_base + pi[:, None] * stride_kvt + (HD + di)[None, :],
            mask=pm[:, None] & dm[None, :],
            other=0.0,
        )
        if USE_BF16:
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
        else:
            acc = tl.dot(p, v, acc, input_precision="ieee")
        m_i = m_ij

    out = acc * (1.0 / l_i)[:, None]
    lse = m_i + tl.math.log2(l_i)
    tl.store(
        out_ptr + mi[:, None] * stride_ok + h * stride_oh + di[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mm[:, None] & dm[None, :],
    )
    tl.store(lse_ptr + mi * stride_lk + h * stride_lh, lse, mask=mm)


@triton.jit
def _thin_sdpa_bwd_dq_kernel(
    q_ptr, kv_ptr, o_ptr, do_ptr, lse_ptr, at_ptr, bounds_ptr, dq_ptr, delta_ptr, doc_ptr,
    n_chunks,
    stride_qk, stride_qh,
    stride_kvb, stride_kvg, stride_kvt,
    stride_ok, stride_oh,
    stride_dok, stride_doh,
    stride_lk, stride_lh,
    stride_dqk, stride_dqh,
    stride_docb,
    sm_scale, sm_scale_log2,
    C: tl.constexpr, HD: tl.constexpr, G_MUL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_BF16: tl.constexpr, WRITE_DELTA: tl.constexpr, HAS_DOC: tl.constexpr = False,
):
    h = tl.program_id(0)
    tm = tl.program_id(1)
    c = tl.program_id(2)

    cs = tl.load(bounds_ptr + c)
    ce = tl.load(bounds_ptr + c + 1)
    m0 = cs + tm * BLOCK_M
    if m0 >= ce:
        return

    gh = h // G_MUL
    bi = c // n_chunks
    ci = c - bi * n_chunks
    c_base = ci * C
    k_start = (ci - 1) * C if ci > 0 else 0

    mi = m0 + tl.arange(0, BLOCK_M)
    mm = mi < ce
    ti = tl.load(at_ptr + mi, mask=mm, other=0)
    t_pos = c_base + ti
    max_t = c_base + tl.max(ti, axis=0)
    min_t = c_base + tl.min(tl.where(mm, ti, C), axis=0)
    k_end = max_t + 1
    if HAS_DOC:
        q_doc = tl.load(doc_ptr + bi.to(tl.int64) * stride_docb + t_pos.to(tl.int64), mask=mm, other=-1)

    di = tl.arange(0, BLOCK_D)
    dm = di < HD

    q = tl.load(q_ptr + mi[:, None] * stride_qk + h * stride_qh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
    do = tl.load(do_ptr + mi[:, None] * stride_dok + h * stride_doh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
    o = tl.load(o_ptr + mi[:, None] * stride_ok + h * stride_oh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
    lse = tl.load(lse_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)

    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
    if WRITE_DELTA:
        tl.store(delta_ptr + mi * stride_lk + h * stride_lh, delta, mask=mm)

    kv_base = kv_ptr + bi * stride_kvb + gh * stride_kvg
    dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    n_full_end = k_start if HAS_DOC else (((min_t + 1 - k_start) // BLOCK_N) * BLOCK_N + k_start)
    for p0 in range(k_start, n_full_end, BLOCK_N):
        pi = p0 + tl.arange(0, BLOCK_N)
        k = tl.load(kv_base + pi[:, None] * stride_kvt + di[None, :], mask=dm[None, :], other=0.0)
        v = tl.load(kv_base + pi[:, None] * stride_kvt + (HD + di)[None, :], mask=dm[None, :], other=0.0)
        if USE_BF16:
            qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
            dp = tl.dot(do, tl.trans(v))
        else:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale_log2
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        p = tl.math.exp2(qk - lse[:, None])
        ds = p * (dp - delta[:, None])
        if USE_BF16:
            dq = tl.dot(ds.to(tl.bfloat16), k, dq)
        else:
            dq = tl.dot(ds, k, dq, input_precision="ieee")

    for p0 in range(n_full_end, k_end, BLOCK_N):
        pi = p0 + tl.arange(0, BLOCK_N)
        pm = pi < k_end
        k = tl.load(kv_base + pi[:, None] * stride_kvt + di[None, :], mask=pm[:, None] & dm[None, :], other=0.0)
        v = tl.load(kv_base + pi[:, None] * stride_kvt + (HD + di)[None, :], mask=pm[:, None] & dm[None, :], other=0.0)
        if USE_BF16:
            qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
            dp = tl.dot(do, tl.trans(v))
        else:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale_log2
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        if HAS_DOC:
            k_doc = tl.load(doc_ptr + bi.to(tl.int64) * stride_docb + pi.to(tl.int64), mask=pm, other=-2)
            qk = tl.where(pm[None, :] & (pi[None, :] <= t_pos[:, None]) & (k_doc[None, :] == q_doc[:, None]), qk, float("-inf"))
        else:
            qk = tl.where(pm[None, :] & (pi[None, :] <= t_pos[:, None]), qk, float("-inf"))
        p = tl.math.exp2(qk - lse[:, None])
        ds = p * (dp - delta[:, None])
        if USE_BF16:
            dq = tl.dot(ds.to(tl.bfloat16), k, dq)
        else:
            dq = tl.dot(ds, k, dq, input_precision="ieee")

    dq = dq * sm_scale
    tl.store(
        dq_ptr + mi[:, None] * stride_dqk + h * stride_dqh + di[None, :],
        dq.to(dq_ptr.dtype.element_ty),
        mask=mm[:, None] & dm[None, :],
    )


@triton.jit
def _thin_sdpa_bwd_dkv_kernel(
    q_ptr, kv_ptr, do_ptr, lse_ptr, delta_ptr, at_ptr, bounds_ptr, dkv_ptr,
    slot_map_ptr, dkv_k_ptr, doc_ptr,
    n_chunks,
    stride_qk, stride_qh,
    stride_kvb, stride_kvg, stride_kvt,
    stride_dok, stride_doh,
    stride_lk, stride_lh,
    stride_dkvb, stride_dkvg, stride_dkvt,
    stride_smb, stride_dkvk_k, stride_dkvk_g, stride_docb,
    sm_scale, sm_scale_log2,
    C: tl.constexpr, HD: tl.constexpr, G_MUL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_BF16: tl.constexpr, ACCUM: tl.constexpr = False,
    HAS_SLOT_MAP: tl.constexpr = False, NEED_DKV_K: tl.constexpr = False,
    HAS_DOC: tl.constexpr = False,
):
    gh = tl.program_id(0)
    tn = tl.program_id(1)
    c = tl.program_id(2)

    bi = c // n_chunks
    ci = c - bi * n_chunks
    s0 = tn * BLOCK_N
    si = s0 + tl.arange(0, BLOCK_N)
    sm = si < C
    pos = ci * C + si

    di = tl.arange(0, BLOCK_D)
    dm = di < HD

    cs0 = tl.load(bounds_ptr + c)
    ce0 = tl.load(bounds_ptr + c + 1)
    has_next = ci + 1 < n_chunks
    ce1 = tl.load(bounds_ptr + c + 2, mask=has_next, other=ce0)

    dkv_base = dkv_ptr + bi * stride_dkvb + gh * stride_dkvg
    has_work = ce0 < ce1
    if (not has_work) and (cs0 < ce0):
        max_ti = -1
        for m0 in range(cs0, ce0, BLOCK_M):
            mi = m0 + tl.arange(0, BLOCK_M)
            mm = mi < ce0
            ti = tl.load(at_ptr + mi, mask=mm, other=-1)
            max_ti = tl.maximum(max_ti, tl.max(ti, axis=0))
        has_work = max_ti >= s0
    if not has_work:
        if not ACCUM:
            z = tl.zeros((BLOCK_N, BLOCK_D), dtype=dkv_ptr.dtype.element_ty)
            tl.store(dkv_base + pos[:, None] * stride_dkvt + di[None, :], z, mask=sm[:, None] & dm[None, :])
            tl.store(dkv_base + pos[:, None] * stride_dkvt + (HD + di)[None, :], z, mask=sm[:, None] & dm[None, :])
        return

    if HAS_DOC:
        k_doc = tl.load(doc_ptr + bi.to(tl.int64) * stride_docb + pos.to(tl.int64), mask=sm, other=-2)

    kv_base = kv_ptr + bi * stride_kvb + gh * stride_kvg
    k = tl.load(kv_base + pos[:, None] * stride_kvt + di[None, :], mask=sm[:, None] & dm[None, :], other=0.0)
    v = tl.load(kv_base + pos[:, None] * stride_kvt + (HD + di)[None, :], mask=sm[:, None] & dm[None, :], other=0.0)
    kt = tl.trans(k)
    vt = tl.trans(v)

    dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    h0 = gh * G_MUL

    # 1) Same-chunk queries (causal: si <= ti, plus optional doc boundary).
    for m0 in range(cs0, ce0, BLOCK_M):
        mi = m0 + tl.arange(0, BLOCK_M)
        mm = mi < ce0
        ti = tl.load(at_ptr + mi, mask=mm, other=-1)
        if tl.max(ti, axis=0) >= s0:
            valid = mm[:, None] & sm[None, :] & (si[None, :] <= ti[:, None])
            if HAS_DOC:
                q_pos = ci * C + tl.where(mm, ti, 0)
                q_doc = tl.load(doc_ptr + bi.to(tl.int64) * stride_docb + q_pos.to(tl.int64), mask=mm, other=-1)
                valid = valid & (k_doc[None, :] == q_doc[:, None])
            for gm in tl.static_range(G_MUL):
                h = h0 + gm
                q = tl.load(q_ptr + mi[:, None] * stride_qk + h * stride_qh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
                do = tl.load(do_ptr + mi[:, None] * stride_dok + h * stride_doh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
                lse = tl.load(lse_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)
                delta = tl.load(delta_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)
                if USE_BF16:
                    qk = tl.dot(q, kt) * sm_scale_log2
                    dp = tl.dot(do, vt)
                else:
                    qk = tl.dot(q, kt, input_precision="ieee") * sm_scale_log2
                    dp = tl.dot(do, vt, input_precision="ieee")
                qk = tl.where(valid, qk, float("-inf"))
                p = tl.math.exp2(qk - lse[:, None])
                ds = p * (dp - delta[:, None])
                if USE_BF16:
                    dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
                    dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)
                else:
                    dv = tl.dot(tl.trans(p), do, dv, input_precision="ieee")
                    dk = tl.dot(tl.trans(ds), q, dk, input_precision="ieee")

    # 2) Next-chunk queries (unmasked except optional doc boundary).
    for m0 in range(ce0, ce1, BLOCK_M):
        mi = m0 + tl.arange(0, BLOCK_M)
        mm = mi < ce1
        valid = mm[:, None] & sm[None, :]
        if HAS_DOC:
            ti = tl.load(at_ptr + mi, mask=mm, other=0)
            q_pos = (ci + 1) * C + ti
            q_doc = tl.load(doc_ptr + bi.to(tl.int64) * stride_docb + q_pos.to(tl.int64), mask=mm, other=-1)
            valid = valid & (k_doc[None, :] == q_doc[:, None])
        for gm in tl.static_range(G_MUL):
            h = h0 + gm
            q = tl.load(q_ptr + mi[:, None] * stride_qk + h * stride_qh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
            do = tl.load(do_ptr + mi[:, None] * stride_dok + h * stride_doh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
            lse = tl.load(lse_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)
            delta = tl.load(delta_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)
            if USE_BF16:
                qk = tl.dot(q, kt) * sm_scale_log2
                dp = tl.dot(do, vt)
            else:
                qk = tl.dot(q, kt, input_precision="ieee") * sm_scale_log2
                dp = tl.dot(do, vt, input_precision="ieee")
            qk = tl.where(valid, qk, float("-inf"))
            p = tl.math.exp2(qk - lse[:, None])
            ds = p * (dp - delta[:, None])
            if USE_BF16:
                dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
                dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)
            else:
                dv = tl.dot(tl.trans(p), do, dv, input_precision="ieee")
                dk = tl.dot(tl.trans(ds), q, dk, input_precision="ieee")

    dk = dk * sm_scale
    if HAS_SLOT_MAP:
        slots = tl.load(slot_map_ptr + bi.to(tl.int64) * stride_smb + pos.to(tl.int64), mask=sm, other=-1)
        is_act = sm & (slots >= 0)
        is_stop = sm & (slots < 0)
        if NEED_DKV_K:
            dkvk_off = slots.to(tl.int64)[:, None] * stride_dkvk_k + gh.to(tl.int64) * stride_dkvk_g
            act_m = is_act[:, None] & dm[None, :]
            tl.store(dkv_k_ptr + dkvk_off + di[None, :], dk.to(dkv_k_ptr.dtype.element_ty), mask=act_m)
            tl.store(dkv_k_ptr + dkvk_off + (HD + di)[None, :], dv.to(dkv_k_ptr.dtype.element_ty), mask=act_m)
        if ACCUM:
            stop_m = is_stop[:, None] & dm[None, :]
            dk_prev = tl.load(dkv_base + pos[:, None] * stride_dkvt + di[None, :], mask=stop_m, other=0.0).to(tl.float32)
            dv_prev = tl.load(dkv_base + pos[:, None] * stride_dkvt + (HD + di)[None, :], mask=stop_m, other=0.0).to(tl.float32)
            tl.store(dkv_base + pos[:, None] * stride_dkvt + di[None, :], (dk + dk_prev).to(dkv_ptr.dtype.element_ty), mask=stop_m)
            tl.store(dkv_base + pos[:, None] * stride_dkvt + (HD + di)[None, :], (dv + dv_prev).to(dkv_ptr.dtype.element_ty), mask=stop_m)
        else:
            dk_out = tl.where(is_stop[:, None], dk, 0.0)
            dv_out = tl.where(is_stop[:, None], dv, 0.0)
            all_m = sm[:, None] & dm[None, :]
            tl.store(dkv_base + pos[:, None] * stride_dkvt + di[None, :], dk_out.to(dkv_ptr.dtype.element_ty), mask=all_m)
            tl.store(dkv_base + pos[:, None] * stride_dkvt + (HD + di)[None, :], dv_out.to(dkv_ptr.dtype.element_ty), mask=all_m)
    else:
        if ACCUM:
            dk_prev = tl.load(dkv_base + pos[:, None] * stride_dkvt + di[None, :], mask=sm[:, None] & dm[None, :], other=0.0).to(tl.float32)
            dv_prev = tl.load(dkv_base + pos[:, None] * stride_dkvt + (HD + di)[None, :], mask=sm[:, None] & dm[None, :], other=0.0).to(tl.float32)
            dk = dk + dk_prev
            dv = dv + dv_prev
        tl.store(
            dkv_base + pos[:, None] * stride_dkvt + di[None, :],
            dk.to(dkv_ptr.dtype.element_ty),
            mask=sm[:, None] & dm[None, :],
        )
        tl.store(
            dkv_base + pos[:, None] * stride_dkvt + (HD + di)[None, :],
            dv.to(dkv_ptr.dtype.element_ty),
            mask=sm[:, None] & dm[None, :],
        )


def can_triton_thin_sdpa_cfg(x: torch.Tensor, w_dtype: torch.dtype, C: int, h: int, g: int, hd: int) -> bool:
    if not x.is_cuda:
        return False
    if not (16 <= C <= 1024 and 16 <= hd <= 128 and hd % 8 == 0 and g > 0 and h % g == 0 and 1 <= h // g <= 16):
        return False
    eff = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else w_dtype
    return eff in (torch.bfloat16, torch.float32)


def can_triton_thin_sdpa(q: torch.Tensor, kv: torch.Tensor, C: int) -> bool:
    if not (q.is_cuda and kv.is_cuda and q.dtype == kv.dtype and q.dtype in (torch.bfloat16, torch.float32)):
        return False
    _, h, hd = q.shape
    _, g, T, d2 = kv.shape
    return (
        d2 == 2 * hd
        and T % C == 0
        and 16 <= C <= 1024
        and 16 <= hd <= 128
        and hd % 8 == 0
        and g > 0
        and h % g == 0
        and 1 <= h // g <= 16
    )


def prepare_thin_sdpa_index(b: torch.Tensor, t: torch.Tensor, B: int, T: int, C: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(at_i32, bounds_i32)` once per thin pass for sorted non-decreasing chunk ownership."""
    n = T // C
    N = B * n
    ti = t.to(torch.int32)
    own_i = b.to(torch.int32) * n + torch.div(ti, C, rounding_mode="floor")
    at_i = (ti % C).contiguous()
    bounds = torch.searchsorted(
        own_i.contiguous(),
        torch.arange(N + 1, dtype=torch.int32, device=b.device),
        side="left",
    ).to(torch.int32)
    return at_i, bounds


def _fwd_tile_cfg(C: int, hd: int, use_bf16: bool):
    block_d = max(16, triton.next_power_of_2(hd))
    if use_bf16 and block_d <= 32 and C >= 64:
        return 32, 64, block_d, 2, 2
    if use_bf16 and block_d <= 64 and C >= 64:
        return 64, 64, block_d, 4, 2
    if use_bf16 and block_d <= 128 and C >= 128:
        return 128, 32, block_d, 4, 2
    if use_bf16 and block_d <= 128 and C >= 32:
        return 32, 32, block_d, 4, 2
    if block_d <= 64 and C >= 32:
        return 32, 32, block_d, 4, 2
    return 16, 32 if C >= 32 else 16, block_d, 4, 2


def _tile_cfg(C: int, hd: int, use_bf16: bool):
    block_d = max(16, triton.next_power_of_2(hd))
    if use_bf16 and block_d <= 32 and C >= 64:
        return 32, 64, block_d, 2, 2
    if use_bf16 and block_d <= 64 and C >= 64:
        return 32, 64, block_d, 4, 2
    if use_bf16 and block_d <= 128 and C >= 32:
        return 32, 32, block_d, 4, 2
    if block_d <= 64 and C >= 32:
        return 32, 32, block_d, 4, 2
    return 16, 32 if C >= 32 else 16, block_d, 4, 2


def _dkv_tile_cfg(C: int, hd: int, use_bf16: bool):
    block_d = max(16, triton.next_power_of_2(hd))
    if use_bf16 and block_d == 128 and C >= 64:
        return 32, 32, block_d, 4, 1
    _, _, bd, warps, stages = _tile_cfg(C, hd, use_bf16)
    bm_k = 32 if (C >= 32 and bd <= 64) else 16
    bn_k = 64 if (use_bf16 and C >= 64 and bd <= 64) else (32 if C >= 32 else 16)
    return bm_k, bn_k, bd, warps, stages


def _coda_fwd_tile_cfg(C: int, hd: int, use_bf16: bool, K: int):
    block_d = max(16, triton.next_power_of_2(hd))
    if use_bf16 and block_d == 128 and C >= 128 and K >= 16384:
        return 128, 64, block_d, 8, 2
    return _tile_cfg(C, hd, use_bf16)


def _coda_dq_tile_cfg(C: int, hd: int, use_bf16: bool, K: int):
    block_d = max(16, triton.next_power_of_2(hd))
    if use_bf16 and block_d == 128 and C >= 128 and K >= 16384:
        return 32, 64, block_d, 4, 1
    return _tile_cfg(C, hd, use_bf16)


def _launch_thin_fwd(q, kv, at, bounds, out, lse, n, N, C, h, g, hd, bm, bn, bd, warps, stages, use_bf16, sm_scale_log2, doc_id=None):
    didx = dev_idx(q.device)
    has_doc = doc_id is not None
    doc_t = doc_id if has_doc else bounds
    s_docb = doc_t.stride(0) if has_doc else 0
    al = ((q.data_ptr() | kv.data_ptr() | at.data_ptr() | bounds.data_ptr() | out.data_ptr() | lse.data_ptr() | doc_t.data_ptr()) & 15) == 0
    st = (n, q.stride(0), q.stride(1), kv.stride(0), kv.stride(1), kv.stride(2),
          out.stride(0), out.stride(1), lse.stride(0), lse.stride(1), s_docb)
    run_ck(
        ("tsd_f", didx, q.dtype, kv.dtype, at.dtype, bounds.dtype, out.dtype,
         doc_t.dtype if has_doc else None,
         al, s_sig(*st), C, hd, h // g, bm, bn, bd, use_bf16, has_doc, warps, stages),
        _thin_sdpa_fwd_kernel, h, triton.cdiv(C, bm), N, cur_stream(didx),
        (q, kv, at, bounds, out, lse, doc_t, *st, sm_scale_log2),
        dict(C=C, HD=hd, G_MUL=h // g, BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=bd,
             USE_BF16=use_bf16, HAS_DOC=has_doc, num_warps=warps, num_stages=stages),
    )


def _launch_thin_bwd_dq(q, kv, out, go, lse, at, bounds, dq, delta, n, N, C, h, g, hd, bm, bn, bd, warps, stages, use_bf16, write_delta, sm_scale, sm_scale_log2, doc_id=None):
    didx = dev_idx(q.device)
    has_doc = doc_id is not None
    doc_t = doc_id if has_doc else bounds
    s_docb = doc_t.stride(0) if has_doc else 0
    al = ((q.data_ptr() | kv.data_ptr() | out.data_ptr() | go.data_ptr() | lse.data_ptr() | at.data_ptr() | bounds.data_ptr() | dq.data_ptr() | delta.data_ptr() | doc_t.data_ptr()) & 15) == 0
    st = (n, q.stride(0), q.stride(1), kv.stride(0), kv.stride(1), kv.stride(2),
          out.stride(0), out.stride(1), go.stride(0), go.stride(1),
          lse.stride(0), lse.stride(1), dq.stride(0), dq.stride(1), s_docb)
    run_ck(
        ("tsd_dq", didx, q.dtype, kv.dtype, out.dtype, go.dtype, at.dtype, bounds.dtype, dq.dtype,
         doc_t.dtype if has_doc else None,
         al, s_sig(*st), C, hd, h // g, bm, bn, bd, use_bf16, write_delta, has_doc, warps, stages),
        _thin_sdpa_bwd_dq_kernel, h, triton.cdiv(C, bm), N, cur_stream(didx),
        (q, kv, out, go, lse, at, bounds, dq, delta, doc_t, *st, sm_scale, sm_scale_log2),
        dict(C=C, HD=hd, G_MUL=h // g, BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=bd,
             USE_BF16=use_bf16, WRITE_DELTA=write_delta, HAS_DOC=has_doc, num_warps=warps, num_stages=stages),
    )


def _launch_thin_bwd_dkv(
    q, kv, go, lse, delta, at, bounds, dkv, n, N, C, h, g, hd, bm_k, bn_k, bd, warps, stages, use_bf16, accum, sm_scale, sm_scale_log2,
    slot_map=None, dkv_k=None, need_dkv_k: bool = False, doc_id=None,
):
    didx = dev_idx(q.device)
    has_sm = slot_map is not None
    has_doc = doc_id is not None
    sm_t = slot_map if has_sm else bounds
    dkvk_t = dkv_k if (has_sm and need_dkv_k) else dkv
    doc_t = doc_id if has_doc else bounds
    s_smb = sm_t.stride(0) if has_sm else 0
    s_dkvk_k = dkvk_t.stride(0) if (has_sm and need_dkv_k) else 0
    s_dkvk_g = dkvk_t.stride(1) if (has_sm and need_dkv_k) else 0
    s_docb = doc_t.stride(0) if has_doc else 0
    al = ((q.data_ptr() | kv.data_ptr() | go.data_ptr() | lse.data_ptr() | delta.data_ptr() | at.data_ptr() | bounds.data_ptr() | dkv.data_ptr() | sm_t.data_ptr() | dkvk_t.data_ptr() | doc_t.data_ptr()) & 15) == 0
    st = (n, q.stride(0), q.stride(1), kv.stride(0), kv.stride(1), kv.stride(2),
          go.stride(0), go.stride(1), lse.stride(0), lse.stride(1),
          dkv.stride(0), dkv.stride(1), dkv.stride(2),
          s_smb, s_dkvk_k, s_dkvk_g, s_docb)
    run_ck(
        ("tsd_dkv", didx, q.dtype, kv.dtype, go.dtype, at.dtype, bounds.dtype, dkv.dtype,
         sm_t.dtype if has_sm else None, dkvk_t.dtype if (has_sm and need_dkv_k) else None,
         doc_t.dtype if has_doc else None,
         al, s_sig(*st), C, hd, h // g, bm_k, bn_k, bd, use_bf16, accum, has_sm, bool(has_sm and need_dkv_k), has_doc, warps, stages),
        _thin_sdpa_bwd_dkv_kernel, g, triton.cdiv(C, bn_k), N, cur_stream(didx),
        (q, kv, go, lse, delta, at, bounds, dkv, sm_t, dkvk_t, doc_t, *st, sm_scale, sm_scale_log2),
        dict(C=C, HD=hd, G_MUL=h // g, BLOCK_M=bm_k, BLOCK_N=bn_k, BLOCK_D=bd,
             USE_BF16=use_bf16, ACCUM=accum, HAS_SLOT_MAP=has_sm, NEED_DKV_K=bool(has_sm and need_dkv_k),
             HAS_DOC=has_doc, num_warps=warps, num_stages=stages),
    )


def _norm_doc_2d(doc_id: torch.Tensor, B: int, T: int):
    if doc_id.numel() != B * T:
        return None
    d2 = doc_id.view(B, T)
    if d2.dtype != torch.int32:
        d2 = d2.to(torch.int32)
    return d2 if d2.is_contiguous() else d2.contiguous()


@torch.library.custom_op("slm::thin_sdpa_fwd", mutates_args=())
def _thin_sdpa_fwd_op(
    q: torch.Tensor, kv: torch.Tensor, at: torch.Tensor, bounds: torch.Tensor, C: int, doc_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    K, h, hd = q.shape
    B, g, T, _ = kv.shape
    n = T // C
    N = B * n
    out = torch.empty((K, h, hd), dtype=q.dtype, device=q.device)
    lse = torch.empty((K, h), dtype=torch.float32, device=q.device)
    if K == 0 or N == 0:
        return out, lse
    if q.stride(-1) != 1:
        q = q.contiguous()
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    doc_2d = _norm_doc_2d(doc_id, B, T)
    use_bf16 = q.dtype == torch.bfloat16
    bm, bn, bd, warps, stages = _fwd_tile_cfg(C, hd, use_bf16)
    sm_scale_log2 = (1.0 / math.sqrt(hd)) * _LOG2E
    _launch_thin_fwd(q, kv, at, bounds, out, lse, n, N, C, h, g, hd, bm, bn, bd, warps, stages, use_bf16, sm_scale_log2, doc_id=doc_2d)
    return out, lse


@_thin_sdpa_fwd_op.register_fake
def _(q, kv, at, bounds, C, doc_id):
    K, h, hd = q.shape
    return q.new_empty((K, h, hd)), q.new_empty((K, h), dtype=torch.float32)


@torch.library.custom_op("slm::thin_sdpa_bwd", mutates_args=())
def _thin_sdpa_bwd_op(
    grad_out: torch.Tensor, q: torch.Tensor, kv: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
    at: torch.Tensor, bounds: torch.Tensor, C: int, doc_id: torch.Tensor, need_q: bool, need_kv: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    K, h, hd = q.shape
    B, g, T, _ = kv.shape
    n = T // C
    N = B * n
    dq = torch.empty((K, h, hd), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
    if need_kv:
        dkv = torch.empty_like(kv) if (K > 0 and N > 0) else torch.zeros_like(kv)
    else:
        dkv = kv.new_empty(1)
    if K == 0 or N == 0 or not (need_q or need_kv):
        return dq, dkv
    go = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    if q.stride(-1) != 1:
        q = q.contiguous()
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    if dkv.stride(-1) != 1 and need_kv:
        dkv = torch.empty((B, g, T, 2 * hd), dtype=kv.dtype, device=kv.device)
    doc_2d = _norm_doc_2d(doc_id, B, T)
    use_bf16 = q.dtype == torch.bfloat16
    bm, bn, bd, warps, stages = _tile_cfg(C, hd, use_bf16)
    sm_scale = 1.0 / math.sqrt(hd)
    sm_scale_log2 = sm_scale * _LOG2E
    if need_q:
        delta = torch.empty((K, h), dtype=torch.float32, device=q.device) if need_kv else lse.new_empty(1)
        _launch_thin_bwd_dq(q, kv, out, go, lse, at, bounds, dq, delta, n, N, C, h, g, hd, bm, bn, bd, warps, stages, use_bf16, need_kv, sm_scale, sm_scale_log2, doc_id=doc_2d)
    else:
        delta = (go.to(torch.float32) * out.to(torch.float32)).sum(dim=-1).contiguous()
    if need_kv:
        bm_k, bn_k, bd_k, w_k, st_k = _dkv_tile_cfg(C, hd, use_bf16)
        _launch_thin_bwd_dkv(q, kv, go, lse, delta, at, bounds, dkv, n, N, C, h, g, hd, bm_k, bn_k, bd_k, w_k, st_k, use_bf16, False, sm_scale, sm_scale_log2, doc_id=doc_2d)
    return dq, dkv


@_thin_sdpa_bwd_op.register_fake
def _(grad_out, q, kv, out, lse, at, bounds, C, doc_id, need_q, need_kv):
    dq = q.new_empty(q.shape) if need_q else q.new_empty(1)
    if need_kv:
        dkv = torch.empty_like(kv) if kv.stride(-1) == 1 else kv.new_empty(kv.shape)
    else:
        dkv = kv.new_empty(1)
    return dq, dkv


def _thin_sdpa_setup(ctx, inputs, output):
    q, kv, at, bounds, C, doc_id = inputs
    out, lse = output
    ctx.save_for_backward(q, kv, out, lse, at, bounds, doc_id)
    ctx.C = C


def _thin_sdpa_bwd(ctx, grad_out, grad_lse):
    q, kv, out, lse, at, bounds, doc_id = ctx.saved_tensors
    nq, nkv = ctx.needs_input_grad[:2]
    dq, dkv = _thin_sdpa_bwd_op(grad_out, q, kv, out, lse, at, bounds, ctx.C, doc_id, nq, nkv)
    return dq if nq else None, dkv if nkv else None, None, None, None, None


_thin_sdpa_fwd_op.register_autograd(_thin_sdpa_bwd, setup_context=_thin_sdpa_setup)


def thin_sdpa_packed(
    q: torch.Tensor, kv: torch.Tensor, C: int, at: torch.Tensor, bounds: torch.Tensor,
    doc_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Packed 2-chunk block-causal GQA SDPA: `q (K, h, hd)`, `kv (B, g, T, 2*hd)` -> `(K, h, hd)`."""
    if q.stride(-1) != 1:
        q = q.contiguous()
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    if doc_id is None:
        doc_t = torch.empty(0, device=q.device, dtype=torch.int32)
    else:
        doc_t = doc_id if doc_id.dtype == torch.int32 else doc_id.to(torch.int32)
    out, _ = _thin_sdpa_fwd_op(q, kv, at, bounds, C, doc_t)
    return out


# ---------------------------------------------------------------------------
# Shared atomic-free `dkv_base` accumulator for frozen `kv_mid` across thin
# passes (`r = 1..D-1`): eliminates 14x 48 MB `index_put_transpose_zeros` +
# 14x 48 MB `aten::add_` per Stage-2 task step with 100% deterministic math.
# ---------------------------------------------------------------------------
_THIN_KV_REG = BucketRegistry("slm.thin_sdpa_kernel.shared")
_THIN_KV_BUCKETS = _THIN_KV_REG.buckets


def _reset_thin_slot(slot):
    slot[0] = slot[1] = slot[2] = slot[3] = slot[5] = None
    slot[4] = -1


class _SharedThinKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv_base):
        # slot = [dkv_acc, kv_work, work_bt_ref, work_kvk_ref, work_kvk_ver, acc_zero_bt_ref]
        bid, drop, bid_t = _THIN_KV_REG.alloc([None, None, None, None, -1, None])
        ctx.bid = bid
        ctx._drop = drop
        return kv_base.new_zeros(()), bid_t

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _, __):
        slot = _THIN_KV_REG.get(ctx.bid)
        if slot is None:
            return None
        dkv = slot[0]
        _reset_thin_slot(slot)
        return dkv


def thin_sdpa_shared(kv_base: torch.Tensor):
    """Wrap frozen `kv_base (B, g, T, 2*hd)` for shared multi-pass atomic-free backward accumulation -> `(token, bid)` or None."""
    if not (torch.is_grad_enabled() and kv_base.requires_grad):
        return None
    return _SharedThinKV.apply(kv_base)


@triton.jit
def _scatter_kv_kernel(
    dst_ptr, src_ptr, b_ptr, t_ptr,
    s_db, s_dg, s_dt, s_sk, s_sg,
    K, G: tl.constexpr, D2: tl.constexpr, BG: tl.constexpr, BD2: tl.constexpr,
):
    k = tl.program_id(0)
    if k >= K:
        return
    bi = tl.load(b_ptr + k).to(tl.int64)
    ti = tl.load(t_ptr + k).to(tl.int64)
    gi = tl.arange(0, BG)[:, None]
    di = tl.arange(0, BD2)[None, :]
    m = (gi < G) & (di < D2)
    v = tl.load(src_ptr + k.to(tl.int64) * s_sk + gi * s_sg + di, mask=m, other=0.0)
    tl.store(dst_ptr + bi * s_db + gi * s_dg + ti * s_dt + di, v.to(dst_ptr.dtype.element_ty), mask=m)


@triton.jit
def _extract_zero_kv_kernel(
    acc_ptr, out_ptr, b_ptr, t_ptr,
    s_ab, s_ag, s_at, s_ok, s_og,
    K, G: tl.constexpr, D2: tl.constexpr, BG: tl.constexpr, BD2: tl.constexpr,
    WRITE_OUT: tl.constexpr,
):
    k = tl.program_id(0)
    if k >= K:
        return
    bi = tl.load(b_ptr + k).to(tl.int64)
    ti = tl.load(t_ptr + k).to(tl.int64)
    gi = tl.arange(0, BG)[:, None]
    di = tl.arange(0, BD2)[None, :]
    m = (gi < G) & (di < D2)
    ptr = acc_ptr + bi * s_ab + gi * s_ag + ti * s_at + di
    if WRITE_OUT:
        v = tl.load(ptr, mask=m, other=0.0)
        tl.store(out_ptr + k.to(tl.int64) * s_ok + gi * s_og + di, v.to(out_ptr.dtype.element_ty), mask=m)
    tl.store(ptr, tl.zeros((BG, BD2), dtype=acc_ptr.dtype.element_ty), mask=m)


def _scatter_kv_into(dst: torch.Tensor, src: torch.Tensor, b: torch.Tensor, t: torch.Tensor):
    K = b.numel()
    if K == 0:
        return
    _, g, _, d2 = dst.shape
    if dst.is_cuda and dst.stride(-1) == 1 and src.stride(-1) == 1 and g <= 16 and d2 <= 256:
        bg = triton.next_power_of_2(g)
        bd2 = triton.next_power_of_2(d2)
        bc, tc = b.contiguous(), t.contiguous()
        didx = dev_idx(dst.device)
        al = ((dst.data_ptr() | src.data_ptr() | bc.data_ptr() | tc.data_ptr()) & 15) == 0
        st = (dst.stride(0), dst.stride(1), dst.stride(2), src.stride(0), src.stride(1), K)
        run_ck(
            ("tsd_sc", didx, dst.dtype, src.dtype, bc.dtype, tc.dtype, al, s_sig(*st), g, d2, bg, bd2),
            _scatter_kv_kernel, K, 1, 1, cur_stream(didx),
            (dst, src, bc, tc, *st),
            dict(G=g, D2=d2, BG=bg, BD2=bd2, num_warps=4),
        )
        return
    dst.transpose(1, 2).index_put_((b, t), src.to(dst.dtype))


def _extract_and_zero_kv(acc: torch.Tensor, b: torch.Tensor, t: torch.Tensor, need_k: bool, out_dtype):
    K = b.numel()
    _, g, _, d2 = acc.shape
    out = torch.empty((K, g, d2), dtype=out_dtype, device=acc.device) if need_k else acc.new_empty(1)
    if K == 0:
        return out
    if acc.is_cuda and acc.stride(-1) == 1 and g <= 16 and d2 <= 256:
        bg = triton.next_power_of_2(g)
        bd2 = triton.next_power_of_2(d2)
        bc, tc = b.contiguous(), t.contiguous()
        out_t = out if need_k else acc
        didx = dev_idx(acc.device)
        al = ((acc.data_ptr() | out_t.data_ptr() | bc.data_ptr() | tc.data_ptr()) & 15) == 0
        st = (acc.stride(0), acc.stride(1), acc.stride(2),
              out.stride(0) if need_k else 0, out.stride(1) if need_k else 0, K)
        run_ck(
            ("tsd_ez", didx, acc.dtype, out_t.dtype, bc.dtype, tc.dtype, al, s_sig(*st), g, d2, bg, bd2, need_k),
            _extract_zero_kv_kernel, K, 1, 1, cur_stream(didx),
            (acc, out_t, bc, tc, *st),
            dict(G=g, D2=d2, BG=bg, BD2=bd2, WRITE_OUT=need_k, num_warps=4),
        )
        return out
    dkv_bt = acc.transpose(1, 2)
    if need_k:
        out = dkv_bt[b, t].to(out_dtype)
    dkv_bt.index_put_((b, t), dkv_bt.new_zeros(()).expand(K, g, d2))
    return out


def _ensure_kv_work(slot, kv_base: torch.Tensor, kv_k: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Return a single reused detached `(B, g, T, 2*hd)` working buffer overlaying `kv_k` at `(b, t)` on frozen `kv_base`.
    Uses weak references for `(b, t)` and `kv_k` so an abandoned multipass forward never forms a GC retention cycle."""
    if slot is None:
        kv_full = kv_base.detach().contiguous().clone()
        _scatter_kv_into(kv_full, kv_k.detach(), b, t)
        return kv_full
    kv_work = slot[1]
    if kv_work is None:
        kv_work = kv_base.detach().contiguous().clone()
        slot[1] = kv_work
        slot[2] = None
        slot[3] = None
        slot[4] = -1
    w_bt = slot[2]
    w_b = None if w_bt is None else w_bt[0]()
    w_t = None if w_bt is None else w_bt[1]()
    w_kvk = None if slot[3] is None else slot[3]()
    if w_b is b and w_t is t and w_kvk is kv_k and slot[4] == kv_k._version:
        return kv_work
    if w_bt is not None and not (w_b is b and w_t is t):
        if w_b is not None and w_t is not None:
            if w_b.numel() > 0:
                kv_work.transpose(1, 2).index_put_((w_b, w_t), kv_base.detach().transpose(1, 2)[w_b, w_t].to(kv_work.dtype))
        else:
            kv_work.copy_(kv_base.detach().contiguous())
    _scatter_kv_into(kv_work, kv_k.detach(), b, t)
    slot[2] = (weakref.ref(b), weakref.ref(t))
    slot[3] = weakref.ref(kv_k)
    slot[4] = kv_k._version
    return kv_work


@torch.library.custom_op("slm::thin_sdpa_frozen_fwd", mutates_args=())
def _thin_sdpa_frozen_fwd_op(
    q: torch.Tensor, kv_base: torch.Tensor, kv_k: torch.Tensor, b: torch.Tensor, t: torch.Tensor,
    at: torch.Tensor, bounds: torch.Tensor, C: int, token: torch.Tensor, bid: torch.Tensor,
    slot_map: torch.Tensor, doc_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    K, h, hd = q.shape
    B, g, T, _ = kv_base.shape
    n = T // C
    N = B * n
    out = torch.empty((K, h, hd), dtype=q.dtype, device=q.device)
    lse = torch.empty((K, h), dtype=torch.float32, device=q.device)
    if K == 0 or N == 0:
        return out, lse
    bid_i = int(bid.item())
    slot = _THIN_KV_REG.get(bid_i)
    kv_full = _ensure_kv_work(slot, kv_base, kv_k, b, t)
    if q.stride(-1) != 1:
        q = q.contiguous()
    doc_2d = _norm_doc_2d(doc_id, B, T)
    use_bf16 = q.dtype == torch.bfloat16
    bm, bn, bd, warps, stages = _fwd_tile_cfg(C, hd, use_bf16)
    sm_scale_log2 = (1.0 / math.sqrt(hd)) * _LOG2E
    _launch_thin_fwd(q, kv_full, at, bounds, out, lse, n, N, C, h, g, hd, bm, bn, bd, warps, stages, use_bf16, sm_scale_log2, doc_id=doc_2d)
    return out, lse


@_thin_sdpa_frozen_fwd_op.register_fake
def _(q, kv_base, kv_k, b, t, at, bounds, C, token, bid, slot_map, doc_id):
    K, h, hd = q.shape
    return q.new_empty((K, h, hd)), q.new_empty((K, h), dtype=torch.float32)


@torch.library.custom_op("slm::thin_sdpa_frozen_bwd", mutates_args=())
def _thin_sdpa_frozen_bwd_op(
    grad_out: torch.Tensor, q: torch.Tensor, kv_base: torch.Tensor, kv_k: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
    b: torch.Tensor, t: torch.Tensor, at: torch.Tensor, bounds: torch.Tensor, C: int, bid: torch.Tensor,
    slot_map: torch.Tensor, doc_id: torch.Tensor, need_q: bool, need_k: bool, need_base: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K, h, hd = q.shape
    B, g, T, _ = kv_base.shape
    n = T // C
    N = B * n
    dq = torch.empty((K, h, hd), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
    tok_g = q.new_zeros(())
    if K == 0 or N == 0 or not (need_q or need_k or need_base):
        dkv_k = torch.zeros((K, g, 2 * hd), dtype=kv_base.dtype, device=kv_base.device) if need_k else kv_base.new_empty(1)
        return dq, dkv_k, tok_g
    go = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    if q.stride(-1) != 1:
        q = q.contiguous()
    bid_i = int(bid.item())
    slot = _THIN_KV_REG.get(bid_i)
    kv_full = _ensure_kv_work(slot, kv_base, kv_k, b, t)
    doc_2d = _norm_doc_2d(doc_id, B, T)
    use_bf16 = q.dtype == torch.bfloat16
    bm, bn, bd, warps, stages = _tile_cfg(C, hd, use_bf16)
    sm_scale = 1.0 / math.sqrt(hd)
    sm_scale_log2 = sm_scale * _LOG2E
    need_kv = need_k or need_base
    if need_q:
        delta = torch.empty((K, h), dtype=torch.float32, device=q.device) if need_kv else lse.new_empty(1)
        _launch_thin_bwd_dq(q, kv_full, out, go, lse, at, bounds, dq, delta, n, N, C, h, g, hd, bm, bn, bd, warps, stages, use_bf16, need_kv, sm_scale, sm_scale_log2, doc_id=doc_2d)
    else:
        delta = (go.to(torch.float32) * out.to(torch.float32)).sum(dim=-1).contiguous()
    dkv_k = kv_base.new_empty(1)
    if need_kv:
        bm_k, bn_k, bd_k, w_k, st_k = _dkv_tile_cfg(C, hd, use_bf16)
        if need_base:
            slot = _THIN_KV_REG.require(bid_i)
            _THIN_KV_REG.arm_cleanup(bid_i, _reset_thin_slot)
            dkv_acc = slot[0]
            use_direct = bool(USE_DIRECT_SLOT_BWD and slot_map.numel() == B * T)
            if use_direct:
                sm_2d = slot_map.view(B, T)
                if not sm_2d.is_contiguous():
                    sm_2d = sm_2d.contiguous()
                if need_k:
                    dkv_k = torch.zeros((K, g, 2 * hd), dtype=kv_base.dtype, device=kv_base.device)
                if dkv_acc is None:
                    dkv_acc = torch.empty((B, g, T, 2 * hd), dtype=kv_full.dtype, device=kv_full.device)
                    slot[0] = dkv_acc
                    _launch_thin_bwd_dkv(
                        q, kv_full, go, lse, delta, at, bounds, dkv_acc, n, N, C, h, g, hd,
                        bm_k, bn_k, bd_k, w_k, st_k, use_bf16, False, sm_scale, sm_scale_log2,
                        slot_map=sm_2d, dkv_k=dkv_k, need_dkv_k=need_k, doc_id=doc_2d,
                    )
                    slot[5] = (weakref.ref(b), weakref.ref(t))
                else:
                    z_bt = slot[5]
                    same_z = z_bt is not None and z_bt[0]() is b and z_bt[1]() is t
                    _launch_thin_bwd_dkv(
                        q, kv_full, go, lse, delta, at, bounds, dkv_acc, n, N, C, h, g, hd,
                        bm_k, bn_k, bd_k, w_k, st_k, use_bf16, True, sm_scale, sm_scale_log2,
                        slot_map=sm_2d, dkv_k=dkv_k, need_dkv_k=need_k, doc_id=doc_2d,
                    )
                    if not same_z:
                        slot[5] = None
            elif dkv_acc is None:
                dkv_acc = torch.empty((B, g, T, 2 * hd), dtype=kv_full.dtype, device=kv_full.device)
                slot[0] = dkv_acc
                _launch_thin_bwd_dkv(q, kv_full, go, lse, delta, at, bounds, dkv_acc, n, N, C, h, g, hd, bm_k, bn_k, bd_k, w_k, st_k, use_bf16, False, sm_scale, sm_scale_log2, doc_id=doc_2d)
                dkv_k = _extract_and_zero_kv(dkv_acc, b, t, need_k, kv_base.dtype)
                slot[5] = (weakref.ref(b), weakref.ref(t))
            else:
                z_bt = slot[5]
                same_z = z_bt is not None and z_bt[0]() is b and z_bt[1]() is t
                if not same_z:
                    dkv_bt = dkv_acc.transpose(1, 2)
                    old_k = dkv_bt[b, t]
                    dkv_bt.index_put_((b, t), old_k.new_zeros(()).expand_as(old_k))
                _launch_thin_bwd_dkv(q, kv_full, go, lse, delta, at, bounds, dkv_acc, n, N, C, h, g, hd, bm_k, bn_k, bd_k, w_k, st_k, use_bf16, True, sm_scale, sm_scale_log2, doc_id=doc_2d)
                if same_z:
                    dkv_k = _extract_and_zero_kv(dkv_acc, b, t, need_k, kv_base.dtype)
                else:
                    if need_k:
                        dkv_k = dkv_bt[b, t]
                    dkv_bt.index_put_((b, t), old_k)
                    slot[5] = None
        elif need_k:
            dkv_tmp = torch.empty((B, g, T, 2 * hd), dtype=kv_full.dtype, device=kv_full.device)
            _launch_thin_bwd_dkv(q, kv_full, go, lse, delta, at, bounds, dkv_tmp, n, N, C, h, g, hd, bm_k, bn_k, bd_k, w_k, st_k, use_bf16, False, sm_scale, sm_scale_log2, doc_id=doc_2d)
            dkv_k = dkv_tmp.transpose(1, 2)[b, t].contiguous()
    return dq, dkv_k, tok_g


@_thin_sdpa_frozen_bwd_op.register_fake
def _(grad_out, q, kv_base, kv_k, out, lse, b, t, at, bounds, C, bid, slot_map, doc_id, need_q, need_k, need_base):
    K, _, hd = q.shape
    g = kv_base.shape[1]
    return (
        q.new_empty(q.shape) if need_q else q.new_empty(1),
        kv_base.new_empty((K, g, 2 * hd)) if need_k else kv_base.new_empty(1),
        q.new_empty(()),
    )


def _thin_sdpa_frozen_setup(ctx, inputs, output):
    q, kv_base, kv_k, b, t, at, bounds, C, token, bid, slot_map, doc_id = inputs
    out, lse = output
    ctx.save_for_backward(q, kv_base, kv_k, out, lse, b, t, at, bounds, bid, slot_map, doc_id)
    ctx.C = C


def _thin_sdpa_frozen_bwd(ctx, grad_out, grad_lse):
    q, kv_base, kv_k, out, lse, b, t, at, bounds, bid, slot_map, doc_id = ctx.saved_tensors
    nq, nk, nt = ctx.needs_input_grad[0], ctx.needs_input_grad[2], ctx.needs_input_grad[8]
    dq, dkv_k, tok_g = _thin_sdpa_frozen_bwd_op(grad_out, q, kv_base, kv_k, out, lse, b, t, at, bounds, ctx.C, bid, slot_map, doc_id, nq, nk, nt)
    return (dq if nq else None), None, (dkv_k if nk else None), None, None, None, None, None, (tok_g if nt else None), None, None, None


_thin_sdpa_frozen_fwd_op.register_autograd(_thin_sdpa_frozen_bwd, setup_context=_thin_sdpa_frozen_setup)


def thin_sdpa_frozen_shared(
    q: torch.Tensor, kv_base: torch.Tensor, kv_k: torch.Tensor, b: torch.Tensor, t: torch.Tensor,
    C: int, at: torch.Tensor, bounds: torch.Tensor, shared_kv, slot_map: torch.Tensor | None = None,
    doc_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Packed 2-chunk GQA SDPA overlaying `kv_k` at `(b, t)` on frozen `kv_base` with shared atomic-free `dkv_base`."""
    if q.stride(-1) != 1:
        q = q.contiguous()
    if kv_k.stride(-1) != 1:
        kv_k = kv_k.contiguous()
    token, bid = shared_kv
    if slot_map is None:
        sm_t = torch.empty(0, device=q.device, dtype=torch.int32)
    else:
        sm_t = slot_map if slot_map.dtype == torch.int32 else slot_map.to(torch.int32)
    if doc_id is None:
        doc_t = torch.empty(0, device=q.device, dtype=torch.int32)
    else:
        doc_t = doc_id if doc_id.dtype == torch.int32 else doc_id.to(torch.int32)
    out, _ = _thin_sdpa_frozen_fwd_op(q, kv_base.detach(), kv_k, b, t, at, bounds, C, token, bid, sm_t, doc_t)
    return out


# ---------------------------------------------------------------------------
# Packed 2-chunk strict-causal + self-token GQA SDPA for `SLM._coda_rows`.
# Each row k at (b_k, t_k) attends over `kv[b_k, :, max(0,(c_k-1)*C) : t_k]`
# (strictly `< t_k`) PLUS its own `(k_own[k], v_own[k])` key/value vector.
# Eliminates `G, M` host sync, `(G, 2C, g, 2*hd)` window gather, and dense
# `(G, 1, M, 2C + M)` boolean mask (which disabled FlashAttention at C=512).
# ---------------------------------------------------------------------------


@triton.jit
def _coda_sdpa_fwd_kernel(
    q_ptr, kv_own_ptr, kv_ptr, at_ptr, bounds_ptr, out_ptr, lse_ptr,
    n_chunks, n_tiles_m,
    stride_qk, stride_qh,
    stride_okvk, stride_okvg,
    stride_kvb, stride_kvg, stride_kvt,
    stride_ok, stride_oh,
    stride_lk, stride_lh,
    sm_scale_log2,
    C: tl.constexpr, HD: tl.constexpr, G_MUL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_BF16: tl.constexpr,
):
    h = tl.program_id(0)
    tm = tl.program_id(1)
    c = tl.program_id(2)

    cs = tl.load(bounds_ptr + c)
    ce = tl.load(bounds_ptr + c + 1)
    if cs + tm * BLOCK_M >= ce:
        return

    gh = h // G_MUL
    bi = c // n_chunks
    ci = c - bi * n_chunks
    c_base = ci * C
    k_start = (ci - 1) * C if ci > 0 else 0
    di = tl.arange(0, BLOCK_D)
    dm = di < HD
    kv_base = kv_ptr + bi * stride_kvb + gh * stride_kvg
    step_m = n_tiles_m * BLOCK_M

    for m0 in range(cs + tm * BLOCK_M, ce, step_m):
        mi = m0 + tl.arange(0, BLOCK_M)
        mm = mi < ce
        ti = tl.load(at_ptr + mi, mask=mm, other=0)
        t_pos = c_base + ti
        max_t = c_base + tl.max(tl.where(mm, ti, 0), axis=0)
        min_t = c_base + tl.min(tl.where(mm, ti, C), axis=0)

        q = tl.load(q_ptr + mi[:, None] * stride_qk + h * stride_qh + di[None, :],
                    mask=mm[:, None] & dm[None, :], other=0.0)
        k_own = tl.load(kv_own_ptr + mi[:, None] * stride_okvk + gh * stride_okvg + di[None, :],
                        mask=mm[:, None] & dm[None, :], other=0.0)
        v_own = tl.load(kv_own_ptr + mi[:, None] * stride_okvk + gh * stride_okvg + (HD + di)[None, :],
                        mask=mm[:, None] & dm[None, :], other=0.0)

        # Initialize online softmax with each row's own (k_own, v_own) — always visible, finite even at t_pos == 0.
        m_i = tl.sum(q.to(tl.float32) * k_own.to(tl.float32), axis=1) * sm_scale_log2
        l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        acc = v_own.to(tl.float32)

        n_full_end = ((min_t - k_start) // BLOCK_N) * BLOCK_N + k_start
        for p0 in range(k_start, n_full_end, BLOCK_N):
            pi = p0 + tl.arange(0, BLOCK_N)
            k = tl.load(kv_base + pi[:, None] * stride_kvt + di[None, :], mask=dm[None, :], other=0.0)
            if USE_BF16:
                qk = tl.dot(q, tl.trans(k))
            else:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            qk = qk * sm_scale_log2
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(kv_base + pi[:, None] * stride_kvt + (HD + di)[None, :], mask=dm[None, :], other=0.0)
            if USE_BF16:
                acc = tl.dot(p.to(tl.bfloat16), v, acc)
            else:
                acc = tl.dot(p, v, acc, input_precision="ieee")
            m_i = m_ij

        for p0 in range(n_full_end, max_t, BLOCK_N):
            pi = p0 + tl.arange(0, BLOCK_N)
            pm = pi < max_t
            k = tl.load(kv_base + pi[:, None] * stride_kvt + di[None, :],
                        mask=pm[:, None] & dm[None, :], other=0.0)
            if USE_BF16:
                qk = tl.dot(q, tl.trans(k))
            else:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            qk = qk * sm_scale_log2
            qk = tl.where(pm[None, :] & (pi[None, :] < t_pos[:, None]), qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = tl.load(kv_base + pi[:, None] * stride_kvt + (HD + di)[None, :],
                        mask=pm[:, None] & dm[None, :], other=0.0)
            if USE_BF16:
                acc = tl.dot(p.to(tl.bfloat16), v, acc)
            else:
                acc = tl.dot(p, v, acc, input_precision="ieee")
            m_i = m_ij

        out = acc * (1.0 / l_i)[:, None]
        lse = m_i + tl.math.log2(l_i)
        tl.store(out_ptr + mi[:, None] * stride_ok + h * stride_oh + di[None, :],
                 out.to(out_ptr.dtype.element_ty), mask=mm[:, None] & dm[None, :])
        tl.store(lse_ptr + mi * stride_lk + h * stride_lh, lse, mask=mm)


@triton.jit
def _coda_sdpa_bwd_dq_kernel(
    q_ptr, kv_own_ptr, kv_ptr, o_ptr, do_ptr, lse_ptr, at_ptr, bounds_ptr,
    dq_ptr, dkv_own_ptr, delta_ptr,
    n_chunks, n_tiles_m,
    stride_qk, stride_qh,
    stride_okvk, stride_okvg,
    stride_kvb, stride_kvg, stride_kvt,
    stride_ok, stride_oh,
    stride_dok, stride_doh,
    stride_lk, stride_lh,
    stride_dqk, stride_dqh,
    stride_dokvk, stride_dokvg,
    sm_scale, sm_scale_log2,
    C: tl.constexpr, HD: tl.constexpr, G_MUL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_BF16: tl.constexpr, WRITE_DQ: tl.constexpr, WRITE_OWN: tl.constexpr, WRITE_DELTA: tl.constexpr,
):
    gh = tl.program_id(0)
    tm = tl.program_id(1)
    c = tl.program_id(2)

    cs = tl.load(bounds_ptr + c)
    ce = tl.load(bounds_ptr + c + 1)
    if cs + tm * BLOCK_M >= ce:
        return

    bi = c // n_chunks
    ci = c - bi * n_chunks
    c_base = ci * C
    k_start = (ci - 1) * C if ci > 0 else 0
    di = tl.arange(0, BLOCK_D)
    dm = di < HD
    kv_base = kv_ptr + bi * stride_kvb + gh * stride_kvg
    h0 = gh * G_MUL
    step_m = n_tiles_m * BLOCK_M

    for m0 in range(cs + tm * BLOCK_M, ce, step_m):
        mi = m0 + tl.arange(0, BLOCK_M)
        mm = mi < ce
        ti = tl.load(at_ptr + mi, mask=mm, other=0)
        t_pos = c_base + ti
        max_t = c_base + tl.max(tl.where(mm, ti, 0), axis=0)
        min_t = c_base + tl.min(tl.where(mm, ti, C), axis=0)
        n_full_end = ((min_t - k_start) // BLOCK_N) * BLOCK_N + k_start

        k_own = tl.load(kv_own_ptr + mi[:, None] * stride_okvk + gh * stride_okvg + di[None, :],
                        mask=mm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        v_own = tl.load(kv_own_ptr + mi[:, None] * stride_okvk + gh * stride_okvg + (HD + di)[None, :],
                        mask=mm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        dk_own = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dv_own = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        for gm in tl.static_range(G_MUL):
            h = h0 + gm
            q = tl.load(q_ptr + mi[:, None] * stride_qk + h * stride_qh + di[None, :],
                        mask=mm[:, None] & dm[None, :], other=0.0)
            do = tl.load(do_ptr + mi[:, None] * stride_dok + h * stride_doh + di[None, :],
                         mask=mm[:, None] & dm[None, :], other=0.0)
            o = tl.load(o_ptr + mi[:, None] * stride_ok + h * stride_oh + di[None, :],
                        mask=mm[:, None] & dm[None, :], other=0.0)
            lse = tl.load(lse_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)

            delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
            if WRITE_DELTA:
                tl.store(delta_ptr + mi * stride_lk + h * stride_lh, delta, mask=mm)

            qf = q.to(tl.float32)
            dof = do.to(tl.float32)
            s_own = tl.sum(qf * k_own, axis=1) * sm_scale_log2
            p_own = tl.math.exp2(s_own - lse)
            dp_own = tl.sum(dof * v_own, axis=1)
            ds_own = p_own * (dp_own - delta)
            if WRITE_OWN:
                dk_own += (ds_own * sm_scale)[:, None] * qf
                dv_own += p_own[:, None] * dof

            if WRITE_DQ:
                dq = ds_own[:, None] * k_own
                for p0 in range(k_start, n_full_end, BLOCK_N):
                    pi = p0 + tl.arange(0, BLOCK_N)
                    k = tl.load(kv_base + pi[:, None] * stride_kvt + di[None, :], mask=dm[None, :], other=0.0)
                    v = tl.load(kv_base + pi[:, None] * stride_kvt + (HD + di)[None, :], mask=dm[None, :], other=0.0)
                    if USE_BF16:
                        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
                        dp = tl.dot(do, tl.trans(v))
                    else:
                        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale_log2
                        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
                    p = tl.math.exp2(qk - lse[:, None])
                    ds = p * (dp - delta[:, None])
                    if USE_BF16:
                        dq = tl.dot(ds.to(tl.bfloat16), k, dq)
                    else:
                        dq = tl.dot(ds, k, dq, input_precision="ieee")

                for p0 in range(n_full_end, max_t, BLOCK_N):
                    pi = p0 + tl.arange(0, BLOCK_N)
                    pm = pi < max_t
                    k = tl.load(kv_base + pi[:, None] * stride_kvt + di[None, :],
                                mask=pm[:, None] & dm[None, :], other=0.0)
                    v = tl.load(kv_base + pi[:, None] * stride_kvt + (HD + di)[None, :],
                                mask=pm[:, None] & dm[None, :], other=0.0)
                    if USE_BF16:
                        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
                        dp = tl.dot(do, tl.trans(v))
                    else:
                        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale_log2
                        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
                    qk = tl.where(pm[None, :] & (pi[None, :] < t_pos[:, None]), qk, float("-inf"))
                    p = tl.math.exp2(qk - lse[:, None])
                    ds = p * (dp - delta[:, None])
                    if USE_BF16:
                        dq = tl.dot(ds.to(tl.bfloat16), k, dq)
                    else:
                        dq = tl.dot(ds, k, dq, input_precision="ieee")

                dq = dq * sm_scale
                tl.store(dq_ptr + mi[:, None] * stride_dqk + h * stride_dqh + di[None, :],
                         dq.to(dq_ptr.dtype.element_ty), mask=mm[:, None] & dm[None, :])

        if WRITE_OWN:
            tl.store(dkv_own_ptr + mi[:, None] * stride_dokvk + gh * stride_dokvg + di[None, :],
                     dk_own.to(dkv_own_ptr.dtype.element_ty), mask=mm[:, None] & dm[None, :])
            tl.store(dkv_own_ptr + mi[:, None] * stride_dokvk + gh * stride_dokvg + (HD + di)[None, :],
                     dv_own.to(dkv_own_ptr.dtype.element_ty), mask=mm[:, None] & dm[None, :])


@triton.jit
def _coda_sdpa_bwd_dkv_kernel(
    q_ptr, kv_ptr, do_ptr, lse_ptr, delta_ptr, at_ptr, bounds_ptr, dkv_ptr,
    n_chunks,
    stride_qk, stride_qh,
    stride_kvb, stride_kvg, stride_kvt,
    stride_dok, stride_doh,
    stride_lk, stride_lh,
    stride_dkvb, stride_dkvg, stride_dkvt,
    sm_scale, sm_scale_log2,
    C: tl.constexpr, HD: tl.constexpr, G_MUL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_BF16: tl.constexpr,
):
    gh = tl.program_id(0)
    tn = tl.program_id(1)
    c = tl.program_id(2)

    bi = c // n_chunks
    ci = c - bi * n_chunks
    s0 = tn * BLOCK_N
    si = s0 + tl.arange(0, BLOCK_N)
    sm = si < C
    pos = ci * C + si
    di = tl.arange(0, BLOCK_D)
    dm = di < HD

    cs0 = tl.load(bounds_ptr + c)
    ce0 = tl.load(bounds_ptr + c + 1)
    has_next = ci + 1 < n_chunks
    ce1 = tl.load(bounds_ptr + c + 2, mask=has_next, other=ce0)

    dkv_base = dkv_ptr + bi * stride_dkvb + gh * stride_dkvg
    if cs0 == ce1:
        z = tl.zeros((BLOCK_N, BLOCK_D), dtype=dkv_ptr.dtype.element_ty)
        tl.store(dkv_base + pos[:, None] * stride_dkvt + di[None, :], z, mask=sm[:, None] & dm[None, :])
        tl.store(dkv_base + pos[:, None] * stride_dkvt + (HD + di)[None, :], z, mask=sm[:, None] & dm[None, :])
        return

    kv_base = kv_ptr + bi * stride_kvb + gh * stride_kvg
    k = tl.load(kv_base + pos[:, None] * stride_kvt + di[None, :], mask=sm[:, None] & dm[None, :], other=0.0)
    v = tl.load(kv_base + pos[:, None] * stride_kvt + (HD + di)[None, :], mask=sm[:, None] & dm[None, :], other=0.0)
    kt = tl.trans(k)
    vt = tl.trans(v)

    dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    h0 = gh * G_MUL

    # 1) Same-chunk queries (strict causal: si < ti).
    for m0 in range(cs0, ce0, BLOCK_M):
        mi = m0 + tl.arange(0, BLOCK_M)
        mm = mi < ce0
        ti = tl.load(at_ptr + mi, mask=mm, other=-1)
        if tl.max(ti, axis=0) > s0:
            valid = mm[:, None] & sm[None, :] & (si[None, :] < ti[:, None])
            for gm in tl.static_range(G_MUL):
                h = h0 + gm
                q = tl.load(q_ptr + mi[:, None] * stride_qk + h * stride_qh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
                do = tl.load(do_ptr + mi[:, None] * stride_dok + h * stride_doh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
                lse = tl.load(lse_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)
                delta = tl.load(delta_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)
                if USE_BF16:
                    qk = tl.dot(q, kt) * sm_scale_log2
                    dp = tl.dot(do, vt)
                else:
                    qk = tl.dot(q, kt, input_precision="ieee") * sm_scale_log2
                    dp = tl.dot(do, vt, input_precision="ieee")
                qk = tl.where(valid, qk, float("-inf"))
                p = tl.math.exp2(qk - lse[:, None])
                ds = p * (dp - delta[:, None])
                if USE_BF16:
                    dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
                    dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)
                else:
                    dv = tl.dot(tl.trans(p), do, dv, input_precision="ieee")
                    dk = tl.dot(tl.trans(ds), q, dk, input_precision="ieee")

    # 2) Next-chunk queries (unmasked: every query in chunk c+1 has t_pos > pos).
    for m0 in range(ce0, ce1, BLOCK_M):
        mi = m0 + tl.arange(0, BLOCK_M)
        mm = mi < ce1
        valid = mm[:, None] & sm[None, :]
        for gm in tl.static_range(G_MUL):
            h = h0 + gm
            q = tl.load(q_ptr + mi[:, None] * stride_qk + h * stride_qh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
            do = tl.load(do_ptr + mi[:, None] * stride_dok + h * stride_doh + di[None, :], mask=mm[:, None] & dm[None, :], other=0.0)
            lse = tl.load(lse_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)
            delta = tl.load(delta_ptr + mi * stride_lk + h * stride_lh, mask=mm, other=0.0)
            if USE_BF16:
                qk = tl.dot(q, kt) * sm_scale_log2
                dp = tl.dot(do, vt)
            else:
                qk = tl.dot(q, kt, input_precision="ieee") * sm_scale_log2
                dp = tl.dot(do, vt, input_precision="ieee")
            qk = tl.where(valid, qk, float("-inf"))
            p = tl.math.exp2(qk - lse[:, None])
            ds = p * (dp - delta[:, None])
            if USE_BF16:
                dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
                dk = tl.dot(tl.trans(ds.to(tl.bfloat16)), q, dk)
            else:
                dv = tl.dot(tl.trans(p), do, dv, input_precision="ieee")
                dk = tl.dot(tl.trans(ds), q, dk, input_precision="ieee")

    dk = dk * sm_scale
    tl.store(dkv_base + pos[:, None] * stride_dkvt + di[None, :],
             dk.to(dkv_ptr.dtype.element_ty), mask=sm[:, None] & dm[None, :])
    tl.store(dkv_base + pos[:, None] * stride_dkvt + (HD + di)[None, :],
             dv.to(dkv_ptr.dtype.element_ty), mask=sm[:, None] & dm[None, :])


@torch.library.custom_op("slm::coda_sdpa_fwd", mutates_args=())
def _coda_sdpa_fwd_op(
    q: torch.Tensor, kv_own: torch.Tensor, kv: torch.Tensor, at: torch.Tensor, bounds: torch.Tensor, C: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    K, h, hd = q.shape
    B, g, T, _ = kv.shape
    n = T // C
    N = B * n
    out = torch.empty((K, h, hd), dtype=q.dtype, device=q.device)
    lse = torch.empty((K, h), dtype=torch.float32, device=q.device)
    if K == 0 or N == 0:
        return out, lse
    if q.stride(-1) != 1:
        q = q.contiguous()
    if kv_own.stride(-1) != 1:
        kv_own = kv_own.contiguous()
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    use_bf16 = q.dtype == torch.bfloat16
    bm, bn, bd, warps, stages = _coda_fwd_tile_cfg(C, hd, use_bf16, K)
    n_tiles_m = max(triton.cdiv(C, bm), min(64, triton.cdiv(K, max(1, N) * bm) * 2))
    sm_scale_log2 = (1.0 / math.sqrt(hd)) * _LOG2E
    didx = dev_idx(q.device)
    al = ((q.data_ptr() | kv_own.data_ptr() | kv.data_ptr() | at.data_ptr() | bounds.data_ptr() | out.data_ptr() | lse.data_ptr()) & 15) == 0
    st = (n, n_tiles_m, q.stride(0), q.stride(1), kv_own.stride(0), kv_own.stride(1),
          kv.stride(0), kv.stride(1), kv.stride(2), out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))
    run_ck(
        ("csd_f", didx, q.dtype, kv_own.dtype, kv.dtype, at.dtype, bounds.dtype, out.dtype,
         al, s_sig(*st), C, hd, h // g, bm, bn, bd, use_bf16, warps, stages),
        _coda_sdpa_fwd_kernel, h, n_tiles_m, N, cur_stream(didx),
        (q, kv_own, kv, at, bounds, out, lse, *st, sm_scale_log2),
        dict(C=C, HD=hd, G_MUL=h // g, BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=bd,
             USE_BF16=use_bf16, num_warps=warps, num_stages=stages),
    )
    return out, lse


@_coda_sdpa_fwd_op.register_fake
def _(q, kv_own, kv, at, bounds, C):
    K, h, hd = q.shape
    return q.new_empty((K, h, hd)), q.new_empty((K, h), dtype=torch.float32)


@torch.library.custom_op("slm::coda_sdpa_bwd", mutates_args=())
def _coda_sdpa_bwd_op(
    grad_out: torch.Tensor, q: torch.Tensor, kv_own: torch.Tensor, kv: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor, at: torch.Tensor, bounds: torch.Tensor, C: int,
    need_q: bool, need_own: bool, need_kv: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K, h, hd = q.shape
    B, g, T, _ = kv.shape
    n = T // C
    N = B * n
    dq = torch.empty((K, h, hd), dtype=q.dtype, device=q.device) if need_q else q.new_empty(1)
    dkv_own = torch.empty((K, g, 2 * hd), dtype=kv_own.dtype, device=kv_own.device) if need_own else kv_own.new_empty(1)
    if need_kv:
        dkv = torch.empty_like(kv) if (K > 0 and N > 0) else torch.zeros_like(kv)
    else:
        dkv = kv.new_empty(1)
    if K == 0 or N == 0 or not (need_q or need_own or need_kv):
        return dq, dkv_own, dkv
    go = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    if q.stride(-1) != 1:
        q = q.contiguous()
    if kv_own.stride(-1) != 1:
        kv_own = kv_own.contiguous()
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    if need_kv and dkv.stride(-1) != 1:
        dkv = torch.empty((B, g, T, 2 * hd), dtype=kv.dtype, device=kv.device)
    use_bf16 = q.dtype == torch.bfloat16
    bm, bn, bd, warps, stages = _coda_dq_tile_cfg(C, hd, use_bf16, K)
    n_tiles_m = max(triton.cdiv(C, bm), min(64, triton.cdiv(K, max(1, N) * bm) * 2))
    sm_scale = 1.0 / math.sqrt(hd)
    sm_scale_log2 = sm_scale * _LOG2E
    didx = dev_idx(q.device)
    stream = cur_stream(didx)
    if need_q or need_own:
        delta = torch.empty((K, h), dtype=torch.float32, device=q.device) if need_kv else lse.new_empty(1)
        al_dq = ((q.data_ptr() | kv_own.data_ptr() | kv.data_ptr() | out.data_ptr() | go.data_ptr() | lse.data_ptr() | at.data_ptr() | bounds.data_ptr() | dq.data_ptr() | dkv_own.data_ptr() | delta.data_ptr()) & 15) == 0
        st_dq = (n, n_tiles_m, q.stride(0), q.stride(1), kv_own.stride(0), kv_own.stride(1),
                 kv.stride(0), kv.stride(1), kv.stride(2), out.stride(0), out.stride(1),
                 go.stride(0), go.stride(1), lse.stride(0), lse.stride(1),
                 dq.stride(0) if need_q else 0, dq.stride(1) if need_q else 0,
                 dkv_own.stride(0) if need_own else 0, dkv_own.stride(1) if need_own else 0)
        run_ck(
            ("csd_dq", didx, q.dtype, kv_own.dtype, kv.dtype, out.dtype, go.dtype, at.dtype, bounds.dtype, dq.dtype, dkv_own.dtype,
             al_dq, s_sig(*st_dq), C, hd, h // g, bm, bn, bd, use_bf16, need_q, need_own, need_kv, warps, stages),
            _coda_sdpa_bwd_dq_kernel, g, n_tiles_m, N, stream,
            (q, kv_own, kv, out, go, lse, at, bounds, dq, dkv_own, delta, *st_dq, sm_scale, sm_scale_log2),
            dict(C=C, HD=hd, G_MUL=h // g, BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=bd,
                 USE_BF16=use_bf16, WRITE_DQ=need_q, WRITE_OWN=need_own, WRITE_DELTA=need_kv,
                 num_warps=warps, num_stages=stages),
        )
    else:
        delta = (go.to(torch.float32) * out.to(torch.float32)).sum(dim=-1).contiguous()
    if need_kv:
        bm_k, bn_k, bd_k, w_k, st_k = _dkv_tile_cfg(C, hd, use_bf16)
        al_dkv = ((q.data_ptr() | kv.data_ptr() | go.data_ptr() | lse.data_ptr() | delta.data_ptr() | at.data_ptr() | bounds.data_ptr() | dkv.data_ptr()) & 15) == 0
        st_dkv = (n, q.stride(0), q.stride(1), kv.stride(0), kv.stride(1), kv.stride(2),
                  go.stride(0), go.stride(1), lse.stride(0), lse.stride(1),
                  dkv.stride(0), dkv.stride(1), dkv.stride(2))
        run_ck(
            ("csd_dkv", didx, q.dtype, kv.dtype, go.dtype, at.dtype, bounds.dtype, dkv.dtype,
             al_dkv, s_sig(*st_dkv), C, hd, h // g, bm_k, bn_k, bd_k, use_bf16, w_k, st_k),
            _coda_sdpa_bwd_dkv_kernel, g, triton.cdiv(C, bn_k), N, stream,
            (q, kv, go, lse, delta, at, bounds, dkv, *st_dkv, sm_scale, sm_scale_log2),
            dict(C=C, HD=hd, G_MUL=h // g, BLOCK_M=bm_k, BLOCK_N=bn_k, BLOCK_D=bd_k,
                 USE_BF16=use_bf16, num_warps=w_k, num_stages=st_k),
        )
    return dq, dkv_own, dkv


@_coda_sdpa_bwd_op.register_fake
def _(grad_out, q, kv_own, kv, out, lse, at, bounds, C, need_q, need_own, need_kv):
    return (
        q.new_empty(q.shape) if need_q else q.new_empty(1),
        kv_own.new_empty(kv_own.shape) if need_own else kv_own.new_empty(1),
        (torch.empty_like(kv) if kv.stride(-1) == 1 else kv.new_empty(kv.shape)) if need_kv else kv.new_empty(1),
    )


def _coda_sdpa_setup(ctx, inputs, output):
    q, kv_own, kv, at, bounds, C = inputs
    out, lse = output
    ctx.save_for_backward(q, kv_own, kv, out, lse, at, bounds)
    ctx.C = C


def _coda_sdpa_bwd(ctx, grad_out, grad_lse):
    q, kv_own, kv, out, lse, at, bounds = ctx.saved_tensors
    nq, no, nkv = ctx.needs_input_grad[:3]
    dq, dkv_own, dkv = _coda_sdpa_bwd_op(grad_out, q, kv_own, kv, out, lse, at, bounds, ctx.C, nq, no, nkv)
    return dq if nq else None, dkv_own if no else None, dkv if nkv else None, None, None, None


_coda_sdpa_fwd_op.register_autograd(_coda_sdpa_bwd, setup_context=_coda_sdpa_setup)


def coda_sdpa_packed(
    q: torch.Tensor, kv_own: torch.Tensor, kv: torch.Tensor, C: int, at: torch.Tensor, bounds: torch.Tensor,
) -> torch.Tensor:
    """Packed 2-chunk strict-causal + self-token GQA SDPA for `_coda_rows`:
    `q (K, h, hd)`, `kv_own (K, g, 2*hd)`, `kv (B, g, T, 2*hd)` -> `(K, h, hd)`."""
    if q.stride(-1) != 1:
        q = q.contiguous()
    if kv_own.stride(-1) != 1:
        kv_own = kv_own.contiguous()
    if kv.dtype != q.dtype:
        kv = kv.to(q.dtype)
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    if kv_own.dtype != q.dtype:
        kv_own = kv_own.to(q.dtype)
    out, _ = _coda_sdpa_fwd_op(q, kv_own, kv, at, bounds, C)
    return out
