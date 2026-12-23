"""Fused Triton kernels for batched Newton-Schulz / Polar Express & NorMuon (`train.Muon`).

Eliminates the 4 primary bottlenecks of PyTorch `Muon.step()` on Ada (`sm_89`) and Blackwell (`sm_120`):
  1. Fused momentum + Nesterov + transpose-pack + Frobenius-norm (`_muon_pack_mom_kernel`):
     1 single kernel launch across all 2D & 3D MoE slices; eliminates 150 MB `ups` alloc, 178-slice
     `_foreach_copy_` (66 `Memcpy DtoD` + 118 strided transpose kernels), and separate `x.norm()`.
  2. In-place L2-cache-chunked symmetric Triton Newton-Schulz (`orthogonal_triton`):
     - `_scale_copy_to_xa_kernel`: fuses Frobenius-norm scaling with chunk-0 load into L2-hot `X_a`
       (eliminates 150 MB HBM round-trip).
     - `_batched_syrk_kernel`: computes ONLY upper-triangle tiles of `G = X @ X^T` (41.7% fewer FLOPs) and mirrors.
     - `_batched_syrk_poly_kernel`: fused symmetric `P = beta * G + alpha * (G @ G)` (4.7x faster than cuBLAS `baddbmm`).
     - `_batched_ax_px_kernel`: fused `Out = a * X + P @ X` (writes final step directly back into `work_buf`: zero `X_out`).
     - Chunks large buckets (e.g. `(156, 384, 512)` -> `ch=39`) so all 5 NS steps stay 100% L2-cache resident.
     - Direct C-level `_run_ck` launch cache bypasses ~6-10us/call Python Triton JIT dispatch (~90 launches/step).
  3. Zero-allocation NorMuon + fused weight-decay parameter update (`_normuon_*` + `_muon_apply_update_kernel`):
     Uses exact algebraic identity `||diag(s) O||_F^2 = sum_r (s_r^2 * sum_c O_{r,c}^2)` to avoid materializing
     ANY 150 MB FP32 intermediate (`o_f`, `o_n`, `ofs`). Updates `v_all` in-place, computes per-neuron scale vector
     `-(lr * mult) * inv_rms * (orig_n / new_n)` (<350 KB), and applies `p = p * (1 - lr*wd) + scale * ob` directly
     in-place across all 2D & 3D parameters in 1 launch.
  4. Zero persistent VRAM tax (<1.5 MB metadata): `work_buf` (75 MB) and shared L2 `flat_scratch` (54 MB) are
     ephemeral inside `step()` (allocated when activations are 0 GB and released immediately upon return), and a
     single `FusedMuonPlan` per param group handles arbitrary `p.grad is None` subsets bit-exactly.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only / no-Triton fallback
    HAS_TRITON = False


# Optimal Polar Express minimax polynomials (arXiv:2505.16932, safety factor 1.01, l0=1e-2)
POLAR_EXPRESS_5 = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

_CK_CACHE: dict[tuple, tuple] = {}
_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


# Polar Express 5-step minimax optimal odd polynomial (Amsel et al. 2025, l=1e-3):
# 2.12x tighter orthogonality than standard 5-step quintic NS at identical FLOPs/wall time (opt-in `--muon-alg polar5`).
POLAR_EXPRESS_5 = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _cur_stream(dev_idx: int) -> int:
    if _GET_RAW_STREAM is not None:
        return _GET_RAW_STREAM(dev_idx)
    return torch.cuda.current_stream(dev_idx).cuda_stream


def _run_ck(key: tuple, jit_fn, gx: int, gy: int, gz: int, stream: int, args: tuple, kwargs: dict):
    """Direct C-extension Triton `CompiledKernel.run` cache (bypasses Python JITFunction dispatch)."""
    entry = _CK_CACHE.get(key)
    if entry is not None:
        entry[0](gx, gy, gz, stream, entry[1], entry[2], None, None, None, *args)
        return
    ck = jit_fn[(gx, gy, gz)](*args, **kwargs)
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        _CK_CACHE[key] = (ck.run, ck.function, ck.packed_metadata)


def _s_sig(s: int) -> int:
    return 2 if s == 1 else (1 if (s & 15) == 0 else 0)


if HAS_TRITON:
    @triton.jit
    def _batched_syrk_kernel(
        X_ptr, Out_ptr,
        stride_xb, stride_xm, stride_xk,
        stride_ob, stride_om, stride_on,
        M: tl.constexpr, K: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
        NUM_BLOCKS_M: tl.constexpr,
        EVEN_M: tl.constexpr, EVEN_K: tl.constexpr,
    ):
        """Batched symmetric `Out[b] = X[b] @ X[b]^T` computing ONLY upper-triangle tiles (bm <= bn) and mirroring."""
        b = tl.program_id(0)
        tri_id = tl.program_id(1)
        bm = 0
        bn = 0
        for i in tl.static_range(NUM_BLOCKS_M):
            start_i = i * NUM_BLOCKS_M - (i * (i - 1)) // 2
            end_i = start_i + (NUM_BLOCKS_M - i)
            hit = (tri_id >= start_i) & (tri_id < end_i)
            bm = tl.where(hit, i, bm)
            bn = tl.where(hit, i + (tri_id - start_i), bn)

        offs_m = bm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = bn * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        x_base = X_ptr + b * stride_xb
        a_ptrs = x_base + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        b_ptrs = x_base + offs_n[:, None] * stride_xm + offs_k[None, :] * stride_xk
        m_mask = offs_m[:, None] < M
        n_mask = offs_n[:, None] < M

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            if EVEN_M and EVEN_K:
                a = tl.load(a_ptrs)
                if bm == bn:
                    acc = tl.dot(a, tl.trans(a), acc)
                else:
                    bt = tl.load(b_ptrs)
                    acc = tl.dot(a, tl.trans(bt), acc)
            else:
                k_mask = (k + offs_k[None, :]) < K
                a = tl.load(a_ptrs, mask=m_mask & k_mask, other=0.0)
                if bm == bn:
                    acc = tl.dot(a, tl.trans(a), acc)
                else:
                    bt = tl.load(b_ptrs, mask=n_mask & k_mask, other=0.0)
                    acc = tl.dot(a, tl.trans(bt), acc)
            a_ptrs += BLOCK_K * stride_xk
            b_ptrs += BLOCK_K * stride_xk

        c_val = acc.to(Out_ptr.dtype.element_ty)
        o_base = Out_ptr + b * stride_ob
        if EVEN_M:
            tl.store(o_base + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, c_val)
            if bm != bn:
                tl.store(o_base + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on, tl.trans(c_val))
        else:
            mn_mask = m_mask & (offs_n[None, :] < M)
            tl.store(o_base + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, c_val, mask=mn_mask)
            if bm != bn:
                nm_mask = n_mask & (offs_m[None, :] < M)
                tl.store(o_base + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on, tl.trans(c_val), mask=nm_mask)

    @triton.jit
    def _batched_syrk_poly_kernel(
        G_ptr, Out_ptr,
        stride_gb, stride_gm, stride_gn,
        stride_ob, stride_om, stride_on,
        beta_val, alpha_val,
        M: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
        NUM_BLOCKS_M: tl.constexpr,
        EVEN_M: tl.constexpr,
    ):
        """Batched symmetric `Out[b] = beta * G[b] + alpha * (G[b] @ G[b])` (symmetric G -> G @ G == G @ G^T)."""
        b = tl.program_id(0)
        tri_id = tl.program_id(1)
        bm = 0
        bn = 0
        for i in tl.static_range(NUM_BLOCKS_M):
            start_i = i * NUM_BLOCKS_M - (i * (i - 1)) // 2
            end_i = start_i + (NUM_BLOCKS_M - i)
            hit = (tri_id >= start_i) & (tri_id < end_i)
            bm = tl.where(hit, i, bm)
            bn = tl.where(hit, i + (tri_id - start_i), bn)

        offs_m = bm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = bn * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        g_base = G_ptr + b * stride_gb
        a_ptrs = g_base + offs_m[:, None] * stride_gm + offs_k[None, :] * stride_gn
        b_ptrs = g_base + offs_n[:, None] * stride_gm + offs_k[None, :] * stride_gn
        m_mask = offs_m[:, None] < M
        n_mask = offs_n[:, None] < M

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
        for k in range(0, M, BLOCK_K):
            if EVEN_M:
                a = tl.load(a_ptrs)
                if bm == bn:
                    acc = tl.dot(a, tl.trans(a), acc)
                else:
                    bt = tl.load(b_ptrs)
                    acc = tl.dot(a, tl.trans(bt), acc)
            else:
                k_mask = (k + offs_k[None, :]) < M
                a = tl.load(a_ptrs, mask=m_mask & k_mask, other=0.0)
                if bm == bn:
                    acc = tl.dot(a, tl.trans(a), acc)
                else:
                    bt = tl.load(b_ptrs, mask=n_mask & k_mask, other=0.0)
                    acc = tl.dot(a, tl.trans(bt), acc)
            a_ptrs += BLOCK_K * stride_gn
            b_ptrs += BLOCK_K * stride_gn

        o_base = Out_ptr + b * stride_ob
        if EVEN_M:
            g_cur = tl.load(g_base + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn).to(tl.float32)
            res = (beta_val * g_cur + alpha_val * acc).to(Out_ptr.dtype.element_ty)
            tl.store(o_base + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, res)
            if bm != bn:
                tl.store(o_base + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on, tl.trans(res))
        else:
            mn_mask = m_mask & (offs_n[None, :] < M)
            g_cur = tl.load(g_base + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn, mask=mn_mask, other=0.0).to(tl.float32)
            res = (beta_val * g_cur + alpha_val * acc).to(Out_ptr.dtype.element_ty)
            tl.store(o_base + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, res, mask=mn_mask)
            if bm != bn:
                nm_mask = n_mask & (offs_m[None, :] < M)
                tl.store(o_base + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on, tl.trans(res), mask=nm_mask)

    @triton.jit
    def _batched_ax_px_kernel(
        P_ptr, X_ptr, Out_ptr,
        stride_pb, stride_pm, stride_pk,
        stride_xb, stride_xk, stride_xn,
        stride_ob, stride_om, stride_on,
        a_val,
        M: tl.constexpr, N: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    ):
        """Batched `Out[b] = a * X[b] + P[b] @ X[b]`."""
        b = tl.program_id(0)
        tile = tl.program_id(1)
        num_n = tl.cdiv(N, BLOCK_N)
        pm = tile // num_n
        pn = tile % num_n
        offs_m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        p_ptrs = P_ptr + b * stride_pb + offs_m[:, None] * stride_pm + offs_k[None, :] * stride_pk
        x_ptrs = X_ptr + b * stride_xb + offs_k[:, None] * stride_xk + offs_n[None, :] * stride_xn
        m_mask = offs_m[:, None] < M
        n_mask = offs_n[None, :] < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, M, BLOCK_K):
            if EVEN_M and EVEN_N:
                p = tl.load(p_ptrs)
                x = tl.load(x_ptrs)
            else:
                k_mask_p = (k + offs_k[None, :]) < M
                k_mask_x = (k + offs_k[:, None]) < M
                p = tl.load(p_ptrs, mask=m_mask & k_mask_p, other=0.0)
                x = tl.load(x_ptrs, mask=k_mask_x & n_mask, other=0.0)
            acc = tl.dot(p, x, acc)
            p_ptrs += BLOCK_K * stride_pk
            x_ptrs += BLOCK_K * stride_xk

        if EVEN_M and EVEN_N:
            x0 = tl.load(X_ptr + b * stride_xb + offs_m[:, None] * stride_xk + offs_n[None, :] * stride_xn).to(tl.float32)
            res = (a_val * x0 + acc).to(Out_ptr.dtype.element_ty)
            tl.store(Out_ptr + b * stride_ob + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, res)
        else:
            mn = m_mask & n_mask
            x0 = tl.load(X_ptr + b * stride_xb + offs_m[:, None] * stride_xk + offs_n[None, :] * stride_xn, mask=mn, other=0.0).to(tl.float32)
            res = (a_val * x0 + acc).to(Out_ptr.dtype.element_ty)
            tl.store(Out_ptr + b * stride_ob + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, res, mask=mn)

    @triton.jit
    def _scale_copy_to_xa_kernel(
        Src_ptr, Dst_ptr, norm_sq_ptr,
        stride_sb, stride_db,
        eps,
        TOT: tl.constexpr, BLOCK: tl.constexpr,
    ):
        """Fused Frobenius-norm scaling + chunk copy into L2-hot `X_a` (`Dst[b] = Src[b] / max(bf16(sqrt(nsq[b])), eps)`)."""
        b = tl.program_id(0)
        tile = tl.program_id(1)
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < TOT
        nsq = tl.load(norm_sq_ptr + b)
        if nsq <= 0.0:
            tl.store(Dst_ptr + b * stride_db + offs, tl.zeros((BLOCK,), dtype=tl.bfloat16), mask=mask)
            return
        nrm = tl.maximum(tl.sqrt(nsq).to(tl.bfloat16).to(tl.float32), eps)
        inv = 1.0 / nrm
        x = tl.load(Src_ptr + b * stride_sb + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Dst_ptr + b * stride_db + offs, (x * inv).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _muon_pack_mom_kernel(
        g_ptrs_ptr, b_ptrs_ptr, work_ptr, dst_offs_ptr,
        rows_ptr, cols_ptr, trans_ptr, dst_stride_ptr,
        norm_sq_ptr,
        mom, one_minus_mom,
        NESTEROV: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused momentum EMA + optional Nesterov + optional transpose + BF16 pack + Frobenius norm_sq.
        Skips inactive slices (`g_ptr == 0`) bit-exactly without touching momentum buffer or norm_sq."""
        s = tl.program_id(0)
        g_i64 = tl.load(g_ptrs_ptr + s)
        if g_i64 == 0:
            return
        tile = tl.program_id(1)
        R = tl.load(rows_ptr + s)
        C = tl.load(cols_ptr + s)
        nt_c = tl.cdiv(C, BLOCK)
        nt_r = tl.cdiv(R, BLOCK)
        if tile >= nt_r * nt_c:
            return
        tr = tile // nt_c
        tc = tile % nt_c
        offs_r = tr * BLOCK + tl.arange(0, BLOCK)
        offs_c = tc * BLOCK + tl.arange(0, BLOCK)
        mask = (offs_r[:, None] < R) & (offs_c[None, :] < C)

        g_ptr = g_i64.to(tl.pointer_type(tl.float32))
        b_ptr = tl.load(b_ptrs_ptr + s).to(tl.pointer_type(tl.float32))
        d_ptr = work_ptr + tl.load(dst_offs_ptr + s)
        is_t = tl.load(trans_ptr + s)
        d_stride = tl.load(dst_stride_ptr + s)

        idx = offs_r[:, None] * C + offs_c[None, :]
        g = tl.load(g_ptr + idx, mask=mask, other=0.0)
        buf = tl.load(b_ptr + idx, mask=mask, other=0.0)
        buf_new = buf + one_minus_mom * (g - buf)
        tl.store(b_ptr + idx, buf_new, mask=mask)
        if NESTEROV:
            up = g + mom * (buf_new - g)
        else:
            up = buf_new
        up_bf = up.to(tl.bfloat16)
        up_f = up_bf.to(tl.float32)
        tile_ss = tl.sum(tl.where(mask, up_f * up_f, 0.0))
        tl.atomic_add(norm_sq_ptr + s, tile_ss, sem="relaxed")
        if is_t == 0:
            tl.store(d_ptr + offs_r[:, None] * d_stride + offs_c[None, :], up_bf, mask=mask)
        else:
            mask_t = (offs_c[:, None] < C) & (offs_r[None, :] < R)
            tl.store(d_ptr + offs_c[:, None] * d_stride + offs_r[None, :], tl.trans(up_bf), mask=mask_t)

    @triton.jit
    def _normuon_row_ss_kernel(
        O_ptr, ss_ptr,
        stride_ob, stride_om, stride_ok,
        stride_sb,
        M: tl.constexpr, K: tl.constexpr,
        RED_DIM: tl.constexpr,
        BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        """Compute `ss[b, r] = sum_c (O[b, r, c]^2)` along `RED_DIM in {1, 2}` from BF16 `O` in 1 read pass."""
        b = tl.program_id(0)
        tr = tl.program_id(1)
        o_base = O_ptr + b * stride_ob
        if RED_DIM == 2:
            offs_r = tr * BLOCK_R + tl.arange(0, BLOCK_R)
            r_mask = offs_r < M
            acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
            offs_c = tl.arange(0, BLOCK_C)
            for c0 in range(0, K, BLOCK_C):
                c = c0 + offs_c
                cm = r_mask[:, None] & (c[None, :] < K)
                v = tl.load(o_base + offs_r[:, None] * stride_om + c[None, :] * stride_ok, mask=cm, other=0.0).to(tl.float32)
                acc += tl.sum(v * v, axis=1)
            tl.store(ss_ptr + b * stride_sb + offs_r, acc, mask=r_mask)
        else:
            offs_k = tr * BLOCK_R + tl.arange(0, BLOCK_R)
            k_mask = offs_k < K
            acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
            offs_m = tl.arange(0, BLOCK_C)
            for m0 in range(0, M, BLOCK_C):
                m = m0 + offs_m
                mm = (m[:, None] < M) & k_mask[None, :]
                v = tl.load(o_base + m[:, None] * stride_om + offs_k[None, :] * stride_ok, mask=mm, other=0.0).to(tl.float32)
                acc += tl.sum(v * v, axis=0)
            tl.store(ss_ptr + b * stride_sb + offs_k, acc, mask=k_mask)

    @triton.jit
    def _normuon_scales_kernel(
        ss_ptr, v_ptr, scale_ptr,
        inv_in_ptr, inv_bc_ptr, mult_ptr, out_n_ptr,
        stride_sb, stride_vb, stride_scb,
        b2, one_minus_b2, neg_lr,
        MAX_OUT: tl.constexpr,
    ):
        """1 CTA per matrix: skips inactive slices (`inv_bc <= 0`), updates `v` in-place, and computes exact scale."""
        b = tl.program_id(0)
        inv_bc = tl.load(inv_bc_ptr + b)
        if inv_bc <= 0.0:
            return
        out_n = tl.load(out_n_ptr + b)
        inv_in = tl.load(inv_in_ptr + b)
        neg_lr_b = neg_lr * tl.load(mult_ptr + b)
        offs = tl.arange(0, MAX_OUT)
        mask = offs < out_n
        ss = tl.load(ss_ptr + b * stride_sb + offs, mask=mask, other=0.0)
        v_old = tl.load(v_ptr + b * stride_vb + offs, mask=mask, other=0.0)
        orig_n = tl.maximum(tl.sqrt(tl.sum(ss, axis=0)), 1e-10)
        v_new = v_old * b2 + (ss * inv_in) * one_minus_b2
        tl.store(v_ptr + b * stride_vb + offs, v_new, mask=mask)
        inv_rms = tl.math.rsqrt(v_new * inv_bc + 1e-10)
        new_n = tl.maximum(tl.sqrt(tl.sum(tl.where(mask, ss * inv_rms * inv_rms, 0.0), axis=0)), 1e-10)
        ratio = orig_n / new_n
        sc = (neg_lr_b * ratio) * inv_rms
        tl.store(scale_ptr + b * stride_scb + offs, tl.where(mask, sc, 0.0), mask=mask)

    @triton.jit
    def _muon_apply_update_kernel(
        p_ptrs_ptr, g_ptrs_ptr, work_ptr, dst_offs_ptr, sc_ptrs_ptr,
        rows_ptr, cols_ptr, trans_ptr, o_stride_ptr, red_dim_ptr,
        const_lr_ptr, wd_decay, wd_lr_scale,
        USE_NORMUON: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused weight decay + per-neuron NorMuon scale + transpose + in-place FP32 param update!
        Skips inactive slices (`g_ptr == 0`) bit-exactly (no weight decay, no update)."""
        s = tl.program_id(0)
        if tl.load(g_ptrs_ptr + s) == 0:
            return
        tile = tl.program_id(1)
        R = tl.load(rows_ptr + s)
        C = tl.load(cols_ptr + s)
        nt_c = tl.cdiv(C, BLOCK)
        nt_r = tl.cdiv(R, BLOCK)
        if tile >= nt_r * nt_c:
            return
        tr = tile // nt_c
        tc = tile % nt_c
        offs_r = tr * BLOCK + tl.arange(0, BLOCK)
        offs_c = tc * BLOCK + tl.arange(0, BLOCK)
        mask = (offs_r[:, None] < R) & (offs_c[None, :] < C)

        p_ptr = tl.load(p_ptrs_ptr + s).to(tl.pointer_type(tl.float32))
        o_ptr = work_ptr + tl.load(dst_offs_ptr + s)
        is_t = tl.load(trans_ptr + s)
        o_stride = tl.load(o_stride_ptr + s)

        p_idx = offs_r[:, None] * C + offs_c[None, :]
        p = tl.load(p_ptr + p_idx, mask=mask, other=0.0)

        if is_t == 0:
            o = tl.load(o_ptr + offs_r[:, None] * o_stride + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
        else:
            mask_t = (offs_c[:, None] < C) & (offs_r[None, :] < R)
            o_t = tl.load(o_ptr + offs_c[:, None] * o_stride + offs_r[None, :], mask=mask_t, other=0.0)
            o = tl.trans(o_t).to(tl.float32)

        if USE_NORMUON:
            sc_ptr = tl.load(sc_ptrs_ptr + s).to(tl.pointer_type(tl.float32))
            red = tl.load(red_dim_ptr + s)
            use_r = ((is_t == 0) & (red == 2)) | ((is_t == 1) & (red == 1))
            if use_r:
                sc_r = tl.load(sc_ptr + offs_r, mask=offs_r < R, other=0.0)
                p_new = p * wd_decay + o * sc_r[:, None]
            else:
                sc_c = tl.load(sc_ptr + offs_c, mask=offs_c < C, other=0.0)
                p_new = p * wd_decay + o * sc_c[None, :]
        else:
            neg_lr = tl.load(const_lr_ptr + s) * wd_lr_scale
            p_new = p * wd_decay + o * neg_lr
        tl.store(p_ptr + p_idx, p_new, mask=mask)


def can_triton_muon(device: torch.device, dtype: torch.dtype) -> bool:
    return HAS_TRITON and device.type == "cuda" and dtype == torch.float32


def _pick_syrk_cfg(M: int, K: int):
    bm = 64 if M >= 64 else 32
    bk = 64 if (K >= 64 and K % 64 == 0 and M >= 256) else 32
    if M == 384 and K == 512:
        return 64, 32, 4, 2
    if M == 384 and K >= 1024:
        return 64, 32, 4, 4
    return bm, bk, 4, 3


def _pick_poly_cfg(M: int):
    if M == 384:
        return 64, 64, 4, 3
    if M == 128:
        return 64, 64, 4, 4
    bm = 64 if M >= 64 else 32
    return bm, 32, 4, 3


def _pick_ax_cfg(M: int, N: int):
    if M == 384 and N == 512:
        return 128, 64, 64, 4, 3
    if M == 384 and N >= 1024:
        return 128, 64, 32, 4, 4
    bm = 64 if M >= 64 else 32
    bn = 64 if N >= 64 else 32
    bk = 32
    return bm, bn, bk, 4, 3


def _chunk_size(N: int, M: int, K: int) -> int:
    # Choose L2-resident chunk size (~54 MB working set fits Ada 64 MB & Blackwell 96+ MB L2)
    bytes_per_mat = (2 * M * K + 2 * M * M) * 2
    max_ch = max(1, (54 * 1024 * 1024) // max(bytes_per_mat, 1))
    if N <= max_ch:
        return N
    n_ch = (N + max_ch - 1) // max_ch
    return (N + n_ch - 1) // n_ch


def _scratch_elems(ch: int, M: int, K: int) -> int:
    # Align each sub-buffer to 128 bf16 elements (256 bytes) for guaranteed 16-byte alignment
    def _a(n): return ((n + 127) // 128) * 128
    return 2 * _a(ch * M * M) + 2 * _a(ch * M * K)


def orthogonal_triton(
    stacks: list[torch.Tensor],
    coefficients,
    steps: int,
    eps: float,
    scratch: dict | None = None,
    pre_normed: bool = False,
    aol: bool = False,
    norm_sq_list: list[torch.Tensor] | None = None,
    inplace: bool = False,
    flat_scratch: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """L2-cache-chunked symmetric Triton Newton-Schulz / Polar Express / Turbo-Muon AOL.
    `coefficients` may be a 3-tuple `(a, b, c)` (repeated `steps` times) OR a sequence of `steps` 3-tuples.
    `stacks` are BF16 `(N, M, K)` tensors with `M <= K`. When `inplace=True`, overwrites `stacks[bi]` in-place
    with zero `X_out` allocation."""
    if isinstance(coefficients[0], (tuple, list)):
        sched = list(coefficients)[:steps]
    else:
        sched = [coefficients] * steps
    n_steps = len(sched)
    outs = []
    for bi, g in enumerate(stacks):
        N, M, K = g.shape
        dev = g.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        stream = _cur_stream(dev_idx)
        ch = _chunk_size(N, M, K)

        def _a(n): return ((n + 127) // 128) * 128
        mm_sz = _a(ch * M * M)
        mk_sz = _a(ch * M * K)
        need = 2 * mm_sz + 2 * mk_sz
        if flat_scratch is not None and flat_scratch.numel() >= need:
            fs = flat_scratch
        else:
            fs = torch.empty((need,), device=dev, dtype=torch.bfloat16)
        G_buf = fs[0:ch * M * M].view(ch, M, M)
        P_buf = fs[mm_sz:mm_sz + ch * M * M].view(ch, M, M)
        X_a = fs[2 * mm_sz:2 * mm_sz + ch * M * K].view(ch, M, K)
        X_b = fs[2 * mm_sz + mk_sz:2 * mm_sz + mk_sz + ch * M * K].view(ch, M, K)
        X_out = g if inplace else torch.empty_like(g)

        bm_g, bk_g, nw_g, ns_g = _pick_syrk_cfg(M, K)
        nb_g = triton.cdiv(M, bm_g)
        nt_g = nb_g * (nb_g + 1) // 2
        ev_mg, ev_kg = (M % bm_g == 0), (K % bk_g == 0)

        bm_p, bk_p, nw_p, ns_p = _pick_poly_cfg(M)
        nb_p = triton.cdiv(M, bm_p)
        nt_p = nb_p * (nb_p + 1) // 2
        ev_mp = (M % bm_p == 0) and (M % bk_p == 0)

        bm_x, bn_x, bk_x, nw_x, ns_x = _pick_ax_cfg(M, K)
        tx_n = triton.cdiv(M, bm_x) * triton.cdiv(K, bn_x)
        ev_mx, ev_nx = (M % bm_x == 0 and M % bk_x == 0), (K % bn_x == 0)

        nsq_b = None if norm_sq_list is None else norm_sq_list[bi]
        tot_mk = M * K
        sc_tiles = triton.cdiv(tot_mk, 1024)

        for s in range(0, N, ch):
            e = min(s + ch, N)
            nb = e - s
            gb = G_buf[:nb]
            pb = P_buf[:nb]
            xa = X_a[:nb]
            xb = X_b[:nb]
            g_ch = g[s:e]
            if nsq_b is not None and not aol:
                nsq_ch = nsq_b[s:e]
                al_sc = ((g_ch.data_ptr() | xa.data_ptr() | nsq_ch.data_ptr()) & 15) == 0
                ss_sc = (_s_sig(g_ch.stride(0)), _s_sig(xa.stride(0)))
                _run_ck(
                    ("sc_xa", dev_idx, al_sc, ss_sc, tot_mk),
                    _scale_copy_to_xa_kernel, nb, sc_tiles, 1, stream,
                    (g_ch, xa, nsq_ch, g_ch.stride(0), xa.stride(0), float(eps)),
                    dict(TOT=tot_mk, BLOCK=1024, num_warps=4),
                )
                cur = xa
                nxt = xb
            elif not pre_normed and not aol:
                nrm = g_ch.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
                torch.div(g_ch, nrm, out=xa)
                cur = xa
                nxt = xb
            else:
                cur = g_ch
                nxt = xa

            for st, (a_v, b_v, c_v) in enumerate(sched):
                if st == 0 and aol:
                    al_g = ((cur.data_ptr() | gb.data_ptr()) & 15) == 0
                    ss_g = (_s_sig(cur.stride(0)), _s_sig(cur.stride(1)), _s_sig(cur.stride(2)),
                            _s_sig(gb.stride(0)), _s_sig(gb.stride(1)), _s_sig(gb.stride(2)))
                    _run_ck(
                        ("syrk", dev_idx, al_g, ss_g, M, K, bm_g, bk_g, nb_g, ev_mg, ev_kg, nw_g, ns_g),
                        _batched_syrk_kernel, nb, nt_g, 1, stream,
                        (cur, gb, cur.stride(0), cur.stride(1), cur.stride(2),
                         gb.stride(0), gb.stride(1), gb.stride(2)),
                        dict(M=M, K=K, BLOCK_M=bm_g, BLOCK_K=bk_g, NUM_BLOCKS_M=nb_g,
                             EVEN_M=ev_mg, EVEN_K=ev_kg, num_warps=nw_g, num_stages=ns_g),
                    )
                    s_row = gb.float().abs().sum(dim=-1, keepdim=True).clamp(min=eps).rsqrt().to(torch.bfloat16)
                    torch.mul(cur, s_row, out=xa)
                    cur = xa
                    nxt = xb
                    gb.mul_(s_row).mul_(s_row.mT)
                else:
                    al_g = ((cur.data_ptr() | gb.data_ptr()) & 15) == 0
                    ss_g = (_s_sig(cur.stride(0)), _s_sig(cur.stride(1)), _s_sig(cur.stride(2)),
                            _s_sig(gb.stride(0)), _s_sig(gb.stride(1)), _s_sig(gb.stride(2)))
                    _run_ck(
                        ("syrk", dev_idx, al_g, ss_g, M, K, bm_g, bk_g, nb_g, ev_mg, ev_kg, nw_g, ns_g),
                        _batched_syrk_kernel, nb, nt_g, 1, stream,
                        (cur, gb, cur.stride(0), cur.stride(1), cur.stride(2),
                         gb.stride(0), gb.stride(1), gb.stride(2)),
                        dict(M=M, K=K, BLOCK_M=bm_g, BLOCK_K=bk_g, NUM_BLOCKS_M=nb_g,
                             EVEN_M=ev_mg, EVEN_K=ev_kg, num_warps=nw_g, num_stages=ns_g),
                    )

                al_p = ((gb.data_ptr() | pb.data_ptr()) & 15) == 0
                ss_p = (_s_sig(gb.stride(0)), _s_sig(gb.stride(1)), _s_sig(gb.stride(2)),
                        _s_sig(pb.stride(0)), _s_sig(pb.stride(1)), _s_sig(pb.stride(2)))
                _run_ck(
                    ("poly", dev_idx, al_p, ss_p, M, bm_p, bk_p, nb_p, ev_mp, nw_p, ns_p),
                    _batched_syrk_poly_kernel, nb, nt_p, 1, stream,
                    (gb, pb, gb.stride(0), gb.stride(1), gb.stride(2),
                     pb.stride(0), pb.stride(1), pb.stride(2), float(b_v), float(c_v)),
                    dict(M=M, BLOCK_M=bm_p, BLOCK_K=bk_p, NUM_BLOCKS_M=nb_p,
                         EVEN_M=ev_mp, num_warps=nw_p, num_stages=ns_p),
                )

                dst = X_out[s:e] if st == n_steps - 1 else nxt
                al_x = ((pb.data_ptr() | cur.data_ptr() | dst.data_ptr()) & 15) == 0
                ss_x = (_s_sig(pb.stride(0)), _s_sig(pb.stride(1)), _s_sig(pb.stride(2)),
                        _s_sig(cur.stride(0)), _s_sig(cur.stride(1)), _s_sig(cur.stride(2)),
                        _s_sig(dst.stride(0)), _s_sig(dst.stride(1)), _s_sig(dst.stride(2)))
                _run_ck(
                    ("axpx", dev_idx, al_x, ss_x, M, K, bm_x, bn_x, bk_x, ev_mx, ev_nx, nw_x, ns_x),
                    _batched_ax_px_kernel, nb, tx_n, 1, stream,
                    (pb, cur, dst,
                     pb.stride(0), pb.stride(1), pb.stride(2),
                     cur.stride(0), cur.stride(1), cur.stride(2),
                     dst.stride(0), dst.stride(1), dst.stride(2), float(a_v)),
                    dict(M=M, N=K, BLOCK_M=bm_x, BLOCK_N=bn_x, BLOCK_K=bk_x,
                         EVEN_M=ev_mx, EVEN_N=ev_nx, num_warps=nw_x, num_stages=ns_x),
                )
                cur = dst
                nxt = xb if (dst is xa) else xa
        outs.append(X_out)
    return outs


class FusedMuonPlan:
    """Zero-persistent-VRAM Triton execution plan for `train.Muon.step()` (one plan per param group;
    handles arbitrary `p.grad is None` subsets bit-exactly, 3 merged shape buckets, ephemeral L2-chunked
    in-place SYRK NS, zero-alloc NorMuon + in-place update)."""

    def __init__(self, all_ps, adjust_lr_fn, adjust_lr_helper, normuon: bool):
        dev = all_ps[0].device
        self.dev = dev
        self.dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        self.normuon = bool(normuon)
        self.ps = list(all_ps)

        # Build flat slice list across 2D Linear and 3D stacked MoE params
        raw_slices = []  # (pi, ei_or_None, a_orig, b_orig, tall, red_dim, in_dim, out_dim)
        for pi, p in enumerate(self.ps):
            if p.ndim == 2:
                a, b = p.shape
                t_flag = a > b
                raw_slices.append((pi, None, a, b, t_flag, 1 if t_flag else 2, b, a))
            else:
                E, a, b = p.shape
                t_flag = a > b
                red = 2 if t_flag else 1
                for ei in range(E):
                    raw_slices.append((pi, ei, a, b, t_flag, red, a, b))

        ns_sizes = [(b, a) if t else (a, b) for _, _, a, b, t, _, _, _ in raw_slices]
        max_a = max(a for a, _ in ns_sizes)
        max_b = max(b for _, b in ns_sizes)
        actual_el = sum(a * b for a, b in ns_sizes)
        split_size = max_b >= 512 and len(raw_slices) * max_a * max_b > 2 * actual_el

        # Merge into pure shape buckets (3 buckets on bundle_v2 instead of 6!)
        grps: dict = {}
        for si, (a, b) in enumerate(ns_sizes):
            sz_k = ((0, 0) if a <= 128 else ((1, 0) if b <= 512 else (2, b))) if split_size else (0, 0)
            grps.setdefault(sz_k, []).append(si)

        # Within each bucket, sort by (red_dim, orig_si) so red_dim=1 and red_dim=2 are contiguous
        # AND every 3D MoE tensor's E slices stay contiguous!
        self.bucket_spans: list[tuple[int, int, int, int, int]] = []  # (s_start, nb, ba, bb, elem_offset)
        self.red_subranges: list[tuple[int, int, int, int, int]] = []  # (bi, local_j0, global_s0, count, red_dim)

        dst_elem_offs_list = []
        dst_strides_list = []
        p_ptrs_list = []
        rows_list = []
        cols_list = []
        trans_list = []
        red_list = []
        inv_in_list = []
        out_n_list = []
        mult_list = []
        self.slice_param_meta: list[tuple[int, int]] = []
        self.slice_pi: list[int] = []
        self.param_slice_pos: list[list[int]] = [[] for _ in range(len(self.ps))]
        self._pad_ranges: list[tuple[int, int]] = []

        g_off = 0
        elem_cursor = 0
        max_scr = 0
        for bi, k in enumerate(sorted(grps)):
            ix = sorted(grps[k], key=lambda si: (raw_slices[si][5], si))
            ba = max(ns_sizes[si][0] for si in ix)
            bb = max(ns_sizes[si][1] for si in ix)
            nb = len(ix)
            # Align each bucket start in work_buf to 128 bf16 elements (256 bytes)
            elem_cursor = ((elem_cursor + 127) // 128) * 128
            self.bucket_spans.append((g_off, nb, ba, bb, elem_cursor))
            ch = _chunk_size(nb, ba, bb)
            max_scr = max(max_scr, _scratch_elems(ch, ba, bb))

            j = 0
            while j < nb:
                r_cur = raw_slices[ix[j]][5]
                j1 = j + 1
                while j1 < nb and raw_slices[ix[j1]][5] == r_cur:
                    j1 += 1
                self.red_subranges.append((bi, j, g_off + j, j1 - j, r_cur))
                j = j1

            mat_elems = ba * bb
            for j, si in enumerate(ix):
                pi, ei, a_o, b_o, t_flag, red, in_d, out_d = raw_slices[si]
                if ns_sizes[si][0] != ba or ns_sizes[si][1] != bb:
                    e0 = elem_cursor + j * mat_elems
                    self._pad_ranges.append((e0, e0 + mat_elems))
                p = self.ps[pi]
                elem_off = 0 if ei is None else (ei * a_o * b_o)
                byte_off = elem_off * 4
                s_idx = g_off + j
                self.param_slice_pos[pi].append(s_idx)
                self.slice_param_meta.append((pi, byte_off))
                self.slice_pi.append(pi)
                p_ptrs_list.append(p.data_ptr() + byte_off)
                dst_elem_offs_list.append(elem_cursor + j * mat_elems)
                dst_strides_list.append(bb)
                rows_list.append(a_o)
                cols_list.append(b_o)
                trans_list.append(1 if t_flag else 0)
                red_list.append(red)
                inv_in_list.append(1.0 / float(in_d))
                out_n_list.append(out_d)
                mult_list.append(float(adjust_lr_helper(1.0, adjust_lr_fn, p.shape[-2:])))
            elem_cursor += nb * mat_elems
            g_off += nb

        self.total_work_elems = elem_cursor
        self.max_scratch_elems = max_scr
        self.n_slices = g_off
        self.BLOCK = 64
        self.max_tiles = max(
            triton.cdiv(r, self.BLOCK) * triton.cdiv(c, self.BLOCK)
            for r, c in zip(rows_list, cols_list)
        )

        # Tiny persistent metadata ONLY (<1.5 MB total; ZERO activation/NS scratch held between steps!)
        self.p_ptrs = torch.tensor(p_ptrs_list, device=dev, dtype=torch.int64)
        self.dst_elem_offs = torch.tensor(dst_elem_offs_list, device=dev, dtype=torch.int64)
        self.dst_strides = torch.tensor(dst_strides_list, device=dev, dtype=torch.int32)
        self.rows = torch.tensor(rows_list, device=dev, dtype=torch.int32)
        self.cols = torch.tensor(cols_list, device=dev, dtype=torch.int32)
        self.trans = torch.tensor(trans_list, device=dev, dtype=torch.int32)
        self.red_dim = torch.tensor(red_list, device=dev, dtype=torch.int32)
        self.mult = torch.tensor(mult_list, device=dev, dtype=torch.float32)
        self.norm_sq = torch.empty((self.n_slices,), device=dev, dtype=torch.float32)

        # Single 2*n_slices pinned H2D staging buffer for (g_ptrs, b_ptrs)
        self.gb_ptrs_cpu = torch.empty((2, self.n_slices), dtype=torch.int64, pin_memory=True)
        self.gb_ptrs_gpu = torch.empty((2, self.n_slices), device=dev, dtype=torch.int64)

        self._v_aliased = [False] * len(self.ps)
        if self.normuon:
            max_out_raw = max(out_n_list)
            self.max_out_pad = max(16, triton.next_power_of_2(max_out_raw))
            self.ss_all = torch.empty((self.n_slices, self.max_out_pad), device=dev, dtype=torch.float32)
            self.v_all = torch.zeros((self.n_slices, self.max_out_pad), device=dev, dtype=torch.float32)
            self.scale_all = torch.empty((self.n_slices, self.max_out_pad), device=dev, dtype=torch.float32)
            self.inv_in = torch.tensor(inv_in_list, device=dev, dtype=torch.float32)
            self.out_n = torch.tensor(out_n_list, device=dev, dtype=torch.int32)
            self.inv_bc_cpu = torch.empty((self.n_slices,), dtype=torch.float32, pin_memory=True)
            self.inv_bc_gpu = torch.empty((self.n_slices,), device=dev, dtype=torch.float32)
            sc_base = self.scale_all.data_ptr()
            sc_stride_bytes = self.max_out_pad * 4
            self.sc_ptrs = torch.tensor(
                [sc_base + s * sc_stride_bytes for s in range(self.n_slices)],
                device=dev, dtype=torch.int64,
            )
        else:
            self.sc_ptrs = self.p_ptrs

    def _alias_v_for_param(self, pi: int, p: torch.Tensor, st: dict):
        s_pos = self.param_slice_pos[pi]
        v_st = st["normuon_v"]
        s0 = s_pos[0]
        if p.ndim == 2:
            out_d = p.size(0)
            self.v_all[s0, :out_d].copy_(v_st.view(out_d))
            st["normuon_v"] = self.v_all[s0, :out_d].view(out_d, 1)
        else:
            E, out_d = p.size(0), p.size(2)
            assert s_pos == list(range(s0, s0 + E)), "3D MoE slices must be consecutive"
            self.v_all[s0:s0 + E, :out_d].copy_(v_st.view(E, out_d))
            st["normuon_v"] = self.v_all[s0:s0 + E, :out_d].unsqueeze(1)
        self._v_aliased[pi] = True

    def step(
        self, grads, state, lr: float, wd: float, mom: float, nesterov: bool,
        ns_coeffs, ns_steps: int, eps: float, normuon_beta2: float, aol: bool = False,
    ):
        dev = self.dev
        dev_idx = self.dev_idx
        stream = _cur_stream(dev_idx)

        # 1. Refresh (g_ptrs, b_ptrs) via one 2.8 KB pinned async H2D copy; skip inactive (`grad is None`) slices!
        g_bases = [0 if g is None else g.data_ptr() for g in grads]
        b_bases = []
        for pi, p in enumerate(self.ps):
            if g_bases[pi] == 0:
                b_bases.append(0)
            else:
                st = state[p]
                b_bases.append(st["momentum_buffer"].data_ptr())
                if self.normuon and not self._v_aliased[pi]:
                    self._alias_v_for_param(pi, p, st)

        g_list = [0 if g_bases[pi] == 0 else (g_bases[pi] + bo) for pi, bo in self.slice_param_meta]
        b_list = [0 if b_bases[pi] == 0 else (b_bases[pi] + bo) for pi, bo in self.slice_param_meta]
        self.gb_ptrs_cpu[0].copy_(torch.tensor(g_list, dtype=torch.int64))
        self.gb_ptrs_cpu[1].copy_(torch.tensor(b_list, dtype=torch.int64))
        self.gb_ptrs_gpu.copy_(self.gb_ptrs_cpu, non_blocking=True)
        g_ptrs_gpu = self.gb_ptrs_gpu[0]
        b_ptrs_gpu = self.gb_ptrs_gpu[1]

        # Ephemeral work buffer (75 MB) + shared L2 scratch (54 MB) — 0 MB VRAM held outside step()!
        # Inactive slices (`g_ptr == 0`) have `norm_sq == 0` so `_scale_copy_to_xa_kernel` writes zeros without reading `work_buf`;
        # only slices padded to a larger bucket `(ba, bb)` need pre-zeroing (typically 0 slices -> skips 75 MB `0.20ms` memset!).
        work_buf = torch.empty((self.total_work_elems,), device=dev, dtype=torch.bfloat16)
        for e0, e1 in self._pad_ranges:
            work_buf[e0:e1].zero_()
        flat_scratch = torch.empty((self.max_scratch_elems,), device=dev, dtype=torch.bfloat16)

        self.norm_sq.zero_()
        al_pk = ((g_ptrs_gpu.data_ptr() | b_ptrs_gpu.data_ptr() | work_buf.data_ptr() | self.dst_elem_offs.data_ptr()) & 15) == 0
        _run_ck(
            ("pack_mom", dev_idx, al_pk, bool(nesterov), self.BLOCK),
            _muon_pack_mom_kernel, self.n_slices, self.max_tiles, 1, stream,
            (g_ptrs_gpu, b_ptrs_gpu, work_buf, self.dst_elem_offs,
             self.rows, self.cols, self.trans, self.dst_strides,
             self.norm_sq, float(mom), float(1.0 - mom)),
            dict(NESTEROV=bool(nesterov), BLOCK=self.BLOCK, num_warps=4),
        )

        # 2. In-place L2-chunked Symmetric Triton NS / Polar Express / AOL (fused norm-scale -> X_a, writes back to work_buf!)
        batches = [
            work_buf[eoff:eoff + nb * ba * bb].view(nb, ba, bb)
            for (_, nb, ba, bb, eoff) in self.bucket_spans
        ]
        norm_sq_list = [self.norm_sq[s0:s0 + nb] for (s0, nb, _, _, _) in self.bucket_spans]
        outs = orthogonal_triton(
            batches, ns_coeffs, ns_steps, eps,
            pre_normed=False, aol=aol, norm_sq_list=norm_sq_list,
            inplace=True, flat_scratch=flat_scratch,
        )
        del flat_scratch

        # 3. Zero-alloc NorMuon scales (reads BF16 outs ONCE, updates v_all in-place, skips inactive slices)
        if self.normuon:
            b2 = float(normuon_beta2)
            inv_by_p = []
            all_active = True
            first_inv = None
            all_same = True
            for pi, p in enumerate(self.ps):
                if g_bases[pi] == 0:
                    inv_by_p.append(0.0)
                    all_active = False
                    all_same = False
                else:
                    st = state[p]
                    ns_i = int(st.get("normuon_step", 0)) + 1
                    st["normuon_step"] = ns_i
                    iv = 1.0 / (1.0 - (b2 ** ns_i))
                    inv_by_p.append(iv)
                    if first_inv is None:
                        first_inv = iv
                    elif iv != first_inv:
                        all_same = False
            if all_active and all_same and first_inv is not None:
                self.inv_bc_gpu.fill_(first_inv)
            else:
                self.inv_bc_cpu.copy_(torch.tensor([inv_by_p[pi] for pi in self.slice_pi], dtype=torch.float32))
                self.inv_bc_gpu.copy_(self.inv_bc_cpu, non_blocking=True)

            for bi, j0, gs0, cnt, rdim in self.red_subranges:
                ob_sub = outs[bi][j0:j0 + cnt]
                ss_sub = self.ss_all[gs0:gs0 + cnt]
                _, M, K = ob_sub.shape
                out_len = M if rdim == 2 else K
                br = 32 if out_len >= 128 else 16
                bc = 64
                al_rs = ((ob_sub.data_ptr() | ss_sub.data_ptr()) & 15) == 0
                ss_rs = (_s_sig(ob_sub.stride(0)), _s_sig(ob_sub.stride(1)), _s_sig(ob_sub.stride(2)), _s_sig(ss_sub.stride(0)))
                _run_ck(
                    ("row_ss", dev_idx, al_rs, ss_rs, M, K, rdim, br, bc),
                    _normuon_row_ss_kernel, cnt, triton.cdiv(out_len, br), 1, stream,
                    (ob_sub, ss_sub,
                     ob_sub.stride(0), ob_sub.stride(1), ob_sub.stride(2),
                     ss_sub.stride(0)),
                    dict(M=M, K=K, RED_DIM=rdim, BLOCK_R=br, BLOCK_C=bc, num_warps=4),
                )

            al_ns = ((self.ss_all.data_ptr() | self.v_all.data_ptr() | self.scale_all.data_ptr()) & 15) == 0
            ss_ns = (_s_sig(self.ss_all.stride(0)), _s_sig(self.v_all.stride(0)), _s_sig(self.scale_all.stride(0)))
            _run_ck(
                ("nm_sc", dev_idx, al_ns, ss_ns, self.max_out_pad),
                _normuon_scales_kernel, self.n_slices, 1, 1, stream,
                (self.ss_all, self.v_all, self.scale_all,
                 self.inv_in, self.inv_bc_gpu, self.mult, self.out_n,
                 self.ss_all.stride(0), self.v_all.stride(0), self.scale_all.stride(0),
                 b2, float(1.0 - b2), float(-lr)),
                dict(MAX_OUT=self.max_out_pad, num_warps=4),
            )

        # 4. Fused weight decay + transpose + NorMuon scale + in-place FP32 param update (1 launch!)
        wd_decay = float(1.0 - lr * wd)
        al_ap = ((self.p_ptrs.data_ptr() | g_ptrs_gpu.data_ptr() | work_buf.data_ptr() | self.sc_ptrs.data_ptr()) & 15) == 0
        _run_ck(
            ("apply_upd", dev_idx, al_ap, self.normuon, self.BLOCK),
            _muon_apply_update_kernel, self.n_slices, self.max_tiles, 1, stream,
            (self.p_ptrs, g_ptrs_gpu, work_buf, self.dst_elem_offs, self.sc_ptrs,
             self.rows, self.cols, self.trans, self.dst_strides, self.red_dim,
             self.mult, wd_decay, float(-lr)),
            dict(USE_NORMUON=self.normuon, BLOCK=self.BLOCK, num_warps=4),
        )
        # Raw Triton pointer stores bypass ATen's in-place dispatch and do NOT advance `p._version`.
        # Bump version counters on every updated parameter (0 GPU launches, ~1us C++ metadata op) so
        # `_version`-stamped BF16/fused caches (`MoEMLP._w_fc_cast/_w_out_cast`, `Block._qkva_cache`,
        # `Memory._w_q_cache/_w_o_cache`, `head.cast_table_cached`) never serve stale weights!
        active_ps = [p for pi, p in enumerate(self.ps) if g_bases[pi] != 0]
        if active_ps:
            _inc_ver = getattr(torch._C, "_increment_version", None)
            if _inc_ver is not None:
                _inc_ver(active_ps)
            else:
                for p in active_ps:
                    p.view(-1)[:0].zero_()
