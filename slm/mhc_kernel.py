"""Fused Triton kernel for N325/v6 mHC/xHC lane update (`SLM._mhc_write_2d` + optional `on` mask).

Replaces ~10 forward kernels (8 tiny Sinkhorn kernels + pairwise top-k + softmax + bmm + blend + where)
and ~18 backward kernels per pass with 1 forward kernel + 1 backward kernel (exact fp32 Sinkhorn & ST top-k
math in registers for S <= 16, tiled over D in BLOCK_D=64 slices for zero register spilling).
Registered via `torch.library.custom_op` + `register_autograd` for zero-graph-break `torch.compile(fullgraph=True)`
AND eager `SLM.step()` decode.
"""
import torch
import triton
import triton.language as tl

from .triton_util import cur_stream, dev_idx, run_ck, s_sig


@triton.jit
def _mhc_write_fwd_kernel(
    raw_ptr, delta_ptr, s_ptr, mo_ptr, on_ptr, out_ptr,
    stride_raw, stride_db, stride_sb, stride_ss, stride_ob, stride_os, stride_mos,
    S: tl.constexpr, BLOCK_S: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    K_TOP: tl.constexpr, HAS_ON: tl.constexpr,
):
    row = tl.program_id(0)
    si = tl.arange(0, BLOCK_S)
    sj = tl.arange(0, BLOCK_S)
    mask_s = si < S

    is_on = True
    if HAS_ON:
        is_on = tl.load(on_ptr + row) != 0

    if not is_on:
        for d0 in tl.static_range(0, D, BLOCK_D):
            di = d0 + tl.arange(0, BLOCK_D)
            mask_d = di < D
            mask_sd = mask_s[:, None] & mask_d[None, :]
            sc = tl.load(s_ptr + row * stride_sb + si[:, None] * stride_ss + di[None, :], mask=mask_sd, other=0.0)
            tl.store(out_ptr + row * stride_ob + si[:, None] * stride_os + di[None, :], sc, mask=mask_sd)
    else:
        raw_w = tl.load(raw_ptr + row * stride_raw + si, mask=mask_s, other=-1e30).to(tl.float32)
        sig = tl.sigmoid(raw_w)
        if K_TOP > 0:
            a = raw_w[:, None]
            b = raw_w[None, :]
            tie = sj[None, :] < si[:, None]
            gt = mask_s[None, :] & ((b > a) | ((b == a) & tie))
            rank = tl.sum(gt.to(tl.int32), axis=1)
            m_top = (rank < K_TOP).to(tl.float32)
            g_w = tl.where(mask_s, sig * m_top, 0.0)
        else:
            g_w = tl.where(mask_s, sig, 0.0)

        mask_ij = mask_s[:, None] & mask_s[None, :]
        h_off = S + si[:, None] * S + sj[None, :]
        h_val = tl.load(raw_ptr + row * stride_raw + h_off, mask=mask_ij, other=-1e30).to(tl.float32)
        h_max = tl.max(h_val, axis=1)[:, None]
        M = tl.where(mask_ij, tl.exp(h_val - h_max), 0.0)
        for _ in tl.static_range(4):
            rs = tl.maximum(tl.sum(M, axis=1)[:, None], 1e-6)
            M = tl.where(mask_ij, M / rs, 0.0)
            cs = tl.maximum(tl.sum(M, axis=0)[None, :], 1e-6)
            M = tl.where(mask_ij, M / cs, 0.0)

        for d0 in tl.static_range(0, D, BLOCK_D):
            di = d0 + tl.arange(0, BLOCK_D)
            mask_d = di < D
            mask_sd = mask_s[:, None] & mask_d[None, :]
            mixed = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)
            for l in tl.static_range(S):
                sl = tl.load(s_ptr + row * stride_sb + l * stride_ss + di, mask=mask_d, other=0.0).to(tl.float32)
                ml = tl.sum(tl.where(sj[None, :] == l, M, 0.0), axis=1)
                mixed += ml[:, None] * sl[None, :]
            del_v = tl.load(delta_ptr + row * stride_db + di, mask=mask_d, other=0.0).to(tl.float32)
            mo = tl.load(mo_ptr + si[:, None] * stride_mos + di[None, :], mask=mask_sd, other=0.0).to(tl.float32)
            out_v = (1.0 - g_w[:, None]) * mixed + g_w[:, None] * (del_v[None, :] * mo)
            tl.store(out_ptr + row * stride_ob + si[:, None] * stride_os + di[None, :],
                     out_v.to(out_ptr.dtype.element_ty), mask=mask_sd)


@triton.jit
def _mhc_write_bwd_kernel(
    go_ptr, raw_ptr, delta_ptr, s_ptr, mo_ptr, on_ptr,
    draw_ptr, ddelta_ptr, ds_ptr, dmo_part_ptr,
    stride_go_b, stride_go_s, stride_raw, stride_db, stride_sb, stride_ss, stride_dsb, stride_dss, stride_mos,
    stride_dmp_g, stride_dmp_s,
    S: tl.constexpr, BLOCK_S: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    K_TOP: tl.constexpr, HAS_ON: tl.constexpr, PART_MASK: tl.constexpr,
):
    row = tl.program_id(0)
    si = tl.arange(0, BLOCK_S)
    sj = tl.arange(0, BLOCK_S)
    mask_s = si < S
    mask_ij = mask_s[:, None] & mask_s[None, :]

    is_on = True
    if HAS_ON:
        is_on = tl.load(on_ptr + row) != 0

    if not is_on:
        z_d = tl.zeros((BLOCK_D,), dtype=ddelta_ptr.dtype.element_ty)
        for d0 in tl.static_range(0, D, BLOCK_D):
            di = d0 + tl.arange(0, BLOCK_D)
            mask_d = di < D
            mask_sd = mask_s[:, None] & mask_d[None, :]
            gc = tl.load(go_ptr + row * stride_go_b + si[:, None] * stride_go_s + di[None, :], mask=mask_sd, other=0.0)
            tl.store(ds_ptr + row * stride_dsb + si[:, None] * stride_dss + di[None, :], gc.to(ds_ptr.dtype.element_ty), mask=mask_sd)
            tl.store(ddelta_ptr + row * stride_db + di, z_d, mask=mask_d)
        z_s = tl.zeros((BLOCK_S,), dtype=draw_ptr.dtype.element_ty)
        tl.store(draw_ptr + row * stride_raw + si, z_s, mask=mask_s)
        z_ij = tl.zeros((BLOCK_S, BLOCK_S), dtype=draw_ptr.dtype.element_ty)
        tl.store(draw_ptr + row * stride_raw + S + si[:, None] * S + sj[None, :], z_ij, mask=mask_ij)
    else:
        raw_w = tl.load(raw_ptr + row * stride_raw + si, mask=mask_s, other=-1e30).to(tl.float32)
        sig = tl.sigmoid(raw_w)
        if K_TOP > 0:
            a = raw_w[:, None]
            b = raw_w[None, :]
            tie = sj[None, :] < si[:, None]
            gt = mask_s[None, :] & ((b > a) | ((b == a) & tie))
            rank = tl.sum(gt.to(tl.int32), axis=1)
            m_top = (rank < K_TOP).to(tl.float32)
            g_w = tl.where(mask_s, sig * m_top, 0.0)
            rw_max = tl.max(raw_w, axis=0)
            ex_w = tl.where(mask_s, tl.exp(raw_w - rw_max), 0.0)
            p_soft = ex_w / tl.sum(ex_w, axis=0)
        else:
            m_top = tl.where(mask_s, 1.0, 0.0)
            g_w = tl.where(mask_s, sig, 0.0)
            p_soft = tl.zeros((BLOCK_S,), dtype=tl.float32)

        h_off = S + si[:, None] * S + sj[None, :]
        h_val = tl.load(raw_ptr + row * stride_raw + h_off, mask=mask_ij, other=-1e30).to(tl.float32)
        h_max = tl.max(h_val, axis=1)[:, None]
        M0 = tl.where(mask_ij, tl.exp(h_val - h_max), 0.0)

        r0_raw = tl.sum(M0, axis=1)[:, None]
        r0 = tl.maximum(r0_raw, 1e-6)
        A0 = tl.where(mask_ij, M0 / r0, 0.0)
        c0_raw = tl.sum(A0, axis=0)[None, :]
        c0 = tl.maximum(c0_raw, 1e-6)
        M1 = tl.where(mask_ij, A0 / c0, 0.0)

        r1_raw = tl.sum(M1, axis=1)[:, None]
        r1 = tl.maximum(r1_raw, 1e-6)
        A1 = tl.where(mask_ij, M1 / r1, 0.0)
        c1_raw = tl.sum(A1, axis=0)[None, :]
        c1 = tl.maximum(c1_raw, 1e-6)
        M2 = tl.where(mask_ij, A1 / c1, 0.0)

        r2_raw = tl.sum(M2, axis=1)[:, None]
        r2 = tl.maximum(r2_raw, 1e-6)
        A2 = tl.where(mask_ij, M2 / r2, 0.0)
        c2_raw = tl.sum(A2, axis=0)[None, :]
        c2 = tl.maximum(c2_raw, 1e-6)
        M3 = tl.where(mask_ij, A2 / c2, 0.0)

        r3_raw = tl.sum(M3, axis=1)[:, None]
        r3 = tl.maximum(r3_raw, 1e-6)
        A3 = tl.where(mask_ij, M3 / r3, 0.0)
        c3_raw = tl.sum(A3, axis=0)[None, :]
        c3 = tl.maximum(c3_raw, 1e-6)
        M4 = tl.where(mask_ij, A3 / c3, 0.0)

        slot = row & PART_MASK
        dM = tl.zeros((BLOCK_S, BLOCK_S), dtype=tl.float32)
        d_gw = tl.zeros((BLOCK_S,), dtype=tl.float32)

        for d0 in tl.static_range(0, D, BLOCK_D):
            di = d0 + tl.arange(0, BLOCK_D)
            mask_d = di < D
            mask_sd = mask_s[:, None] & mask_d[None, :]
            go = tl.load(go_ptr + row * stride_go_b + si[:, None] * stride_go_s + di[None, :], mask=mask_sd, other=0.0).to(tl.float32)
            del_v = tl.load(delta_ptr + row * stride_db + di, mask=mask_d, other=0.0).to(tl.float32)
            mo = tl.load(mo_ptr + si[:, None] * stride_mos + di[None, :], mask=mask_sd, other=0.0).to(tl.float32)

            d_mixed = go * (1.0 - g_w[:, None])
            d_written = go * g_w[:, None]
            d_delta = tl.sum(d_written * mo, axis=0)
            tl.store(ddelta_ptr + row * stride_db + di, d_delta.to(ddelta_ptr.dtype.element_ty), mask=mask_d)

            d_mo_loc = d_written * del_v[None, :]
            tl.atomic_add(dmo_part_ptr + slot * stride_dmp_g + si[:, None] * stride_dmp_s + di[None, :],
                          d_mo_loc, mask=mask_sd, sem="relaxed")

            mixed = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)
            for l in tl.static_range(S):
                sl = tl.load(s_ptr + row * stride_sb + l * stride_ss + di, mask=mask_d, other=0.0).to(tl.float32)
                ml = tl.sum(tl.where(sj[None, :] == l, M4, 0.0), axis=1)
                mixed += ml[:, None] * sl[None, :]
                dsl = tl.sum(ml[:, None] * d_mixed, axis=0)
                tl.store(ds_ptr + row * stride_dsb + l * stride_dss + di, dsl.to(ds_ptr.dtype.element_ty), mask=mask_d)
                dml = tl.sum(d_mixed * sl[None, :], axis=1)
                dM += tl.where(sj[None, :] == l, dml[:, None], 0.0)
            d_gw += tl.sum(go * (del_v[None, :] * mo - mixed), axis=1)

        if K_TOP > 0:
            d_raw_w = d_gw * m_top * sig * (1.0 - sig)
            dp = d_gw * sig
            d_raw_w += p_soft * (dp - tl.sum(p_soft * dp, axis=0))
        else:
            d_raw_w = d_gw * sig * (1.0 - sig)
        tl.store(draw_ptr + row * stride_raw + si, d_raw_w.to(draw_ptr.dtype.element_ty), mask=mask_s)

        dA = tl.where(mask_ij, (dM - tl.where(c3_raw > 1e-6, tl.sum(dM * M4, axis=0)[None, :], 0.0)) / c3, 0.0)
        dM = tl.where(mask_ij, (dA - tl.where(r3_raw > 1e-6, tl.sum(dA * A3, axis=1)[:, None], 0.0)) / r3, 0.0)

        dA = tl.where(mask_ij, (dM - tl.where(c2_raw > 1e-6, tl.sum(dM * M3, axis=0)[None, :], 0.0)) / c2, 0.0)
        dM = tl.where(mask_ij, (dA - tl.where(r2_raw > 1e-6, tl.sum(dA * A2, axis=1)[:, None], 0.0)) / r2, 0.0)

        dA = tl.where(mask_ij, (dM - tl.where(c1_raw > 1e-6, tl.sum(dM * M2, axis=0)[None, :], 0.0)) / c1, 0.0)
        dM = tl.where(mask_ij, (dA - tl.where(r1_raw > 1e-6, tl.sum(dA * A1, axis=1)[:, None], 0.0)) / r1, 0.0)

        dA = tl.where(mask_ij, (dM - tl.where(c0_raw > 1e-6, tl.sum(dM * M1, axis=0)[None, :], 0.0)) / c0, 0.0)
        dM = tl.where(mask_ij, (dA - tl.where(r0_raw > 1e-6, tl.sum(dA * A0, axis=1)[:, None], 0.0)) / r0, 0.0)

        dH = dM * M0
        tl.store(draw_ptr + row * stride_raw + h_off, dH.to(draw_ptr.dtype.element_ty), mask=mask_ij)


def can_triton_mhc(s: torch.Tensor) -> bool:
    return (s.is_cuda and s.ndim == 3 and 1 <= s.shape[1] <= 16 and s.shape[2] <= 512
            and s.dtype in (torch.bfloat16, torch.float16, torch.float32))


@torch.library.custom_op("slm::mhc_write_fwd", mutates_args=())
def _mhc_write_fwd_op(raw: torch.Tensor, delta: torch.Tensor, s: torch.Tensor, mhc_out: torch.Tensor,
                      on: torch.Tensor, k_top: int, has_on: bool) -> torch.Tensor:
    N, S, D = s.shape
    out = torch.empty((N, S, D), dtype=s.dtype, device=s.device)
    if N == 0:
        return out
    raw_c = raw if raw.stride(-1) == 1 else raw.contiguous()
    del_c = delta if delta.stride(-1) == 1 else delta.contiguous()
    s_c = s if s.stride(-1) == 1 else s.contiguous()
    mo_c = mhc_out if mhc_out.stride(-1) == 1 else mhc_out.contiguous()
    on_c = on.contiguous() if has_on else on
    block_s = triton.next_power_of_2(max(S, 2))
    block_d = min(64, triton.next_power_of_2(max(D, 16)))
    didx = dev_idx(s.device)
    al = ((raw_c.data_ptr() | del_c.data_ptr() | s_c.data_ptr() | mo_c.data_ptr() | on_c.data_ptr() | out.data_ptr()) & 15) == 0
    sr, sd, s0, s1, o0, o1, m0 = raw_c.stride(0), del_c.stride(0), s_c.stride(0), s_c.stride(1), out.stride(0), out.stride(1), mo_c.stride(0)
    run_ck(
        ("mhc_f", didx, raw_c.dtype, del_c.dtype, s_c.dtype, mo_c.dtype, on_c.dtype, al,
         s_sig(sr, sd, s0, s1, o0, o1, m0), S, block_s, D, block_d, k_top, has_on),
        _mhc_write_fwd_kernel, N, 1, 1, cur_stream(didx),
        (raw_c, del_c, s_c, mo_c, on_c, out, sr, sd, s0, s1, o0, o1, m0),
        dict(S=S, BLOCK_S=block_s, D=D, BLOCK_D=block_d, K_TOP=k_top, HAS_ON=has_on, num_warps=4),
    )
    return out


@_mhc_write_fwd_op.register_fake
def _(raw, delta, s, mhc_out, on, k_top, has_on):
    return s.new_empty(s.shape)


@torch.library.custom_op("slm::mhc_write_bwd", mutates_args=())
def _mhc_write_bwd_op(
    grad_out: torch.Tensor, raw: torch.Tensor, delta: torch.Tensor, s: torch.Tensor, mhc_out: torch.Tensor,
    on: torch.Tensor, k_top: int, has_on: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, S, D = s.shape
    d_raw = torch.empty_like(raw)
    d_delta = torch.empty_like(delta)
    d_s = torch.empty((N, S, D), dtype=s.dtype, device=s.device)
    if N == 0:
        return d_raw, d_delta, d_s, torch.zeros_like(mhc_out)
    n_parts = 64 if N >= 256 else 8
    dmo_part = torch.zeros((n_parts, S, D), dtype=torch.float32, device=s.device)
    go_c = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    raw_c = raw if raw.stride(-1) == 1 else raw.contiguous()
    del_c = delta if delta.stride(-1) == 1 else delta.contiguous()
    s_c = s if s.stride(-1) == 1 else s.contiguous()
    mo_c = mhc_out if mhc_out.stride(-1) == 1 else mhc_out.contiguous()
    on_c = on.contiguous() if has_on else on
    block_s = triton.next_power_of_2(max(S, 2))
    block_d = min(64, triton.next_power_of_2(max(D, 16)))
    didx = dev_idx(s.device)
    al = ((go_c.data_ptr() | raw_c.data_ptr() | del_c.data_ptr() | s_c.data_ptr() | mo_c.data_ptr() | on_c.data_ptr() | d_raw.data_ptr() | d_delta.data_ptr() | d_s.data_ptr() | dmo_part.data_ptr()) & 15) == 0
    st = (go_c.stride(0), go_c.stride(1), raw_c.stride(0), del_c.stride(0),
          s_c.stride(0), s_c.stride(1), d_s.stride(0), d_s.stride(1), mo_c.stride(0),
          dmo_part.stride(0), dmo_part.stride(1))
    run_ck(
        ("mhc_b", didx, go_c.dtype, raw_c.dtype, del_c.dtype, s_c.dtype, mo_c.dtype, on_c.dtype, al,
         s_sig(*st), S, block_s, D, block_d, k_top, has_on, n_parts - 1),
        _mhc_write_bwd_kernel, N, 1, 1, cur_stream(didx),
        (go_c, raw_c, del_c, s_c, mo_c, on_c, d_raw, d_delta, d_s, dmo_part, *st),
        dict(S=S, BLOCK_S=block_s, D=D, BLOCK_D=block_d, K_TOP=k_top, HAS_ON=has_on, PART_MASK=n_parts - 1, num_warps=4),
    )
    return d_raw, d_delta, d_s, dmo_part.sum(0).to(mhc_out.dtype)


@_mhc_write_bwd_op.register_fake
def _(grad_out, raw, delta, s, mhc_out, on, k_top, has_on):
    return raw.new_empty(raw.shape), delta.new_empty(delta.shape), s.new_empty(s.shape), mhc_out.new_empty(mhc_out.shape)


def _mhc_write_setup(ctx, inputs, output):
    raw, delta, s, mhc_out, on, k_top, has_on = inputs
    ctx.save_for_backward(raw, delta, s, mhc_out, on)
    ctx.k_top = k_top
    ctx.has_on = has_on


def _mhc_write_bwd(ctx, grad_out):
    raw, delta, s, mhc_out, on = ctx.saved_tensors
    d_raw, d_delta, d_s, d_mo = _mhc_write_bwd_op(grad_out, raw, delta, s, mhc_out, on, ctx.k_top, ctx.has_on)
    return d_raw, d_delta, d_s, d_mo, None, None, None


_mhc_write_fwd_op.register_autograd(_mhc_write_bwd, setup_context=_mhc_write_setup)


def mhc_write_fused(raw: torch.Tensor, delta: torch.Tensor, s: torch.Tensor, mhc_out: torch.Tensor,
                    k_top: int = 0, on: torch.Tensor = None) -> torch.Tensor:
    """Fused Sinkhorn + ST top-k write gate + lane mix + residual write + optional `on` mask."""
    has_on = on is not None
    on_t = on.reshape(-1) if has_on else s.new_empty(1, dtype=torch.bool)
    return _mhc_write_fwd_op(raw, delta, s, mhc_out, on_t, int(k_top), has_on)
