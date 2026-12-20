"""S-11: Fused Triton Overlay delta-update write kernels (`slm::write_delta_*`).

Eliminates the materialized `(B, C_w, active, dv)` fp32 `add` HBM buffer (`192-256 MiB` per chunk
at d=256 24k-32k, `C_w=512, active=32, dv=128`) in `Overlay.write_gathered`, `write_first_gathered`,
`write_gathered_ng`, and `write_first_gathered_ng` by reading `back`, computing `step`, and issuing
row-vectorized `atomic_add` directly from registers in forward and backward.
"""

import torch
import triton
import triton.language as tl

from .triton_util import cur_stream, dev_idx, run_ck, s_sig


@triton.jit
def _write_fwd_kernel(
    dm_ptr, rows_ptr, val_ptr, slow_ptr, v_ptr, scale_ptr,
    new_ptr, back_ptr,
    M,
    stride_rm, stride_vm, stride_sm, stride_vm2, stride_bm,
    A: tl.constexpr, DV: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_D: tl.constexpr,
    FIRST: tl.constexpr, HAS_SLOW: tl.constexpr, SAVE_BACK: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return
    di = tl.arange(0, BLOCK_D)
    dm = di < DV

    if FIRST:
        back = tl.zeros((BLOCK_D,), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for a0 in range(0, A, BLOCK_A):
            ai = a0 + tl.arange(0, BLOCK_A)
            am = ai < A
            r = tl.load(rows_ptr + m * stride_rm + ai, mask=am, other=0).to(tl.int64)
            w = tl.load(val_ptr + m * stride_vm + ai, mask=am, other=0.0).to(tl.float32)
            row_v = tl.load(dm_ptr + r[:, None] * DV + di[None, :], mask=am[:, None] & dm[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(row_v * w[:, None], axis=0)
        back = acc
    if SAVE_BACK:
        tl.store(back_ptr + m * stride_bm + di, back, mask=dm)

    sc = tl.load(scale_ptr + m).to(tl.float32)
    if sc == 0.0:
        return
    vv = tl.load(v_ptr + m * stride_vm2 + di, mask=dm, other=0.0).to(tl.float32)
    if HAS_SLOW:
        sv = tl.load(slow_ptr + m * stride_sm + di, mask=dm, other=0.0).to(tl.float32)
        err = vv - (sv + back)
    else:
        err = vv - back
    step = sc * err
    for a0 in range(0, A, BLOCK_A):
        ai = a0 + tl.arange(0, BLOCK_A)
        am = ai < A
        r = tl.load(rows_ptr + m * stride_rm + ai, mask=am, other=0).to(tl.int64)
        w = tl.load(val_ptr + m * stride_vm + ai, mask=am, other=0.0).to(tl.float32)
        nz = am & (w != 0.0)
        tl.atomic_add(new_ptr + r[:, None] * DV + di[None, :], w[:, None] * step[None, :], mask=nz[:, None] & dm[None, :])


@triton.jit
def _write_step_only_kernel(
    dm_ptr, rows_ptr, val_ptr, slow_ptr, v_ptr, scale_ptr, step_ptr,
    M,
    stride_rm, stride_vm, stride_sm, stride_vm2,
    A: tl.constexpr, DV: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_SLOW: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return
    di = tl.arange(0, BLOCK_D)
    dm = di < DV
    sc = tl.load(scale_ptr + m).to(tl.float32)
    if sc == 0.0:
        tl.store(step_ptr + m * DV + di, tl.zeros((BLOCK_D,), dtype=tl.float32), mask=dm)
        return
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for a0 in range(0, A, BLOCK_A):
        ai = a0 + tl.arange(0, BLOCK_A)
        am = ai < A
        r = tl.load(rows_ptr + m * stride_rm + ai, mask=am, other=0).to(tl.int64)
        w = tl.load(val_ptr + m * stride_vm + ai, mask=am, other=0.0).to(tl.float32)
        row_v = tl.load(dm_ptr + r[:, None] * DV + di[None, :], mask=am[:, None] & dm[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(row_v * w[:, None], axis=0)
    vv = tl.load(v_ptr + m * stride_vm2 + di, mask=dm, other=0.0).to(tl.float32)
    if HAS_SLOW:
        sv = tl.load(slow_ptr + m * stride_sm + di, mask=dm, other=0.0).to(tl.float32)
        err = vv - (sv + acc)
    else:
        err = vv - acc
    tl.store(step_ptr + m * DV + di, sc * err, mask=dm)


@triton.jit
def _write_scatter_only_kernel(
    rows_ptr, val_ptr, scale_ptr, step_ptr, dm_ptr,
    M, stride_rm, stride_vm,
    A: tl.constexpr, DV: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return
    sc = tl.load(scale_ptr + m).to(tl.float32)
    if sc == 0.0:
        return
    di = tl.arange(0, BLOCK_D)
    dm = di < DV
    step = tl.load(step_ptr + m * DV + di, mask=dm, other=0.0).to(tl.float32)
    for a0 in range(0, A, BLOCK_A):
        ai = a0 + tl.arange(0, BLOCK_A)
        am = ai < A
        r = tl.load(rows_ptr + m * stride_rm + ai, mask=am, other=0).to(tl.int64)
        w = tl.load(val_ptr + m * stride_vm + ai, mask=am, other=0.0).to(tl.float32)
        nz = am & (w != 0.0)
        tl.atomic_add(dm_ptr + r[:, None] * DV + di[None, :], w[:, None] * step[None, :], mask=nz[:, None] & dm[None, :])


@triton.jit
def _write_bwd_kernel(
    gn_ptr, gb_ptr, dm_ptr, rows_ptr, val_ptr, slow_ptr, v_ptr, scale_ptr, back_ptr,
    ddm_ptr, dval_ptr, dslow_ptr, dv_ptr, dscale_ptr,
    M,
    stride_rm, stride_vm, stride_sm, stride_vm2, stride_bm, stride_gbm,
    A: tl.constexpr, DV: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_D: tl.constexpr,
    FIRST: tl.constexpr, HAS_SLOW: tl.constexpr, HAS_GN: tl.constexpr, HAS_GB: tl.constexpr,
    NEED_DM: tl.constexpr, NEED_VAL: tl.constexpr, NEED_SLOW: tl.constexpr, NEED_V: tl.constexpr, NEED_SCALE: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return
    di = tl.arange(0, BLOCK_D)
    dm = di < DV

    sc = tl.load(scale_ptr + m).to(tl.float32)
    vv = tl.load(v_ptr + m * stride_vm2 + di, mask=dm, other=0.0).to(tl.float32)
    if FIRST:
        back = tl.zeros((BLOCK_D,), dtype=tl.float32)
    else:
        back = tl.load(back_ptr + m * stride_bm + di, mask=dm, other=0.0).to(tl.float32)
    if HAS_SLOW:
        sv = tl.load(slow_ptr + m * stride_sm + di, mask=dm, other=0.0).to(tl.float32)
        err = vv - (sv + back)
    else:
        err = vv - back
    step = sc * err

    d_step = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if HAS_GN:
        for a0 in range(0, A, BLOCK_A):
            ai = a0 + tl.arange(0, BLOCK_A)
            am = ai < A
            r = tl.load(rows_ptr + m * stride_rm + ai, mask=am, other=0).to(tl.int64)
            w = tl.load(val_ptr + m * stride_vm + ai, mask=am, other=0.0).to(tl.float32)
            gn = tl.load(gn_ptr + r[:, None] * DV + di[None, :], mask=am[:, None] & dm[None, :], other=0.0).to(tl.float32)
            d_step += tl.sum(gn * w[:, None], axis=0)
            if FIRST and NEED_VAL:
                dva = tl.sum(gn * step[None, :], axis=1)
                tl.store(dval_ptr + m * stride_vm + ai, dva.to(dval_ptr.dtype.element_ty), mask=am)
    elif FIRST and NEED_VAL:
        for a0 in range(0, A, BLOCK_A):
            ai = a0 + tl.arange(0, BLOCK_A)
            am = ai < A
            tl.store(dval_ptr + m * stride_vm + ai, tl.zeros((BLOCK_A,), dtype=dval_ptr.dtype.element_ty), mask=am)

    if NEED_SCALE:
        dsc = tl.sum(d_step * err, axis=0)
        tl.store(dscale_ptr + m, dsc.to(dscale_ptr.dtype.element_ty))

    d_err = sc * d_step
    if NEED_V:
        tl.store(dv_ptr + m * stride_vm2 + di, d_err.to(dv_ptr.dtype.element_ty), mask=dm)
    if NEED_SLOW:
        tl.store(dslow_ptr + m * stride_sm + di, (-d_err).to(dslow_ptr.dtype.element_ty), mask=dm)

    if (not FIRST) and (NEED_DM or NEED_VAL):
        if HAS_GB:
            gb = tl.load(gb_ptr + m * stride_gbm + di, mask=dm, other=0.0).to(tl.float32)
            d_back = gb - d_err
        else:
            d_back = -d_err
        for a0 in range(0, A, BLOCK_A):
            ai = a0 + tl.arange(0, BLOCK_A)
            am = ai < A
            r = tl.load(rows_ptr + m * stride_rm + ai, mask=am, other=0).to(tl.int64)
            w = tl.load(val_ptr + m * stride_vm + ai, mask=am, other=0.0).to(tl.float32)
            if NEED_VAL:
                dm_r = tl.load(dm_ptr + r[:, None] * DV + di[None, :], mask=am[:, None] & dm[None, :], other=0.0).to(tl.float32)
                contrib = dm_r * d_back[None, :]
                if HAS_GN:
                    gn = tl.load(gn_ptr + r[:, None] * DV + di[None, :], mask=am[:, None] & dm[None, :], other=0.0).to(tl.float32)
                    contrib = contrib + gn * step[None, :]
                dv_tot = tl.sum(contrib, axis=1)
                tl.store(dval_ptr + m * stride_vm + ai, dv_tot.to(dval_ptr.dtype.element_ty), mask=am)
            if NEED_DM:
                nz = am & (w != 0.0)
                tl.atomic_add(ddm_ptr + r[:, None] * DV + di[None, :], w[:, None] * d_back[None, :], mask=nz[:, None] & dm[None, :])


def can_triton_write(dM: torch.Tensor, rows: torch.Tensor, val: torch.Tensor, v: torch.Tensor, scale: torch.Tensor, slow=None) -> bool:
    if not (dM.is_cuda and dM.dtype == torch.float32):
        return False
    if rows.dtype not in (torch.int32, torch.int64):
        return False
    ok_dt = (torch.float32, torch.bfloat16)
    if val.dtype not in ok_dt or v.dtype not in ok_dt or scale.dtype not in ok_dt:
        return False
    if slow is not None and slow.dtype not in ok_dt:
        return False
    dv = dM.shape[-1]
    A = rows.shape[-1]
    return 1 <= dv <= 256 and 1 <= A <= 64


def _w_cfg(A: int, dv: int):
    bd = max(16, triton.next_power_of_2(dv))
    if A >= 8 and bd <= 128:
        ba = 8
    elif A >= 4 and bd <= 128:
        ba = 4
    else:
        ba = 2 if A >= 2 else 1
    warps = 4 if bd <= 128 else 8
    return ba, bd, warps


@torch.library.custom_op("slm::write_delta_fwd", mutates_args=())
def _write_delta_fwd_op(
    dM: torch.Tensor, rows: torch.Tensor, val: torch.Tensor, slow: torch.Tensor,
    v: torch.Tensor, scale: torch.Tensor,
    first: bool, has_slow: bool, save_back: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, K, dv = dM.shape
    C, A = rows.shape[1], rows.shape[2]
    M = B * C
    dm_c = dM.contiguous()
    new = dm_c.clone()
    back = torch.empty((B, C, dv), dtype=torch.float32, device=dM.device) if save_back else dM.new_empty(1)
    if M == 0:
        return new, back
    rows_2 = rows.contiguous().view(M, A)
    val_2 = val.contiguous().view(M, A)
    v_2 = v.contiguous().view(M, dv)
    sc_1 = scale.contiguous().view(M)
    sl_2 = slow.contiguous().view(M, dv) if has_slow else v_2
    b_2 = back.view(M, dv) if save_back else v_2
    ba, bd, warps = _w_cfg(A, dv)
    didx = dev_idx(dM.device)
    al = ((dm_c.data_ptr() | rows_2.data_ptr() | val_2.data_ptr() | sl_2.data_ptr() | v_2.data_ptr() | sc_1.data_ptr() | new.data_ptr() | b_2.data_ptr()) & 15) == 0
    sr, sv, ssl, sv2, sb = rows_2.stride(0), val_2.stride(0), sl_2.stride(0), v_2.stride(0), b_2.stride(0)
    run_ck(
        ("wr_f", didx, dm_c.dtype, rows_2.dtype, val_2.dtype, sl_2.dtype, v_2.dtype, sc_1.dtype, new.dtype, b_2.dtype,
         al, s_sig(M, sr, sv, ssl, sv2, sb), A, dv, ba, bd, first, has_slow, save_back, warps),
        _write_fwd_kernel, M, 1, 1, cur_stream(didx),
        (dm_c, rows_2, val_2, sl_2, v_2, sc_1, new, b_2, M, sr, sv, ssl, sv2, sb),
        dict(A=A, DV=dv, BLOCK_A=ba, BLOCK_D=bd, FIRST=first, HAS_SLOW=has_slow, SAVE_BACK=save_back, num_warps=warps),
    )
    return new, back


@_write_delta_fwd_op.register_fake
def _(dM, rows, val, slow, v, scale, first, has_slow, save_back):
    B, _, dv = dM.shape
    C = rows.shape[1]
    return dM.new_empty(dM.shape), (dM.new_empty((B, C, dv), dtype=torch.float32) if save_back else dM.new_empty(1))


@torch.library.custom_op("slm::write_delta_bwd", mutates_args=())
def _write_delta_bwd_op(
    grad_new: torch.Tensor, grad_back: torch.Tensor,
    dM: torch.Tensor, rows: torch.Tensor, val: torch.Tensor, slow: torch.Tensor,
    v: torch.Tensor, scale: torch.Tensor, back: torch.Tensor,
    first: bool, has_slow: bool, has_gn: bool, has_gb: bool,
    need_dm: bool, need_val: bool, need_slow: bool, need_v: bool, need_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if first:
        if need_dm:
            ddm = grad_new.contiguous() if has_gn else grad_new.new_empty(1)
        else:
            ddm = dM.new_empty(1)
        B, dv = rows.shape[0], v.shape[-1]
    else:
        B, _, dv = dM.shape
        if need_dm:
            ddm = grad_new.contiguous().clone() if has_gn else torch.zeros_like(dM)
        else:
            ddm = dM.new_empty(1)
    C, A = rows.shape[1], rows.shape[2]
    M = B * C
    dval = torch.empty_like(val) if need_val else val.new_empty(1)
    dslow = torch.empty_like(slow) if (need_slow and has_slow) else slow.new_empty(1)
    dv_out = torch.empty_like(v) if need_v else v.new_empty(1)
    dscale = torch.empty_like(scale) if need_scale else scale.new_empty(1)
    if M == 0 or not (need_dm or need_val or need_slow or need_v or need_scale):
        return ddm, dval, dslow, dv_out, dscale
    if first and not (need_val or need_slow or need_v or need_scale):
        return ddm, dval, dslow, dv_out, dscale
    dm_c = dM.contiguous()
    gn_c = grad_new.contiguous() if has_gn else dm_c
    rows_2 = rows.contiguous().view(M, A)
    val_2 = val.contiguous().view(M, A)
    v_2 = v.contiguous().view(M, dv)
    sc_1 = scale.contiguous().view(M)
    sl_2 = slow.contiguous().view(M, dv) if has_slow else v_2
    b_2 = back.contiguous().view(M, dv) if (not first) else v_2
    gb_2 = grad_back.contiguous().view(M, dv) if has_gb else v_2
    dval_2 = dval.view(M, A) if need_val else val_2
    dslow_2 = dslow.view(M, dv) if (need_slow and has_slow) else v_2
    dv_2 = dv_out.view(M, dv) if need_v else v_2
    dsc_1 = dscale.view(M) if need_scale else sc_1
    ba, bd, warps = _w_cfg(A, dv)
    didx = dev_idx(dM.device)
    al = ((gn_c.data_ptr() | gb_2.data_ptr() | dm_c.data_ptr() | rows_2.data_ptr() | val_2.data_ptr() | sl_2.data_ptr() | v_2.data_ptr() | sc_1.data_ptr() | b_2.data_ptr() | ddm.data_ptr() | dval_2.data_ptr() | dslow_2.data_ptr() | dv_2.data_ptr() | dsc_1.data_ptr()) & 15) == 0
    sr, sv, ssl, sv2, sb, sgb = rows_2.stride(0), val_2.stride(0), sl_2.stride(0), v_2.stride(0), b_2.stride(0), gb_2.stride(0)
    ns_eff = need_slow and has_slow
    run_ck(
        ("wr_b", didx, gn_c.dtype, gb_2.dtype, dm_c.dtype, rows_2.dtype, val_2.dtype, sl_2.dtype, v_2.dtype, sc_1.dtype, b_2.dtype,
         ddm.dtype, dval_2.dtype, dslow_2.dtype, dv_2.dtype, dsc_1.dtype,
         al, s_sig(M, sr, sv, ssl, sv2, sb, sgb), A, dv, ba, bd,
         first, has_slow, has_gn, has_gb, need_dm, need_val, ns_eff, need_v, need_scale, warps),
        _write_bwd_kernel, M, 1, 1, cur_stream(didx),
        (gn_c, gb_2, dm_c, rows_2, val_2, sl_2, v_2, sc_1, b_2,
         ddm, dval_2, dslow_2, dv_2, dsc_1, M, sr, sv, ssl, sv2, sb, sgb),
        dict(A=A, DV=dv, BLOCK_A=ba, BLOCK_D=bd,
             FIRST=first, HAS_SLOW=has_slow, HAS_GN=has_gn, HAS_GB=has_gb,
             NEED_DM=need_dm, NEED_VAL=need_val, NEED_SLOW=ns_eff, NEED_V=need_v, NEED_SCALE=need_scale,
             num_warps=warps),
    )
    return ddm, dval, dslow, dv_out, dscale


@_write_delta_bwd_op.register_fake
def _(grad_new, grad_back, dM, rows, val, slow, v, scale, back,
      first, has_slow, has_gn, has_gb, need_dm, need_val, need_slow, need_v, need_scale):
    return (
        (grad_new.new_empty(grad_new.shape) if (first and has_gn) else dM.new_empty(dM.shape)) if need_dm else dM.new_empty(1),
        val.new_empty(val.shape) if need_val else val.new_empty(1),
        slow.new_empty(slow.shape) if (need_slow and has_slow) else slow.new_empty(1),
        v.new_empty(v.shape) if need_v else v.new_empty(1),
        scale.new_empty(scale.shape) if need_scale else scale.new_empty(1),
    )


def _write_setup(ctx, inputs, output):
    dM, rows, val, slow, v, scale, first, has_slow, save_back = inputs
    _, back = output
    ctx.save_for_backward(dM.new_empty(1) if first else dM, rows, val, slow, v, scale, back)
    ctx.first = first
    ctx.has_slow = has_slow
    ctx.dm_shape = dM.shape


def _write_bwd(ctx, grad_new, grad_back):
    dM, rows, val, slow, v, scale, back = ctx.saved_tensors
    ndm, _, nval, nslow, nv, nsc = ctx.needs_input_grad[:6]
    has_gn = grad_new is not None
    has_gb = (grad_back is not None) and (not ctx.first)
    gn = grad_new if has_gn else dM.new_empty(1)
    gb = grad_back if has_gb else v.new_empty(1)
    ddm, dval, dslow, dv_out, dscale = _write_delta_bwd_op(
        gn, gb, dM, rows, val, slow, v, scale, back,
        ctx.first, ctx.has_slow, has_gn, has_gb,
        ndm and (not ctx.first), nval, nslow and ctx.has_slow, nv, nsc,
    )
    if ndm and ctx.first:
        ddm = grad_new if has_gn else dM.new_zeros(ctx.dm_shape)
    return (
        ddm if ndm else None,
        None,
        dval if nval else None,
        dslow if (nslow and ctx.has_slow) else None,
        dv_out if nv else None,
        dscale if nsc else None,
        None, None, None,
    )


_write_delta_fwd_op.register_autograd(_write_bwd, setup_context=_write_setup)


def write_delta_triton(dM: torch.Tensor, rows: torch.Tensor, val: torch.Tensor, slow, v: torch.Tensor, scale: torch.Tensor,
                       first: bool = False, keep: bool = False):
    has_slow = slow is not None
    sl = slow if has_slow else v.new_empty(1)
    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (dM, val, slow, v, scale)
    )
    save_back = keep or ((not first) and need_grad)
    new, back = _write_delta_fwd_op(dM, rows, val, sl, v, scale, first, has_slow, save_back)
    return (new, back) if keep else new


@torch.library.custom_op("slm::write_delta_inplace_ng", mutates_args=("dM",))
def _write_delta_inplace_ng_op(
    dM: torch.Tensor, rows: torch.Tensor, val: torch.Tensor, slow: torch.Tensor,
    v: torch.Tensor, scale: torch.Tensor, first: bool, has_slow: bool,
) -> None:
    B, K, dv = dM.shape
    C, A = rows.shape[1], rows.shape[2]
    M = B * C
    if M == 0:
        return
    rows_2 = rows.contiguous().view(M, A)
    val_2 = val.contiguous().view(M, A)
    v_2 = v.contiguous().view(M, dv)
    sc_1 = scale.contiguous().view(M)
    sl_2 = slow.contiguous().view(M, dv) if has_slow else v_2
    ba, bd, warps = _w_cfg(A, dv)
    didx = dev_idx(dM.device)
    stream = cur_stream(didx)
    sr, sv, ssl, sv2 = rows_2.stride(0), val_2.stride(0), sl_2.stride(0), v_2.stride(0)
    if first:
        al = ((dM.data_ptr() | rows_2.data_ptr() | val_2.data_ptr() | sl_2.data_ptr() | v_2.data_ptr() | sc_1.data_ptr()) & 15) == 0
        run_ck(
            ("wr_f", didx, dM.dtype, rows_2.dtype, val_2.dtype, sl_2.dtype, v_2.dtype, sc_1.dtype, dM.dtype, v_2.dtype,
             al, s_sig(M, sr, sv, ssl, sv2, sv2), A, dv, ba, bd, True, has_slow, False, warps),
            _write_fwd_kernel, M, 1, 1, stream,
            (dM, rows_2, val_2, sl_2, v_2, sc_1, dM, v_2, M, sr, sv, ssl, sv2, sv2),
            dict(A=A, DV=dv, BLOCK_A=ba, BLOCK_D=bd, FIRST=True, HAS_SLOW=has_slow, SAVE_BACK=False, num_warps=warps),
        )
        return
    step = torch.empty((M, dv), dtype=torch.float32, device=dM.device)
    al1 = ((dM.data_ptr() | rows_2.data_ptr() | val_2.data_ptr() | sl_2.data_ptr() | v_2.data_ptr() | sc_1.data_ptr() | step.data_ptr()) & 15) == 0
    run_ck(
        ("wr_st", didx, dM.dtype, rows_2.dtype, val_2.dtype, sl_2.dtype, v_2.dtype, sc_1.dtype,
         al1, s_sig(M, sr, sv, ssl, sv2), A, dv, ba, bd, has_slow, warps),
        _write_step_only_kernel, M, 1, 1, stream,
        (dM, rows_2, val_2, sl_2, v_2, sc_1, step, M, sr, sv, ssl, sv2),
        dict(A=A, DV=dv, BLOCK_A=ba, BLOCK_D=bd, HAS_SLOW=has_slow, num_warps=warps),
    )
    al2 = ((rows_2.data_ptr() | val_2.data_ptr() | sc_1.data_ptr() | step.data_ptr() | dM.data_ptr()) & 15) == 0
    run_ck(
        ("wr_sc", didx, rows_2.dtype, val_2.dtype, sc_1.dtype, dM.dtype,
         al2, s_sig(M, sr, sv), A, dv, ba, bd, warps),
        _write_scatter_only_kernel, M, 1, 1, stream,
        (rows_2, val_2, sc_1, step, dM, M, sr, sv),
        dict(A=A, DV=dv, BLOCK_A=ba, BLOCK_D=bd, num_warps=warps),
    )


@_write_delta_inplace_ng_op.register_fake
def _(dM, rows, val, slow, v, scale, first, has_slow):
    return None


def write_delta_inplace_ng(dM: torch.Tensor, rows: torch.Tensor, val: torch.Tensor, slow, v: torch.Tensor, scale: torch.Tensor,
                           first: bool = False) -> torch.Tensor:
    """In-place no_grad delta update (zero `dM` copy and zero `(B, C, A, dv)` `add` buffer)."""
    has_slow = slow is not None
    sl = slow if has_slow else v.new_empty(1)
    _write_delta_inplace_ng_op(dM, rows, val, sl, v, scale, first, has_slow)
    return dM
