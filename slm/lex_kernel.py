"""Fused Triton kernel for streaming `LexEntOverlay` reads (`step` / `prefill`).

Computes the signed-CountSketch lookup `out[b, l] = is_key(tok[b, l]) * sum_{a=0..7} sign_a * dM[b, slot_a] / sqrt(8)`
in a single kernel launch (eliminating ~34 tiny eager PyTorch launches per decode token on `pos >= 2*chunk`).
Only used on CUDA fp32 inference (`not training` / no autograd needed); CPU, fp64, and `SLM_TRITON=0` fall back to
exact PyTorch math in `slm.memory.LexEntOverlay`.
"""
import math
import torch
import triton
import triton.language as tl

from .triton_util import cur_stream, dev_idx, run_ck, s_sig


@triton.jit
def _lex_ent_read_kernel(
    tok_ptr, dm_ptr, mul1_ptr, mul2_ptr, add_ptr, off_ptr, out_ptr,
    stride_dmb, stride_dmk,
    L,
    BLK_MASK: tl.constexpr,
    VOCAB_LO: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INV_SQRT_A: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // L
    tid = tl.load(tok_ptr + pid).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    mask_d = d < DV
    is_key = (tid >= VOCAB_LO) | ((tid >= 48) & (tid <= 57))
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if is_key:
        dm_base = dm_ptr + b * stride_dmb
        for a in tl.static_range(8):
            m1 = tl.load(mul1_ptr + a)
            m2 = tl.load(mul2_ptr + a)
            ad = tl.load(add_ptr + a)
            of = tl.load(off_ptr + a)
            x = tid * m1 + ad
            x = x ^ (x >> 17)
            x = x * m2
            x = x ^ (x >> 13)
            slot = ((x >> 16) & BLK_MASK) + of
            sign = tl.where(((x >> 24) & 1) == 1, 1.0, -1.0)
            row = tl.load(dm_base + slot * stride_dmk + d, mask=mask_d, other=0.0).to(tl.float32)
            acc += sign * row
        acc = acc * INV_SQRT_A
    tl.store(out_ptr + pid * DV + d, acc, mask=mask_d)


def lex_ent_read_triton(id0, dM, mul1, mul2, add, off, blk, vocab_lo):
    """Fused Triton CountSketch read: id0 (B, L) int64, dM (B, K, dv) fp32 -> out (B, L, dv) fp32."""
    B, L = id0.shape
    dv = dM.shape[-1]
    id_c = id0.contiguous()
    dm_c = dM.contiguous()
    out = torch.empty((B, L, dv), device=dM.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(dv)
    didx = dev_idx(dM.device)
    al = ((id_c.data_ptr() | dm_c.data_ptr() | mul1.data_ptr() | mul2.data_ptr() | add.data_ptr() | off.data_ptr() | out.data_ptr()) & 15) == 0
    s0, s1 = dm_c.stride(0), dm_c.stride(1)
    nw = 2 if block_d <= 64 else 4
    run_ck(
        ("lex_r", didx, id_c.dtype, dm_c.dtype, al, s_sig(s0, s1, L), blk - 1, vocab_lo, dv, block_d, nw),
        _lex_ent_read_kernel, B * L, 1, 1, cur_stream(didx),
        (id_c, dm_c, mul1, mul2, add, off, out, s0, s1, L),
        dict(BLK_MASK=blk - 1, VOCAB_LO=vocab_lo, DV=dv, BLOCK_D=block_d, INV_SQRT_A=1.0 / math.sqrt(8.0), num_warps=nw),
    )
    return out


@triton.jit(do_not_specialize=("M",))
def _lex_fold_fwd_kernel(
    dm_ptr, new_ptr,
    r0_ptr, lv0_ptr, s0_ptr, v0_ptr, err0_ptr,
    r1_ptr, lv1_ptr, s1_ptr, v1_ptr, err1_ptr,
    M,
    A: tl.constexpr, DV: tl.constexpr, BLOCK_D: tl.constexpr, SAVE_ERR: tl.constexpr,
):
    """Fused register-resident dual CountSketch fold: zero (B*C*A, dv) HBM gather/scatter buffers."""
    m = tl.program_id(0)
    if m >= M:
        return
    di = tl.arange(0, BLOCK_D)
    dm = di < DV
    s0 = tl.load(s0_ptr + m).to(tl.float32)
    s1 = tl.load(s1_ptr + m).to(tl.float32)
    if s0 != 0.0:
        acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for a in tl.static_range(A):
            r = tl.load(r0_ptr + m * A + a).to(tl.int64)
            w = tl.load(lv0_ptr + m * A + a).to(tl.float32)
            acc0 += w * tl.load(dm_ptr + r * DV + di, mask=dm, other=0.0).to(tl.float32)
        v0 = tl.load(v0_ptr + m * DV + di, mask=dm, other=0.0).to(tl.float32)
        err0 = v0 - 0.5 * acc0
        if SAVE_ERR:
            tl.store(err0_ptr + m * DV + di, err0, mask=dm)
        st0 = s0 * err0
        for a in tl.static_range(A):
            r = tl.load(r0_ptr + m * A + a).to(tl.int64)
            w = tl.load(lv0_ptr + m * A + a).to(tl.float32)
            tl.atomic_add(new_ptr + r * DV + di, w * st0, mask=dm)
    elif SAVE_ERR:
        acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for a in tl.static_range(A):
            r = tl.load(r0_ptr + m * A + a).to(tl.int64)
            w = tl.load(lv0_ptr + m * A + a).to(tl.float32)
            acc0 += w * tl.load(dm_ptr + r * DV + di, mask=dm, other=0.0).to(tl.float32)
        v0 = tl.load(v0_ptr + m * DV + di, mask=dm, other=0.0).to(tl.float32)
        tl.store(err0_ptr + m * DV + di, v0 - 0.5 * acc0, mask=dm)
    if s1 != 0.0:
        acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for a in tl.static_range(A):
            r = tl.load(r1_ptr + m * A + a).to(tl.int64)
            w = tl.load(lv1_ptr + m * A + a).to(tl.float32)
            acc1 += w * tl.load(dm_ptr + r * DV + di, mask=dm, other=0.0).to(tl.float32)
        v1 = tl.load(v1_ptr + m * DV + di, mask=dm, other=0.0).to(tl.float32)
        err1 = v1 - 0.5 * acc1
        if SAVE_ERR:
            tl.store(err1_ptr + m * DV + di, err1, mask=dm)
        st1 = s1 * err1
        for a in tl.static_range(A):
            r = tl.load(r1_ptr + m * A + a).to(tl.int64)
            w = tl.load(lv1_ptr + m * A + a).to(tl.float32)
            tl.atomic_add(new_ptr + r * DV + di, w * st1, mask=dm)
    elif SAVE_ERR:
        acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for a in tl.static_range(A):
            r = tl.load(r1_ptr + m * A + a).to(tl.int64)
            w = tl.load(lv1_ptr + m * A + a).to(tl.float32)
            acc1 += w * tl.load(dm_ptr + r * DV + di, mask=dm, other=0.0).to(tl.float32)
        v1 = tl.load(v1_ptr + m * DV + di, mask=dm, other=0.0).to(tl.float32)
        tl.store(err1_ptr + m * DV + di, v1 - 0.5 * acc1, mask=dm)


@triton.jit(do_not_specialize=("M",))
def _lex_read_rows_fwd_kernel(
    dm_ptr, rr_ptr, lvr_ptr, out_ptr,
    M, A: tl.constexpr, DV: tl.constexpr, BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return
    di = tl.arange(0, BLOCK_D)
    dm = di < DV
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for a in tl.static_range(A):
        r = tl.load(rr_ptr + m * A + a).to(tl.int64)
        w = tl.load(lvr_ptr + m * A + a).to(tl.float32)
        acc += w * tl.load(dm_ptr + r * DV + di, mask=dm, other=0.0).to(tl.float32)
    tl.store(out_ptr + m * DV + di, acc, mask=dm)


@triton.jit(do_not_specialize=("M",))
def _lex_read_rows_bwd_kernel(
    ggot_ptr, rr_ptr, lvr_ptr, gdm_ptr,
    M, A: tl.constexpr, DV: tl.constexpr, BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return
    di = tl.arange(0, BLOCK_D)
    dm = di < DV
    g = tl.load(ggot_ptr + m * DV + di, mask=dm, other=0.0).to(tl.float32)
    for a in tl.static_range(A):
        r = tl.load(rr_ptr + m * A + a).to(tl.int64)
        w = tl.load(lvr_ptr + m * A + a).to(tl.float32)
        tl.atomic_add(gdm_ptr + r * DV + di, w * g, mask=dm)


@triton.jit(do_not_specialize=("M",))
def _lex_fold_bwd_kernel(
    gdm_tot_ptr, gdm_in_ptr,
    r0_ptr, lv0_ptr, s0_ptr, err0_ptr, ds0_ptr, dv0_ptr,
    r1_ptr, lv1_ptr, s1_ptr, err1_ptr, ds1_ptr, dv1_ptr,
    M, A: tl.constexpr, DV: tl.constexpr, BLOCK_D: tl.constexpr, NEED_DM: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return
    di = tl.arange(0, BLOCK_D)
    dm = di < DV
    # Channel 0
    dst0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for a in tl.static_range(A):
        r = tl.load(r0_ptr + m * A + a).to(tl.int64)
        w = tl.load(lv0_ptr + m * A + a).to(tl.float32)
        dst0 += w * tl.load(gdm_tot_ptr + r * DV + di, mask=dm, other=0.0).to(tl.float32)
    err0 = tl.load(err0_ptr + m * DV + di, mask=dm, other=0.0).to(tl.float32)
    s0 = tl.load(s0_ptr + m).to(tl.float32)
    tl.store(ds0_ptr + m, tl.sum(dst0 * err0, axis=0))
    dv0 = s0 * dst0
    tl.store(dv0_ptr + m * DV + di, dv0, mask=dm)
    if NEED_DM and s0 != 0.0:
        dgot0 = -0.5 * dv0
        for a in tl.static_range(A):
            r = tl.load(r0_ptr + m * A + a).to(tl.int64)
            w = tl.load(lv0_ptr + m * A + a).to(tl.float32)
            tl.atomic_add(gdm_in_ptr + r * DV + di, w * dgot0, mask=dm)
    # Channel 1
    dst1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for a in tl.static_range(A):
        r = tl.load(r1_ptr + m * A + a).to(tl.int64)
        w = tl.load(lv1_ptr + m * A + a).to(tl.float32)
        dst1 += w * tl.load(gdm_tot_ptr + r * DV + di, mask=dm, other=0.0).to(tl.float32)
    err1 = tl.load(err1_ptr + m * DV + di, mask=dm, other=0.0).to(tl.float32)
    s1 = tl.load(s1_ptr + m).to(tl.float32)
    tl.store(ds1_ptr + m, tl.sum(dst1 * err1, axis=0))
    dv1 = s1 * dst1
    tl.store(dv1_ptr + m * DV + di, dv1, mask=dm)
    if NEED_DM and s1 != 0.0:
        dgot1 = -0.5 * dv1
        for a in tl.static_range(A):
            r = tl.load(r1_ptr + m * A + a).to(tl.int64)
            w = tl.load(lv1_ptr + m * A + a).to(tl.float32)
            tl.atomic_add(gdm_in_ptr + r * DV + di, w * dgot1, mask=dm)


class _LexFoldReadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dM, rows0, lv0, s0, v0, rows1, lv1, s1, v1, rows_r, lv_r):
        B, C, A = rows0.shape
        dv = dM.shape[-1]
        M = B * C
        dm_c = dM.contiguous()
        new_dm = dm_c.clone()
        r0 = rows0.contiguous().view(M, A)
        l0 = lv0.contiguous().view(M, A)
        sc0 = s0.contiguous().view(M)
        vv0 = v0.contiguous().view(M, dv)
        r1 = rows1.contiguous().view(M, A)
        l1 = lv1.contiguous().view(M, A)
        sc1 = s1.contiguous().view(M)
        vv1 = v1.contiguous().view(M, dv)
        need_bwd = any(ctx.needs_input_grad[i] for i in (0, 3, 4, 7, 8))
        err0 = torch.empty((M, dv), device=dM.device, dtype=torch.float32) if need_bwd else dM.new_empty(1)
        err1 = torch.empty((M, dv), device=dM.device, dtype=torch.float32) if need_bwd else dM.new_empty(1)
        bd = max(16, triton.next_power_of_2(dv))
        nw = 2 if bd <= 64 else 4
        didx = dev_idx(dM.device)
        stream = cur_stream(didx)
        if M:
            al = ((dm_c.data_ptr() | new_dm.data_ptr() | r0.data_ptr() | l0.data_ptr() | sc0.data_ptr() | vv0.data_ptr()
                   | err0.data_ptr() | r1.data_ptr() | l1.data_ptr() | sc1.data_ptr() | vv1.data_ptr() | err1.data_ptr()) & 15) == 0
            run_ck(
                ("lex_ff", didx, r0.dtype, al, s_sig(M), A, dv, bd, need_bwd, nw),
                _lex_fold_fwd_kernel, M, 1, 1, stream,
                (dm_c, new_dm, r0, l0, sc0, vv0, err0, r1, l1, sc1, vv1, err1, M),
                dict(A=A, DV=dv, BLOCK_D=bd, SAVE_ERR=need_bwd, num_warps=nw),
            )
        has_read = rows_r is not None
        if has_read:
            rr = rows_r.contiguous().view(M, A)
            lr = lv_r.contiguous().view(M, A)
            got_r = torch.empty((B, C, dv), device=dM.device, dtype=torch.float32)
            if M:
                al_r = ((new_dm.data_ptr() | rr.data_ptr() | lr.data_ptr() | got_r.data_ptr()) & 15) == 0
                run_ck(
                    ("lex_rf", didx, rr.dtype, al_r, s_sig(M), A, dv, bd, nw),
                    _lex_read_rows_fwd_kernel, M, 1, 1, stream,
                    (new_dm, rr, lr, got_r, M),
                    dict(A=A, DV=dv, BLOCK_D=bd, num_warps=nw),
                )
        else:
            rr = lr = dM.new_empty(1)
            got_r = dM.new_empty(0)
        if need_bwd:
            ctx.save_for_backward(r0, l0, sc0, err0, r1, l1, sc1, err1, rr, lr)
            ctx.meta = (B, C, A, dv, has_read, dM.shape, s0.shape, v0.shape)
        return new_dm, got_r

    @staticmethod
    def backward(ctx, gdM_new, ggot_r):
        r0, l0, sc0, err0, r1, l1, sc1, err1, rr, lr = ctx.saved_tensors
        B, C, A, dv, has_read, dm_shape, s_shape, v_shape = ctx.meta
        M = B * C
        bd = max(16, triton.next_power_of_2(dv))
        nw = 2 if bd <= 64 else 4
        didx = dev_idx(r0.device)
        stream = cur_stream(didx)
        gdm_tot = torch.zeros(dm_shape, device=r0.device, dtype=torch.float32) if gdM_new is None else gdM_new.contiguous().clone()
        if has_read and ggot_r is not None and M:
            gg = ggot_r.contiguous()
            al_rb = ((gg.data_ptr() | rr.data_ptr() | lr.data_ptr() | gdm_tot.data_ptr()) & 15) == 0
            run_ck(
                ("lex_rb", didx, rr.dtype, al_rb, s_sig(M), A, dv, bd, nw),
                _lex_read_rows_bwd_kernel, M, 1, 1, stream,
                (gg, rr, lr, gdm_tot, M),
                dict(A=A, DV=dv, BLOCK_D=bd, num_warps=nw),
            )
        need_dm = bool(ctx.needs_input_grad[0])
        gdm_in = gdm_tot.clone() if need_dm else gdm_tot.new_empty(1)
        ds0 = torch.empty((M,), device=r0.device, dtype=torch.float32)
        dv0 = torch.empty((M, dv), device=r0.device, dtype=torch.float32)
        ds1 = torch.empty((M,), device=r0.device, dtype=torch.float32)
        dv1 = torch.empty((M, dv), device=r0.device, dtype=torch.float32)
        if M:
            al_fb = ((gdm_tot.data_ptr() | gdm_in.data_ptr() | r0.data_ptr() | l0.data_ptr() | sc0.data_ptr() | err0.data_ptr()
                      | ds0.data_ptr() | dv0.data_ptr() | r1.data_ptr() | l1.data_ptr() | sc1.data_ptr() | err1.data_ptr()
                      | ds1.data_ptr() | dv1.data_ptr()) & 15) == 0
            run_ck(
                ("lex_fb", didx, r0.dtype, al_fb, s_sig(M), A, dv, bd, need_dm, nw),
                _lex_fold_bwd_kernel, M, 1, 1, stream,
                (gdm_tot, gdm_in, r0, l0, sc0, err0, ds0, dv0, r1, l1, sc1, err1, ds1, dv1, M),
                dict(A=A, DV=dv, BLOCK_D=bd, NEED_DM=need_dm, num_warps=nw),
            )
        return (
            gdm_in if need_dm else None,
            None, None,
            ds0.view(s_shape) if ctx.needs_input_grad[3] else None,
            dv0.view(v_shape) if ctx.needs_input_grad[4] else None,
            None, None,
            ds1.view(s_shape) if ctx.needs_input_grad[7] else None,
            dv1.view(v_shape) if ctx.needs_input_grad[8] else None,
            None, None,
        )


def can_triton_lex_fold(dM: torch.Tensor, rows0: torch.Tensor) -> bool:
    return (
        dM.is_cuda
        and dM.dtype == torch.float32
        and rows0.dtype in (torch.int32, torch.int64)
        and 1 <= dM.shape[-1] <= 256
        and 1 <= rows0.shape[-1] <= 16
    )


def lex_fold_read_triton(dM, rows0, lv0, s0, v0, rows1, lv1, s1, v1, rows_r=None, lv_r=None):
    """Fused Triton CountSketch dual-fold (+ optional chunk read) with zero (B*C*A, dv) HBM buffers."""
    return _LexFoldReadFn.apply(dM, rows0, lv0, s0, v0, rows1, lv1, s1, v1, rows_r, lv_r)
