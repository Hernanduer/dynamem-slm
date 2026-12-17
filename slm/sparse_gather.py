"""Zero-sync, zero-contention masked sparse gather/overlay Triton op (`sparse_overlay_gather`).

Computes `out[i] = val_k[idx[i]] if mask[i] else base[i]` (where `idx[i]` is valid whenever `mask[i]` is True)
with ZERO GPU->CPU `.nonzero()` sync in forward and ZERO `idx==0` atomic-add contention in backward
(threads with `mask[i] == False` skip `dval_k` completely; unique `idx[i]` uses direct store or masked atomic_add).
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None

if triton is not None:
    @triton.jit
    def _masked_gather_fwd_kernel(
        base_ptr, val_ptr, idx_ptr, mask_ptr, out_ptr,
        M, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        m = tl.load(mask_ptr + row) != 0
        offs = tl.arange(0, BLOCK_D)
        dm = offs < D
        row64 = row.to(tl.int64)
        if m:
            si = tl.load(idx_ptr + row).to(tl.int64)
            x = tl.load(val_ptr + si * D + offs, mask=dm, other=0.0)
        else:
            x = tl.load(base_ptr + row64 * D + offs, mask=dm, other=0.0)
        tl.store(out_ptr + row64 * D + offs, x.to(out_ptr.dtype.element_ty), mask=dm)

    @triton.jit
    def _masked_gather_bwd_kernel(
        go_ptr, idx_ptr, mask_ptr, dbase_ptr, dval_ptr,
        M, D: tl.constexpr, BLOCK_D: tl.constexpr,
        NEED_BASE: tl.constexpr, NEED_VAL: tl.constexpr, UNIQUE_IDX: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        m = tl.load(mask_ptr + row) != 0
        offs = tl.arange(0, BLOCK_D)
        dm = offs < D
        row64 = row.to(tl.int64)
        if m:
            if NEED_BASE:
                tl.store(dbase_ptr + row64 * D + offs, tl.zeros((BLOCK_D,), dtype=dbase_ptr.dtype.element_ty), mask=dm)
            if NEED_VAL:
                gv = tl.load(go_ptr + row64 * D + offs, mask=dm, other=0.0).to(tl.float32)
                si = tl.load(idx_ptr + row).to(tl.int64)
                if UNIQUE_IDX:
                    tl.store(dval_ptr + si * D + offs, gv.to(dval_ptr.dtype.element_ty), mask=dm)
                else:
                    tl.atomic_add(dval_ptr + si * D + offs, gv, mask=dm)
        else:
            if NEED_BASE:
                gb = tl.load(go_ptr + row64 * D + offs, mask=dm, other=0.0)
                tl.store(dbase_ptr + row64 * D + offs, gb.to(dbase_ptr.dtype.element_ty), mask=dm)


class _SparseOverlayGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, val_k, idx, mask, unique_idx: bool):
        M = base.shape[0]
        rest = base.shape[1:]
        D = base[0].numel() if M > 0 else val_k[0].numel()
        base2 = base.reshape(M, D).contiguous()
        val2 = val_k.reshape(val_k.shape[0], D)
        if val2.dtype != base2.dtype or not val2.is_contiguous():
            val2 = val2.to(base2.dtype).contiguous()
        idx_c = idx.contiguous()
        mask_c = mask.contiguous()
        out = torch.empty_like(base2)
        if M > 0:
            bd = triton.next_power_of_2(D)
            nw = 4 if bd >= 256 else 2
            _masked_gather_fwd_kernel[(M,)](base2, val2, idx_c, mask_c, out, M, D=D, BLOCK_D=bd, num_warps=nw)
        ctx.save_for_backward(idx_c, mask_c)
        ctx.k_shape = val_k.shape
        ctx.val_dtype = val_k.dtype
        ctx.base_shape = base.shape
        ctx.base_dtype = base.dtype
        ctx.D = D
        ctx.unique_idx = unique_idx
        return out.view(M, *rest)

    @staticmethod
    def backward(ctx, go):
        idx_c, mask_c = ctx.saved_tensors
        M, D = ctx.base_shape[0], ctx.D
        need_base = ctx.needs_input_grad[0]
        need_val = ctx.needs_input_grad[1]
        dbase = torch.empty((M, D), dtype=ctx.base_dtype, device=go.device) if need_base else None
        K = ctx.k_shape[0]
        if need_val:
            dval = torch.zeros((K, D), dtype=ctx.val_dtype if ctx.unique_idx else torch.float32, device=go.device)
        else:
            dval = None
        if M > 0 and (need_base or need_val):
            go2 = go.reshape(M, D).contiguous()
            bd = triton.next_power_of_2(D)
            nw = 4 if bd >= 256 else 2
            _masked_gather_bwd_kernel[(M,)](
                go2, idx_c, mask_c,
                dbase if need_base else go2,
                dval if need_val else go2,
                M, D=D, BLOCK_D=bd,
                NEED_BASE=need_base, NEED_VAL=need_val, UNIQUE_IDX=ctx.unique_idx,
                num_warps=nw,
            )
        if dval is not None and dval.dtype != ctx.val_dtype:
            dval = dval.to(ctx.val_dtype)
        return (
            None if dbase is None else dbase.view(ctx.base_shape),
            None if dval is None else dval.view(ctx.k_shape),
            None, None, None,
        )


if triton is not None:
    @triton.jit
    def _multi_pass_gather_fwd_kernel(
        base_ptr, val_ptr, idx_ptr, r_ptr, out_ptr,
        M, K, P, R_START, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        ri = tl.load(r_ptr + row).to(tl.int64) - R_START
        si = tl.load(idx_ptr + row).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        dm = offs < D
        row64 = row.to(tl.int64)
        if (ri >= 0) & (ri < P) & (si >= 0):
            x = tl.load(val_ptr + (ri * K + si) * D + offs, mask=dm, other=0.0)
        else:
            x = tl.load(base_ptr + row64 * D + offs, mask=dm, other=0.0)
        tl.store(out_ptr + row64 * D + offs, x.to(out_ptr.dtype.element_ty), mask=dm)

    @triton.jit
    def _multi_pass_gather_bwd_kernel(
        go_ptr, idx_ptr, r_ptr, dbase_ptr, dval_ptr,
        M, K, P, R_START, D: tl.constexpr, BLOCK_D: tl.constexpr,
        NEED_BASE: tl.constexpr, NEED_VAL: tl.constexpr, UNIQUE_IDX: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        ri = tl.load(r_ptr + row).to(tl.int64) - R_START
        si = tl.load(idx_ptr + row).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        dm = offs < D
        row64 = row.to(tl.int64)
        if (ri >= 0) & (ri < P) & (si >= 0):
            if NEED_BASE:
                tl.store(dbase_ptr + row64 * D + offs, tl.zeros((BLOCK_D,), dtype=dbase_ptr.dtype.element_ty), mask=dm)
            if NEED_VAL:
                gv = tl.load(go_ptr + row64 * D + offs, mask=dm, other=0.0).to(tl.float32)
                dst = dval_ptr + (ri * K + si) * D + offs
                if UNIQUE_IDX:
                    tl.store(dst, gv.to(dval_ptr.dtype.element_ty), mask=dm)
                else:
                    tl.atomic_add(dst, gv, mask=dm)
        else:
            if NEED_BASE:
                gb = tl.load(go_ptr + row64 * D + offs, mask=dm, other=0.0)
                tl.store(dbase_ptr + row64 * D + offs, gb.to(dbase_ptr.dtype.element_ty), mask=dm)


class _SparseMultiPassGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, val_stack, idx, r_idx, r_start: int, unique_idx: bool):
        M = base.shape[0]
        P, K = val_stack.shape[0], val_stack.shape[1]
        rest = base.shape[1:]
        D = base[0].numel() if M > 0 else val_stack[0, 0].numel()
        base2 = base.reshape(M, D).contiguous()
        val3 = val_stack.reshape(P, K, D)
        if val3.dtype != base2.dtype or not val3.is_contiguous():
            val3 = val3.to(base2.dtype).contiguous()
        idx_c = idx.contiguous()
        r_c = r_idx.contiguous()
        out = torch.empty_like(base2)
        if M > 0:
            bd = triton.next_power_of_2(D)
            nw = 4 if bd >= 256 else 2
            _multi_pass_gather_fwd_kernel[(M,)](
                base2, val3, idx_c, r_c, out, M, K, P, r_start, D=D, BLOCK_D=bd, num_warps=nw,
            )
        ctx.save_for_backward(idx_c, r_c)
        ctx.val_shape = val_stack.shape
        ctx.val_dtype = val_stack.dtype
        ctx.base_shape = base.shape
        ctx.base_dtype = base.dtype
        ctx.D = D
        ctx.r_start = r_start
        ctx.unique_idx = unique_idx
        return out.view(M, *rest)

    @staticmethod
    def backward(ctx, go):
        idx_c, r_c = ctx.saved_tensors
        M, D = ctx.base_shape[0], ctx.D
        P, K = ctx.val_shape[0], ctx.val_shape[1]
        need_base = ctx.needs_input_grad[0]
        need_val = ctx.needs_input_grad[1]
        dbase = torch.empty((M, D), dtype=ctx.base_dtype, device=go.device) if need_base else None
        if need_val:
            dval = torch.zeros((P, K, D), dtype=ctx.val_dtype if ctx.unique_idx else torch.float32, device=go.device)
        else:
            dval = None
        if M > 0 and (need_base or need_val):
            go2 = go.reshape(M, D).contiguous()
            bd = triton.next_power_of_2(D)
            nw = 4 if bd >= 256 else 2
            _multi_pass_gather_bwd_kernel[(M,)](
                go2, idx_c, r_c,
                dbase if need_base else go2,
                dval if need_val else go2,
                M, K, P, ctx.r_start, D=D, BLOCK_D=bd,
                NEED_BASE=need_base, NEED_VAL=need_val, UNIQUE_IDX=ctx.unique_idx,
                num_warps=nw,
            )
        if dval is not None and dval.dtype != ctx.val_dtype:
            dval = dval.to(ctx.val_dtype)
        return (
            None if dbase is None else dbase.view(ctx.base_shape),
            None if dval is None else dval.view(ctx.val_shape),
            None, None, None, None,
        )


def sparse_multi_pass_gather(base: torch.Tensor, val_stack: torch.Tensor, idx: torch.Tensor,
                             r_idx: torch.Tensor, r_start: int, unique_idx: bool = False) -> torch.Tensor:
    """Fused multi-pass zero-sync sparse gather for `P` passes sharing one `slot_map` (`val_stack`: `(P, K, ...)`).
    Replaces `P` sequential `sparse_overlay_gather` autograd nodes & kernel launches with 1 forward + 1 backward pass."""
    P, K = val_stack.shape[0], val_stack.shape[1]
    if base.shape[0] == 0 or P == 0 or K == 0:
        return base
    if base.is_cuda and triton is not None and base.dtype in (torch.bfloat16, torch.float16, torch.float32):
        D = base[0].numel()
        if D <= 2048:
            return _SparseMultiPassGather.apply(base, val_stack, idx, r_idx, r_start, unique_idx)
    mask = (r_idx >= r_start) & (r_idx < r_start + P) & (idx >= 0)
    hit_pos = mask.nonzero()[:, 0]
    if len(hit_pos) == 0:
        return base
    ri = r_idx.index_select(0, hit_pos) - r_start
    si = idx.index_select(0, hit_pos).long()
    return base.index_put((hit_pos,), val_stack[ri, si].to(base.dtype))


def sparse_overlay_gather(base: torch.Tensor, val_k: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor, unique_idx: bool = False) -> torch.Tensor:
    """Zero-sync `torch.where(mask[..., None], val_k[idx], base)` with zero backward contention on masked-out rows."""
    if base.is_cuda and triton is not None and base.shape[0] > 0 and base.dtype in (torch.bfloat16, torch.float16, torch.float32):
        D = base[0].numel()
        if D <= 2048:
            return _SparseOverlayGather.apply(base, val_k, idx, mask, unique_idx)
    hit_pos = mask.nonzero()[:, 0]
    if len(hit_pos) == 0:
        return base
    src = idx.index_select(0, hit_pos).long()
    return base.index_put((hit_pos,), val_k.index_select(0, src).to(base.dtype))
