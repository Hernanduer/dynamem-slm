"""Fused Triton span-read & batched-backward autograd ops (`slm::span_mean`, `slm::span_read_shared`) for `--point-mid`.

1. Eliminates the full `(B, T, d)` fp32 `place.cumsum(1)` outer-dim scan (~3.7 ms GPU + 19 MB VRAM per task step)
   by directly reading endpoints + inclusive span mean `place[b, p0..max(p0, p1)]` for only the K pointing rows.
2. With `shared(place)` (mirrors `_Shared` / `Overlay.one_back`), ALL ~20 pointer reads across `fed_into` and `beyond`
   push `(b, p0, p1, g0, g1, gm)` into one step bucket and run ONE `torch.zeros((B, L, d), fp32)` + ONE fused
   backward scatter kernel per step — eliminating ~60 full `(B, T, d)` zero-fills and `CUDAFunctor_add` passes (~1.5 GB traffic).
Registered via `torch.library.custom_op` + `register_autograd` for zero-graph-break `torch.compile(fullgraph=True)`.
"""
import torch
import triton
import triton.language as tl

from .shared_bwd import BucketRegistry
from .triton_util import cur_stream, dev_idx, run_ck, s_sig


@triton.jit
def _span_mean_fwd_kernel(place_ptr, b_ptr, p0_ptr, p1_ptr, out_ptr, stride_b, stride_l, d: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    bi = tl.load(b_ptr + row)
    p0 = tl.load(p0_ptr + row)
    p1 = tl.load(p1_ptr + row)
    p1c = tl.maximum(p0, p1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    base = place_ptr + bi * stride_b
    for t in range(p0, p1c + 1):
        acc += tl.load(base + t * stride_l + offs, mask=mask, other=0.0).to(tl.float32)
    cnt = (p1c - p0 + 1).to(tl.float32)
    tl.store(out_ptr + row * d + offs, (acc / cnt).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _span_mean_bwd_kernel(go_ptr, b_ptr, p0_ptr, p1_ptr, dplace_ptr, stride_b, stride_l, d: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    bi = tl.load(b_ptr + row)
    p0 = tl.load(p0_ptr + row)
    p1 = tl.load(p1_ptr + row)
    p1c = tl.maximum(p0, p1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d
    cnt = (p1c - p0 + 1).to(tl.float32)
    g = tl.load(go_ptr + row * d + offs, mask=mask, other=0.0).to(tl.float32) / cnt
    base = dplace_ptr + bi * stride_b
    for t in range(p0, p1c + 1):
        tl.atomic_add(base + t * stride_l + offs, g, mask=mask)


@triton.jit
def _span_tri_fwd_kernel(
    place_ptr, b_ptr, p0_ptr, p1_ptr, out0_ptr, out1_ptr, outm_ptr,
    stride_b, stride_l, d: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    bi = tl.load(b_ptr + row)
    p0 = tl.load(p0_ptr + row)
    p1 = tl.load(p1_ptr + row)
    p1c = tl.maximum(p0, p1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d
    base = place_ptr + bi * stride_b
    v0 = tl.load(base + p0 * stride_l + offs, mask=mask, other=0.0)
    v1 = tl.load(base + p1 * stride_l + offs, mask=mask, other=0.0)
    tl.store(out0_ptr + row * d + offs, v0, mask=mask)
    tl.store(out1_ptr + row * d + offs, v1, mask=mask)
    acc = v0.to(tl.float32)
    for t in range(p0 + 1, p1c + 1):
        acc += tl.load(base + t * stride_l + offs, mask=mask, other=0.0).to(tl.float32)
    cnt = (p1c - p0 + 1).to(tl.float32)
    tl.store(outm_ptr + row * d + offs, (acc / cnt).to(outm_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _span_tri_bwd_kernel(
    g0_ptr, g1_ptr, gm_ptr, b_ptr, p0_ptr, p1_ptr, dplace_ptr,
    stride_b, stride_l, d: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    bi = tl.load(b_ptr + row)
    p0 = tl.load(p0_ptr + row)
    p1 = tl.load(p1_ptr + row)
    p1c = tl.maximum(p0, p1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d
    base = dplace_ptr + bi * stride_b
    g0 = tl.load(g0_ptr + row * d + offs, mask=mask, other=0.0).to(tl.float32)
    g1 = tl.load(g1_ptr + row * d + offs, mask=mask, other=0.0).to(tl.float32)
    tl.atomic_add(base + p0 * stride_l + offs, g0, mask=mask)
    tl.atomic_add(base + p1 * stride_l + offs, g1, mask=mask)
    cnt = (p1c - p0 + 1).to(tl.float32)
    gm = tl.load(gm_ptr + row * d + offs, mask=mask, other=0.0).to(tl.float32) / cnt
    for t in range(p0, p1c + 1):
        tl.atomic_add(base + t * stride_l + offs, gm, mask=mask)


@triton.jit
def _span_pent_fwd_kernel(
    place_ptr, b_ptr, p0_ptr, p1_ptr, t_ptr, out0_ptr, out1_ptr, outm_ptr, outl_ptr, outr_ptr,
    stride_b, stride_l, C: tl.constexpr, d: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    bi = tl.load(b_ptr + row)
    p0 = tl.load(p0_ptr + row)
    p1 = tl.load(p1_ptr + row)
    ti = tl.load(t_ptr + row)
    p1c = tl.maximum(p0, p1)
    base_pos = tl.maximum(ti // C - 1, 0) * C
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d
    row_base = place_ptr + bi * stride_b
    v0 = tl.load(row_base + p0 * stride_l + offs, mask=mask, other=0.0)
    v1 = tl.load(row_base + p1 * stride_l + offs, mask=mask, other=0.0)
    tl.store(out0_ptr + row * d + offs, v0, mask=mask)
    tl.store(out1_ptr + row * d + offs, v1, mask=mask)
    acc = v0.to(tl.float32)
    for pos in range(p0 + 1, p1c + 1):
        acc += tl.load(row_base + pos * stride_l + offs, mask=mask, other=0.0).to(tl.float32)
    cnt = (p1c - p0 + 1).to(tl.float32)
    tl.store(outm_ptr + row * d + offs, (acc / cnt).to(outm_ptr.dtype.element_ty), mask=mask)
    has_l = p0 > base_pos
    pl = tl.maximum(p0 - 1, 0)
    vl = tl.load(row_base + pl * stride_l + offs, mask=mask & has_l, other=0.0)
    tl.store(outl_ptr + row * d + offs, vl, mask=mask)
    has_r = p1c < ti
    pr = tl.minimum(p1c + 1, ti)
    vr = tl.load(row_base + pr * stride_l + offs, mask=mask & has_r, other=0.0)
    tl.store(outr_ptr + row * d + offs, vr, mask=mask)


@triton.jit
def _span_pent_bwd_kernel(
    g0_ptr, g1_ptr, gm_ptr, gl_ptr, gr_ptr, b_ptr, p0_ptr, p1_ptr, t_ptr, dplace_ptr,
    stride_b, stride_l, C: tl.constexpr, d: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    bi = tl.load(b_ptr + row)
    p0 = tl.load(p0_ptr + row)
    p1 = tl.load(p1_ptr + row)
    ti = tl.load(t_ptr + row)
    p1c = tl.maximum(p0, p1)
    base_pos = tl.maximum(ti // C - 1, 0) * C
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d
    row_base = dplace_ptr + bi * stride_b
    g0 = tl.load(g0_ptr + row * d + offs, mask=mask, other=0.0).to(tl.float32)
    g1 = tl.load(g1_ptr + row * d + offs, mask=mask, other=0.0).to(tl.float32)
    tl.atomic_add(row_base + p0 * stride_l + offs, g0, mask=mask)
    tl.atomic_add(row_base + p1 * stride_l + offs, g1, mask=mask)
    cnt = (p1c - p0 + 1).to(tl.float32)
    gm = tl.load(gm_ptr + row * d + offs, mask=mask, other=0.0).to(tl.float32) / cnt
    for pos in range(p0, p1c + 1):
        tl.atomic_add(row_base + pos * stride_l + offs, gm, mask=mask)
    if p0 > base_pos:
        gl = tl.load(gl_ptr + row * d + offs, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_add(row_base + (p0 - 1) * stride_l + offs, gl, mask=mask)
    if p1c < ti:
        gr = tl.load(gr_ptr + row * d + offs, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_add(row_base + (p1c + 1) * stride_l + offs, gr, mask=mask)


@torch.library.custom_op("slm::span_mean", mutates_args=())
def _span_mean_op(place: torch.Tensor, b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
    d = place.shape[-1]
    K = b.shape[0]
    out = torch.empty((K, d), dtype=place.dtype, device=place.device)
    if K == 0:
        return out
    pl = place if place.stride(-1) == 1 else place.contiguous()
    bc, p0c, p1c = b.contiguous(), p0.contiguous(), p1.contiguous()
    block_d = triton.next_power_of_2(max(d, 16))
    didx = dev_idx(pl.device)
    al = ((pl.data_ptr() | bc.data_ptr() | p0c.data_ptr() | p1c.data_ptr() | out.data_ptr()) & 15) == 0
    sb, sl = pl.stride(0), pl.stride(1)
    run_ck(
        ("sp_mf", didx, pl.dtype, bc.dtype, p0c.dtype, p1c.dtype, al, s_sig(sb, sl), d, block_d),
        _span_mean_fwd_kernel, K, 1, 1, cur_stream(didx),
        (pl, bc, p0c, p1c, out, sb, sl), dict(d=d, BLOCK_D=block_d),
    )
    return out


@_span_mean_op.register_fake
def _(place: torch.Tensor, b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
    return place.new_empty((b.shape[0], place.shape[-1]))


@torch.library.custom_op("slm::span_mean_bwd", mutates_args=())
def _span_mean_bwd_op(grad_out: torch.Tensor, b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, B: int, L: int, dtype_code: int) -> torch.Tensor:
    d = grad_out.shape[-1]
    K = b.shape[0]
    dt = {0: torch.bfloat16, 1: torch.float16, 2: torch.float32}[dtype_code]
    dpl = torch.zeros((B, L, d), dtype=torch.float32, device=grad_out.device)
    if K > 0:
        goc, bc, p0c, p1c = grad_out.contiguous(), b.contiguous(), p0.contiguous(), p1.contiguous()
        block_d = triton.next_power_of_2(max(d, 16))
        didx = dev_idx(dpl.device)
        al = ((goc.data_ptr() | bc.data_ptr() | p0c.data_ptr() | p1c.data_ptr() | dpl.data_ptr()) & 15) == 0
        sb, sl = dpl.stride(0), dpl.stride(1)
        run_ck(
            ("sp_mb", didx, goc.dtype, bc.dtype, p0c.dtype, p1c.dtype, al, s_sig(sb, sl), d, block_d),
            _span_mean_bwd_kernel, K, 1, 1, cur_stream(didx),
            (goc, bc, p0c, p1c, dpl, sb, sl), dict(d=d, BLOCK_D=block_d),
        )
    return dpl.to(dt)


@_span_mean_bwd_op.register_fake
def _(grad_out: torch.Tensor, b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, B: int, L: int, dtype_code: int) -> torch.Tensor:
    dt = {0: torch.bfloat16, 1: torch.float16, 2: torch.float32}[dtype_code]
    return grad_out.new_empty((B, L, grad_out.shape[-1]), dtype=dt)


def _span_mean_setup(ctx, inputs, output):
    place, b, p0, p1 = inputs
    ctx.save_for_backward(b, p0, p1)
    ctx.B = place.shape[0]
    ctx.L = place.shape[1]
    ctx.dtype_code = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}[place.dtype]


def _span_mean_bwd(ctx, grad_out):
    b, p0, p1 = ctx.saved_tensors
    dpl = _span_mean_bwd_op(grad_out, b, p0, p1, ctx.B, ctx.L, ctx.dtype_code)
    return dpl, None, None, None


_span_mean_op.register_autograd(_span_mean_bwd, setup_context=_span_mean_setup)


# ---- Batched shared-bucket pointer reads (`slm::span_tri_shared`, mirrors `Overlay.one_back` / `_Shared`) ----
_SPAN_REG = BucketRegistry("slm.span_kernel.shared")
_SPAN_BUCKETS = _SPAN_REG.buckets


@torch.library.custom_op("slm::span_push", mutates_args=())
def _span_push(b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, g0: torch.Tensor, g1: torch.Tensor, gm: torch.Tensor, bid: torch.Tensor) -> torch.Tensor:
    bid_i = int(bid.item())
    bucket = _SPAN_REG.get(bid_i)
    if bucket is not None and b.shape[0] > 0:
        bucket.append((b, p0, p1, g0, g1, gm))
        _SPAN_REG.arm_cleanup(bid_i, list.clear)
    return g0.new_zeros(())


@_span_push.register_fake
def _(b, p0, p1, g0, g1, gm, bid):
    return g0.new_zeros(())


@torch.library.custom_op("slm::span_tri_shared", mutates_args=())
def _span_tri_shared_op(place: torch.Tensor, b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, token: torch.Tensor, bid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d = place.shape[-1]
    K = b.shape[0]
    out0 = torch.empty((K, d), dtype=place.dtype, device=place.device)
    out1 = torch.empty((K, d), dtype=place.dtype, device=place.device)
    outm = torch.empty((K, d), dtype=place.dtype, device=place.device)
    if K > 0:
        pl = place if place.stride(-1) == 1 else place.contiguous()
        bc, p0c, p1c = b.contiguous(), p0.contiguous(), p1.contiguous()
        block_d = triton.next_power_of_2(max(d, 16))
        didx = dev_idx(pl.device)
        al = ((pl.data_ptr() | bc.data_ptr() | p0c.data_ptr() | p1c.data_ptr() | out0.data_ptr() | out1.data_ptr() | outm.data_ptr()) & 15) == 0
        sb, sl = pl.stride(0), pl.stride(1)
        run_ck(
            ("sp_tf", didx, pl.dtype, bc.dtype, p0c.dtype, p1c.dtype, al, s_sig(sb, sl), d, block_d),
            _span_tri_fwd_kernel, K, 1, 1, cur_stream(didx),
            (pl, bc, p0c, p1c, out0, out1, outm, sb, sl), dict(d=d, BLOCK_D=block_d),
        )
    return out0, out1, outm


@_span_tri_shared_op.register_fake
def _(place, b, p0, p1, token, bid):
    K, d = b.shape[0], place.shape[-1]
    return place.new_empty((K, d)), place.new_empty((K, d)), place.new_empty((K, d))


def _span_tri_setup(ctx, inputs, output):
    place, b, p0, p1, token, bid = inputs
    ctx.save_for_backward(b, p0, p1, bid)


def _span_tri_bwd(ctx, g0, g1, gm):
    b, p0, p1, bid = ctx.saved_tensors
    tok_g = _span_push(b, p0, p1, g0, g1, gm, bid)
    return None, None, None, None, tok_g, None


_span_tri_shared_op.register_autograd(_span_tri_bwd, setup_context=_span_tri_setup)


@torch.library.custom_op("slm::span_pent_push", mutates_args=())
def _span_pent_push(
    b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, t: torch.Tensor, C: int,
    g0: torch.Tensor, g1: torch.Tensor, gm: torch.Tensor, gl: torch.Tensor, gr: torch.Tensor, bid: torch.Tensor,
) -> torch.Tensor:
    bid_i = int(bid.item())
    bucket = _SPAN_REG.get(bid_i)
    if bucket is not None and b.shape[0] > 0:
        bucket.append((b, p0, p1, t, C, g0, g1, gm, gl, gr))
        _SPAN_REG.arm_cleanup(bid_i, list.clear)
    return g0.new_zeros(())


@_span_pent_push.register_fake
def _(b, p0, p1, t, C, g0, g1, gm, gl, gr, bid):
    return g0.new_zeros(())


@torch.library.custom_op("slm::span_pent_shared", mutates_args=())
def _span_pent_shared_op(
    place: torch.Tensor, b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, t: torch.Tensor, C: int,
    token: torch.Tensor, bid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d = place.shape[-1]
    K = b.shape[0]
    out0 = torch.empty((K, d), dtype=place.dtype, device=place.device)
    out1 = torch.empty((K, d), dtype=place.dtype, device=place.device)
    outm = torch.empty((K, d), dtype=place.dtype, device=place.device)
    outl = torch.empty((K, d), dtype=place.dtype, device=place.device)
    outr = torch.empty((K, d), dtype=place.dtype, device=place.device)
    if K > 0:
        pl = place if place.stride(-1) == 1 else place.contiguous()
        bc, p0c, p1c, tc = b.contiguous(), p0.contiguous(), p1.contiguous(), t.contiguous()
        block_d = triton.next_power_of_2(max(d, 16))
        didx = dev_idx(pl.device)
        al = ((pl.data_ptr() | bc.data_ptr() | p0c.data_ptr() | p1c.data_ptr() | tc.data_ptr() | out0.data_ptr() | out1.data_ptr() | outm.data_ptr() | outl.data_ptr() | outr.data_ptr()) & 15) == 0
        sb, sl = pl.stride(0), pl.stride(1)
        run_ck(
            ("sp_pf", didx, pl.dtype, bc.dtype, p0c.dtype, p1c.dtype, tc.dtype, al, s_sig(sb, sl), C, d, block_d),
            _span_pent_fwd_kernel, K, 1, 1, cur_stream(didx),
            (pl, bc, p0c, p1c, tc, out0, out1, outm, outl, outr, sb, sl), dict(C=C, d=d, BLOCK_D=block_d),
        )
    return out0, out1, outm, outl, outr


@_span_pent_shared_op.register_fake
def _(place, b, p0, p1, t, C, token, bid):
    K, d = b.shape[0], place.shape[-1]
    return (place.new_empty((K, d)), place.new_empty((K, d)), place.new_empty((K, d)),
            place.new_empty((K, d)), place.new_empty((K, d)))


def _span_pent_setup(ctx, inputs, output):
    place, b, p0, p1, t, C, token, bid = inputs
    ctx.save_for_backward(b, p0, p1, t, bid)
    ctx.C = C


def _span_pent_bwd(ctx, g0, g1, gm, gl, gr):
    b, p0, p1, t, bid = ctx.saved_tensors
    tok_g = _span_pent_push(b, p0, p1, t, ctx.C, g0, g1, gm, gl, gr, bid)
    return None, None, None, None, None, None, tok_g, None


_span_pent_shared_op.register_autograd(_span_pent_bwd, setup_context=_span_pent_setup)


class _SpanShared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, place):
        bid, drop, bid_t = _SPAN_REG.alloc([])
        ctx.bid = bid
        ctx._drop = drop
        ctx.shape = place.shape
        ctx.dtype = place.dtype
        ctx.device = place.device
        return place.new_zeros(()), bid_t

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _, __):
        bucket = _SPAN_REG.get(ctx.bid)
        if not bucket:
            return None
        items = list(bucket)
        bucket.clear()
        B, L, d = ctx.shape
        dpl = torch.zeros((B, L, d), dtype=torch.float32, device=ctx.device)
        block_d = triton.next_power_of_2(max(d, 16))
        tri = [x for x in items if len(x) == 6]
        if tri:
            b = torch.cat([x[0] for x in tri]).contiguous()
            p0 = torch.cat([x[1] for x in tri]).contiguous()
            p1 = torch.cat([x[2] for x in tri]).contiguous()
            g0 = torch.cat([x[3] for x in tri]).contiguous()
            g1 = torch.cat([x[4] for x in tri]).contiguous()
            gm = torch.cat([x[5] for x in tri]).contiguous()
            K = b.shape[0]
            if K > 0:
                didx = dev_idx(dpl.device)
                al = ((g0.data_ptr() | g1.data_ptr() | gm.data_ptr() | b.data_ptr() | p0.data_ptr() | p1.data_ptr() | dpl.data_ptr()) & 15) == 0
                sb, sl = dpl.stride(0), dpl.stride(1)
                run_ck(
                    ("sp_tb", didx, g0.dtype, g1.dtype, gm.dtype, b.dtype, p0.dtype, p1.dtype, al, s_sig(sb, sl), d, block_d),
                    _span_tri_bwd_kernel, K, 1, 1, cur_stream(didx),
                    (g0, g1, gm, b, p0, p1, dpl, sb, sl), dict(d=d, BLOCK_D=block_d),
                )
        pent = [x for x in items if len(x) == 10]
        if pent:
            C = pent[0][4]
            b = torch.cat([x[0] for x in pent]).contiguous()
            p0 = torch.cat([x[1] for x in pent]).contiguous()
            p1 = torch.cat([x[2] for x in pent]).contiguous()
            t = torch.cat([x[3] for x in pent]).contiguous()
            g0 = torch.cat([x[5] for x in pent]).contiguous()
            g1 = torch.cat([x[6] for x in pent]).contiguous()
            gm = torch.cat([x[7] for x in pent]).contiguous()
            gl = torch.cat([x[8] for x in pent]).contiguous()
            gr = torch.cat([x[9] for x in pent]).contiguous()
            K = b.shape[0]
            if K > 0:
                didx = dev_idx(dpl.device)
                al = ((g0.data_ptr() | g1.data_ptr() | gm.data_ptr() | gl.data_ptr() | gr.data_ptr() | b.data_ptr() | p0.data_ptr() | p1.data_ptr() | t.data_ptr() | dpl.data_ptr()) & 15) == 0
                sb, sl = dpl.stride(0), dpl.stride(1)
                run_ck(
                    ("sp_pb", didx, g0.dtype, g1.dtype, gm.dtype, gl.dtype, gr.dtype, b.dtype, p0.dtype, p1.dtype, t.dtype, al, s_sig(sb, sl), C, d, block_d),
                    _span_pent_bwd_kernel, K, 1, 1, cur_stream(didx),
                    (g0, g1, gm, gl, gr, b, p0, p1, t, dpl, sb, sl), dict(C=C, d=d, BLOCK_D=block_d),
                )
        return dpl.to(ctx.dtype)


def shared(place: torch.Tensor):
    """Create a step-wide shared gradient bucket for `place` (`(token, bid)`), or None when grads are disabled."""
    if not (torch.is_grad_enabled() and place.requires_grad and can_triton_span(place)):
        return None
    return _SpanShared.apply(place)


def span_read_shared(place: torch.Tensor, b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, shared_tok):
    """Fused `(place[b, p0], place[b, p1], span_mean(place, b, p0, p1))` with one batched backward per step."""
    token, bid = shared_tok
    return _span_tri_shared_op(place.detach(), b, p0, p1, token, bid)


def span_pent_read_shared(place: torch.Tensor, b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor, t: torch.Tensor, C: int, shared_tok):
    """Fused `(v0, v1, mid, vl, vr)` with `--point-ctx` ±1 causal boundary context and one batched backward per step."""
    token, bid = shared_tok
    return _span_pent_shared_op(place.detach(), b, p0, p1, t, int(C), token, bid)


def can_triton_span(place: torch.Tensor) -> bool:
    return (place.is_cuda and place.ndim == 3 and place.shape[-1] <= 512
            and place.dtype in (torch.bfloat16, torch.float16, torch.float32))


def span_mean(place: torch.Tensor, b: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
    return _span_mean_op(place, b, p0, p1)
