"""L2-tiled ReLU^2 MLP custom op (`slm::relu2_mlp_fwd` / `slm::relu2_mlp_bwd`) for dense training passes.

At wide MLP sizes (e.g. `mlp=1536`, `loop_mlp=2016`, `N=24,576..49,152`), standard compiled
`out(relu(fc(x))^2)` saves BOTH `(N, M)` pre-activation and post-activation bf16 tensors
(`~192 MiB` per block at `N=24,576, M=2016`) and spills 95 MiB intermediates past L2 cache.
Tiling over rows (`chunk=4096` -> `15.75 MiB` tile, 100% L2-resident on Ada 64 MB / Blackwell 128 MB)
with in-place Triton ReLU^2 + recomputed `h_pre` in backward and in-place `fp32` `addmm` weight-grad
accumulation matches compiled speed while cutting saved activation VRAM by ~17x (`204 -> 12 MiB`/block),
unlocking uncheckpointed pass-0 `think` and uncheckpointed `write_sets` within the 10.5 GB cap.
"""
import torch
import triton
import triton.language as tl

_HAS_ADDMM_OUT_DTYPE = None


def _can_addmm_fp32() -> bool:
    global _HAS_ADDMM_OUT_DTYPE
    if _HAS_ADDMM_OUT_DTYPE is None:
        try:
            a = torch.empty((16, 16), device="cuda", dtype=torch.bfloat16)
            b = torch.empty((16, 16), device="cuda", dtype=torch.bfloat16)
            c = torch.zeros((16, 16), device="cuda", dtype=torch.float32)
            torch.mm(a, b, out=c, out_dtype=torch.float32)
            torch.addmm(c, a, b, out=c, out_dtype=torch.float32)
            _HAS_ADDMM_OUT_DTYPE = True
        except Exception:
            _HAS_ADDMM_OUT_DTYPE = False
    return _HAS_ADDMM_OUT_DTYPE


@triton.jit
def _relu2_fwd_inplace_kernel(x_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(x_ptr + offs, (r * r).to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _relu2_bwd_inplace_kernel(hp_ptr, da_ptr, n_elem, BLOCK: tl.constexpr):
    """Overwrites `da -> d_pre = 2 * relu(hp) * da` AND `hp -> h_act = relu(hp)^2` in-place."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    hp = tl.load(hp_ptr + offs, mask=m, other=0.0).to(tl.float32)
    da = tl.load(da_ptr + offs, mask=m, other=0.0).to(tl.float32)
    r = tl.maximum(hp, 0.0)
    tl.store(da_ptr + offs, (2.0 * r * da).to(da_ptr.dtype.element_ty), mask=m)
    tl.store(hp_ptr + offs, (r * r).to(hp_ptr.dtype.element_ty), mask=m)


def _acc_dw(acc_fp32: torch.Tensor, a: torch.Tensor, b: torch.Tensor, tmp: torch.Tensor | None):
    if _can_addmm_fp32():
        torch.addmm(acc_fp32, a, b, out=acc_fp32, out_dtype=torch.float32)
    else:
        torch.mm(a, b, out=tmp)
        acc_fp32.add_(tmp)


@torch.library.custom_op("slm::relu2_mlp_fwd", mutates_args=())
def _relu2_mlp_fwd_op(x: torch.Tensor, w_fc: torch.Tensor, w_out: torch.Tensor, chunk: int) -> torch.Tensor:
    N, D = x.shape
    M = w_fc.shape[0]
    if x.stride(-1) != 1 or not x.is_contiguous():
        x = x.contiguous()
    wfc_b = w_fc if w_fc.dtype == x.dtype else w_fc.to(x.dtype)
    wout_b = w_out if w_out.dtype == x.dtype else w_out.to(x.dtype)
    if not wfc_b.is_contiguous():
        wfc_b = wfc_b.contiguous()
    if not wout_b.is_contiguous():
        wout_b = wout_b.contiguous()
    out = torch.empty((N, D), dtype=x.dtype, device=x.device)
    if N == 0:
        return out
    cs = min(N, chunk)
    hb = torch.empty((cs, M), dtype=x.dtype, device=x.device)
    wfc_t = wfc_b.t()
    wout_t = wout_b.t()
    for s in range(0, N, cs):
        e = min(s + cs, N)
        k = e - s
        h = torch.mm(x[s:e], wfc_t, out=hb[:k])
        ne = k * M
        _relu2_fwd_inplace_kernel[(triton.cdiv(ne, 1024),)](h, ne, BLOCK=1024, num_warps=4)
        torch.mm(h, wout_t, out=out[s:e])
    return out


@_relu2_mlp_fwd_op.register_fake
def _(x: torch.Tensor, w_fc: torch.Tensor, w_out: torch.Tensor, chunk: int) -> torch.Tensor:
    return x.new_empty(x.shape)


@torch.library.custom_op("slm::relu2_mlp_bwd", mutates_args=())
def _relu2_mlp_bwd_op(
    go: torch.Tensor, x: torch.Tensor, w_fc: torch.Tensor, w_out: torch.Tensor,
    chunk: int, need_x: bool, need_fc: bool, need_out: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = x.shape
    M = w_fc.shape[0]
    if not go.is_contiguous():
        go = go.contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    dt = x.dtype
    if go.dtype != dt:
        go = go.to(dt)
    wfc_b = w_fc if w_fc.dtype == dt else w_fc.to(dt)
    wout_b = w_out if w_out.dtype == dt else w_out.to(dt)
    if not wfc_b.is_contiguous():
        wfc_b = wfc_b.contiguous()
    if not wout_b.is_contiguous():
        wout_b = wout_b.contiguous()

    dx = torch.empty((N, D), dtype=dt, device=x.device) if need_x else x.new_empty(1)
    use_addmm = (dt == torch.bfloat16) and _can_addmm_fp32()
    if N > 0 and (need_x or need_fc or need_out):
        dw_fc_acc = (torch.empty if use_addmm else torch.zeros)((M, D), dtype=torch.float32, device=x.device) if need_fc else None
        dw_out_acc = (torch.empty if use_addmm else torch.zeros)((D, M), dtype=torch.float32, device=x.device) if need_out else None
        cs = min(N, chunk)
        b_da = torch.empty((cs, M), dtype=dt, device=x.device)
        b_hp = torch.empty((cs, M), dtype=dt, device=x.device)
        tf = None if (use_addmm or not need_fc) else torch.empty((M, D), dtype=dt, device=x.device)
        to_ = None if (use_addmm or not need_out) else torch.empty((D, M), dtype=dt, device=x.device)
        wfc_t = wfc_b.t()
        for s in range(0, N, cs):
            e = min(s + cs, N)
            k = e - s
            gs = go[s:e]
            xs = x[s:e]
            da = torch.mm(gs, wout_b, out=b_da[:k])
            hp = torch.mm(xs, wfc_t, out=b_hp[:k])
            ne = k * M
            _relu2_bwd_inplace_kernel[(triton.cdiv(ne, 1024),)](hp, da, ne, BLOCK=1024, num_warps=4)
            # da is now d_pre = 2 * relu(hp) * d_act; hp is now h_act = relu(hp)^2
            if need_x:
                torch.mm(da, wfc_b, out=dx[s:e])
            if need_fc:
                if use_addmm:
                    if s == 0:
                        torch.mm(da.t(), xs, out=dw_fc_acc, out_dtype=torch.float32)
                    else:
                        torch.addmm(dw_fc_acc, da.t(), xs, out=dw_fc_acc, out_dtype=torch.float32)
                else:
                    torch.mm(da.t(), xs, out=tf)
                    dw_fc_acc.add_(tf)
            if need_out:
                if use_addmm:
                    if s == 0:
                        torch.mm(gs.t(), hp, out=dw_out_acc, out_dtype=torch.float32)
                    else:
                        torch.addmm(dw_out_acc, gs.t(), hp, out=dw_out_acc, out_dtype=torch.float32)
                else:
                    torch.mm(gs.t(), hp, out=to_)
                    dw_out_acc.add_(to_)
    else:
        dw_fc_acc = torch.zeros((M, D), dtype=torch.float32, device=x.device) if need_fc else None
        dw_out_acc = torch.zeros((D, M), dtype=torch.float32, device=x.device) if need_out else None
    dw_fc = dw_fc_acc.to(w_fc.dtype) if need_fc else w_fc.new_empty(1)
    dw_out = dw_out_acc.to(w_out.dtype) if need_out else w_out.new_empty(1)
    return dx, dw_fc, dw_out


@_relu2_mlp_bwd_op.register_fake
def _(go, x, w_fc, w_out, chunk, need_x, need_fc, need_out):
    return (
        x.new_empty(x.shape) if need_x else x.new_empty(1),
        w_fc.new_empty(w_fc.shape) if need_fc else w_fc.new_empty(1),
        w_out.new_empty(w_out.shape) if need_out else w_out.new_empty(1),
    )


def _setup(ctx, inputs, output):
    x, w_fc, w_out, chunk = inputs
    ctx.save_for_backward(x, w_fc, w_out)
    ctx.chunk = chunk


def _bwd(ctx, grad_out):
    x, w_fc, w_out = ctx.saved_tensors
    nx, nfc, nout = ctx.needs_input_grad[:3]
    dx, dw_fc, dw_out = _relu2_mlp_bwd_op(grad_out, x, w_fc, w_out, ctx.chunk, nx, nfc, nout)
    return dx if nx else None, dw_fc if nfc else None, dw_out if nout else None, None


_relu2_mlp_fwd_op.register_autograd(_bwd, setup_context=_setup)


def can_chunk_relu2_mlp(x: torch.Tensor, w_fc: torch.Tensor, min_m: int = 1024) -> bool:
    if not (x.is_cuda and torch.is_grad_enabled() and w_fc.shape[0] >= min_m):
        return False
    if torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda") == torch.bfloat16 and x.dtype in (torch.bfloat16, torch.float32)
    return x.dtype == torch.bfloat16


def relu2_mlp_chunked(x: torch.Tensor, w_fc: torch.Tensor, w_out: torch.Tensor, chunk: int = 0) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.dtype != torch.bfloat16 and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    if chunk <= 0:
        # Target ~18 MiB bf16 intermediate tile (2 tiles = ~36 MiB L2-resident on 64 MB Ada L2):
        # M <= 1536 -> 6144 (4 tiles for N=24576, -11.6%); M > 1536 -> 4096 (6 tiles, 16 MiB each).
        chunk = 6144 if w_fc.shape[0] <= 1536 else 4096
    return _relu2_mlp_fwd_op(x2, w_fc, w_out, chunk).view(*lead, x.shape[-1])
