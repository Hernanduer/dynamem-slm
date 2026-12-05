"""`Overlay.overlap`'s pair sum on the card as two Triton kernels (slm/memory.py imports this at the first call on the card,
where Triton is there and `memory.TRITON` holds; elsewhere `_Pairs` is the sum, and the reference the tests hold this to).

What is summed (`_Pairs`): for each token k (K of them) and each of its `A` keys a, the entries j of its chunk's writes
that share the key, a run of the list of the writes by key (`Overlay.keyed`) starting at start[k * A + a], count[k * A + a]
long; out[k, place(j)] += val[k * A + a] * written[j], place(j) = listed[j] % C, the write's place in its chunk.

`_Pairs` makes the pairs as index tensors BLOCK at a time, and to know how many blocks there are it asks the card for the
pairs' count (`_Pairs.blocks`, a `.tolist()`: the host waits for the card at every call, nine times a second-stage step),
with about thirty launches a call (21 November: N306, the read inside a chunk 8.9% of a second-stage task step, overlap and
its backward 7.7%; a review's T4, part B). Here nothing waits and nothing is kept for a pair:

  forward   one program a token, vectorised over all `A` keys (`BLOCK_A`) and `BLOCK_J` run entries at a time. Each block
            scatters `val * written` into its own C-element output row with relaxed L1-cached `tl.atomic_add` (avoiding an
            O(BLOCK_J * C) register comparison matrix), using a bitmask when C is a power of two.
  backward  one program a token, the same `(BLOCK_A, BLOCK_J)` tiling. The gradient of each code weight stays in registers
            and is written once; that of each write it shares a key with is added by relaxed `tl.atomic_add`.

Both are custom operators (torch.library.triton_op), so torch.compile traces them into a graph (`SLM.quick_thin_near`).
The same numbers as `_Pairs` to rounding (tests/test_near_speed.py: in 64 bits against the CPU's `_Pairs`)."""
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

BLOCK_J = 8  # entries of each key's run taken per step across all `A` keys (32 * 8 = 256 lanes for 4 warps at A = 32)


@triton.jit
def _forward(val, written, start, count, listed, out,
             C: tl.constexpr, A: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_J: tl.constexpr, POW2_C: tl.constexpr):
    k = tl.program_id(0)
    a = tl.arange(0, BLOCK_A)
    am = a < A
    e = k * A + a
    first = tl.load(start + e, mask=am, other=0)
    n = tl.load(count + e, mask=am, other=0)
    vq = tl.load(val + e, mask=am, other=0.0)
    max_n = tl.max(n, axis=0)
    row_base = k * C
    offs = tl.arange(0, BLOCK_J)
    for j0 in range(0, max_n, BLOCK_J):
        st = j0 + offs[None, :]
        m = (st < n[:, None]) & am[:, None]
        j = first[:, None] + st
        w = tl.load(written + j, mask=m, other=0.0)
        raw = tl.load(listed + j, mask=m, other=0)
        place = (raw & (C - 1)).to(tl.int32) if POW2_C else (raw % C).to(tl.int32)
        tl.atomic_add(out + row_base + place, vq[:, None] * w, mask=m, sem="relaxed")


@triton.jit
def _backward(grad, val, written, start, count, listed, d_val, d_written,
              C: tl.constexpr, A: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_J: tl.constexpr, POW2_C: tl.constexpr,
              NEED_VAL: tl.constexpr, NEED_WRITTEN: tl.constexpr):
    k = tl.program_id(0)
    a = tl.arange(0, BLOCK_A)
    am = a < A
    e = k * A + a
    first = tl.load(start + e, mask=am, other=0)
    n = tl.load(count + e, mask=am, other=0)
    vq = tl.load(val + e, mask=am, other=0.0)
    max_n = tl.max(n, axis=0)
    row_base = k * C
    offs = tl.arange(0, BLOCK_J)
    acc = tl.zeros([BLOCK_A, BLOCK_J], dtype=d_val.dtype.element_ty)
    for j0 in range(0, max_n, BLOCK_J):
        st = j0 + offs[None, :]
        m = (st < n[:, None]) & am[:, None]
        j = first[:, None] + st
        raw = tl.load(listed + j, mask=m, other=0)
        place = (raw & (C - 1)).to(tl.int32) if POW2_C else (raw % C).to(tl.int32)
        g = tl.load(grad + row_base + place, mask=m, other=0.0)
        if NEED_VAL:
            acc += g * tl.load(written + j, mask=m, other=0.0)
        if NEED_WRITTEN:
            tl.atomic_add(d_written + j, g * vq[:, None], mask=m, sem="relaxed")
    if NEED_VAL:
        tl.store(d_val + e, tl.sum(acc, axis=1), mask=am)


def _shape(C, A):
    C, A = int(C), int(A)
    block_a = max(1, triton.next_power_of_2(A))
    pow2_c = C > 0 and (C & (C - 1)) == 0
    warps = 4 if block_a * BLOCK_J >= 128 else 2
    return C, A, block_a, pow2_c, warps


@triton_op("slm::overlap", mutates_args=())
def _overlap(val: torch.Tensor, written: torch.Tensor, start: torch.Tensor, count: torch.Tensor, listed: torch.Tensor, C: int, A: int) -> torch.Tensor:
    C, A, block_a, pow2_c, warps = _shape(C, A)
    K = val.shape[0] // A
    out = val.new_zeros(K * C)
    if K:
        wrap_triton(_forward)[(K,)](val, written, start, count, listed, out,
                                    C=C, A=A, BLOCK_A=block_a, BLOCK_J=BLOCK_J, POW2_C=pow2_c, num_warps=warps)
    return out


@triton_op("slm::overlap_back", mutates_args=())
def _overlap_back(grad: torch.Tensor, val: torch.Tensor, written: torch.Tensor, start: torch.Tensor, count: torch.Tensor, listed: torch.Tensor,
                  C: int, A: int, need_val: bool, need_written: bool) -> tuple[torch.Tensor, torch.Tensor]:
    C, A, block_a, pow2_c, warps = _shape(C, A)
    K = val.shape[0] // A
    d_val = torch.empty_like(val) if need_val else val.new_empty(1)  # (one number where none is wanted: no empty pointer for Triton)
    d_written = torch.zeros_like(written) if need_written else written.new_empty(1)
    if K and (need_val or need_written):
        wrap_triton(_backward)[(K,)](grad, val, written, start, count, listed, d_val, d_written,
                                     C=C, A=A, BLOCK_A=block_a, BLOCK_J=BLOCK_J, POW2_C=pow2_c,
                                     NEED_VAL=need_val, NEED_WRITTEN=need_written, num_warps=warps)
    return d_val, d_written


def _keep(ctx, inputs, output):
    val, written, start, count, listed, C, A = inputs
    ctx.save_for_backward(val, written, start, count, listed)
    ctx.C, ctx.A = C, A


def _back(ctx, grad):
    val, written, start, count, listed = ctx.saved_tensors
    need_val, need_written = ctx.needs_input_grad[:2]
    d_val, d_written = _overlap_back(grad.contiguous(), val, written, start, count, listed, ctx.C, ctx.A, need_val, need_written)
    return d_val if need_val else None, d_written if need_written else None, None, None, None, None, None


_overlap.register_autograd(_back, setup_context=_keep)


def overlap(val, written, start, n, listed, C, A):
    """`_Pairs.apply(val, written, start, n, listed, C, A)` on the card (its arguments, its result (K * C,), its gradients
    for val and written). start and n are kept as 32-bit numbers (8 bytes a key of a token; a list holds fewer than 2**31
    entries)."""
    return _overlap(val.contiguous(), written.contiguous(), start.int(), n.int(), listed.contiguous(), C, A)


# ---- S-1: Chunk-tiled packed `((full * weigh[:, None]) @ err[:, None])[own, :, at]` (zero (N, H, C, C) alloc) ----

@triton.jit
def _near_apply_fwd_kernel(
    both_ptr, weigh_ptr, err_ptr, at_ptr, bounds_ptr, out_ptr,
    stride_bk, stride_bh, stride_wn, stride_wt, stride_en, stride_es, stride_ok, stride_oh,
    C: tl.constexpr, DV: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_BF16: tl.constexpr, CAUSAL: tl.constexpr,
):
    c = tl.program_id(0)
    tm = tl.program_id(1)
    h = tl.program_id(2)
    cs = tl.load(bounds_ptr + c)
    ce = tl.load(bounds_ptr + c + 1)
    m0 = cs + tm * BLOCK_M
    if m0 >= ce:
        return
    mi = m0 + tl.arange(0, BLOCK_M)
    mm = mi < ce
    ti = tl.load(at_ptr + mi, mask=mm, other=0)
    di = tl.arange(0, BLOCK_D)
    dm = di < DV
    s_lim = tl.max(ti, axis=0) if CAUSAL else C
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    b_base = both_ptr + mi[:, None] * stride_bk + h * stride_bh
    w_base = weigh_ptr + c * stride_wn + ti[:, None] * stride_wt
    e_base = err_ptr + c * stride_en
    for s0 in range(0, s_lim, BLOCK_S):
        si = s0 + tl.arange(0, BLOCK_S)
        sm = si < s_lim
        ms = mm[:, None] & sm[None, :]
        bv = tl.load(b_base + si[None, :], mask=ms, other=0.0)
        wv = tl.load(w_base + si[None, :], mask=ms, other=0.0)
        prod = bv * wv
        ev = tl.load(e_base + si[:, None] * stride_es + di[None, :], mask=sm[:, None] & dm[None, :], other=0.0)
        if USE_BF16:
            acc = tl.dot(prod.to(tl.bfloat16), ev.to(tl.bfloat16), acc)
        else:
            acc = tl.dot(prod, ev, acc, input_precision="ieee")
    tl.store(
        out_ptr + mi[:, None] * stride_ok + h * stride_oh + di[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mm[:, None] & dm[None, :],
    )


@triton.jit
def _near_apply_bwd_bw_kernel(
    go_ptr, both_ptr, weigh_ptr, err_ptr, at_ptr, bounds_ptr, dboth_ptr, dweigh_ptr,
    stride_gok, stride_goh, stride_bk, stride_bh, stride_wn, stride_wt, stride_en, stride_es,
    H: tl.constexpr, C: tl.constexpr, DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_BF16: tl.constexpr, CAUSAL: tl.constexpr, NEED_BOTH: tl.constexpr, NEED_WEIGH: tl.constexpr,
):
    c = tl.program_id(0)
    tm = tl.program_id(1)
    cs = tl.load(bounds_ptr + c)
    ce = tl.load(bounds_ptr + c + 1)
    m0 = cs + tm * BLOCK_M
    if m0 >= ce:
        return
    mi = m0 + tl.arange(0, BLOCK_M)
    mm = mi < ce
    ti = tl.load(at_ptr + mi, mask=mm, other=0)
    di = tl.arange(0, BLOCK_D)
    dm = di < DV
    s_lim = tl.max(ti, axis=0) if CAUSAL else C
    w_base = weigh_ptr + c * stride_wn + ti[:, None] * stride_wt
    dw_base = dweigh_ptr + c * stride_wn + ti[:, None] * stride_wt
    e_base = err_ptr + c * stride_en
    for s0 in range(0, s_lim, BLOCK_S):
        si = s0 + tl.arange(0, BLOCK_S)
        sm = si < s_lim
        ms = mm[:, None] & sm[None, :]
        ev = tl.load(e_base + si[:, None] * stride_es + di[None, :], mask=sm[:, None] & dm[None, :], other=0.0)
        wv = tl.load(w_base + si[None, :], mask=ms, other=0.0) if NEED_BOTH else tl.zeros((BLOCK_M, BLOCK_S), dtype=tl.float32)
        dw_acc = tl.zeros((BLOCK_M, BLOCK_S), dtype=tl.float32)
        for h in tl.static_range(H):
            go = tl.load(go_ptr + mi[:, None] * stride_gok + h * stride_goh + di[None, :],
                         mask=mm[:, None] & dm[None, :], other=0.0)
            if USE_BF16:
                dp = tl.dot(go.to(tl.bfloat16), tl.trans(ev.to(tl.bfloat16))).to(tl.bfloat16).to(tl.float32)
            else:
                dp = tl.dot(go, tl.trans(ev), input_precision="ieee")
            if NEED_BOTH:
                tl.store(dboth_ptr + mi[:, None] * stride_bk + h * stride_bh + si[None, :], dp * wv, mask=ms)
            if NEED_WEIGH:
                bv = tl.load(both_ptr + mi[:, None] * stride_bk + h * stride_bh + si[None, :], mask=ms, other=0.0)
                dw_acc += dp * bv
        if NEED_WEIGH:
            tl.store(dw_base + si[None, :], dw_acc, mask=ms)
    if NEED_BOTH and CAUSAL:
        s_tail0 = (s_lim // BLOCK_S) * BLOCK_S
        z = tl.zeros((BLOCK_M, BLOCK_S), dtype=tl.float32)
        for s0 in range(s_tail0, C, BLOCK_S):
            si = s0 + tl.arange(0, BLOCK_S)
            sm = (si >= s_lim) & (si < C)
            ms = mm[:, None] & sm[None, :]
            for h in tl.static_range(H):
                tl.store(dboth_ptr + mi[:, None] * stride_bk + h * stride_bh + si[None, :], z, mask=ms)


@triton.jit
def _near_apply_bwd_err_kernel(
    go_ptr, both_ptr, weigh_ptr, at_ptr, bounds_ptr, derr_ptr,
    stride_gok, stride_goh, stride_bk, stride_bh, stride_wn, stride_wt, stride_en, stride_es,
    H: tl.constexpr, C: tl.constexpr, DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_BF16: tl.constexpr, CAUSAL: tl.constexpr,
):
    c = tl.program_id(0)
    ts = tl.program_id(1)
    s0 = ts * BLOCK_S
    si = s0 + tl.arange(0, BLOCK_S)
    sm = si < C
    di = tl.arange(0, BLOCK_D)
    dm = di < DV
    cs = tl.load(bounds_ptr + c)
    ce = tl.load(bounds_ptr + c + 1)
    acc = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)
    w_c = weigh_ptr + c * stride_wn
    for m0 in range(cs, ce, BLOCK_M):
        mi = m0 + tl.arange(0, BLOCK_M)
        mm = mi < ce
        ti = tl.load(at_ptr + mi, mask=mm, other=0)
        if (not CAUSAL) or (tl.max(ti, axis=0) > s0):
            ms = mm[:, None] & sm[None, :]
            wv = tl.load(w_c + ti[:, None] * stride_wt + si[None, :], mask=ms, other=0.0)
            for h in tl.static_range(H):
                bv = tl.load(both_ptr + mi[:, None] * stride_bk + h * stride_bh + si[None, :], mask=ms, other=0.0)
                prod = bv * wv
                go = tl.load(go_ptr + mi[:, None] * stride_gok + h * stride_goh + di[None, :],
                             mask=mm[:, None] & dm[None, :], other=0.0)
                if USE_BF16:
                    acc = tl.dot(tl.trans(prod.to(tl.bfloat16)), go.to(tl.bfloat16), acc)
                else:
                    acc = tl.dot(tl.trans(prod), go, acc, input_precision="ieee")
    tl.store(
        derr_ptr + c * stride_en + si[:, None] * stride_es + di[None, :],
        acc.to(tl.bfloat16).to(tl.float32) if USE_BF16 else acc,
        mask=sm[:, None] & dm[None, :],
    )


def can_triton_near_apply(both: torch.Tensor, weigh: torch.Tensor, err: torch.Tensor) -> bool:
    if not (both.is_cuda and both.dtype == torch.float32 and weigh.dtype == torch.float32 and err.dtype == torch.float32):
        return False
    C, DV = weigh.shape[1], err.shape[2]
    H = both.shape[1]
    if not (1 <= H <= 8 and 16 <= C <= 1024 and 16 <= DV <= 256):
        return False
    if torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda") == torch.bfloat16
    return True


def _near_tile_cfg(C: int, DV: int):
    block_m = 32 if C >= 32 else 16
    block_s = 32 if C >= 32 else 16
    block_d = max(16, triton.next_power_of_2(DV))
    warps = 4 if block_d <= 128 else 8
    return block_m, block_s, block_d, warps


@torch.library.custom_op("slm::near_apply_fwd", mutates_args=())
def _near_apply_fwd_op(
    both: torch.Tensor, weigh: torch.Tensor, err: torch.Tensor, at: torch.Tensor, bounds: torch.Tensor,
    use_bf16: bool, causal: bool,
) -> torch.Tensor:
    K, H, C = both.shape
    N = weigh.shape[0]
    DV = err.shape[2]
    out_dt = torch.bfloat16 if use_bf16 else torch.float32
    out = torch.empty((K, H, DV), dtype=out_dt, device=both.device)
    if K == 0 or N == 0:
        return out
    bm, bs, bd, warps = _near_tile_cfg(C, DV)
    max_tm = triton.cdiv(C, bm)
    _near_apply_fwd_kernel[(N, max_tm, H)](
        both, weigh, err, at, bounds, out,
        both.stride(0), both.stride(1), weigh.stride(0), weigh.stride(1),
        err.stride(0), err.stride(1), out.stride(0), out.stride(1),
        C=C, DV=DV, BLOCK_M=bm, BLOCK_S=bs, BLOCK_D=bd,
        USE_BF16=use_bf16, CAUSAL=causal, num_warps=warps,
    )
    return out


@_near_apply_fwd_op.register_fake
def _(both, weigh, err, at, bounds, use_bf16, causal):
    out_dt = torch.bfloat16 if use_bf16 else torch.float32
    return both.new_empty((both.shape[0], both.shape[1], err.shape[2]), dtype=out_dt)


@torch.library.custom_op("slm::near_apply_bwd", mutates_args=())
def _near_apply_bwd_op(
    grad_out: torch.Tensor, both: torch.Tensor, weigh: torch.Tensor, err: torch.Tensor,
    at: torch.Tensor, bounds: torch.Tensor,
    use_bf16: bool, causal: bool, need_both: bool, need_weigh: bool, need_err: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K, H, C = both.shape
    N = weigh.shape[0]
    DV = err.shape[2]
    dboth = torch.empty_like(both) if need_both else both.new_empty(1)
    dweigh = torch.zeros_like(weigh) if need_weigh else weigh.new_empty(1)
    derr = (torch.empty_like(err) if K > 0 else torch.zeros_like(err)) if need_err else err.new_empty(1)
    if K == 0 or N == 0:
        return dboth, dweigh, derr
    go = grad_out.contiguous()
    bm, bs, bd, warps = _near_tile_cfg(C, DV)
    if need_both or need_weigh:
        max_tm = triton.cdiv(C, bm)
        _near_apply_bwd_bw_kernel[(N, max_tm)](
            go, both, weigh, err, at, bounds, dboth, dweigh,
            go.stride(0), go.stride(1), both.stride(0), both.stride(1),
            weigh.stride(0), weigh.stride(1), err.stride(0), err.stride(1),
            H=H, C=C, DV=DV, BLOCK_M=bm, BLOCK_S=bs, BLOCK_D=bd,
            USE_BF16=use_bf16, CAUSAL=causal, NEED_BOTH=need_both, NEED_WEIGH=need_weigh,
            num_warps=warps,
        )
    if need_err:
        _near_apply_bwd_err_kernel[(N, triton.cdiv(C, bs))](
            go, both, weigh, at, bounds, derr,
            go.stride(0), go.stride(1), both.stride(0), both.stride(1),
            weigh.stride(0), weigh.stride(1), err.stride(0), err.stride(1),
            H=H, C=C, DV=DV, BLOCK_M=bm, BLOCK_S=bs, BLOCK_D=bd,
            USE_BF16=use_bf16, CAUSAL=causal, num_warps=warps,
        )
    return dboth, dweigh, derr


@_near_apply_bwd_op.register_fake
def _(grad_out, both, weigh, err, at, bounds, use_bf16, causal, need_both, need_weigh, need_err):
    db = both.new_empty(both.shape) if need_both else both.new_empty(1)
    dw = weigh.new_empty(weigh.shape) if need_weigh else weigh.new_empty(1)
    de = err.new_empty(err.shape) if need_err else err.new_empty(1)
    return db, dw, de


def _near_apply_setup(ctx, inputs, output):
    both, weigh, err, at, bounds, use_bf16, causal = inputs
    ctx.save_for_backward(both, weigh, err, at, bounds)
    ctx.use_bf16 = use_bf16
    ctx.causal = causal


def _near_apply_bwd(ctx, grad_out):
    both, weigh, err, at, bounds = ctx.saved_tensors
    nb, nw, ne = ctx.needs_input_grad[:3]
    db, dw, de = _near_apply_bwd_op(grad_out, both, weigh, err, at, bounds, ctx.use_bf16, ctx.causal, nb, nw, ne)
    return db if nb else None, dw if nw else None, de if ne else None, None, None, None, None


_near_apply_fwd_op.register_autograd(_near_apply_bwd, setup_context=_near_apply_setup)


def near_apply_packed(both: torch.Tensor, weigh: torch.Tensor, err: torch.Tensor, own: torch.Tensor, at: torch.Tensor, causal: bool = True) -> torch.Tensor:
    """Packed chunk-tiled `((full * weigh[:, None]) @ err[:, None])[own, :, at]` for sorted unique `(own, at)`.

    both: (K, H, C) fp32, weigh: (N, C, C) fp32, err: (N, C, dv) fp32, own/at: (K,) -> (K, H, dv) (bf16 under bf16 autocast else fp32).
    """
    N = weigh.shape[0]
    own_i = own.to(torch.int32).contiguous()
    at_i = at.to(torch.int32).contiguous()
    bounds = torch.searchsorted(own_i, torch.arange(N + 1, dtype=torch.int32, device=both.device), side="left").to(torch.int32)
    use_bf16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    return _near_apply_fwd_op(both.contiguous(), weigh.contiguous(), err.contiguous(), at_i, bounds, use_bf16, causal)
