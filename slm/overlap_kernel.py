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
