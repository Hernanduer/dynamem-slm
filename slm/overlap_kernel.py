"""`Overlay.overlap`'s pair sum on the card as two Triton kernels (slm/memory.py imports this at the first call on the card,
where Triton is there and `memory.TRITON` holds; elsewhere `_Pairs` is the sum, and the reference the tests hold this to).

What is summed (`_Pairs`): for each token k (K of them) and each of its `A` keys a, the entries j of its chunk's writes
that share the key, a run of the list of the writes by key (`Overlay.keyed`) starting at start[k * A + a], count[k * A + a]
long; out[k, place(j)] += val[k * A + a] * written[j], place(j) = listed[j] % C, the write's place in its chunk.

`_Pairs` makes the pairs as index tensors BLOCK at a time, and to know how many blocks there are it asks the card for the
pairs' count (`_Pairs.blocks`, a `.tolist()`: the host waits for the card at every call, nine times a second-stage step),
with about thirty launches a call (21 November: N306, the read inside a chunk 8.9% of a second-stage task step, overlap and
its backward 7.7%; a review's T4, part B). Here nothing waits and nothing is kept for a pair:

  forward   one program a token: its row of C sums in registers, its keys one after the other, each key's run BLOCK_J
            entries at a time. A key of a token shares a place with at most one entry of its run (a write's keys are all
            different), so each place gets one product a key, in the order of the token's keys: the order in which the
            CPU's index_add_ adds `_Pairs`' products (the card's adds them in no fixed order). Each row is written whole.
  backward  one program a token. The gradient of each of its code's weights, sum_j grad[k, place(j)] * written[j], in
            registers (BLOCK_J partial sums, then added up: another order than `_Pairs`'); that of each write it shares a
            key with, grad[k, place(j)] * val[k, a], added into the write's place by an atomic add (a write is shared by a
            few tokens of its chunk; `_Pairs` adds them with index_add_, atomic on the card too).

Both are custom operators (torch.library.triton_op), so torch.compile traces them into a graph (`SLM.quick_thin_near`).
The same numbers as `_Pairs` to rounding (tests/test_near_speed.py: in 64 bits against the CPU's `_Pairs`)."""
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

BLOCK_J = 16  # a key's run is taken this many entries at a time (2 to 6 entries a key once codes have spread; up to C)


@triton.jit
def _forward(val, written, start, count, listed, out, C, A, BLOCK_C: tl.constexpr, BLOCK_J: tl.constexpr):
    k = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    lanes = tl.arange(0, BLOCK_J)
    acc = tl.zeros([BLOCK_C], dtype=out.dtype.element_ty)
    for a in range(A):
        e = k * A + a
        first = tl.load(start + e)
        n = tl.load(count + e)
        vq = tl.load(val + e)
        for j0 in range(0, n, BLOCK_J):
            m = j0 + lanes < n
            j = first + j0 + lanes
            w = tl.load(written + j, mask=m, other=0.0)
            place = tl.load(listed + j, mask=m, other=0) % C
            hit = (place[:, None] == cols[None, :]) & m[:, None]
            acc += tl.sum(tl.where(hit, (vq * w)[:, None], 0.0), axis=0)  # (a place: one product of this key, or none)
    tl.store(out + k * C + cols, acc, mask=cols < C)


@triton.jit
def _backward(grad, val, written, start, count, listed, d_val, d_written, C, A,
              NEED_VAL: tl.constexpr, NEED_WRITTEN: tl.constexpr, BLOCK_J: tl.constexpr):
    k = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_J)
    for a in range(A):
        e = k * A + a
        first = tl.load(start + e)
        n = tl.load(count + e)
        vq = tl.load(val + e)
        acc = tl.zeros([BLOCK_J], dtype=d_val.dtype.element_ty)
        for j0 in range(0, n, BLOCK_J):
            m = j0 + lanes < n
            j = first + j0 + lanes
            place = tl.load(listed + j, mask=m, other=0) % C
            g = tl.load(grad + k * C + place, mask=m, other=0.0)
            if NEED_VAL:
                acc += g * tl.load(written + j, mask=m, other=0.0)
            if NEED_WRITTEN:
                tl.atomic_add(d_written + j, g * vq, mask=m, sem="relaxed")
        if NEED_VAL:
            tl.store(d_val + e, tl.sum(acc, axis=0))


def _cols(C):
    return max(16, triton.next_power_of_2(int(C)))  # (int: a size compiled as open is fixed here; C never changes)


@triton_op("slm::overlap", mutates_args=())
def _overlap(val: torch.Tensor, written: torch.Tensor, start: torch.Tensor, count: torch.Tensor, listed: torch.Tensor, C: int, A: int) -> torch.Tensor:
    K = val.shape[0] // A
    out = val.new_empty(K * C)
    if K:
        wrap_triton(_forward)[(K,)](val, written, start, count, listed, out, C, A, BLOCK_C=_cols(C), BLOCK_J=BLOCK_J)
    return out


@triton_op("slm::overlap_back", mutates_args=())
def _overlap_back(grad: torch.Tensor, val: torch.Tensor, written: torch.Tensor, start: torch.Tensor, count: torch.Tensor, listed: torch.Tensor,
                  C: int, A: int, need_val: bool, need_written: bool) -> tuple[torch.Tensor, torch.Tensor]:
    K = val.shape[0] // A
    d_val = torch.empty_like(val) if need_val else val.new_empty(1)  # (one number where none is wanted: no empty pointer for Triton)
    d_written = torch.zeros_like(written) if need_written else written.new_empty(1)
    if K and (need_val or need_written):
        wrap_triton(_backward)[(K,)](grad, val, written, start, count, listed, d_val, d_written, C, A,
                                     NEED_VAL=need_val, NEED_WRITTEN=need_written, BLOCK_J=BLOCK_J)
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
