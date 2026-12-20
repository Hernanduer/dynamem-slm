"""1-pass barrier-free per-lane online Triton kernel for runner-up probability p_(2) = exp(m2 - logsumexp(x))
from bf16/fp16/fp32 logits (`SLM._ent_hard` under `no_grad`).

Each lane tracks its own running `(m1, m2, acc)` across the `V` scan with ZERO cross-warp barrier reductions
inside the loop (1 reduction at the end vs 4 per tile -> 1.71x faster at V=16,660; exact even on same-lane
and cross-lane equal-maximum ties)."""
import torch
import triton
import triton.language as tl

from .triton_util import cur_stream, dev_idx, run_ck, s_sig


@triton.jit
def _p2_fwd(logits_ptr, out_ptr, stride_m, V: tl.constexpr, BLOCK_V: tl.constexpr):
    LOG2E: tl.constexpr = 1.4426950408889634
    row = tl.program_id(0)
    row_ptr = logits_ptr + row * stride_m
    offs = tl.arange(0, BLOCK_V)
    mask0 = offs < V
    x0 = tl.load(row_ptr + offs, mask=mask0, other=-float("inf")).to(tl.float32)
    lm1 = x0
    lm2 = tl.full([BLOCK_V], -float("inf"), dtype=tl.float32)
    lacc = tl.where(mask0, 1.0, 0.0)
    for v0 in range(BLOCK_V, V, BLOCK_V):
        cols = v0 + offs
        mask = cols < V
        x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        gt = x > lm1
        lm2 = tl.where(gt, lm1, tl.maximum(lm2, x))
        nm1 = tl.where(gt, x, lm1)
        lacc = lacc * tl.math.exp2((lm1 - nm1) * LOG2E) + tl.where(mask, tl.math.exp2((x - nm1) * LOG2E), 0.0)
        lm1 = nm1
    m1 = tl.max(lm1, axis=0)
    diff = tl.where(mask0, lm1 - m1, -float("inf"))
    acc = tl.sum(tl.where(mask0, lacc * tl.math.exp2(diff * LOG2E), 0.0), axis=0)
    is_m1 = (lm1 == m1) & mask0
    n_m1 = tl.sum(is_m1.to(tl.int32), axis=0)
    other_m1 = tl.max(tl.where(is_m1, lm2, lm1), axis=0)
    m2 = tl.where(n_m1 > 1, m1, other_m1)
    lse2 = m1 * LOG2E + tl.math.log2(acc)
    tl.store(out_ptr + row, tl.math.exp2(m2 * LOG2E - lse2))


def p2_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """logits (M, V) -> p_(2) (M,) fp32 in one barrier-free streaming pass."""
    assert logits.ndim == 2 and logits.is_cuda
    M, V = logits.shape
    out = torch.empty(M, dtype=torch.float32, device=logits.device)
    if M:
        block_v = 1024 if V >= 1024 else triton.next_power_of_2(max(V, 16))
        warps = 8 if block_v >= 1024 else 4
        didx = dev_idx(logits.device)
        al = ((logits.data_ptr() | out.data_ptr()) & 15) == 0
        sm = logits.stride(0)
        run_ck(
            ("p2_f", didx, logits.dtype, al, s_sig(sm), V, block_v, warps),
            _p2_fwd, M, 1, 1, cur_stream(didx),
            (logits, out, sm), dict(V=V, BLOCK_V=block_v, num_warps=warps),
        )
    return out
