"""1-pass online Triton kernel for runner-up probability p_(2) = exp(m2 - logsumexp(x)) from bf16/fp16/fp32 logits.

Avoids materializing a full fp32 (M, V) logits buffer in DRAM and fuses top-2 + logsumexp into one streaming
read of the (M, V) logits matrix (exact even on equal-maximum ties). Used by `SLM._ent_hard` under `no_grad`."""
import torch
import triton
import triton.language as tl


@triton.jit
def _p2_fwd(logits_ptr, out_ptr, stride_m, V: tl.constexpr, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    row_ptr = logits_ptr + row * stride_m
    m1 = -float("inf")
    m2 = -float("inf")
    acc = 0.0
    offs = tl.arange(0, BLOCK_V)
    for v0 in range(0, V, BLOCK_V):
        cols = v0 + offs
        mask = cols < V
        x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        t1 = tl.max(x, axis=0)
        idx1 = tl.argmax(x, axis=0)
        t2 = tl.max(tl.where(offs == idx1, -float("inf"), x), axis=0)
        new_m1 = tl.maximum(m1, t1)
        new_m2 = tl.where(t1 > m1, tl.maximum(m1, t2), tl.maximum(m2, t1))
        acc = acc * tl.exp(m1 - new_m1) + tl.sum(tl.where(mask, tl.exp(x - new_m1), 0.0), axis=0)
        m1 = new_m1
        m2 = new_m2
    lse = m1 + tl.log(acc)
    tl.store(out_ptr + row, tl.exp(m2 - lse))


def p2_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """logits (M, V) -> p_(2) (M,) fp32 in one streaming pass."""
    assert logits.ndim == 2 and logits.is_cuda
    M, V = logits.shape
    out = torch.empty(M, dtype=torch.float32, device=logits.device)
    if M:
        block_v = 1024 if V >= 1024 else triton.next_power_of_2(max(V, 16))
        _p2_fwd[(M,)](logits, out, logits.stride(0), V=V, BLOCK_V=block_v, num_warps=4)
    return out
