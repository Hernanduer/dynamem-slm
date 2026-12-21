"""Atomic-free Triton CSR backward kernel for D320 `SpellEncoder` `byte_emb` lookup.

Standard `nn.Embedding` backward over `(24576, 20)` -> `(257, 32)` serializes ~490k FP32
`atomicAdd`s onto 257 cache lines (with ~356k hitting `padding_idx=256` and ~15k hitting `'e'`).
Grouping valid `(n * M + m)` positions by byte value `b in 0..255` into a static CSR index built
once per vocabulary eliminates 100% of atomics while accumulating exact FP32 gradients.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _byte_emb_csr_bwd_kernel(
    grad_e_ptr, csr_offs_ptr, csr_idx_ptr, grad_w_ptr,
    C: tl.constexpr, BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    start = tl.load(csr_offs_ptr + b)
    end = tl.load(csr_offs_ptr + b + 1)
    c_offs = tl.arange(0, C)
    acc = tl.zeros((C,), dtype=tl.float32)
    p = start
    while p < end:
        offs = p + tl.arange(0, BLOCK_N)
        m = offs < end
        idx = tl.load(csr_idx_ptr + offs, mask=m, other=0).to(tl.int64)
        g = tl.load(grad_e_ptr + idx[:, None] * C + c_offs[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(g, axis=0)
        p += BLOCK_N
    tl.store(grad_w_ptr + b * C + c_offs, acc.to(grad_w_ptr.dtype.element_ty))


class _FastByteEmb(torch.autograd.Function):
    @staticmethod
    def forward(ctx, word_bytes, weight, csr_offs, csr_idx, out_dtype):
        ctx.save_for_backward(csr_offs, csr_idx)
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        out = F.embedding(word_bytes, weight, padding_idx=256)
        return out if out.dtype == out_dtype else out.to(out_dtype)

    @staticmethod
    def backward(ctx, grad_e):
        csr_offs, csr_idx = ctx.saved_tensors
        ge = grad_e.contiguous()
        gw = torch.zeros(ctx.w_shape, device=ge.device, dtype=ctx.w_dtype)
        C = ctx.w_shape[1]
        assert C > 0 and (C & (C - 1)) == 0, f"CHAR_DIM must be power of 2, got {C}"
        _byte_emb_csr_bwd_kernel[(256,)](ge, csr_offs, csr_idx, gw, C=C, BLOCK_N=256, num_warps=4)
        return None, gw, None, None, None


def fast_byte_emb(word_bytes, weight, csr_offs, csr_idx, out_dtype):
    """`(N, M)` byte lookup into `(257, C)` with atomic-free Triton CSR backward on CUDA."""
    return _FastByteEmb.apply(word_bytes, weight, csr_offs, csr_idx, out_dtype)
