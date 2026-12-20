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
