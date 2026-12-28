"""What the model (`slm.model`) and its memory (`slm.memory`) are built of: the RMS norm, `wide` (the rule that a softmax or
a gate's loss is taken in at least 32 bits), the squared ReLU, the rotary phases (`rope`) and the transformer block
(`Block`: attention over its chunk and the chunk before, the MLP, and the same a token a call). Moved out of `slm.model`
on 20 November; every name is still importable from there."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

_STEP_KERNELS = None
_THIN_SDPA_KERNELS = None
_MLP_KERNELS = None
_MOE_KERNELS = None
_KV_PACK_KERNELS = None
CHUNK_MLP = True  # L2-tiled ReLU^2 MLP with backward h_pre recompute on wide dense CUDA bf16 passes (saves ~192 MiB/block)


def _step_kernels():
    global _STEP_KERNELS
    if _STEP_KERNELS is None:
        try:
            from . import step_kernel
        except ImportError:
            step_kernel = False
        _STEP_KERNELS = step_kernel
    return _STEP_KERNELS or None


def _thin_sdpa_kernels():
    global _THIN_SDPA_KERNELS
    if _THIN_SDPA_KERNELS is None:
        try:
            from . import thin_sdpa_kernel
        except ImportError:
            thin_sdpa_kernel = False
        _THIN_SDPA_KERNELS = thin_sdpa_kernel
    return _THIN_SDPA_KERNELS or None


def _mlp_kernels():
    global _MLP_KERNELS
    if _MLP_KERNELS is None:
        try:
            from . import mlp_kernel
        except ImportError:
            mlp_kernel = False
        _MLP_KERNELS = mlp_kernel
    return _MLP_KERNELS or None


def _moe_kernels():
    global _MOE_KERNELS
    if _MOE_KERNELS is None:
        try:
            from . import moe_kernel
        except ImportError:
            moe_kernel = False
        _MOE_KERNELS = moe_kernel
    return _MOE_KERNELS or None


def _kv_pack_kernels():
    global _KV_PACK_KERNELS
    if _KV_PACK_KERNELS is None:
        try:
            from . import kv_pack_kernel
        except ImportError:
            kv_pack_kernel = False
        _KV_PACK_KERNELS = kv_pack_kernel
    return _KV_PACK_KERNELS or None


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, x.shape[-1:], self.w, 1e-6)


def wide(t):
    """t in at least 32 bits: a softmax or a gate's loss is not taken in 16."""
    return t.to(torch.promote_types(t.dtype, torch.float32))


@torch.compiler.assume_constant_result
def _flash_on():
    """torch.backends.cuda.flash_sdp_enabled() (off under `sdpa_kernel` without FLASH_ATTENTION, or `enable_flash_sdp(False)`),
    which the compiler cannot trace: compiled code reads it when traced and keeps that value (`Block.forward`)."""
    return torch.backends.cuda.flash_sdp_enabled()


def relu2(x):
    """The squared ReLU (`Config.relu2`)."""
    return F.relu(x).square()


_ROPE = {}  # the training pass's rotary tables, by (length, head width, device)
_MASK_MODS = {}  # cached 2-chunk causal mask_mod function, by C (one object across all T -> 0 recompiles)
_BLOCK_MASKS = {}  # cached 2-chunk causal BlockMask 8-tensor tuples for dynamic flex_attention, by (T, C, device)


def _mask_mod_2chunk(C: int):
    fn = _MASK_MODS.get(C)
    if fn is None:
        def _mask_2chunk(b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & ((kv_idx // C) >= (q_idx // C) - 1)
        _MASK_MODS[C] = fn = _mask_2chunk
    return fn


def block_mask_2chunk(T: int, C: int, device):
    """Cached dynamic-shape `flex_attention` 8-tensor tuple for exact 2-chunk causal attention
    `(kv_idx <= q_idx) & (kv_idx // C >= q_idx // C - 1)`. Marks the `T // 128` dims dynamic so
    `torch.compile(dynamic=True)` compiles ONE graph across all `T in {2048, 4096, 8192}` with zero recompiles.
    Returns None when `T <= 2 * C` (pure causal FlashAttention-2 is exact and faster), `C < 128`, `C % 128 != 0`, or on CPU."""
    if not (torch.cuda.is_available() and str(device).startswith("cuda") and T > 2 * C and C >= 128 and C % 128 == 0):
        return None
    key = (int(T), int(C), str(device))
    bm = _BLOCK_MASKS.get(key)
    if bm is None:
        from torch.nn.attention.flex_attention import create_block_mask
        raw = create_block_mask(_mask_mod_2chunk(int(C)), B=None, H=None, Q_LEN=int(T), KV_LEN=int(T), device=device)
        bm = (
            raw.kv_num_blocks, raw.kv_indices, raw.full_kv_num_blocks, raw.full_kv_indices,
            raw.q_num_blocks, raw.q_indices, raw.full_q_num_blocks, raw.full_q_indices,
        )
        _BLOCK_MASKS[key] = bm
    for t in bm:
        torch._dynamo.maybe_mark_dynamic(t, 2)
        if t.ndim == 4:
            torch._dynamo.maybe_mark_dynamic(t, 3)
    return bm


_DOC_MASK_KERNEL = None


def _get_doc_mask_kernel():
    global _DOC_MASK_KERNEL
    if _DOC_MASK_KERNEL is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _doc_block_mask_kernel(
                doc_ptr,
                kv_num_ptr, kv_idx_ptr, fkv_num_ptr, fkv_idx_ptr,
                q_num_ptr, q_idx_ptr, fq_num_ptr, fq_idx_ptr,
                stride_db,
                NB: tl.constexpr, CB: tl.constexpr, BS: tl.constexpr, NB_PAD: tl.constexpr,
            ):
                b = tl.program_id(0)
                nb_offs = tl.arange(0, NB_PAD)
                nb_m = nb_offs < NB
                d_base = doc_ptr + b * stride_db
                d_lo = tl.load(d_base + nb_offs * BS, mask=nb_m, other=0)
                d_hi = tl.load(d_base + nb_offs * BS + (BS - 1), mask=nb_m, other=0)
                single = (d_lo == d_hi)

                qb = nb_offs[:, None]
                kb = nb_offs[None, :]
                valid_2d = nb_m[:, None] & nb_m[None, :]
                win = valid_2d & (kb <= qb) & ((kb // CB) >= (qb // CB) - 1)
                same_single = single[:, None] & single[None, :] & (d_lo[:, None] == d_lo[None, :])
                full_m = (kb < qb) & win & same_single
                overlap = (d_hi[None, :] >= d_lo[:, None]) & (d_lo[None, :] <= d_hi[:, None])
                part_m = win & overlap & (~full_m)

                row_base_num = b * NB
                row_base_idx = b * NB * NB

                p_i = part_m.to(tl.int32)
                p_cnt = tl.sum(p_i, axis=1)
                tl.store(kv_num_ptr + row_base_num + nb_offs, p_cnt, mask=nb_m)
                p_cs = tl.cumsum(p_i, axis=1)
                p_pos = tl.where(part_m, p_cs - 1, p_cnt[:, None] + (kb - p_cs))
                tl.store(kv_idx_ptr + row_base_idx + qb * NB + p_pos, kb.to(tl.int32), mask=valid_2d)

                f_i = full_m.to(tl.int32)
                f_cnt = tl.sum(f_i, axis=1)
                tl.store(fkv_num_ptr + row_base_num + nb_offs, f_cnt, mask=nb_m)
                f_cs = tl.cumsum(f_i, axis=1)
                f_pos = tl.where(full_m, f_cs - 1, f_cnt[:, None] + (kb - f_cs))
                tl.store(fkv_idx_ptr + row_base_idx + qb * NB + f_pos, kb.to(tl.int32), mask=valid_2d)

                part_t = tl.trans(part_m)
                qt_i = part_t.to(tl.int32)
                qt_cnt = tl.sum(qt_i, axis=1)
                tl.store(q_num_ptr + row_base_num + nb_offs, qt_cnt, mask=nb_m)
                qt_cs = tl.cumsum(qt_i, axis=1)
                qt_pos = tl.where(part_t, qt_cs - 1, qt_cnt[:, None] + (kb - qt_cs))
                tl.store(q_idx_ptr + row_base_idx + qb * NB + qt_pos, kb.to(tl.int32), mask=valid_2d)

                full_t = tl.trans(full_m)
                fqt_i = full_t.to(tl.int32)
                fqt_cnt = tl.sum(fqt_i, axis=1)
                tl.store(fq_num_ptr + row_base_num + nb_offs, fqt_cnt, mask=nb_m)
                fqt_cs = tl.cumsum(fqt_i, axis=1)
                fqt_pos = tl.where(full_t, fqt_cs - 1, fqt_cnt[:, None] + (kb - fqt_cs))
                tl.store(fq_idx_ptr + row_base_idx + qb * NB + fqt_pos, kb.to(tl.int32), mask=valid_2d)

            @triton.jit
            def _doc_block_mask_tiled_kernel(
                doc_ptr,
                kv_num_ptr, kv_idx_ptr, fkv_num_ptr, fkv_idx_ptr,
                q_num_ptr, q_idx_ptr, fq_num_ptr, fq_idx_ptr,
                stride_db,
                NB: tl.constexpr, CB: tl.constexpr, BS: tl.constexpr,
                NB_PAD: tl.constexpr, BLOCK_Q: tl.constexpr,
            ):
                b = tl.program_id(0)
                pid_q = tl.program_id(1)
                k_offs = tl.arange(0, NB_PAD)
                k_m = k_offs < NB
                q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
                q_m = q_offs < NB
                d_base = doc_ptr + b * stride_db
                d_lo_k = tl.load(d_base + k_offs * BS, mask=k_m, other=0)
                d_hi_k = tl.load(d_base + k_offs * BS + (BS - 1), mask=k_m, other=0)
                d_lo_q = tl.load(d_base + q_offs * BS, mask=q_m, other=0)
                d_hi_q = tl.load(d_base + q_offs * BS + (BS - 1), mask=q_m, other=0)
                single_k = (d_lo_k == d_hi_k)
                single_q = (d_lo_q == d_hi_q)

                qb = q_offs[:, None]
                kb = k_offs[None, :]
                valid_2d = q_m[:, None] & k_m[None, :]
                same_single = single_q[:, None] & single_k[None, :] & (d_lo_q[:, None] == d_lo_k[None, :])
                overlap = (d_hi_k[None, :] >= d_lo_q[:, None]) & (d_lo_k[None, :] <= d_hi_q[:, None])

                row_base_num = b * NB
                row_base_idx = b * NB * NB

                # Forward (query rows qb, key cols kb)
                win = valid_2d & (kb <= qb) & ((kb // CB) >= (qb // CB) - 1)
                full_m = (kb < qb) & win & same_single
                part_m = win & overlap & (~full_m)

                p_i = part_m.to(tl.int32)
                p_cnt = tl.sum(p_i, axis=1)
                tl.store(kv_num_ptr + row_base_num + q_offs, p_cnt, mask=q_m)
                p_cs = tl.cumsum(p_i, axis=1)
                p_pos = tl.where(part_m, p_cs - 1, p_cnt[:, None] + (kb - p_cs))
                tl.store(kv_idx_ptr + row_base_idx + qb * NB + p_pos, kb.to(tl.int32), mask=valid_2d)

                f_i = full_m.to(tl.int32)
                f_cnt = tl.sum(f_i, axis=1)
                tl.store(fkv_num_ptr + row_base_num + q_offs, f_cnt, mask=q_m)
                f_cs = tl.cumsum(f_i, axis=1)
                f_pos = tl.where(full_m, f_cs - 1, f_cnt[:, None] + (kb - f_cs))
                tl.store(fkv_idx_ptr + row_base_idx + qb * NB + f_pos, kb.to(tl.int32), mask=valid_2d)

                # Transpose (key rows kb_r = qb, query cols qb_c = kb; same_single & overlap are symmetric)
                win_t = valid_2d & (qb <= kb) & ((qb // CB) >= (kb // CB) - 1)
                full_t = (qb < kb) & win_t & same_single
                part_t = win_t & overlap & (~full_t)

                qt_i = part_t.to(tl.int32)
                qt_cnt = tl.sum(qt_i, axis=1)
                tl.store(q_num_ptr + row_base_num + q_offs, qt_cnt, mask=q_m)
                qt_cs = tl.cumsum(qt_i, axis=1)
                qt_pos = tl.where(part_t, qt_cs - 1, qt_cnt[:, None] + (kb - qt_cs))
                tl.store(q_idx_ptr + row_base_idx + qb * NB + qt_pos, kb.to(tl.int32), mask=valid_2d)

                fqt_i = full_t.to(tl.int32)
                fqt_cnt = tl.sum(fqt_i, axis=1)
                tl.store(fq_num_ptr + row_base_num + q_offs, fqt_cnt, mask=q_m)
                fqt_cs = tl.cumsum(fqt_i, axis=1)
                fqt_pos = tl.where(full_t, fqt_cs - 1, fqt_cnt[:, None] + (kb - fqt_cs))
                tl.store(fq_idx_ptr + row_base_idx + qb * NB + fqt_pos, kb.to(tl.int32), mask=valid_2d)

            _DOC_MASK_KERNEL = (triton, _doc_block_mask_kernel, _doc_block_mask_tiled_kernel)
        except Exception:
            _DOC_MASK_KERNEL = False
    return _DOC_MASK_KERNEL or None


def block_mask_2chunk_doc(doc_id: torch.Tensor, C: int):
    """Exact O(B * (T/128)^2) `flex_attention` 9-tuple `(bm..., doc_id)` for 2-chunk causal + document-boundary masking:
    `(kv_idx <= q_idx) & (kv_idx // C >= q_idx // C - 1) & (doc_id[b, q_idx] == doc_id[b, kv_idx])`.
    Assumes every token's `doc_id` is >= 0 and non-decreasing along T (padding tokens at the tail hold `last_doc + 1`,
    so every query attends at least to itself -> zero NaNs, and real tokens never attend to padding or other documents).
    On CPU or when `C < 128` / `T % 128 != 0`, returns `(None,)*8 + (doc_id,)` so `_sdpa_kv` runs exact eager doc masking."""
    B, T = doc_id.shape
    doc_i32 = doc_id.to(torch.int32).contiguous()
    if not (torch.cuda.is_available() and doc_i32.is_cuda and C >= 128 and C % 128 == 0 and T >= 128 and T % 128 == 0):
        return (None, None, None, None, None, None, None, None, doc_i32)
    BS = 128
    NB = T // BS
    cb = C // BS
    dk = _get_doc_mask_kernel() if (NB <= 256 and not torch.compiler.is_compiling()) else None
    if dk is not None:
        triton_mod, kern, kern_tiled = dk
        nb_pad = max(16, triton_mod.next_power_of_2(NB))
        dev = doc_i32.device
        kv_num = torch.empty((B, 1, NB), dtype=torch.int32, device=dev)
        kv_idx = torch.empty((B, 1, NB, NB), dtype=torch.int32, device=dev)
        fkv_num = torch.empty((B, 1, NB), dtype=torch.int32, device=dev)
        fkv_idx = torch.empty((B, 1, NB, NB), dtype=torch.int32, device=dev)
        q_num = torch.empty((B, 1, NB), dtype=torch.int32, device=dev)
        q_idx = torch.empty((B, 1, NB, NB), dtype=torch.int32, device=dev)
        fq_num = torch.empty((B, 1, NB), dtype=torch.int32, device=dev)
        fq_idx = torch.empty((B, 1, NB, NB), dtype=torch.int32, device=dev)
        if NB <= 64:
            kern[(B,)](
                doc_i32, kv_num, kv_idx, fkv_num, fkv_idx, q_num, q_idx, fq_num, fq_idx,
                doc_i32.stride(0), NB=NB, CB=cb, BS=BS, NB_PAD=nb_pad, num_warps=4,
            )
        else:
            block_q = 16
            kern_tiled[(B, triton_mod.cdiv(NB, block_q))](
                doc_i32, kv_num, kv_idx, fkv_num, fkv_idx, q_num, q_idx, fq_num, fq_idx,
                doc_i32.stride(0), NB=NB, CB=cb, BS=BS, NB_PAD=nb_pad, BLOCK_Q=block_q, num_warps=4,
            )
        bm = (kv_num, kv_idx, fkv_num, fkv_idx, q_num, q_idx, fq_num, fq_idx, doc_i32)
    else:
        d_blk = doc_i32.view(B, NB, BS)
        d_lo = d_blk.amin(dim=-1)  # (B, NB)
        d_hi = d_blk.amax(dim=-1)  # (B, NB)

        idx = torch.arange(NB, device=doc_i32.device)
        qb = idx[:, None]
        kb = idx[None, :]
        win = (kb <= qb) & ((kb // cb) >= (qb // cb) - 1)  # (NB, NB)

        same_single = (
            (d_lo[:, :, None] == d_hi[:, :, None])
            & (d_lo[:, None, :] == d_hi[:, None, :])
            & (d_lo[:, :, None] == d_lo[:, None, :])
        )
        full_m = (kb < qb)[None] & win[None] & same_single  # (B, NB, NB)
        overlap = (d_hi[:, None, :] >= d_lo[:, :, None]) & (d_lo[:, None, :] <= d_hi[:, :, None])
        partial_m = win[None] & overlap & ~full_m           # (B, NB, NB)

        def _pack(mask):
            num = mask.sum(dim=-1, dtype=torch.int32).unsqueeze(1).contiguous()
            order = mask.to(torch.int8).argsort(dim=-1, descending=True, stable=True).to(torch.int32).unsqueeze(1).contiguous()
            return num, order

        kv_num, kv_idx = _pack(partial_m)
        fkv_num, fkv_idx = _pack(full_m)
        q_num, q_idx = _pack(partial_m.transpose(1, 2))
        fq_num, fq_idx = _pack(full_m.transpose(1, 2))
        bm = (kv_num, kv_idx, fkv_num, fkv_idx, q_num, q_idx, fq_num, fq_idx, doc_i32)
    for t in bm[:8]:
        torch._dynamo.maybe_mark_dynamic(t, 0)
        torch._dynamo.maybe_mark_dynamic(t, 2)
        if t.ndim == 4:
            torch._dynamo.maybe_mark_dynamic(t, 3)
    torch._dynamo.maybe_mark_dynamic(doc_i32, 0)
    torch._dynamo.maybe_mark_dynamic(doc_i32, 1)
    return bm


_VARLEN_ATTN = None
_USE_VARLEN_DOC = True
_USE_VARLEN_2SLOT = True
_VARLEN_2CHUNK = {}  # cached non-doc 2-chunk causal varlen metadata by (B, T, C, device, use_2slot)


@torch.library.custom_op("slm::varlen_two_slot_gather", mutates_args=())
def _varlen_two_slot_gather_op(
    x: torch.Tensor, k_idx: torch.Tensor, own: torch.Tensor, repeated: torch.Tensor, other_safe: torch.Tensor,
) -> torch.Tensor:
    return x.index_select(0, k_idx)


@_varlen_two_slot_gather_op.register_fake
def _(x, k_idx, own, repeated, other_safe):
    return x.new_empty((k_idx.shape[0], *x.shape[1:]))


def _varlen_two_slot_setup(ctx, inputs, output):
    _, _, own, repeated, other_safe = inputs
    ctx.save_for_backward(own, repeated, other_safe)


def _varlen_two_slot_bwd(ctx, grad_out):
    own, repeated, other_safe = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return None, None, None, None, None
    g1 = grad_out.index_select(0, own)
    g2 = grad_out.index_select(0, other_safe)
    mask = repeated.view((-1,) + (1,) * (grad_out.ndim - 1))
    if grad_out.dtype in (torch.bfloat16, torch.float16):
        summed = (g1.float() + g2.float()).to(grad_out.dtype)
    else:
        summed = g1 + g2
    dx = torch.where(mask, summed, g1)
    return dx, None, None, None, None


_varlen_two_slot_gather_op.register_autograd(_varlen_two_slot_bwd, setup_context=_varlen_two_slot_setup)


def _varlen_two_slot_meta(starts: torch.Tensor, ends: torch.Tensor, same_prev: torch.Tensor, cu_k: torch.Tensor, total_tokens: int):
    """Compute atomic-free 2-slot inverse gather metadata `(own, repeated, other_safe)` for varlen 2-chunk KV."""
    dev = starts.device
    q_lens = ends - starts
    s = torch.repeat_interleave(torch.arange(starts.shape[0], dtype=torch.int64, device=dev), q_lens)
    pos = torch.arange(total_tokens, dtype=torch.int64, device=dev)
    offset = pos - starts[s]
    cu_next = cu_k[s + 1].to(torch.int64)
    own = cu_next - q_lens[s] + offset
    repeated = F.pad(same_prev, (0, 1))[s + 1]
    other_safe = torch.where(repeated, cu_next + offset, own)
    return own, repeated, other_safe


def _get_varlen_attn():
    """Return PyTorch native FlashAttention `varlen_attn` callable if available, else None."""
    global _VARLEN_ATTN
    if _VARLEN_ATTN is None:
        try:
            from torch.nn.attention.varlen import varlen_attn as _va
            _VARLEN_ATTN = _va
        except Exception:
            _VARLEN_ATTN = False
    return _VARLEN_ATTN or None


def varlen_mask_2chunk(B: int, T: int, C: int, device):
    """Cached exact 2-chunk causal metadata for native FlashAttention `varlen_attn` (non-doc batches).
    Returns `None` when `T <= 2 * C` (pure causal FlashAttention-2 is exact with zero gather),
    or a fresh-view 7-tensor `(cu_q, cu_k, k_idx, None, own, repeated, other_safe)` tuple when `T > 2 * C`
    on CUDA SM80+ (2-3x faster backward than Inductor `flex_attention_backward`), falling back to
    `block_mask_2chunk(T, C, device)` when `varlen_attn` is unavailable or disabled."""
    if T <= 2 * C:
        return None
    if not (_USE_VARLEN_DOC and _get_varlen_attn() is not None and torch.cuda.is_available()
            and str(device).startswith("cuda") and C > 0 and T % C == 0
            and torch.cuda.get_device_properties(device).major >= 8 and _flash_on()):
        return block_mask_2chunk(T, C, device)
    key = (int(B), int(T), int(C), str(device), bool(_USE_VARLEN_2SLOT))
    cached = _VARLEN_2CHUNK.get(key)
    if cached is None:
        with torch.inference_mode(False):
            n = T // C
            S = B * n
            starts = torch.arange(0, B * T, C, dtype=torch.int64, device=device)
            ends = starts + C
            cu_q = torch.arange(0, B * T + 1, C, dtype=torch.int32, device=device)
            same_prev = (torch.arange(S, dtype=torch.int64, device=device) % n) > 0
            k_lo = torch.where(same_prev, starts - C, starts)
            k_lens = ends - k_lo
            cu_k = F.pad(k_lens.cumsum(0, dtype=torch.int32), (1, 0))
            seg_id = torch.repeat_interleave(torch.arange(S, dtype=torch.int64, device=device), k_lens)
            k_idx = k_lo[seg_id] + (torch.arange(seg_id.shape[0], dtype=torch.int64, device=device) - cu_k[seg_id].to(torch.int64))
            if _USE_VARLEN_2SLOT:
                own, repeated, other_safe = _varlen_two_slot_meta(starts, ends, same_prev, cu_k, B * T)
                cached = (cu_q, cu_k, k_idx, None, own, repeated, other_safe)
            else:
                cached = (cu_q, cu_k, k_idx, None)
        _VARLEN_2CHUNK[key] = cached
    # Return fresh views so Dynamo dynamic-dim markings never taint cached tensors across callers
    out = tuple(None if t is None else t.view(t.shape) for t in cached)
    for t in out:
        if t is not None:
            torch._dynamo.maybe_mark_dynamic(t, 0)
    return out


def varlen_mask_2chunk_doc(doc_id: torch.Tensor, C: int):
    """Exact 2-chunk causal + document-boundary metadata for native FlashAttention `varlen_attn`.
    Returns a 4-tensor tuple `(cu_q, cu_k, k_idx, doc_i32)` on CUDA SM80+ (zero BlockMask overhead,
    works at any `T` including `T=32768`, 1-ULP bf16 exact parity with `block_mask_2chunk_doc`),
    falling back cleanly to `block_mask_2chunk_doc(doc_id, C)` when unavailable or disabled."""
    B, T = doc_id.shape
    if not (_USE_VARLEN_DOC and _get_varlen_attn() is not None and torch.cuda.is_available()
            and doc_id.is_cuda and C > 0 and T >= C and T % C == 0
            and torch.cuda.get_device_properties(doc_id.device).major >= 8 and _flash_on()):
        return block_mask_2chunk_doc(doc_id, C)
    n = T // C
    dev = doc_id.device
    doc_i32 = doc_id.to(torch.int32).contiguous()
    doc_c = doc_i32.view(B, n, C)
    is_start = torch.ones((B, n, C), dtype=torch.bool, device=dev)
    if C > 1:
        is_start[:, :, 1:] = doc_c[:, :, 1:] != doc_c[:, :, :-1]
    starts = is_start.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    S = starts.shape[0]
    total_t = torch.tensor([B * T], dtype=starts.dtype, device=dev)
    ends = torch.cat((starts[1:], total_t), dim=0)
    cu_q = torch.cat((starts, total_t), dim=0).to(torch.int32)
    doc_flat = doc_i32.reshape(-1)
    at_c0 = (starts % C) == 0
    not_row0 = ((starts // C) % n) > 0
    prev_pos = (starts - 1).clamp(min=0)
    same_prev = at_c0 & not_row0 & (doc_flat[starts] == doc_flat[prev_pos])
    prev_start = torch.cat((starts[:1], starts[:-1]), dim=0)
    k_lo = torch.where(same_prev, prev_start, starts)
    k_lens = ends - k_lo
    cu_k = F.pad(k_lens.cumsum(0, dtype=torch.int32), (1, 0))
    seg_id = torch.repeat_interleave(torch.arange(S, dtype=torch.int64, device=dev), k_lens)
    k_idx = k_lo[seg_id] + (torch.arange(seg_id.shape[0], dtype=torch.int64, device=dev) - cu_k[seg_id].to(torch.int64))
    torch._dynamo.maybe_mark_dynamic(cu_q, 0)
    torch._dynamo.maybe_mark_dynamic(cu_k, 0)
    torch._dynamo.maybe_mark_dynamic(k_idx, 0)
    torch._dynamo.maybe_mark_dynamic(doc_i32, 0)
    torch._dynamo.maybe_mark_dynamic(doc_i32, 1)
    if _USE_VARLEN_2SLOT:
        own, repeated, other_safe = _varlen_two_slot_meta(starts, ends, same_prev, cu_k, B * T)
        for td in (own, repeated, other_safe):
            torch._dynamo.maybe_mark_dynamic(td, 0)
        return (cu_q, cu_k, k_idx, doc_i32, own, repeated, other_safe)
    return (cu_q, cu_k, k_idx, doc_i32)


_GROWN = {}  # (head width, device) -> the phases of positions 0..N-1, N doubled as a conversation read as it comes grows (`rope`)


def rope(start, n, hd, device, grown=False):
    """Rotary phases for positions start..start+n-1, as (cos, sin) pairs (n, 1, 1, hd/2, 2).

    Angles are computed in float64 because positions keep growing over a long conversation.
    The table from position 0 (a whole conversation, in training) is kept on the device: building
    it on the CPU and copying it over every step makes the host wait for the GPU. A conversation
    read as it comes (grown=True: `SLM.step` a token a call, `SLM.prefill` a run of tokens) reads
    its positions from a table kept the same way, made again twice as long when a conversation
    outgrows it: the same numbers (each position's angle is its position times the frequency in
    float64 either way), without making and copying one a call (19 November, build/es1: a
    review's S2). Any start after 0 is taken from it too. Until 20 November a run of more than one
    token was not: from a later position its phases were made on the CPU and copied every call,
    and from position 0 each new length of prompt left a table in `_ROPE` (a review of that day,
    docs/reviews/2026-11-20-perf3-patches-review.md, part 1).
    """
    if grown or start:
        table = _GROWN.get((hd, str(device)))
        if table is None or start + n > len(table):
            size = 1024
            while size < start + n:
                size *= 2
            with torch.inference_mode(False):
                freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
                ang = torch.arange(0, size, dtype=torch.float64)[:, None] * freq
                table = _GROWN[(hd, str(device))] = torch.stack((ang.cos(), ang.sin()), -1).float().to(device)[:, None, None]
        out = table[start:start + n]
        return out.view(out.shape)
    key = (n, hd, str(device))
    if key not in _ROPE:
        with torch.inference_mode(False):
            freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
            ang = torch.arange(0, n, dtype=torch.float64)[:, None] * freq
            _ROPE[key] = torch.stack((ang.cos(), ang.sin()), -1).float().to(device)[:, None, None]
    out = _ROPE[key]
    return out.view(out.shape)


QK_TOP = 8.0  # `qk_norm`: the highest score two normed vectors start with


_QK_ROPE_COMPILED = None


def _qk_norm_rope_fn(q_raw, k_raw, gq, gk, cis_flat):
    """Fused QK-RMSNorm + RoPE on flat `(N, h, hd)`, `(N, g, hd)` tensors (zero Python int args -> single dynamic graph)."""
    hd = q_raw.shape[-1]
    cos, sin = cis_flat.unbind(-1)
    q = F.rms_norm(wide(q_raw), (hd,), eps=1e-6) * gq
    qa, qb = q.unflatten(-1, (-1, 2)).unbind(-1)
    q = torch.stack((qa * cos - qb * sin, qa * sin + qb * cos), -1).flatten(-2).to(q_raw.dtype)
    k = F.rms_norm(wide(k_raw), (hd,), eps=1e-6) * gk
    ka, kb = k.unflatten(-1, (-1, 2)).unbind(-1)
    k = torch.stack((ka * cos - kb * sin, ka * sin + kb * cos), -1).flatten(-2).to(k_raw.dtype)
    return q, k


def enable_fast_qk_rope():
    """Lazily compile the stateless `_qk_norm_rope_fn` elementwise leaf kernel (shared across all blocks)."""
    global _QK_ROPE_COMPILED
    if _QK_ROPE_COMPILED is None:
        _QK_ROPE_COMPILED = torch.compile(_qk_norm_rope_fn, fullgraph=True, dynamic=True)
    return _QK_ROPE_COMPILED


_MOE_LOAD_DISABLED = False


class MoEMLP(nn.Module):
    """Sparse ReLU^2 Mixture-of-Experts MLP (always-on shared expert + sigmoid top-k routed experts with
    DeepSeek-V3 / Gemini 4 Neon auxiliary-loss-free bias load balancing).
    - Large CUDA bf16/fp16 batches (`N > 64`): single-launch `torch._grouped_mm` (zero host sync, `fullgraph=True` safe).
    - Small batches / decode (`N <= 64`): zero-sync `einsum` gather (100% CUDA-Graph capturable).
    - CPU / fp32 fallback: exact expert loop with identical math."""

    def __init__(self, d, n_experts, top_k=2, expert_dim=512, shared_dim=512, act=relu2, center_logits=False, tied_from=None):
        super().__init__()
        self.n_experts = int(n_experts)
        assert self.n_experts >= top_k >= 1 and expert_dim > 0
        self.d = d
        self.top_k = int(top_k)
        self.expert_dim = int(expert_dim)
        self.shared_dim = int(shared_dim)
        self.act = act
        self.center_logits = bool(center_logits)

        self.router = nn.Linear(d, self.n_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.register_buffer("router_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.register_buffer("_moe_load", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_e_idx", torch.arange(self.n_experts, dtype=torch.int64), persistent=False)

        if tied_from is not None:
            assert isinstance(tied_from, MoEMLP), "tied_from must be an MoEMLP instance"
            assert (
                tied_from.d == d and tied_from.n_experts == self.n_experts and tied_from.top_k == self.top_k
                and tied_from.expert_dim == self.expert_dim and tied_from.shared_dim == self.shared_dim
                and tied_from.center_logits == self.center_logits
            ), "tied_from MoEMLP geometry must match"
            # Plain list avoids nn.Module registration so state_dict()/named_parameters() never duplicate expert weights.
            self._tied_src = [tied_from]
        else:
            self._tied_src = None
            if self.shared_dim > 0:
                self.sh_fc = nn.Linear(d, self.shared_dim, bias=False)
                self.sh_out = nn.Linear(self.shared_dim, d, bias=False)
            else:
                self.sh_fc = self.sh_out = None

            # Stored as (E, in, out) for zero-transpose `torch._grouped_mm` / Triton grouped GEMM
            self.w_fc = nn.Parameter(torch.empty(self.n_experts, d, self.expert_dim))
            self.w_out = nn.Parameter(torch.empty(self.n_experts, self.expert_dim, d))
            bound_fc = 1.0 / math.sqrt(d)
            bound_out = 1.0 / math.sqrt(self.expert_dim)
            nn.init.uniform_(self.w_fc, -bound_fc, bound_fc)
            nn.init.uniform_(self.w_out, -bound_out, bound_out)
            self._w_fc_cast = None
            self._w_out_cast = None
            self._w_cast_ver = None

    def _src(self) -> "MoEMLP":
        return self if self._tied_src is None else self._tied_src[0]

    def __getattr__(self, name: str):
        if name in ("w_fc", "w_out", "sh_fc", "sh_out", "_w_fc_cast", "_w_out_cast", "_w_cast_ver"):
            tied = self.__dict__.get("_tied_src")
            if tied is not None:
                return getattr(tied[0], name)
        return super().__getattr__(name)

    def sync_w_cast(self, dt: torch.dtype):
        """Refresh persistent low-precision weight shadow buffers once per optimizer step (zero FP32->BF16 casts
        across loop passes, checkpoint recomputes, and CUDA-Graph replays; FP32 grad accumulation preserved)."""
        if self._tied_src is not None:
            return self._tied_src[0].sync_w_cast(dt)
        if not self.w_fc.is_cuda or dt not in (torch.bfloat16, torch.float16) or self.w_fc.dtype == dt:
            self._w_fc_cast = self._w_out_cast = self._w_cast_ver = None
            return
        ver = (self.w_fc._version, self.w_fc.data_ptr(), self.w_out._version, self.w_out.data_ptr(), dt)
        if self._w_cast_ver == ver and self._w_fc_cast is not None and self._w_out_cast is not None:
            return
        with torch.no_grad():
            if (self._w_fc_cast is None or self._w_fc_cast.shape != self.w_fc.shape
                    or self._w_fc_cast.dtype != dt or self._w_fc_cast.device != self.w_fc.device):
                self._w_fc_cast = torch.empty_like(self.w_fc, dtype=dt)
                self._w_out_cast = torch.empty_like(self.w_out, dtype=dt)
            self._w_fc_cast.copy_(self.w_fc)
            self._w_out_cast.copy_(self.w_out)
        self._w_cast_ver = ver

    def _priv_weights(self):
        """Per-regime private tensors `(router.weight, router_bias, _moe_load)` for regime-agnostic `torch.compile`."""
        return (self.router.weight, self.router_bias, self._moe_load)

    def forward(self, xn, dw_shared=None, load_valid=None, rw=None):
        src = self._src()
        w_fc, w_out = src.w_fc, src.w_out
        sh_fc, sh_out = src.sh_fc, src.sh_out
        if rw is not None:
            router_w, router_bias, moe_load = rw
        else:
            router_w, router_bias, moe_load = None, self.router_bias, self._moe_load
        orig_shape = xn.shape
        d = orig_shape[-1]
        x2 = xn.reshape(-1, d)
        N = x2.shape[0]
        E, K = self.n_experts, self.top_k
        mm_dt = torch.get_autocast_dtype("cuda") if (x2.is_cuda and torch.is_autocast_enabled("cuda")) else x2.dtype
        lv_mask = None if load_valid is None else load_valid.reshape(-1).repeat_interleave(K).unsqueeze(1)

        mk_moe = _moe_kernels() if (x2.is_cuda and mm_dt in (torch.bfloat16, torch.float16) and self.act is relu2) else None
        can_mk = (
            mk_moe is not None
            and N > 0
            and w_fc.ndim == 3
            and d % 16 == 0
            and w_fc.shape[2] % 16 == 0
        )
        use_grouped = (
            x2.is_cuda
            and mm_dt in (torch.bfloat16, torch.float16)
            and (
                can_mk
                or (hasattr(torch, "_grouped_mm") and (torch.compiler.is_compiling() or dw_shared is not None or N > 64))
            )
        )
        if (use_grouped and mk_moe is not None and K == 2 and E <= 16
                and mk_moe.can_triton_moe_relu2(x2.to(mm_dt) if x2.dtype != mm_dt else x2, w_fc)):
            xm = x2 if x2.dtype == mm_dt else x2.to(mm_dt)
            logits = F.linear(x2, router_w) if router_w is not None else self.router(x2)
            y_sh = sh_out(self.act(sh_fc(x2))).to(mm_dt) if sh_fc is not None else None
            if not torch.compiler.is_compiling() and src._w_fc_cast is not None:
                if not torch.cuda.is_current_stream_capturing():
                    src.sync_w_cast(mm_dt)
            use_cast = (
                w_fc.dtype != mm_dt
                and src._w_fc_cast is not None
                and src._w_fc_cast.dtype == mm_dt
                and src._w_fc_cast.device == x2.device
            )
            if lv_mask is not None and self.training and not _MOE_LOAD_DISABLED:
                y, counts, top_idx_t = mk_moe.moe_routed_top2_relu2(
                    xm, logits, router_bias, y_sh, w_fc, w_out, E,
                    w_fc_cast=src._w_fc_cast if use_cast else None,
                    w_out_cast=src._w_out_cast if use_cast else None,
                    dw_shared=dw_shared,
                    return_idx=True,
                    center_logits=self.center_logits,
                )
                with torch.no_grad():
                    c_valid = ((top_idx_t.reshape(-1, 1) == self._e_idx) & lv_mask).sum(dim=0, dtype=torch.float32)
                    moe_load.add_(c_valid)
            else:
                y, counts = mk_moe.moe_routed_top2_relu2(
                    xm, logits, router_bias, y_sh, w_fc, w_out, E,
                    w_fc_cast=src._w_fc_cast if use_cast else None,
                    w_out_cast=src._w_out_cast if use_cast else None,
                    dw_shared=dw_shared,
                    center_logits=self.center_logits,
                )
                if self.training and not _MOE_LOAD_DISABLED:
                    with torch.no_grad():
                        moe_load.add_(counts.float())
            return y.view(orig_shape)

        logits_g = F.linear(x2, router_w) if router_w is not None else self.router(x2)
        lg = wide(logits_g)
        if self.center_logits:
            lg = lg - lg.mean(dim=-1, keepdim=True)
        scores = torch.sigmoid(lg)                                       # (N, E) fp32
        sel = scores + router_bias                                       # (N, E) biased selection only
        if K == 2 and E <= 16:
            i0 = sel.argmax(dim=-1, keepdim=True)
            i1 = sel.scatter(-1, i0, float("-inf")).argmax(dim=-1, keepdim=True)
            top_idx = torch.cat((i0, i1), dim=-1)                        # (N, 2) int64 (avoids multi-block radix topk)
        else:
            top_idx = sel.topk(K, dim=-1).indices                        # (N, K) int64
        top_w = scores.gather(-1, top_idx)                               # (N, K) unbiased gate weights
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(mm_dt)

        y = sh_out(self.act(sh_fc(x2))).to(mm_dt) if sh_fc is not None else x2.new_zeros((N, d), dtype=mm_dt)

        if use_grouped:
            xm = x2.to(mm_dt)
            if mk_moe is not None and mk_moe.can_triton_moe_relu2(xm, w_fc):
                if not torch.compiler.is_compiling() and src._w_fc_cast is not None:
                    if not torch.cuda.is_current_stream_capturing():
                        src.sync_w_cast(mm_dt)
                use_cast = (
                    w_fc.dtype != mm_dt
                    and src._w_fc_cast is not None
                    and src._w_fc_cast.dtype == mm_dt
                    and src._w_fc_cast.device == x2.device
                )
                y_r, counts = mk_moe.moe_routed_fwd_relu2(
                    xm, top_idx, top_w, w_fc, w_out, E,
                    w_fc_cast=src._w_fc_cast if use_cast else None,
                    w_out_cast=src._w_out_cast if use_cast else None,
                    dw_shared=dw_shared,
                )
                if self.training and not _MOE_LOAD_DISABLED:
                    with torch.no_grad():
                        if lv_mask is not None:
                            c_valid = ((top_idx.reshape(-1, 1) == self._e_idx) & lv_mask).sum(dim=0, dtype=torch.float32)
                            moe_load.add_(c_valid)
                        else:
                            moe_load.add_(counts.float())
                y = y + y_r
            else:
                flat_e = top_idx.reshape(-1)
                counts = (flat_e.unsqueeze(1) == self._e_idx).sum(dim=0, dtype=torch.int32)
                if self.training and not _MOE_LOAD_DISABLED:
                    with torch.no_grad():
                        if lv_mask is not None:
                            c_valid = ((flat_e.unsqueeze(1) == self._e_idx) & lv_mask).sum(dim=0, dtype=torch.float32)
                            moe_load.add_(c_valid)
                        else:
                            moe_load.add_(counts.float())
                order = flat_e.to(torch.uint8 if E <= 256 else torch.int32).argsort()
                inv_order = torch.empty_like(order)
                inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
                tok_idx = order // K
                offs = counts.cumsum(0).to(torch.int32)
                x_s = xm.index_select(0, tok_idx)
                h = self.act(torch._grouped_mm(x_s, w_fc.to(mm_dt), offs=offs, out_dtype=mm_dt)).to(mm_dt)
                y_s = torch._grouped_mm(h, w_out.to(mm_dt), offs=offs, out_dtype=mm_dt)
                y_r = y_s.index_select(0, inv_order).view(N, K, d)
                y = y + (y_r * top_w.unsqueeze(-1)).sum(dim=1)
        elif N <= 64 or (x2.is_cuda and N <= 256):
            if self.training and not _MOE_LOAD_DISABLED:
                with torch.no_grad():
                    m_load = (top_idx.reshape(-1, 1) == self._e_idx)
                    if lv_mask is not None:
                        m_load = m_load & lv_mask
                    counts = m_load.sum(dim=0, dtype=torch.float32)
                    moe_load.add_(counts)
            xm = x2.to(mm_dt)
            w1 = w_fc.to(mm_dt)[top_idx]                                 # (N, K, d, de)
            h = self.act(torch.einsum("nd,nkde->nke", xm, w1)).to(mm_dt)
            w2 = w_out.to(mm_dt)[top_idx]                                # (N, K, de, d)
            y_r = torch.einsum("nke,nked->nkd", h, w2)
            y = y + (y_r * top_w.unsqueeze(-1)).sum(dim=1)
        else:
            if self.training and not _MOE_LOAD_DISABLED:
                with torch.no_grad():
                    m_load = (top_idx.reshape(-1, 1) == self._e_idx)
                    if lv_mask is not None:
                        m_load = m_load & lv_mask
                    counts = m_load.sum(dim=0, dtype=torch.float32)
                    moe_load.add_(counts)
            xm = x2.to(mm_dt)
            w_fc_m = w_fc.to(mm_dt)
            w_out_m = w_out.to(mm_dt)
            if torch.compiler.is_compiling():
                z0 = top_w.new_zeros(())
                for e in range(E):
                    w_e = torch.where(top_idx == e, top_w, z0).sum(dim=-1, keepdim=True)
                    h_e = self.act(xm @ w_fc_m[e]).to(mm_dt)
                    y = y + (h_e @ w_out_m[e]) * w_e
            else:
                for e in range(E):
                    m_e = (top_idx == e)
                    tok_e, slot_e = m_e.nonzero(as_tuple=True)
                    if len(tok_e):
                        h_e = self.act(xm.index_select(0, tok_e) @ w_fc_m[e]).to(mm_dt)
                        y_e = (h_e @ w_out_m[e]) * top_w[tok_e, slot_e].unsqueeze(-1)
                        y = y.index_add(0, tok_e, y_e)
        return y.view(orig_shape)


class _ExpandMsgReverseOrder(torch.autograd.Function):
    """Expand `(N, d)` -> `(M, N, d)` with zero forward copy and exact reverse-block-order backward sum
    `((parts[M-1] + parts[M-2]) + ...) + parts[0]`, matching sequential per-block `all_deltas(msg)` autograd."""

    @staticmethod
    def forward(ctx, msg: torch.Tensor, m: int) -> torch.Tensor:
        return msg.unsqueeze(0).expand(m, -1, -1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        m = grad_out.shape[0]
        g = grad_out[m - 1]
        for i in range(m - 2, -1, -1):
            g = g + grad_out[i]
        return g, None


class SplitCondGates(nn.Module):
    """Inkling-style split low-rank cross-pass conditioning gates into Q, K, V, and MLP/MoE input.
    Applied only on loop passes r >= 1 from cross-pass state `sg_msg`.
    All up-projections are zero-initialized (exact 0.0 identity at init) and bias-free so
    stopped tokens with `sg_msg == 0` produce exact 0.0 deltas; outputs are smoothly soft-capped
    (`cap * tanh(y / cap)`) so post-norm MLP/MoE (`ReLU^2`) inputs stay bounded over long runs.
    Fuses all 4 down-projections into one `down` GEMM (`d -> 4*rank`) and packs up-projections into
    a single batched GEMM (`up` when `kv_dim == d` -> 2 GEMMs total per block, else `qkv_up` + `m_up`)."""

    def __init__(self, d: int, q_dim: int, kv_dim: int, rank: int, cap: float = 4.0):
        super().__init__()
        assert q_dim % kv_dim == 0, "q_dim must be a multiple of kv_dim"
        self.d = d
        self.rank = rank
        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.ratio = q_dim // kv_dim
        self.cap = float(cap)
        self.down = nn.Linear(d, 4 * rank, bias=False)
        if kv_dim == d:
            self.up = nn.Parameter(torch.zeros(self.ratio + 3, rank, d))
            self.qkv_up = None
            self.m_up = None
        else:
            self.up = None
            self.qkv_up = nn.Parameter(torch.zeros(self.ratio + 2, rank, kv_dim))
            self.m_up = nn.Linear(rank, d, bias=False)
            nn.init.zeros_(self.m_up.weight)

    @torch.compiler.assume_constant_result
    def _cap_consts(self) -> tuple[float, float]:
        return (self.cap, 1.0 / self.cap) if self.cap > 0.0 else (0.0, 0.0)

    def _cap(self, y: torch.Tensor) -> torch.Tensor:
        cap, inv = self._cap_consts()
        return y if cap <= 0.0 else (cap * torch.tanh(y * inv))

    def _priv_weights(self):
        return (self.down.weight, self.up, self.qkv_up, None if self.m_up is None else self.m_up.weight)

    def all_deltas(self, msg: torch.Tensor, rw=None) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Compute `(dqkv, dm)` together in 2 GEMMs (`kv_dim == d`) or 3 GEMMs (`kv_dim != d`)."""
        orig = msg.shape[:-1]
        r = self.rank
        if rw is not None:
            down_w, up_w, qkv_up_w, m_up_w = rw
        else:
            down_w, up_w, qkv_up_w, m_up_w = self.down.weight, self.up, self.qkv_up, (None if self.m_up is None else self.m_up.weight)
        h = F.silu(F.linear(msg.reshape(-1, self.d), down_w))
        if up_w is not None:
            if self.ratio == 1:
                hb = h.view(-1, 4, r).transpose(0, 1)
            else:
                hq, hk, hv, hm = h.split(r, dim=-1)
                hb = torch.stack((*((hq,) * self.ratio), hk, hv, hm), dim=0)
            out = self._cap(torch.bmm(hb, up_w.to(hb.dtype)))
            dqkv = out[:-1].transpose(0, 1).reshape(*orig, self.q_dim + 2 * self.kv_dim)
            dm = out[-1].reshape(*orig, self.d)
            return dqkv, dm
        if self.ratio == 1:
            hb = h.view(-1, 4, r)[:, :3].transpose(0, 1)
            hm = h[:, 3 * r:]
        else:
            hq, hk, hv, hm = h.split(r, dim=-1)
            hb = torch.stack((*((hq,) * self.ratio), hk, hv), dim=0)
        dqkv = self._cap(torch.bmm(hb, qkv_up_w.to(hb.dtype))).transpose(0, 1).reshape(*orig, self.q_dim + 2 * self.kv_dim)
        dm = self._cap(F.linear(hm, m_up_w)).reshape(*orig, self.d)
        return dqkv, dm

    @staticmethod
    def batch_all_deltas(sgs: list["SplitCondGates"], msg: torch.Tensor, rws=None) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Batch `all_deltas(msg)` across `M >= 2` homogeneous `SplitCondGates` sharing `msg`,
        collapsing `3*M` GEMMs into 3 BMMs (`kv_dim != d`) or `2*M` GEMMs into 2 BMMs (`kv_dim == d`)."""
        m = len(sgs)
        if m == 0:
            return []
        if m == 1:
            return [sgs[0].all_deltas(msg, rw=None if rws is None else rws[0])]
        s0 = sgs[0]
        orig = msg.shape[:-1]
        d, r, ratio, q_dim, kv_dim = s0.d, s0.rank, s0.ratio, s0.q_dim, s0.kv_dim
        x2 = msg.reshape(-1, d)
        N = x2.shape[0]
        x3 = _ExpandMsgReverseOrder.apply(x2, m)  # (M, N, d)
        w_down = torch.stack([rw[0].t() for rw in rws], dim=0) if rws is not None else torch.stack([sg.down.weight.t() for sg in sgs], dim=0)  # (M, d, 4*r)
        if w_down.dtype != x3.dtype and not torch.is_autocast_enabled(x3.device.type):
            w_down = w_down.to(x3.dtype)
        hu = F.silu(torch.bmm(x3, w_down))  # (M, N, 4*r)
        if s0.up is not None:
            if ratio == 1:
                hb = hu.view(m, N, 4, r).transpose(1, 2).reshape(m * 4, N, r)
            else:
                hq, hk, hv, hm = hu.split(r, dim=-1)
                hb = torch.stack((*((hq,) * ratio), hk, hv, hm), dim=1).reshape(m * (ratio + 3), N, r)
            w_up = (torch.cat([rw[1] for rw in rws], dim=0) if rws is not None else torch.cat([sg.up for sg in sgs], dim=0)).to(hb.dtype)
            out = s0._cap(torch.bmm(hb, w_up)).view(m, ratio + 3, N, d)
            return [
                (out[i, :-1].transpose(0, 1).reshape(*orig, q_dim + 2 * kv_dim), out[i, -1].reshape(*orig, d))
                for i in range(m)
            ]
        if ratio == 1:
            hb_qkv = hu.view(m, N, 4, r)[:, :, :3].transpose(1, 2).reshape(m * 3, N, r)
            hm = hu[:, :, 3 * r:]
        else:
            hq, hk, hv, hm = hu.split(r, dim=-1)
            hb_qkv = torch.stack((*((hq,) * ratio), hk, hv), dim=1).reshape(m * (ratio + 2), N, r)
        w_qkv = (torch.cat([rw[2] for rw in rws], dim=0) if rws is not None else torch.cat([sg.qkv_up for sg in sgs], dim=0)).to(hb_qkv.dtype)
        qkv_out = s0._cap(torch.bmm(hb_qkv, w_qkv)).view(m, ratio + 2, N, kv_dim)
        w_m = torch.stack([rw[3].t() for rw in rws], dim=0) if rws is not None else torch.stack([sg.m_up.weight.t() for sg in sgs], dim=0)
        if w_m.dtype != hm.dtype and not torch.is_autocast_enabled(hm.device.type):
            w_m = w_m.to(hm.dtype)
        m_out = s0._cap(torch.bmm(hm, w_m))
        return [
            (qkv_out[i].transpose(0, 1).reshape(*orig, q_dim + 2 * kv_dim), m_out[i].reshape(*orig, d))
            for i in range(m)
        ]

    def qkv_delta(self, msg: torch.Tensor, rw=None) -> torch.Tensor:
        orig = msg.shape[:-1]
        r = self.rank
        if rw is not None:
            down_w, up_w, qkv_up_w, _ = rw
        else:
            down_w, up_w, qkv_up_w = self.down.weight, self.up, self.qkv_up
        h = F.silu(F.linear(msg.reshape(-1, self.d), down_w[:3 * r]))
        if self.ratio == 1:
            hb = h.view(-1, 3, r).transpose(0, 1)
        else:
            hq, hk, hv = h.split(r, dim=-1)
            hb = torch.stack((*((hq,) * self.ratio), hk, hv), dim=0)
        w = up_w[:-1] if up_w is not None else qkv_up_w
        return self._cap(torch.bmm(hb, w.to(hb.dtype))).transpose(0, 1).reshape(*orig, self.q_dim + 2 * self.kv_dim)

    def q_kv_delta(self, msg: torch.Tensor, rw=None) -> tuple[torch.Tensor, torch.Tensor]:
        dqkv = self.qkv_delta(msg, rw=rw)
        return dqkv[..., :self.q_dim], dqkv[..., self.q_dim:]

    def kv_delta(self, msg: torch.Tensor, rw=None) -> torch.Tensor:
        orig = msg.shape[:-1]
        r = self.rank
        if rw is not None:
            down_w, up_w, qkv_up_w, _ = rw
        else:
            down_w, up_w, qkv_up_w = self.down.weight, self.up, self.qkv_up
        h = F.silu(F.linear(msg.reshape(-1, self.d), down_w[r:3 * r]))
        hb = h.view(-1, 2, r).transpose(0, 1)
        w = up_w[self.ratio:self.ratio + 2] if up_w is not None else qkv_up_w[self.ratio:]
        return self._cap(torch.bmm(hb, w.to(hb.dtype))).transpose(0, 1).reshape(*orig, 2 * self.kv_dim)

    def mlp_delta(self, msg: torch.Tensor, rw=None) -> torch.Tensor:
        orig = msg.shape[:-1]
        r = self.rank
        if rw is not None:
            down_w, up_w, _, m_up_w = rw
        else:
            down_w, up_w, m_up_w = self.down.weight, self.up, (None if self.m_up is None else self.m_up.weight)
        hm = F.silu(F.linear(msg.reshape(-1, self.d), down_w[3 * r:]))
        if up_w is not None:
            return self._cap(hm @ up_w[-1].to(hm.dtype)).reshape(*orig, self.d)
        return self._cap(F.linear(hm, m_up_w)).reshape(*orig, self.d)


def _rw_diff_tensors(rw_i):
    """Extract flat tuple of differentiable private weight tensors from one block's `_priv_weights()` tuple
    (omits non-diff buffers `router_bias`/`_moe_load` so activation checkpointing never double-counts `_moe_load`)."""
    n1_w, n2_w, qkv_w, proj_w, gq, gk, v_lam, ag_w, ag_b, sg_rw, moe_rw = rw_i
    ts = [n1_w, n2_w, qkv_w, proj_w]
    for x in (gq, gk, v_lam, ag_w, ag_b):
        if x is not None:
            ts.append(x)
    if sg_rw is not None:
        for x in sg_rw:
            if x is not None:
                ts.append(x)
    if moe_rw is not None:
        ts.append(moe_rw[0])
    return tuple(ts)


def _rw_rebuild(rw_template, flat, offset=0):
    """Reconstruct one block's `rw_i` tuple from checkpoint tensor args `flat[offset:]` plus non-diff buffers
    (`router_bias`, `_moe_load`) from `rw_template`. Returns `(rw_i, new_offset)`."""
    n1_w, n2_w, qkv_w, proj_w, gq, gk, v_lam, ag_w, ag_b, sg_rw, moe_rw = rw_template
    p = offset
    n1_w, n2_w, qkv_w, proj_w = flat[p], flat[p + 1], flat[p + 2], flat[p + 3]
    p += 4
    if gq is not None:
        gq = flat[p]; p += 1
    if gk is not None:
        gk = flat[p]; p += 1
    if v_lam is not None:
        v_lam = flat[p]; p += 1
    if ag_w is not None:
        ag_w = flat[p]; p += 1
    if ag_b is not None:
        ag_b = flat[p]; p += 1
    if sg_rw is not None:
        sg_list = []
        for x in sg_rw:
            if x is not None:
                sg_list.append(flat[p]); p += 1
            else:
                sg_list.append(None)
        sg_rw = tuple(sg_list)
    if moe_rw is not None:
        moe_rw = (flat[p], moe_rw[1], moe_rw[2]); p += 1
    return (n1_w, n2_w, qkv_w, proj_w, gq, gk, v_lam, ag_w, ag_b, sg_rw, moe_rw), p


class Block(nn.Module):
    _fast_qk_rope = False
    def __init__(self, c, group="pre", v_res=False, use_moe=False, split_gates=0, tied_moe_from=None):  # group: "pre", "loop" or "coda" (each with a size of its own: `Config.loop_mlp`, ...)
        super().__init__()
        self.h, self.hd = (c.coda_n_head if group == "coda" else 0) or c.n_head, c.hd  # heads need not add up to d: attention has its own width
        # Grouped keys and values (`kv_heads`): g heads of them serve h query heads, query head i reading head i // (h / g).
        # A token then carries g keys and values, not h: less to project, to copy and to keep in the window at inference.
        self.g = (c.coda_kv_heads if group == "coda" else 0) or c.kv_heads or self.h
        assert self.h % self.g == 0, "the query heads must divide evenly among the heads of keys and values"
        self.n1, self.n2 = RMSNorm(c.d), RMSNorm(c.d)
        self.qkv = nn.Linear(c.d, (self.h + 2 * self.g) * self.hd, bias=False)  # queries, then keys, then values
        self.proj = nn.Linear(self.h * self.hd, c.d, bias=False)
        self.act = relu2 if c.relu2 else F.gelu  # the MLP's activation (`Config.relu2`)
        if use_moe:
            self._tied_ffn_src = None
            self.fc = self.out = None
            self.moe = MoEMLP(
                c.d, c.moe_experts, c.moe_top_k, c.moe_dim, c.moe_shared,
                act=self.act, center_logits=bool(getattr(c, "moe_center_logits", False)),
                tied_from=None if tied_moe_from is None else tied_moe_from.moe,
            )
        elif tied_moe_from is not None:
            assert tied_moe_from.fc is not None and tied_moe_from.out is not None, "tied_moe_from must have dense fc/out"
            # Plain list avoids nn.Module registration so state_dict()/named_parameters() never duplicate dense FFN weights.
            self._tied_ffn_src = [tied_moe_from]
            self.moe = None
        else:
            self._tied_ffn_src = None
            mlp = (c.loop_mlp if group == "loop" else c.coda_mlp if group == "coda" else 0) or c.mlp
            self.fc = nn.Linear(c.d, mlp, bias=False)
            self.out = nn.Linear(mlp, c.d, bias=False)
            self.moe = None
        self.sg = SplitCondGates(c.d, self.h * self.hd, self.g * self.hd, split_gates) if split_gates else None
        self.sg_pre_norm = bool(getattr(c, "sg_pre_norm", False))
        self.agate = nn.Linear(c.d, self.h, bias=True) if getattr(c, "attn_gate", False) else None
        self._qkva_cache = None
        self.v_lam = nn.Parameter(torch.zeros(self.g)) if v_res else None
        self.canon = nn.Parameter(torch.zeros(c.d, 1, 4)) if (group == "pre" and getattr(c, "pre_canon", False)) else None
        self.qk = c.qk_norm
        if self.qk:  # `qk_norm`: a gain for each unit of a query head and of a key head. Two normed vectors score at most
            # gq * gk * sqrt(hd) under the kernel's division by sqrt(hd): QK_TOP to begin with
            gain = math.sqrt(QK_TOP / math.sqrt(self.hd))
            self.gq, self.gk = nn.Parameter(torch.full((self.hd,), gain)), nn.Parameter(torch.full((self.hd,), gain))

    def _ffn_src(self) -> "Block":
        return self if self._tied_ffn_src is None else self._tied_ffn_src[0]

    def __getattr__(self, name: str):
        if name in ("fc", "out"):
            tied = self.__dict__.get("_tied_ffn_src")
            if tied is not None:
                return getattr(tied[0], name)
        return super().__getattr__(name)

    def _priv_weights(self):
        """Per-regime private weight/buffer tuple for regime-agnostic `torch.compile`."""
        return (
            self.n1.w,
            self.n2.w,
            self.qkv.weight,
            self.proj.weight,
            self.gq if self.qk else None,
            self.gk if self.qk else None,
            self.v_lam,
            None if self.agate is None else self.agate.weight,
            None if self.agate is None else self.agate.bias,
            None if self.sg is None else self.sg._priv_weights(),
            None if self.moe is None else self.moe._priv_weights(),
        )

    def _rw_unpack(self, rw):
        if rw is not None:
            return rw
        return (
            self.n1.w,
            self.n2.w,
            self.qkv.weight,
            self.proj.weight,
            self.gq if self.qk else None,
            self.gk if self.qk else None,
            self.v_lam,
            None if self.agate is None else self.agate.weight,
            None if self.agate is None else self.agate.bias,
            None,
            None,
        )

    def _val_w(self, v, v0, v_lam):
        """ResFormer value residual on grouped values v (B, g, n, hd): v + v_lam * (v0 - v)."""
        if v0 is None or v_lam is None:
            return v
        return v + v_lam.view(1, self.g, 1, 1).to(v.dtype) * (v0.to(v.dtype) - v)

    def _val(self, v, v0):
        """ResFormer value residual on grouped values v (B, g, n, hd): v + v_lam * (v0 - v)."""
        return self._val_w(v, v0, self.v_lam)

    def _mix_v(self, kv, v0):
        """ResFormer value residual on packed kv (B, g, n, 2*hd) (kept for external callers)."""
        if v0 is None or self.v_lam is None:
            return kv
        k, v = kv.chunk(2, -1)
        return torch.cat((k, self._val(v, v0)), -1)

    def _apply_canon(self, x, buf=None, doc_id=None):
        """Allen-Zhu Canon-A width-4 causal depthwise conv residual (Prelude only): x + dwconv(x).
        Exact 0.0 no-op at init. Pure shifted pointwise sum (zero transpose, dynamic-T Inductor safe).
        With `buf` (B, 3, d) for step()/prefill(), returns (x_out, next_buf).
        With `doc_id` (B, T), masks taps across document boundaries so unrelated packed docs never bleed."""
        if self.canon is None:
            return (x, None) if buf is not None else x
        w = self.canon[:, 0, :].to(x.dtype)
        if buf is None:
            p = F.pad(x, (0, 0, 3, 0))
            if doc_id is None:
                dx = p[:, 3:] * w[:, 3] + p[:, 2:-1] * w[:, 2] + p[:, 1:-2] * w[:, 1] + p[:, :-3] * w[:, 0]
            else:
                dp = F.pad(doc_id, (3, 0), value=-1)
                m1 = (dp[:, 2:-1] == doc_id).to(x.dtype).unsqueeze(-1)
                m2 = (dp[:, 1:-2] == doc_id).to(x.dtype).unsqueeze(-1)
                m3 = (dp[:, :-3] == doc_id).to(x.dtype).unsqueeze(-1)
                dx = p[:, 3:] * w[:, 3] + (p[:, 2:-1] * m1) * w[:, 2] + (p[:, 1:-2] * m2) * w[:, 1] + (p[:, :-3] * m3) * w[:, 0]
            return x + dx
        cat = torch.cat((buf.to(x.dtype), x), dim=1)
        dx = cat[:, 3:] * w[:, 3] + cat[:, 2:-1] * w[:, 2] + cat[:, 1:-2] * w[:, 1] + cat[:, :-3] * w[:, 0]
        return x + dx, cat[:, -3:].to(buf.dtype)

    def keys(self, x, cis, v0=None, sg_msg=None, sg_qkv=None, rw=None):
        """-> queries (B, h, n, hd) and the tokens' keys|values (B, g, n, 2*hd)."""
        (B, n, d), h, g = x.shape, self.h, self.g
        n1_w, _, qkv_w, _, gq, gk, v_lam, _, _, sg_rw, _ = self._rw_unpack(rw)
        qkv_raw = F.linear(F.rms_norm(x, x.shape[-1:], n1_w, 1e-6), qkv_w)
        if sg_qkv is not None:
            qkv_raw = qkv_raw + sg_qkv.to(qkv_raw.dtype)
        elif self.sg is not None and sg_msg is not None:
            qkv_raw = qkv_raw + self.sg.qkv_delta(sg_msg, rw=sg_rw).to(qkv_raw.dtype)
        qkv = qkv_raw.view(B, n, 1, h + 2 * g, self.hd)
        qk = wide(qkv[..., :h + g, :])
        if self.qk:  # `qk_norm`: every head's query and key at unit size times its gains, so that a score is a matter of direction
            # (one norm over every head, each by its own units, and the gains laid out a head each: until 19 November two norms
            # and a copy to join them; build/es1, a review's T8)
            qk = F.rms_norm(qk, (self.hd,), eps=1e-6) * torch.cat((gq.expand(h, -1), gk.expand(g, -1)))
        a, b = qk.unflatten(-1, (-1, 2)).unbind(-1)  # each pair of units is turned by its position's angle,
        cos, sin = cis.unbind(-1)                                            # q and k together; in 32 bits even when the rest is in 16
        qk = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        k = qk[:, :, h:].transpose(1, 2)
        v = self._val_w(qkv[:, :, 0, h + g:].transpose(1, 2), v0, v_lam)
        return qk[:, :, :h].transpose(1, 2), torch.cat((k, v), -1)

    def kv_precompute_base(self, x_base, passes=None):
        """Precompute RMSNorm-weighted linear KV projection of frozen `x_base` ONCE across passes.
        When `passes (D, d)` is supplied, also precomputes `kv_lifts (D, 2*g*hd)` and `inv_rms_all (D, B, T)`
        via ONE small GEMM (`wide(x_base) @ wide(passes).T`) instead of repeating FP32 `x` casts & dots on every pass."""
        w_n1 = self.n1.w.to(x_base.dtype)
        W_kv = self.qkv.weight[self.h * self.hd:]
        kv_lin = F.linear(x_base * w_n1, W_kv)
        xf = wide(x_base)
        x_sq = (xf * xf).mean(dim=-1)
        if passes is None:
            return kv_lin, x_sq
        pf = wide(passes)
        p_sq = (pf * pf).mean(dim=-1)
        dot_all = torch.matmul(xf, pf.T) * (1.0 / x_base.shape[-1])  # (B, T, D)
        inv_rms_all = torch.rsqrt((x_sq.unsqueeze(-1) + 2.0 * dot_all + p_sq).clamp(min=0.0) + 1e-6).permute(2, 0, 1).contiguous()
        kv_lifts = F.linear(passes.to(x_base.dtype) * w_n1, W_kv)
        return kv_lin, x_sq, kv_lifts, inv_rms_all

    def kv_passes_factored(self, base_x, lifts, cis, v0=None):
        """Exact factored `kv((base_x[:, None] + lifts[None, :, None]).flatten(0, 1), cis_u, v0_r).unflatten(0, (B, S))`
        for decode `prefill` and post-halt KV fills: `base_x (B, L, d)`, `lifts (S, d)` -> `(B, S, g, L, 2*hd)`.
        Projects `base_x` ONCE (`B*L` rows instead of `S*B*L` rows — 7x fewer matmul rows on D=8)."""
        (B, L, d), S = base_x.shape, lifts.shape[0]
        h, g, hd = self.h, self.g, self.hd
        W_kv = self.qkv.weight[h * hd:]
        w_n1 = self.n1.w.to(base_x.dtype)
        kv_x = F.linear(base_x * w_n1, W_kv)                         # (B, L, 2*g*hd) — projected ONCE
        kv_l = F.linear(lifts.to(base_x.dtype) * w_n1, W_kv)         # (S, 2*g*hd) — S tiny rows
        xf, lf = wide(base_x), wide(lifts)
        x_sq = (xf * xf).mean(dim=-1)                                # (B, L)
        l_sq = (lf * lf).mean(dim=-1)                                # (S,)
        dot = torch.matmul(xf, lf.T).permute(0, 2, 1) * (1.0 / d)    # (B, S, L)
        inv_rms = torch.rsqrt((x_sq[:, None, :] + 2.0 * dot + l_sq[None, :, None]).clamp(min=0.0) + 1e-6)
        kv_in = (kv_x[:, None, :, :] + kv_l[None, :, None, :]) * inv_rms.unsqueeze(-1).to(kv_x.dtype)  # (B, S, L, 2*g*hd)
        if L == 1 and not torch.is_grad_enabled() and base_x.is_cuda:
            sk = _step_kernels()
            if sk is not None and sk.can_triton_step(base_x, hd):
                cis_u = cis.repeat_interleave(S, dim=0) if cis.ndim == 6 else cis
                v0_r = None if v0 is None else v0[:, None].expand(-1, S, -1, -1, -1).flatten(0, 1)
                return sk.kv_rope_v_step(kv_in.reshape(B * S, 1, 2 * g * hd), cis_u, self.gk if self.qk else None, v0_r, self.v_lam, g, hd).unflatten(0, (B, S))
        if L > 1 and base_x.is_cuda and cis.ndim == 5:
            kp = _kv_pack_kernels()
            if kp is not None and kp.can_triton_kv_pack(kv_in, g, hd):
                v0_r = None if v0 is None else v0[:, None].expand(-1, S, -1, -1, -1).flatten(0, 1)
                return kp.kv_rope_vres_pack(
                    kv_in.reshape(B * S * L, 2 * g * hd), cis, B * S, L, g, hd,
                    gk=(self.gk if self.qk else None),
                    v0=(v0_r if self.v_lam is not None else None),
                    v_lam=(self.v_lam if v0_r is not None else None),
                ).unflatten(0, (B, S))
        kv = kv_in.view(B, S, L, 1, 2 * g, hd)
        k = wide(kv[..., :g, :])
        if self.qk:
            k = F.rms_norm(k, (hd,), eps=1e-6) * self.gk
        a, b = k.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = (cis[:, None] if cis.ndim == 6 else cis).unbind(-1)
        k = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(kv.dtype)[..., 0, :, :].transpose(-3, -2)
        v = kv[..., 0, g:, :].transpose(-3, -2)
        if v0 is not None and self.v_lam is not None:
            v = v + self.v_lam.view(1, 1, g, 1, 1).to(v.dtype) * (v0[:, None].to(v.dtype) - v)
        return torch.cat((k, v), -1)

    def kv_batch_factored(self, x_s, lifts, cis, v0=None):
        """Exact factored `kv(x_s[None] + lifts[:, None], cis, v0)` (`(U, d)` + `(S, d)` -> `(S, g, U, 2*hd)`).
        Projects `U` unique spots ONCE and `S` pass lifts ONCE instead of `S * U` rows (bit-exact in FP32)."""
        if self.canon is not None:
            return self.kv(x_s[None] + lifts[:, None], cis, v0)
        U, d = x_s.shape
        S = lifts.shape[0]
        h, g, hd = self.h, self.g, self.hd
        W_kv = self.qkv.weight[h * hd:]
        w_n1 = self.n1.w.to(x_s.dtype)
        kv_x = F.linear(x_s * w_n1, W_kv)                         # (U, 2*g*hd) — projected ONCE across all S passes
        kv_l = F.linear(lifts.to(x_s.dtype) * w_n1, W_kv)         # (S, 2*g*hd) — S tiny rows
        xf, lf = wide(x_s), wide(lifts)
        x_sq = (xf * xf).mean(dim=-1)                             # (U,)
        l_sq = (lf * lf).mean(dim=-1)                             # (S,)
        dot = torch.mm(lf, xf.T) * (1.0 / d)                      # (S, U)
        inv_rms = torch.rsqrt((x_sq[None, :] + 2.0 * dot + l_sq[:, None]).clamp(min=0.0) + 1e-6)
        kv_in = (kv_x[None, :, :] + kv_l[:, None, :]) * inv_rms.unsqueeze(-1).to(kv_x.dtype)
        kv = kv_in.view(S, U, 1, 2 * g, hd)
        k = wide(kv[..., :g, :])
        if self.qk:
            k = F.rms_norm(k, (hd,), eps=1e-6) * self.gk
        a, b = k.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        k = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(kv.dtype)[:, :, 0].transpose(1, 2)
        v = self._val(kv[:, :, 0, g:].transpose(1, 2), v0)
        return torch.cat((k, v), -1)

    def kv(self, x, cis, v0=None, sg_msg=None, rw=None):
        """`keys`' keys|values alone, (B, g, n, 2*hd): what tokens show the tokens that attend to them, without their queries.
        The same numbers as `keys` gives them (the projection's rows for the keys and values, then the same norm and turn);
        for the windows of tokens run by themselves (`SLM._windows`), where `keys` worked out every position's queries and
        keys to keep a few windows (19 November, build/es1: a review's T3)."""
        (B, n, d), h, g = x.shape, self.h, self.g
        n1_w, _, qkv_w, _, _, gk, v_lam, _, _, sg_rw, _ = self._rw_unpack(rw)
        if n == 1 and not torch.is_grad_enabled() and x.is_cuda:
            sk = _step_kernels()
            if sk is not None and sk.can_triton_step(x, self.hd):
                kv_in = F.linear(F.rms_norm(x, x.shape[-1:], n1_w, 1e-6), qkv_w[h * self.hd:])
                if self.sg is not None and sg_msg is not None:
                    kv_in = kv_in + self.sg.kv_delta(sg_msg, rw=sg_rw).to(kv_in.dtype)
                return sk.kv_rope_v_step(kv_in, cis, gk if self.qk else None, v0, v_lam, g, self.hd)
        kv_in = F.linear(F.rms_norm(x, x.shape[-1:], n1_w, 1e-6), qkv_w[h * self.hd:])
        if self.sg is not None and sg_msg is not None:
            kv_in = kv_in + self.sg.kv_delta(sg_msg, rw=sg_rw).to(kv_in.dtype)
        kv = kv_in.view(B, n, 1, 2 * g, self.hd)
        k = wide(kv[..., :g, :])
        if self.qk:
            k = F.rms_norm(k, (self.hd,), eps=1e-6) * gk
        a, b = k.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        k = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(kv.dtype)[:, :, 0].transpose(1, 2)
        v = self._val_w(kv[:, :, 0, g:].transpose(1, 2), v0, v_lam)
        return torch.cat((k, v), -1)

    def qkv_gate(self, x, cis, v0=None, sg_msg=None, sg_qkv=None, rw=None):
        """`keys`, plus per-head sigmoid attention gate (B, h, n, 1) when `Config.attn_gate` (sharing `n1(x)`)."""
        (B, n, d), h, g = x.shape, self.h, self.g
        n1_w, _, qkv_w, _, gq, gk, v_lam, ag_w, ag_b, sg_rw, _ = self._rw_unpack(rw)
        if n == 1 and not torch.is_grad_enabled() and x.is_cuda:
            sk = _step_kernels()
            if sk is not None and sk.can_triton_step(x, self.hd):
                xn = F.rms_norm(x, x.shape[-1:], n1_w, 1e-6)
                qkv = F.linear(xn, qkv_w)
                if sg_qkv is not None:
                    qkv = qkv + sg_qkv.to(qkv.dtype)
                elif self.sg is not None and sg_msg is not None:
                    qkv = qkv + self.sg.qkv_delta(sg_msg, rw=sg_rw).to(qkv.dtype)
                q, kv = sk.qkv_rope_v_step(qkv, cis, gq if self.qk else None, gk if self.qk else None,
                                           v0, v_lam, h, g, self.hd)
                gate = None if ag_w is None else torch.sigmoid(F.linear(xn, ag_w, ag_b)).transpose(1, 2).unsqueeze(-1)
                return q, kv, gate
        if ag_w is None:
            q, kv = self.keys(x, cis, v0, sg_msg=sg_msg, sg_qkv=sg_qkv, rw=rw)
            return q, kv, None
        xn = F.rms_norm(x, x.shape[-1:], n1_w, 1e-6)
        qkv_raw = F.linear(xn, qkv_w)
        if sg_qkv is not None:
            qkv_raw = qkv_raw + sg_qkv.to(qkv_raw.dtype)
        elif self.sg is not None and sg_msg is not None:
            qkv_raw = qkv_raw + self.sg.qkv_delta(sg_msg, rw=sg_rw).to(qkv_raw.dtype)
        qkv = qkv_raw.view(B, n, 1, h + 2 * g, self.hd)
        gate = torch.sigmoid(F.linear(xn, ag_w, ag_b)).transpose(1, 2).unsqueeze(-1)
        qk = wide(qkv[..., :h + g, :])
        if self.qk:
            qk = F.rms_norm(qk, (self.hd,), eps=1e-6) * torch.cat((gq.expand(h, -1), gk.expand(g, -1)))
        a, b = qk.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        qk = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        k = qk[:, :, h:].transpose(1, 2)
        v = self._val_w(qkv[:, :, 0, h + g:].transpose(1, 2), v0, v_lam)
        return qk[:, :, :h].transpose(1, 2), torch.cat((k, v), -1), gate

    def _sdpa(self, q, kv, C):
        """Chunked causal-plus-previous-chunk SDPA: q (B, h, T, hd), kv (B, g, T, 2*hd) -> att (B, h, T, hd)."""
        shared = self.g != self.h
        if q.shape[2] <= 2 * C:
            k, v = kv.chunk(2, -1)
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=shared)
        B, n = q.shape[0], q.shape[2] // C
        q, kv = q.unflatten(2, (n, C)), kv.unflatten(2, (n, C))
        k, v = kv[:, :, 0].chunk(2, -1)
        att = F.scaled_dot_product_attention(q[:, :, 0], k, v, is_causal=True, enable_gqa=shared)[:, :, None]  # (B, h, 1, C, hd)
        if n > 1:
            k, v = torch.cat((kv[:, :, :-1], kv[:, :, 1:]), 3).transpose(1, 2).flatten(0, 1).chunk(2, -1)  # (B*(n-1), g, 2C, hd)
            qr = q[:, :, 1:].transpose(1, 2).flatten(0, 1)  # (B*(n-1), h, C, hd)
            if qr.is_cuda and qr.dtype in (torch.float16, torch.bfloat16) and self.hd % 8 == 0 and self.hd <= 128 \
                    and torch.cuda.get_device_properties(qr.device).major >= 8 and _flash_on():
                rest = torch.ops.aten._scaled_dot_product_flash_attention(qr, k, v, 0.0, is_causal=True, scale=1 / math.sqrt(self.hd))[0]
            elif torch.compiler.is_compiling():  # (the CPU, 32 and 64 bits)
                bias = torch.arange(2 * C, device=q.device) - C <= torch.arange(C, device=q.device)[:, None]
                rest = F.scaled_dot_product_attention(qr, k, v, attn_mask=bias, enable_gqa=shared)
            else:
                rest = F.scaled_dot_product_attention(qr, k, v, attn_mask=causal_lower_right(C, 2 * C), enable_gqa=shared)
            att = torch.cat((att, rest.unflatten(0, (B, n - 1)).transpose(1, 2)), 2)
        return att.flatten(2, 3)

    def attn_thin_tail(self, x, cis, C, b, t, v0=None, thin_idx=None, sg_k=None, sg_qkv=None, kv0_lin=None, x0_sq=None, lift=None, bk_m=None, kv_lift=None, inv_rms=None, slot_map=None, kv0_shared=None, bijective_act=False, doc_id=None, rw=None):
        """Exact attention + residual for running rows (b, t) (K,).
        When `thin_idx = (at_i32, bounds_i32)` is given on CUDA (bf16/fp32), projects Q only on the K running
        rows and calls packed chunk-grouped 2-chunk causal GQA SDPA (`slm::thin_sdpa_fwd`) directly on
        `(B, g, T, 2*hd)` KV with zero Q scatter or 2C KV concatenation.
        When precomputed `kv0_lin` + (`kv_lift`, `inv_rms`) (or `x0_sq`) + `lift` are supplied (factored `loop[0]`
        across passes `r=1..7`), fuses `(kv0_lin + kv_lift) * inv_rms` + active-row `kv_act` override directly
        inside Triton `kv_rope_vres_pack_factored` (zero `W_kv` matmul, zero `kv_lin` buffer, zero `index_put` clone)."""
        (B, T, d), h, g, hd = x.shape, self.h, self.g, self.hd
        n1_w, _, qkv_w, proj_w, gq, gk, v_lam, ag_w, ag_b, sg_rw, _ = self._rw_unpack(rw)
        ts = _thin_sdpa_kernels() if thin_idx is not None else None
        use_factored = (
            kv0_lin is not None and lift is not None and (inv_rms is not None or x0_sq is not None)
            and self.canon is None
        )
        if use_factored:
            if kv_lift is None:
                w_n1 = n1_w.to(x.dtype)
                kv_lift = F.linear(lift.to(x.dtype) * w_n1, qkv_w[h * hd:])
            if inv_rms is None:
                lf = wide(lift)
                dot = torch.matmul(wide(x), lf) * (1.0 / d)
                l_sq = (lf * lf).mean()
                inv_rms = torch.rsqrt((x0_sq + 2.0 * dot + l_sq).clamp(min=0.0) + 1e-6)
            yk = (x[b, t] if bk_m is None else bk_m.to(x.dtype)) + lift.to(x.dtype)
            xn_k = F.rms_norm(yk, yk.shape[-1:], n1_w, 1e-6)
            qkv_k = F.linear(xn_k, qkv_w)
            if sg_qkv is not None:
                qkv_k = qkv_k + sg_qkv.to(qkv_k.dtype)
            elif self.sg is not None and sg_k is not None:
                qkv_k = qkv_k + self.sg.qkv_delta(sg_k, rw=sg_rw).to(qkv_k.dtype)
            q_lin = qkv_k[:, :h * hd]
            kv_act = qkv_k[:, h * hd:].to(kv0_lin.dtype)
            q_raw = q_lin.view(-1, h, hd)
            qf = wide(q_raw)
            if self.qk:
                qf = F.rms_norm(qf, (hd,), eps=1e-6) * gq
            qa, qb = qf.unflatten(-1, (-1, 2)).unbind(-1)
            ct = cis[t, 0, 0]
            qcos, qsin = ct[:, None, :, 0], ct[:, None, :, 1]
            qk_q = torch.stack((qa * qcos - qb * qsin, qa * qsin + qb * qcos), -1).flatten(-2).to(q_raw.dtype)
            kp = _kv_pack_kernels() if kv0_lin.is_cuda else None
            if kp is not None and kp.can_triton_kv_pack(kv0_lin, g, hd):
                kv_full = kp.kv_rope_vres_pack_factored(
                    kv0_lin, kv_lift, inv_rms, kv_act, b, t, cis, B, T, g, hd,
                    gk=(gk if self.qk else None),
                    v0=(v0 if v_lam is not None else None),
                    v_lam=(v_lam if v0 is not None else None),
                    slot_map=slot_map,
                    kv0_shared=kv0_shared,
                    bijective_act=bijective_act,
                )
            else:
                kv_lin = ((kv0_lin + kv_lift) * inv_rms.unsqueeze(-1).to(kv0_lin.dtype)).reshape(B * T, 2 * g * hd)
                kv_lin = kv_lin.index_put((b * T + t,), kv_act)
                kv_raw = kv_lin.view(B, T, 1, 2 * g, hd)
                kf = wide(kv_raw[..., :g, :])
                if self.qk:
                    kf = F.rms_norm(kf, (hd,), eps=1e-6) * gk
                ka, kb = kf.unflatten(-1, (-1, 2)).unbind(-1)
                cos, sin = cis.unbind(-1)
                k = torch.stack((ka * cos - kb * sin, ka * sin + kb * cos), -1).flatten(-2).to(kv_raw.dtype)[:, :, 0].transpose(1, 2)
                v = self._val_w(kv_raw[:, :, 0, g:].transpose(1, 2), v0, v_lam)
                kv_full = torch.cat((k, v), -1)
            if ts is not None and ts.can_triton_thin_sdpa(qk_q, kv_full, C):
                att_k = ts.thin_sdpa_packed(qk_q, kv_full, C, thin_idx[0], thin_idx[1], doc_id=doc_id)
            else:
                q_full = qk_q.new_zeros(B, T, h, hd).index_put((b, t), qk_q).transpose(1, 2)
                if doc_id is not None:
                    kf_d, vf_d = kv_full.chunk(2, -1)
                    att_k = self._sdpa_doc(q_full, kf_d, vf_d, C, doc_id).transpose(1, 2)[b, t]
                else:
                    att_k = self._sdpa(q_full, kv_full, C).transpose(1, 2)[b, t]
            if ag_w is not None:
                att_k = att_k * torch.sigmoid(F.linear(xn_k, ag_w, ag_b))[..., None]
            return yk + F.linear(att_k.flatten(1), proj_w)
        xn = F.rms_norm(x, x.shape[-1:], n1_w, 1e-6)
        if ts is not None and ts.can_triton_thin_sdpa_cfg(x, qkv_w.dtype, C, h, g, hd):
            xn_k = xn[b, t]
            q_lin = F.linear(xn_k, qkv_w[:h * hd])
            kv_lin = F.linear(xn.reshape(B * T, d), qkv_w[h * hd:])
            sg_dkv = None
            if sg_qkv is not None:
                q_lin = q_lin + sg_qkv[:, :h * hd].to(q_lin.dtype)
                sg_dkv = sg_qkv[:, h * hd:]
            elif self.sg is not None and sg_k is not None:
                dq, dkv = self.sg.q_kv_delta(sg_k, rw=sg_rw)
                q_lin = q_lin + dq.to(q_lin.dtype)
                sg_dkv = dkv
            q_raw = q_lin.view(-1, h, hd)
            qf = wide(q_raw)
            if self.qk:
                qf = F.rms_norm(qf, (hd,), eps=1e-6) * gq
            qa, qb = qf.unflatten(-1, (-1, 2)).unbind(-1)
            ct = cis[t, 0, 0]
            qcos, qsin = ct[:, None, :, 0], ct[:, None, :, 1]
            qk_q = torch.stack((qa * qcos - qb * qsin, qa * qsin + qb * qcos), -1).flatten(-2).to(q_raw.dtype)
            kp = _kv_pack_kernels() if kv_lin.is_cuda else None
            if kp is not None and kp.can_triton_kv_pack(kv_lin, g, hd):
                kv_full = kp.kv_rope_vres_pack(
                    kv_lin, cis, B, T, g, hd,
                    gk=(gk if self.qk else None),
                    v0=(v0 if v_lam is not None else None),
                    v_lam=(v_lam if v0 is not None else None),
                    sg_dkv=sg_dkv, b=b, t=t,
                    slot_map=slot_map,
                )
            else:
                if sg_dkv is not None:
                    kv_lin = kv_lin.index_add(0, b * T + t, sg_dkv.to(kv_lin.dtype))
                kv_raw = kv_lin.view(B, T, 1, 2 * g, hd)
                kf = wide(kv_raw[..., :g, :])
                if self.qk:
                    kf = F.rms_norm(kf, (hd,), eps=1e-6) * gk
                ka, kb = kf.unflatten(-1, (-1, 2)).unbind(-1)
                cos, sin = cis.unbind(-1)
                k = torch.stack((ka * cos - kb * sin, ka * sin + kb * cos), -1).flatten(-2).to(kv_raw.dtype)[:, :, 0].transpose(1, 2)
                v = self._val_w(kv_raw[:, :, 0, g:].transpose(1, 2), v0, v_lam)
                kv_full = torch.cat((k, v), -1)
            if ts is not None and ts.can_triton_thin_sdpa(qk_q, kv_full, C):
                att_k = ts.thin_sdpa_packed(qk_q, kv_full, C, thin_idx[0], thin_idx[1], doc_id=doc_id)
            else:
                q_full = qk_q.new_zeros(B, T, h, hd).index_put((b, t), qk_q).transpose(1, 2)
                if doc_id is not None:
                    kf_d, vf_d = kv_full.chunk(2, -1)
                    att_k = self._sdpa_doc(q_full, kf_d, vf_d, C, doc_id).transpose(1, 2)[b, t]
                else:
                    att_k = self._sdpa(q_full, kv_full, C).transpose(1, 2)[b, t]
            if ag_w is not None:
                att_k = att_k * torch.sigmoid(F.linear(xn_k, ag_w, ag_b))[..., None]
            return x[b, t] + F.linear(att_k.flatten(1), proj_w)
        qkv_lin = F.linear(xn.reshape(B * T, d), qkv_w)
        if sg_qkv is not None:
            qkv_lin.index_add_(0, b * T + t, sg_qkv.to(qkv_lin.dtype))
        elif self.sg is not None and sg_k is not None:
            qkv_lin.index_add_(0, b * T + t, self.sg.qkv_delta(sg_k, rw=sg_rw).to(qkv_lin.dtype))
        qkv = qkv_lin.view(B, T, 1, h + 2 * g, hd)
        qk = wide(qkv[..., :h + g, :])
        if self.qk:
            qk = F.rms_norm(qk, (hd,), eps=1e-6) * torch.cat((gq.expand(h, -1), gk.expand(g, -1)))
        a, bb = qk.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        qk = torch.stack((a * cos - bb * sin, a * sin + bb * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        k = qk[:, :, h:].transpose(1, 2)
        v = self._val_w(qkv[:, :, 0, h + g:].transpose(1, 2), v0, v_lam)
        if doc_id is not None:
            att_k = self._sdpa_doc(qk[:, :, :h].transpose(1, 2), k, v, C, doc_id).transpose(1, 2)[b, t]
        else:
            att_k = self._sdpa(qk[:, :, :h].transpose(1, 2), torch.cat((k, v), -1), C).transpose(1, 2)[b, t]
        if ag_w is not None:
            att_k = att_k * torch.sigmoid(F.linear(xn[b, t], ag_w, ag_b))[..., None]
        return x[b, t] + F.linear(att_k.flatten(1), proj_w)

    def attn_thin_frozen_kv(self, xk, kv_base, cis, C, b, t, keep=None, v0=None, thin_idx=None, kv_prev=None, shared_kv=None, sg_msg=None, sg_qkv=None, slot_map=None, doc_id=None, rw=None):
        """Exact `attn_thin_tail` for `loop[1:]` when stopped tokens' input (`mid[i-1]`) is frozen across passes:
        reuses `kv_base` (B, g, T, 2*hd), runs n1/qkv/qk_norm/RoPE/v_res ONLY on the K running tokens `(b, t)`,
        uses packed `slm::thin_sdpa_fwd` when `thin_idx` is supplied on CUDA (bf16/fp32), and returns `(out_k, kv_full)`
        (or `(out_k, kv_k)` when compact `kv_prev` (K, g, 2*hd) is supplied so `kv_full` is never held across passes)."""
        (B, _, T, _), h, g, hd = kv_base.shape, self.h, self.g, self.hd
        n1_w, _, qkv_w, proj_w, gq, gk, v_lam, ag_w, ag_b, sg_rw, _ = self._rw_unpack(rw)
        xn_k = F.rms_norm(xk, xk.shape[-1:], n1_w, 1e-6)
        qkv_lin = F.linear(xn_k, qkv_w)
        if sg_qkv is not None:
            qkv_lin = qkv_lin + sg_qkv.to(qkv_lin.dtype)
        elif self.sg is not None and sg_msg is not None:
            qkv_lin = qkv_lin + self.sg.qkv_delta(sg_msg, rw=sg_rw).to(qkv_lin.dtype)
        qkv = qkv_lin.view(-1, h + 2 * g, hd)
        qk = wide(qkv[:, :h + g])
        if self.qk:
            qk = F.rms_norm(qk, (hd,), eps=1e-6) * torch.cat((gq.expand(h, -1), gk.expand(g, -1)))
        qa, qb = qk.unflatten(-1, (-1, 2)).unbind(-1)
        ct = cis[t, 0, 0]
        cos, sin = ct[:, None, :, 0], ct[:, None, :, 1]
        qk = torch.stack((qa * cos - qb * sin, qa * sin + qb * cos), -1).flatten(-2).to(qkv.dtype)
        qk_q, kk = qk[:, :h], qk[:, h:]
        vk = qkv[:, h + g:]
        if v0 is not None and v_lam is not None:
            v0k = (v0 if v0.ndim == 3 else v0[b, :, t]).to(vk.dtype)
            vk = vk + v_lam.view(1, g, 1).to(vk.dtype) * (v0k - vk)
        kv_k = torch.cat((kk, vk), -1).to(kv_base.dtype)
        if keep is not None:
            kv_k = torch.where(keep[:, None], kv_k, kv_base.transpose(1, 2)[b, t] if kv_prev is None else kv_prev)
        ts = _thin_sdpa_kernels() if thin_idx is not None else None
        if shared_kv is not None and kv_prev is not None and ts is not None and ts.can_triton_thin_sdpa(qk_q, kv_base, C):
            att_k = ts.thin_sdpa_frozen_shared(qk_q, kv_base, kv_k, b, t, C, thin_idx[0], thin_idx[1], shared_kv, slot_map=slot_map, doc_id=doc_id)
            if ag_w is not None:
                att_k = att_k * torch.sigmoid(F.linear(xn_k, ag_w, ag_b))[..., None]
            return xk + F.linear(att_k.flatten(1), proj_w), kv_k
        kv_full = kv_base.transpose(1, 2).index_put((b, t), kv_k).transpose(1, 2)
        if ts is not None and ts.can_triton_thin_sdpa(qk_q, kv_full, C):
            att_k = ts.thin_sdpa_packed(qk_q, kv_full, C, thin_idx[0], thin_idx[1], doc_id=doc_id)
        else:
            q_full = qk_q.new_zeros(B, T, h, hd).index_put((b, t), qk_q).transpose(1, 2)
            if doc_id is not None:
                kf_d, vf_d = kv_full.chunk(2, -1)
                att_k = self._sdpa_doc(q_full, kf_d, vf_d, C, doc_id).transpose(1, 2)[b, t]
            else:
                att_k = self._sdpa(q_full, kv_full, C).transpose(1, 2)[b, t]
        if ag_w is not None:
            att_k = att_k * torch.sigmoid(F.linear(xn_k, ag_w, ag_b))[..., None]
        return xk + F.linear(att_k.flatten(1), proj_w), (kv_k if kv_prev is not None else kv_full)

    def attn_sparse_from_kv(self, x, kv_full, cis, C, b, t):
        """Exact causal 2-chunk attention + residual for sparse supervised rows `(b, t)` (`K` sorted unique)
        reading from precomputed full-sequence `kv_full (B, g, T, 2*hd)` (used by sparse final `coda[-1]`).
        Runs `n1`, Q projection, QK-norm, RoPE, SDPA, agate, and `proj` ONLY on the `K` rows."""
        (B, T, d), h, g, hd = x.shape, self.h, self.g, self.hd
        xk = x[b, t]
        xn_k = self.n1(xk)
        q_lin = F.linear(xn_k, self.qkv.weight[:h * hd])
        q_raw = q_lin.view(-1, h, hd)
        qf = wide(q_raw)
        if self.qk:
            qf = F.rms_norm(qf, (hd,), eps=1e-6) * self.gq
        qa, qb = qf.unflatten(-1, (-1, 2)).unbind(-1)
        ct = cis[t, 0, 0]
        qcos, qsin = ct[:, None, :, 0], ct[:, None, :, 1]
        qk_q = torch.stack((qa * qcos - qb * qsin, qa * qsin + qb * qcos), -1).flatten(-2).to(q_raw.dtype)
        ts = _thin_sdpa_kernels() if x.is_cuda else None
        if ts is not None and ts.can_triton_thin_sdpa_cfg(x, self.qkv.weight.dtype, C, h, g, hd) and ts.can_triton_thin_sdpa(qk_q, kv_full, C):
            thin_idx = ts.prepare_thin_sdpa_index(b, t, B, T, C)
            att_k = ts.thin_sdpa_packed(qk_q, kv_full, C, thin_idx[0], thin_idx[1])
        else:
            q_full = qk_q.new_zeros(B, T, h, hd).index_put((b, t), qk_q).transpose(1, 2)
            att_k = self._sdpa(q_full, kv_full, C).transpose(1, 2)[b, t]
        if self.agate is not None:
            att_k = att_k * torch.sigmoid(self.agate(xn_k))[..., None]
        return xk + self.proj(att_k.flatten(1))

    def finish(self, x, att, gate=None, chunk_mlp=False, sg_msg=None, sg_m=None, moe_dw_shared=None, load_valid=None, rw=None):
        _, n2_w, _, proj_w, _, _, _, _, _, sg_rw, moe_rw = self._rw_unpack(rw)
        if gate is not None:
            att = att * gate
        x = x + F.linear(att.transpose(1, 2).flatten(2), proj_w)
        if self.sg_pre_norm:
            if sg_m is not None:
                x_m = x + sg_m.to(x.dtype)
                xn = F.rms_norm(x_m, x_m.shape[-1:], n2_w, 1e-6)
            elif self.sg is not None and sg_msg is not None:
                x_m = x + self.sg.mlp_delta(sg_msg, rw=sg_rw).to(x.dtype)
                xn = F.rms_norm(x_m, x_m.shape[-1:], n2_w, 1e-6)
            else:
                xn = F.rms_norm(x, x.shape[-1:], n2_w, 1e-6)
        else:
            xn = F.rms_norm(x, x.shape[-1:], n2_w, 1e-6)
            if sg_m is not None:
                xn = xn + sg_m.to(xn.dtype)
            elif self.sg is not None and sg_msg is not None:
                xn = xn + self.sg.mlp_delta(sg_msg, rw=sg_rw).to(xn.dtype)
        if self.moe is not None:
            return x + self.moe(xn, dw_shared=moe_dw_shared, load_valid=load_valid, rw=moe_rw)
        fsrc = self._ffn_src()
        if chunk_mlp and CHUNK_MLP and self.act is relu2:
            mk = _mlp_kernels()
            if mk is not None and mk.can_chunk_relu2_mlp(xn, fsrc.fc.weight):
                return x + mk.relu2_mlp_chunked(xn, fsrc.fc.weight, fsrc.out.weight)
        return x + fsrc.out(self.act(fsrc.fc(xn)))

    def _qkv_split_gate(self, x, cis, v0=None, sg_msg=None, sg_qkv=None, rw=None):
        """Like `qkv_gate`, returning `(q, k, v, gate)` separately with zero `torch.cat((k, v), -1)` copy."""
        (B, n, d), h, g = x.shape, self.h, self.g
        n1_w, _, qkv_w, _, gq, gk, v_lam, ag_w, ag_b, sg_rw, _ = self._rw_unpack(rw)
        xn = F.rms_norm(x, x.shape[-1:], n1_w, 1e-6)
        if (self._fast_qk_rope and self.qk and _QK_ROPE_COMPILED is not None
                and torch.is_grad_enabled() and not torch.compiler.is_compiling() and x.is_cuda and B * n > 1):
            qkv_raw = F.linear(xn, qkv_w)
            if sg_qkv is not None:
                qkv_raw = qkv_raw + sg_qkv.to(qkv_raw.dtype)
            elif self.sg is not None and sg_msg is not None:
                qkv_raw = qkv_raw + self.sg.qkv_delta(sg_msg, rw=sg_rw).to(qkv_raw.dtype)
            qkv = qkv_raw.view(B, n, h + 2 * g, self.hd)
            gate = None if ag_w is None else torch.sigmoid(F.linear(xn, ag_w, ag_b)).transpose(1, 2).unsqueeze(-1)
            cis_b = cis[:, 0].unsqueeze(0).expand(B, n, 1, self.hd // 2, 2).reshape(B * n, 1, self.hd // 2, 2)
            qf, kf = _QK_ROPE_COMPILED(
                qkv[:, :, :h].reshape(B * n, h, self.hd),
                qkv[:, :, h:h + g].reshape(B * n, g, self.hd),
                gq, gk, cis_b,
            )
            q = qf.view(B, n, h, self.hd).transpose(1, 2)
            k = kf.view(B, n, g, self.hd).transpose(1, 2)
            v = self._val_w(qkv[:, :, h + g:].transpose(1, 2), v0, v_lam)
            return q, k, v, gate
        qkv_raw = F.linear(xn, qkv_w)
        if sg_qkv is not None:
            qkv_raw = qkv_raw + sg_qkv.to(qkv_raw.dtype)
        elif self.sg is not None and sg_msg is not None:
            qkv_raw = qkv_raw + self.sg.qkv_delta(sg_msg, rw=sg_rw).to(qkv_raw.dtype)
        qkv = qkv_raw.view(B, n, 1, h + 2 * g, self.hd)
        gate = None if ag_w is None else torch.sigmoid(F.linear(xn, ag_w, ag_b)).transpose(1, 2).unsqueeze(-1)
        qk = wide(qkv[..., :h + g, :])
        if self.qk:
            qk = F.rms_norm(qk, (self.hd,), eps=1e-6) * torch.cat((gq.expand(h, -1), gk.expand(g, -1)))
        a, b = qk.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        qk = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        q = qk[:, :, :h].transpose(1, 2)
        k = qk[:, :, h:].transpose(1, 2)
        v = self._val_w(qkv[:, :, 0, h + g:].transpose(1, 2), v0, v_lam)
        return q, k, v, gate

    def _sdpa_doc(self, q, k, v, C, doc_id):
        """Eager/CPU fallback for 2-chunk causal + document-boundary masked SDPA (exact parity with flex_attention doc mask)."""
        B, _, T, _ = q.shape
        shared = self.g != self.h
        n = T // C
        q_c = q.unflatten(2, (n, C))
        k_c = k.unflatten(2, (n, C))
        v_c = v.unflatten(2, (n, C))
        d_c = doc_id.view(B, n, C)
        i0 = torch.arange(C, device=q.device)
        m0 = (i0[None, :] <= i0[:, None])[None, None] & (d_c[:, 0, :, None] == d_c[:, 0, None, :])[:, None]
        att = F.scaled_dot_product_attention(q_c[:, :, 0], k_c[:, :, 0], v_c[:, :, 0], attn_mask=m0, enable_gqa=shared)[:, :, None]
        if n > 1:
            k2 = torch.cat((k_c[:, :, :-1], k_c[:, :, 1:]), 3).transpose(1, 2).flatten(0, 1)
            v2 = torch.cat((v_c[:, :, :-1], v_c[:, :, 1:]), 3).transpose(1, 2).flatten(0, 1)
            q2 = q_c[:, :, 1:].transpose(1, 2).flatten(0, 1)
            dq = d_c[:, 1:].reshape(B * (n - 1), C)
            dk = torch.cat((d_c[:, :-1], d_c[:, 1:]), 2).reshape(B * (n - 1), 2 * C)
            j2 = torch.arange(2 * C, device=q.device) - C
            m2 = (j2[None, :] <= i0[:, None])[None, None] & (dq[:, :, None] == dk[:, None, :])[:, None]
            rest = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=m2, enable_gqa=shared)
            att = torch.cat((att, rest.unflatten(0, (B, n - 1)).transpose(1, 2)), 2)
        return att.flatten(2, 3)

    def _sdpa_kv(self, q, k, v, C, bm=None):
        """Chunked 2-chunk causal SDPA on separate `k, v (B, g, T, hd)`. Uses zero-copy 1-graph dynamic
        `flex_attention` when a precomputed 2-chunk 8-tensor tuple `bm` (or 9-tensor `(bm..., doc_id)` tuple)
        is supplied inside `torch.compile` on CUDA bf16/fp16."""
        shared = self.g != self.h
        if isinstance(bm, tuple) and len(bm) in (4, 7):
            cu_q, cu_k, k_idx, doc_id = bm[:4]
            two_slot = bm[4:] if len(bm) == 7 else None
            vfn = _get_varlen_attn() if _USE_VARLEN_DOC else None
            if (vfn is not None and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
                    and self.hd in (16, 32, 64, 128)
                    and torch.cuda.get_device_properties(q.device).major >= 8 and _flash_on()):
                B, H, T, HD = q.shape
                G = k.shape[1]
                qf = q.transpose(1, 2).reshape(B * T, H, HD).contiguous()
                k_flat = k.transpose(1, 2).reshape(B * T, G, HD)
                v_flat = v.transpose(1, 2).reshape(B * T, G, HD)
                if two_slot is not None and _USE_VARLEN_2SLOT:
                    own, repeated, other_safe = two_slot
                    kf = _varlen_two_slot_gather_op(k_flat, k_idx, own, repeated, other_safe)
                    vf = _varlen_two_slot_gather_op(v_flat, k_idx, own, repeated, other_safe)
                else:
                    kf = k_flat.index_select(0, k_idx)
                    vf = v_flat.index_select(0, k_idx)
                out = vfn(qf, kf, vf, cu_q, cu_k, C, min(T, 2 * C), window_size=(-1, 0), enable_gqa=shared)
                return out.view(B, T, H, HD).transpose(1, 2)
            if doc_id is not None:
                return self._sdpa_doc(q, k, v, C, doc_id)
            if q.shape[2] <= 2 * C:
                return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=shared)
            return self._sdpa(q, torch.cat((k, v), -1), C)
        doc_id = bm[8] if (isinstance(bm, tuple) and len(bm) == 9) else None
        has_bm = bm is not None and (not isinstance(bm, tuple) or bm[0] is not None)
        if (has_bm and torch.compiler.is_compiling() and q.is_cuda
                and q.dtype in (torch.float16, torch.bfloat16) and self.hd in (16, 32, 64, 128)
                and torch.cuda.get_device_properties(q.device).major >= 8 and _flash_on()):
            from torch.nn.attention.flex_attention import BlockMask, flex_attention
            if isinstance(bm, tuple):
                T = q.shape[2]
                if doc_id is not None:
                    def _mask_doc(b, h, q_idx, kv_idx):
                        return (kv_idx <= q_idx) & ((kv_idx // C) >= (q_idx // C) - 1) & (doc_id[b, q_idx] == doc_id[b, kv_idx])
                    mmod = _mask_doc
                else:
                    mmod = _mask_mod_2chunk(C)
                bm = BlockMask(
                    seq_lengths=(T, T),
                    kv_num_blocks=bm[0], kv_indices=bm[1],
                    full_kv_num_blocks=bm[2], full_kv_indices=bm[3],
                    q_num_blocks=bm[4], q_indices=bm[5],
                    full_q_num_blocks=bm[6], full_q_indices=bm[7],
                    BLOCK_SIZE=(128, 128), mask_mod=mmod,
                )
            return flex_attention(q, k, v, block_mask=bm, enable_gqa=shared)
        if doc_id is not None:
            return self._sdpa_doc(q, k, v, C, doc_id)
        if q.shape[2] <= 2 * C:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=shared)
        return self._sdpa(q, torch.cat((k, v), -1), C)

    def forward(self, x, cis, C, mlp=True, keep=False, v0=None, bm=None, keep_v=False, sg_msg=None, load_valid=None, rw=None):
        """Whole sequence at once: each chunk of C tokens attends to itself, causally, and to the
        chunk before. mlp=False: the attention alone, x + its projection (`SLM.thin_mlp`: the MLP is `mlp`, for some tokens).
        keep (with the MLP): -> (the output, the tokens' keys|values (B, g, T, 2 * hd), as `keys` gave them: `SLM._coda_kv`).
        keep_v (with the MLP): -> (the output, v (B, g, T, hd)) with zero `cat(k, v)` copy (`_prelude` `pre[0]`).
        v0: with `Config.v_res`, pre[0]'s grouped value vectors (B, g, T, hd) mixed into v."""
        if self.canon is not None:
            doc_id = bm[3] if (isinstance(bm, tuple) and len(bm) in (4, 7)) else (bm[8] if (isinstance(bm, tuple) and len(bm) == 9) else None)
            x = self._apply_canon(x, doc_id=doc_id)
        sg_rw = None if rw is None else rw[9]
        if self.sg is not None and sg_msg is not None and mlp:
            sg_qkv, sg_m = self.sg.all_deltas(sg_msg, rw=sg_rw)
        else:
            sg_qkv = sg_m = None
        q, k, v, gate = self._qkv_split_gate(x, cis, v0, sg_msg=sg_msg, sg_qkv=sg_qkv, rw=rw)
        att = self._sdpa_kv(q, k, v, C, bm=bm)
        if gate is not None:
            att = att * gate
        if not mlp:
            proj_w = self.proj.weight if rw is None else rw[3]
            return x + F.linear(att.transpose(1, 2).flatten(2), proj_w)
        x = self.finish(x, att, chunk_mlp=True, sg_msg=sg_msg, sg_m=sg_m, load_valid=load_valid, rw=rw)
        if keep_v:
            return x, v
        return (x, torch.cat((k, v), -1)) if keep else x

    def mlp(self, x, sg_msg=None, sg_m=None, moe_dw_shared=None, load_valid=None, rw=None):
        """The MLP of `finish`, with its residual: x is the state after the attention's projection was added."""
        _, n2_w, _, _, _, _, _, _, _, sg_rw, moe_rw = self._rw_unpack(rw)
        if self.sg_pre_norm:
            if sg_m is not None:
                x_m = x + sg_m.to(x.dtype)
                xn = F.rms_norm(x_m, x_m.shape[-1:], n2_w, 1e-6)
            elif self.sg is not None and sg_msg is not None:
                x_m = x + self.sg.mlp_delta(sg_msg, rw=sg_rw).to(x.dtype)
                xn = F.rms_norm(x_m, x_m.shape[-1:], n2_w, 1e-6)
            else:
                xn = F.rms_norm(x, x.shape[-1:], n2_w, 1e-6)
        else:
            xn = F.rms_norm(x, x.shape[-1:], n2_w, 1e-6)
            if sg_m is not None:
                xn = xn + sg_m.to(xn.dtype)
            elif self.sg is not None and sg_msg is not None:
                xn = xn + self.sg.mlp_delta(sg_msg, rw=sg_rw).to(xn.dtype)
        if self.moe is not None:
            return x + self.moe(xn, dw_shared=moe_dw_shared, load_valid=load_valid, rw=moe_rw)
        fsrc = self._ffn_src()
        if CHUNK_MLP and self.act is relu2:
            mk = _mlp_kernels()
            if mk is not None and mk.can_chunk_relu2_mlp(xn, fsrc.fc.weight):
                return x + mk.relu2_mlp_chunked(xn, fsrc.fc.weight, fsrc.out.weight)
        return x + fsrc.out(self.act(fsrc.fc(xn)))

    def _qkva_weight(self):
        """Cached `[qkv.weight; agate.weight]` for single-GEMM `Block.step` decode (stamped on weight versions)."""
        qw, aw = self.qkv.weight, self.agate.weight
        stamp = (qw._version, qw.data_ptr(), qw.dtype, aw._version, aw.data_ptr(), aw.dtype)
        c = self._qkva_cache
        if c is None or c[0] != stamp:
            w = torch.cat((qw, aw), dim=0)
            if c is not None and c[1].shape == w.shape and c[1].dtype == w.dtype and c[1].device == w.device:
                c[1].copy_(w)
                self._qkva_cache = (stamp, c[1])
                return c[1]
            self._qkva_cache = (stamp, w)
            return w
        return c[1]

    def step(self, x, cis, add, v0=None, keep_v=False, canon_buf=None, attn_mask=None, step_kv=None, sg_msg=None):
        """One new token per stream. add: given the token's keys|values (B, g, 1, 2 * hd), files
        them in the window and returns those of every token it attends to, itself last.
        A run of n tokens a stream (`SLM.prefill`) the same way: their keys|values (B, g, n, 2 * hd) filed, and each token
        attends to the window up to itself (the causal mask aligned to the lower right)."""
        if self.canon is not None:
            if x.shape[1] == 1 and canon_buf is not None and not torch.is_grad_enabled() and x.is_cuda:
                sk = _step_kernels()
                if sk is not None and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
                    x = sk.canon_step_inplace(x, canon_buf, self.canon)
                else:
                    x, next_buf = self._apply_canon(x, canon_buf)
                    canon_buf.copy_(next_buf)
            else:
                x, next_buf = self._apply_canon(x, canon_buf)
                canon_buf.copy_(next_buf)
        if x.shape[1] == 1 and not torch.is_grad_enabled() and x.is_cuda:
            sk = _step_kernels()
            if sk is not None and sk.can_triton_step(x, self.hd):
                sg_qkv, sg_m = self.sg.all_deltas(sg_msg) if (self.sg is not None and sg_msg is not None) else (None, None)
                xn1 = self.n1(x)
                qkv_dim = (self.h + 2 * self.g) * self.hd
                if self.agate is not None:
                    both = F.linear(xn1, self._qkva_weight())
                    qkv_in = both[..., :qkv_dim]
                    g_raw = both[..., qkv_dim:]
                    g_bias = self.agate.bias
                else:
                    qkv_in = self.qkv(xn1)
                    g_raw = g_bias = None
                if sg_qkv is not None:
                    qkv_in = qkv_in + sg_qkv.to(qkv_in.dtype)
                q, new = sk.qkv_rope_v_step(
                    qkv_in, cis, self.gq if self.qk else None, self.gk if self.qk else None,
                    v0, self.v_lam, self.h, self.g, self.hd,
                )
                if step_kv is not None:
                    kv_buf, n_bound, row_idx, W = step_kv(new)
                    att_flat = sk.decode_sdpa_gate_step(q, kv_buf, n_bound, g_raw, g_bias, row_idx, W)
                else:
                    kv_win = add(new)
                    if attn_mask is not None:
                        # Derive per-stream `n_bound` from bool mask `(B, 1, 1, W)` if fallback caller didn't pass `step_kv`
                        n_bound = attn_mask[:, 0, 0].sum(-1) - 1
                    else:
                        n_bound = kv_win.shape[2] - 1
                    att_flat = sk.decode_sdpa_gate_step(q, kv_win, n_bound, g_raw, g_bias, None, kv_win.shape[2])
                proj_out = self.proj(att_flat)
                if sg_m is not None and self.sg_pre_norm:
                    x2 = x + proj_out
                    xn2 = self.n2(x2 + sg_m.to(x2.dtype))
                else:
                    x2, xn2 = sk.add_rms_norm_step(x, proj_out, self.n2.w)
                    if sg_m is not None:
                        xn2 = xn2 + sg_m.to(xn2.dtype)
                if self.moe is not None:
                    out = x2 + self.moe(xn2)
                else:
                    fsrc = self._ffn_src()
                    fc_out = fsrc.fc(xn2)
                    h_act = sk.relu2_step(fc_out) if self.act is relu2 else self.act(fc_out)
                    out = x2 + fsrc.out(h_act)
                return (out, new[..., self.hd:]) if keep_v else out
        if x.shape[1] > 1 and not torch.is_grad_enabled() and x.is_cuda and sg_msg is None and attn_mask is None:
            sk = _step_kernels()
            if (sk is not None and sk.can_triton_step(x, self.hd)
                    and cis.device == x.device
                    and cis.numel() in (x.shape[1] * self.hd, x.shape[0] * x.shape[1] * self.hd)
                    and (v0 is None or v0.device == x.device)):
                xn1 = self.n1(x)
                qkv_dim = (self.h + 2 * self.g) * self.hd
                if self.agate is not None:
                    both = F.linear(xn1, self._qkva_weight())
                    qkv_in = both[..., :qkv_dim]
                    g_raw = both[..., qkv_dim:]
                    g_bias = self.agate.bias
                else:
                    qkv_in = self.qkv(xn1)
                    g_raw = g_bias = None
                q, new = sk.qkv_rope_v_prefill(
                    qkv_in, cis, self.gq if self.qk else None, self.gk if self.qk else None,
                    v0, self.v_lam, self.h, self.g, self.hd,
                )
                k, v = add(new).chunk(2, -1)
                mask = causal_lower_right(q.shape[2], k.shape[2])
                att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.g != self.h)
                att_flat = sk.gate_flat_prefill(att, g_raw, g_bias)
                x2, xn2 = sk.add_rms_norm_step(x, self.proj(att_flat), self.n2.w)
                if self.moe is not None:
                    out = x2 + self.moe(xn2)
                else:
                    fsrc = self._ffn_src()
                    out = x2 + fsrc.out(self.act(fsrc.fc(xn2)))
                return (out, new[..., self.hd:]) if keep_v else out
        sg_qkv, sg_m = self.sg.all_deltas(sg_msg) if (self.sg is not None and sg_msg is not None) else (None, None)
        q, new, gate = self.qkv_gate(x, cis, v0, sg_qkv=sg_qkv)
        k, v = add(new).chunk(2, -1)
        n = q.shape[2]
        mask = causal_lower_right(n, k.shape[2]) if n > 1 else attn_mask
        out = self.finish(x, F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.g != self.h), gate, sg_m=sg_m)
        return (out, new[..., self.hd:]) if keep_v else out
