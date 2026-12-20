"""Shared C-extension Triton `CompiledKernel.run` dispatch cache and raw CUDA stream helper."""
from __future__ import annotations

import torch

_CK_CACHE: dict[tuple, tuple] = {}
_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def dev_idx(dev: torch.device) -> int:
    return dev.index if dev.index is not None else torch.cuda.current_device()


def cur_stream(device_index: int) -> int:
    if _GET_RAW_STREAM is not None:
        return _GET_RAW_STREAM(device_index)
    return torch.cuda.current_stream(device_index).cuda_stream


def s_sig(*vals: int) -> int:
    """Stride/int specialization signature matching Triton's `equal_to_1` / `divisible_by_16` guards."""
    acc = 0
    for s in vals:
        acc = (acc << 2) | (2 if s == 1 else (1 if (s & 15) == 0 else 0))
    return acc


def run_ck(key: tuple, jit_fn, gx: int, gy: int, gz: int, stream: int, args: tuple, kwargs: dict):
    """Direct C-extension Triton `CompiledKernel.run` cache (bypasses ~6-10us/call Python JITFunction dispatch)."""
    entry = _CK_CACHE.get(key)
    if entry is not None:
        entry[0](gx, gy, gz, stream, entry[1], entry[2], None, None, None, *args)
        return
    ck = jit_fn[(gx, gy, gz)](*args, **kwargs)
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        _CK_CACHE[key] = (ck.run, ck.function, ck.packed_metadata)
