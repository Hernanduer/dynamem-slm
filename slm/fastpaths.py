"""Zero-overhead opt-in fast-path dispatch telemetry and silent-fallback guard.

Design constraints:
- Never place Python counters, logging, or `.item()` calls inside `torch.compile`d
  or CUDA-graph-captured bodies. Hooks live exclusively at eager outer dispatch
  boundaries (`SLM.forward`, `_thin_go`, `beyond`, `try_beyond_pre_cg`,
  `try_rows_tail_cg`, and non-compiling `_Top.forward`), gated on `_ACTIVE is not None`.
- Distinguishes expected/data-dependent exclusions (e.g., `K > 127`, `E > 512`,
  `U > 24576`, `empty`, or deliberate pre-loop exclusion of `rows_tail_cg`) from
  unexpected architectural fallbacks so real regressions emit a clear warning.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


class FastPathTrace:
    """Records eager fast-path routing decisions for one or more micro-batches."""

    def __init__(self):
        self.events: dict[str, list[tuple[str, dict]]] = {}

    def record(self, path: str, status: str, **info):
        self.events.setdefault(path, []).append((status, info))

    def last(self, path: str):
        ev = self.events.get(path)
        return ev[-1] if ev else None

    def statuses(self, path: str) -> list[str]:
        return [s for s, _ in self.events.get(path, ())]

    def warnings(self, model) -> list[str]:
        """Return warnings for unexpected fast-path fallbacks given `model`'s config/flags."""
        warns = []
        c = model.c
        on_cuda = next(model.parameters()).is_cuda
        if not on_cuda:
            return warns

        # 1. PreLoopBeyondCGPool expected on forced mem_pre_loop=True, near=False CUDA runs
        if c.mem_pre_loop and not c.near and getattr(model, "beyond_cg", False):
            for status, info in self.events.get("beyond_pre_cg", ()):
                if status == "fallback":
                    warns.append(f"beyond_pre_cg unexpected fallback ({info.get('reason', 'unknown')}) {info}")

        # 2. Thin frozen shared KV expected on n_loop >= 3, (thin_ckpt or thin_compact_kv), one_back=True
        if c.n_loop >= 3 and (getattr(model, "thin_ckpt", False) or getattr(model, "thin_compact_kv", False)) and model.mem.one_back:
            for status, info in self.events.get("thin_frozen", ()):
                if status == "fallback":
                    warns.append(f"thin_frozen unexpected fallback ({info.get('reason', 'unknown')}) {info}")

        # 3. Rows SDPA shared expected on indexed beyond/tail when one_back=True
        if model.mem.one_back:
            for status, info in self.events.get("rows_shared", ()):
                if status == "indexed_unshared":
                    warns.append(f"rows_shared fell back to unshared indexed SDPA {info}")

        # 4. FP32 Top-K expected to use tiled Triton kernel when expand >= 4096 and active + 1 in [1, 64]
        from . import memory as smem
        if smem.TRITON and smem.TOP_BLOCK > 0 and c.expand >= 4096 and (c.active + 1) <= 64:
            for status, info in self.events.get("top_fp32", ()):
                if status == "torch_fallback":
                    warns.append(f"top_fp32 fell back to PyTorch topk (mbtopk) {info}")

        # 5. one_back handles
        if model.mem.one_back:
            for status, info in self.events.get("one_back", ()):
                if status == "active" and info.get("seen") is False and info.get("seen_grad"):
                    warns.append(f"one_back did not attach shared handle to seen {info}")
                if status == "active" and info.get("has_sets") and info.get("sets") is False and info.get("sets_grad"):
                    warns.append(f"one_back did not attach shared handle to Loaded.compact {info}")
        return warns

    def format(self, label: str = "") -> str:
        header = f"fastpaths [{label}]:" if label else "fastpaths:"
        lines = [header]
        order = ("beyond_pre_cg", "beyond_cg", "rows_tail_cg", "thin_frozen", "rows_shared", "top_fp32", "one_back")
        seen_keys = set()
        for key in (*order, *self.events.keys()):
            if key in seen_keys or key not in self.events:
                continue
            seen_keys.add(key)
            evs = self.events[key]
            status, info = evs[-1]
            # Collapse repeated calls cleanly while keeping last details
            extra = " ".join(f"{k}={v}" for k, v in info.items())
            cnt = f" (n={len(evs)})" if len(evs) > 1 else ""
            lines.append(f"  {key:15s} {status:16s}{cnt}" + (f"  {extra}" if extra else ""))
        return "\n".join(lines)


_ACTIVE: FastPathTrace | None = None


@contextmanager
def capture():
    """Context manager enabling eager fast-path dispatch telemetry for its scope."""
    global _ACTIVE
    prev = _ACTIVE
    trace = FastPathTrace()
    _ACTIVE = trace
    try:
        yield trace
    finally:
        _ACTIVE = prev


def note(path: str, status: str, **info):
    """Record a fast-path dispatch event if a `capture()` scope is active (never inside `torch.compile`)."""
    t = _ACTIVE
    if t is not None and not torch.compiler.is_compiling():
        t.record(path, status, **info)


def describe_config(model) -> str:
    """One-line startup capability summary for `train.py` (zero GPU work)."""
    from . import memory as smem
    c = model.c
    tk = smem._topk_kernels() if smem.TRITON else None
    k_top = c.active + 1
    fp32_topk = (
        f"tiled(block={min(smem.TOP_BLOCK, max(512, (2048 * 8192) // max(c.expand, 8192)))},K={c.expand},k={k_top})"
        if (tk is not None and smem.TOP_BLOCK > 0 and k_top <= 64 and c.expand in (8192, 16384, 32768))
        else "untiled/torch"
    )
    cg_mode = (
        "PreLoopBeyondCGPool"
        if (c.mem_pre_loop and not c.near and getattr(model, "beyond_cg", False))
        else ("BeyondCGPool" if (not c.mem_pre_loop and getattr(model, "beyond_cg", False)) else "off")
    )
    thin_kv = "frozen_shared" if (c.n_loop >= 3 and (getattr(model, "thin_ckpt", False) or getattr(model, "thin_compact_kv", False)) and model.mem.one_back) else "plain"
    return (
        f"fastpaths config: cg={cg_mode}, thin_kv={thin_kv}, "
        f"one_back={model.mem.one_back}, top_fp32={fp32_topk}"
    )
