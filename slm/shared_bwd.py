"""Lightweight shared-backward bucket lifecycle registry for `one_back` / fused accumulators.

Owns ONLY monotonic bucket ID allocation, context-bound GC cleanup (`_DropBucket`),
backward-traversal cleanup via `queue_callback` (preventing stale pushes from leaking
across partial `torch.autograd.grad(..., retain_graph=True)` calls while preserving
full `retain_graph=True` second backwards), and explicit persistent registration for
CUDA-graph-owned buffers (`PreLoopBeyondCGPool`).

Each kernel/module keeps its own `BucketRegistry` instance, payload layout, autograd
`Function`, custom ops, and gradient reduction logic.
"""
import torch


class _DropBucket:
    """Releases a non-persistent bucket on GC if its forward graph is abandoned or freed."""
    __slots__ = ("reg", "bid")

    def __init__(self, reg, bid: int):
        self.reg = reg
        self.bid = bid

    def __del__(self):
        self.reg._drop(self.bid)


class BucketRegistry:
    """Per-mechanism registry of `(bid -> payload)` with safe backward-pass lifecycle."""

    def __init__(self, name: str):
        self.name = name
        self.buckets: dict[int, object] = {}
        self._next_id = 0
        self._armed: set[int] = set()
        self._persistent: set[int] = set()

    def alloc(self, payload):
        """Allocate a context-owned bucket -> `(bid, drop_guard, bid_cpu_tensor)`."""
        bid = self._next_id
        self._next_id += 1
        self.buckets[bid] = payload
        return bid, _DropBucket(self, bid), torch.tensor(bid, dtype=torch.int64, device="cpu")

    def register_persistent(self, payload):
        """Register a long-lived bucket owned externally (e.g., CUDA graph pool) -> `(bid, bid_cpu_tensor)`."""
        bid = self._next_id
        self._next_id += 1
        self._persistent.add(bid)
        self.buckets[bid] = payload
        return bid, torch.tensor(bid, dtype=torch.int64, device="cpu")

    def release_persistent(self, bid: int):
        """Explicitly release a persistent bucket."""
        self._persistent.discard(bid)
        self._armed.discard(bid)
        self.buckets.pop(bid, None)

    def _drop(self, bid: int):
        if bid in self._persistent:
            return
        self._armed.discard(bid)
        self.buckets.pop(bid, None)

    def get(self, bid: int):
        return self.buckets.get(bid)

    def require(self, bid: int):
        payload = self.buckets.get(bid)
        if payload is None:
            raise RuntimeError(f"Missing shared-backward bucket {bid} in {self.name}")
        return payload

    def arm_cleanup(self, bid: int, reset_fn):
        """Ensure `reset_fn(payload)` runs at the end of the current backward traversal even if
        the owning `_Shared*.backward` node was pruned by a partial `torch.autograd.grad` call.
        No-op for persistent (CUDA-graph-owned) buckets or if already armed this traversal."""
        if bid in self._persistent or bid in self._armed:
            return
        self._armed.add(bid)

        def _on_bwd_end():
            self._armed.discard(bid)
            payload = self.buckets.get(bid)
            if payload is not None:
                reset_fn(payload)

        torch.autograd.Variable._execution_engine.queue_callback(_on_bwd_end)
