"""The overlay memory, `SLM.mem` of `slm.model` (registered there as `mem`, so a checkpoint's keys are those of before):
`Overlay`, which owns addressing (`query`, `code`), recall (`read`, `pick`, `out`) and consolidation (`consolidate`,
`plan`, `write`); the memory sets as training loads them (`Loaded`, `compact_sets`); the memory of `SLM.step`, a token
a call (`Pending`); and the custom autograd operations the memory uses (`_Top`, `_Shared`).
Moved here from slm/model.py (20 November: docs/reviews/2026-11-20-cleanup-astra.md, item 1); every name is still
importable from `slm.model`."""
import functools
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from .layers import QK_TOP, RMSNorm, _flash_on, rope, wide
from .shared_bwd import BucketRegistry
from .tok import PAD, VOCAB

# Triton kernel switch (SLM_TRITON=0 in the environment disables Triton kernels; tests toggle `slm.memory.TRITON`).
TRITON = os.environ.get("SLM_TRITON", "1") != "0"
_HAS_TRITON = None
_TOPK_KERNELS = None  # slm.topk_kernel once imported, False without Triton
_LEX_KERNELS = None  # slm.lex_kernel once imported, False without Triton
_WRITE_KERNELS = None  # slm.write_kernel once imported, False without Triton


def _topk_kernels():
    global _TOPK_KERNELS
    if not TRITON:
        return None
    if _TOPK_KERNELS is None:
        try:
            from . import topk_kernel
        except ImportError:
            topk_kernel = False
        _TOPK_KERNELS = topk_kernel
    return _TOPK_KERNELS or None


def _write_kernels():
    global _WRITE_KERNELS
    if not TRITON:
        return None
    if _WRITE_KERNELS is None:
        try:
            from . import write_kernel
        except ImportError:
            write_kernel = False
        _WRITE_KERNELS = write_kernel
    return _WRITE_KERNELS or None


def _lex_kernels():
    global _LEX_KERNELS
    if not TRITON:
        return None
    if _LEX_KERNELS is None:
        try:
            from . import lex_kernel
        except ImportError:
            lex_kernel = False
        _LEX_KERNELS = lex_kernel
    return _LEX_KERNELS or None


def on_triton(t):
    """Whether Triton kernels can run for tensors like `t` (`t.is_cuda`, `TRITON`, and `triton` importable)."""
    global _HAS_TRITON
    if not (t.is_cuda and TRITON):
        return False
    if _HAS_TRITON is None:
        try:
            import triton  # noqa: F401
            _HAS_TRITON = True
        except ImportError:
            _HAS_TRITON = False
    return _HAS_TRITON


def exact(f):
    """Run a memory method in full precision even when the caller is in 16-bit autocast, unless
    the overlay has been told that half precision will do (`half`). Each wrapper gets a distinct
    code object so TorchDynamo does not pool separate compiled methods into one recompile limit."""
    @functools.wraps(f)
    def run(self, *args, **kw):
        if self.half:
            return f(self, *args, **kw)
        with torch.autocast("cuda", enabled=False):
            return f(self, *args, **kw)
    run.__code__ = run.__code__.replace(co_name=f"exact_{f.__name__}")
    return run


TOP_BLOCK = 4096  # row-tile `_Top.forward` into an L2-resident (TOP_BLOCK, K) bf16 buffer (32 MiB @ K=4096; 0 = dense)
TOP_MEM_ELEMS = 4096 * 4096  # element budget per `_Top` tile (raised on high-L2/high-VRAM GPUs in `train.configure_model`)


class _Top(torch.autograd.Function):
    """(q @ R.T).topk(k), with a backward that reads only the k chosen rows of R. The plain one
    scatters the gradient into a (.., keys) tensor that is nearly all zeros and multiplies it by
    the whole of R, which was a sixth of a training step's arithmetic."""

    @staticmethod
    def forward(ctx, q, R, k):
        tk = _TOPK_KERNELS if (q.is_cuda and TRITON) else None
        tb = TOP_BLOCK
        if tb > 0 and tk and tk.can_triton_top_tiled(q, R, k):
            K_r = int(R.shape[0])
            blk = min(tb, max(512, TOP_MEM_ELEMS // max(K_r, 4096)))
            top, idx = tk.top_tiled_bf16(q, R, k, blk)
        elif tb > 0 and tk and tk.can_triton_top_tiled_fp32(q, R, k):
            K_r = int(R.shape[0])
            blk = min(tb, max(512, (2048 * 8192) // max(K_r, 8192)))
            top, idx = tk.top_tiled_fp32(q, R, k, blk)
            from . import fastpaths as _fp
            if _fp._ACTIVE is not None and not torch.compiler.is_compiling():
                _fp.note("top_fp32", "tiled", N=int(q.shape[0]), K=int(R.shape[0]), k=int(k), block=int(blk))
        else:
            scores = q @ R.T
            if tk and tk.can_triton_topk(scores, k):
                top, idx = tk.topk_bf16(scores, k)
            elif tk and tk.can_triton_topk_fp32(scores, k):
                top, idx = tk.topk_fp32(scores, k)
                from . import fastpaths as _fp
                if _fp._ACTIVE is not None and not torch.compiler.is_compiling():
                    _fp.note("top_fp32", "triton_untiled", N=int(q.shape[0]), K=int(R.shape[0]), k=int(k))
            else:
                top, idx = scores.topk(k, dim=-1)
                if q.is_cuda and q.dtype == torch.float32:
                    from . import fastpaths as _fp
                    if _fp._ACTIVE is not None and not torch.compiler.is_compiling():
                        _fp.note("top_fp32", "torch_fallback", N=int(q.shape[0]), K=int(R.shape[0]), k=int(k))
        ctx.save_for_backward(idx, R)
        ctx.dtype = q.dtype
        ctx.mark_non_differentiable(idx)
        return top, idx

    @staticmethod
    def backward(ctx, g, _):
        idx, R = ctx.saved_tensors
        k = idx.shape[-1]
        back = F.embedding_bag(idx.reshape(-1, k), R.to(g.dtype), per_sample_weights=g.reshape(-1, k).contiguous(), mode="sum")
        return back.view(*idx.shape[:-1], R.shape[1]).to(ctx.dtype), None, None


class _Lay(torch.autograd.Function):
    """t (B, n, ...) -> its n slices along dim 1 (`Overlay.plan`'s chunks), each a tensor of its own: contiguous, at no
    offset, not a view, as `clone` makes them, the values copied as they are. Made with two copies whatever n is (the slices
    laid end to end, then all copied out at once: `_foreach_copy_`, one launch on the card) in place of n `clone`s, a launch
    each (128 a step at 4,096 tokens a row: a third review of the speed, item E, 20 November). The gradient comes back as
    unbind's: the slices' gradients stacked on dim 1, those not given zero (in training the last chunk's, which `SLM.forward`
    does not write: zeros made here, not left to autograd)."""

    @staticmethod
    def forward(ctx, t):
        parts = t.transpose(0, 1).contiguous().unbind(0)
        out = [torch.empty_like(p, memory_format=torch.contiguous_format) for p in parts]
        torch._foreach_copy_(out, parts)
        ctx.set_materialize_grads(False)
        return tuple(out)

    @staticmethod
    def backward(ctx, *grads):
        like = next((g for g in grads if g is not None), None)
        return None if like is None else torch.stack([torch.zeros_like(like) if g is None else g for g in grads], 1)


_SHARED_REG = BucketRegistry("slm.memory.shared")
_SHARED_BUCKETS = _SHARED_REG.buckets


@torch.library.custom_op("slm::bag_push", mutates_args=())
def _bag_push(rows: torch.Tensor, val: torch.Tensor, grad: torch.Tensor, bid: torch.Tensor) -> torch.Tensor:
    bid_i = int(bid.item())
    b = _SHARED_REG.get(bid_i)
    if b is not None:
        b.append((rows, val, grad))
        _SHARED_REG.arm_cleanup(bid_i, list.clear)
    return grad.new_zeros(())


@_bag_push.register_fake
def _(rows, val, grad, bid):
    return grad.new_zeros(())


@torch.library.custom_op("slm::bag_hook", mutates_args=())
def _bag_hook(got: torch.Tensor, rows: torch.Tensor, val: torch.Tensor, token: torch.Tensor, bid: torch.Tensor) -> torch.Tensor:
    return got + token


@_bag_hook.register_fake
def _(got, rows, val, token, bid):
    return got + token


def _bag_hook_setup(ctx, inputs, output):
    got, rows, val, token, bid = inputs
    ctx.save_for_backward(rows, val.detach(), bid)


def _bag_hook_bwd(ctx, grad):
    rows, val, bid = ctx.saved_tensors
    tok_g = _bag_push(rows, val, grad, bid)
    return grad, None, None, tok_g, None


_bag_hook.register_autograd(_bag_hook_bwd, setup_context=_bag_hook_setup)


class _Shared(torch.autograd.Function):
    """The table that every read of a training step's overlays shares (`SLM.forward`'s `seen`, all its chunks' overlays laid
    end to end, (L, dv)), with one gradient for all of its reads (`Overlay.shared`).

    Each read (a pass over every token, the read inside a chunk, a compiled `thin_go` pass, or a `beyond` pass) is a plain
    `embedding_bag` of the detached table (computing only `d_val`, zero 100 MB `d_table` allocation) plus `slm::bag_hook`,
    which is traceable under `torch.compile(fullgraph=True)` and records `(rows, val, grad)` in backward. Once every read's
    backward finishes, this function's backward runs ONE `embedding_bag` backward over all reads combined — eliminating ~20
    full 100 MB `aten::fill_` + `aten::add_` passes per Stage-2 task step (~25 ms GPU time, ~200 MB VRAM)."""

    @staticmethod
    def forward(ctx, flat):
        bid, drop, bid_t = _SHARED_REG.alloc([])
        ctx.bid = bid
        ctx._drop = drop
        ctx.save_for_backward(flat)
        return flat.new_zeros(()), bid_t

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _, __):
        (flat,) = ctx.saved_tensors
        bucket = _SHARED_REG.get(ctx.bid)
        if not bucket:
            return None
        items = list(bucket)
        bucket.clear()
        rows = torch.cat([p[0] for p in items])
        val = torch.cat([p[1].to(flat.dtype) for p in items])
        grad = torch.cat([p[2].to(flat.dtype) for p in items])
        with torch.enable_grad():
            table = flat.detach().requires_grad_()
            got = F.embedding_bag(rows, table, per_sample_weights=val, mode="sum")
            return torch.autograd.grad(got, table, grad.to(got.dtype))[0]


class Overlay(nn.Module):
    """Associative memory: an ephemeral overlay dM written during the conversation.

    Read:  r_t = dM z_t, added to the residual stream before the loop blocks. q is the token's
           query; z is its key code, which is q itself or, with `expand`, a sparse expansion of q
           (see `code`). dM is stored transposed, (keys, dv): one row per key unit.
    Write: at a chunk boundary, each token t of the chunk binds the key of the token before it
           (taken on that token's first pass) to value v_t. A later position in a similar context
           then retrieves what followed last time. A learned gate scales each write.
    """

    half = False  # set by training in bf16: the memory's matrix products and top-k may run in 16 bits

    def __init__(self, c):
        super().__init__()
        self.active = c.active
        self.dk = c.dk
        self.dv = c.dv
        self.chunk_gamma = 1.0 - float(getattr(c, "mem_decay", 0.0))
        self.set_decay = float(getattr(c, "set_decay", 0.0))
        if c.expand:  # rebuilt from the seed on every load, so it is neither trained nor stored
            rows = torch.randn(c.expand, c.dk, generator=torch.Generator().manual_seed(0))
            self.register_buffer("R", F.normalize(rows, dim=-1), persistent=False)
        self.norm = RMSNorm(c.d)
        self.q = nn.Linear(c.d, c.dk, bias=False)
        self.v = nn.Linear(c.d, c.dv, bias=False)
        self.o = nn.Linear(c.dv, c.d, bias=False)
        self.gate = nn.Linear(c.d, 1)
        # v19 (`Config.mem_read_heads`): extra parallel read-only dM query heads (zero write gate -> cannot collapse;
        # decoupled from pass-0 write keys so multi-clue questions can query entity + predicate simultaneously).
        self.read_h = getattr(c, "mem_read_heads", 1)
        assert self.read_h >= 1, f"mem_read_heads ({self.read_h}) must be >= 1"
        if self.read_h > 1:
            self.q_extra = nn.Linear(c.d, (self.read_h - 1) * c.dk, bias=False)
            self.o_extra = nn.Linear((self.read_h - 1) * c.dv, c.d, bias=False)
            nn.init.normal_(self.o_extra.weight, std=1e-3)
        self.eta = nn.Parameter(torch.zeros(()))  # write step size = 2 * sigmoid(eta)
        nn.init.constant_(self.gate.bias, -1.0)
        # v17 (`Config.retro_bind`, D230): causal retrospective pointer-gathered binder writing into the same dM.
        # At token t (when a subject/head-noun arrives after an earlier value, e.g. "Born in Miami in 1961, Peter..."
        # or "red fox"), a single causal pointer head attends back over the 2-chunk window to copy v_fwd[j] = mem.v(h[j])
        # and binds it under decoupled query-space key k_retro(h[t]). Covers all 6 permutations of (S, P, V) with
        # identical (K, dv) dM format, zero read-time cost, and exact forward == prefill == step == write_set parity.
        self.retro_d = getattr(c, "retro_bind", 0)
        self.retro_h = getattr(c, "retro_heads", 1) if self.retro_d else 0
        if self.retro_d:
            assert self.retro_d % 8 == 0 and self.retro_d <= 128, f"retro_bind ({self.retro_d}) must be a multiple of 8 <= 128"
            assert self.retro_h >= 1, f"retro_heads ({self.retro_h}) must be >= 1"
            H, dp = self.retro_h, self.retro_d
            self.retro_qp = nn.Linear(c.d, H * dp, bias=False)
            self.retro_kp = nn.Linear(c.d, H * dp, bias=False)
            gain = math.sqrt(QK_TOP / math.sqrt(dp))
            self.retro_gq = nn.Parameter(torch.full((H * dp,), gain))
            self.retro_gk = nn.Parameter(torch.full((H * dp,), gain))
            self.retro_k = nn.Linear(c.d, H * c.dk, bias=False)
            self.retro_g = nn.Linear(c.d, H)
            nn.init.zeros_(self.retro_g.weight)
            nn.init.constant_(self.retro_g.bias, -1.2)

    @exact
    def query(self, x):
        """-> normalised state h, query q, key code z."""
        h = self.norm(x.to(self.q.weight.dtype))
        q = F.normalize(self.q(h), dim=-1)
        return h, q, self.code(q)

    @exact
    def query_extra(self, h):
        """Extra parallel read-only queries (`mem_read_heads > 1`) from normalised state h (..., d)
        -> list of `(q_i, z_i)` for heads 1..read_h-1."""
        qs = F.normalize(self.q_extra(h.to(self.q_extra.weight.dtype)).unflatten(-1, (self.read_h - 1, self.dk)), dim=-1)
        return [(qs[..., i, :], self.code(qs[..., i, :])) for i in range(self.read_h - 1)]

    @exact
    def out_extra(self, q_list, parts_list):
        """Project extra read heads through `o_extra`: parts_list (H-1 lists of (..., dv)) -> (..., d)."""
        vals = [sum(parts_i[1:], parts_i[0]) for parts_i in parts_list]
        return self.o_extra(torch.cat(vals, dim=-1).to(self.o_extra.weight.dtype))

    @exact
    def _w_q_all(self):
        if not (self.training or torch.is_grad_enabled() or torch.compiler.is_compiling()):
            qw, qew = self.q.weight, self.q_extra.weight
            sig = (qw.data_ptr(), qw._version, qew.data_ptr(), qew._version)
            c = getattr(self, "_w_q_cache", None)
            if c is not None and c[0] == sig:
                return c[1]
            w_all = torch.cat((qw, qew), dim=0)
            if c is not None and c[1].shape == w_all.shape and c[1].dtype == w_all.dtype and c[1].device == w_all.device:
                c[1].copy_(w_all)
                self._w_q_cache = (sig, c[1])
                return c[1]
            self._w_q_cache = (sig, w_all)
            return w_all
        return torch.cat((self.q.weight, self.q_extra.weight), dim=0)

    def _w_o_all(self):
        if not (self.training or torch.is_grad_enabled() or torch.compiler.is_compiling()):
            ow, oew = self.o.weight, self.o_extra.weight
            sig = (ow.data_ptr(), ow._version, oew.data_ptr(), oew._version)
            c = getattr(self, "_w_o_cache", None)
            if c is not None and c[0] == sig:
                return c[1]
            w_out = torch.cat((ow, oew), dim=1)
            if c is not None and c[1].shape == w_out.shape and c[1].dtype == w_out.dtype and c[1].device == w_out.device:
                c[1].copy_(w_out)
                self._w_o_cache = (sig, c[1])
                return c[1]
            self._w_o_cache = (sig, w_out)
            return w_out
        return torch.cat((self.o.weight, self.o_extra.weight), dim=1)

    def query_heads(self, x):
        """Fused multi-head query (`mem_read_heads > 1`): 1 GEMM + 1 normalize + 1 `_Top` for ALL H heads at once.
        -> (h, qs (..., H, dk), zs (idx/val each (..., H, active) or tensor (..., H, dk)))."""
        h = self.norm(x.to(self.q.weight.dtype))
        qs = F.normalize(F.linear(h, self._w_q_all()).unflatten(-1, (self.read_h, self.dk)), dim=-1)
        return h, qs, self.code(qs)

    @exact
    def out_heads(self, qs, parts):
        """Fused multi-head output projection (`mem_read_heads > 1`): sums parts (..., H, dv) and runs ONE GEMM `[o, o_extra]`."""
        got = sum(parts[1:], parts[0])
        w_o = self._w_o_all()
        return F.linear(got.flatten(-2).to(w_o.dtype), w_o)

    def recall_heads(self, zs, dM, shared=None, skip_first=False):
        """Fused multi-head `recall`: zs (..., C, H, .), dM (..., keys, dv) -> (..., C, H, dv) in 1 `embedding_bag`.
        When `skip_first=True` and `dM` is 4D `(B, n, keys, dv)` with exact-zero chunk 0 (`seen[:, 0]`), skips chunk 0."""
        if not isinstance(zs, tuple):
            return (zs.flatten(-3, -2).to(dM.dtype) @ dM).view(*zs.shape[:-1], dM.shape[-1])
        idx, val = zs
        keys, dv = dM.shape[-2:]
        if skip_first and dM.ndim == 4:
            B, n = dM.shape[:2]
            if n == 1:
                return val.new_zeros(*val.shape[:-1], dv, dtype=dM.dtype)
            idt = torch.int32 if (idx.dtype == torch.int32 and B * n * keys < (1 << 30)) else torch.int64
            ov = (torch.arange(B, device=idx.device, dtype=idt)[:, None] * n
                  + torch.arange(1, n, device=idx.device, dtype=idt)[None, :]).view(B, n - 1, 1, 1) * keys
            rows = (idx[:, 1:].to(idt).flatten(-3, -2) + ov).flatten(0, -2)
            v1 = val[:, 1:].flatten(-3, -2).flatten(0, -2)
            got1 = self.bag(rows, dM.reshape(-1, dv), v1, shared).view(B, n - 1, *val.shape[2:-1], dv)
            return torch.cat((got1.new_zeros(B, 1, *val.shape[2:-1], dv), got1), dim=1)
        n_ov = dM.numel() // (keys * dv)
        idt = torch.int32 if (idx.dtype == torch.int32 and n_ov * keys < (1 << 30)) else torch.int64
        first = torch.arange(n_ov, device=idx.device, dtype=idt).view(*dM.shape[:-2], 1, 1) * keys
        got = self.bag((idx.to(idt).flatten(-3, -2) + first).flatten(0, -2), dM.reshape(-1, dv), val.flatten(-3, -2).flatten(0, -2), shared)
        return got.view(*val.shape[:-1], dv)

    def picked_heads(self, zs, dM, own, shared=None):
        """Fused multi-head `picked`: zs (K, H, .), dM (N, keys, dv), own (K,) -> (K, H, dv) in 1 `embedding_bag`."""
        if isinstance(zs, tuple):
            (idx, val), (keys, dv) = zs, dM.shape[-2:]
            K, H, _ = idx.shape
            idt = torch.int32 if (idx.dtype == torch.int32 and dM.shape[0] * keys < (1 << 30)) else torch.int64
            rows = (idx.to(idt) + own.to(idt)[:, None, None] * keys).flatten(0, 1)
            return self.bag(rows, dM.reshape(-1, dv), val.flatten(0, 1), shared).view(K, H, dv)
        return zs.to(dM.dtype) @ dM[own]

    def code(self, q):
        """Key code of a query. With `expand`, q is projected through a fixed random matrix and only
        the `active` strongest units stay on. Similar queries still share units, unrelated ones
        almost never do, so the overlay gets many more usable key directions at no parameter cost.
        An expanded code is kept sparse, as (unit indices, unit weights), each (..., active).
        """
        if not hasattr(self, "R"):
            return q
        if q.is_cuda and _TOPK_KERNELS is None:
            _topk_kernels()
        top, idx = _Top.apply(q, self.R, self.active + 1)
        on = top[..., :-1] - top[..., -1:]  # height above the strongest unit left off: continuous in q
        return idx[..., :-1], F.normalize(on, dim=-1)

    @staticmethod
    def each(z, f):
        """Apply a reshaping f to a key code, whichever form it has."""
        return tuple(f(part) for part in z) if isinstance(z, tuple) else f(z)

    def dense(self, z):
        """A key code as a vector over the whole key space."""
        if not isinstance(z, tuple):
            return z
        idx, val = z
        return val.new_zeros(*val.shape[:-1], len(self.R)).scatter(-1, idx.long(), val)

    def recall(self, z, dM, shared=None):
        """dM z. z: codes (..., C, .); dM: (..., keys, dv), one overlay per leading index -> (..., C, dv).

        A sparse code only touches its `active` rows of dM, so this is a weighted row lookup: all
        the overlays are laid end to end as one table and each code indexes into its own.
        shared: dM is the table of `shared` (`_Shared`): its gradient is made once, for all its reads.
        """
        if not isinstance(z, tuple):
            return z.to(dM.dtype) @ dM
        idx, val = z
        keys, dv = dM.shape[-2:]
        n_ov = dM.numel() // (keys * dv)
        idt = torch.int32 if (idx.dtype == torch.int32 and n_ov * keys < (1 << 30)) else torch.int64
        first = torch.arange(n_ov, device=idx.device, dtype=idt).view(*dM.shape[:-2], 1, 1) * keys
        got = self.bag((idx.to(idt) + first).flatten(0, -2), dM.reshape(-1, dv), val.flatten(0, -2), shared)
        return got.view(*val.shape[:-1], dv)

    one_back = False  # set by training (train.py --one-back): every read of a step's overlays has one backward (`_Shared`)

    def shared(self, seen):
        """With `one_back`, where gradients are taken: the overlays `seen` as one table whose reads share one backward
        (`_Shared`, traceable inside `torch.compile(fullgraph=True)`) -> `(token, bid_cpu_scalar)`; else None."""
        if not (self.one_back and torch.is_grad_enabled() and seen.requires_grad):
            return None
        return _Shared.apply(seen.reshape(-1, seen.shape[-1]))

    @staticmethod
    def bag(rows, table, val, shared=None):
        """embedding_bag(rows, table, val): the read every `recall` and `picked` is; with `shared` (`Overlay.shared`) the
        table's gradient is left to `_Shared` via `slm::bag_hook` (compatible with `torch.compile(fullgraph=True)`)."""
        val = val if val.dtype == table.dtype else val.to(table.dtype)
        if shared is None:
            return F.embedding_bag(rows, table, per_sample_weights=val, mode="sum")
        token, bid = shared
        got = F.embedding_bag(rows, table.detach(), per_sample_weights=val, mode="sum")
        return _bag_hook(got, rows, val, token, bid)

    @exact
    def read(self, q, z, dM):
        got = self.recall(z, dM)
        return self.o(got.to(self.o.weight.dtype))

    @exact
    def pick(self, q, z, dM, own):
        """`read` for single tokens, each with an overlay of its own among dM (N, keys, dv):
        q (K, dk), codes (K, .), own (K,) which overlay -> (K, d)."""
        got = self.picked(z, dM, own)
        return self.o(got.to(self.o.weight.dtype))

    def picked(self, z, dM, own, shared=None):
        """`pick`'s read of the overlays, before `o`: (K, dv). shared: as `recall` takes it."""
        if isinstance(z, tuple):  # the overlays laid end to end as one table (`recall`)
            (idx, val), (keys, dv) = z, dM.shape[-2:]
            idt = torch.int32 if (idx.dtype == torch.int32 and dM.shape[0] * keys < (1 << 30)) else torch.int64
            return self.bag(idx.to(idt) + own.to(idt)[:, None] * keys, dM.reshape(-1, dv), val, shared)
        return (z.to(dM.dtype)[:, None] @ dM[own])[:, 0]

    @exact
    def out(self, q, parts):
        """`read` of several reads at once: what a token reads from the overlay and the sets loaded in its chunk,
        (..., dv) each, summed before the one output layer `o`."""
        got = sum(parts[1:], parts[0])
        return self.o(got.to(self.o.weight.dtype))

    fast_crowd = False  # set by training (train.py): `crowding` as one sum a key

    def crowding(self, idx, val, g):
        """How crowded the key direction of each write of a chunk is: sum_s |z_t . z_s| g_s over the
        chunk's writes s, and at least 1. idx, val (N, C, active): the sparse codes; g (N, C, 1):
        the write gates. -> (N, C, 1).

        As written first, the codes are laid out as an (N, keys, C) table, a column a token,
        and every token reads its rows of it: active * C numbers a token, and the table.
        `fast_crowd` regroups the sum. A code's weights are not negative (`code`: heights above
        the strongest unit left off), so no overlap z_t . z_s is, and the sum is z_t . b with
        b = sum_s g_s z_s: the gated writes are added into the keys' bins once, and a token
        reads its `active` bins. The same numbers to rounding (tests/test_core.py holds the two
        against each other), 2% more tokens a second in training and half a gigabyte less
        (17 November, proposed by a review). Training uses it from 18 November, as the runs
        from the frozen copies did with `--fast-crowd`; scoring keeps the table, so that no
        score of an earlier checkpoint moves by a rounding."""
        N, C, A = idx.shape
        if self.fast_crowd or (N * len(self.R) * C > (1 << 26)):
            flat, w = idx.flatten(1).long(), wide(val)
            bins = w.new_zeros(N, len(self.R)).scatter_add(1, flat, (w * wide(g)).flatten(1))
            return (bins.gather(1, flat).view(N, C, A) * w).sum(-1, keepdim=True).clamp(min=1.0)
        codes = val.new_zeros(N, len(self.R), C).scatter(1, idx.long().transpose(1, 2), val.transpose(1, 2))  # one column per token
        # recall gives z z^T. In 32 bits or more, as the short form: g is in 32 (`record`), and in a model cast to 16 bits without
        # autocast the product of the two failed (20 November, evening: a review of the second review's changes, finding 1)
        return (wide(self.recall((idx, val), codes)).abs() @ wide(g)).clamp(min=1.0)

    def record(self, h, valid):
        """What a token would write: its value, and a gate that is shut on padding."""
        return self.v(h), torch.sigmoid(wide(self.gate(h))) * valid[..., None]  # (in 32 bits: in 16 a logit of 6.5 was a gate of 1, with no gradient)

    def _retro_qk(self, h, cis_r, out_dtype):
        """Retrospective pointer queries & keys with QK-norm + RoPE: h (B, L, d) -> qp, kp (B, H, L, retro_d)."""
        B, L, _ = h.shape
        H, dp = self.retro_h, self.retro_d
        w_qkp = torch.cat((self.retro_qp.weight, self.retro_kp.weight), dim=0)
        q_raw, k_raw = wide(F.linear(h, w_qkp)).chunk(2, dim=-1)
        qp = F.rms_norm(q_raw.view(B, L, H, dp), (dp,), eps=1e-6) * wide(self.retro_gq).view(H, dp)
        kp = F.rms_norm(k_raw.view(B, L, H, dp), (dp,), eps=1e-6) * wide(self.retro_gk).view(H, dp)
        cos, sin = cis_r[:, 0, 0].unbind(-1)  # (L, retro_d // 2)
        c_, s_ = cos[None, :, None, :], sin[None, :, None, :]
        qa, qb = qp.unflatten(-1, (-1, 2)).unbind(-1)
        ka, kb = kp.unflatten(-1, (-1, 2)).unbind(-1)
        qp = torch.stack((qa * c_ - qb * s_, qa * s_ + qb * c_), -1).flatten(-2).to(out_dtype).transpose(1, 2)
        kp = torch.stack((ka * c_ - kb * s_, ka * s_ + kb * c_), -1).flatten(-2).to(out_dtype).transpose(1, 2)
        return qp, kp

    def _retro_sdpa(self, qp, kp, v_f, C):
        """2-chunk causal sliding-window SDPA matching `Block._sdpa`: qp, kp (B, H, T, dp), v_f (B, 1, T, dv) -> (B, H, T, dv)."""
        B, H, T, dp = qp.shape
        n = T // C
        vf_h = v_f.expand(-1, H, -1, -1) if v_f.shape[1] == 1 and H > 1 else v_f
        qp_c, kp_c, vf_c = qp.unflatten(2, (n, C)), kp.unflatten(2, (n, C)), vf_h.unflatten(2, (n, C))
        att = F.scaled_dot_product_attention(qp_c[:, :, 0], kp_c[:, :, 0], vf_c[:, :, 0], is_causal=True)[:, :, None]
        if n > 1:
            qr = qp_c[:, :, 1:].transpose(1, 2).flatten(0, 1)  # (B*(n-1), H, C, dp)
            kr = torch.cat((kp_c[:, :, :-1], kp_c[:, :, 1:]), 3).transpose(1, 2).flatten(0, 1)  # (B*(n-1), H, 2C, dp)
            vr = torch.cat((vf_c[:, :, :-1], vf_c[:, :, 1:]), 3).transpose(1, 2).flatten(0, 1)  # (B*(n-1), H, 2C, dv)
            if qr.is_cuda and qr.dtype in (torch.float16, torch.bfloat16) and dp == self.dv and dp % 8 == 0 and dp <= 128 \
                    and torch.cuda.get_device_properties(qr.device).major >= 8 and _flash_on():
                rest = torch.ops.aten._scaled_dot_product_flash_attention(qr, kr, vr, 0.0, is_causal=True, scale=1 / math.sqrt(dp))[0]
            elif torch.compiler.is_compiling():
                bias = torch.arange(2 * C, device=qp.device) - C <= torch.arange(C, device=qp.device)[:, None]
                rest = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=bias)
            else:
                rest = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=causal_lower_right(C, 2 * C))
            att = torch.cat((att, rest.unflatten(0, (B, n - 1)).transpose(1, 2)), 2)
        return att.flatten(2, 3)

    @exact
    def retro_record(self, h, v_f, valid, cis_r, C):
        """Batched (`forward`, `write_set`) retrospective pointer-gathered writes -> (kq_r, kz_r, v_r, g_r) laid out as (B, T*H, ...)."""
        B, T, _ = h.shape
        H = self.retro_h
        qp, kp = self._retro_qk(h, cis_r, v_f.dtype)
        v_r = self._retro_sdpa(qp, kp, v_f[:, None], C).transpose(1, 2).flatten(1, 2)
        kq_r = F.normalize(self.retro_k(h).view(B, T, H, self.dk), dim=-1).flatten(1, 2)
        kz_r = self.code(kq_r)
        g_r = (torch.sigmoid(wide(self.retro_g(h))) * valid[..., None]).flatten(1, 2).unsqueeze(-1)
        return kq_r, kz_r, v_r, g_r

    @exact
    def retro_step(self, h, v_f, valid, cis_r, kv_buf, n):
        """Streaming (`step`, `prefill`) retrospective pointer-gathered writes over 2-chunk ring buffer `kv_buf`.
        -> ((kq_r, kz_r, v_r, g_r), n + L)."""
        B, L, _ = h.shape
        H = self.retro_h
        qp, kp = self._retro_qk(h, cis_r, v_f.dtype)
        vf_h = v_f[:, None].expand(-1, H, -1, -1) if H > 1 else v_f[:, None]
        kv_buf[:, :, n:n + L] = torch.cat((kp, vf_h), -1).to(kv_buf.dtype)
        k_all, v_all = kv_buf[:, :, :n + L].to(qp.dtype).split((self.retro_d, self.dv), dim=-1)
        if L == 1:
            att = F.scaled_dot_product_attention(qp, k_all, v_all)
        elif n == 0:
            att = F.scaled_dot_product_attention(qp, k_all, v_all, is_causal=True)
        else:
            mask = torch.arange(n + L, device=qp.device) <= n + torch.arange(L, device=qp.device)[:, None]
            att = F.scaled_dot_product_attention(qp, k_all, v_all, attn_mask=mask)
        v_r = att.transpose(1, 2).flatten(1, 2)
        kq_r = F.normalize(self.retro_k(h).view(B, L, H, self.dk), dim=-1).flatten(1, 2)
        kz_r = self.code(kq_r)
        g_r = (torch.sigmoid(wide(self.retro_g(h))) * valid[..., None]).flatten(1, 2).unsqueeze(-1)
        return (kq_r, kz_r, v_r, g_r), n + L

    @staticmethod
    def join_writes(fwd, retro, dim):
        """Concatenate forward and retrospective write tuples `(kq, kz, v, g)` along `dim`."""
        kq, kz, v, g = fwd
        rkq, rkz, rv, rg = retro
        kz_j = tuple(torch.cat((a, b), dim) for a, b in zip(kz, rkz)) if isinstance(kz, tuple) else torch.cat((kz, rkz), dim)
        return torch.cat((kq, rkq), dim), kz_j, torch.cat((v, rv), dim), torch.cat((g, rg), dim)

    @exact
    def consolidate(self, dM, q, z, v, g):
        """One preconditioned delta-rule step on sum_t g_t |v_t - dM z_t|^2, for the write keys (q, z) of one chunk."""
        back = self.recall(z, dM)
        err = v - back
        if not isinstance(z, tuple):  # (the step's sums in 32 bits or more, as `crowding` takes them, and the step in z's type)
            crowd = (wide(z @ z.transpose(1, 2)).abs() @ wide(g)).clamp(min=1.0)
            return dM + z.transpose(1, 2).to(dM.dtype) @ (2 * torch.sigmoid(wide(self.eta)) * wide(g) / crowd * err).to(dM.dtype)
        idx, val = z  # (B, C, active)
        (B, K, dv), C = dM.shape, idx.shape[1]
        crowd = self.crowding(idx, val, g)
        step = 2 * torch.sigmoid(self.eta) * g / crowd * err
        rdt = torch.int32 if (idx.dtype == torch.int32 and B * K < (1 << 30)) else torch.int64
        rows = idx.to(rdt) + torch.arange(B, device=idx.device, dtype=rdt).view(B, 1, 1) * K
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        return dM.reshape(B * K, dv).index_add(0, rows.flatten(), add).view(B, K, dv)

    @exact
    def _plan_core(self, idx, val, g):
        """Crowding + step scale + flat overlay row offsets for `plan`: compiled as `SLM.quick_plan` during training."""
        (B, n, C, _), K = idx.shape, len(self.R)
        one = lambda t: t.flatten(0, 1)  # every chunk a batch entry of its own
        crowd = self.crowding(one(idx), one(val), one(g))
        scale = (2 * torch.sigmoid(self.eta) * one(g) / crowd).unflatten(0, (B, n))
        rdt = torch.int32 if (idx.dtype == torch.int32 and B * K < (1 << 30)) else torch.int64
        rows = idx.to(rdt) + torch.arange(B, device=idx.device, dtype=rdt).view(B, 1, 1, 1) * K  # in the overlays laid end to end
        return rows, scale

    @exact
    def plan(self, q, z, v, g, quick=None):
        """`consolidate` for all chunks of a conversation, precomputing crowding, step scale, and flat row offsets."""
        idx, val = z
        n = idx.shape[1]
        rows, scale = (quick if quick is not None else self._plan_core)(idx, val, g)
        lay = _Lay.apply
        return list(zip(*map(lay, (rows, val)), (None,) * n, *map(lay, (v, scale))))

    @exact
    def write(self, dM, rows, val, slow, v, scale, keep=False):
        """One chunk's writes into dM (B, keys, dv), from what `plan` prepared: `consolidate`. keep: -> the overlay written and
        what the chunk's keys read from dM (B, C, dv), `recall`'s numbers (the same embedding_bag a token: `written_back`)."""
        B, K, dv = dM.shape
        laid = dM.reshape(B * K, dv)
        back = F.embedding_bag(rows.flatten(0, 1), laid, per_sample_weights=val.flatten(0, 1).to(laid.dtype), mode="sum").view(B, -1, dv)
        step = scale * (v - (back if slow is None else slow + back))
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        new = laid.index_add(0, rows.flatten(), add).view(B, K, dv)
        return (new, back) if keep else new

    @exact
    def write_gathered(self, dM, rows, val, slow, v, scale, keep=False):
        """`write`, its read of the overlay a gather and a sum in place of embedding_bag (products and sum in 32 bits or more,
        as embedding_bag adds them): for the compiled chunk write of training (`SLM.compile_conv`: `quick_write`). Uses fused
        Triton `slm::write_delta_fwd` on fp32 CUDA overlays to fuse back/step/atomic_add without intermediate add buffers."""
        wk = _write_kernels()
        if wk is not None and wk.can_triton_write(dM, rows, val, v, scale, slow):
            return wk.write_delta_triton(dM, rows, val, slow, v, scale, first=False, keep=keep)
        B, K, dv = dM.shape
        laid = dM.reshape(B * K, dv)
        wide_ = torch.promote_types(laid.dtype, torch.float32)
        back = (laid[rows.flatten()].view(*rows.shape, dv).to(wide_) * val.to(wide_)[..., None]).sum(-2).to(laid.dtype)
        step = scale * (v - (back if slow is None else slow + back))
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        new = laid.index_add(0, rows.flatten(), add).view(B, K, dv)
        return (new, back) if keep else new

    @exact
    def write_first(self, dM, rows, val, slow, v, scale, keep=False):
        """`write` into an overlay that is all zeros (dM a fresh `new_zeros`: a conversation's first chunk with no set loaded in
        it, a set's first chunk): its keys read back nothing, so it is not read, the zero standing for what they read. The
        same numbers as `write` and `write_gathered`. In training it also keeps that overlay, which needs no gradient, from
        `quick_write`, which then sees one kind (20 November, a review's part 1, item 1: it was compiled for both kinds).
        Added in place a batch row at a time (`scatter_add`, each row's own keys), not into the overlays laid end to end, so
        that what it gives is not a view: `quick_write`'s next call takes it as it takes its own result and a loaded set's, not
        compiled again for a view (20 November, evening: a review of the changes, finding 3). The same sums in the same order.
        keep: as `write`'s, what the keys read a (B, C, dv) of zeros, as a read of the zeros gives."""
        B, K, dv = dM.shape
        back = dM.new_zeros(1)  # (what the keys would read, broadcast: the types promote as with the read)
        step = scale * (v - (back if slow is None else slow + back))
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(1, 2).to(dM.dtype)        # (B, C * active, dv)
        keys = (rows.long() - torch.arange(B, device=rows.device).view(B, 1, 1) * K).flatten(1)  # each row's own keys, (B, C * active)
        new = dM.scatter_add(1, keys[..., None].expand(-1, -1, dv), add)
        return (new, dM.new_zeros(B, rows.shape[1], dv)) if keep else new

    @exact
    def write_first_gathered(self, dM, rows, val, slow, v, scale, keep=False):
        """Compiled training `write_first` (`SLM.quick_write_first`): fused Triton `slm::write_delta_fwd` on fp32 CUDA overlays."""
        wk = _write_kernels()
        if wk is not None and wk.can_triton_write(dM, rows, val, v, scale, slow):
            return wk.write_delta_triton(dM, rows, val, slow, v, scale, first=True, keep=keep)
        B, K, dv = dM.shape
        back = dM.new_zeros(1)
        step = scale * (v - (back if slow is None else slow + back))
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        new = dM.reshape(B * K, dv).index_add(0, rows.flatten(), add).view(B, K, dv)
        return (new, dM.new_zeros(B, rows.shape[1], dv)) if keep else new

    @exact
    def write_gathered_ng(self, dM, rows, val, slow, v, scale):
        """In-place no_grad `write_gathered` for checkpoint forward inside `SLM._write_set_pair` (zero `dM` copy)."""
        wk = _write_kernels()
        if wk is not None and not torch.is_grad_enabled() and dM.is_contiguous() and wk.can_triton_write(dM, rows, val, v, scale, slow):
            return wk.write_delta_inplace_ng(dM, rows, val, slow, v, scale, first=False)
        B, K, dv = dM.shape
        laid = dM.reshape(B * K, dv)
        wide_ = torch.promote_types(laid.dtype, torch.float32)
        back = (laid[rows.flatten()].view(*rows.shape, dv).to(wide_) * val.to(wide_)[..., None]).sum(-2).to(laid.dtype)
        step = scale * (v - (back if slow is None else slow + back))
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        laid.index_add_(0, rows.flatten(), add)
        return dM

    @exact
    def write_first_gathered_ng(self, dM, rows, val, slow, v, scale):
        """In-place no_grad `write_first_gathered` for checkpoint forward inside `SLM._write_set_pair` (zero `dM` copy)."""
        wk = _write_kernels()
        if wk is not None and not torch.is_grad_enabled() and dM.is_contiguous() and wk.can_triton_write(dM, rows, val, v, scale, slow):
            return wk.write_delta_inplace_ng(dM, rows, val, slow, v, scale, first=True)
        B, K, dv = dM.shape
        back = dM.new_zeros(1)
        step = scale * (v - (back if slow is None else slow + back))
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        dM.reshape(B * K, dv).index_add_(0, rows.flatten(), add)
        return dM

def mark_dm_zero(st):
    """Record `st['dM']` as known-zero at its current storage version (survives in-place `zero_()` in `reset_state`)."""
    dM = st["dM"]
    st["_dM_zero_ref"] = dM
    st["_dM_zero_ver"] = dM._version


def clear_dm_zero(st):
    st.pop("_dM_zero_ref", None)
    st.pop("_dM_zero_ver", None)


def is_dm_zero(st) -> bool:
    dM = st.get("dM")
    if dM is None or dM is not st.get("_dM_zero_ref"):
        return False
    return dM._version == st.get("_dM_zero_ver", 0)


def mark_lex_zero(st):
    """Record `st['lex_dM']` as known-zero at its current storage version (guards bias-free step-CG unification)."""
    ldm = st.get("lex_dM")
    if ldm is not None:
        st["_lex_zero_ref"] = ldm
        st["_lex_zero_ver"] = ldm._version


def clear_lex_zero(st):
    st.pop("_lex_zero_ref", None)
    st.pop("_lex_zero_ver", None)


def is_lex_zero(st) -> bool:
    ldm = st.get("lex_dM")
    if ldm is None or ldm is not st.get("_lex_zero_ref"):
        return False
    return ldm._version == st.get("_lex_zero_ver", 0)


class Pending:
    """`SLM.step`'s memory for one call, one token a stream, kept in the state of `SLM.init_state` (its entries "dM", "key",
    and "buf" are this class's): the overlay; the query and key code of each stream's token before, to which this token's
    value is bound; and the chunk's writes so far, folded into the overlay at its end (`end`)."""

    def __init__(self, mem, st, C, overlay):
        """mem: the model's `Overlay`; st: the state; C: the chunk; overlay: whether the overlay is kept."""
        self.mem, self.st, self.C, self.overlay = mem, st, C, overlay
        dM = st["dM"]
        self.dm_zero = is_dm_zero(st)
        pos = st["pos"]
        self.rag = isinstance(pos, torch.Tensor)
        if self.rag:
            pos_cpu = st["_pos_cpu"]
            self.c_b = pos % C
            self.max_c = max(p % C for p in pos_cpu)
            self.b_all = torch.arange(dM.shape[0], device=dM.device)
        else:
            self.c_b = self.b_all = None
            self.max_c = 0

    @staticmethod
    def fresh(c, B, device, dtype, dm_dtype=None):
        """The memory's entries of a new state of B streams (`SLM.init_state`), for a model of config c."""
        kw = {"device": device, "dtype": dtype}
        dm_dt = dtype if dm_dtype is None else dm_dtype
        code = (torch.zeros(B, 1, c.active, dtype=torch.long, device=device), torch.zeros(B, 1, c.active, **kw)) if c.expand else torch.zeros(B, 1, c.dk, **kw)
        dM = torch.zeros(B, c.expand or c.dk, c.dv, device=device, dtype=dm_dt)
        out = {
            "dM": dM,  # the overlay
            "_dM_zero_ref": dM,  # exact object+version check (invalidates on ANY in-place write, rebind, or chunk end!)
            "_dM_zero_ver": dM._version,
            "key": (torch.zeros(B, 1, c.dk, **kw), code),  # previous token's query and key code, in the form `Overlay.code` gives
            "buf": [],                                  # this chunk's pending writes: keys, values, gates, per token
        }
        if getattr(c, "retro_bind", 0):
            out["retro_kv"] = torch.zeros(B, getattr(c, "retro_heads", 1), 2 * c.chunk, c.retro_bind + c.dv, **kw)
            out["retro_n"] = 0
            out["retro_buf"] = []
            out["retro_pos"] = None
        return out

    @staticmethod
    def _set_key_inplace(mem, st, q_new, code_new):
        """Update `st['key']` in-place when shapes/device match so CUDA-graph captured buffer pointers stay valid."""
        cur = st.get("key")
        if (cur is not None and torch.is_tensor(cur[0])
                and cur[0].shape == q_new.shape and cur[0].device == q_new.device):
            if isinstance(code_new, tuple) and isinstance(cur[1], tuple) and len(cur[1]) == len(code_new):
                if all(torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and a.device == b.device
                       for a, b in zip(cur[1], code_new)):
                    cur[0].copy_(q_new)
                    for a, b in zip(cur[1], code_new):
                        a.copy_(b)
                    return
            elif torch.is_tensor(cur[1]) and torch.is_tensor(code_new) and cur[1].shape == code_new.shape and cur[1].device == code_new.device:
                cur[0].copy_(q_new)
                cur[1].copy_(code_new)
                return
        st["key"] = (q_new.clone(), mem.each(code_new, lambda part: part.clone()))

    def file(self, h, q, code, real, pos=None):
        """Pass 0: what this token writes (from h, the normed state `Overlay.query` gave; a shut gate where not `real`),
        bound to the key of the token before it and kept for the chunk's end; its own query and code q, code are the key
        of the next token's write. With `inside`, what the chunk's tokens before it would write is taken first."""
        mem, st = self.mem, self.st
        v_f, g_f = mem.record(h, real)
        kq0, kz0 = st["key"]
        new = (kq0, kz0, v_f, g_f)
        if self.rag:
            b_all, c_b, C = self.b_all, self.c_b, self.C
            kq_p, kz_p = new[0], new[1]
            if self.overlay:
                br = st.get("buf_rag")
                if br is None:
                    B = kq_p.shape[0]
                    if isinstance(kz_p, tuple):
                        br = (kq_p.new_zeros(B, C, kq_p.shape[-1]), kz_p[0].new_zeros(B, C, kz_p[0].shape[-1]),
                              kz_p[1].new_zeros(B, C, kz_p[1].shape[-1]), v_f.new_zeros(B, C, v_f.shape[-1]),
                              g_f.new_zeros(B, C, g_f.shape[-1]))
                    else:
                        br = (kq_p.new_zeros(B, C, kq_p.shape[-1]), None, kz_p.new_zeros(B, C, kz_p.shape[-1]),
                              v_f.new_zeros(B, C, v_f.shape[-1]), g_f.new_zeros(B, C, g_f.shape[-1]))
                    st["buf_rag"] = br
                br[0][b_all, c_b] = kq_p[:, 0]
                if br[1] is not None:
                    br[1][b_all, c_b] = kz_p[0][:, 0].to(br[1].dtype)
                    br[2][b_all, c_b] = kz_p[1][:, 0]
                else:
                    br[2][b_all, c_b] = kz_p[:, 0]
                br[3][b_all, c_b] = v_f[:, 0]
                br[4][b_all, c_b] = g_f[:, 0]
                if mem.retro_d:
                    rb = st.get("retro_buf_rag")
                    if rb is None:
                        B = h.shape[0]
                        rb = (h.new_zeros(B, C, h.shape[-1]), v_f.new_zeros(B, C, v_f.shape[-1]),
                              real.new_zeros(B, C))
                        st["retro_buf_rag"] = rb
                    rb[0][b_all, c_b] = h[:, 0]
                    rb[1][b_all, c_b] = v_f[:, 0]
                    rb[2][b_all, c_b] = real[:, 0]
            self._set_key_inplace(mem, st, q, code)
            return
        # Write directly into static chunk ring buffer if already allocated (e.g. non-rag CUDA Graph state),
        # else clone prev key before in-place overwrite so `st['buf']` never aliases `st['key']`.
        br = st.get("buf_rag")
        if br is not None and not st["buf"]:
            c0 = int(st["pos"]) % self.C
            if self.overlay:
                br[0][:, c0] = kq0[:, 0]
                if br[1] is not None:
                    br[1][:, c0] = kz0[0][:, 0].to(br[1].dtype)
                    br[2][:, c0] = kz0[1][:, 0]
                else:
                    br[2][:, c0] = kz0[:, 0]
                br[3][:, c0] = v_f[:, 0]
                br[4][:, c0] = g_f[:, 0]
                if mem.retro_d:
                    rb = st.get("retro_buf_rag")
                    if rb is not None:
                        rb[0][:, c0] = h[:, 0]
                        rb[1][:, c0] = v_f[:, 0]
                        rb[2][:, c0] = real[:, 0]
        else:
            st["buf"].append((kq0.clone(), mem.each(kz0, lambda part: part.clone()), v_f, g_f))
            if mem.retro_d and self.overlay:
                if not st["retro_buf"]:
                    st["retro_pos"] = pos
                st["retro_buf"].append((h, v_f, real))
        self._set_key_inplace(mem, st, q, code)  # keep `st['key']` buffer pointers stable for CUDA Graphs

    def read(self, q, code, h=None):
        """A pass's read, every stream: the overlay -> (B, 1, d)."""
        if self.mem.read_h > 1 and (code[0].ndim == 4 if isinstance(code, tuple) else code.ndim == 4):
            if self.dm_zero:
                return q.new_zeros(q.shape[0], q.shape[1], self.mem.o.out_features, dtype=self.mem.o.weight.dtype)
            return self.mem.out_heads(q, [self.mem.recall_heads(code, self.st["dM"])])
        if self.dm_zero:
            got = q.new_zeros(q.shape[0], q.shape[1], self.mem.o.out_features, dtype=self.mem.o.weight.dtype)
        else:
            got = self.mem.read(q, code, self.st["dM"])
        if self.mem.read_h > 1 and not self.dm_zero:
            q_ex, p_ex = [], []
            for qe, ze in self.mem.query_extra(h):
                q_ex.append(qe)
                p_ex.append([self.mem.recall(ze, self.st["dM"])])
            got = got + self.mem.out_extra(q_ex, p_ex)
        return got

    def pick(self, q, code, rows, h=None):
        """`read` for the streams `rows` alone (a pass that the others did not run): q, code theirs -> (len(rows), 1, d)."""
        mem = self.mem
        if mem.read_h > 1 and (code[0].ndim == 4 if isinstance(code, tuple) else code.ndim == 4):
            if self.dm_zero:
                return q.new_zeros(q.shape[0], q.shape[1], mem.o.out_features, dtype=mem.o.weight.dtype)
            return mem.out_heads(q, [mem.picked_heads(mem.each(code, lambda part: part[:, 0]), self.st["dM"], rows)[:, None]])
        if self.dm_zero:
            got = q.new_zeros(q.shape[0], q.shape[1], mem.o.out_features, dtype=mem.o.weight.dtype)
        else:
            got = mem.pick(q[:, 0], mem.each(code, lambda part: part[:, 0]), self.st["dM"], rows)[:, None]
        if mem.read_h > 1 and not self.dm_zero:
            q_ex, p_ex = [], []
            for qe, ze in mem.query_extra(h):
                q_ex.append(qe)
                p_ex.append([mem.picked(mem.each(ze, lambda part: part[:, 0]), self.st["dM"], rows)[:, None]])
            got = got + mem.out_extra(q_ex, p_ex)
        return got

    def file_run(self, h, q, code, real, pos=None):
        """`file` for a run of L tokens a stream (`SLM.prefill`): h, q, code (B, L, .), real (B, L)."""
        mem, st = self.mem, self.st
        kq, kz = st["key"]
        shift = lambda was, now: torch.cat((was, now[:, :-1]), 1)
        v_f, g_f = mem.record(h, real)
        new = (shift(kq, q), tuple(map(shift, kz, code)) if isinstance(code, tuple) else shift(kz, code), v_f, g_f)
        br = st.get("buf_rag")
        if br is not None and not st["buf"]:
            c0 = int(st["pos"]) % self.C
            L_run = v_f.shape[1]
            if self.overlay:
                br[0][:, c0:c0 + L_run] = new[0]
                if br[1] is not None:
                    br[1][:, c0:c0 + L_run] = new[1][0].to(br[1].dtype)
                    br[2][:, c0:c0 + L_run] = new[1][1]
                else:
                    br[2][:, c0:c0 + L_run] = new[1]
                br[3][:, c0:c0 + L_run] = v_f
                br[4][:, c0:c0 + L_run] = g_f
                if mem.retro_d:
                    rb = st.get("retro_buf_rag")
                    if rb is not None:
                        rb[0][:, c0:c0 + L_run] = h
                        rb[1][:, c0:c0 + L_run] = v_f
                        rb[2][:, c0:c0 + L_run] = real
        else:
            st["buf"].append(new)
            if mem.retro_d and self.overlay:
                if not st["retro_buf"]:
                    st["retro_pos"] = pos
                st["retro_buf"].append((h, v_f, real))
        self._set_key_inplace(mem, st, q[:, -1:], mem.each(code, lambda part: part[:, -1:]))

    def read_run(self, q, code, h=None):
        """`read` for `file_run`'s run: the overlay -> (B, L, d)."""
        if self.mem.read_h > 1 and (code[0].ndim == 4 if isinstance(code, tuple) else code.ndim == 4):
            if self.dm_zero:
                return q.new_zeros(q.shape[0], q.shape[1], self.mem.o.out_features, dtype=self.mem.o.weight.dtype)
            return self.mem.out_heads(q, [self.mem.recall_heads(code, self.st["dM"])])
        if self.dm_zero:
            got = q.new_zeros(q.shape[0], q.shape[1], self.mem.o.out_features, dtype=self.mem.o.weight.dtype)
        else:
            got = self.mem.read(q, code, self.st["dM"])
        if self.mem.read_h > 1 and not self.dm_zero:
            q_ex, p_ex = [], []
            for qe, ze in self.mem.query_extra(h):
                q_ex.append(qe)
                p_ex.append([self.mem.recall(ze, self.st["dM"])])
            got = got + self.mem.out_extra(q_ex, p_ex)
        return got

    def end(self):
        """At a chunk's end: its writes folded into the overlay (one `Overlay.consolidate` step), and a new chunk begun."""
        st = self.st
        if self.overlay:
            br = st.get("buf_rag")
            if br is not None and not st["buf"]:
                kq = br[0]
                kz = (br[1], br[2]) if br[1] is not None else br[2]
                v, g = br[3], br[4]
                if self.mem.retro_d and st.get("retro_buf_rag") is not None:
                    rb = st["retro_buf_rag"]
                    h_c, v_c, r_c = rb[0], rb[1], rb[2]
                    cis_r = rope(int(st["pos"]) - self.C, h_c.shape[1], self.mem.retro_d, h_c.device, grown=True)
                    retro, st["retro_n"] = self.mem.retro_step(h_c, v_c, r_c, cis_r, st["retro_kv"], st["retro_n"])
                    kq, kz, v, g = self.mem.join_writes((kq, kz, v, g), retro, dim=1)
            else:
                join = lambda parts: torch.cat(parts, 1)
                kq, kz, v, g = zip(*st["buf"])
                kz = tuple(map(join, zip(*kz))) if isinstance(kz[0], tuple) else join(kz)
                kq, v, g = join(kq), join(v), join(g)
                if self.mem.retro_d and st.get("retro_buf"):
                    hs, vs, rs = zip(*st["retro_buf"])
                    h_c = hs[0] if len(hs) == 1 else torch.cat(hs, 1)
                    v_c = vs[0] if len(vs) == 1 else torch.cat(vs, 1)
                    r_c = rs[0] if len(rs) == 1 else torch.cat(rs, 1)
                    cis_r = rope(st["retro_pos"], h_c.shape[1], self.mem.retro_d, h_c.device, grown=True)
                    retro, st["retro_n"] = self.mem.retro_step(h_c, v_c, r_c, cis_r, st["retro_kv"], st["retro_n"])
                    kq, kz, v, g = self.mem.join_writes((kq, kz, v, g), retro, dim=1)
            if self.mem.chunk_gamma != 1.0:
                if not st["dM"].requires_grad:
                    st["dM"].mul_(self.mem.chunk_gamma)
                else:
                    st["dM"] = st["dM"] * self.mem.chunk_gamma
            if (not torch.is_grad_enabled() and not st["dM"].requires_grad
                    and st["dM"].is_cuda and st["dM"].dtype == torch.float32 and st["dM"].is_contiguous()
                    and isinstance(kz, tuple)):
                rows_p, scale_p = self.mem._plan_core(kz[0].unsqueeze(1), kz[1].unsqueeze(1), g.unsqueeze(1))
                if self.dm_zero:
                    self.mem.write_first_gathered_ng(st["dM"], rows_p[:, 0], kz[1], None, v, scale_p[:, 0])
                else:
                    self.mem.write_gathered_ng(st["dM"], rows_p[:, 0], kz[1], None, v, scale_p[:, 0])
            else:
                new_dM = self.mem.consolidate(st["dM"], kq, kz, v, g)
                if not st["dM"].requires_grad and new_dM.shape == st["dM"].shape and new_dM.device == st["dM"].device:
                    st["dM"].copy_(new_dM)
                else:
                    st["dM"] = new_dM
            clear_dm_zero(st)
        st["buf"] = []
        if self.mem.retro_d:
            st["retro_buf"] = []
            st["retro_pos"] = None
            if st["retro_n"] == 2 * self.C:
                st["retro_kv"][:, :, :self.C] = st["retro_kv"][:, :, self.C:]
                st["retro_n"] = self.C

    def end_rows(self, done_c, done_t):
        """Per-stream chunk-end consolidation for ragged batched decoding: folds only streams `done_c` whose chunk ended."""
        st, C = self.st, self.C
        if self.overlay:
            br = st["buf_rag"]
            kq = br[0].index_select(0, done_t)
            kz = (br[1].index_select(0, done_t), br[2].index_select(0, done_t)) if br[1] is not None else br[2].index_select(0, done_t)
            v = br[3].index_select(0, done_t)
            g = br[4].index_select(0, done_t)
            if self.mem.retro_d:
                rb = st["retro_buf_rag"]
                pos_cpu = st["_pos_cpu"]
                rn_cpu = st["_retro_n_cpu"]
                groups = {}
                for loc, i in enumerate(done_c):
                    groups.setdefault((pos_cpu[i] - C, rn_cpu[i]), []).append((loc, i))
                kq_r_all = v_r_all = g_r_all = None
                kzi_r_all = kzv_r_all = None
                for (rpos, rn), pairs in groups.items():
                    locs = [p[0] for p in pairs]
                    rows_g = [p[1] for p in pairs]
                    rg_t = torch.tensor(rows_g, dtype=torch.long, device=done_t.device)
                    h_c, v_c, r_c = rb[0].index_select(0, rg_t), rb[1].index_select(0, rg_t), rb[2].index_select(0, rg_t)
                    cis_r = rope(rpos, C, self.mem.retro_d, h_c.device, grown=True)
                    kv_g = st["retro_kv"].index_select(0, rg_t)
                    (rq, rz, rv, rg), rn_new = self.mem.retro_step(h_c, v_c, r_c, cis_r, kv_g, rn)
                    if rn_new == 2 * C:
                        kv_g[:, :, :C] = kv_g[:, :, C:]
                        rn_new = C
                    st["retro_kv"].index_copy_(0, rg_t, kv_g)
                    for i in rows_g:
                        rn_cpu[i] = rn_new
                    if kq_r_all is None:
                        K_d = len(done_c)
                        kq_r_all = rq.new_empty(K_d, *rq.shape[1:])
                        v_r_all = rv.new_empty(K_d, *rv.shape[1:])
                        g_r_all = rg.new_empty(K_d, *rg.shape[1:])
                        if isinstance(rz, tuple):
                            kzi_r_all = torch.empty((K_d, *rz[0].shape[1:]), dtype=torch.long, device=rz[0].device)
                            kzv_r_all = rz[1].new_empty(K_d, *rz[1].shape[1:])
                        else:
                            kzv_r_all = rz.new_empty(K_d, *rz.shape[1:])
                    loc_t = torch.tensor(locs, dtype=torch.long, device=done_t.device)
                    kq_r_all.index_copy_(0, loc_t, rq)
                    v_r_all.index_copy_(0, loc_t, rv)
                    g_r_all.index_copy_(0, loc_t, rg)
                    if kzi_r_all is not None:
                        kzi_r_all.index_copy_(0, loc_t, rz[0].long())
                        kzv_r_all.index_copy_(0, loc_t, rz[1])
                    else:
                        kzv_r_all.index_copy_(0, loc_t, rz)
                rz_all = (kzi_r_all, kzv_r_all) if kzi_r_all is not None else kzv_r_all
                kq, kz, v, g = self.mem.join_writes((kq, kz, v, g), (kq_r_all, rz_all, v_r_all, g_r_all), dim=1)
            dM_sub = st["dM"].index_select(0, done_t)
            if self.mem.chunk_gamma != 1.0:
                dM_sub = dM_sub * self.mem.chunk_gamma
            st["dM"].index_copy_(0, done_t, self.mem.consolidate(dM_sub, kq, kz, v, g))
            clear_dm_zero(st)


def _dup_waves_spec(lb_list):
    """CPU wave plan for rows appearing >=2 times in a chunk's ascending load list, or None if all rows are unique."""
    by_row = {}
    for j, r in enumerate(lb_list):
        by_row.setdefault(r, []).append(j)
    dup_rows = [r for r, js in by_row.items() if len(js) >= 2]
    if not dup_rows:
        return None
    max_k = max(len(by_row[r]) for r in dup_rows)
    js0 = [by_row[r][0] for r in dup_rows]
    tail = []
    for t in range(1, max_k):
        js_t, us_t = [], []
        for u, r in enumerate(dup_rows):
            rs = by_row[r]
            if len(rs) > t:
                js_t.append(rs[t])
                us_t.append(u)
        tail.append((js_t, us_t))
    return dup_rows, js0, tail


def _pack_dup_waves(specs, device):
    """Pack per-chunk CPU wave specs into one pinned H2D tensor transfer -> `{chunk: (dup_rows, js0, [(js_t, us_t), ...])}`."""
    if not specs:
        return {}
    flat, sizes, meta = [], [], []
    for s, (dup_rows, js0, tail) in specs.items():
        flat.extend(dup_rows); sizes.append(len(dup_rows))
        flat.extend(js0); sizes.append(len(js0))
        for js_t, us_t in tail:
            flat.extend(js_t); sizes.append(len(js_t))
            flat.extend(us_t); sizes.append(len(us_t))
        meta.append((s, len(tail)))
    buf = torch.tensor(flat, dtype=torch.long)
    if device.type == "cuda":
        buf = buf.pin_memory().to(device, non_blocking=True)
    else:
        buf = buf.to(device)
    parts = buf.split(sizes)
    out, p = {}, 0
    for s, n_tail in meta:
        dup_rows, js0 = parts[p], parts[p + 1]
        p += 2
        tail = [(parts[p + 2 * i], parts[p + 2 * i + 1]) for i in range(n_tail)]
        p += 2 * n_tail
        out[s] = (dup_rows, js0, tail)
    return out


class Loaded:
    """The memory sets a batch loads, compacted: (L, keys, dv) for the L sheets that are loaded, with the batch row and the
    position of each. Laid out as (B, S, keys, dv) with S the most a row can load (16 at 4,096 tokens), three quarters of
    it was empty, and it was added to the overlay with one product over all of it at every chunk and read whole at every
    pass. Training's form; scoring keeps the dense one. (code-o1, 18 November: a review's C3.)"""

    def __init__(self, compact, lb, lat, C, chunks, multi_row=None, dup_waves=None):
        """compact (L, keys, dv), lb and lat (L,): the sets, their batch rows and load positions, in the order of the chunks
        they are loaded in (ascending `lat` within each chunk); chunks: that chunk for each, a list (so nothing asks the card)."""
        self.compact, self.lb, self.lat, self.C = compact, lb, lat, C
        self.chunk = torch.div(lat, C, rounding_mode="floor")
        self.at = {}  # chunk -> the run of sets loaded in it
        for i, s in enumerate(chunks):
            self.at[s] = (self.at.get(s, (i,))[0], i + 1)
        self.multi_row = multi_row  # optional frozenset of chunks where >=1 row loads >=2 sets (avoids GPU->CPU sync)
        self.dup_waves = dup_waves  # optional precomputed `{s: (dup_rows, js0, [(js_t, us_t), ...])}` (empty dict = verified no dups)
        self.shared = None          # optional `(token, bid)` from `Overlay.shared(compact)` (`one_back` for loaded sets)

    def with_compact(self, compact):
        """Shallow view swapping `compact` with effective telescoping deltas for `set_decay > 0`."""
        out = Loaded.__new__(Loaded)
        out.compact, out.lb, out.lat, out.C, out.chunk, out.at, out.multi_row, out.dup_waves = (
            compact, self.lb, self.lat, self.C, self.chunk, self.at, self.multi_row, self.dup_waves
        )
        out.shared = None
        return out

    def with_shared(self, shared):
        """Shallow view attaching `Overlay.shared(compact)` bucket without mutating the caller's `Loaded`."""
        out = Loaded.__new__(Loaded)
        out.compact, out.lb, out.lat, out.C, out.chunk, out.at, out.multi_row, out.dup_waves = (
            self.compact, self.lb, self.lat, self.C, self.chunk, self.at, self.multi_row, self.dup_waves
        )
        out.shared = shared
        return out

    def add_to(self, dM, s):
        """The sets loaded during chunk s join their rows' overlays."""
        if s not in self.at:
            return dM
        a, b = self.at[s]
        return dM.index_add(0, self.lb[a:b], self.compact[a:b].to(dM.dtype))

    def add_to_decayed(self, dM, s, decay, is_zero=False, need_dM=True):
        """Sequential `dM[b] = (1 - decay) * dM[b] + set_j` for chunk `s` (ascending load order).
        Returns `(dM_after, deltas)` so `dM_before[b] + sum_{j<=t} deltas[j] == dM_after_j[b]`
        telescopically across every additive read path without altering read kernels or compiled graphs.
        Processes duplicate rows in ordinal waves (`max_k - 1` steps over only the duplicate rows) plus at most
        ONE full `dM.index_add` (avoiding `m` full-`dM` clones on dense `sheet`/`oov_task` batches)."""
        a, b = self.at[s]
        c_s = self.compact if (a == 0 and b == len(self.compact)) else self.compact[a:b]
        if c_s.dtype != dM.dtype:
            c_s = c_s.to(dM.dtype)
        lb_s = self.lb[a:b]
        if decay == 0.0:
            return (dM.index_add(0, lb_s, c_s) if need_dM else dM), c_s
        z0 = is_zero and not dM.requires_grad
        if self.dup_waves is not None:
            waves = self.dup_waves.get(s)
        elif self.multi_row is not None and s not in self.multi_row:
            waves = None
        else:
            spec = _dup_waves_spec(lb_s.tolist()) if (b - a) > 1 else None
            waves = None if spec is None else _pack_dup_waves({s: spec}, dM.device)[s]
        if waves is None:
            delta = c_s if z0 else (c_s - decay * dM.index_select(0, lb_s))
            return (dM.index_add(0, lb_s, delta) if need_dM else dM), delta
        dup_rows, js0, tail_waves = waves
        base = c_s if z0 else (c_s - decay * dM.index_select(0, lb_s))
        d0 = base.index_select(0, js0)
        state = d0 if z0 else (dM.index_select(0, dup_rows) + d0)
        rep_j, rep_d = [], []
        last_t = len(tail_waves) - 1
        for t, (js_t, us_t) in enumerate(tail_waves):
            dj = c_s.index_select(0, js_t) - decay * state.index_select(0, us_t)
            rep_j.append(js_t)
            rep_d.append(dj)
            if t < last_t:
                state = state.index_add(0, us_t, dj)
        all_rj = rep_j[0] if len(rep_j) == 1 else torch.cat(rep_j, 0)
        all_rd = rep_d[0] if len(rep_d) == 1 else torch.cat(rep_d, 0)
        deltas = base.index_copy(0, all_rj, all_rd)
        return (dM.index_add(0, lb_s, deltas) if need_dM else dM), deltas

    def loaded(self, mem, z, n):
        """`SLM._loaded`: what codes z (B, n, C, .) read from the sets loaded so far in their chunk -> (B, n, C, dv)."""
        B, C = (z[0].shape[0] if isinstance(z, tuple) else z.shape[0]), self.C
        got = mem.recall(mem.each(z, lambda t: t[self.lb, self.chunk]), self.compact, shared=self.shared)  # (L, C, dv)
        live = torch.arange(C, device=self.lb.device) >= (self.lat % C)[:, None]
        out = got.new_zeros(B, n, C, got.shape[-1])
        return out.index_put((self.lb, self.chunk), got * live[..., None], accumulate=True)

    def loaded_heads(self, mem, zs, n):
        """Fused multi-head `loaded`: zs (B, n, C, H, .) -> (B, n, C, H, dv) in 1 `embedding_bag`."""
        z0 = zs[0] if isinstance(zs, tuple) else zs
        B, C, H = z0.shape[0], self.C, z0.shape[3]
        got = mem.recall_heads(mem.each(zs, lambda t: t[self.lb, self.chunk]), self.compact, shared=self.shared)  # (L, C, H, dv)
        live = torch.arange(C, device=self.lb.device) >= (self.lat % C)[:, None]
        out = got.new_zeros(B, n, C, H, got.shape[-1])
        return out.index_put((self.lb, self.chunk), got * live[..., None, None], accumulate=True)

    def only(self, rows, B):
        """The sets of the batch rows `rows` (some of the B, in order), with their rows numbered as places among `rows`: for
        a pass run for those rows alone (`SLM._split_pass`). For the read of passes after the first (`loaded`), not `add_to`."""
        pos = torch.full((B,), -1, dtype=torch.long, device=self.lb.device).index_copy(0, rows, torch.arange(len(rows), device=rows.device))
        keep = (pos[self.lb] >= 0).nonzero()[:, 0]
        out = Loaded.__new__(Loaded)
        out.compact, out.lb, out.lat, out.C, out.at = self.compact.index_select(0, keep), pos[self.lb].index_select(0, keep), self.lat.index_select(0, keep), self.C, {}
        out.chunk = self.chunk.index_select(0, keep)
        out.multi_row = None
        out.dup_waves = None
        out.shared = None
        return out

    def pairs(self, b, t):
        """For single tokens (b, t) (K,): the sets each reads in its chunk, as pairs (token, set), or None where none does
        (the one look at the card, once for every pass of these tokens)."""
        C = self.C
        match = (self.lb[None] == b[:, None]) & (self.chunk[None] == torch.div(t, C, rounding_mode="floor")[:, None]) & ((t % C)[:, None] >= (self.lat % C)[None])
        k, l = match.nonzero(as_tuple=True)
        return (k, l) if len(k) else None

    def loaded_pairs(self, z, pairs, K):
        """`SLM._loaded_rows` for single tokens, whose sets `pairs` names: codes (K, active) -> (K, dv). Until 19 November
        every token read every set the batch loads and the sets not in its chunk were multiplied by zero: L * K lookups a
        pass, where a token reads none or one (build/es1: a review's T3)."""
        (keys, dv), (k, l) = self.compact.shape[-2:], pairs
        if not isinstance(z, tuple):
            got = (z[k].to(self.compact.dtype)[:, None] @ self.compact[l])[:, 0]
            return got.new_zeros(K, dv).index_add(0, k, got)
        idx, val = z
        idt = torch.int32 if (idx.dtype == torch.int32 and len(self.compact) * keys < (1 << 30)) else torch.int64
        rows = idx[k].to(idt) + l.to(idt)[:, None] * keys
        got = Overlay.bag(rows, self.compact.reshape(-1, dv), val[k].to(self.compact.dtype), self.shared)
        return got.new_zeros(K, dv).index_add(0, k, got)

    def loaded_pairs_heads(self, zs, pairs, K):
        """Fused multi-head `loaded_pairs`: zs (K, H, active) -> (K, H, dv) in 1 `embedding_bag`."""
        (keys, dv), (k, l) = self.compact.shape[-2:], pairs
        if not isinstance(zs, tuple):
            got = zs[k].to(self.compact.dtype) @ self.compact[l]
            return got.new_zeros(K, zs.shape[1], dv).index_add(0, k, got)
        idx, val = zs
        H = idx.shape[1]
        idt = torch.int32 if (idx.dtype == torch.int32 and len(self.compact) * keys < (1 << 30)) else torch.int64
        rows = (idx[k].to(idt) + l.to(idt)[:, None, None] * keys).flatten(0, 1)
        got = Overlay.bag(rows, self.compact.reshape(-1, dv), val[k].flatten(0, 1).to(self.compact.dtype), self.shared).view(len(k), H, dv)
        return got.new_zeros(K, H, dv).index_add(0, k, got)


def compact_sets(model, sheets, load_at, spent, used, loads=None, sweeps=None):
    """The sets of a training batch as `Loaded`, or None where the batch loads none (a batch of stories).
    loads (L, 3): the row, slot and position of every sheet the batch loads (`slm.data.loads`). Training reads it from
    the batch while that is still on the CPU, as it does `used`; found here, it makes the host wait for the card."""
    C = model.c.chunk
    if loads is None:
        loads = torch.cat(((load_at >= 0).nonzero(), load_at[load_at >= 0][:, None]), 1).cpu()
    if not len(loads):
        return None
    loads = loads[torch.argsort(loads[:, 2], stable=True)]  # ascending position (also grouped by chunk)
    keep, chunks = (loads[:, 0] * sheets.shape[1] + loads[:, 1]).tolist(), (loads[:, 2] // C).tolist()
    rows_cpu = loads[:, 0].tolist()
    by_chunk = {}
    for r_i, s_i in zip(rows_cpu, chunks):
        by_chunk.setdefault(s_i, []).append(r_i)
    wave_specs = {}
    for s_i, r_list in by_chunk.items():
        if len(r_list) > 1:
            spec = _dup_waves_spec(r_list)
            if spec is not None:
                wave_specs[s_i] = spec
    multi_row = frozenset(wave_specs)
    dup_waves = _pack_dup_waves(wave_specs, sheets.device)
    lb, ls, lat = ((loads.long().pin_memory() if sheets.is_cuda else loads.long()).to(sheets.device, non_blocking=True)).unbind(1)  # one copy (until 19 November three)
    if sweeps is None:
        sweeps = 1
        if getattr(model, "multi_sweep", False) and model.training:
            # Calibrate dM recall & abstention across BOTH 1-sweep (online) and multi-sweep (2/4, offline /ingest) with
            # zero extra transformer passes (`write_set` reuses `plan` and only repeats the fast compiled `quick_write`).
            # `write_sets` already chunks into bounded `32768 // (n*C)` groups, so no `len(loads) <= 32` cap needed.
            cnt = getattr(model, "_sweep_ctr", 0)
            model._sweep_ctr = cnt + 1
            r_m = cnt % 8
            sweeps = 4 if r_m == 7 else (2 if r_m == 3 else 1)  # 75% 1s, 12.5% 2s, 12.5% 4s: calibrates 4s without softening 1s
    else:
        sweeps = int(sweeps)
    compact = model.write_sets(sheets[lb, ls][:, None], sweeps=sweeps, spent=spent, used=None if used is None else [used[i] for i in keep])[:, 0]
    return Loaded(compact, lb, lat, C, chunks, multi_row=multi_row, dup_waves=dup_waves)


class LexEntOverlay(nn.Module):
    """v14 Pre-Loop Signed-CountSketch Lexical Entity Overlay (`Config.lex_ent = K`, e.g. K=1024, A=8, dv=64).

    Injects strictly-OOW (`0..c-2`) lexical entity memory right after the prelude (before `loop[0]`), where
    backward entity queries receive full 2-loop + coda depth and 13-34x stronger gradients than post-loop readout:
      - Strict OOW partitioning (`0..c-2` lag): chunks 0 & 1 read exact 0.0 (exact 2-chunk KV attention already
        covers `2*chunk = 512` tokens -> zero overlap, zero short-range interference, zero perturbation on <=512
        tasks/open-text, zero compute on `L <= 2*chunk` training batches & <512 decode steps!). Chunk `c >= 2`
        reads chunks `0..c-2` exclusively.
      - Exact deterministic 64-bit CountSketch key `z_lex(tok_id)` partitioned into A=8 disjoint blocks of K//A
        (`z_lex(w) . z_lex(w) == +1.0` exactly, `E[z_lex(w1) . z_lex(w2)] == 0.0`, zero `topk`, zero vocab-size
        buffer so `grow()` and `--swap` fresh IDs work automatically).
      - Dual additive exact-delta writes onto key `z_lex(tok_id)` at chunk consolidation:
          * self write    (`v_self(x_pre[t]) -> z_lex(idx[t])`)   for left-local attributes (e.g. color @ noun)
          * shift-1 write (`v_sh1(x_pre[t])  -> z_lex(idx[t-1])`) for clause-end bindings (e.g. subject @ '.' -> noun/adj)
      - Write-only chunk-TF IDF damping `1 / (1 + 0.5 * (cnt - 1)^2)` suppresses high-frequency function words
        by ~40x at chunk-end consolidation while keeping reads 100% causal (exact `forward == prefill == step` parity).
      - Zero-initialized readout `o_ent` -> bit-exact 0.0 identity warm-start on existing checkpoints.
    """

    A = 8

    def __init__(self, d, dv, K=1024, decay=0.0, vocab_lo=VOCAB, eta_min=0.0):
        super().__init__()
        A = self.A
        assert K > 0 and K % A == 0 and ((K // A) & ((K // A) - 1)) == 0, \
            f"lex_ent K ({K}) must be positive, divisible by {A}, with power-of-2 block size K//{A}"
        assert 0.0 <= float(eta_min) < 1.0, f"lex_eta_min ({eta_min}) must be in [0, 1)"
        self.K, self.dv, self.blk = K, dv, K // A
        self.vocab_lo = int(vocab_lo)
        self.gamma = 1.0 - float(decay)
        self.eta_min = float(eta_min)
        gen = torch.Generator().manual_seed(1414)
        self.register_buffer("_h_mul1", torch.randint(1, 1 << 60, (A,), generator=gen, dtype=torch.int64) | 1, persistent=False)
        self.register_buffer("_h_mul2", torch.randint(1, 1 << 60, (A,), generator=gen, dtype=torch.int64) | 1, persistent=False)
        self.register_buffer("_h_add", torch.randint(1, 1 << 60, (A,), generator=gen, dtype=torch.int64), persistent=False)
        self.register_buffer("_h_off", torch.arange(A, dtype=torch.int64) * self.blk, persistent=False)

        self.in_norm = RMSNorm(d)
        self.v_self = nn.Linear(d, dv, bias=False)
        self.g_self = nn.Linear(d, 1)
        self.v_sh1 = nn.Linear(d, dv, bias=False)
        self.g_sh1 = nn.Linear(d, 1)
        self.o_ent = nn.Linear(dv, d, bias=False)
        eta_init = math.log(1.0 - self.eta_min) if self.eta_min > 0.0 else 0.0
        self.eta0 = nn.Parameter(torch.full((), eta_init))
        self.eta1 = nn.Parameter(torch.full((), eta_init))

        nn.init.normal_(self.v_self.weight, std=0.10)
        nn.init.normal_(self.v_sh1.weight, std=0.10)
        nn.init.zeros_(self.g_self.weight)
        nn.init.constant_(self.g_self.bias, -1.0)
        nn.init.zeros_(self.g_sh1.weight)
        nn.init.constant_(self.g_sh1.bias, -1.0)
        nn.init.zeros_(self.o_ent.weight)

    def _is_key(self, ids):
        """Word/lexical tokens (>= vocab_lo, incl. grow/swap IDs) and ASCII digits ('0'..'9'); excludes PAD, protocol & non-lex punct."""
        return (ids >= self.vocab_lo) | ((ids >= 48) & (ids <= 57))

    @staticmethod
    def _idf(ids_bc, dtype):
        """Per-chunk term-frequency damping at chunk-end consolidation: cnt=1 -> 1.0, cnt=2 -> 0.67, cnt=10 -> 0.024."""
        cnt = (ids_bc.unsqueeze(2) == ids_bc.unsqueeze(1)).sum(dim=-1).to(dtype)
        return (1.0 / (1.0 + 0.5 * (cnt - 1.0).clamp(min=0.0).square())).unsqueeze(-1)

    def _hash(self, ids, dtype):
        """Deterministic 64-bit CountSketch sparse code: ids (...) -> (slot_idx (..., A), signed_val (..., A))."""
        x = ids.unsqueeze(-1).to(torch.int64) * self._h_mul1 + self._h_add
        x = x ^ (x >> 17)
        x = x * self._h_mul2
        x = x ^ (x >> 13)
        li = ((x >> 16) & (self.blk - 1)) + self._h_off
        lv = (((x >> 24) & 1).to(dtype) * 2.0 - 1.0) / math.sqrt(self.A)
        return li, lv

    def _scale(self, li_x, g_x, eta_p):
        B, C_loc, A = li_x.shape
        lif = li_x.reshape(B, C_loc * A)
        gw = g_x.expand(-1, -1, A).reshape(B, C_loc * A)
        bins = gw.new_zeros(B, self.K).scatter_add(1, lif, gw)
        crowd = bins.gather(1, lif).view(B, C_loc, A).mean(dim=-1, keepdim=True).clamp(min=1.0)
        sig = torch.sigmoid(eta_p.to(g_x.dtype))
        gain = (self.eta_min + (2.0 - self.eta_min) * sig) if self.eta_min else (2.0 * sig)
        return gain * g_x / crowd

    def _project_writes(self, x_chunk, acc):
        """Project write values & gates for one or more chunks: x_chunk (B, L, d) -> (v0, g0_raw, v1, g1_raw)."""
        h = self.in_norm(x_chunk.to(self.v_self.weight.dtype))
        v0, v1 = F.linear(h, torch.cat((self.v_self.weight, self.v_sh1.weight), dim=0)).to(acc).chunk(2, dim=-1)
        g_both = torch.sigmoid(F.linear(
            h,
            torch.cat((self.g_self.weight, self.g_sh1.weight), dim=0),
            torch.cat((self.g_self.bias, self.g_sh1.bias), dim=0),
        ).to(acc))
        g0_raw, g1_raw = g_both[..., :1], g_both[..., 1:]
        return v0, g0_raw, v1, g1_raw

    def _consolidate_chunk(self, dM, id0, id1, v0, g0_raw, v1, g1_raw):
        """Fold one full chunk (B, C) into `dM` (B, K, dv) via symmetric exact-delta dual update (`v0 + v1`)."""
        B, C_loc = id0.shape
        acc = dM.dtype
        ok0 = self._is_key(id0)
        ok1 = self._is_key(id1) & (id0 != PAD)
        g0 = g0_raw * ok0[..., None].to(acc) * self._idf(id0, acc)
        g1 = g1_raw * ok1[..., None].to(acc) * self._idf(id1, acc)
        li0, lv0 = self._hash(id0, acc)
        li1, lv1 = self._hash(id1, acc)
        s0 = self._scale(li0, g0, self.eta0)
        s1 = self._scale(li1, g1, self.eta1)
        rows_off = (torch.arange(B, device=dM.device) * self.K).view(B, 1, 1)
        if self.gamma != 1.0:
            dM = dM * self.gamma
        rows0, rows1 = li0 + rows_off, li1 + rows_off
        if on_triton(dM) and dM.dtype == torch.float32 and not torch.compiler.is_compiling():
            from .lex_kernel import can_triton_lex_fold, lex_fold_read_triton
            if can_triton_lex_fold(dM, rows0):
                dM_new, _ = lex_fold_read_triton(dM, rows0, lv0, s0, v0, rows1, lv1, s1, v1)
                return dM_new
        return self._fold_one(dM, rows0, lv0, s0, v0, rows1, lv1, s1, v1)

    def _fold_one(self, dM, rows0, lv0, s0, v0, rows1, lv1, s1, v1):
        """Exact-delta dual fold for one chunk using flattened row indices `rows = li + b*K` (0 extra args)."""
        B, C_loc, A = rows0.shape
        flat = dM.reshape(B * self.K, self.dv)
        got0 = (flat.index_select(0, rows0.reshape(-1)).view(B, C_loc, A, self.dv) * lv0.unsqueeze(-1)).sum(dim=2)
        got1 = (flat.index_select(0, rows1.reshape(-1)).view(B, C_loc, A, self.dv) * lv1.unsqueeze(-1)).sum(dim=2)
        st0 = s0 * (v0 - 0.5 * got0)
        st1 = s1 * (v1 - 0.5 * got1)
        add0 = (lv0.unsqueeze(-1) * st0.unsqueeze(2)).reshape(-1, self.dv)
        add1 = (lv1.unsqueeze(-1) * st1.unsqueeze(2)).reshape(-1, self.dv)
        flat = flat.index_add(0, rows0.reshape(-1), add0)
        flat = flat.index_add(0, rows1.reshape(-1), add1)
        return flat.view(B, self.K, self.dv)

    def _fold_and_read(self, dM, rows0, lv0, s0, v0, rows1, lv1, s1, v1, rows_r, lv_r):
        """Fused per-chunk fold(chunk s-2) + read(chunk s): compiled via `SLM.compile_conv()` (`quick_lex_step`)."""
        B, C_loc, A = rows0.shape
        dM = self._fold_one(dM, rows0, lv0, s0, v0, rows1, lv1, s1, v1)
        flat = dM.reshape(B * self.K, self.dv)
        got_r = (flat.index_select(0, rows_r.reshape(-1)).view(B, C_loc, A, self.dv) * lv_r.unsqueeze(-1)).sum(dim=2)
        return dM, got_r

    def _prep_batch(self, idx, x_pre, n_fold, C_loc):
        """Batched across-chunks preparation (project, hash, IDF, crowding scale) in one call; compiled as `quick_lex_prep`."""
        B, T = idx.shape
        n = T // C_loc
        x_fold = x_pre[:, :n_fold * C_loc]
        acc = torch.float32 if x_fold.element_size() < 4 else x_fold.dtype
        v0, g0_raw, v1, g1_raw = self._project_writes(x_fold, acc)
        idx_prev = F.pad(idx[:, :-1], (1, 0), value=PAD)
        id0_c = idx.view(B, n, C_loc)
        id0_f = id0_c[:, :n_fold]
        id1_f = idx_prev[:, :n_fold * C_loc].view(B, n_fold, C_loc)
        li0_all, lv0_all = self._hash(id0_c, acc)
        li1_f, lv1_f = self._hash(id1_f, acc)
        BN = B * n_fold
        id0_bn = id0_f.reshape(BN, C_loc)
        id1_bn = id1_f.reshape(BN, C_loc)
        ok0 = self._is_key(id0_bn)
        ok1 = self._is_key(id1_bn) & (id0_bn != PAD)
        g0 = g0_raw.reshape(BN, C_loc, 1) * ok0[..., None].to(acc) * self._idf(id0_bn, acc)
        g1 = g1_raw.reshape(BN, C_loc, 1) * ok1[..., None].to(acc) * self._idf(id1_bn, acc)
        s0 = self._scale(li0_all[:, :n_fold].reshape(BN, C_loc, self.A), g0, self.eta0).view(B, n_fold, C_loc, 1)
        s1 = self._scale(li1_f.reshape(BN, C_loc, self.A), g1, self.eta1).view(B, n_fold, C_loc, 1)
        rows_off = (torch.arange(B, device=idx.device) * self.K).view(B, 1, 1, 1)
        rows0_all = li0_all + rows_off
        rows1_f = li1_f + rows_off
        return (
            rows0_all[:, :n_fold], lv0_all[:, :n_fold], s0, v0.view(B, n_fold, C_loc, self.dv),
            rows1_f, lv1_f, s1, v1.view(B, n_fold, C_loc, self.dv),
            rows0_all[:, 2:], lv0_all[:, 2:],
        )

    def forward(self, idx, x_pre, C_loc, keep_last=False, quick_prep=None, quick_step=None, doc_id=None):
        """Whole-conversation strictly-OOW (`0..c-2`) read + write. idx (B, n*C), x_pre (B, n*C, d) -> (x_out, dM).
        With `doc_id` (B, T), isolates writes & reads strictly within each packed document (0 cross-doc leakage)."""
        B, T, _ = x_pre.shape
        n = T // C_loc
        if n <= 2 and not keep_last:
            return x_pre, None
        with torch.autocast("cuda", enabled=False):
            acc = torch.float32 if x_pre.element_size() < 4 else x_pre.dtype
            dM = x_pre.new_zeros(B, self.K, self.dv, dtype=acc)
            if n <= 1:
                return x_pre, dM
            n_fold = (n - 1) if keep_last else (n - 2)
            prep = quick_prep if quick_prep is not None else self._prep_batch
            rows0, lv0, s0, v0, rows1, lv1, s1, v1, rows_r, lv_r = prep(idx, x_pre, n_fold, C_loc)
            doc_c = doc_end = None
            if doc_id is not None:
                doc_c = doc_id.view(B, n, C_loc)
                doc_end = doc_c[:, :, -1]  # (B, n): document continuing past the end of each chunk
                d_prev = F.pad(doc_id[:, :-1], (1, 0), value=-1)[:, :n_fold * C_loc].view(B, n_fold, C_loc)
                keep_w = (doc_c[:, :n_fold] == doc_end[:, :n_fold, None])
                s0 = s0 * keep_w[..., None].to(acc)
                s1 = s1 * (keep_w & (d_prev == doc_c[:, :n_fold]))[..., None].to(acc)
            n_read = n - 2
            reads = []
            if n_read > 0:
                use_tri_lex = on_triton(dM) and dM.dtype == torch.float32 and not torch.compiler.is_compiling()
                if use_tri_lex:
                    from .lex_kernel import can_triton_lex_fold, lex_fold_read_triton
                    use_tri_lex = can_triton_lex_fold(dM, rows0)
                step = lex_fold_read_triton if use_tri_lex else (quick_step if quick_step is not None else self._fold_and_read)
                lay = _Lay.apply
                # `_Lay.apply` slices each chunk into its own contiguous 0-offset tensor (zero Dynamo recompiles across `L` and `s`!)
                chunks = list(zip(
                    lay(rows0[:, :n_read]), lay(lv0[:, :n_read]), lay(s0[:, :n_read]), lay(v0[:, :n_read]),
                    lay(rows1[:, :n_read]), lay(lv1[:, :n_read]), lay(s1[:, :n_read]), lay(v1[:, :n_read]),
                    lay(rows_r), lay(lv_r),
                ))
                for f_idx, args in enumerate(chunks):
                    if doc_end is not None and f_idx > 0:
                        dM = dM * (doc_end[:, f_idx] == doc_end[:, f_idx - 1])[:, None, None].to(acc)
                    if self.gamma != 1.0:
                        dM = dM * self.gamma
                    dM, got_s = step(dM, *args)
                    if doc_c is not None:
                        got_s = got_s * (doc_c[:, f_idx + 2] == doc_end[:, f_idx:f_idx + 1])[..., None].to(acc)
                    reads.append(got_s)
            if keep_last:
                f = n - 2
                if doc_end is not None and f > 0:
                    dM = dM * (doc_end[:, f] == doc_end[:, f - 1])[:, None, None].to(acc)
                if self.gamma != 1.0:
                    dM = dM * self.gamma
                if on_triton(dM) and dM.dtype == torch.float32 and not torch.compiler.is_compiling():
                    from .lex_kernel import can_triton_lex_fold, lex_fold_read_triton
                    if can_triton_lex_fold(dM, rows0):
                        dM, _ = lex_fold_read_triton(dM, rows0[:, f], lv0[:, f], s0[:, f], v0[:, f], rows1[:, f], lv1[:, f], s1[:, f], v1[:, f])
                    else:
                        dM = self._fold_one(dM, rows0[:, f], lv0[:, f], s0[:, f], v0[:, f], rows1[:, f], lv1[:, f], s1[:, f], v1[:, f])
                else:
                    dM = self._fold_one(dM, rows0[:, f], lv0[:, f], s0[:, f], v0[:, f], rows1[:, f], lv1[:, f], s1[:, f], v1[:, f])
            if not reads:
                return x_pre, dM
            out_tail = torch.cat(reads, dim=1) * self._is_key(idx[:, 2 * C_loc:])[..., None].to(acc)
            delta_tail = self.o_ent(out_tail.to(self.o_ent.weight.dtype)).to(x_pre.dtype)
            x_out = torch.cat((x_pre[:, :2 * C_loc], x_pre[:, 2 * C_loc:] + delta_tail), dim=1)
            return x_out, dM

    def fresh(self, B, device, dtype):
        """Streaming state entries for `SLM.init_state`."""
        acc = torch.float32 if torch.empty((), dtype=dtype).element_size() < 4 else dtype
        ldm = torch.zeros(B, self.K, self.dv, device=device, dtype=acc)
        return {
            "lex_dM": ldm,
            "_lex_zero_ref": ldm,
            "_lex_zero_ver": ldm._version,
            "lex_prev": torch.full((B,), PAD, dtype=torch.long, device=device),
            "lex_buf": [],
            "lex_pend": None,
            "lex_has": False,
        }

    def read_and_file(self, tok, x_pre, st):
        """Streaming `step` (tok: (B,), x_pre: (B, 1, d)) or `prefill` (tok: (B, L), x_pre: (B, L, d)).
        Zero GPU launches on chunks 0..1 (`not st['lex_has']`); fused 1-launch Triton read on CUDA fp32 inference."""
        id0 = tok.unsqueeze(1) if tok.ndim == 1 else tok
        rag = isinstance(st.get("pos"), torch.Tensor)
        if rag:
            lb = st["lex_buf_rag"]
            C_loc = lb[0].shape[1]
            c_b = st["pos"] % C_loc
            b_all = torch.arange(id0.shape[0], device=id0.device)
            lb[0][b_all, c_b] = id0[:, 0]
            lb[1][b_all, c_b] = x_pre[:, 0]
            if not st.get("_lex_has_any", False):
                return x_pre
        else:
            lb = st.get("lex_buf_rag")
            if lb is not None and not st["lex_buf"]:
                C_loc = lb[0].shape[1]
                c0 = int(st["pos"]) % C_loc
                L_cur = id0.shape[1]
                lb[0][:, c0:c0 + L_cur] = id0
                lb[1][:, c0:c0 + L_cur] = x_pre
            else:
                st["lex_buf"].append((id0, x_pre))
            if not st["lex_has"]:
                return x_pre
        dM = st["lex_dM"]
        acc = dM.dtype
        lk = _lex_kernels() if (dM.is_cuda and acc == torch.float32 and not torch.is_grad_enabled()) else None
        with torch.autocast("cuda", enabled=False):
            if lk is not None:
                out = lk.lex_ent_read_triton(id0, dM, self._h_mul1, self._h_mul2, self._h_add, self._h_off, self.blk, self.vocab_lo)
            else:
                B, L = id0.shape
                li0, lv0 = self._hash(id0, acc)
                rows_off = (torch.arange(B, device=dM.device) * self.K).view(B, 1, 1)
                got0 = (dM.reshape(B * self.K, self.dv).index_select(0, (li0 + rows_off).reshape(-1)).view(B, L, self.A, self.dv)
                        * lv0.unsqueeze(-1)).sum(dim=2)
                out = got0 * self._is_key(id0)[..., None].to(acc)
            delta = self.o_ent(out.to(self.o_ent.weight.dtype))
            if rag:
                delta = delta * st["lex_has"][:, None, None].to(delta.dtype)
            return x_pre + delta.to(x_pre.dtype)

    def read_and_file_graph(self, tok_g, x_pre, lex_buf_rag, dM, lex_has_t, c_g, rag, lex_has_flag, sk_step):
        """CUDA-Graph-safe `read_and_file` for `n == 1` decode: writes `lex_buf_rag` in-place via `vec_write_step`
        (for both ragged and non-rag static chunk buffers) and runs fixed-shape read when `lex_has_flag` is True."""
        if lex_buf_rag is not None:
            sk_step.vec_write_step(lex_buf_rag[0], tok_g, c_g)
            sk_step.vec_write_step(lex_buf_rag[1], x_pre[:, 0], c_g)
        if not lex_has_flag:
            return x_pre
        id0 = tok_g.unsqueeze(1)
        acc = dM.dtype
        lk = _lex_kernels() if (dM.is_cuda and acc == torch.float32) else None
        with torch.autocast("cuda", enabled=False):
            if lk is not None:
                out = lk.lex_ent_read_triton(id0, dM, self._h_mul1, self._h_mul2, self._h_add, self._h_off, self.blk, self.vocab_lo)
            else:
                B = id0.shape[0]
                li0, lv0 = self._hash(id0, acc)
                rows_off = (torch.arange(B, device=dM.device) * self.K).view(B, 1, 1)
                got0 = (dM.reshape(B * self.K, self.dv).index_select(0, (li0 + rows_off).reshape(-1)).view(B, 1, self.A, self.dv)
                        * lv0.unsqueeze(-1)).sum(dim=2)
                out = got0 * self._is_key(id0)[..., None].to(acc)
            delta = self.o_ent(out.to(self.o_ent.weight.dtype))
            if rag:
                delta = delta * lex_has_t[:, None, None].to(delta.dtype)
            return x_pre + delta.to(x_pre.dtype)

    def end_rows(self, st, done_t):
        """Per-stream chunk-end consolidation for ragged batched decoding."""
        lb = st["lex_buf_rag"]
        id0 = lb[0].index_select(0, done_t)
        x_chunk = lb[1].index_select(0, done_t)
        id1 = torch.cat((st["lex_prev"].index_select(0, done_t).unsqueeze(1), id0[:, :-1]), dim=1)
        st["lex_prev"].index_copy_(0, done_t, id0[:, -1])
        pend_has, p_id0, p_id1, p_x = st["lex_pend_rag"]
        sub_loc = pend_has.index_select(0, done_t).nonzero()[:, 0]
        if len(sub_loc):
            sub = done_t.index_select(0, sub_loc)
            acc = st["lex_dM"].dtype
            with torch.autocast("cuda", enabled=False):
                v0, g0_raw, v1, g1_raw = self._project_writes(p_x.index_select(0, sub), acc)
                st["lex_dM"].index_copy_(
                    0, sub,
                    self._consolidate_chunk(
                        st["lex_dM"].index_select(0, sub),
                        p_id0.index_select(0, sub), p_id1.index_select(0, sub),
                        v0, g0_raw, v1, g1_raw,
                    ),
                )
            st["lex_has"].index_fill_(0, sub, True)
            st["_lex_has_any"] = True
            clear_lex_zero(st)
        pend_has.index_fill_(0, done_t, True)
        p_id0.index_copy_(0, done_t, id0)
        p_id1.index_copy_(0, done_t, id1)
        p_x.index_copy_(0, done_t, x_chunk)

    def end(self, st):
        """Chunk-end consolidation for streaming `step` / `prefill`: computes `id1` once per chunk, folds previous chunk
        `c-1` (strict `0..c-2` lag), and queues chunk `c` into `lex_pend`, matching `forward` to fp64 precision."""
        lb = st.get("lex_buf_rag")
        if lb is not None and not st["lex_buf"]:
            id0 = lb[0].clone()
            x_chunk = lb[1].clone()
        else:
            toks, xs = zip(*st["lex_buf"])
            st["lex_buf"] = []
            id0 = torch.cat(toks, dim=1)
            x_chunk = torch.cat(xs, dim=1)
        id1 = torch.cat((st["lex_prev"].unsqueeze(1), id0[:, :-1]), dim=1)
        if not st["lex_prev"].requires_grad and st["lex_prev"].shape == id0[:, -1].shape:
            st["lex_prev"].copy_(id0[:, -1])
        else:
            st["lex_prev"] = id0[:, -1].clone()
        cur = (id0, id1, x_chunk)
        pend = st["lex_pend"]
        if pend is not None:
            p_id0, p_id1, p_x = pend
            acc = st["lex_dM"].dtype
            with torch.autocast("cuda", enabled=False):
                v0, g0_raw, v1, g1_raw = self._project_writes(p_x, acc)
                new_lex = self._consolidate_chunk(st["lex_dM"], p_id0, p_id1, v0, g0_raw, v1, g1_raw)
            if not st["lex_dM"].requires_grad and new_lex.shape == st["lex_dM"].shape and new_lex.device == st["lex_dM"].device:
                st["lex_dM"].copy_(new_lex)
            else:
                st["lex_dM"] = new_lex
            st["lex_has"] = True
            clear_lex_zero(st)
        st["lex_pend"] = cur
