"""A looped transformer with a weight-overlay memory, sized under 1M parameters.

Three kinds of state, from most exact to most durable:

  KV window   attention sees the previous chunk and the current one (128-256 tokens), exactly.
  overlay dM  a per-conversation offset on the memory matrix M, stored (keys, dv). When a chunk
              fills, its tokens are folded into dM by one delta-rule step, so older context
              survives as modified weights.
  weights     everything trained, including M itself.

Thinking: after one prelude block, the same `n_loop` blocks are applied again and again to each
token (a latent thought chain). After every pass the token reads the memory, then a halt gate
decides whether it is done. Tokens that stop keep their state while the others carry on, up to
`max_loops` passes.

Thoughts: a pass before the last can say a thought, one item of a chain: up to `slots` tokens,
read from the pass's state side by side (slot k reads the state through a fixed reshuffle of its
units, so several tokens fit in one vector). With `feed`, the tokens a pass said are embedded as
input tokens are and added to the state the next pass starts from: the loop reads its own
thoughts back, as it would from a scratchpad, without their taking room in the conversation.

What a token writes to the overlay is fixed by its first pass, before it has read any memory.
That keeps write keys independent of memory contents, and it is what lets `forward` train on
whole conversations in parallel. `step` is the same computation one token at a time with caches;
tests/test_core.py checks the two agree.

Memory sets: `write_set` returns the overlay a blank model writes after reading a text. Overlays
add, so the harness can load such a set into a running conversation (see harness.py).

Vocabulary: bytes and protocol tokens are embedded by the base weights. Word tokens (`words` > 0)
get their vectors from `vocab`, a table that is saved apart from the model and does not count
toward its size; the base weights only hold the projection that reads it.
"""
import functools
import math
import os
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from .tok import BYTES, PAD, VOCAB, Vocab


@dataclass
class Config:
    vocab: int = VOCAB
    d: int = 168
    n_head: int = 6
    head: int = 0       # width of one attention head; 0 = d / n_head. 16-bit attention needs a multiple of 8
    kv_heads: int = 0   # heads of keys and values; 0 = one for each query head. Fewer are shared by groups of query heads (see `Block`)
    mlp: int = 504
    n_pre: int = 1      # blocks run once per token
    n_loop: int = 2     # weight-tied blocks, iterated up to max_loops times
    max_loops: int = 8
    chunk: int = 128    # KV window = previous chunk + current chunk
    dk: int = 256       # overlay key size (roughly how many associations it can hold)
    dv: int = 64        # overlay value size
    pass_emb: bool = True  # tell the shared blocks which loop pass they are in
    expand: int = 0     # overlay key space after a fixed random expansion (0 = use the dk query as is)
    active: int = 32    # units left on in an expanded key
    words: int = 0      # word tokens, on top of the base vocabulary
    dw: int = 64        # size of a word's vector in the vocabulary table
    in_proj: bool = False  # words are read through a projection of their own, not the one that scores them
    slots: int = 1      # tokens a pass can say as a thought (one item of a chain of thought)
    feed: bool = False  # the next pass reads back the thought a pass said
    point: int = 0      # width of the key a pass points with at a place in its attention window (0 = it cannot point)
    ahead: bool = False  # a place's key for being pointed at also holds what stands one and two places after it (see `SLM.spots`)
    nowhere: bool = False  # the pointer has a place of its own for "nowhere", which a pass can be taught to choose (see `SLM.nulls`)

    @property
    def hd(self):
        return self.head or self.d // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, x.shape[-1:], self.w, 1e-6)


def stop_cut(thr, device):
    """Stop-probability threshold(s) -> the matching threshold(s) on the gate's logit."""
    return torch.logit(torch.as_tensor(thr, dtype=torch.float32, device=device))


def wide(t):
    """t in at least 32 bits: a softmax or a gate's loss is not taken in 16."""
    return t.to(torch.promote_types(t.dtype, torch.float32))


def _shift(t):
    """(B, T, .) -> each position holds what the one before it held; zeros first."""
    return F.pad(t, (0, 0, 1, 0))[:, :-1]


SPAN = 32  # the longest stretch of tokens a pass can point at

_ROPE = {}  # the training pass's rotary tables, by (length, head width, device)


def rope(start, n, hd, device):
    """Rotary phases for positions start..start+n-1, as (cos, sin) pairs (n, 1, 1, hd/2, 2).

    Angles are computed in float64 because positions keep growing over a long conversation.
    The table from position 0 (a whole conversation, in training) is kept on the device: building
    it on the CPU and copying it over every step makes the host wait for the GPU.
    """
    key = (n, hd, str(device))
    if start or key not in _ROPE:
        freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        ang = torch.arange(start, start + n, dtype=torch.float64)[:, None] * freq
        cis = torch.stack((ang.cos(), ang.sin()), -1).float().to(device)[:, None, None]
        if start:
            return cis
        _ROPE[key] = cis
    return _ROPE[key]


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.hd = c.n_head, c.hd  # heads need not add up to d: attention has its own width
        # Grouped keys and values (`kv_heads`): g heads of them serve h query heads, query head i reading head i // (h / g).
        # A token then carries g keys and values, not h: less to project, to copy and to keep in the window at inference.
        self.g = c.kv_heads or c.n_head
        assert self.h % self.g == 0, "the query heads must divide evenly among the heads of keys and values"
        self.n1, self.n2 = RMSNorm(c.d), RMSNorm(c.d)
        self.qkv = nn.Linear(c.d, (self.h + 2 * self.g) * self.hd, bias=False)  # queries, then keys, then values
        self.proj = nn.Linear(self.h * self.hd, c.d, bias=False)
        self.fc = nn.Linear(c.d, c.mlp, bias=False)
        self.out = nn.Linear(c.mlp, c.d, bias=False)

    def keys(self, x, cis):
        """-> queries (B, h, n, hd) and the tokens' keys|values (B, g, n, 2*hd)."""
        (B, n, d), h, g = x.shape, self.h, self.g
        qkv = self.qkv(self.n1(x)).view(B, n, 1, h + 2 * g, self.hd)
        a, b = wide(qkv[..., :h + g, :].unflatten(-1, (-1, 2))).unbind(-1)  # each pair of units is turned by its position's angle,
        cos, sin = cis.unbind(-1)                                            # q and k together; in 32 bits even when the rest is in 16
        qk = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        return qk[:, :, :h].transpose(1, 2), torch.cat((qk[:, :, h:], qkv[:, :, 0, h + g:]), -1).transpose(1, 2)

    def finish(self, x, att):
        x = x + self.proj(att.transpose(1, 2).flatten(2))
        return x + self.out(F.gelu(self.fc(self.n2(x))))

    def forward(self, x, cis, C):
        """Whole sequence at once: each chunk of C tokens attends to itself, causally, and to the
        chunk before.

        No mask tensor is built. A sequence's first chunk has no chunk before it and is run on
        its own, causal over its own C keys. The others attend over 2C keys (the chunk before,
        then their own) under a causal mask aligned to the lower right: query i sees keys up to
        C + i. PyTorch's fused attention kernels apply both kinds themselves, where an explicit
        mask (B * n, 1, C, 2C) takes a slower path: on an RTX 4080 a block's attention at
        training shapes, forward and backward, took 1.65 ms with the mask and 1.1 ms this way,
        and 0.55 ms for sheets of one chunk, which no longer attend over C keys of padding.
        Compiled code (`SLM.compile_conv`) gets the second mask written out as a (C, 2C) table:
        the compiler cannot trace the object that stands for it."""
        B, n, shared = x.shape[0], x.shape[1] // C, self.g != self.h
        q, kv = self.keys(x, cis)
        q, kv = q.unflatten(2, (n, C)), kv.unflatten(2, (n, C))
        k, v = kv[:, :, 0].chunk(2, -1)
        att = F.scaled_dot_product_attention(q[:, :, 0], k, v, is_causal=True, enable_gqa=shared)[:, :, None]  # (B, h, 1, C, hd)
        if n > 1:
            k, v = torch.cat((kv[:, :, :-1], kv[:, :, 1:]), 3).transpose(1, 2).flatten(0, 1).chunk(2, -1)  # (B*(n-1), g, 2C, hd)
            if torch.compiler.is_compiling():
                bias = torch.arange(2 * C, device=x.device) - C <= torch.arange(C, device=x.device)[:, None]
            else:
                bias = causal_lower_right(C, 2 * C)
            rest = F.scaled_dot_product_attention(q[:, :, 1:].transpose(1, 2).flatten(0, 1), k, v, attn_mask=bias, enable_gqa=shared)
            att = torch.cat((att, rest.unflatten(0, (B, n - 1)).transpose(1, 2)), 2)
        return self.finish(x, att.flatten(2, 3))

    def step(self, x, cis, add):
        """One new token per stream. add: given the token's keys|values (B, g, 1, 2 * hd), files
        them in the window and returns those of every token it attends to, itself last."""
        q, new = self.keys(x, cis)
        k, v = add(new).chunk(2, -1)
        return self.finish(x, F.scaled_dot_product_attention(q, k, v, enable_gqa=self.g != self.h))


def exact(f):
    """Run a memory method in full precision even when the caller is in 16-bit autocast, unless
    the overlay has been told that half precision will do (`half`)."""
    @functools.wraps(f)
    def run(self, *args, **kw):
        if self.half:
            return f(self, *args, **kw)
        with torch.autocast("cuda", enabled=False):
            return f(self, *args, **kw)
    return run


class _Top(torch.autograd.Function):
    """(q @ R.T).topk(k), with a backward that reads only the k chosen rows of R. The plain one
    scatters the gradient into a (.., keys) tensor that is nearly all zeros and multiplies it by
    the whole of R, which was a sixth of a training step's arithmetic."""

    @staticmethod
    def forward(ctx, q, R, k):
        top, idx = (q @ R.T).topk(k, dim=-1)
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


class _Head(torch.autograd.Function):
    """The cross-entropy of rows h (N, d), scored by `table` (V, d), against y and against tgt, and
    S = sum_i coef_i * CE(tgt_i). -> (S, CE against y; no gradient, it only sets the halt targets).

    The gradient of S is formed here, `block` rows at a time, and kept; backward only scales it.
    So no (N, vocabulary) tensor outlives its block, and the head is run once: keeping the logits
    for backward took a third more memory, and computing them again there a second pass."""

    @staticmethod
    def forward(ctx, h, table, y, tgt, coef, block):
        kw = {"dtype": torch.promote_types(h.dtype, torch.float32), "device": h.device}  # the softmax is not taken in 16 bits
        ce, gh, gt, total = torch.empty(len(h), **kw), torch.empty_like(h), torch.zeros(table.shape, **kw), torch.zeros((), **kw)
        low = None
        for s in range(0, len(h), block):
            hb, yb, tb, cb = h[s:s + block], y[s:s + block, None], tgt[s:s + block, None], wide(coef[s:s + block, None])
            logits = F.linear(hb, table)
            low = table.to(logits.dtype) if low is None else low
            lsm = F.log_softmax(wide(logits), -1)
            ce[s:s + block] = -lsm.gather(1, yb)[:, 0]
            total -= (lsm.gather(1, tb) * cb).sum()
            g = lsm.exp_().scatter_add_(1, tb, -torch.ones_like(cb)).to(logits.dtype)  # softmax - target: d CE / d logits, in place
            gh[s:s + block] = cb * (g @ low)                                            # each row's coefficient goes on the small side
            gt += wide(g.T @ (hb * cb).to(g.dtype))
        ctx.save_for_backward(gh, gt.to(table.dtype))
        ctx.mark_non_differentiable(ce)
        return total, ce

    @staticmethod
    def backward(ctx, g, _):
        gh, gt = ctx.saved_tensors
        return gh * g, gt * g, None, None, None, None


class Overlay(nn.Module):
    """Associative memory: a trained matrix M plus an overlay dM written during the conversation.

    Read:  r_t = M q_t + dM z_t, added to the residual stream at the end of every loop pass. q is
           the token's query; z is its key code, which is q itself or, with `expand`, a sparse
           expansion of q (see `code`). dM is stored transposed, (keys, dv): one row per key unit.
    Write: at a chunk boundary, each token t of the chunk binds the key of the token before it
           (taken on that token's first pass) to value v_t. A later position in a similar context
           then retrieves what followed last time. A learned gate scales each write.
    """

    half = False  # set by training in bf16: the memory's matrix products and top-k may run in 16 bits

    def __init__(self, c):
        super().__init__()
        self.active = c.active
        if c.expand:  # rebuilt from the seed on every load, so it is neither trained nor stored
            rows = torch.randn(c.expand, c.dk, generator=torch.Generator().manual_seed(0))
            self.register_buffer("R", F.normalize(rows, dim=-1), persistent=False)
        self.norm = RMSNorm(c.d)
        self.q = nn.Linear(c.d, c.dk, bias=False)
        self.v = nn.Linear(c.d, c.dv, bias=False)
        self.o = nn.Linear(c.dv, c.d, bias=False)
        self.gate = nn.Linear(c.d, 1)
        self.M = nn.Parameter(torch.zeros(c.dv, c.dk))
        self.eta = nn.Parameter(torch.zeros(()))  # write step size = 2 * sigmoid(eta)
        nn.init.constant_(self.gate.bias, -1.0)

    @exact
    def query(self, x):
        """-> normalised state h, query q, key code z."""
        h = self.norm(x.to(self.M.dtype))
        q = F.normalize(self.q(h), dim=-1)
        return h, q, self.code(q)

    def code(self, q):
        """Key code of a query. With `expand`, q is projected through a fixed random matrix and only
        the `active` strongest units stay on. Similar queries still share units, unrelated ones
        almost never do, so the overlay gets many more usable key directions at no parameter cost.
        An expanded code is kept sparse, as (unit indices, unit weights), each (..., active).
        """
        if not hasattr(self, "R"):
            return q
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
        return val.new_zeros(*val.shape[:-1], len(self.R)).scatter(-1, idx, val)

    def recall(self, z, dM):
        """dM z. z: codes (..., C, .); dM: (..., keys, dv), one overlay per leading index -> (..., C, dv).

        A sparse code only touches its `active` rows of dM, so this is a weighted row lookup: all
        the overlays are laid end to end as one table and each code indexes into its own.
        """
        if not isinstance(z, tuple):
            return z @ dM
        idx, val = z
        keys, dv = dM.shape[-2:]
        first = torch.arange(dM.numel() // (keys * dv), device=idx.device).view(*dM.shape[:-2], 1, 1) * keys
        got = F.embedding_bag((idx + first).flatten(0, -2), dM.reshape(-1, dv), per_sample_weights=val.flatten(0, -2), mode="sum")
        return got.view(*val.shape[:-1], dv)

    @exact
    def read(self, q, z, dM):
        return self.o(q @ self.M.T + self.recall(z, dM))

    @exact
    def record(self, h, valid):
        """What a token would write: its value, and a gate that is shut on padding."""
        return self.v(h), torch.sigmoid(self.gate(h)) * valid[..., None]

    @exact
    def consolidate(self, dM, q, z, v, g):
        """One preconditioned delta-rule step on sum_t g_t |v_t - (M q_t + dM z_t)|^2, for the write
        keys (q, z) of one chunk.

        Writing the error rather than the value makes a new binding replace an old one for the same
        key. `crowd` counts the gated writes sharing a key direction and divides the step between
        them, which keeps the step from overshooting when keys are correlated.

        Sparse codes are written sparsely: each token only adds to its `active` rows of dM, and
        the overlaps between codes come from row lookups too. Same result as writing them out in
        full, about a third faster on long conversations.
        """
        err = v - (q @ self.M.T + self.recall(z, dM))
        if not isinstance(z, tuple):
            crowd = ((z @ z.transpose(1, 2)).abs() @ g).clamp(min=1.0)
            return dM + z.transpose(1, 2) @ (2 * torch.sigmoid(self.eta) * g / crowd * err)
        idx, val = z  # (B, C, active)
        (B, K, dv), C = dM.shape, idx.shape[1]
        codes = val.new_zeros(B, K, C).scatter(1, idx.transpose(1, 2), val.transpose(1, 2))  # one column per token
        crowd = (self.recall(z, codes).abs() @ g).clamp(min=1.0)                             # recall gives z z^T
        step = 2 * torch.sigmoid(self.eta) * g / crowd * err
        rows = idx + torch.arange(B, device=idx.device).view(B, 1, 1) * K
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        return dM.reshape(B * K, dv).index_add(0, rows.flatten(), add).view(B, K, dv)

    @exact
    def plan(self, q, z, v, g):
        """`consolidate` for all the chunks of a conversation, the part that does not depend on
        the overlay: what each key returns from M, how crowded its direction is, and so how
        large its step is. Done once for every chunk together, it leaves `write` little to do
        chunk after chunk, which is where a training step spent a third of its operations.
        q (B, n, C, dk), z sparse codes (B, n, C, active), v (B, n, C, dv), g (B, n, C, 1)
        -> for each chunk: its keys' rows and weights, what M returns, the values, the step sizes."""
        idx, val = z
        (B, n, C, _), K = idx.shape, len(self.R)
        one = lambda t: t.flatten(0, 1)  # every chunk a batch entry of its own
        codes = val.new_zeros(B * n, K, C).scatter(1, one(idx).transpose(1, 2), one(val).transpose(1, 2))
        crowd = (self.recall((one(idx), one(val)), codes).abs() @ one(g)).clamp(min=1.0)
        scale = (2 * torch.sigmoid(self.eta) * one(g) / crowd).unflatten(0, (B, n))
        rows = idx + torch.arange(B, device=idx.device).view(B, 1, 1, 1) * K  # in the overlays laid end to end
        return list(zip(*(t.unbind(1) for t in (rows, val, q @ self.M.T, v, scale))))

    @exact
    def write(self, dM, rows, val, slow, v, scale):
        """One chunk's writes into dM (B, keys, dv), from what `plan` prepared: `consolidate`."""
        B, K, dv = dM.shape
        laid = dM.reshape(B * K, dv)
        back = F.embedding_bag(rows.flatten(0, 1), laid, per_sample_weights=val.flatten(0, 1), mode="sum").view(B, -1, dv)
        step = scale * (v - (slow + back))
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        return laid.index_add(0, rows.flatten(), add).view(B, K, dv)


class SLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.tok = c, BYTES  # tok: the Vocab whose word list `vocab` holds vectors for
        self._table = {}             # see table()
        self.emb = nn.Embedding(c.vocab, c.d)
        if c.words:
            self.vocab = nn.Parameter(torch.randn(c.words, c.dw) / math.sqrt(c.dw))  # memory, not base weights
            self.word = nn.Linear(c.dw, c.d, bias=False)
            if c.in_proj:
                self.word_in = nn.Linear(c.dw, c.d, bias=False)
        self.pre = nn.ModuleList(Block(c) for _ in range(c.n_pre))
        self.loop = nn.ModuleList(Block(c) for _ in range(c.n_loop))
        self.mem = Overlay(c)
        self.norm = RMSNorm(c.d)
        self.halt = nn.Linear(c.d, 1)
        self.passes = nn.Parameter(torch.zeros(c.max_loops, c.d))
        if c.pass_emb:
            nn.init.normal_(self.passes, std=0.02)
        if c.slots > 1:  # slot k reads the state with its units reordered and some negated: kept with the weights, never trained
            seeded = [torch.Generator().manual_seed(k) for k in range(c.slots)]  # a slot is the same however many there are
            self.register_buffer("order", torch.stack([torch.arange(c.d)] + [torch.randperm(c.d, generator=g) for g in seeded[1:]]))
            self.register_buffer("flip", torch.stack([torch.ones(c.d)] + [torch.randint(0, 2, (c.d,), generator=g) * 2.0 - 1 for g in seeded[1:]]))
        if c.feed:
            self.says = nn.Linear(c.d, c.slots + bool(c.point))  # does slot k of this pass hold a thought? and, last, does the pass point?
            self.fed = nn.Parameter(torch.zeros(c.slots, c.d))   # how strongly each unit takes a thought read back; starts at nothing
        if c.point:
            assert c.feed, "a pass points at a place for the next pass to read"
            self.aim = nn.Linear(c.d, 2 * c.point, bias=False)  # a pass's queries: for the first and for the last token of what it points at
            self.spot = nn.Linear(c.d, c.point, bias=False)     # a position's key: what stands there, as the prelude leaves it
            if c.ahead:  # and what stands one and two places after it: starts at nothing (below)
                self.after = nn.Linear(c.d, 2 * c.point, bias=False)
            if c.nowhere:  # the key of no place: what a pass's query has to beat to point anywhere; starts at nothing (a score of 0)
                self.none = nn.Parameter(torch.zeros(c.point))
            self.aimed = nn.Parameter(torch.zeros(2, c.d))      # how strongly each unit takes the states at those two tokens; starts at nothing
        depth = c.n_pre + c.n_loop * c.max_loops
        for name, p in self.named_parameters():
            if p.ndim == 2 and name not in ("mem.M", "passes", "vocab", "fed", "aimed"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * depth) if name.endswith(("proj.weight", "out.weight")) else 0.02)
        nn.init.zeros_(self.halt.weight)
        if c.point and c.ahead:
            nn.init.zeros_(self.after.weight)
        nn.init.constant_(self.halt.bias, -2.0)  # start out using every loop; stopping is learned
        if c.feed:
            nn.init.zeros_(self.says.weight)
            nn.init.constant_(self.says.bias, -4.0)  # start out saying no thoughts

    def n_params(self):
        """Base weights. The vocabulary table is memory and is not counted."""
        return sum(p.numel() for name, p in self.named_parameters() if name != "vocab")

    def table(self, read=False):
        """One vector per token id: the table that scores tokens as outputs or, with `read`, the
        one that embeds them as inputs. They are one table unless words are read through a
        projection of their own (`in_proj`). Scoring pushes words that can stand in the same
        places towards each other; a separate projection for reading lets the model still tell
        them apart when it has to find one of them again in its context.

        Projecting every word vector is too much to redo for each generated token, so outside
        training the result is kept until one of the weights it is built from changes.
        """
        if not self.c.words:
            return self.emb.weight
        read = read and self.c.in_proj
        proj = self.word_in if read else self.word
        if self.training or torch.is_grad_enabled():
            return torch.cat((self.emb.weight, proj(self.vocab)))
        stamp = [(p._version, p.data_ptr(), p.dtype) for p in (self.emb.weight, self.vocab, proj.weight)]
        if self._table.get(read, (None,))[0] != stamp:
            self._table[read] = stamp, torch.cat((self.emb.weight, proj(self.vocab)))
        return self._table[read][1]

    def train(self, mode=True):
        self._table = {}  # the weights are about to move, or just have
        return super().train(mode)

    def _open(self, idx, cis=None):
        """Embed idx (B, T) and run the prelude. -> x, rotary phases."""
        (B, T), C, dev = idx.shape, self.c.chunk, idx.device
        assert T % C == 0, "length must be a multiple of the chunk size"
        cis = rope(0, T, self.c.hd, dev) if cis is None else cis
        x = F.embedding(idx, self.table(read=True))
        for blk in self.pre:
            x = blk(x, cis, C)
        return x, cis

    def write_set(self, idx, sweeps=1, spent=None):
        """The overlay a blank model writes after reading idx (B, n * chunk): a memory set, (B, keys, dv).

        The text is written chunk after chunk into the one overlay, exactly as a conversation is.
        Only the first loop pass is needed, because that is what fixes a token's write.
        `sweeps` repeats the write over the whole text. Each repeat corrects what the last one
        left wrong, so a set holds more (see probe.py); it costs no further pass of the model.
        `spent`, a list, collects the summed write gates, for the loss.
        """
        x, cis = self._open(idx)
        y = x + self.passes[0]
        for blk in self.loop:
            y = blk(y, cis, self.c.chunk)
        h, q, z = self.mem.query(y)
        fold = lambda t: t.unflatten(1, (-1, self.c.chunk))
        kq, kz = fold(_shift(q)), self.mem.each(z, lambda t: fold(_shift(t)))
        v, g = map(fold, self.mem.record(h, idx != PAD))
        if spent is not None:
            spent.append(g.sum())
        dM = q.new_zeros(len(idx), self.c.expand or self.c.dk, self.c.dv)
        for s in list(range(kq.shape[1])) * sweeps:
            dM = self.mem.consolidate(dM, kq[:, s], self.mem.each(kz, lambda t: t[:, s]), v[:, s], g[:, s])
        return dM

    def write_sets(self, sheets, sweeps=1, spent=None, used=None):
        """Memory sets for sheets (B, S, n * chunk), padded to a common length; an all-padding
        sheet gives an empty set. -> (B, S, keys, dv). Sheets are grouped by how many chunks they
        fill, so the padding costs nothing.
        used: the chunks each sheet fills, as a list (`slm.data.chunks_used`). Training reads it
        from the batch while that is still on the CPU; found here, it makes the host wait for the GPU."""
        flat, C = sheets.flatten(0, 1), self.c.chunk
        if used is None:
            used = (((flat != PAD).sum(1) + C - 1) // C).tolist()
        out = self.mem.M.new_zeros(len(flat), self.c.expand or self.c.dk, self.c.dv)
        for n in sorted(set(used) - {0}):
            rows = [i for i, u in enumerate(used) if u == n]
            for k in range(0, len(rows), max(1, 32768 // (n * C))):  # bounded work per call
                at = torch.tensor(rows[k:k + max(1, 32768 // (n * C))])
                at = (at.pin_memory() if flat.is_cuda else at).to(flat.device, non_blocking=True)
                out[at] = self.write_set(flat[at, :n * C], sweeps, spent)
        return out.unflatten(0, sheets.shape[:2])

    def slot(self, h, k):
        """States (..., d) as slot k reads them: score the result against the token table."""
        return h if k == 0 else h[..., self.order[k]] * self.flip[k]

    def feeds(self):
        """A table per slot: each token as the next pass reads it back from that slot, which is its
        input vector laid where the slot reads and scaled by `fed`."""
        read = self.table(read=True)
        out = [read * self.fed[0]]
        for k in range(1, self.c.slots):  # the reverse of `slot`: unit order[k][i] of the state is what slot k reads as unit i
            out.append(torch.zeros_like(read).index_copy(1, self.order[k], read * self.flip[k]) * self.fed[k])
        return out

    def reread(self, h, table, on, given=None, said=None, feeds=None):
        """What the next pass reads back: the thought this pass said, embedded as input tokens are
        and laid where its slots read. -> (B, T, d), zero where no thought was said.

        h: the pass's states (B, T, d), normed. on: (B, T), the positions that go on to another pass.
        given: (B, T, slots) the thoughts the data has for this pass, -1 for none (training).
        Without it the thoughts are the model's own: slot k holds one where `says` holds that it
        and every slot before it do, and the token is the one the slot scores highest.
        said: a list that collects those tokens, (B, T, slots) with -1 for none.
        feeds: `self.feeds()`, when the caller has it already."""
        c = self.c
        if given is None:
            has = (self.says(h)[..., :c.slots] > 0).cumprod(-1).bool() & on[..., None]
            given = torch.full(has.shape, -1, device=h.device)
            if not has.any():
                if said is not None:
                    said.append(given)
                return h.new_zeros(h.shape)
            for k in range(c.slots):
                m = has[..., k]
                if m.any():
                    given[..., k][m] = F.linear(self.slot(h[m], k), table).argmax(-1)
        has = (given >= 0) & on[..., None]
        if said is not None:
            said.append(torch.where(has, given, -1))
        feeds = feeds or self.feeds()  # given thoughts take no data-dependent step: training never waits for the GPU here
        return sum(F.embedding(given[..., k].clamp(min=0), feeds[k]) * has[..., k, None] for k in range(c.slots)).to(h.dtype)

    def spots(self, place):
        """Every position's key for being pointed at: `spot` of what the prelude left there and,
        with `ahead`, beside it what the positions one and two places on would add to it
        (`after`), for `aims` to add where they do not come after the pass that points.
        place (..., d) -> (..., point), or (..., 3 * point).

        Why. A pass finds a place by its key, and a place's own state is made causally: it
        holds what stands before it. So a pass could point at the word AFTER a word it knows
        (`if x then y`: y's place knows that `x then` precedes it) and never at the word BEFORE
        one (`if p and x then y`: nothing at p says that x follows). But every token of the
        prompt is already there when a pass points, so the key of a place can hold what
        follows it without any state looking ahead. With this, a chain can point at what its
        next step is, whichever side of the known word it stands on, and the next pass reads
        the word itself back from that place (`repoint`): the lookup of a word before a key,
        which attention did 0 times in 471 at a chain's later passes on 16 November, is not
        asked of attention any more. Proposed by a review of that night."""
        return torch.cat((self.spot(place), self.after(place)), -1) if self.c.ahead else self.spot(place)

    def aims(self, h, keys, b, t):
        """How strongly rows (b, t), whose states are h (K, d), point at each position of their
        attention windows: the chunk before and their own up to themselves. keys: `spot` of every
        position, (B, T, point). -> scores (K, 2, 2 * chunk) for the first and for the last token
        of the stretch, -inf after t, and the position each window starts at (K,)."""
        C = self.c.chunk
        base = (t // C - 1).clamp(min=0) * C
        at = base[:, None] + torch.arange(2 * C, device=t.device)
        mine = keys[b[:, None], at.clamp(max=keys.shape[1] - 1)]  # (K, 2C, point)
        if self.c.ahead:  # a place, then what the one and the two places after it add, where those are not after the pass that points
            P, mine = self.c.point, mine[..., :self.c.point]
            for j in (1, 2):
                on = at + j
                more = keys[b[:, None], on.clamp(max=keys.shape[1] - 1)][..., j * P:(j + 1) * P]
                mine = mine + more * (on <= t[:, None])[..., None]
        score = torch.einsum("kap,kwp->kaw", self.aim(h).unflatten(-1, (2, -1)), mine) / math.sqrt(self.c.point)
        return score.masked_fill((at > t[:, None])[:, None], float("-inf")), base

    def nulls(self, h):
        """The score of pointing nowhere, for the first and for the last token of a stretch:
        the pass's two queries against `none`, the key of no place. h (K, d) -> (K, 2).

        Why. Whether a pass points was read off its state alone (`says`), and the state does
        not know what the pointer will find: a pass that should point at what a thing follows
        from, where nothing gives it, pointed anyway (three times in four after 3,000 steps,
        17 November), and the word it read back was taken for the answer ("what gives x?",
        where no rule ends in x: 17% right). The scores of the places do not say it either: a
        place's score is a sum (its own key, and what the places after it add), so one
        followed by `then` and another word scores nearly as high as the one that matches,
        and the cross-entropy only ever asked that the right place wins. With a place of its
        own for "nowhere" the passes that should point at nothing are scored like the others:
        they have to rank every place below it (`loss`), and a pass points only where a place
        beats it (`repoint`). The `says` gate is then taught that such a pass points like any
        other of its chain: it is not asked to know what the pointer will find. Giving the
        gate the best score as it stood did not do this (`found`, tried the same night: no
        gain)."""
        return self.aim(h).unflatten(-1, (2, -1)) @ self.none / math.sqrt(self.c.point)

    def repoint(self, h, place, keys, on, given=None, aimed=None, here=None):
        """What the next pass reads back from the place this pass points at: the states the prelude
        left at the first and at the last token of the stretch, scaled by `aimed`. -> (B, T, d),
        zero where the pass points nowhere. The stretch can be any length: the pass names its two
        ends, and what stands between them is in the window for the next pass to read.

        place: the prelude's states, normed, (B, T, d); keys: `spot` of them.
        given: (B, 2, T) the positions the data has for this pass, -1 for none (training).
        Without it the place is the model's own: where `says` holds that the pass has a thought
        and points, the first token is the position its query scores highest in the window, and
        the last the best of that position and the SPAN - 1 after it.
        aimed: a list that collects the positions, (B, T, 2) with -1 for none.
        here: inference has one state a stream, h (B, 1, d): the newest token's, which stands at
        position `here` of `place`."""
        (B, T, d), c = h.shape, self.c
        if given is None:
            gate = self.says(h)
            has = (gate[..., 0] > 0) & (gate[..., -1] > 0) & on
            given = torch.full((B, 2, T), -1, device=h.device)
            if has.any():
                b, t = has.nonzero(as_tuple=True)
                score, base = self.aims(h[b, t], keys, b, t if here is None else torch.full_like(t, here))
                if c.nowhere:  # ... and only where a place beats the pointer's own "nowhere"
                    keep = score[:, 0].max(-1).values.float() > self.nulls(h[b, t])[:, 0].float()
                    b, t, score, base = b[keep], t[keep], score[keep], base[keep]
                first, w = score[:, 0].argmax(-1), torch.arange(score.shape[-1], device=h.device)
                last = score[:, 1].masked_fill((w < first[:, None]) | (w >= first[:, None] + SPAN), float("-inf")).argmax(-1)
                given[b, 0, t], given[b, 1, t] = base + first, base + last
        has = (given[:, 0] >= 0) & on
        if aimed is not None:
            aimed.append(torch.where(has[..., None], given.transpose(1, 2), -1))
        at = given.clamp(min=0)[..., None].expand(-1, -1, -1, d)  # (B, 2, T, d)
        got = place.gather(1, at[:, 0]) * self.aimed[0] + place.gather(1, at[:, 1]) * self.aimed[1]
        return (got * has[..., None]).to(h.dtype)

    def forward(self, idx, overlay=True, thr=0.5, explore=None, deep=False, sets=None, load_at=None, spent=None, thoughts=None, said=None,
                cis=None, points=None, aimed=None, rest=False):
        """Teacher-forced pass over whole conversations. idx: (B, T), T a multiple of the chunk size.

        thr      a token halts once the gate's stop probability exceeds this; a float or (B, T).
        explore  (B, T) bool: positions that ignore the gate and run every pass (training).
        deep     return per-pass (final states, stop logits, ran) stacked on dim 0, the token
                 table and, with `point`, each position's key for being pointed at, for the loss.
        sets     (B, S, keys, dv) memory sets, and load_at (B, S): the position from which each is
                 part of the overlay, the <end> of the call that loaded it (-1 = never loaded).
        thoughts (B, max_loops - 1, slots, T): with `feed`, the thoughts read back after each pass
                 are these (-1 = none), each at the position that says it, not the model's own.
        said     a list that collects, per pass, the thoughts read back (see `reread`).
        cis      the rotary table for these positions, when the caller has it (see `rope`).
        points   (B, max_loops - 1, 2, T): with `point`, the places read back after each pass are
                 these (first and last position, -1 = none), not the model's own.
        aimed    a list that collects, per pass, the places read back (see `repoint`).
        rest     with `deep`: look after each pass whether any token is still running, and if none
                 is, return the passes left as copies of the last (nothing ran in them). The look
                 makes the host wait for the GPU, so it is for batches where it pays: those in
                 which nothing is forced (`loss`).
        Otherwise returns (logits, {"dM": final overlay, "passes": loop passes spent, "tokens": n}).
        """
        c, (B, T), dev = self.c, idx.shape, idx.device
        C, n, table = c.chunk, idx.shape[1] // c.chunk, self.table()
        x, cis = self._open(idx, cis)
        place = F.rms_norm(x, x.shape[-1:]) if c.point else None  # what stands at each position, for a pass to point at
        keys = self.spots(place) if c.point else None
        if sets is not None and not overlay:
            sets = None
        active, real = torch.ones(B, T, dtype=torch.bool, device=dev), idx != PAD
        cut, passes, records = stop_cut(thr, dev), 0, []
        feeds = self.feeds() if c.feed else None
        fold = lambda t: t.unflatten(1, (n, C))  # (B, T, .) -> (B, chunks, C, .)
        think = self.quick if deep and self.quick else self.think  # compiled for training's shapes only: scoring stays as written
        for r in range(c.max_loops):
            if r and not deep and not active.any():  # scoring: every token has stopped, and the passes left would change nothing
                break
            if r and rest and not (active & real).any():  # padding is never read by a token before it, so only real tokens count
                records += [(h, stop, torch.zeros_like(active))] * (c.max_loops - r)
                break
            on = active[..., None]
            y, h, q, z = think(x, self.passes[r], on, cis)
            if r == 0:  # the overlay as each chunk sees it: everything written by the chunks before
                kq, kz = fold(_shift(q)), self.mem.each(z, lambda t: fold(_shift(t)))  # write keys: the token before
                v, g = map(fold, self.mem.record(h, real))
                if spent is not None:
                    spent.append(g.sum())
                dM, seen = q.new_zeros(B, c.expand or c.dk, c.dv), []
                plan = self.mem.plan(kq, kz, v, g) if overlay and c.expand else None
                for s in range(n):
                    seen.append(dM)
                    if sets is not None:  # sets loaded during this chunk join the overlay before it is consolidated
                        dM = dM + torch.einsum("bs,bskv->bkv", (load_at // C == s).to(sets.dtype), sets)
                    if plan:
                        dM = self.mem.write(dM, *plan[s])
                    elif overlay:
                        dM = self.mem.consolidate(dM, kq[:, s], kz[:, s], v[:, s], g[:, s])
                seen = torch.stack(seen, 1)
            z = self.mem.each(z, fold)
            got = self.mem.read(fold(q), z, seen)
            if sets is not None:
                got = got + self.mem.o(self._loaded(z, sets, load_at, n))
            x = torch.where(on, y + got.flatten(1, 2), x)
            h = self.norm(x)
            stop = self.halt(h).squeeze(-1)
            if deep:
                records.append((h, stop, active))
            passes = passes + (active & real).sum()
            halt = stop > cut
            if explore is not None:
                halt = halt & ~explore
            active = active & ~halt
            if c.feed and r < c.max_loops - 1:
                back = self.reread(h, table, active, None if thoughts is None else thoughts[:, r].transpose(1, 2), said, feeds)
                if c.point:
                    back = back + self.repoint(h, place, keys, active, None if points is None else points[:, r], aimed)
                x = x + back
        if deep:
            return [torch.stack(part) for part in zip(*records)] + [table] + [keys] * bool(c.point)
        for kept in (said, aimed):  # passes skipped because every token had stopped said nothing
            if kept:
                kept += [kept[-1].new_full(kept[-1].shape, -1)] * (c.max_loops - 1 - len(kept))
        return F.linear(self.norm(x), table), {"dM": dM, "passes": passes, "tokens": real.sum()}

    def _loaded(self, z, sets, load_at, n):
        """What tokens read from a set inside the chunk where it was loaded, from the load onwards.
        (Later chunks see it through the overlay itself.) z: codes (B, n, C, .) -> (B, n, C, dv)."""
        (B, S), C, dev = load_at.shape, self.c.chunk, load_at.device
        rows, chunk = torch.arange(B, device=dev)[:, None], load_at.clamp(min=0) // C
        got = self.mem.recall(self.mem.each(z, lambda t: t[rows, chunk]), sets)  # (B, S, C, dv)
        live = (torch.arange(C, device=dev) >= (load_at % C)[..., None]) & (load_at >= 0)[..., None]
        out = got.new_zeros(B, n, C, got.shape[-1])
        return out.index_put((rows.expand_as(chunk), chunk), got * live[..., None], accumulate=True)

    def think(self, x, lift, on, cis):
        """A pass's two blocks, and what the pass asks the memory. x (B, T, d); lift: the pass's own
        vector; on (B, T, 1): the tokens still running (stopped ones stay frozen).
        -> the states after the blocks, and `Overlay.query` of them. A function of its own so
        that it can be compiled alone (`compile_conv`): it is the same graph for every pass."""
        y = x + lift
        for blk in self.loop:
            y = torch.where(on, blk(y, cis, self.c.chunk), y)
        return (y, *self.mem.query(y))

    conv = None   # set by `compile_conv(whole=True)`: the conversation pass, compiled
    quick = None  # set by `compile_conv()`: `think`, compiled

    def compile_conv(self, workers=1, whole=False):
        """Compile what training runs most (`torch.compile`).

        By default one pass's blocks (`think`), a small graph that every pass and every batch
        length shares the shape of: about 50 seconds of compiling the first time and 15 after
        that (PyTorch keeps compiled graphs in its cache directory between runs), for about a
        tenth more tokens a second on an RTX 4080.
        whole: the whole conversation pass (`forward` with `deep`), eight passes and every chunk's
        write unrolled into one graph per batch length: a quarter of the kernel launches and a
        quarter more tokens a second, after about ten minutes of compiling. For very long runs.
        The compiler's default is a worker for every core, each a process of its own: on a
        machine with 15 GB of memory that ended with the kernel killing the run."""
        import torch._inductor.config as inductor
        inductor.compile_threads = workers
        if whole:
            self.conv = torch.compile(self.forward, fullgraph=True)
        else:
            self.quick = torch.compile(self.think, fullgraph=True)

    def loss(self, idx, weight, think, sheets=None, load_at=None, p_seq=0.5, p_think=0.25, delta=0.1, halt_weight=0.5, write_cost=0.0,
             thoughts=None, p_chain=0.0, says_weight=0.5, slot_weight=1.0, block=8192, sheets_used=None, regret=0.0, rest=False,
             points=None, point_rows=None, point_weight=1.0, calm=None):
        """Training loss. weight: (B, T) per-target-token weight (0 on padding).
        think: (B, T) bool, positions whose next token the model must produce (the rest it only reads).
        sheets: (B, S, n * chunk) fact sheets whose memory sets the conversations load at load_at (B, S).
        The sets are written here, with gradients, so the model learns to write sets it can read.

        Tokens: cross-entropy at every pass a token actually ran, averaged over those passes, so
        each pass is pushed to be as right as it can and stopping early is safe.
        Thoughts: (B, max_loops - 1, slots, T). Where the data gives a token a chain of thought,
        pass r is scored against the chain's r-th item instead, a token in each slot the item
        fills (-1 = none: in the first slot, the token itself), and passes after the chain's end
        against the token. That teaches the loop to take its reasoning a step at a time, a pass
        for each step, which the answer alone does not. The halt gate below still compares passes
        on the token itself, so it learns to keep going until the chain is done.
        With `feed`, each pass reads back the item the data has for the pass before it, and the
        `says` gate learns which slots of which passes hold a thought: at inference that gate and
        the slots' own tokens stand in for the data's. `slot_weight`: the loss of a token in a
        slot after the first, and of the gate that says whether the slot holds one, counts this
        many times. Few thoughts have one, and a skill is learned by its share of the training
        signal.
        A pass that says a step of a chain counts in full, by its token's weight; the passes that
        say the token itself share one weight between them. (Until 17 November every pass a
        token ran counted the same, so a step of a long chain weighed a seventh or an eighth of
        the one pass of a token that needs no thought, and the later steps of chains were not
        learned: a word standing before its key was read at a later pass 0% of the time, and
        82% after 3,000 steps with the steps counted in full. Two reviews of 16 November.)
        Halt gate: some positions explore, running every pass whatever the gate says: all of a
        random `p_seq` of the sequences, plus a random `p_think` of the thinking positions in the
        rest. There we can see what more thinking would have bought, and the gate is trained to
        stop at a pass unless the final pass beats it by more than `delta` nats. Every other
        position obeys the gate, as at inference. `p_chain` is the same for the positions that
        have a chain of thought: the few where the gate has most to learn, at almost no cost.
        `calm` (B, T) bool: positions that never explore, whatever the above draws. They cost
        only the passes their gate lets them run, and the gate learns nothing there.
        `rest`: the caller knows that no real position of the batch explores (a batch of stories,
        all `calm`): the conversation pass then ends once every token has stopped (`forward`).
        `regret`: as the gate's loss stands (0), stopping too soon and thinking too long cost the
        same, and every explored position counts alike, most of them prompt tokens that need no
        thought. Where one pass is enough for most answers of a kind and the gate cannot tell
        which, it then learns to stop on all of them (`recall`: 85% with the gate, 94% with every
        pass). With `regret` a stop that costs counts 1 + regret * what it costs the token loss:
        the nats beyond `delta` (4 at most) times the token's weight there. And a position counts
        by that weight, so that the gate is fitted to the tokens the model has to say and not to
        the nine in ten it is fed. Both halves are needed (three runs of v21 + 2,000 steps, gate
        deciding / every pass, `recall`, and passes a token; without: 89.7 / 94.4%, 1.04):
        nats unweighted, positions weighted: 94.4 / 94.1% at 1.28, the extra passes spent on fed
        tokens whose next token a later pass predicts better; weighted nats, positions alike:
        90.9 / 95.0% at 1.07; this form: 94.7 / 93.8% at 1.07, and 96.9 / 97.0% over all tasks.
        Pointing (`point`): points (B, max_loops - 1, 2, T) is where the data has a pass point, the
        first and last position of the step it says (-1 = nowhere). The pass is scored on naming
        both among the positions of its attention window, the next pass reads the place back, and
        the `says` gate learns which passes point. `point_weight` counts as `slot_weight` does.
        point_rows: (K, 3) batch row, pass and position of every place in `points`, at the position
        that says it (`slm.data.pointed`), read from the batch on the CPU like `sheets_used`.
        The head: every pass's tokens are scored in one go (`_Head`), at the positions the loss
        looks at: where the token ran that pass, or explores. Finding them is the one place a
        training step waits for the GPU. `block`: rows scored at a time; `sheets_used`: see
        `write_sets`. The statistics come back as tensors, so printing them is the caller's wait.
        Writing: `write_cost` times the mean write gate, over the conversation and the sheets. The
        overlay has room for only so much, so a write has to earn its place: with a cost, gates
        close on tokens nothing later depends on and stay open on the ones that get asked for.
        """
        dev, c = idx.device, self.c
        explore = (torch.rand(len(idx), 1, device=dev) < p_seq) | (think & (torch.rand(idx.shape, device=dev) < p_think))
        at = None if thoughts is None else F.pad(thoughts[..., 1:], (0, 1), value=-1)  # the thoughts for the token after position t sit at t + 1
        if p_chain and at is not None:
            explore = explore | ((at[:, 0, 0] >= 0) & (torch.rand(idx.shape, device=dev) < p_chain))
        if calm is not None:
            explore = explore & ~calm
        spent = []
        sets = None if sheets is None else self.write_sets(sheets, spent=spent, used=sheets_used)
        given = at if at is not None else torch.full((len(idx), c.max_loops - 1, c.slots, idx.shape[1]), -1, device=dev)
        aim = None  # where each pass points, at the position that says it, as the thoughts are
        if c.point:
            aim = F.pad(points[..., 1:], (0, 1), value=-1) if points is not None else torch.full((len(idx), c.max_loops - 1, 2, idx.shape[1]), -1, device=dev)
        mine = []  # the pass's own writes, in a list of their own: a compiled pass is compiled again for every length of list it is handed
        h, stop, ran, table, *keys = (self.conv or self)(idx, explore=explore, deep=True, sets=sets, load_at=load_at, spent=mine, thoughts=given,
                                                         cis=rope(0, idx.shape[1], c.hd, dev), points=aim, **({"rest": True} if rest and not self.conv else {}))
        spent += mine
        tokens = (idx != PAD).sum() + (0 if sheets is None else (sheets != PAD).sum())
        write = sum(spent) / tokens
        R, (B, T) = len(h), idx.shape
        y, w = F.pad(idx[:, 1:], (0, 1), value=PAD), F.pad(weight[:, 1:], (0, 1))  # position t predicts token t + 1; the last predicts nothing
        real = y != PAD
        used = (ran & (w > 0)) | (explore & real)  # (R, B, T): where the loss looks
        step = given.permute(1, 0, 3, 2)           # (R - 1, B, T, slots): what each pass should say, -1 = the token itself
        steps = F.pad(step[..., 0] >= 0, (0, 0, 0, 0, 0, 1)) & ran  # (R, B, T): the passes that say a step of a chain
        token = ran.to(w.dtype) * ~steps           # ... and the passes that say the token itself, which share one weight
        coef = torch.where(steps, 1.0, token / token.sum(0).clamp(min=1)) * w / w.sum()  # d tok / d (that pass's loss there)
        tgt = torch.cat((torch.where(step[..., 0] >= 0, step[..., 0], y), y[None]))
        N = R * B * T
        later = [F.pad(((step[..., k] >= 0) & used[:-1]).flatten(), (0, B * T)) for k in range(1, c.slots)]  # a later slot is scored only where it holds something
        found = torch.cat([used.flatten()] + later).nonzero()[:, 0]  # the one wait: entry k * N + i is slot k of row i
        rows, slot = found % N, found // N
        flat = lambda t: t.flatten().index_select(0, rows)
        hs, ts, cs = h.flatten(0, 2).index_select(0, rows), flat(tgt), flat(coef)
        for k in range(1, c.slots):
            hs = torch.where(slot[:, None] == k, self.slot(hs, k), hs)
            ts = torch.where(slot == k, F.pad(step[..., k].flatten(), (0, B * T)).index_select(0, rows), ts)
            cs = torch.where(slot == k, slot_weight * cs, cs)
        tok, ce = _Head.apply(hs, table, flat(y.expand(R, B, T)), ts, cs, block)
        ce = ce.new_zeros(c.slots * N).index_copy_(0, found, ce)[:N].view(R, B, T)  # for the halt targets: the first slot's rows
        if c.point and points is not None:  # few rows: the passes that point, each scored on the two ends of its stretch
            b, r, t = (point_rows if point_rows is not None else (aim[:, :, 0] != -1).nonzero()).unbind(1)
            score, base = self.aims(h[r, b, t], keys[0], b, t)
            where = aim[b, r, :, t]  # (K, 2); -2: a pass of a chain that points, which should point at nothing here
            if c.nowhere:  # ... and is scored on it: "nowhere" is one more place, after the window's
                score = torch.cat((wide(score), wide(self.nulls(h[r, b, t]))[..., None]), -1)
                goal = torch.where(where == -2, score.shape[-1] - 1, where - base[:, None])
            else:
                goal = torch.where(where == -2, -100, where - base[:, None])  # not scored
            miss = F.cross_entropy(wide(score).flatten(0, 1), goal.flatten(), reduction="none").view(-1, 2).sum(1)
            tok = tok + point_weight * (coef[r, b, t] * miss).sum()
        stop = wide(stop[:-1])
        gain = ce[:-1] - ce[-1]                   # what the passes after this one buy, in nats
        target = (gain <= delta).to(stop.dtype)  # 1 = stopping here costs nothing
        m = (explore & real).to(stop.dtype).expand(R - 1, -1, -1)
        each = F.binary_cross_entropy_with_logits(stop, target, reduction="none")
        if regret:
            each, m = each * (1 + regret * w * (gain - delta).clamp(0, 4)), m * w
        halt = (each * m).sum() / m.sum().clamp(min=1e-6 if regret else 1)
        says = tok.new_zeros(())
        if c.feed and at is not None:  # which slots of which passes hold a thought, wherever the loss looks
            want, m = (step >= 0).to(stop.dtype), used[:-1].to(stop.dtype)
            if c.point:
                # With a place for "nowhere" a pass that should point at nothing still POINTS, as far as this gate goes: whether
                # there is a place is the pointer's to say (`nulls`). Left to the gate, which reads the pass's state alone, a listed
                # file was found 51% of the time although the pointer had its place above "nowhere" every time (17 November).
                aims_at = aim[:, :, 0] != -1 if c.nowhere else aim[:, :, 0] >= 0
                want = torch.cat((want, aims_at.transpose(0, 1)[..., None].to(stop.dtype)), -1)
            each = F.binary_cross_entropy_with_logits(wide(self.says(h[:-1])), want, reduction="none")
            late = each[..., 1:] * want[..., :1]  # a later slot, and pointing, are asked about only where there is a thought
            each = torch.cat((each[..., :1], slot_weight * late[..., :c.slots - 1], point_weight * late[..., c.slots - 1:]), -1)
            says = (each.sum(-1) * m).sum() / m.sum().clamp(min=1)
        return (tok + halt_weight * halt + says_weight * says + write_cost * write,
                {"tok": tok.detach(), "halt": halt.detach(), "says": says.detach(), "write": write.detach()})

    def init_state(self, B, device):
        c, kw = self.c, {"device": device, "dtype": self.emb.weight.dtype}
        code = (torch.zeros(B, 1, c.active, dtype=torch.long, device=device), torch.zeros(B, 1, c.active, **kw)) if c.expand else torch.zeros(B, 1, c.dk, **kw)
        return {
            "pos": 0,                                   # tokens consumed
            "kv": [None] * (len(self.pre) + len(self.loop)),  # each block's keys|values of the window's tokens: see `step`
            "dM": torch.zeros(B, c.expand or c.dk, c.dv, **kw),  # the overlay
            "key": (torch.zeros(B, 1, c.dk, **kw), code),  # previous token's query and key code, in the form `Overlay.code` gives
            "buf": [],                                  # this chunk's pending writes: keys, values, gates, per token
            "passes": 0,                                # loop passes spent on real tokens, for reporting
            "tokens": 0,                                # real (non-padding) tokens consumed
        }

    @torch.no_grad()
    def step(self, tok, st, overlay=True, thr=0.5, said=None, aimed=None, head=True):
        """Inference: feed one token per stream (B,), get next-token logits (B, V). thr: float or (B,).
        said: a list that collects, per pass, the thoughts read back, (B, 1, slots) with -1 for none.
        aimed: the same for the places pointed at: (B, 1, 2) first and last position in the conversation.
        head: False when the caller needs no logits (it already has every stream's next token): -> None.

        What a token leaves for later ones to attend to or point at is computed once and kept in
        the state: each block's keys|values, (B, passes, g, 2 * chunk, 2 * hd), and with `point`
        the prelude's state and its key for being pointed at, (B, 2 * chunk, .). Each is one
        tensor, made at the first token and filled in place, a token a slot: the chunk before in
        the first half, the chunk being read in the second. When a chunk ends, the second half
        moves to the first."""
        c, kv, first, table = self.c, st["kv"], len(self.pre), self.table()
        B, C = len(tok), c.chunk
        n = st["pos"] % C + C * (st["pos"] >= C)  # the slot of this token: after the n the window holds

        def held(b, r):  # for `Block.step`: block b's window on pass r, with this token filed in it
            def add(new):
                if kv[b] is None:
                    kv[b] = new.new_zeros(B, 1 if b < first else c.max_loops, new.shape[1], 2 * C, new.shape[-1])
                kv[b][:, r, :, n] = new[:, :, 0]
                return kv[b][:, r, :, :n + 1].to(new.dtype)
            return add

        def kept(name, new):  # the same for one vector a token, (B, 1, .): -> the window's, (B, n + 1, .)
            if st.get(name) is None:
                st[name] = new.new_zeros(B, 2 * C, new.shape[-1])
            st[name][:, n] = new[:, 0]
            return st[name][:, :n + 1]

        cis = rope(st["pos"], 1, c.hd, tok.device)
        x = F.embedding(tok, self.table(read=True))[:, None]
        for b, blk in enumerate(self.pre):
            x = blk.step(x, cis, held(b, 0))
        if c.point:  # only the new token is projected: the rest of the window was, when it was new
            here = F.rms_norm(x, x.shape[-1:])
            place, keys, origin = kept("place", here), kept("spot", self.spots(here)), st["pos"] - n  # the position the window starts at
        active, real = torch.ones(len(tok), 1, dtype=torch.bool, device=tok.device), (tok != PAD)[:, None]
        cut = stop_cut(thr, tok.device).reshape(-1, 1)
        st["tokens"] = st["tokens"] + real.sum()
        for r in range(c.max_loops):
            if r and not active.any():
                # Everyone has stopped. Later passes would only see these frozen states, so their
                # keys|values are filed directly, without the attention and MLP work: the passes
                # left as one batch, a call a block.
                rest = (x[:, None] + self.passes[r:, None]).flatten(0, 1)  # (B * passes left, 1, d)
                for b, blk in enumerate(self.loop, first):
                    kv[b][:, r:, :, n] = blk.keys(rest, cis)[1].unflatten(0, (B, -1))[:, :, :, 0]
                break
            on = active[..., None]
            y = x + self.passes[r]
            for b, blk in enumerate(self.loop, first):
                y = torch.where(on, blk.step(y, cis, held(b, r)), y)
            h, q, code = self.mem.query(y)
            if r == 0:
                st["buf"].append((*st["key"], *self.mem.record(h, real)))
                st["key"] = (q, code)  # a sparse code stays sparse: the chunk's write then touches its few rows only
            x = torch.where(on, y + self.mem.read(q, code, st["dM"]), x)
            st["passes"] = st["passes"] + (active & real).sum()
            h = self.norm(x)
            active = active & ~(self.halt(h).squeeze(-1) > cut)
            if c.feed and r < c.max_loops - 1:
                x = x + self.reread(h, table, active, said=said)
                if c.point:  # the window is the conversation as far as this pass can see: its last position is this token
                    own = []
                    x = x + self.repoint(h, place, keys, active, aimed=own, here=n)
                    if aimed is not None:
                        aimed.append(torch.where(own[0] >= 0, own[0] + origin, -1))
        if said is not None and c.feed:  # passes skipped because every stream had stopped said nothing
            said += [said[-1].new_full(said[-1].shape, -1)] * (c.max_loops - 1 - r)
        if aimed is not None and c.point:
            aimed += [aimed[-1].new_full(aimed[-1].shape, -1)] * (c.max_loops - 1 - r)
        st["pos"] += 1
        if st["pos"] % C == 0:  # chunk full: fold it into the overlay and slide the windows
            if overlay:
                join = lambda parts: torch.cat(parts, 1)
                kq, kz, v, g = zip(*st["buf"])
                kz = tuple(map(join, zip(*kz))) if isinstance(kz[0], tuple) else join(kz)
                st["dM"] = self.mem.consolidate(st["dM"], join(kq), kz, join(v), join(g))
            st["buf"] = []
            if n + 1 == 2 * C:  # both halves full: the chunk just read is the chunk before from here on
                for w in (*kv, st.get("place"), st.get("spot")):
                    if w is not None:
                        w[..., :C, :] = w[..., C:, :]
        return F.linear(self.norm(x), table)[:, 0] if head else None


def grow(model, words, like=512, noise=0.5):
    """`model` with the words of `words` that its vocabulary lacks added after its own. A word's
    token is its place in the list, so the words it has keep their tokens and their vectors, and
    text without the new words encodes as before. The table is memory, not base weights.

    The output scores a token by a plain product with its vector, with no bias: a new vector near
    zero scores 0 everywhere, which is more than a trained model gives most words in most places,
    and thousands of them take a share of every prediction. So a new word starts as the model's
    rare words are: the mean vector of the last `like` words of the list (the list is in order of
    how common a word is), with noise to tell the new ones apart: `noise` times the spread of
    those words, unit by unit.

    How much noise, measured on `v22` taking 4,096 words with nothing trained (20 conversations,
    12 stories): with 0.1 the new words are nearly one vector, and questions asked with them were
    78% right (logic 59%); 2,000 steps mended that for the words training draws (94%) and not
    for those held out of it (79%), which only stories move. With 0.5 the same questions were
    93% right at once, for 0.009 bits a character on stories (0.582 against 0.573). With 1.0,
    the rare words' own spread, random vectors score high somewhere in every context: stories
    1.35 bits a character and 58% of the questions with the words it had."""
    more = [w for w in dict.fromkeys(words) if w not in model.tok]
    out = SLM(replace(model.c, words=len(model.tok) + len(more))).to(model.vocab.device)
    state, had = model.state_dict(), model.vocab.detach()
    rare = had[-like:]
    state["vocab"] = torch.cat((had, rare.mean(0) + noise * rare.std(0) * torch.randn(len(more), had.shape[1], device=had.device)))
    out.load_state_dict(state)
    out.tok, out.mem.half = Vocab(model.tok.words + more), model.mem.half
    return out.train(model.training)


def save(model, folder, **extra):
    """Write model.pt (base weights) and, for a model with word tokens, vocab.pt (the word list and
    its vectors) into `folder`."""
    weights = {k: v for k, v in model.state_dict().items() if k != "vocab"}
    torch.save({"cfg": asdict(model.c), "model": weights, **extra}, os.path.join(folder, "model.pt"))
    if model.c.words:
        torch.save({"words": model.tok.words, "vectors": model.vocab.detach().cpu()}, os.path.join(folder, "vocab.pt"))


def load(path, device="cpu"):
    """Load model.pt, with the vocab.pt beside it if the model has word tokens."""
    ck = torch.load(path, map_location=device)
    gone = {k: v for k, v in ck["cfg"].items() if k not in Config.__dataclass_fields__}  # options that were tried and taken out again
    assert not any(gone.values()), f"{path} uses {sorted(k for k, v in gone.items() if v)}, which this code no longer has: load it with the code it was trained with"
    model = SLM(Config(**{k: v for k, v in ck["cfg"].items() if k not in gone})).to(device)
    if model.c.words:
        vocab = torch.load(os.path.join(os.path.dirname(path), "vocab.pt"), map_location=device)
        ck["model"]["vocab"], model.tok = vocab["vectors"], Vocab(vocab["words"])
    model.load_state_dict(ck["model"])
    return model.eval()
