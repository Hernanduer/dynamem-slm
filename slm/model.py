"""A looped transformer with a weight-overlay memory, sized at about 1M parameters.

Three kinds of state, from most exact to most durable:

  KV window   attention sees the previous chunk and the current one (128-256 tokens), exactly.
  overlay dM  a per-conversation offset on the memory matrix M, stored (keys, dv). When a chunk
              fills, its tokens are folded into dM by one delta-rule step, so older context
              survives as modified weights.
  weights     everything trained, including M itself (a model built from 18 November has no
              trained M, `no_m`: its memory is the overlay alone).

Thinking: after the prelude (`n_pre` blocks: two in a model built from 18 November, one
before), the same `n_loop` blocks are applied again and again to each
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
toward its size; the base weights only hold the projection that reads it. With `small_emb` the
byte and protocol vectors are as wide as the words' and go through the same projection. With
`id_dim` (a new model from 19 November) a word's row is a learned idea followed by a name tag
made from its spelling (`hash_id`), never saved, of a fixed length (`Config.id_scale`).

`Config`'s own values are those of the models before 18 November, so that their checkpoints
load as they were; what a new model is built with is in `train.py` (`BASE`, `TABLE`).
"""
import functools
import hashlib
import math
import os
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from .tok import ASST, BOS, BYTES, END, EOT, ERR, PAD, RES, USER, VOCAB, Vocab


@dataclass
class Config:
    vocab: int = VOCAB
    d: int = 168
    n_head: int = 6
    head: int = 0       # width of one attention head; 0 = d / n_head. 16-bit attention needs a multiple of 8
    kv_heads: int = 0   # heads of keys and values; 0 = one for each query head. Fewer are shared by groups of query heads (see `Block`)
    mlp: int = 504
    n_pre: int = 1      # blocks run once per token, before the loop (a new model has 2: train.py)
    n_loop: int = 2     # weight-tied blocks, iterated up to max_loops times
    max_loops: int = 8  # ... each with a pass vector of its own; every token can be made to run them all in training
    cap: int = 0        # the most passes a token can take where that is more (0 = max_loops): a backstop for a loop that does not stop itself (see `SLM.beyond`)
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
    # The savings of 17 November's evening, which a new model has from 18 November (train.py; with `dk` 168 and a second block
    # before the loop they are the base model: 1,003,806 base weights). Off here, as every checkpoint made before them is:
    no_m: bool = False       # the memory is the overlay alone: no trained matrix M beside it (see `Overlay`)
    small_emb: bool = False  # the byte and protocol tokens have vectors `dw` wide, projected as the words' are (see `SLM.table`)
    after_spot: bool = False  # what follows a place is worked out from its `point`-wide key, not from its state (see `SLM.spots`)
    near: bool = False        # a token also reads what the earlier tokens of its own chunk wrote to the memory (see `Overlay.inside`); no weights
    # Normed attention, which a new model has from the night of 18 November (train.py's `BASE`: 1,004,127 base weights).
    # Off here, as every checkpoint made before it is:
    qk_norm: bool = False     # queries and keys are normed, head by head, before attention scores them, and the pointer's as well (`Block.keys`, `SLM.aims`); 64 weights a block, 65 for the pointer
    # The split table, which a new model has from 19 November (train.py's `TABLE`: dw 80, id_dim 32; 1,013,855 base weights;
    # the user on exp-mxh-sf-g0, D109; docs/RESULTS.md, "The split table ..."). Off here, as every checkpoint made before it is:
    id_dim: int = 0           # a word's row is its idea (`vocab`, dw - id_dim wide, learned) followed by its name tag (`word_ids`, id_dim wide, made from its spelling: `hash_id`) times `id_scale`
    # The name tag's length: fixed, not learned (learned, exp-mxh-st turned it down to 0.077 and a fresh word could hardly be told
    # from its original). THE place of its value for a new model (train.py --id-scale overrides it). A model keeps its own in its
    # state dict (the buffer `SLM.id_scale`): the test checkpoints of code-sp / code-sf, which have no such key here, load with theirs.
    id_scale: float = 1.0
    # E1 (19 November, Gemini's review, D125; adopted 20 November): a position whose next token is given (the prompt, a tool's
    # result: `fed_next`) runs pass 0 and stops, whatever the gate, the curriculum or an exploration draw says, in training,
    # scoring and chat alike. Off here, as every checkpoint made before it is; a new model has it (train.py's `BASE`).
    fed_once: bool = False
    # E2 (20 November, the same review; adopted 20 November): at a pass after the first a running token reads the memory (the
    # overlay, the sets, its chunk's own writes) only where a gate of its own opens (`SLM.reads`, d + 1 weights; `SLM._read_gate`);
    # pass 0 always reads and writes. Where it stays shut the read is not made (a token a call, the passes run for tokens alone).
    # Off here, as every checkpoint made before it is; a new model has it (train.py's `BASE`).
    mem_gate: bool = False
    # The design of 20 November 2026 (the user's: "I want this to replace the entire design, so no flags or anything";
    # docs/designs/2026-11-20-design-192.md, D143), a new model's (train.py's `BASE`). Off here, as every checkpoint made before
    # it is:
    relu2: bool = False       # the blocks' MLPs with a squared ReLU, F.relu(x).square(), in place of GELU; no weights
    loop_mlp: int = 0         # a size for each group of blocks: the loop's MLPs, the coda's MLPs, query heads and heads of keys and
    coda_mlp: int = 0         # values. 0 = as the blocks before the loop (`mlp`, `n_head`, `kv_heads`). A head is `hd` wide in every
    coda_n_head: int = 0      # block
    coda_kv_heads: int = 0
    # The coda (E3 of docs/reviews/2026-11-19-cot-gemini.md; the design's "1 coda"): blocks of their own, added after the loop, run
    # once on every token's final state before the head (`SLM._coda`): what a token says reads the final states of the tokens
    # before it (theirs, not their first pass's). Training scores every pass a token runs through the coda, as the token would
    # say it had it stopped there, and shows the coda the tokens before a token as inference leaves them: each at the pass
    # where its own gate first said stop (`SLM._coda_held`; the test copies' --coda-gated, the one form this code has).
    coda: int = 0

    @property
    def hd(self):
        return self.head or self.d // self.n_head

    @property
    def top(self):
        """The most passes a token can take."""
        return max(self.cap, self.max_loops)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, x.shape[-1:], self.w, 1e-6)


ID_SALT = b"slm-id-v1:"  # what a name tag's hash starts with (`hash_id`)


def relu2(x):
    """The squared ReLU (`Config.relu2`)."""
    return F.relu(x).square()


def hash_id(word, dim):
    """A word's name tag: `dim` numbers made from its spelling alone, of length 1, the same in every process and on every
    machine (exact integer arithmetic, then IEEE-rounded operations in a fixed order; no random generator).

    The bytes: blake2b(ID_SALT + the word in UTF-8), a 64-byte digest; past 32 numbers, further 64-byte digests of
    ID_SALT + word + b"/" + str(j) for j = 1, 2, ... are appended. Number i is bytes 2i and 2i + 1 read as a big-endian
    unsigned integer n, made x_i = (n + 0.5) / 32768 - 1 (uniform in (-1, 1), exact). Nothing is subtracted. The first
    `dim` are divided by the root of the sum of their squares (summed in order, in 64-bit floats) and returned as Python
    floats; the table keeps them in 32 bits. A fresh tag of swap training is drawn the same way (`unit_tags`)."""
    data, j = b"", 0
    while len(data) < 2 * dim:
        data += hashlib.blake2b(ID_SALT + word.encode("utf-8") + (b"/%d" % j if j else b""), digest_size=64).digest()
        j += 1
    x = [(int.from_bytes(data[2 * i:2 * i + 2], "big") + 0.5) / 32768 - 1 for i in range(dim)]
    n = math.sqrt(sum(v * v for v in x))
    return [v / n for v in x]


def unit_tags(n):
    """Tags (..., dim) from integers n in [0, 65536) as `hash_id` makes them from a hash: x = (n + 0.5) / 32768 - 1, length 1.
    Swap training draws its fresh tags this way, so that nothing in their numbers tells them from a word's own."""
    x = (n.double() + 0.5) / 32768 - 1
    return (x / x.norm(dim=-1, keepdim=True)).float()


_CUTS = {}  # (threshold, device) -> its logit, for a threshold given as a number (`stop_cut`, a token a call)

_TURN, _RESULT = (ASST, USER, EOT, BOS), (RES, ERR, END)  # the tokens that open or close a turn's part, and a result's (`fed_next`)


def fed_next(idx):
    """Where the next token is given, not the model's own (`Config.fed_once`): idx (B, T) -> (B, T) bool. Read from the
    tokens alone, so that every caller of `forward` gets it, and as a token a call gets it (`given_now`): the model's own
    tokens are those after an <asst> up to its <eot>, a call's (its op, arguments and <end>) among them, a result's
    (<res> or <err>, its text and its <end>) not. So position t is fed when token t + 1 is not the model's own: in the
    prompt (and the <asst> that ends it is not fed), at <eot>, at the <end> of a call (a result follows), inside a result
    (and its <end> is not fed: the model goes on). The data's loss mask is the same (`slm.tasks`: a turn's head 0, a call
    1, its result 0, the answer and <eot> 1; a story the same), checked over training and test batches (build/e1)."""
    T = idx.shape[-1]
    pos = torch.arange(T, device=idx.device).expand_as(idx)

    def last(marks):  # the last of these tokens at or before each position (PAD where none)
        at = torch.where(torch.isin(idx, torch.tensor(marks, device=idx.device)), pos, -1).cummax(-1).values
        return torch.where(at >= 0, idx.gather(-1, at.clamp(min=0)), PAD)
    res = last(_RESULT)
    before = F.pad(res[..., :-1], (1, 0), value=PAD)
    return ~((last(_TURN) == ASST) & ~_opens(idx, res, before))


def _opens(tok, res, before):
    """A result is open after this token, or opens with the next: the last of <res>/<err>/<end> so far (`res`) opens one,
    or this token is the <end> of a call (an <end> where none was open before it, `before`)."""
    held = lambda t: (t == RES) | (t == ERR)
    return held(res) | ((tok == END) & ~held(before))


def given_now(tok, st):
    """`fed_next` a token a call: tok (B,), the state of `SLM.step` (it keeps the last turn and result tokens of each
    stream) -> (B,) bool, True where the next token is given."""
    turn, res = st.get("turn"), st.get("res")
    if turn is None:
        turn, res = torch.full_like(tok, PAD), torch.full_like(tok, PAD)
    before = res
    turn = torch.where(torch.isin(tok, torch.tensor(_TURN, device=tok.device)), tok, turn)
    res = torch.where(torch.isin(tok, torch.tensor(_RESULT, device=tok.device)), tok, res)
    st["turn"], st["res"] = turn, res
    return ~((turn == ASST) & ~_opens(tok, res, before))


def stop_cut(thr, device):
    """Stop-probability threshold(s) -> the matching threshold(s) on the gate's logit."""
    if isinstance(thr, (int, float)):
        key = (float(thr), str(device))
        if key not in _CUTS:
            _CUTS[key] = torch.logit(torch.as_tensor(thr, dtype=torch.float32, device=device))
        return _CUTS[key]
    return torch.logit(torch.as_tensor(thr, dtype=torch.float32, device=device))


def wide(t):
    """t in at least 32 bits: a softmax or a gate's loss is not taken in 16."""
    return t.to(torch.promote_types(t.dtype, torch.float32))


def _shift(t):
    """(B, T, .) -> each position holds what the one before it held; zeros first."""
    return F.pad(t, (0, 0, 1, 0))[:, :-1]


SPAN = 256  # how far after its first end a pass's second end may stand, at inference (training scores both ends over the whole
            # window). 32 until 18 November: `var_if` points at a digit in a statement and at one in the question, further apart

_ROPE = {}  # the training pass's rotary tables, by (length, head width, device)


_GROWN = {}  # (head width, device) -> the phases of positions 0..N-1, N doubled as a conversation read a token a call grows (`rope`)


def rope(start, n, hd, device):
    """Rotary phases for positions start..start+n-1, as (cos, sin) pairs (n, 1, 1, hd/2, 2).

    Angles are computed in float64 because positions keep growing over a long conversation.
    The table from position 0 (a whole conversation, in training) is kept on the device: building
    it on the CPU and copying it over every step makes the host wait for the GPU. A token a call
    (`SLM.step`) reads its position from a table kept the same way, made again twice as long when
    a conversation outgrows it: the same numbers (each position's angle is its position times the
    frequency in float64 either way), without making and copying one a token (19 November,
    build/es1: a review's S2).
    """
    key = (n, hd, str(device))
    if start and n == 1:
        grown = _GROWN.get((hd, str(device)))
        if grown is None or start >= len(grown):
            size = 1024
            while size <= start:
                size *= 2
            freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
            ang = torch.arange(0, size, dtype=torch.float64)[:, None] * freq
            grown = _GROWN[(hd, str(device))] = torch.stack((ang.cos(), ang.sin()), -1).float().to(device)[:, None, None]
        return grown[start:start + 1]
    if start or key not in _ROPE:
        freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        ang = torch.arange(start, start + n, dtype=torch.float64)[:, None] * freq
        cis = torch.stack((ang.cos(), ang.sin()), -1).float().to(device)[:, None, None]
        if start:
            return cis
        _ROPE[key] = cis
    return _ROPE[key]


QK_TOP = 8.0  # `qk_norm`: the highest score two normed vectors start with


class Block(nn.Module):
    def __init__(self, c, group="pre"):  # group: "pre", "loop" or "coda" (each with a size of its own: `Config.loop_mlp`, ...)
        super().__init__()
        self.h, self.hd = (c.coda_n_head if group == "coda" else 0) or c.n_head, c.hd  # heads need not add up to d: attention has its own width
        # Grouped keys and values (`kv_heads`): g heads of them serve h query heads, query head i reading head i // (h / g).
        # A token then carries g keys and values, not h: less to project, to copy and to keep in the window at inference.
        self.g = (c.coda_kv_heads if group == "coda" else 0) or c.kv_heads or self.h
        assert self.h % self.g == 0, "the query heads must divide evenly among the heads of keys and values"
        self.n1, self.n2 = RMSNorm(c.d), RMSNorm(c.d)
        self.qkv = nn.Linear(c.d, (self.h + 2 * self.g) * self.hd, bias=False)  # queries, then keys, then values
        self.proj = nn.Linear(self.h * self.hd, c.d, bias=False)
        mlp = (c.loop_mlp if group == "loop" else c.coda_mlp if group == "coda" else 0) or c.mlp
        self.fc = nn.Linear(c.d, mlp, bias=False)
        self.out = nn.Linear(mlp, c.d, bias=False)
        self.act = relu2 if c.relu2 else F.gelu  # the MLP's activation (`Config.relu2`)
        self.qk = c.qk_norm
        if self.qk:  # `qk_norm`: a gain for each unit of a query head and of a key head. Two normed vectors score at most
            # gq * gk * sqrt(hd) under the kernel's division by sqrt(hd): QK_TOP to begin with
            gain = math.sqrt(QK_TOP / math.sqrt(self.hd))
            self.gq, self.gk = nn.Parameter(torch.full((self.hd,), gain)), nn.Parameter(torch.full((self.hd,), gain))

    def keys(self, x, cis):
        """-> queries (B, h, n, hd) and the tokens' keys|values (B, g, n, 2*hd)."""
        (B, n, d), h, g = x.shape, self.h, self.g
        qkv = self.qkv(self.n1(x)).view(B, n, 1, h + 2 * g, self.hd)
        qk = wide(qkv[..., :h + g, :])
        if self.qk:  # `qk_norm`: every head's query and key at unit size times its gains, so that a score is a matter of direction
            # (one norm over every head, each by its own units, and the gains laid out a head each: until 19 November two norms
            # and a copy to join them; build/es1, a review's T8)
            qk = F.rms_norm(qk, (self.hd,), eps=1e-6) * torch.cat((self.gq.expand(h, -1), self.gk.expand(g, -1)))
        a, b = qk.unflatten(-1, (-1, 2)).unbind(-1)  # each pair of units is turned by its position's angle,
        cos, sin = cis.unbind(-1)                                            # q and k together; in 32 bits even when the rest is in 16
        qk = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        return qk[:, :, :h].transpose(1, 2), torch.cat((qk[:, :, h:], qkv[:, :, 0, h + g:]), -1).transpose(1, 2)

    def kv(self, x, cis):
        """`keys`' keys|values alone, (B, g, n, 2*hd): what tokens show the tokens that attend to them, without their queries.
        The same numbers as `keys` gives them (the projection's rows for the keys and values, then the same norm and turn);
        for the windows of tokens run by themselves (`SLM._windows`), where `keys` worked out every position's queries and
        keys to keep a few windows (19 November, build/es1: a review's T3)."""
        (B, n, d), h, g = x.shape, self.h, self.g
        kv = F.linear(self.n1(x), self.qkv.weight[h * self.hd:]).view(B, n, 1, 2 * g, self.hd)
        k = wide(kv[..., :g, :])
        if self.qk:
            k = F.rms_norm(k, (self.hd,), eps=1e-6) * self.gk
        a, b = k.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        k = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(kv.dtype)[:, :, 0]
        return torch.cat((k, kv[:, :, 0, g:]), -1).transpose(1, 2)

    def finish(self, x, att):
        x = x + self.proj(att.transpose(1, 2).flatten(2))
        return x + self.out(self.act(self.fc(self.n2(x))))

    def forward(self, x, cis, C, mlp=True):
        """Whole sequence at once: each chunk of C tokens attends to itself, causally, and to the
        chunk before. mlp=False: the attention alone, x + its projection (`SLM.thin_mlp`: the MLP is `mlp`, for some tokens).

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
        if not mlp:
            return x + self.proj(att.flatten(2, 3).transpose(1, 2).flatten(2))
        return self.finish(x, att.flatten(2, 3))

    def mlp(self, x):
        """The MLP of `finish`, with its residual: x is the state after the attention's projection was added."""
        return x + self.out(self.act(self.fc(self.n2(x))))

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


class _Shared(torch.autograd.Function):
    """The table that every read of a training step's overlays shares (`SLM.forward`'s `seen`, all its chunks' overlays laid
    end to end, (L, dv)), with one gradient for all of its reads (`Overlay.shared`).

    Each read (a pass over every token, the read inside a chunk, a pass of a few tokens) is a plain `embedding_bag` of the
    detached table, which gives the codes' weights their gradient as before, and adds this function's 0-d zero to its
    output: the read's gradient is kept (a hook), and this function's backward, which autograd runs after every read's,
    makes the table's gradient from all of them in one `embedding_bag` backward. Read the plain way, each read made a
    gradient as large as the table (200 MB at training's batch: 4,096 keys by 64 for each of 192 chunks) and they were added
    up, about 25 of them in a second-stage step (a review's T2, 19 November, build/es1). The same sums in another order.
    Only public operations: the one backward is that of an `embedding_bag` of all the reads at once."""

    @staticmethod
    def forward(ctx, flat, bucket):
        ctx.bucket, ctx.shape = bucket, flat.shape
        ctx.save_for_backward(flat)
        return flat.new_zeros(())

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _):
        (flat,), bucket = ctx.saved_tensors, ctx.bucket
        if not bucket:
            return None, None
        rows, val, grad = (torch.cat(part) for part in zip(*bucket))
        bucket.clear()
        with torch.enable_grad():
            table = flat.detach().requires_grad_()
            got = F.embedding_bag(rows, table, per_sample_weights=val.to(table.dtype), mode="sum")
            return torch.autograd.grad(got, table, grad.to(got.dtype))[0], None


BLOCK = 1 << 22  # `_Pairs`: the pairs worked on at a time


class _Pairs(torch.autograd.Function):
    """`Overlay.overlap`'s sum over the pairs of a token's key and a write of its chunk that shares it.

    val (K * active,): the tokens' code values; written (L,): the chunk's writes' values, listed by key (`keyed`);
    start, n (K * active,): for each of the tokens' keys, where its writes begin in that list and how many are
    wanted; listed (L,): the list's entries, whose remainder by C is the write's place. -> (K * C,).

    How many pairs there are is the model's doing: 3-5 million a call at training's batch once codes have
    spread, and 28 million in the first hundred steps of a training, when codes share most keys. As plain
    operations the sum keeps three 64-bit indices and two values for every pair of every pass until the
    backward pass (32 bytes a pair: a peak of 7.8 GB against the table's 6.6, `runs/colab/speed-near2`), and
    even with two 32-bit indices a pair a training from scratch peaked above the table (7.3 GB against 6.8,
    `runs/speed/near-tree`): the largest call needs 40-50 bytes a pair while it is worked out. So the pairs
    are made BLOCK at a time, in the forward pass and again in the backward pass, and nothing is kept for a
    pair: what a call costs does not depend on how many pairs it has. Their number is asked of the card once,
    in the forward pass (`blocks`); the backward pass has it from there and does not wait."""

    @staticmethod
    def blocks(n, C):
        """The tokens' keys cut into runs of about BLOCK pairs -> (the first key, the one after the last, the pairs
        before the run, its pairs) for each run that has any. n <= C: a key has one write a token at most."""
        ends = n.cumsum(0)
        stop = (torch.searchsorted(ends, torch.arange(BLOCK, len(n) * C + BLOCK, BLOCK, device=n.device)) + 1).clamp(max=len(n))
        if not len(stop):
            return []
        out, a, base = [], 0, 0
        for b, upto in zip(*torch.stack((stop, ends.index_select(0, stop - 1))).tolist()):  # the one wait for the card
            if upto > base:
                out.append((a, b, base, upto - base))
            a, base = b, upto
        return out

    @staticmethod
    def run(block, first, n, listed, C, A):
        """A run's pairs -> for each the token's key, its write's place in the list, and the place it adds to.
        first: `start` less the pairs before each key, so that a pair's number plus it is its write's place."""
        a, b, base, size = block
        e = torch.repeat_interleave(torch.arange(a, b, device=n.device), n[a:b], output_size=size)
        j = torch.arange(base, base + size, device=n.device) + first.index_select(0, e)
        return e, j, torch.div(e, A, rounding_mode="floor") * C + listed.index_select(0, j) % C

    @staticmethod
    def forward(ctx, val, written, start, n, listed, C, A):
        blocks, first = _Pairs.blocks(n, C), start - n.cumsum(0) + n
        out = val.new_zeros(len(val) // A * C)
        for block in blocks:
            e, j, cell = _Pairs.run(block, first, n, listed, C, A)
            out.index_add_(0, cell, val.index_select(0, e) * written.index_select(0, j))
        ctx.save_for_backward(val, written, listed)
        ctx.kept = start.int(), n.short(), blocks, C, A  # 6 bytes a key of a token: a list's place and a count are small numbers
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (val, written, listed), (start, n, blocks, C, A) = ctx.saved_tensors, ctx.kept
        n = n.long()
        first = start - n.cumsum(0) + n
        to_val = torch.zeros_like(val) if ctx.needs_input_grad[0] else None
        to_written = torch.zeros_like(written) if ctx.needs_input_grad[1] else None
        for block in blocks:
            e, j, cell = _Pairs.run(block, first, n, listed, C, A)
            g = grad.index_select(0, cell)
            if to_val is not None:
                to_val.index_add_(0, e, g * written.index_select(0, j))
            if to_written is not None:
                to_written.index_add_(0, j, g * val.index_select(0, e))
        return to_val, to_written, None, None, None, None, None


def _soft(logits, yb, tb, cb, fold=False):
    """What `_Head` needs of a block of logits (rows, V): the cross-entropy against yb (rows, 1), the sum of cb times the
    cross-entropy against tb, and softmax - onehot(tb) in the logits' own dtype. One function so that it can be compiled
    into one kernel (`SLM.compile_conv`): written out step by step it was six passes over a (rows, V) tensor a block
    (a 32-bit copy, log-softmax, exp, a scatter, a 16-bit copy), two fifths of a first-stage training step. The softmax
    is still taken in 32 bits; the one-hot is a comparison inside the kernel. (code-o1, 18 November: a review's
    finding, docs/reviews/2026-11-18-model-performance-opus.md, C1.)"""
    l = wide(logits)
    lse = torch.logsumexp(l, -1, keepdim=True)
    ce = (lse - l.gather(1, yb))[:, 0]
    tot = ((lse - l.gather(1, tb)) * cb).sum()
    g = (l - lse).exp_()  # in place: run uncompiled (the CPU, --compile off) it makes one copy of a block's logits more than the chain written out did
    g -= (torch.arange(l.shape[1], device=l.device) == tb).to(g.dtype)
    if fold:  # (`HEAD["fold"]`) the rows' coefficients taken in here, in 32 bits, before the gradient is cast to the logits' type
        g *= cb
    return ce, tot, g.to(logits.dtype)


SOFT = {"fn": _soft}  # `compile_conv` puts the compiled function here; the CPU keeps the plain one
# The head's settings for training, both to be timed on the card (train.py --head-block, --head-fold; 19 November, build/es1: a
# review's T7). block: rows scored at a time (8192: a block's logits and their gradient are 145 MB at 4,432 words, more than the
# RTX 4080's 64 MB L2 cache). fold: each row's coefficient is taken into the gradient inside `_soft` (one multiply, in 32 bits,
# before the 16-bit cast) where it was taken three times after it on the products' sides: the same numbers to rounding.
HEAD = {"block": 8192, "fold": False}


class _Head(torch.autograd.Function):
    """The cross-entropy of rows h (N, d), scored by `table` (V, d), against y and against tgt, and
    S = sum_i coef_i * CE(tgt_i). -> (S, CE against y; no gradient, it only sets the halt targets).

    The gradient of S is formed here, `block` rows at a time, and kept; backward only scales it.
    So no (N, vocabulary) tensor outlives its block, and the head is run once: keeping the logits
    for backward took a third more memory, and computing them again there a second pass.

    proj (d, dw), with `table` then (V, dw): the scoring table is table @ proj.T, every token's own vector through the
    one projection (`SLM.vectors`, `small_emb`), and the rows are scored in those dw dimensions: h @ proj first, a small
    product, so that the two products with a (rows, V) side are dw wide, not d. The same numbers, associated the other
    way. (code-o1: a review's C4. Tried on 17 November as --fast-head, when the copies of the logits that `_soft` now
    saves hid the gain.)"""

    @staticmethod
    def forward(ctx, h, table, proj, y, tgt, coef, block):
        kw = {"dtype": torch.promote_types(h.dtype, torch.float32), "device": h.device}  # the softmax is not taken in 16 bits
        ce, gh, gt, total = torch.empty(len(h), **kw), torch.empty_like(h), torch.zeros(table.shape, **kw), torch.zeros((), **kw)
        gp = None if proj is None else torch.zeros(proj.shape, **kw)
        low, soft, fold = None, SOFT["fn"] if h.is_cuda else _soft, HEAD["fold"]
        for s in range(0, len(h), block):
            hb, yb, tb, cb = h[s:s + block], y[s:s + block, None], tgt[s:s + block, None], wide(coef[s:s + block, None])
            # the rows in the vectors' own dimensions, and their logits: the table and the projection cast to the products' type
            # once (`low`), as autocast cast them at every block (the same numbers)
            z = hb if proj is None else F.linear(hb, (proj if low is None else lowp).T)
            logits = F.linear(z, table if low is None else low)
            if low is None:
                low, lowp = table.to(logits.dtype), None if proj is None else proj.to(logits.dtype)
            ceb, tot, g = soft(logits, yb, tb, cb, fold)  # g: softmax - target, d CE / d logits (with `fold`, times the rows' coefficients)
            ce[s:s + block] = ceb
            total += tot
            gz = g @ low                            # d S / d z, less the rows' coefficients: those go on the small side
            if fold:
                gh[s:s + block] = gz if proj is None else gz @ lowp.T
                gt += wide(g.T @ z.to(g.dtype))
                if proj is not None:
                    gp += wide(hb.to(g.dtype).T @ gz)
                continue
            gh[s:s + block] = cb * (gz if proj is None else gz @ lowp.T)
            gt += wide(g.T @ (z * cb).to(g.dtype))
            if proj is not None:
                gp += wide((hb * cb).to(g.dtype).T @ gz)
        ctx.save_for_backward(gh, gt.to(table.dtype), *(() if proj is None else (gp.to(proj.dtype),)))
        ctx.mark_non_differentiable(ce)
        return total, ce

    @staticmethod
    def backward(ctx, g, _):
        gh, gt, *gp = ctx.saved_tensors
        return gh * g, gt * g, gp[0] * g if gp else None, None, None, None, None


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
        self.slow = not c.no_m  # without M a read is what the conversation wrote and nothing else: a written key returns its value
        if self.slow:           # either way (the write stores v - M q, the read adds M q back), so M only speaks where nothing was written
            self.M = nn.Parameter(torch.zeros(c.dv, c.dk))
        self.eta = nn.Parameter(torch.zeros(()))  # write step size = 2 * sigmoid(eta)
        nn.init.constant_(self.gate.bias, -1.0)

    @exact
    def query(self, x):
        """-> normalised state h, query q, key code z."""
        h = self.norm(x.to(self.q.weight.dtype))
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

    def recall(self, z, dM, shared=None):
        """dM z. z: codes (..., C, .); dM: (..., keys, dv), one overlay per leading index -> (..., C, dv).

        A sparse code only touches its `active` rows of dM, so this is a weighted row lookup: all
        the overlays are laid end to end as one table and each code indexes into its own.
        shared: dM is the table of `shared` (`_Shared`): its gradient is made once, for all its reads.
        """
        if not isinstance(z, tuple):
            return z @ dM
        idx, val = z
        keys, dv = dM.shape[-2:]
        first = torch.arange(dM.numel() // (keys * dv), device=idx.device).view(*dM.shape[:-2], 1, 1) * keys
        got = self.bag((idx + first).flatten(0, -2), dM.reshape(-1, dv), val.flatten(0, -2), shared)
        return got.view(*val.shape[:-1], dv)

    one_back = False  # set by training (train.py --one-back): every read of a step's overlays has one backward (`_Shared`)

    def shared(self, seen):
        """With `one_back`, where gradients are taken: the overlays `seen` as one table whose reads share one backward
        (`_Shared`) -> what `recall` and `picked` take for it; else None."""
        if not (self.one_back and torch.is_grad_enabled() and seen.requires_grad):
            return None
        bucket = []
        return _Shared.apply(seen.reshape(-1, seen.shape[-1]), bucket), bucket

    @staticmethod
    def bag(rows, table, val, shared=None):
        """embedding_bag(rows, table, val): the read every `recall` and `picked` is; with `shared` (`Overlay.shared`) the
        table's gradient is left to `_Shared`."""
        if shared is None:
            return F.embedding_bag(rows, table, per_sample_weights=val, mode="sum")
        token, bucket = shared
        got = F.embedding_bag(rows, table.detach(), per_sample_weights=val, mode="sum")
        if got.requires_grad:
            got.register_hook(lambda grad: bucket.append((rows, val.detach(), grad)))
        return got + token

    @exact
    def read(self, q, z, dM):
        return self.o(q @ self.M.T + self.recall(z, dM) if self.slow else self.recall(z, dM))

    @exact
    def pick(self, q, z, dM, own):
        """`read` for single tokens, each with an overlay of its own among dM (N, keys, dv):
        q (K, dk), codes (K, .), own (K,) which overlay -> (K, d)."""
        return self.o(q @ self.M.T + self.picked(z, dM, own) if self.slow else self.picked(z, dM, own))

    def picked(self, z, dM, own, shared=None):
        """`pick`'s read of the overlays, before `o`: (K, dv). shared: as `recall` takes it."""
        if isinstance(z, tuple):  # the overlays laid end to end as one table (`recall`)
            (idx, val), (keys, dv) = z, dM.shape[-2:]
            return self.bag(idx + own[:, None] * keys, dM.reshape(-1, dv), val, shared)
        return (z[:, None] @ dM[own])[:, 0]

    @exact
    def out(self, q, parts):
        """`read` of several reads at once: what a token reads from the overlay, the sets loaded in its chunk and its chunk's
        own writes, (..., dv) each, summed before the one output layer `o` (it has no bias: the same numbers to rounding as `o`
        of each, added). Until 19 November `o` was taken of each (19 November, build/es1: a review's T9)."""
        got = sum(parts[1:], parts[0])
        return self.o(q @ self.M.T + got if self.slow else got)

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
        if self.fast_crowd:
            flat, w = idx.flatten(1), wide(val)
            bins = w.new_zeros(N, len(self.R)).scatter_add(1, flat, (w * wide(g)).flatten(1))
            return (bins.gather(1, flat).view(N, C, A) * w).sum(-1, keepdim=True).clamp(min=1.0)
        codes = val.new_zeros(N, len(self.R), C).scatter(1, idx.transpose(1, 2), val.transpose(1, 2))  # one column per token
        return (self.recall((idx, val), codes).abs() @ g).clamp(min=1.0)                               # recall gives z z^T

    fast_near = False  # set by training (train.py): `inside` and `nearby` by matching keys (`overlap`)

    def keyed(self, z):
        """The writes of every chunk listed by key, for `overlap`. z: sparse codes (N, C, active).
        -> the code entries as one number each (chunk, key, place in the chunk), in order; for
        every (chunk, key) where its first entry stands in that order and how many it has; the
        entries' values in that order; C and active."""
        idx, val = z
        N, C, A = idx.shape
        key = (idx + torch.arange(N, device=idx.device).view(N, 1, 1) * len(self.R)) * C + torch.arange(C, device=idx.device).view(1, C, 1)
        key, order = key.flatten().sort()  # a token's keys are all different, so no two entries are the same number
        counts = torch.bincount(torch.div(key, C, rounding_mode="floor"), minlength=N * len(self.R))
        return key, counts.cumsum(0) - counts, counts, wide(val).flatten().index_select(0, order), C, A

    def overlap(self, idx, val, own, keyed, at=None):
        """z_t . k_s of tokens t with the writes s of their chunk, found key by key.
        idx, val (K, active): the tokens' codes; own (K,): the chunk of each; at (K,): the place
        of each in its chunk, when only the writes before it are wanted (the others come back
        as zeros). -> (K, C).

        The numbers `recall(z, table)` reads from the table of `inside` (4,096 keys by 128
        writes a chunk, nearly all of it zeros: a token reads 32 rows of 128 and four or five
        in a hundred of what it reads is a write). Here a token's keys are looked up in the
        list of its chunk's writes by key, and only the pairs that share a key are multiplied:
        17,000-24,000 a chunk against 524,288 numbers read (the test set's conversations, a
        model trained with the read), and half of that where only the writes before the token
        count. The same products, added in another order (tests/test_core.py holds the two forms
        against each other in 64 bits). Training uses it from 18 November (the user: "Take the
        improved findings yes"); scoring and `step` keep the table, which is no slower there, so
        that no score of an earlier checkpoint moves by a rounding."""
        listed, first, counts, written, C, A = keyed
        key = (idx + own[:, None] * len(self.R)).flatten()
        start = first.index_select(0, key)
        if at is None:
            n = counts.index_select(0, key)  # the writes that share each of the tokens' keys
        else:                                # ... those of them that stand before the token: a key's writes are listed by place
            n = torch.searchsorted(listed, key * C + at.repeat_interleave(A)) - start
        return _Pairs.apply(wide(val).flatten(), written, start, n, listed, C, A).view(len(idx), C)

    @exact
    def inside(self, kq, z, v, g, back):
        """`near`: one chunk's own writes as the tokens inside it can read them, prepared once for
        every pass. kq (N, C, dk), z sparse codes (N, C, active), v (N, C, dv), g (N, C, 1): the
        chunk's writes, as `consolidate` takes them; back (N, C, dv): what each write's key
        returns from the overlay as the chunk finds it.
        -> the write keys as a table (N, keys, C), a weight for each reader and write (N, C, C),
        and what each write adds along its key (N, C, dv): for `nearby`.

        Why. The overlay is written when a chunk ends, so a fact told and asked for inside one
        chunk of 128 tokens was not in it: the model answered "<load>", the call for an entry
        that was never told (35% of such recalls right, against 70% for a fact told a chunk
        earlier, in conversations of nothing else: 18 November). What the chunk will write is
        known as soon as each token has had its first pass, so a token can read it then. With
        the read, after 2,000 steps of training on it: 93%, and 91% a chunk earlier; the
        tested model with the read only switched on: 81%. No weights.

        What a token reads is what the overlay would return if the chunk had ended just
        before it: `consolidate`'s step over the writes before the token, each divided by the
        gated writes before the token that share its key. So nothing is read from a token
        that comes later, the read is the same a token a call (`step`), and a chunk's last
        token reads very nearly what the next chunk will find written."""
        idx, val = z
        N, C, _ = idx.shape
        err = v - (kq @ self.M.T + back if self.slow else back)
        g = wide(g)  # the sums in 32 bits, as `crowding` takes them
        if self.fast_near:  # no table: the writes by key (`overlap`), which `nearby` takes in the table's place
            table = self.keyed(z)
            both = self.overlap(idx.flatten(0, 1), val.flatten(0, 1), torch.arange(N, device=idx.device).repeat_interleave(C), table).view(N, C, C)
        else:
            table = val.new_zeros(N, len(self.R), C).scatter(1, idx.transpose(1, 2), val.transpose(1, 2))  # one column per write
            both = wide(self.recall(z, table))
        upto = (both.abs() * g.transpose(1, 2)).cumsum(-1)  # [s, j]: the gated writes up to j that share s's key
        crowd = F.pad(upto[..., :-1], (1, 0)).clamp(min=1.0)                       # [s, t]: ... before token t
        weigh = (2 * torch.sigmoid(wide(self.eta)) * g / crowd).transpose(1, 2).tril(-1)  # [t, s]: nothing from itself or from later
        return table, weigh, wide(err)

    @exact
    def inside_now(self, buf, errs):
        """`inside` for the token being read (`SLM.step`): the writes its chunk has so far, as the
        state keeps them (keys, codes, values, gates, a token each), and their errors.
        -> the table (B, keys, n), the weights (B, 1, n), the errors (B, n, dv)."""
        join = lambda parts: torch.cat(parts, 1)
        _, kz, _, g = zip(*buf)
        idx, val = map(join, zip(*kz))
        g = wide(join(g))
        table = val.new_zeros(len(val), len(self.R), val.shape[1]).scatter(1, idx.transpose(1, 2), val.transpose(1, 2))
        crowd = (wide(self.recall((idx, val), table)).abs() @ g).clamp(min=1.0)
        return table, (2 * torch.sigmoid(wide(self.eta)) * g / crowd).transpose(1, 2), wide(join(errs))

    def near_add(self, kept, z, g, err, C):
        """`SLM.step`: one more write of the chunk being read, for the tokens after it to read (`near_now`). kept: None
        at a chunk's first token, else what this returned before. z: the write's sparse code (B, 1, active); g (B, 1, 1):
        its gate; err (B, 1, dv): what it adds along its key (`miss`). -> kept: the codes, gates and errors of the
        chunk's writes so far in buffers a chunk long, the sum of the gated codes a key unit (B, keys), and how many.

        `inside_now` laid the writes out again for every token as a (B, keys, n) table, 2 MB a stream late in a chunk
        and half a gigabyte for the 256 streams of a closed-loop scoring, to take a few rows of it. (18 November: a
        review, docs/reviews/2026-11-18-model-performance-gemini-neon.md, C2.)"""
        idx, val = z
        if kept is None:
            B, _, A = idx.shape
            kept = [idx.new_zeros(B, C, A), val.new_zeros(B, C, A), wide(g).new_zeros(B, C, 1), wide(err).new_zeros(B, C, err.shape[-1]),
                    wide(val).new_zeros(B, len(self.R)), 0]
        n = kept[5]
        kept[0][:, n], kept[1][:, n], kept[2][:, n], kept[3][:, n] = idx[:, 0], val[:, 0], wide(g[:, 0]), wide(err[:, 0])
        kept[4].scatter_add_(1, idx[:, 0], wide(val[:, 0]) * wide(g[:, 0]))
        kept[5] = n + 1
        return kept

    @exact
    def near_now(self, kept):
        """`inside` for the token being read (`SLM.step`), from `near_add`'s buffers: -> the codes of the writes its chunk
        has so far (B, n, active), their weights (B, 1, n) and their errors (B, n, dv), for `nearby_now`.
        The gated writes that share a write's key are counted from the one sum a key unit (the weights of a code
        are not negative, so a sum of overlaps is the overlap with the sum: `crowding`'s short form)."""
        idx, val, g, err, bins, n = kept
        idx, val = idx[:, :n], val[:, :n]
        crowd = (bins.gather(1, idx.flatten(1)).view_as(val) * wide(val)).sum(-1, keepdim=True).clamp(min=1.0)
        return (idx, val), (2 * torch.sigmoid(wide(self.eta)) * g[:, :n] / crowd).transpose(1, 2), err[:, :n]

    @exact
    def nearby_now(self, z, writes, weigh, err):
        """`nearby` for the token being read: its pass's code z (B, 1, active) against the writes of `near_now`
        -> (B, 1, dv). The code is written out over the key units once (16 KB a stream) and each write takes its
        own units of it."""
        (qi, qv), (idx, val) = z, writes
        dense = wide(qv).new_zeros(len(qi), len(self.R)).scatter_(1, qi[:, 0], wide(qv[:, 0]))
        both = (dense.gather(1, idx.flatten(1)).view_as(val) * wide(val)).sum(-1)
        return (both[:, None] * weigh) @ err

    @exact
    def miss(self, kq, z, v, dM):
        """What a write adds along its key: its value less what the key returns already."""
        return v - (kq @ self.M.T + self.recall(z, dM) if self.slow else self.recall(z, dM))

    @exact
    def nearby(self, z, table, weigh, err, chunks=None):
        """What tokens read on a pass from their chunk's own writes (`inside`).
        z: the pass's codes (N, C, active) -> (N, C, dv), to go through `o` like any read.
        chunks (N,): with `fast_near`, which of `inside`'s chunks these are (`weigh`, `err` sliced to them), where not all."""
        if isinstance(table, tuple):  # `fast_near`: the writes by key, and of them the ones before each token (`weigh` is zero for the rest)
            (idx, val), (N, C) = z, weigh.shape[:2]
            own, at = (torch.arange(N, device=idx.device) if chunks is None else chunks).repeat_interleave(C), torch.arange(C, device=idx.device).repeat(N)
            return (self.overlap(idx.flatten(0, 1), val.flatten(0, 1), own, table, at).view(N, C, C) * weigh) @ err
        assert chunks is None, "the table of the writes is for a whole batch"
        return (wide(self.recall(z, table)) * weigh) @ err

    @exact
    def nearby_rows(self, z, table, weigh, err, own, at):
        """`nearby` for single tokens: codes (K, active) of the tokens at place `at` (K,) of the
        chunks `own` (K,) -> (K, dv)."""
        idx, val = z
        if isinstance(table, tuple):  # `fast_near`: the writes by key
            return ((self.overlap(idx, val, own, table, at) * weigh[own, at])[:, None] @ err[own])[:, 0]
        keys, C = table.shape[1:]
        got = F.embedding_bag(idx + own[:, None] * keys, table.reshape(-1, C), per_sample_weights=val.to(table.dtype), mode="sum")
        return ((wide(got) * weigh[own, at])[:, None] @ err[own])[:, 0]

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
        err = v - (q @ self.M.T + self.recall(z, dM) if self.slow else self.recall(z, dM))
        if not isinstance(z, tuple):
            crowd = ((z @ z.transpose(1, 2)).abs() @ g).clamp(min=1.0)
            return dM + z.transpose(1, 2) @ (2 * torch.sigmoid(self.eta) * g / crowd * err)
        idx, val = z  # (B, C, active)
        (B, K, dv), C = dM.shape, idx.shape[1]
        crowd = self.crowding(idx, val, g)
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
        crowd = self.crowding(one(idx), one(val), one(g))
        scale = (2 * torch.sigmoid(self.eta) * one(g) / crowd).unflatten(0, (B, n))
        rows = idx + torch.arange(B, device=idx.device).view(B, 1, 1, 1) * K  # in the overlays laid end to end
        return list(zip(*(t.unbind(1) for t in (rows, val, q @ self.M.T if self.slow else torch.zeros_like(v), v, scale))))

    @exact
    def write(self, dM, rows, val, slow, v, scale):
        """One chunk's writes into dM (B, keys, dv), from what `plan` prepared: `consolidate`."""
        B, K, dv = dM.shape
        laid = dM.reshape(B * K, dv)
        back = F.embedding_bag(rows.flatten(0, 1), laid, per_sample_weights=val.flatten(0, 1), mode="sum").view(B, -1, dv)
        step = scale * (v - (slow + back))
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        return laid.index_add(0, rows.flatten(), add).view(B, K, dv)

    @exact
    def write_gathered(self, dM, rows, val, slow, v, scale):
        """`write`, its read of the overlay a gather and a sum in place of embedding_bag (products and sum in 32 bits or more,
        as embedding_bag adds them): for the compiled chunk write of training (`SLM.compile_conv`: `quick_write`), where it is
        a few fused kernels each way, and embedding_bag's backward was 19 launches a chunk on the card (build/es1/es2, 20
        November). The same numbers to rounding."""
        B, K, dv = dM.shape
        laid = dM.reshape(B * K, dv)
        wide_ = torch.promote_types(laid.dtype, torch.float32)
        back = (laid[rows.flatten()].view(*rows.shape, dv).to(wide_) * val.to(wide_)[..., None]).sum(-2).to(laid.dtype)
        step = scale * (v - (slow + back))
        add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(0, 2).to(dM.dtype)
        return laid.index_add(0, rows.flatten(), add).view(B, K, dv)


class Loaded:
    """The memory sets a batch loads, compacted: (L, keys, dv) for the L sheets that are loaded, with the batch row and the
    position of each. Laid out as (B, S, keys, dv) with S the most a row can load (16 at 4,096 tokens), three quarters of
    it was empty, and it was added to the overlay with one product over all of it at every chunk and read whole at every
    pass. Training's form; scoring keeps the dense one. (code-o1, 18 November: a review's C3.)"""

    def __init__(self, compact, lb, lat, C, chunks):
        """compact (L, keys, dv), lb and lat (L,): the sets, their batch rows and load positions, in the order of the chunks
        they are loaded in; chunks: that chunk for each, a list (so that nothing here asks the card)."""
        self.compact, self.lb, self.lat, self.C = compact, lb, lat, C
        self.chunk = torch.div(lat, C, rounding_mode="floor")
        self.at = {}  # chunk -> the run of sets loaded in it
        for i, s in enumerate(chunks):
            self.at[s] = (self.at.get(s, (i,))[0], i + 1)

    def add_to(self, dM, s):
        """The sets loaded during chunk s join their rows' overlays."""
        if s not in self.at:
            return dM
        a, b = self.at[s]
        return dM.index_add(0, self.lb[a:b], self.compact[a:b].to(dM.dtype))

    def loaded(self, mem, z, n):
        """`SLM._loaded`: what codes z (B, n, C, .) read from the sets loaded so far in their chunk -> (B, n, C, dv)."""
        B, C = z[0].shape[0], self.C
        got = mem.recall(mem.each(z, lambda t: t[self.lb, self.chunk]), self.compact)  # (L, C, dv)
        live = torch.arange(C, device=self.lb.device) >= (self.lat % C)[:, None]
        out = got.new_zeros(B, n, C, got.shape[-1])
        return out.index_put((self.lb, self.chunk), got * live[..., None], accumulate=True)

    def only(self, rows, B):
        """The sets of the batch rows `rows` (some of the B, in order), with their rows numbered as places among `rows`: for
        a pass run for those rows alone (`SLM._split_pass`). For the read of passes after the first (`loaded`), not `add_to`."""
        pos = torch.full((B,), -1, dtype=torch.long, device=self.lb.device).index_copy(0, rows, torch.arange(len(rows), device=rows.device))
        keep = (pos[self.lb] >= 0).nonzero()[:, 0]
        out = Loaded.__new__(Loaded)
        out.compact, out.lb, out.lat, out.C, out.at = self.compact.index_select(0, keep), pos[self.lb].index_select(0, keep), self.lat.index_select(0, keep), self.C, {}
        out.chunk = self.chunk.index_select(0, keep)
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
        (idx, val), (keys, dv), (k, l) = z, self.compact.shape[-2:], pairs
        got = F.embedding_bag(idx[k] + l[:, None] * keys, self.compact.reshape(-1, dv), per_sample_weights=val[k].to(self.compact.dtype), mode="sum")
        return got.new_zeros(K, dv).index_add(0, k, got)


def compact_sets(model, sheets, load_at, spent, used, loads=None):
    """The sets of a training batch as `Loaded`, or None where the batch loads none (a batch of stories).
    loads (L, 3): the row, slot and position of every sheet the batch loads (`slm.data.loads`). Training reads it from
    the batch while that is still on the CPU, as it does `used`; found here, it makes the host wait for the card."""
    C = model.c.chunk
    if loads is None:
        loads = torch.cat(((load_at >= 0).nonzero(), load_at[load_at >= 0][:, None]), 1).cpu()
    if not len(loads):
        return None
    loads = loads[torch.argsort(loads[:, 2] // C, stable=True)]  # by the chunk they are loaded in
    keep, chunks = (loads[:, 0] * sheets.shape[1] + loads[:, 1]).tolist(), (loads[:, 2] // C).tolist()
    lb, ls, lat = ((loads.long().pin_memory() if sheets.is_cuda else loads.long()).to(sheets.device, non_blocking=True)).unbind(1)  # one copy (until 19 November three)
    compact = model.write_sets(sheets[lb, ls][:, None], spent=spent, used=None if used is None else [used[i] for i in keep])[:, 0]
    return Loaded(compact, lb, lat, C, chunks)


def nearby_rows_scatter(mem, z, cut):
    """`Overlay.nearby_rows` for single tokens (`SLM._rows_mem`), without `_Pairs`: each token's code written out over the key
    units once (16 KB) and its chunk's writes each take their own units of it, (K, C, active) numbers. cut: `SLM._rows_ready`'s
    slices of `inside` for these tokens, made once for all their passes: the weights of their chunk's writes for each (K, C),
    the writes' errors (K, C, dv) and codes (K, C, active). The writes at or after a token are weighed by zero, as `weigh`
    holds. (code-o1, 18 November: a review's C2, change 1, compared every key of a token with every key of every write of its
    chunk, (K, active, C, active), and sliced `inside` again at every pass; 19 November, build/es1: a review's T3, part 2.)"""
    (idx, val), (weigh, err, widx, wval) = z, cut
    K, C, A = widx.shape
    with torch.autocast("cuda", enabled=False):
        v = wide(val)
        dense = v.new_zeros(K, len(mem.R)).scatter(1, idx, v)  # a token's keys are all different: nothing is added
        both = (dense.gather(1, widx.flatten(1)).view(K, C, A) * wide(wval).to(v.dtype)).sum(-1)
        return ((both * weigh)[:, None] @ err)[:, 0]


class SLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.tok = c, BYTES  # tok: the Vocab whose word list `vocab` holds vectors for
        self._table = {}             # see table()
        assert c.words or not c.small_emb, "small byte vectors are projected by the words' matrices"
        assert not c.id_dim or (c.words and 0 < c.id_dim < c.dw), "a name tag is part of a word's row: give words, and dw above id_dim"
        self.emb = nn.Embedding(c.vocab, c.dw if c.small_emb else c.d)
        if c.words:
            self.vocab = nn.Parameter(torch.randn(c.words, c.dw - c.id_dim) / math.sqrt(c.dw))  # memory, not base weights; with id_dim the idea part
            if c.id_dim:
                # The name tags: made from the word list's spelling whenever the model is given one (`tok`), never saved. Their
                # length is fixed (`Config.id_scale`): a buffer, saved with the weights and not trained, so that a checkpoint
                # of the tests that learned it as a weight (code-sp: 0.0773) loads with its own.
                self.register_buffer("word_ids", torch.zeros(c.words, c.id_dim), persistent=False)
                self.register_buffer("id_scale", torch.tensor(float(c.id_scale)))
            self.word = nn.Linear(c.dw, c.d, bias=False)
            if c.in_proj:
                self.word_in = nn.Linear(c.dw, c.d, bias=False)
        self.pre = nn.ModuleList(Block(c) for _ in range(c.n_pre))
        self.loop = nn.ModuleList(Block(c, "loop") for _ in range(c.n_loop))
        if c.coda:  # (a model without a coda builds as it did)
            self.coda = nn.ModuleList(Block(c, "coda") for _ in range(c.coda))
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
                self.after = nn.Linear(c.point if c.after_spot else c.d, 2 * c.point, bias=False)
            if c.nowhere:  # the key of no place: what a pass's query has to beat to point anywhere; starts at nothing (a score of 0)
                self.none = nn.Parameter(torch.zeros(c.point))
            self.aimed = nn.Parameter(torch.zeros(2, c.d))      # how strongly each unit takes the states at those two tokens; starts at nothing
            if c.qk_norm:  # `qk_norm`: gains for the pointer's queries and keys, and one scale for its scores (it starts at 4: 4 * sqrt(point) at most)
                self.aim_gain, self.spot_gain = nn.Parameter(torch.ones(c.point)), nn.Parameter(torch.ones(c.point))
                self.aim_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        assert c.expand or not c.near, "the read inside a chunk is written for expanded keys"
        depth = c.n_pre + c.coda + c.n_loop * c.max_loops
        for name, p in self.named_parameters():
            if p.ndim == 2 and name not in ("mem.M", "passes", "vocab", "fed", "aimed"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * depth) if name.endswith(("proj.weight", "out.weight")) else 0.02)
        nn.init.zeros_(self.halt.weight)
        if c.small_emb:  # as the words' vectors start: the projection then gives both the size a full-width vector starts with
            nn.init.normal_(self.emb.weight, std=1 / math.sqrt(c.dw))
        if c.point and c.ahead:
            nn.init.zeros_(self.after.weight)
        nn.init.constant_(self.halt.bias, -2.0)  # start out using every loop; stopping is learned
        if c.point and c.nowhere and c.qk_norm:  # a normed key cannot start at nothing: "nowhere" starts as a small random direction
            nn.init.normal_(self.none, std=0.02, generator=torch.Generator().manual_seed(1002))
        if c.feed:
            nn.init.zeros_(self.says.weight)
            nn.init.constant_(self.says.bias, -4.0)  # start out saying no thoughts
        if c.mem_gate:  # (E2) made last, so that every other weight starts as it did; it starts open everywhere (`_read_gate`)
            self.reads = nn.Linear(c.d, 1)
            nn.init.zeros_(self.reads.weight)
            nn.init.constant_(self.reads.bias, 3.0)

    @property
    def tok(self):
        return self._tok

    @tok.setter
    def tok(self, value):
        """The word list. With `id_dim` giving the model its word list makes the words' name tags (`hash_id`)."""
        self._tok = value
        if self.c.id_dim and len(value):
            assert len(value) == self.c.words, f"{len(value)} words for a table of {self.c.words}"
            with torch.no_grad():
                self.word_ids.copy_(torch.tensor([hash_id(w, self.c.id_dim) for w in value.words], dtype=torch.float32))

    def n_params(self):
        """Base weights. The vocabulary table is memory and is not counted (nor are the name tags and their length: buffers,
        made from the spelling and fixed)."""
        return sum(p.numel() for name, p in self.named_parameters() if name != "vocab")

    def listed(self):
        """The words' own vectors, (words, dw): `vocab`, or with `id_dim` each word's idea (`vocab`) followed by its name tag
        times `id_scale`."""
        if not self.c.id_dim:
            return self.vocab
        return torch.cat((self.vocab, self.id_scale * self.word_ids.to(self.vocab.dtype)), 1)

    def vectors(self):
        """Every token's own vector with `small_emb`, (V, dw): the bytes and protocol tokens, then the words (`listed`). `table`
        is these through `word` (or `word_in`, to read them)."""
        return torch.cat((self.emb.weight, self.listed()))

    _held = None  # inside `loss`: the vectors and tables of this step, made once (`table`, `_vectors`)

    def _vectors(self):
        """`vectors()`, made once a training step (`loss` holds them; swap training's `standing` puts its rows in them)."""
        if self._held is None:
            return self.vectors()
        if "vectors" not in self._held:
            self._held["vectors"] = self.vectors()
        return self._held["vectors"]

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
        def build():
            if self.c.small_emb:  # bytes and protocol tokens are `dw` wide like the words, and one product projects them all.
                return wide(proj(self._vectors()))  # 32-bit, as the table with full-width byte vectors is: the states stay 32-bit where training runs its products in 16
            return torch.cat((self.emb.weight, proj(self.listed())))
        if self._held is not None:  # inside one training step (`loss`): built once, read by every part of the step
            if read not in self._held:
                self._held[read] = build()
            return self._held[read]
        if self.training or torch.is_grad_enabled():
            return build()
        stamp = [(p._version, p.data_ptr(), p.dtype) for p in (self.emb.weight, self.vocab, proj.weight) + ((self.id_scale, self.word_ids) if self.c.id_dim else ())]
        if self._table.get(read, (None,))[0] != stamp:
            self._table[read] = stamp, build()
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
        if self.quick_pre is not None and torch.is_grad_enabled():  # training, with the prelude compiled (`compile_conv(prelude=True)`)
            return self.quick_pre(x, cis), cis
        return self._prelude(x, cis), cis

    def _prelude(self, x, cis):
        """The blocks before the loop: a function of its own so that it can be compiled."""
        for blk in self.pre:
            x = blk(x, cis, self.c.chunk)
        return x

    quick_pre = None  # set by `compile_conv(prelude=True)`: `_prelude`, compiled (a switch, to be timed on the card: train.py --compile-prelude)

    def _coda(self, x, cis):
        """The blocks after the loop (`Config.coda`) over whole conversations: x (B, T, d), every token's final state, each
        read with the final states of the tokens before it in its window, as the blocks before the loop read the input.
        -> what the head scores, before its norm. `step` runs the same a token a call, once the token's last pass is done.

        Why (docs/reviews/2026-11-19-cot-gemini.md, E3). In the loop a token at pass r reads the tokens before it as they
        stand at pass r: at its first pass their first-pass states, whatever chain they ran after it. A token that stops
        after its first pass never reads what the token before it found. The coda reads every token's finished state."""
        for blk in self.coda:
            x = blk(x, cis, self.c.chunk)
        return x

    def _coda_finals(self, x, cis):
        """What the coda's blocks show a token of the tokens before it: each block's keys|values of the final states x
        (B, T, d), (B, g, T, 2 * hd) a block, as `Block.keys` gives them to a token a call."""
        kvs = []
        for blk in self.coda:
            kvs.append(blk.keys(x, cis)[1])
            x = blk(x, cis, self.c.chunk)
        return kvs

    def _coda_held(self, xs, fin, stop, ran, thr=0.5):
        """What the coda shows in training of the tokens before a token: each token's state after the first
        pass it ran at which its gate said stop (at thr, scoring's), and where it never did, its final state fin (B, T, d).
        xs (R, B, T, d): the states after each pass; stop, ran (R, B, T): the gate's logits and which passes ran. A token
        that obeyed its gate stopped there, so this is its final state; one that explored ran past it, which inference
        would not have done (exp-mx8-cot3, 20 November: shown pass 8 of the tokens before it, the gate learned to stop an
        answer's later tokens at pass 0)."""
        fire = ran & (stop > stop_cut(thr, stop.device))
        first = fire.to(torch.uint8).argmax(0)  # (B, T): the first pass at which it fired (argmax gives the first of equals)
        held = xs.gather(0, first[None, ..., None].expand(1, *fin.shape))[0]
        return torch.where(fire.any(0)[..., None], held.to(fin.dtype), fin)

    def _coda_mixed(self, u, kvs, cis):
        """What every token would say through the coda had it stopped with the state u (B, T, d): u is its query and its own
        key|value, and the tokens before it in its window show the final states' (`kvs`, `_coda_finals`). -> (B, T, d).
        Where u is a token's final state this is `_coda` there (to rounding: the keys are laid out otherwise)."""
        (B, T, d), C, dev = u.shape, self.c.chunk, u.device
        n = T // C
        i, j = torch.arange(C, device=dev)[:, None], torch.arange(C, device=dev)
        see = torch.cat((torch.ones(C, C, dtype=torch.bool, device=dev), j < i, j == i), 1).repeat(n, 1, 1)  # (n, C, 3C): the chunk before, the
        see[0, :, :C] = False                                                                               # chunk's finals before it, itself
        see = see.expand(B, n, C, 3 * C).flatten(0, 1)[:, None]  # (B * n, 1, C, 3C); the first chunk has none before it
        for blk, kv in zip(self.coda, kvs):
            q, own = blk.keys(u, cis)
            fin = kv.unflatten(2, (n, C))
            before = torch.cat((torch.zeros_like(fin[:, :, :1]), fin[:, :, :-1]), 2)
            k, v = torch.cat((before, fin, own.unflatten(2, (n, C)).to(fin.dtype)), 3).transpose(1, 2).flatten(0, 1).chunk(2, -1)  # (B * n, g, 3C, hd)
            att = F.scaled_dot_product_attention(q.unflatten(2, (n, C)).transpose(1, 2).flatten(0, 1), k.to(q.dtype), v.to(q.dtype), attn_mask=see,
                                                 enable_gqa=blk.g != blk.h)  # (B * n, h, C, hd)
            u = blk.finish(u, att.unflatten(0, (B, n)).transpose(1, 2).flatten(2, 3))
        return u

    def _coda_rows(self, u, kvs, cis, b, t, r):
        """`_coda_mixed` for the rows a pass runs: u (K, d), the states of the tokens at (b, t) (K,) after their pass r (K,);
        a token may stand in several rows, a pass each. -> (K, d).
        The rows go a chunk and a pass at a time: a group's queries attend over the final states of the chunk before and of
        their own chunk up to themselves, which the group shares, and over their own keys, each row its own. No window is
        copied a row (the pass of the running tokens alone did that, a window a token and a block, and on the card E1 ran
        out of memory with it, 20 November): what is copied is a window a group and a padded query a row."""
        C, (B, g, T, _), dev = self.c.chunk, kvs[0].shape, u.device
        n = T // C
        key, order = ((r * B + b) * n + torch.div(t, C, rounding_mode="floor")).sort(stable=True)
        _, grp, count = torch.unique_consecutive(key, return_inverse=True, return_counts=True)
        G, M = len(count), int(count.max())  # groups, and the most rows a group has
        first = torch.cumsum(count, 0) - count
        slot = torch.arange(len(key), device=dev) - first[grp]  # each row's place in its group
        bs, ts, us = b[order], t[order], u[order]
        gb, gc = bs[first], torch.div(ts[first], C, rounding_mode="floor")
        at = (gc - 1)[:, None] * C + torch.arange(2 * C, device=dev)  # (G, 2C): the window, the chunk before and the group's own
        tq = torch.full((G, M), -1, device=dev).index_put((grp, slot), ts)  # each query's position (-1: padding)
        own = torch.eye(M, dtype=torch.bool, device=dev).expand(G, M, M)   # a row reads its own key alone (padding its own, of zeros)
        see = torch.cat(((at >= 0)[:, None] & (at[:, None] < tq[..., None]), own), -1)[:, None]  # (G, 1, M, 2C + M)
        for blk, kv in zip(self.coda, kvs):
            q, new = blk.keys(us[None], cis[ts])  # the K rows as one row of K positions: (1, h, K, hd) and (1, g, K, 2 * hd)
            win = kv.transpose(1, 2)[gb[:, None], at.clamp(min=0)].to(q.dtype)  # (G, 2C, g, 2 * hd): the final states'
            mine = q.new_zeros(G, M, *new.shape[1::2]).index_put((grp, slot), new[0].transpose(0, 1))  # (G, M, g, 2 * hd)
            k, v = torch.cat((win, mine), 1).transpose(1, 2).chunk(2, -1)  # (G, g, 2C + M, hd)
            qq = q.new_zeros(G, M, *q.shape[1::2]).index_put((grp, slot), q[0].transpose(0, 1)).transpose(1, 2)  # (G, h, M, hd)
            att = F.scaled_dot_product_attention(qq, k, v, attn_mask=see, enable_gqa=blk.g != blk.h).transpose(1, 2)[grp, slot]  # (K, h, hd)
            us = blk.finish(us[:, None], att[:, :, None])[:, 0]
        return torch.empty_like(us).index_copy(0, order, us)

    def coda_passes(self, xs, fin, cis):
        """Every pass of every token said through the coda, as it would say it had it stopped there (`_coda_mixed`): xs
        (R, B, T, d), the states after each pass (`forward` with `deep` gives them, and fin, the final states) -> (R, B, T, d),
        normed as the head reads them. For diagnostics that score each pass (hops.py)."""
        kvs = self._coda_finals(fin, cis)
        return torch.stack([self.norm(self._coda_mixed(x, kvs, cis)) for x in xs])

    def write_set(self, idx, sweeps=1, spent=None):
        """The overlay a blank model writes after reading idx (B, n * chunk): a memory set, (B, keys, dv).

        The text is written chunk after chunk into the one overlay, exactly as a conversation is.
        Only the first loop pass is needed, because that is what fixes a token's write.
        `sweeps` repeats the write over the whole text. Each repeat corrects what the last one
        left wrong, so a set holds more (see probe.py); it costs no further pass of the model.
        `spent`, a list, collects the summed write gates, for the loss.
        """
        x, cis = self._open(idx)
        compiled = torch.is_grad_enabled() and self.quick is not None  # training on the card: the pass and the writes as compiled for
        if compiled:                                                    # the conversations (build/es1/es2, 20 November): the same numbers to rounding
            once = self.quick if self.quick_sets is None else self.quick_sets  # (`graphs`: the sets' shapes change, no graph recorded)
            y, h, q, z = once(x, self.passes[0], torch.ones_like(idx, dtype=torch.bool)[..., None], cis)  # (`think`: every token runs)
        else:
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
        if compiled and self.quick_write is not None and self.c.expand:  # `consolidate` as `plan` and the compiled `write` (`forward`'s pass 0)
            plan = self.mem.plan(kq, kz, v, g)
            for s in list(range(kq.shape[1])) * sweeps:
                dM = self.quick_write(dM, *plan[s])
            return dM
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
        out = self.mem.q.weight.new_zeros(len(flat), self.c.expand or self.c.dk, self.c.dv)
        groups = [(n, rows[k:k + max(1, 32768 // (n * C))]) for n in sorted(set(used) - {0}) for rows in ([i for i, u in enumerate(used) if u == n],)
                  for k in range(0, len(rows), max(1, 32768 // (n * C)))]  # bounded work per call
        if groups:  # every group's rows in one copy to the card (until 19 November a pinned copy a group)
            ats = torch.tensor([i for _, rows in groups for i in rows])
            ats = (ats.pin_memory() if flat.is_cuda else ats).to(flat.device, non_blocking=True).split([len(rows) for _, rows in groups])
            for (n, _), at in zip(groups, ats):
                out[at] = self.write_set(flat[at, :n * C], sweeps, spent)
        return out.unflatten(0, sheets.shape[:2])

    def onward(self, h, stop, cut, given=None):
        """Whether a token goes on after a pass that is the `max_loops`-th or later (a `cap` above
        `max_loops`): only where its own gate says so, whatever threshold the caller gave, and
        only where the pass says a thought for the next one to read back. h (..., d): the
        pass's states; stop (...): its stop logits; given (..., slots): the thoughts the caller
        has for the pass in place of the model's own.

        Why the thought. In training a token without a longer chain of thought ends at
        `max_loops` whatever its gate says (a pass over everything is what the later passes
        are not), so a token that went on without one would be doing what it was never
        trained to: on stories a model with a cap of 100 lost 0.016 bits a character to the
        few tokens whose gate had not stopped them by the eighth pass, and the scoring kept
        keys for a hundred passes (17 November). The passes past `max_loops` are for chains
        of thought, and a chain is what a pass says."""
        says = given[..., 0] >= 0 if given is not None else self.says(h)[..., 0] > 0 if self.c.feed else torch.zeros_like(stop, dtype=torch.bool)
        return ~(stop > cut.clamp(max=0)) & says

    def slot(self, h, k):
        """States (..., d) as slot k reads them: score the result against the token table."""
        return h if k == 0 else h[..., self.order[k]] * self.flip[k]

    def feeds(self):
        """A table per slot: each token as the next pass reads it back from that slot, which is its
        input vector laid where the slot reads and scaled by `fed`. Outside training it is kept, as
        `table` is (a token a call read back thoughts at every pass that said one, and made these
        again each time: 19 November, build/es1, a review's S2)."""
        read = self.table(read=True)
        if not (self.training or torch.is_grad_enabled()):
            stamp = (id(read), self.fed._version, self.fed.data_ptr())
            if self._table.get("feeds", (None,))[0] == stamp:
                return self._table["feeds"][1]
        out = [read * self.fed[0]]
        for k in range(1, self.c.slots):  # the reverse of `slot`: unit order[k][i] of the state is what slot k reads as unit i
            out.append(torch.zeros_like(read).index_copy(1, self.order[k], read * self.flip[k]) * self.fed[k])
        if not (self.training or torch.is_grad_enabled()):
            self._table["feeds"] = stamp, out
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

    def _fed_rows(self, h, b, t, on, given, aim, place, feeds):
        """`reread` and `repoint` with the data's thoughts and places, for the rows (b, t) (K,) that have one: what the next
        pass reads back there, (K, d), to be added to those rows. given (K, slots) and aim (K, 2) or None: the data's, -1 for
        none; on (B, T): the tokens that go on. Elsewhere the two add nothing (19 November, build/es1: a review's T5; they were
        worked out over every position of every pass, where 0.7% of a task batch's positions have something to read back)."""
        c, o = self.c, on[b, t]
        has = (given >= 0) & o[:, None]
        back = sum(F.embedding(given[:, k].clamp(min=0), feeds[k]) * has[:, k, None] for k in range(c.slots)).to(h.dtype)
        if aim is not None:
            got = place[b, aim[:, 0].clamp(min=0)] * self.aimed[0] + place[b, aim[:, 1].clamp(min=0)] * self.aimed[1]
            back = back + (got * ((aim[:, 0] >= 0) & o)[:, None]).to(h.dtype)
        return back

    def fed_into(self, x, h, b, t, on, given, aim, place, feeds):
        """x (B, T, d) with `_fed_rows` added at the rows (b, t): in one function, so that training compiles it as one graph
        (`compile_conv`: `quick_fed`, open sizes; until 20 November about 24 launches a pass and three times that in the
        backward: build/es1/es2)."""
        return x.index_put((b, t), self._fed_rows(h, b, t, on, given, aim, place, feeds), accumulate=True)

    quick_fed = None  # set by `compile_conv()`: `fed_into`, compiled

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
        own = self.spot(place)
        return torch.cat((own, self.after(own if self.c.after_spot else place)), -1) if self.c.ahead else own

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
        ask = self.aim(h).unflatten(-1, (2, -1))
        if self.c.qk_norm:
            ask, mine = self.sharp(ask), self.keyed_norm(mine)
        score = torch.einsum("kap,kwp->kaw", ask, mine.to(ask.dtype)) / math.sqrt(self.c.point)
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
        ask = self.aim(h).unflatten(-1, (2, -1))
        if self.c.qk_norm:
            return self.sharp(ask) @ self.keyed_norm(self.none) / math.sqrt(self.c.point)
        return ask @ self.none / math.sqrt(self.c.point)

    def sharp(self, ask):
        """`qk_norm`: the pointer's queries at unit size, times their gains and the pointer's scale."""
        return F.rms_norm(wide(ask), ask.shape[-1:], eps=1e-6) * self.aim_gain * self.aim_scale.exp()

    def keyed_norm(self, key):
        """`qk_norm`: a place's key (its own and what the places after it add, summed) at unit size, times its gains."""
        return F.rms_norm(wide(key), key.shape[-1:], eps=1e-6) * self.spot_gain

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
                cis=None, points=None, aimed=None, rest=False, far=None, head=True, fed=None, keyed=True, count=None, once=None):
        """Teacher-forced pass over whole conversations. idx: (B, T), T a multiple of the chunk size.

        thr      a token halts once the gate's stop probability exceeds this; a float or (B, T).
        explore  (B, T) bool: positions that ignore the gate and run every pass (training).
        deep     return per-pass (final states, stop logits, ran) stacked on dim 0, the token
                 table and, with `point`, each position's key for being pointed at, for the loss.
                 With a `coda`, last of all: (every pass's states before the norm (R, B, T, d), the
                 final states (B, T, d)), and `far`'s records hold their states too.
                 The states per pass are of the loop: what a token says goes through the coda (`loss`).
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
        far      with `deep` and a `cap` above `max_loops`: (K, 2), the batch row and position of
                 every token that goes on after the first `max_loops` passes, forced through
                 the chain `thoughts` has for it and no further (`beyond`). The records of those
                 passes then come last in what `deep` returns: (rows, positions, states
                 (S, K, d), stop logits (S, K), ran (S, K)).
        Past the first `max_loops` passes a token goes on only where its own gate says so (a
        stop probability of a half or less) and the pass says a thought (`onward`), whatever
        `thr` and `explore` are: they force or forbid the passes every token can run, not a
        hundred of them.
        count    a (B, T) integer tensor: each real token's passes are added into it, every pass it runs, those past
                 the first `max_loops` too (`beyond`). For a scorer that wants the passes per token without a pass
                 with `deep`, which ends every token at pass `max_loops` (`hops.score`). None: nothing is counted.
        Otherwise returns (logits, {"dM": final overlay, "passes": loop passes spent, "tokens": n});
        with head=False the final states (B, T, d) in the logits' place, and their scoring table as "table".
        With `deep`, head=False: the caller needs no table (`loss` scores with the table's two factors), and None stands in
        its place. Training's `loss` also gives:
        fed      with `thoughts` and `points`: for each pass, the rows (b, t) where the data has a thought or a place for the
                 next pass to read back (the CPU has them: `slm.data.fed`). Those rows alone are read back, the same numbers
                 as reading back every position, which adds nothing elsewhere. An empty list: nothing is read back at all.
        keyed    False: nothing in the batch is pointed at or scored on a place (no `points` rows): no key for being pointed
                 at is made, and None stands in its place.
        once     (B, T) bool: positions that run pass 0 and stop, whatever `thr` and `explore` say. With `Config.fed_once`
                 they are the positions whose next token is given (`fed_next`), worked out here where the caller gives none.
                 In a training batch of tasks the passes after the first are then run for the running tokens alone
                 (`_rows_pass`) where they are at most `alone_fed` of the batch.
        """
        c, (B, T), dev = self.c, idx.shape, idx.device
        C, n, table = c.chunk, idx.shape[1] // c.chunk, self.table() if head or not deep or thoughts is None else None
        D, top = c.max_loops, c.top
        x, cis = self._open(idx, cis)
        reads = fed is None or any(len(f) for f in fed)  # anything read back after a pass (a batch of stories, `fed` empty: nothing)
        place = F.rms_norm(x, x.shape[-1:]) if c.point and (keyed or reads) else None  # what stands at each position, for a pass to point at
        keys = self.spots(place) if c.point and keyed else None
        near, one = None, lambda t: t.flatten(0, 1)  # every chunk a batch entry of its own
        if sets is not None and not overlay:
            sets = None
        active, real = torch.ones(B, T, dtype=torch.bool, device=dev), idx != PAD
        if once is None and c.fed_once:
            once = fed_next(idx)
        cut, passes, records = stop_cut(thr, dev), 0, []
        xs = [] if deep and c.coda else None  # with a coda, every pass's states before the norm: what the coda reads (`loss`, `coda_passes`)
        feeds = self.feeds() if c.feed and reads else None
        # With `fed`, what a pass reads back is added at the rows that have something; the weights that make it (`fed`, `aimed`)
        # get their gradient there. Read back everywhere, they got a gradient (of zero, where nothing was read back) as soon as
        # one pass after the first ran: that pass reads the states the reading back added to. A zero added to the later passes'
        # vectors keeps that (AdamW decays a weight whose gradient is zero and skips one that has none).
        tie = 0 * sum(p.sum() for p in (self.fed, *((self.aimed,) if c.point else ()))) if c.feed and fed is not None else 0
        fold = lambda t: t.unflatten(1, (n, C))  # (B, T, .) -> (B, chunks, C, .)
        think = self.quick if deep and self.quick else self.think  # compiled for training's shapes only: scoring stays as written
        if think is self.quick and self.quick_sets is not None and not torch.is_grad_enabled():  # (`graphs`: none recorded for scoring)
            think = self.quick_sets
        thin_pass = self.quick_thin if deep and self.quick_thin else self.thin_pass  # (`thin_fed`)
        fed_into = self.quick_fed if deep and self.quick_fed else self.fed_into  # (training: `fed`)
        has = lambda t, r: None if t is None else t[:, r] if r < t.shape[1] else t.new_full(t[:, 0].shape, -1)  # what the data gives pass r
        rows = None  # the tokens that go on after the first D passes, (K, 2): they are run by themselves (`beyond`)
        dense = kept = None  # `split`: the rows that explore whole, and their sets
        going = None  # (`thin_once`) the tokens that ran pass 1, (b, t): the later passes' thin rows, with no look at the card
        for r in range(top):
            few = None  # the real tokens still running, (b, t), where the pass is run for them alone
            thin = None  # (`thin_fed`) the tokens still running, (b, t), where only they work out the memory's key code
            parted = False  # the pass is run in two parts (`_split_pass`)
            if r and r < D and deep and not rest and self.split and explore is not None:  # a training batch of tasks
                if dense is None:
                    whole = (explore | ~real).all(1)
                    dense = whole.nonzero()[:, 0]
                    kept = sets.only(dense, B) if isinstance(sets, Loaded) else None
                b, t = (active & ~whole[:, None]).nonzero(as_tuple=True)  # the running tokens of the other rows (padding too: a pass over everything runs it)
                if len(dense) < B and len(b) <= max(64, B * T * self.alone):
                    parted, few = True, (b, t) if len(b) else None
            if r and (rest or not deep):  # where the pass looks at the card anyway (scoring, a batch of stories)
                b, t = (active & real).nonzero(as_tuple=True)  # padding is never read by a token before it, and its gate is never trained
                if not len(b):  # every token has stopped, and the passes left would change nothing
                    if rest and deep:
                        records += [(h, stop, torch.zeros_like(active))] * (D - r)
                        if xs is not None:
                            xs += [x] * (D - r)
                    break  # (until 19 November scoring looked at padding too, which could keep a pass running)
                if r < D and len(b) <= max(64, B * T * self.alone):
                    few = (b, t)
            elif r and r < D and deep and once is not None and not parted and (self.alone_fed or self.thin_fed) and not torch.compiler.is_compiling():
                # A training batch of tasks with the fed positions held to pass 0 (`Config.fed_once`): only the tokens the model
                # produces run on, a sixth of a batch where all of them explore (the first stage's curriculum).
                if going is not None:  # the tokens that ran pass 1, kept (`thin_once`): those that stopped since are held as they are
                    thin = going
                else:
                    b, t = active.nonzero(as_tuple=True)  # (padding is fed: it stopped with the prompt)
                    if len(b) and len(b) <= max(64, B * T * self.alone_fed):  # (none running, which p_think's draw makes rare: the pass over everything, as before)
                        few = (b, t)
                    elif len(b) and self.thin_fed and c.expand:
                        thin = (b, t)
                        going = thin if self.thin_once else None
            if r >= D:
                rows = far if deep else (active & real).nonzero()
                if deep or len(rows) <= max(64, B * T // 32):
                    break
                rows = None  # a gate that has not learned to stop: so many go on that a pass over everything costs less
            on = active[..., None]
            lift = self.passes[min(r, D - 1)] + tie if r else self.passes[0]
            if parted:  # the rows that explore whole, then the others' running tokens alone
                x, h, stop = self._split_pass(x, h, stop, dense, few, lift, cis, active, seen, sets, kept, load_at, near, shared,
                                              think if self.quick_sets is None else self.quick_sets)  # (`graphs`: rows that change)
            elif few is not None:  # the pass for the running tokens alone (`_rows_pass`)
                x, h, stop = self._rows_pass(x, h, stop, few, lift, cis, seen, sets, load_at, near, shared)
            else:
                if thin is not None:  # the blocks over everything, the key code of the running tokens alone (`thin_fed`)
                    y, h, q, z = thin_pass(x, lift, cis, on, *thin)
                else:
                    y, h, q, z = think(x, lift, on, cis)
                if r == 0:  # the overlay as each chunk sees it: everything written by the chunks before
                    kq, kz = fold(_shift(q)), self.mem.each(z, lambda t: fold(_shift(t)))  # write keys: the token before
                    v, g = map(fold, self.mem.record(h, real))
                    if spent is not None:
                        spent.append(g.sum())
                    dM, seen = q.new_zeros(B, c.expand or c.dk, c.dv), []
                    plan = self.mem.plan(kq, kz, v, g) if overlay and c.expand else None
                    write = self.quick_write if deep and self.quick_write is not None else self.mem.write  # (training: compiled)
                    for s in range(n):
                        seen.append(dM)
                        if sets is not None:  # sets loaded during this chunk join the overlay before it is consolidated
                            dM = sets.add_to(dM, s) if isinstance(sets, Loaded) else dM + torch.einsum("bs,bskv->bkv", (load_at // C == s).to(sets.dtype), sets)
                        if plan:
                            dM = write(dM, *plan[s])
                        elif overlay:
                            dM = self.mem.consolidate(dM, kq[:, s], kz[:, s], v[:, s], g[:, s])
                    seen = torch.stack(seen, 1)
                    shared = self.mem.shared(seen)  # (`one_back`: every read of these overlays, one backward)
                    if c.near and overlay:  # ... and, inside the chunk, what its tokens so far would write (`Overlay.inside`)
                        back = self.mem.recall(kz, seen, shared)
                        if sets is not None:
                            back = back + (sets.loaded(self.mem, kz, n) if isinstance(sets, Loaded) else self._loaded(kz, sets, load_at, n))
                        near = (*self.mem.inside(one(kq), self.mem.each(kz, one), one(v), one(g), one(back)), self.mem.each(kz, one))  # ... and the writes' codes, for `beyond`
                z = self.mem.each(z, fold)
                parts = [self.mem.recall(z, seen, shared)]  # what the overlay as each chunk sees it returns, ...
                if sets is not None:  # ... the sets loaded in the chunk so far, ...
                    parts.append(sets.loaded(self.mem, z, n) if isinstance(sets, Loaded) else self._loaded(z, sets, load_at, n))
                if near is not None:  # ... and the chunk's own writes so far: through `o` once
                    parts.append(self.mem.nearby(self.mem.each(z, one), *near[:3]).unflatten(0, (B, n)))
                got = self.mem.out(fold(q), parts)
                if r and c.mem_gate:  # (E2) a pass after the first: the read counts where the token's gate opens
                    got = got * self._read_gate(y, on).unflatten(1, (n, C))
                x = torch.where(on, y + got.flatten(1, 2), x)
                h = self.norm(x)
                stop = self.halt(h).squeeze(-1)
            if deep:
                records.append((h, stop, active))
                if xs is not None:
                    xs.append(x)
            passes = passes + (active & real).sum()
            if count is not None:
                count += active & real
            own = r >= D - 1 and top > D  # going on past the first D passes: the gate's own word, and a thought said (`onward`)
            if own and deep:  # training: the tokens the data has a longer chain for go on, and no others
                active = torch.zeros_like(active)
                if far is not None:
                    active[far[:, 0], far[:, 1]] = True
            elif own:
                active = active & self.onward(h, stop, cut, None if thoughts is None else has(thoughts, r).transpose(1, 2))
            else:
                halt = stop > cut
                if explore is not None:
                    halt = halt & ~explore
                active = active & ~halt
            if not r and once is not None:  # the fed positions stop after pass 0 (`Config.fed_once`)
                active = active & ~once
            if c.feed and r < top - 1 and not (own and deep and far is None) and fed is not None:  # training: the rows the data reads back
                if r < len(fed) and len(fed[r]):
                    b, t = fed[r].unbind(1)
                    x = fed_into(x, h, b, t, active, thoughts[b, r, :, t], None if points is None or not c.point else points[b, r, :, t], place, feeds)
            elif c.feed and r < top - 1 and not (own and deep and far is None):
                back = self.reread(h, table, active, None if thoughts is None else has(thoughts, r).transpose(1, 2), said, feeds)
                if c.point:
                    back = back + self.repoint(h, place, keys, active, has(points, r), aimed)
                x = x + back
        late = None
        if rows is not None and len(rows):
            x, more, late = self.beyond(x, rows, r, cis, seen, sets, load_at, cut, table, feeds, place, keys, thoughts, points, said, aimed, deep, near, shared,
                                        count)
            passes = passes + more
        if deep:  # with a coda, last: every pass's states before the norm and the final states
            return ([torch.stack(part) for part in zip(*records)] + [table] + [keys] * bool(c.point) + [late] * (far is not None)
                    + ([(torch.stack(xs), x)] if c.coda else []))
        for kept in (said, aimed):  # passes skipped because every token had stopped said nothing
            if kept:
                kept += [kept[-1].new_full(kept[-1].shape, -1)] * (D - 1 - len(kept))
        if c.coda:  # what the head reads: every token's final state through the blocks after the loop
            x = self._coda(x, cis)
        if not head:  # the final states and the table that scores them: a caller that wants a few positions scores those (`evaluate.spoken`)
            return self.norm(x), {"dM": dM, "passes": passes, "tokens": real.sum(), "table": table}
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

    def _loaded_rows(self, z, sets, load_at, b, t):
        """`_loaded` for single tokens: codes (K, .) of the tokens at (b, t) -> (K, dv)."""
        C, S, K = self.c.chunk, load_at.shape[1], len(b)
        at = load_at[b]  # (K, S)
        live = (at >= 0) & (at // C == (t // C)[:, None]) & ((t % C)[:, None] >= at % C)
        if isinstance(z, tuple):  # each set a table of its own, laid end to end (`Overlay.recall`)
            (idx, val), (keys, dv) = z, sets.shape[-2:]
            first = (b[:, None] * S + torch.arange(S, device=b.device)) * keys
            got = F.embedding_bag((idx[:, None] + first[..., None]).flatten(0, 1), sets.reshape(-1, dv),
                                  per_sample_weights=val[:, None].expand(-1, S, -1).flatten(0, 1).to(sets.dtype), mode="sum").view(K, S, dv)
        else:
            got = torch.einsum("kd,ksdv->ksv", z.to(sets.dtype), sets[b])
        return (got * live[..., None]).sum(1)

    def _aim_rows(self, h, place, keys, b, t, on, given=None):
        """`repoint` for single tokens: h (K, d), the states of the tokens at (b, t); given (K, 2).
        -> what the next pass reads back (K, d), and the places (K, 2), -1 for none."""
        c = self.c
        if given is None:
            gate = self.says(h)
            has = (gate[:, 0] > 0) & (gate[:, -1] > 0) & on
            given = torch.full((len(b), 2), -1, device=h.device)
            if has.any():
                i = has.nonzero()[:, 0]
                score, base = self.aims(h[i], keys, b[i], t[i])
                if c.nowhere:
                    keep = score[:, 0].max(-1).values.float() > self.nulls(h[i])[:, 0].float()
                    i, score, base = i[keep], score[keep], base[keep]
                first, w = score[:, 0].argmax(-1), torch.arange(score.shape[-1], device=h.device)
                last = score[:, 1].masked_fill((w < first[:, None]) | (w >= first[:, None] + SPAN), float("-inf")).argmax(-1)
                given[i, 0], given[i, 1] = base + first, base + last
        has = (given[:, 0] >= 0) & on
        at = given.clamp(min=0)
        got = place[b, at[:, 0]] * self.aimed[0] + place[b, at[:, 1]] * self.aimed[1]
        return (got * has[:, None]).to(h.dtype), torch.where(has[:, None], given, -1)

    def _windows(self, x, lift, cis, b, t):
        """For tokens (b, t) (K,) that a pass runs by themselves (`beyond`, `_rows_pass`): their attention windows, the chunk
        before and their own, as the pass shows them before the running tokens' own keys are laid over them: the states x plus
        the pass's vector `lift`, through each block's keys|values (`Block.kv`), worked out once for each position that some
        window holds. -> the windows (a block each, (K, 2C, g, 2 * hd)), the places each token attends to (K, 1, 1, 2C), and
        the pairs (wi, wj, ww): token wj stands in the window of token wi, at place ww.
        Until 19 November `beyond` worked out the queries and keys of every position of the batch to keep these (a review's
        T3, part 1: 4-25% of the positions are in a window)."""
        C, T, dev = self.c.chunk, x.shape[1], x.device
        base = (t // C - 1).clamp(min=0) * C
        at = base[:, None] + torch.arange(2 * C, device=dev)  # (K, 2C): the positions of each token's window
        sees = (at <= t[:, None])[:, None, None]              # ... those it attends to
        spots, back = torch.unique((b[:, None] * T + at.clamp(max=T - 1)).flatten(), return_inverse=True)
        shown = (x.flatten(0, 1).index_select(0, spots) + lift)[None]
        wins = [blk.kv(shown, cis.index_select(0, spots % T))[0].transpose(0, 1)[back].unflatten(0, (len(b), 2 * C)) for blk in self.loop]
        wi, wj = ((b[:, None] == b) & (t >= base[:, None]) & (t <= t[:, None])).nonzero(as_tuple=True)
        return wins, sees, wi, wj, t[wj] - base[wi]

    def _rows_ready(self, b, t, n, sets, near):
        """What the memory reads of tokens (b, t) need, for every pass they run: the overlay of each (its chunk's, in `seen`
        laid end to end), the sets each reads (`Loaded.pairs`), and the read inside its chunk sliced for them (`near`)."""
        own = b * n + torch.div(t, self.c.chunk, rounding_mode="floor")
        pairs = sets.pairs(b, t) if isinstance(sets, Loaded) else None
        cut = None if near is None else (near[1][own, t % self.c.chunk], near[2].index_select(0, own), *(part.index_select(0, own) for part in near[3]))
        return own, pairs, cut

    def _rows_blocks(self, xk, lift, ck, wins, sees, wi, wj, ww, on=None):
        """A pass's blocks for tokens run by themselves: states xk (K, d), rotary phases ck (K, ...), their windows
        (`_windows`), each token's keys laid over its place in the windows it stands in; on (K,): those still running
        (None: all). -> the states after the blocks."""
        y, shared = xk + lift, self.loop[0].g != self.loop[0].h
        for blk, win in zip(self.loop, wins):
            q, new = blk.keys(y[None], ck)  # the K tokens as one row: (1, h, K, hd) and (1, g, K, 2 * hd)
            k, v = win.index_put((wi, ww), new[0].transpose(0, 1)[wj].to(win.dtype)).transpose(1, 2).chunk(2, -1)
            att = F.scaled_dot_product_attention(q[0].transpose(0, 1)[:, :, None], k, v, attn_mask=sees, enable_gqa=shared)
            out = blk.finish(y[:, None], att)[:, 0]
            y = out if on is None else torch.where(on[:, None], out, y)
        return y

    def _rows_mem(self, y, b, t, own, laid, sets, load_at, pairs, cut, shared=None):
        """What tokens run by themselves read from the memory after a pass's blocks: their overlays (`pick`), the sets loaded
        in their chunk, and their chunk's own writes (`nearby_rows_scatter`). -> (K, d)."""
        _, q, z = self.mem.query(y[None])
        z = self.mem.each(z, lambda part: part[0])
        parts = [self.mem.picked(z, laid, own, shared)]
        if isinstance(sets, Loaded):
            if pairs is not None:
                parts.append(sets.loaded_pairs(z, pairs, len(b)))
        elif sets is not None:
            parts.append(self._loaded_rows(z, sets, load_at, b, t))
        if cut is not None:
            parts.append(nearby_rows_scatter(self.mem, z, cut))
        return self.mem.out(q[0], parts)  # through `o` once

    def _rows_step(self, xk, lift, ck, wins, sees, wi, wj, ww, laid, own, compact, pk, pl, cut, on=None, gated=False):
        """`_rows_blocks` and `_rows_mem` for training's sets (`Loaded`: compact (L, keys, dv), pairs pk, pl) or none, in
        tensors alone, so that it can be compiled (`compile_conv(rows=True)`: `quick_rows`, one graph for any number of
        tokens). -> the states after the pass, (K, d) (those not `on` as they were). gated: with `Config.mem_gate`, in
        training, the read counts where the token's gate opens (`_read_gate`); -> the states and the gate's numbers for the
        loss (build/es1/es2, 20 November: until then the compiled step was not used with the gate)."""
        y = self._rows_blocks(xk, lift, ck, wins, sees, wi, wj, ww, on)
        _, q, z = self.mem.query(y[None])
        z = self.mem.each(z, lambda part: part[0])
        parts = [self.mem.picked(z, laid, own)]
        if pk is not None:
            (idx, val), (keys, dv) = z, compact.shape[-2:]
            got = F.embedding_bag(idx[pk] + pl[:, None] * keys, compact.reshape(-1, dv), per_sample_weights=val[pk].to(compact.dtype), mode="sum")
            parts.append(got.new_zeros(len(xk), dv).index_add(0, pk, got))
        if cut is not None:
            parts.append(nearby_rows_scatter(self.mem, z, cut))
        got, counts = self.mem.out(q[0], parts), None
        if gated:
            gate, counts = self._read_gate_parts(y, None if on is None else on[:, None])
            got = got * gate
        new = y + got
        new = new if on is None else torch.where(on[:, None], new, xk)
        return (new, counts) if gated else new

    quick_rows = None  # set by `compile_conv(rows=True)`: `_rows_step`, compiled
    quick_write = None  # set by `compile_conv()`: `Overlay.write_gathered`, compiled: pass 0's write of a chunk, in training

    def _rows_go(self, xk, lift, ck, wins, sees, wi, wj, ww, b, t, own, laid, sets, load_at, pairs, inner, shared, on=None):
        """A pass of tokens run by themselves: compiled (`quick_rows`) where it can be (training: its sets, no `shared`), else
        as written; scoring runs it as written, as evaluate.py does (until 20 November the compiled step ran in a run's own
        evaluations too: the same numbers to rounding). -> (K, d)."""
        if self.quick_rows is not None and shared is None and (sets is None or isinstance(sets, Loaded)) and isinstance(laid, torch.Tensor) \
                and torch.is_grad_enabled():
            pk, pl = pairs if pairs is not None else (None, None)
            if self.c.mem_gate:  # (E2's gate: in training, inside the compiled step)
                new, counts = self.quick_rows(xk, lift, ck, wins, sees, wi, wj, ww, laid, own, None if pk is None else sets.compact, pk, pl, inner, on, True)
                if self._reads is not None:
                    self._reads.append(counts)
                return new
            return self.quick_rows(xk, lift, ck, wins, sees, wi, wj, ww, laid, own, None if pk is None else sets.compact, pk, pl, inner, on)
        y = self._rows_blocks(xk, lift, ck, wins, sees, wi, wj, ww, on)
        if not self.c.mem_gate:
            new = y + self._rows_mem(y, b, t, own, laid, sets, load_at, pairs, inner, shared)
        elif torch.is_grad_enabled():  # (E2) training: every read is made, and counts where the gate opens (its gradient needs them)
            new = y + self._rows_mem(y, b, t, own, laid, sets, load_at, pairs, inner, shared) * self._read_gate(y, None if on is None else on[:, None])
        else:  # (E2) the reads of the tokens whose gate opens, and no other
            k = ((self._read_gate(y)[:, 0] > 0) & (True if on is None else on)).nonzero()[:, 0]
            new = y
            if len(k):
                part = None if pairs is None else sets.pairs(b[k], t[k])
                cut = None if inner is None else tuple(p.index_select(0, k) for p in inner)
                yk = y.index_select(0, k)
                new = y.index_copy(0, k, yk + self._rows_mem(yk, b[k], t[k], own[k], laid, sets, load_at, part, cut, shared))
        return new if on is None else torch.where(on[:, None], new, xk)

    alone = 1 / 32  # a pass after the first is run for its running tokens alone where they are at most this share of the batch (0: never)
    alone_fed = 1 / 32  # the same in a training batch of tasks with `Config.fed_once` (train.py --alone-fed; 0: never there)
    # Above it (code-e1b, 20 November): with `fed_once` a fifth of a task batch runs the passes after the first, and run alone
    # each running token kept its own copy of its window's keys|values (`_windows`: 256 positions a token, 4.5 GB over the
    # passes on the card at a fifth). There the pass runs its blocks over everything, as the dense pass does, and only the
    # running tokens work out the memory's key code (`_thin_query`: the 168 x 4096 expansion and its top units, about half
    # of a later pass's arithmetic); the reads are made as in the dense pass, from codes that are empty at the stopped
    # tokens (train.py --thin-fed / --no-thin-fed). The same numbers either way.
    thin_fed = True
    # With `thin_fed`, the running tokens are looked up once, at pass 1, and kept for the passes after it (build/es1/es2, 20 November):
    # until then each of passes 1-7 asked the card which tokens still ran (`nonzero`, a wait for the card each). A token that
    # stops at a later pass stays in the rows, held as it is (`blocks_rows`' `on`, and the pass's `where`, as a pass over
    # everything holds it): the same numbers to rounding (train.py --no-thin-once: a look each pass, as before).
    thin_once = True

    def _thin_query(self, y, b, t):
        """`Overlay.query` of the states y (B, T, d) with the key code worked out for the tokens (b, t) alone; the others get
        an empty code (unit 0 at weight 0), which every read turns into 0. -> h, q, (unit indices, unit weights)."""
        h = self.mem.norm(y.to(self.mem.q.weight.dtype))
        q = F.normalize(self.mem.q(h), dim=-1)
        idx, val = self.mem.code(q[b, t])
        shape = (*q.shape[:2], idx.shape[-1])
        return h, q, (idx.new_zeros(shape).index_put((b, t), idx), val.new_zeros(shape).index_put((b, t), val))

    def blocks(self, x, lift, on, cis):
        """`think` without the memory's query (`thin_fed`): a pass's two blocks. -> the states after them."""
        y = x + lift
        for blk in self.loop:
            y = torch.where(on, blk(y, cis, self.c.chunk), y)
        return y

    thin_mlp = False  # with `thin_fed`: the MLPs too run for the running tokens alone (`blocks_rows`; train.py --thin-mlp); the same numbers

    def blocks_rows(self, x, lift, cis, b, t, on=None):
        """`blocks` for the running tokens (b, t) (K,): every position's attention (its keys are needed), the MLPs for these
        alone; the others stay as they were, as `blocks` leaves them. on (B, T, 1): the tokens still running, where (b, t)
        holds some that have stopped (`thin_once`): those stay as they were too. -> the states after the blocks."""
        y = x + lift
        keep = None if on is None else on[b, t]
        for blk in self.loop:
            new = blk.mlp(blk(y, cis, self.c.chunk, mlp=False)[b, t])
            y = y.index_put((b, t), new if keep is None else torch.where(keep, new, y[b, t]))
        return y

    def thin_pass(self, x, lift, cis, on, b, t):
        """A pass after the first with `thin_fed`: its blocks (`blocks_rows` with `thin_mlp`, else `blocks`) and the memory's
        query of the running tokens (`_thin_query`) in one function, compiled as one graph (`compile_conv`: `quick_thin`).
        Until 20 November the query ran as written, 36 launches a pass on the card and twice that in its backward (build/es1/es2).
        -> the states after the blocks, h, q, (unit indices, unit weights)."""
        y = self.blocks_rows(x, lift, cis, b, t, on) if self.thin_mlp else self.blocks(x, lift, on, cis)
        return (y, *self._thin_query(y, b, t))

    quick_thin = None  # set by `compile_conv()`: `thin_pass`, compiled (open sizes)

    _reads = None  # inside `loss` with `Config.mem_gate`: per pass after the first, (sum of read probabilities, reads, tokens running)

    def _read_gate(self, y, on=None):
        """`Config.mem_gate` (E2): whether a running token reads the memory after a pass's blocks, at a pass after the first.
        y (..., d): the states after the blocks; on (..., 1) or None: the tokens running (for the loss's count). -> (..., 1):
        1 to read, 0 not, from the gate's logit on the memory's norm of y (the h `Overlay.query` makes): open above 0. With
        gradients it is the straight-through estimate (forward 1 or 0 exactly, backward the read probability's gradient),
        and `loss` gets the read probabilities for its cost (train.py --read-cost)."""
        gate, counts = self._read_gate_parts(y, on)
        if counts is not None and self._reads is not None:
            self._reads.append(counts)
        return gate

    def _read_gate_parts(self, y, on=None):
        """`_read_gate` with the loss's numbers returned, not recorded: for a compiled step (`_rows_step`, gated), which keeps
        no list. -> the gate (..., 1), and with gradients (sum of read probabilities, reads, tokens running), else None."""
        g = self.reads(self.mem.norm(y.to(self.mem.q.weight.dtype)))
        shut = (g > 0).to(y.dtype)
        if not torch.is_grad_enabled():
            return shut, None
        p = torch.sigmoid(g)
        w = torch.ones_like(p) if on is None else on.to(p.dtype)
        return shut + (p - p.detach()).to(y.dtype), torch.stack(((p * w).sum(), (shut.to(p.dtype) * w).sum(), w.sum()))

    def _rows_pass(self, x, h, stop, few, lift, cis, seen, sets, load_at, near, shared=None):
        """One of the first `max_loops` passes, after the first, for the real tokens that still run (`few`, (b, t)) alone, where
        a pass looks at the card anyway (scoring, a batch of stories): the same arithmetic as the pass over everything for
        those tokens (each attends over its window as the others show it: their states plus the pass vector), and the
        others are left as they are, as that pass leaves them. h, stop: the last pass's states and stop logits, which hold
        for every token that does not run. -> x, h, stop after the pass.

        Why. A pass over a conversation costs the same whether one token is still thinking or all of them: after the first
        pass a batch of stories had 0.1% of its tokens running (70-110 of 24,576 on a trained model), and ran seven more
        passes over all of them; scoring the same. (19 November, build/es1: a review's T1. Padding still running is left
        alone: nothing reads it.)"""
        (b, t), n = few, seen.shape[1]
        wins, sees, wi, wj, ww = self._windows(x, lift, cis, b, t)
        own, pairs, inner = self._rows_ready(b, t, n, sets, near)
        new = self._rows_go(x[b, t], lift, cis[t], wins, sees, wi, wj, ww, b, t, own, seen.flatten(0, 1), sets, load_at, pairs, inner, shared).to(x.dtype)
        hk = self.norm(new)
        return x.index_put((b, t), new), h.index_put((b, t), hk), stop.index_put((b, t), self.halt(hk).squeeze(-1))

    split = False  # training (train.py --split-rows): a pass after the first is run for the rows that explore whole and, apart, for the other rows' running tokens

    def _split_pass(self, x, h, stop, dense, few, lift, cis, active, seen, sets, kept, load_at, near, shared, think):
        """One of the first `max_loops` passes, after the first, in a training batch whose rows are of two kinds (`split`):
        the rows that explore whole (`dense`, (Bd,), p_seq's draw) run every token, as a pass over everything does, and of
        the others only the real tokens still running (`few`, (b, t)) run, by themselves (`_rows_pass`). The rows are apart
        in everything a pass does (attention, the overlays, the sets, the read inside a chunk), so this is the pass over
        everything, as it leaves each row. -> x, h, stop after the pass. kept: the sets of the dense rows (`Loaded.only`).

        Why. From the second stage on (p_seq 0.5) half the rows of a task batch explore and run all eight passes; in the
        others a quarter of the tokens run a second pass and 4% the eighth (a review's T1, 19 November, build/es1)."""
        c, (B, T, d) = self.c, x.shape
        C, n = c.chunk, T // c.chunk
        if len(dense):
            xd = x.index_select(0, dense)
            on = active.index_select(0, dense)[..., None]
            y, _, q, z = think(xd, lift, on, cis)
            fold = lambda t: t.unflatten(1, (n, C))
            (idx, val), keys, dv = self.mem.each(z, fold), seen.shape[-2], seen.shape[-1]
            chunks = (dense[:, None] * n + torch.arange(n, device=x.device)).flatten()  # the chunks of these rows among all
            parts = [self.mem.bag((idx + chunks.view(-1, n, 1, 1) * keys).flatten(0, -2), seen.reshape(-1, dv), val.flatten(0, -2), shared).view(*val.shape[:-1], dv)]
            if kept is not None:
                parts.append(kept.loaded(self.mem, (idx, val), n))
            if near is not None:
                one = lambda t: t.flatten(0, 1)
                parts.append(self.mem.nearby((one(idx), one(val)), near[0], near[1].index_select(0, chunks), near[2].index_select(0, chunks), chunks).unflatten(0, (len(dense), n)))
            got = self.mem.out(fold(q), parts).flatten(1, 2)
            xd = torch.where(on, y + (got * self._read_gate(y, on) if c.mem_gate else got), xd)  # (E2: where the gate opens)
            hd = self.norm(xd)
            x, h, stop = x.index_copy(0, dense, xd), h.index_copy(0, dense, hd), stop.index_copy(0, dense, self.halt(hd).squeeze(-1))
        if few is not None:
            x, h, stop = self._rows_pass(x, h, stop, few, lift, cis, seen, sets, load_at, near, shared)
        return x, h, stop

    def beyond(self, x, rows, start, cis, seen, sets, load_at, cut, table, feeds, place, keys, thoughts=None, points=None, said=None, aimed=None, forced=False,
               near=None, shared=None, count=None):
        """The passes after the first `max_loops`, for the few tokens that take them.

        Why apart. A pass over a conversation costs the same whether one token is still
        thinking or all of them, and training keeps every pass's states for the way back:
        eight passes are what a batch has room for. A chain of thought of twenty steps is one
        token's twenty passes, so past the first `max_loops` a pass is run for those tokens
        alone, and the cap can be a hundred: a backstop, not a cost.

        It is the same arithmetic as a pass over everything (tests/test_core.py holds the two
        against each other). A token attends over its window, the chunk before and its own up
        to itself. What the stopped tokens there show a pass is their state plus the pass
        vector, and from here on every pass has the same one (the last), so their keys and
        values are worked out once (`wins`); only where a token that is still running stands
        in a window, its own or another's, are they replaced, pass by pass.

        x (B, T, d): the states after the passes before `start`, the first of these.
        rows (K, 2): batch row and position of the tokens still running.
        forced: training. A token runs while `thoughts` has a step for the pass before, so a
        chain of L steps ends with pass L, which says the answer; the gate is not asked.
        Otherwise a token goes on while its gate says so and its passes say thoughts
        (`onward`), and `cap` ends it.
        count: (B, T) integers, as `forward`'s: each pass a token runs here is added at its place.
        -> x with those tokens' last states, the passes they ran, and (rows, positions, states
        after each pass (S, K, d), stop logits (S, K), which ran (S, K))."""
        c, (B, T, d), dev = self.c, x.shape, x.device
        C, D, top = c.chunk, c.max_loops, c.top
        (b, t), K, lift = rows.unbind(1), len(rows), self.passes[D - 1]
        wins, sees, wi, wj, ww = self._windows(x, lift, cis, b, t)  # every pass from here on has the same vector: worked out once
        xk, on, ck = x[b, t], torch.ones(K, dtype=torch.bool, device=dev), cis[t]
        own, pairs, inner = self._rows_ready(b, t, seen.shape[1], sets, near)  # each token's overlay (the one its chunk sees), sets and writes
        laid = seen.flatten(0, 1)
        cut = cut if cut.ndim == 0 else cut[b, t]
        has = lambda g, r: None if g is None else g[b, r, :, t] if r < g.shape[1] else g.new_full((K, g.shape[2]), -1)  # (K, slots) or (K, 2)
        recs, more, heard, shown = [], 0, [], []
        last = thoughts.shape[1] if forced else top - 1  # the last pass there can be
        after = self.quick_after if forced and said is None and aimed is None else None  # training: a pass's end compiled
        for r in range(start, last + 1):
            xk = self._rows_go(xk, lift, ck, wins, sees, wi, wj, ww, b, t, own, laid, sets, load_at, pairs, inner, shared, on)
            if after is not None:  # (`_rows_after`: the same numbers to rounding)
                fd = (feeds or self.feeds()) if c.feed and r < top - 1 else None
                h, stop, went, xn = after(xk, on, has(thoughts, r), has(points, r) if c.point and fd is not None else None, place, b, fd)
                recs.append((h, stop, on) + ((xk,) if forced and c.coda else ()))  # (with a coda, the states before the norm: `loss`)
                more = more + on.sum()
                if count is not None:
                    count.index_put_((b, t), on.to(count.dtype), accumulate=True)
                on, xk = went, xn
                continue
            h = self.norm(xk)
            stop = self.halt(h).squeeze(-1)
            recs.append((h, stop, on) + ((xk,) if forced and c.coda else ()))  # (with a coda, the states before the norm: `loss`)
            more = more + on.sum()
            if count is not None:
                count.index_put_((b, t), on.to(count.dtype), accumulate=True)
            on = on &((has(thoughts, r)[:, 0] >= 0) if forced else self.onward(h, stop, cut, has(thoughts, r)))
            if c.feed and r < top - 1:
                given = has(thoughts, r)
                back = self.reread(h[None], table, on[None], None if given is None else given[None], heard, feeds)[0]
                if c.point:
                    got, where = self._aim_rows(h, place, keys, b, t, on, has(points, r))
                    back = back + got
                    shown.append(where)
                xk = xk + back
            if not forced and not on.any():
                break
        for kept, mine in ((said, heard), (aimed, shown)):  # as the passes before give them: a tensor a pass, over every position
            if kept:
                kept += [kept[-1].new_full(kept[-1].shape, -1).index_put((b, t), m.reshape(K, -1)) for m in mine]
        return x.index_put((b, t), xk.to(x.dtype)), more, (b, t, *(torch.stack(part) for part in zip(*recs)))

    def _rows_after(self, xk, on, given, aim, place, b, feeds):
        """The end of a forced pass of tokens run by themselves (`beyond` in training), in tensors alone, so that it is
        compiled as one graph (`compile_conv`: `quick_after`, open sizes): the gate's logit, which tokens go on (those the data
        has a further step for) and what the next pass reads back of the data's thought and place, as `reread` and
        `_aim_rows` work it out from given ones. Run as written it was about 30 launches a pass, its backward twice that,
        for up to 16 passes of a first-stage task batch (build/es1/es2, 20 November). xk (K, d) the states after the pass;
        on (K,); given (K, slots), aim (K, 2) or None: the data's for this pass; feeds: `feeds()`, or None where nothing is
        read back after this pass. -> h, stop logits (K,), on after the pass, xk with what is read back added."""
        h = self.norm(xk)
        stop = self.halt(h).squeeze(-1)
        on = on & (given[:, 0] >= 0)
        if feeds is not None:
            has = (given >= 0) & on[:, None]
            back = sum(F.embedding(given[:, k].clamp(min=0), feeds[k]) * has[:, k, None] for k in range(self.c.slots)).to(h.dtype)
            if aim is not None:
                at = aim.clamp(min=0)
                got = place[b, at[:, 0]] * self.aimed[0] + place[b, at[:, 1]] * self.aimed[1]
                back = back + (got * ((aim[:, 0] >= 0) & on)[:, None]).to(h.dtype)
            xk = xk + back
        return h, stop, on, xk

    quick_after = None  # set by `compile_conv()`: `_rows_after`, compiled (open sizes)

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
    quick_sets = None  # set by `compile_conv(graphs=True)`: `think` compiled without CUDA graphs, for the shapes that change
    quick = None  # set by `compile_conv()`: `think`, compiled

    def compile_conv(self, workers=1, whole=False, rows=False, dynamic=None, prelude=False, graphs=False):
        """Compile what training runs most (`torch.compile`).

        By default one pass's blocks (`think`), a small graph that every pass shares: about 50
        seconds of compiling the first time and 15 after that (PyTorch keeps compiled graphs in
        its cache directory between runs), for about a tenth more tokens a second on an RTX 4080.
        It is compiled twice in a run: for the first batch's shape, and at the second shape once
        more with the sizes that changed left open, a graph every later shape shares (PyTorch's
        automatic dynamic shapes; counted on 19 November, build/es1: two graphs for the four
        lengths of --lens, not four).
        whole: the whole conversation pass (`forward` with `deep`), eight passes and every chunk's
        write unrolled into one graph per batch length: a quarter of the kernel launches and a
        quarter more tokens a second, after about ten minutes of compiling. For very long runs.
        graphs: the pass of training over every token (`quick`) replayed as CUDA graphs (torch.compile's mode
        "reduce-overhead"): the same compiled kernels, forward and backward, each pass launched as one graph, a graph
        recorded for each batch shape. The sets' pass, `_split_pass` and scoring, whose shapes change with every batch, keep
        the same compiled pass without graphs (`quick_sets`). train.py marks each step's start
        (`torch.compiler.cudagraph_mark_step_begin`). A switch, to be timed on the card (build/es1/es3, 20 November).
        The compiler's default is a worker for every core, each a process of its own: on a
        machine with 15 GB of memory that ended with the kernel killing the run."""
        import torch._inductor.config as inductor
        inductor.compile_threads = workers
        SOFT["fn"] = torch.compile(_soft, dynamic=True)  # one graph for any number of rows
        if whole:
            assert not self.c.coda, "the whole pass compiled has not been tried with a coda"
            self.conv = torch.compile(self.forward, fullgraph=True)
        else:  # dynamic: True compiles one graph with open sizes from the start (the default compiles the first shape, then one with open sizes)
            self.quick = torch.compile(self.think, fullgraph=True, dynamic=dynamic, **({"mode": "reduce-overhead"} if graphs else {}))
            self.quick_sets = torch.compile(self.think, fullgraph=True, dynamic=dynamic) if graphs else None  # (`graphs`: the same, without graphs)
            self.quick_thin = torch.compile(self.thin_pass, dynamic=True)  # (compiled at its first call: `thin_fed`; open sizes, for the running tokens)
            self.quick_write = torch.compile(self.mem.write_gathered, dynamic=dynamic)  # pass 0's chunk writes (build/es1/es2)
            self.quick_after = torch.compile(self._rows_after, dynamic=True)  # the end of each of `beyond`'s forced passes (build/es1/es2)
            self.quick_fed = torch.compile(self.fed_into, dynamic=True)  # what each pass reads back at the data's rows (build/es1/es2)
        if prelude and not whole:  # the blocks before the loop, in training (train.py's default from 20 November: --no-compile-prelude)
            self.quick_pre = torch.compile(self._prelude, fullgraph=True, dynamic=dynamic)
        if rows and not whole:  # a pass of the tokens run by themselves in training (`beyond`, `_rows_pass`): one graph for any number of them (train.py's default from 20 November: --no-compile-rows)
            self.quick_rows = torch.compile(self._rows_step, dynamic=True)

    def loss(self, idx, weight, think, sheets=None, load_at=None, p_seq=0.5, p_think=0.25, delta=0.1, halt_weight=0.5, write_cost=0.0,
             thoughts=None, p_chain=0.0, says_weight=0.5, slot_weight=1.0, block=None, sheets_used=None, regret=0.0, rest=False, loads=None,
             points=None, point_rows=None, point_weight=1.0, calm=None, far=None, calm_cost=0.0, fed_rows=None, read_cost=0.0):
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
        only the passes their gate lets them run, and without `calm_cost` the gate learns
        nothing there.
        `calm_cost` (the user, 18 November: "No forcing ... a slight malus on passes for every
        pass, but if they still get the right answer they get most of the credit minus a
        multiple of passes in excess"): the gate learns there after all, from the passes it let
        such a token run and nothing more. After pass r the token went on for n passes and ended
        on its last; what going on bought is its loss at r less its loss there. Going on was
        right if that is more than `delta` and `calm_cost` nats for each of the n passes; if not,
        the gate should have stopped at r. Where a token stopped the gate is told nothing: what
        a pass that was not run would have bought is not seen. So on these positions (story
        text) the gate can learn to stop sooner, or to keep a pass that pays, and never to think
        longer. Before it a few tokens of every batch of stories ran every pass, and a batch
        runs until its last token stops (`rest`). The gate reads these positions' states
        without a gradient into the layers (text teaches the gate where to stop, not the layers
        to be stoppable), and the term is a mean over every pass after which the gate decided
        there: with the gradient, as a mean over the passes after which a token went on, it
        stayed at 1.0 on every batch of stories and the model came out two points worse
        (docs/RESULTS.md, "The stop gate taught on story tokens").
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
        Longer chains (a `cap` above `max_loops`): thoughts and points can have more passes than
        the `max_loops - 1` every token runs before its last. The tokens they belong to are run
        through every pass of their chain, by themselves (`beyond`), and scored as the others
        are. far: (K, 2) their batch rows and positions, at the position that says the chain
        (`slm.data.afar`), read from the batch on the CPU.
        Writing: `write_cost` times the mean write gate, over the conversation and the sheets. The
        overlay has room for only so much, so a write has to earn its place: with a cost, gates
        close on tokens nothing later depends on and stay open on the ones that get asked for.
        fed_rows: (K, 3) on the CPU, batch row, pass and position of every place where the data has a thought or a place for
        the next pass to read back (`slm.data.fed`): only those rows are read back (`forward`'s `fed`). Where the batch has
        none, nothing is read back, pointed at or reshuffled for a later slot (a batch of stories), and the weights that only
        those parts use get a gradient of zero, as they did when those parts ran on nothing (AdamW decays a weight whose
        gradient is zero and skips one that has none). The vectors and tables are made once a step (`_held`).
        read_cost: with `Config.mem_gate` (E2), this times the mean probability with which the running tokens of the passes
        after the first read the memory (`_read_gate`): a read has to earn its place. The statistics then hold "reads", the
        share of those that read.
        """
        self._held = None if self.conv else {}  # (the whole pass compiled keeps to the plain path)
        self._reads = [] if self.c.mem_gate else None
        try:
            loss, stats = self._loss(idx, weight, think, sheets, load_at, p_seq, p_think, delta, halt_weight, write_cost, thoughts, p_chain, says_weight, slot_weight, block,
                                     sheets_used, regret, rest, loads, points, point_rows, point_weight, calm, far, calm_cost, fed_rows)
            if self._reads:  # (E2) `read_cost` times the mean read probability of the running tokens at the passes after the first
                p, opened, n = torch.stack(self._reads).sum(0)
                loss = loss + read_cost * p / n.clamp(min=1)
                stats["reads"] = (opened / n.clamp(min=1)).detach()  # the share of those that read
            return loss, stats
        finally:
            self._held = self._reads = None

    def _loss(self, idx, weight, think, sheets, load_at, p_seq, p_think, delta, halt_weight, write_cost, thoughts, p_chain, says_weight, slot_weight, block,
              sheets_used, regret, rest, loads, points, point_rows, point_weight, calm, far, calm_cost, fed_rows):
        dev, c = idx.device, self.c
        D, opened = c.max_loops, c.top > c.max_loops
        explore = (torch.rand(len(idx), 1, device=dev) < p_seq) | (think & (torch.rand(idx.shape, device=dev) < p_think))
        at = None if thoughts is None else F.pad(thoughts[..., 1:], (0, 1), value=-1)  # the thoughts for the token after position t sit at t + 1
        if p_chain and at is not None:
            explore = explore | ((at[:, 0, 0] >= 0) & (torch.rand(idx.shape, device=dev) < p_chain))
        if calm is not None:
            explore = explore & ~calm
        once = fed_next(idx) if c.fed_once else None  # positions whose next token is given: pass 0 alone, never explored (`Config.fed_once`)
        if once is not None:
            explore = explore & ~once
        spent = []
        sets = None if sheets is None else compact_sets(self, sheets, load_at, spent, sheets_used, loads)  # `loads`: `slm.data.loads`, like `sheets_used`
        given = at if at is not None else torch.full((len(idx), D - 1, c.slots, idx.shape[1]), -1, device=dev)
        aim = None  # where each pass points, at the position that says it, as the thoughts are
        if c.point:
            aim = F.pad(points[..., 1:], (0, 1), value=-1) if points is not None else torch.full((len(idx), D - 1, 2, idx.shape[1]), -1, device=dev)
        assert opened or given.shape[1] == D - 1, "chains of thought longer than the model has passes for: it needs a `cap`"
        if opened and given.shape[1] >= D:  # chains longer than the passes every token runs: their tokens run every pass of their chain
            far = ((given[:, D - 1, 0] >= 0).nonzero() if far is None else far).to(dev)
            explore[far[:, 0], far[:, 1]] = True
        else:
            far = None
        far = far if far is not None and len(far) else None
        mine = []  # the pass's own writes, in a list of their own: a compiled pass is compiled again for every length of list it is handed
        fed, bare = None, False  # the rows each pass reads back (the CPU has them), and whether the batch has none at all
        if fed_rows is not None and not self.conv:
            order = fed_rows[torch.argsort(fed_rows[:, 1], stable=True)]  # by pass, each pass's rows in the batch's order
            fed = list(order[:, ::2].to(dev, non_blocking=True).split(torch.bincount(order[:, 1], minlength=1).tolist()))
            bare = not len(fed_rows)
        keyed = not (c.point and point_rows is not None and not len(point_rows))  # some place is scored: the keys for being pointed at are made
        h, stop, ran, table, *keys = (self.conv if self.conv and far is None else self)(idx, explore=explore, deep=True, sets=sets, load_at=load_at, spent=mine, thoughts=given,
                                                         cis=rope(0, idx.shape[1], c.hd, dev), points=aim, **({"rest": True} if rest and not self.conv else {}),
                                                         **({} if far is None else {"far": far}),
                                                         **({} if self.conv else {"head": not (c.words and c.small_emb), "fed": fed, "keyed": keyed, "once": once}))
        coda = keys.pop() if c.coda else None  # with a coda: every pass's states before the norm and the final states
        idle = []  # weights that only parts not run here use: they get a gradient of zero, as when those parts ran on nothing
        if not keyed:
            idle += [self.spot.weight, self.aim.weight] + [p for name in ("after", "none", "aim_gain", "spot_gain", "aim_scale") if hasattr(self, name)
                                                           for p in ((getattr(self, name).weight,) if name == "after" else (getattr(self, name),))]
        late = keys.pop() if far is not None else None  # the passes after the first `max_loops`, of the tokens in `far`
        spent += mine
        tokens = (idx != PAD).sum() + (0 if sheets is None else (sheets != PAD).sum())
        write = sum(spent) / tokens
        R, (B, T) = len(h), idx.shape
        y, w = F.pad(idx[:, 1:], (0, 1), value=PAD), F.pad(weight[:, 1:], (0, 1))  # position t predicts token t + 1; the last predicts nothing
        real = y != PAD
        used = (ran & (w > 0)) | (explore & real)  # (R, B, T): where the loss looks
        first = lambda g: g[:, :R] if g.shape[1] >= R else F.pad(g, (0, 0, 0, 0, 0, R - g.shape[1]), value=-1)  # what the data has for the R passes
        step = first(given).permute(1, 0, 3, 2)    # (R, B, T, slots): what each pass should say, -1 = the token itself
        steps = (step[..., 0] >= 0) & ran          # (R, B, T): the passes that say a step of a chain
        token = ran.to(w.dtype) * ~steps           # ... and the passes that say the token itself, which share one weight
        coef = torch.where(steps, 1.0, token / token.sum(0).clamp(min=1)) * w / w.sum()  # d tok / d (that pass's loss there)
        tgt = torch.where(step[..., 0] >= 0, step[..., 0], y)
        said = None  # with a coda: what each pass would say through it, normed, (R, B, T, d), where the loss looks
        if coda is not None:
            cis = rope(0, T, c.hd, dev)
            # Pass 0 is run by every token: through the coda over everything. A later pass, for the rows the loss looks at that ran it
            # (`_coda_rows`): with the fed positions held to pass 0 (`Config.fed_once`) the tokens the model produces, in a batch of
            # stories the few that go on. The coda reads the tokens before a token where each one's gate stops (`_coda_held`).
            xs = coda[0]
            kvs = self._coda_finals(self._coda_held(xs, coda[1], stop, ran), cis)
            said = torch.cat((self.norm(self._coda_mixed(xs[0], kvs, cis))[None].to(h.dtype), h[1:]))
            cr, cb, ct = used[1:].nonzero(as_tuple=True)
            if len(cr):
                said = said.index_put((cr + 1, cb, ct), self.norm(self._coda_rows(xs[cr + 1, cb, ct], kvs, cis, cb, ct, cr + 1)).to(said.dtype))
        # A pass that says the token itself is scored through the coda; a pass that says a step of a chain is the loop's own (it is read back by the next
        # pass, and the slots read the loop's state)
        h_tok = h if said is None else torch.where((step[..., 0] < 0)[..., None], said, h)
        N = R * B * T
        later = [] if bare else [((step[..., k] >= 0) & used).flatten() for k in range(1, c.slots)]  # a later slot is scored only where it holds something
        found = torch.cat([used.flatten()] + later).nonzero()[:, 0]  # the one wait: entry k * N + i is slot k of row i
        rows, slot = found % N, found // N
        flat = lambda t: t.flatten().index_select(0, rows)
        hs, ts, cs, ys = h_tok.flatten(0, 2).index_select(0, rows), flat(tgt), flat(coef), flat(y.expand(R, B, T))
        if said is not None and c.slots > 1:  # a later slot reads the loop's state, also where the first slot holds nothing
            hs = torch.where((slot == 0)[:, None], hs, h.flatten(0, 2).index_select(0, rows))
        if c.slots > 1 and not bare:  # a later slot's rows stand last, slot by slot (`found`): those alone are reshuffled, by a gather (a review's C5)
            cut = torch.searchsorted(found, torch.arange(1, c.slots, device=dev) * N).tolist()
            part = list(hs.tensor_split(cut))
            hs = torch.cat([part[0]] + [p.index_select(1, self.order[k]) * self.flip[k] for k, p in enumerate(part[1:], 1)])
        for k in range(1, c.slots):
            ts = torch.where(slot == k, step[..., k].flatten().index_select(0, rows), ts)
            cs = torch.where(slot == k, slot_weight * cs, cs)
        if late is not None:  # the passes after the first R, of the few tokens with longer chains: every one of theirs is scored, with no wait
            lb, lt, lh, lstop, lran, *lx = late  # rows and positions (K,), states (S, K, d), stop logits and which ran (S, K); with a coda the states before the norm
            S, K = lran.shape
            after = lambda g: F.pad(g[lb, R:, :, lt], (0, 0, 0, max(0, S - (g.shape[1] - R))), value=-1)[:, :S].transpose(0, 1)  # the data's for passes R, R + 1, ...
            lstep, lw = after(given), w[lb, lt]  # (S, K, slots); a pass of these counts in full: a step, or the one that says the token
            lcoef = lran * lw / w.sum()
            ltgt = torch.where(lstep[..., 0] >= 0, lstep[..., 0], y[lb, lt])
            lh_tok = lh
            if said is not None:  # every pass these ran, through the coda: for the pass that says the token, and for the halt's targets (below)
                cs_, ck = lran.nonzero(as_tuple=True)
                lsaid = lh.index_put((cs_, ck), self.norm(self._coda_rows(lx[0][cs_, ck], kvs, cis, lb[ck], lt[ck], R + cs_)).to(lh.dtype))
                lh_tok = torch.where((lstep[..., 0] < 0)[..., None], lsaid, lh)
            hs = torch.cat([hs, lh_tok.flatten(0, 1)] + [self.slot(lh.flatten(0, 1), k) for k in range(1, c.slots)])
            ts = torch.cat([ts, ltgt.flatten()] + [lstep[..., k].flatten().clamp(min=0) for k in range(1, c.slots)])
            cs = torch.cat([cs, lcoef.flatten()] + [slot_weight * (lcoef * (lstep[..., k] >= 0)).flatten() for k in range(1, c.slots)])
            ys = torch.cat([ys] + [y[lb, lt].expand(S, K).flatten()] * c.slots)
        two = (self._vectors(), self.word.weight) if c.words and c.small_emb else (table, None)  # the table as its two factors, where it has them
        tok, ce = _Head.apply(hs, *two, ys, ts, cs, HEAD["block"] if block is None else block)
        if said is not None and not bare:  # the halt's targets at the passes of a chain: what the token would be through the coda, had it stopped there
            fix = ((slot == 0) & (flat(step[..., 0]) >= 0)).nonzero()[:, 0]  # (the loss above scores those passes' own states on their steps)
            got = [said.flatten(0, 2).index_select(0, rows.index_select(0, fix))]
            if late is not None:
                lfix = ((lstep[..., 0] >= 0) & lran).flatten().nonzero()[:, 0]
                got.append(lsaid.flatten(0, 1).index_select(0, lfix))
                fix = torch.cat((fix, len(found) + lfix))
            if len(fix):
                with torch.no_grad():
                    yy = ys.index_select(0, fix)
                    ce = ce.index_copy(0, fix, _Head.apply(torch.cat(got), *two, yy, yy, cs.new_zeros(len(fix)), HEAD["block"] if block is None else block)[1])
        lce = ce[len(found):len(found) + S * K].view(S, K) if late is not None else None
        ce = ce.new_zeros(c.slots * N).index_copy_(0, found, ce[:len(found)])[:N].view(R, B, T)  # for the halt targets: the first slot's rows
        if c.point and points is not None and keyed:  # few rows: the passes that point, each scored on the two ends of its stretch
            b, r, t = (point_rows if point_rows is not None else (aim[:, :, 0] != -1).nonzero()).unbind(1)
            hp, cp = h[r.clamp(max=R - 1), b, t], coef[r.clamp(max=R - 1), b, t]
            if late is not None:  # ... those of the later passes among them
                k = torch.full((B, T), -1, device=dev).index_put((lb, lt), torch.arange(K, device=dev))[b, t].clamp(min=0)
                hp = torch.where((r >= R)[:, None], lh[(r - R).clamp(0, S - 1), k], hp)
                cp = torch.where(r >= R, lcoef[(r - R).clamp(0, S - 1), k], cp)
            score, base = self.aims(hp, keys[0], b, t)
            where = aim[b, r, :, t]  # (K, 2); -2: a pass of a chain that points, which should point at nothing here
            if c.nowhere:  # ... and is scored on it: "nowhere" is one more place, after the window's
                score = torch.cat((wide(score), wide(self.nulls(hp))[..., None]), -1)
                goal = torch.where(where == -2, score.shape[-1] - 1, where - base[:, None])
            else:
                goal = torch.where(where == -2, -100, where - base[:, None])  # not scored
            miss = F.cross_entropy(wide(score).flatten(0, 1), goal.flatten(), reduction="none").view(-1, 2).sum(1)
            tok = tok + point_weight * (cp * miss).sum()
        # The stop gate. A token's last pass is what the earlier ones are held against: the last of the R, or of its longer chain.
        end = ce[-1]
        if late is not None:
            lend = lce.gather(0, (lran.sum(0) - 1).clamp(min=0)[None])[0]  # (K,): at the pass that says the token
            end = end.index_put((lb, lt), lend)
        # With a cap above R the last of the R passes has a target as well: stop here (nothing is gained by a pass that is never
        # run), unless a chain goes on. That is what makes the cap a backstop: a token ends there only if its gate fails.
        stop, gain = (wide(stop), ce - end) if opened else (wide(stop[:-1]), ce[:-1] - end)  # what the passes after this one buy, in nats
        target = (gain <= delta).to(stop.dtype)  # 1 = stopping here costs nothing
        if rest:  # nothing explores (a batch of stories): this part is a sum of zeros, and the gate's weights get a gradient of zero from it
            num, den = stop.sum() * 0, stop.new_zeros((), dtype=torch.promote_types(stop.dtype, w.dtype))
        else:
            m = (explore & real).to(stop.dtype).expand(len(stop), -1, -1)
            each = F.binary_cross_entropy_with_logits(stop, target, reduction="none")
            if regret:
                each, m = each * (1 + regret * w * (gain - delta).clamp(0, 4)), m * w
            num, den = (each * m).sum(), m.sum()
        if calm_cost and calm is not None:  # `calm_cost`: the positions that obey the gate teach it from the passes it let them run
            last = ran.sum(0) - 1  # (B, T): the last pass a token ran (the passes a token runs are the first ones)
            left = (last - torch.arange(R, device=dev)[:, None, None])[:len(stop)]  # the passes it ran after pass r
            own = ran[:len(stop)] & (calm & real & (w > 0) & ~steps.any(0))  # every pass after which the gate decided for such a position
            if once is not None:  # (not at a fed position: nothing is decided there, it stops after pass 0)
                own = own & ~once
            went = ((left > 0) & own).to(stop.dtype)  # it went on after pass r, by its own gate
            net = (ce - ce.gather(0, last.clamp(min=0)[None]))[:len(stop)].detach() - calm_cost * left  # what going on bought, less the passes' cost
            quiet = wide(self.halt(h[:len(stop)].detach()).squeeze(-1))  # the gate's logit there, with no gradient into the layers
            each = F.binary_cross_entropy_with_logits(quiet, (net <= delta).to(stop.dtype), reduction="none")
            took = own.to(stop.dtype)  # a pass the token stopped after says nothing and counts 0
            if regret:
                each, went, took = each * (1 + regret * w * (net - delta).clamp(0, 4)), went * w, took * w
            num, den = num + (each * went).sum(), den + took.sum()
        if late is not None:
            gain, m = lce - lend, lran.to(stop.dtype)
            each = F.binary_cross_entropy_with_logits(wide(lstop), (gain <= delta).to(stop.dtype), reduction="none")
            if regret:
                each, m = each * (1 + regret * lw * (gain - delta).clamp(0, 4)), m * lw
            num, den = num + (each * m).sum(), den + m.sum()
        halt = num / den.clamp(min=1e-6 if regret else 1)
        says = tok.new_zeros(())
        if c.feed and at is not None:  # which slots of which passes hold a thought, wherever the loss looks
            n = R if opened else R - 1  # a pass is asked where another can follow it and read the thought back
            want, m = (step[:n] >= 0).to(stop.dtype), used[:n].to(stop.dtype)
            if c.point:
                # With a place for "nowhere" a pass that should point at nothing still POINTS, as far as this gate goes: whether
                # there is a place is the pointer's to say (`nulls`). Left to the gate, which reads the pass's state alone, a listed
                # file was found 51% of the time although the pointer had its place above "nowhere" every time (17 November).
                points_at = lambda a: a != -1 if c.nowhere else a >= 0
                want = torch.cat((want, points_at(first(aim)[:, :n, 0]).transpose(0, 1)[..., None].to(stop.dtype)), -1)
            weigh = lambda each, want: torch.cat((each[..., :1], slot_weight * (each[..., 1:] * want[..., :1])[..., :c.slots - 1],
                                                  point_weight * (each[..., 1:] * want[..., :1])[..., c.slots - 1:]), -1).sum(-1)
            each = F.binary_cross_entropy_with_logits(wide(self.says(h[:n])), want, reduction="none")
            num, den = (weigh(each, want) * m).sum(), m.sum()  # a later slot, and pointing, are asked about only where there is a thought
            if late is not None:
                want = (lstep >= 0).to(stop.dtype)
                if c.point:
                    want = torch.cat((want, points_at(after(aim)[..., 0])[..., None].to(stop.dtype)), -1)
                each = F.binary_cross_entropy_with_logits(wide(self.says(lh)), want, reduction="none")
                num, den = num + (weigh(each, want) * lran).sum(), den + lran.sum()
            says = num / den.clamp(min=1)
        if idle:
            tok = tok + 0 * sum(p.sum() for p in idle)
        return (tok + halt_weight * halt + says_weight * says + write_cost * write,
                {"tok": tok.detach(), "halt": halt.detach(), "says": says.detach(), "write": write.detach()})

    def init_state(self, B, device):
        c, kw = self.c, {"device": device, "dtype": self.emb.weight.dtype}
        code = (torch.zeros(B, 1, c.active, dtype=torch.long, device=device), torch.zeros(B, 1, c.active, **kw)) if c.expand else torch.zeros(B, 1, c.dk, **kw)
        return {
            "pos": 0,                                   # tokens consumed
            "kv": [None] * (len(self.pre) + len(self.loop) + c.coda),  # each block's keys|values of the window's tokens: see `step`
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
        head: False when the caller needs no logits (it already has every stream's next token): -> None. A LongTensor of
        streams: the logits of those alone (the streams that take the model's next token: `harness.run`), (len(head), V).
        st["each"], where the caller puts it ((B, 2), long): each stream's loop passes and tokens, added to as `passes` and
        `tokens` are (`evaluate.closed_loop` scores a column from some streams of another).
        With `Config.fed_once` a token whose next token is given (`given_now`, from the tokens fed so far: st["turn"],
        st["res"]) runs pass 0 alone, as `forward` runs it.

        What a token leaves for later ones to attend to or point at is computed once and kept in
        the state: each block's keys|values, (B, passes, g, 2 * chunk, 2 * hd), and with `point`
        the prelude's state and its key for being pointed at, (B, 2 * chunk, .). Each is one
        tensor, made at the first token and filled in place, a token a slot: the chunk before in
        the first half, the chunk being read in the second. When a chunk ends, the second half
        moves to the first.
        With a `cap` above `max_loops` there is one more pass of keys|values: what a stopped
        token shows every pass after the first `max_loops`, which is the same for all of them
        (they share a pass vector). The few tokens that ran such passes showed them something
        else, pass by pass: those keys|values are kept apart (`st["deep"]`: pass -> the
        streams, the slot and each block's keys|values) and laid over the others when a later
        token runs that pass. A hundred passes of every token of every stream would be
        26 MB a stream.
        With a `coda` its blocks run once a token, on every stream's final state when the last
        stream has stopped, and keep one pass of keys|values each, after the loop's: a later
        token's coda reads this one's finished state, as `forward` reads it."""
        c, kv, first, table = self.c, st["kv"], len(self.pre), self.table()
        B, C, D, top = len(tok), c.chunk, c.max_loops, c.top
        n = st["pos"] % C + C * (st["pos"] >= C)  # the slot of this token: after the n the window holds

        deep = st.setdefault("deep", {})

        def held(b, r, some=None):  # for `Block.step`: block b's window on pass r, with this token filed in it
            def add(new):           # some: the streams `new` is of, when not all of them (`few`)
                if kv[b] is None:  # (a block before the loop or after it keeps one pass)
                    kv[b] = new.new_zeros(B, 1 if b < first or b >= first + len(self.loop) else min(top, D + 1), new.shape[1], 2 * C, new.shape[-1])
                if r < D:
                    if some is None:
                        kv[b][:, r, :, n] = new[:, :, 0]
                        return kv[b][:, r, :, :n + 1].to(new.dtype)
                    kv[b][:, r, :, n].index_copy_(0, some, new[:, :, 0].to(kv[b].dtype))
                    return kv[b][:, r, :, :n + 1].index_select(0, some).to(new.dtype)
                if some is None:
                    win = kv[b][:, D, :, :n + 1].clone().to(new.dtype)  # a pass after the first D: what stopped tokens show it (a copy) ...
                    for rows, slot, mine in deep.get(r, ()):            # ... the earlier tokens that ran it themselves ...
                        if slot < n:
                            win[rows, :, slot] = mine[b - first].to(new.dtype)
                else:  # the same for these streams alone: a stream of an earlier token stands at `where` among them, or not at all
                    win = kv[b][:, D, :, :n + 1].index_select(0, some).to(new.dtype)
                    where = some.new_full((B,), -1).index_copy_(0, some, torch.arange(len(some), device=some.device))
                    for rows, slot, mine in deep.get(r, ()):
                        if slot < n and (where[rows] >= 0).any():
                            win[where[rows][where[rows] >= 0], :, slot] = mine[b - first][where[rows] >= 0].to(new.dtype)
                win[:, :, n] = new[:, :, 0]                         # ... and this one
                if b == first:
                    deep.setdefault(r, []).append((active[:, 0].nonzero()[:, 0], n, []))
                deep[r][-1][2].append(new[:, :, 0] if some is not None else new[deep[r][-1][0], :, 0])
                return win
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
        once = given_now(tok, st)[:, None] if c.fed_once else None  # streams whose next token is given: pass 0 alone (`Config.fed_once`)
        cut = stop_cut(thr, tok.device).reshape(-1, 1)
        st["tokens"] = st["tokens"] + real.sum()
        if "each" in st:
            st["each"][:, 1] += real[:, 0]
        heard, shown = len(said or ()), len(aimed or ())
        filed = torch.zeros(B, dtype=torch.long, device=tok.device)  # how many of a stream's passes have their keys|values in the window
        bare = not overlay and not self.mem.slow  # no overlay and no trained M: every read of the memory is zero, and nothing is written
        going = None  # the streams still running, found once a pass, after its gates (`few`; until 19 November four looks at the card a pass)
        for r in range(top):
            if r and not len(going):
                break
            on = active[..., None]
            few = going if r and len(going) < B else None
            if few is not None:
                # Some streams have stopped: the pass is run for the others alone. A pass for every stream cost the
                # same whether one was still thinking or all, and a batch of streams (a closed-loop scoring has up
                # to 256) ran three to seven times the passes its tokens took. (18 November: a review,
                # docs/reviews/2026-11-18-model-performance-gemini-neon.md, C4.) What the stopped streams show this
                # pass, their frozen state plus the pass vector, is filed after the passes with the passes nobody ran.
                y = x.index_select(0, few) + self.passes[min(r, D - 1)]
                for b, blk in enumerate(self.loop, first):
                    y = blk.step(y, cis, held(b, r, few))
                if r < D:
                    filed[few] = r + 1
                if bare:  # (the memory adds nothing: `y + 0`)
                    x = x.index_copy(0, few, y.to(x.dtype))
                else:
                    k = (self._read_gate(y)[:, 0, 0] > 0).nonzero()[:, 0] if c.mem_gate else None  # (E2) the streams whose gate opens
                    rd, yr = (few, y) if k is None else (few.index_select(0, k), y.index_select(0, k))
                    if len(rd):
                        h, q, code = self.mem.query(yr)
                        got = self.mem.pick(q[:, 0], self.mem.each(code, lambda part: part[:, 0]), st["dM"], rd)[:, None]
                        if c.near and overlay and near is not None:
                            writes, weigh, err = near
                            got = got + self.mem.o(self.mem.nearby_now(code, self.mem.each(writes, lambda part: part.index_select(0, rd)), weigh.index_select(0, rd), err.index_select(0, rd)))
                        y = yr + got if k is None else y.index_copy(0, k, yr + got)
                    x = x.index_copy(0, few, y.to(x.dtype))
            else:
                y = x + self.passes[min(r, D - 1)]
                for b, blk in enumerate(self.loop, first):
                    y = torch.where(on, blk.step(y, cis, held(b, r)), y)
                filed.fill_(min(r + 1, D))
                shut = None if not (r and c.mem_gate) or bare else self._read_gate(y)  # (E2) at a pass after the first: who reads
                if not bare and (shut is None or shut.any()):
                    h, q, code = self.mem.query(y)
            if few is not None or bare:  # (no overlay: nothing is kept to be written, and nothing is read)
                if bare and few is None:
                    x = torch.where(on, y, x)
            elif r == 0:
                new = (*st["key"], *self.mem.record(h, real))
                if c.near and overlay:  # what the chunk's tokens so far would write, for this token to read (`Overlay.inside`)
                    near = self.mem.near_now(st["near"]) if st.get("near") else None
                    st["near"] = self.mem.near_add(st.get("near"), new[1], new[3], self.mem.miss(new[0], new[1], new[2], st["dM"]), C)
                st["buf"].append(new)
                st["key"] = (q, code)  # a sparse code stays sparse: the chunk's write then touches its few rows only
            if few is None and not bare and shut is not None and not shut.any():
                x = torch.where(on, y, x)  # (E2) no stream reads at this pass
            elif few is None and not bare:
                got = self.mem.read(q, code, st["dM"])
                if c.near and overlay and near is not None:
                    got = got + self.mem.o(self.mem.nearby_now(code, *near))
                x = torch.where(on, y + (got if shut is None else got * shut), x)
            st["passes"] = st["passes"] + (active & real).sum()
            if "each" in st:
                st["each"][:, 0] += (active & real)[:, 0]
            h = self.norm(x)
            stop = self.halt(h).squeeze(-1)
            if r >= D - 1 and top > D:  # going on past the first D passes: the gate's own word, and a thought said (`onward`); padding does not
                active = active & self.onward(h, stop, cut) & real
            else:
                active = active & ~(stop > cut)
            if not r and once is not None:
                active = active & ~once
            going = active[:, 0].nonzero()[:, 0]
            if c.feed and r < top - 1 and not len(going):  # every stream has stopped: no thought is read back and no place
                if said is not None:
                    said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                if c.point and aimed is not None:
                    aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
            elif c.feed and r < top - 1:
                x = x + self.reread(h, table, active, said=said)
                if c.point:  # the window is the conversation as far as this pass can see: its last position is this token
                    own = []
                    x = x + self.repoint(h, place, keys, active, aimed=own, here=n)
                    if aimed is not None:
                        aimed.append(torch.where(own[0] >= 0, own[0] + origin, -1))
        # Everyone has stopped, or the cap has ended it. The passes a stream did not run see its frozen state, so their keys|values
        # are filed directly, without the attention and MLP work: every stream's passes left as one batch, a call a block.
        row, left = (torch.arange(kv[first].shape[1], device=tok.device) >= filed[:, None]).nonzero(as_tuple=True)
        if len(row):
            rest = x.index_select(0, row) + self.passes[left.clamp(max=D - 1), None]  # (stream and pass left, 1, d)
            for b, blk in enumerate(self.loop, first):  # their keys|values alone (`Block.kv`; until 19 November with their queries)
                kv[b][:, :, :, n][row, left] = blk.kv(rest, cis)[:, :, 0].to(kv[b].dtype)
        if c.coda:  # every stream's final state through the blocks after the loop, its keys|values filed for the tokens after it
            for b, blk in enumerate(self.coda, first + len(self.loop)):
                x = blk.step(x, cis, held(b, 0))
        for got, had in ((said, heard), (aimed, shown)):  # passes skipped because every stream had stopped said nothing: top - 1 a token
            if got is not None and len(got) > had:
                got += [got[-1].new_full(got[-1].shape, -1)] * (top - 1 - (len(got) - had))
        st["pos"] += 1
        if st["pos"] % C == 0:  # chunk full: fold it into the overlay and slide the windows
            if overlay:
                join = lambda parts: torch.cat(parts, 1)
                kq, kz, v, g = zip(*st["buf"])
                kz = tuple(map(join, zip(*kz))) if isinstance(kz[0], tuple) else join(kz)
                st["dM"] = self.mem.consolidate(st["dM"], join(kq), kz, join(v), join(g))
            st["buf"], st["near"] = [], None
            if n + 1 == 2 * C:  # both halves full: the chunk just read is the chunk before from here on
                for w in (*kv, st.get("place"), st.get("spot")):
                    if w is not None:
                        w[..., :C, :] = w[..., C:, :]
                for r in list(deep):  # ... and the tokens that ran later passes go with it, or out of the window
                    deep[r] = [(rows, slot - C, mine) for rows, slot, mine in deep[r] if slot >= C]
                    if not deep[r]:
                        del deep[r]
        if isinstance(head, torch.Tensor):  # the streams that take the model's next token alone
            return F.linear(self.norm(x.index_select(0, head)), table)[:, 0]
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

    With `id_dim` this is the idea part; a new word's name tag is made from its spelling, as every word's is (`hash_id`).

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
    its vectors: with `id_dim` the idea parts alone, the tags are made again from the words on load) into `folder`."""
    weights, cfg = {k: v for k, v in model.state_dict().items() if k != "vocab"}, asdict(model.c)
    del cfg["id_scale"]  # a name tag's length is the state dict's (`load`): so the code of before 19 November, and of code-sp / code-sf, loads it too
    torch.save({"cfg": cfg, "model": weights, **extra}, os.path.join(folder, "model.pt"))
    if model.c.words:
        torch.save({"words": model.tok.words, "vectors": model.vocab.detach().cpu()}, os.path.join(folder, "vocab.pt"))


def load(path, device="cpu"):
    """Load model.pt, with the vocab.pt beside it if the model has word tokens."""
    ck = torch.load(path, map_location=device)
    gone = {k: v for k, v in ck["cfg"].items() if k not in Config.__dataclass_fields__}  # options that were tried and taken out again
    coda = bool(ck["cfg"].get("coda"))  # the test copies' `coda_gated` (runs/diag/code-nd1): this code's one coda is the gated one
    assert gone.pop("coda_gated", coda) == coda, f"{path} has a coda trained without its gate: load it with the code it was trained with"
    assert not any(gone.values()), f"{path} uses {sorted(k for k, v in gone.items() if v)}, which this code no longer has: load it with the code it was trained with"
    model = SLM(Config(**{k: v for k, v in ck["cfg"].items() if k in Config.__dataclass_fields__})).to(device)
    if model.c.words:
        vocab = torch.load(os.path.join(os.path.dirname(path), "vocab.pt"), map_location=device)
        ck["model"]["vocab"], model.tok = vocab["vectors"], Vocab(vocab["words"])
    model.load_state_dict(ck["model"])
    if model.c.id_dim:  # the name tag's length is the state dict's (`save` keeps it out of the cfg, as code-sp / code-sf did)
        model.c.id_scale = model.id_scale.item()
    return model.eval()
