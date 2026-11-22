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
import hashlib
import math
import os
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, wide
from .layers import QK_TOP, Block, relu2, rope  # (moved: all still importable from here)
from .head import HEAD, SOFT, _Head, _ce, _soft  # (the same objects: `compile_conv` and train.py set their entries)
from .memory import Pending
from .memory import kernels, on_triton
from .memory import BLOCK, Loaded, Overlay, _Pairs, _Shared, _Top, compact_sets, exact, nearby_rows_scatter  # (moved: all still importable from here)
from .objectives import Passes, objective, targets
from .tok import ASST, BOS, BYTES, END, EOT, ERR, PAD, RES, USER, VOCAB, Vocab
from .cache import Window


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


ID_SALT = b"slm-id-v1:"  # what a name tag's hash starts with (`hash_id`)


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


def _isin(tok, marks):
    """`torch.isin(tok, marks)` for a few tokens given as numbers (`_TURN`, `_RESULT`), as comparisons: no tensor of them
    goes to the card (`fed_next`, `given_now`: until 20 November two copies a call each; a review of that day, finding 6)."""
    out = tok == marks[0]
    for m in marks[1:]:
        out = out | (tok == m)
    return out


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
        at = torch.where(_isin(idx, marks), pos, -1).cummax(-1).values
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
    turn = torch.where(_isin(tok, _TURN), tok, turn)
    res = torch.where(_isin(tok, _RESULT), tok, res)
    st["turn"], st["res"] = turn, res
    return ~((turn == ASST) & ~_opens(tok, res, before))


def given_run(toks, st):
    """`given_now` for a run of tokens a stream, toks (B, L), with the state left as it is (`SLM.prefill`): -> (B, L) bool,
    and the last turn and result tokens each stream's state would keep after each token, (B, L) each."""
    turn0, res0 = st.get("turn"), st.get("res")
    if turn0 is None:
        turn0 = res0 = torch.full_like(toks[:, 0], PAD)
    pos = torch.arange(toks.shape[1], device=toks.device).expand_as(toks)

    def last(marks, was):  # the last of these tokens at or before each position, else the state's
        at = torch.where(_isin(toks, marks), pos, -1).cummax(-1).values
        return torch.where(at >= 0, toks.gather(-1, at.clamp(min=0)), was[:, None])
    turn, res = last(_TURN, turn0), last(_RESULT, res0)
    before = torch.cat((res0[:, None], res[:, :-1]), 1)
    return ~((turn == ASST) & ~_opens(toks, res, before)), turn, res


def stop_cut(thr, device):
    """Stop-probability threshold(s) -> the matching threshold(s) on the gate's logit."""
    if isinstance(thr, (int, float)):
        key = (float(thr), str(device))
        if key not in _CUTS:
            _CUTS[key] = torch.logit(torch.as_tensor(thr, dtype=torch.float32, device=device))
        return _CUTS[key]
    return torch.logit(torch.as_tensor(thr, dtype=torch.float32, device=device))


def _shift(t):
    """(B, T, .) -> each position holds what the one before it held; zeros first."""
    return F.pad(t, (0, 0, 1, 0))[:, :-1]


SPAN = 256  # how far after its first end a pass's second end may stand, at inference (training scores both ends over the whole
            # window). 32 until 18 November: `var_if` points at a digit in a statement and at one in the question, further apart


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
    quick_coda_kv = quick_coda_rows = None  # set by `compile_conv(coda=True)`: `_coda_kv`, `_coda_rows_run`, compiled (training's)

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

    def _coda_kv(self, x, cis):
        """`_coda`, and each block's keys|values of what it read, (B, g, T, 2 * hd) a block, as `Block.keys` gives them:
        training reads both of the held states (`slm.objectives.said`), in one run. Until the evening of 20 November that was
        `_coda` and `_coda_finals`, two runs: every block but the last ran twice, and the first's keys|values were made twice
        (a review of that day's changes, finding 5)."""
        kvs = []
        for blk in self.coda:
            x, kv = blk(x, cis, self.c.chunk, keep=True)
            kvs.append(kv)
        return x, kvs

    def _coda_finals(self, x, cis):
        """What the coda's blocks show a token of the tokens before it: each block's keys|values of the final states x
        (B, T, d), (B, g, T, 2 * hd) a block, as `Block.keys` gives them to a token a call.
        The keys|values alone (`Block.kv`), and a block run over every token only where a block after it reads what it gives:
        until 20 November the queries were made and dropped, and the last block (with one coda block, the only one) ran over
        every token for nothing (a review of that day, part 2, item 1)."""
        kvs = []
        for i, blk in enumerate(self.coda):
            kvs.append(blk.kv(x, cis))
            if i + 1 < len(self.coda):
                x = blk(x, cis, self.c.chunk)
        return kvs

    def _coda_held(self, xs, fin, stop, ran, thr=0.5, late=None, where=False):
        """What the coda shows in training of the tokens before a token: each token's state after the first
        pass it ran at which its gate said stop (at thr, scoring's), and where it never did, its final state fin (B, T, d).
        xs (R, B, T, d): the states after each pass; stop, ran (R, B, T): the gate's logits and which passes ran. A token
        that obeyed its gate stopped there, so this is its final state; one that explored ran past it, which inference
        would not have done (exp-mx8-cot3, 20 November: shown pass 8 of the tokens before it, the gate learned to stop an
        answer's later tokens at pass 0).
        late: (b, t (K,), stop logits, which ran (S, K), states (S, K, d)) of the passes after the first R, for the tokens
        with longer chains (`beyond`). A pass there ends a token in inference where `onward` says so (`step`: its gate
        at the threshold, at most 0, or no thought said, which is where its chain ends): one of these tokens that did not
        stop in the first R passes is held at the first of its later passes at which its gate said stop. Until 20 November
        they were held at their final states (a review's part 1, a note); every other token is held as before.
        where: also the pass of the R whose state each token is held at, (B, T), -1 for none: the first that fired, else its last
        (fin is that pass's state: a token that stopped is left as it was, nothing more read into it); none for the tokens of
        `late` held at a later pass or at their final state, which those passes made (`slm.objectives`: what a token says at that
        pass through the coda is the coda over the held states there)."""
        cut = stop_cut(thr, stop.device)
        fire = ran & (stop > cut)
        first = fire.to(torch.uint8).argmax(0)  # (B, T): the first pass at which it fired (argmax gives the first of equals)
        held = xs.gather(0, first[None, ..., None].expand(1, *fin.shape))[0]
        fired = fire.any(0)
        held = torch.where(fired[..., None], held.to(fin.dtype), fin)
        at = torch.where(fired, first, ran.sum(0) - 1) if where else None  # (the passes a token runs are the first ones)
        if late is not None:
            b, t, lstop, lran, lx = late
            lfire = lran & (lstop > cut.clamp(max=0))  # (S, K): `onward`'s stop
            s = lfire.to(torch.uint8).argmax(0)  # (K,): the first later pass at which it fired
            go = lfire.any(0) & ~fired[b, t] & (s < lran.sum(0) - 1)  # stopped by its gate in a later pass before its last (its last: fin)
            got = lx.gather(0, s[None, :, None].expand(1, *lx.shape[1:]))[0]
            held = held.index_put((b, t), torch.where(go[:, None], got.to(fin.dtype), held[b, t]))
            if where:
                at = at.index_put((b, t), torch.where(fired[b, t], first[b, t], -1))
        return (held, at) if where else held

    def _coda_mixed(self, u, kvs, cis):
        """What every token would say through the coda had it stopped with the state u (B, T, d): u is its query and its own
        key|value, and the tokens before it in its window show the final states' (`kvs`, `_coda_finals`). -> (B, T, d).
        Where u is a token's final state this is `_coda` there (to rounding: the keys are laid out otherwise)."""
        (B, T, d), C, dev = u.shape, self.c.chunk, u.device
        n = T // C
        see = self._coda_see(B, n, C, dev)  # (B * n, 1, C, 3C)
        for blk, kv in zip(self.coda, kvs):
            q, own = blk.keys(u, cis)
            fin = kv.unflatten(2, (n, C))
            before = torch.cat((torch.zeros_like(fin[:, :, :1]), fin[:, :, :-1]), 2)
            k, v = torch.cat((before, fin, own.unflatten(2, (n, C)).to(fin.dtype)), 3).transpose(1, 2).flatten(0, 1).chunk(2, -1)  # (B * n, g, 3C, hd)
            att = F.scaled_dot_product_attention(q.unflatten(2, (n, C)).transpose(1, 2).flatten(0, 1), k.to(q.dtype), v.to(q.dtype), attn_mask=see,
                                                 enable_gqa=blk.g != blk.h)  # (B * n, h, C, hd)
            u = blk.finish(u, att.unflatten(0, (B, n)).transpose(1, 2).flatten(2, 3))
        return u

    _sees = {}  # `_coda_see`'s masks, kept a shape each: (B, n, C, device) -> (B * n, 1, C, 3C). They depend on nothing else

    def _coda_see(self, B, n, C, dev):
        """`_coda_mixed`'s mask, (B * n, 1, C, 3C): a query sees the chunk before its own, its chunk's final states before it,
        and itself; the first chunk has none before it. Made once a shape and kept (20 November, a review's part 2, item 3: it
        was made again at every call); a compiled graph makes it in the graph."""
        key, compiling = (B, n, C, dev), torch.compiler.is_compiling()
        if not compiling and key in self._sees:
            return self._sees[key]
        i, j = torch.arange(C, device=dev)[:, None], torch.arange(C, device=dev)
        see = torch.cat((torch.ones(C, C, dtype=torch.bool, device=dev), j < i, j == i), 1).repeat(n, 1, 1)  # (n, C, 3C): the chunk before, the
        see[0, :, :C] = False                                                                               # chunk's finals before it, itself
        see = see.expand(B, n, C, 3 * C).flatten(0, 1)[:, None]  # (B * n, 1, C, 3C); the first chunk has none before it
        if not compiling:
            self._sees[key] = see
        return see

    coda_tile = 64  # `_coda_rows`: the most rows a group holds (a chunk with more goes in groups of this many)

    def _coda_rows(self, u, kvs, cis, b, t, quick=False):
        """`_coda_mixed` for the rows a pass runs: u (K, d), the states of the tokens at (b, t) (K,) after one of their passes;
        a token may stand in several rows, a pass each. -> (K, d).
        The rows go a chunk at a time, whatever their pass (until 20 November a chunk and a pass: a third review's item C), in
        groups of at most `coda_tile` (a chunk with many rows would pad every group to its size): a group's queries attend over
        the final states of the chunk before and of their own chunk up to themselves, which every pass of its tokens reads
        alike and the group shares, and over their own keys, each row its own (`own`). No window is
        copied a row (the pass of the running tokens alone did that, a window a token and a block, and on the card E1 ran
        out of memory with it, 20 November): what is copied is a window a group and a padded query a row.
        Here the groups are laid out, with one wait for their number and size (until 20 November two, and the blocks ran as
        written: a review's part 2, item 1); the blocks are `_coda_rows_run`, compiled with open sizes in training (quick:
        `compile_conv(coda=True)`'s `quick_coda_rows`). Compiled, a size of one is padded to two (a row run twice, a group of
        padding, a query of padding), so that the graph made for open sizes serves every call: by copies, laid out as any other
        call's, and every size that varies marked open, each apart from the others (a stride of 0, from `expand`, made a graph
        of its own, and so did two sizes equal by chance at the first call when they parted: a review of 20 November's
        changes, finding 2)."""
        C, T, dev = self.c.chunk, kvs[0].shape[2], u.device
        quick = quick and self.quick_coda_rows is not None
        if quick and len(b) == 1:
            return self._coda_rows(u.repeat(2, 1), kvs, cis, b.repeat(2), t.repeat(2), quick)[:1]
        n, K = T // C, len(b)
        key, order = (b * n + torch.div(t, C, rounding_mode="floor")).sort(stable=True)
        at = torch.arange(K, device=dev)
        new = torch.cat((key.new_ones(1, dtype=torch.bool), key[1:] != key[:-1]))  # a chunk's first row
        slot = at - torch.where(new, at, 0).cummax(0).values  # each row's place among its chunk's
        new, slot = slot % self.coda_tile == 0, slot % self.coda_tile  # a group's first row (a chunk's, and each tile's after it), the place in it
        grp = new.cumsum(0) - 1  # each row's group
        start = at - slot  # the first row of each row's group
        G, M = torch.stack((grp[-1] + 1, slot.max() + 1)).tolist()  # groups, and the most rows a group has: the one wait
        first = torch.zeros(G, dtype=torch.long, device=dev).index_put((grp,), start)  # (every row of a group writes the same)
        bs, ts = b[order], t[order]
        gb, gc = bs[first], torch.div(ts[first], C, rounding_mode="floor")
        at = (gc - 1)[:, None] * C + torch.arange(2 * C, device=dev)  # (G, 2C): the window, the chunk before and the group's own
        tq = torch.full((G, M), -1, device=dev).index_put((grp, slot), ts)  # each query's position (-1: padding)
        if quick and G == 1:  # a group of padding
            gb, at, tq = gb.repeat(2), at.repeat(2, 1), torch.cat((tq, torch.full_like(tq, -1)))
        if quick and M == 1:  # a query of padding a group
            tq = torch.cat((tq, torch.full_like(tq, -1)), 1)
        ci, run = cis[ts], self._coda_rows_run
        if quick:
            run = self.quick_coda_rows
            for x, dims in ((u, 0), (ci, 0), (order, 0), (grp, 0), (slot, 0), (gb, 0), (at, 0), (tq, (0, 1)), *((kv, (0, 2)) for kv in kvs)):
                torch._dynamo.maybe_mark_dynamic(x, dims)
        return run(u, kvs, ci, order, grp, slot, gb, at, tq)

    def _coda_rows_run(self, u, kvs, ci, order, grp, slot, gb, at, tq):
        """`_coda_rows`' blocks, for its groups: u (K, d), the rows; order (K,), the rows by group; ci (K, hd / 2, 2), grp, slot
        (K,): each row's turn (its position's in the rotary table), group and place in it, in that order; gb (G,), at (G, 2C):
        each group's row of the batch and window; tq (G, M): each query's position (-1: padding). -> (K, d), in u's order."""
        (G, M), dev, us = tq.shape, u.device, u[order]
        own = torch.eye(M, dtype=torch.bool, device=dev).expand(G, M, M)   # a row reads its own key alone (padding its own, of zeros)
        see = torch.cat(((at >= 0)[:, None] & (at[:, None] < tq[..., None]), own), -1)[:, None]  # (G, 1, M, 2C + M)
        for blk, kv in zip(self.coda, kvs):
            q, new = blk.keys(us[None], ci)  # the K rows as one row of K positions: (1, h, K, hd) and (1, g, K, 2 * hd)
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
            plan, zero = self.mem.plan(kq, kz, v, g), dM
            for s in list(range(kq.shape[1])) * sweeps:
                dM = (self.mem.write_first if dM is zero else self.quick_write)(dM, *plan[s])  # (the first chunk into zeros: `write_first`)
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
                 is, return the passes that ran, R of them (with no `cap` above `max_loops`, the
                 passes left as copies of the last, nothing run in them: the objective holds the
                 last of the `max_loops` passes apart there). The look makes the host wait for the
                 GPU, so it is for batches where it pays: those in which nothing is forced (`loss`).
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
        both0 = None  # (pass 0, `Overlay.near_reuse`) the overlaps of the chunks' writes with one another, which pass 0 reads with (`nearby_first`)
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
        fed_into = self.quick_fed if deep and self.quick_fed else self.fed_into  # (training: `fed`)
        has = lambda t, r: None if t is None else t[:, r] if r < t.shape[1] else t.new_full(t[:, 0].shape, -1)  # what the data gives pass r
        rows = None  # the tokens that go on after the first D passes, (K, 2): they are run by themselves (`beyond`)
        dense = kept = None  # `split`: the rows that explore whole, and their sets
        going = None  # (`thin_once`) the tokens that ran pass 1, (b, t), and their sets: the later passes' thin rows, with no look at the card
        for r in range(top):
            few = None  # the real tokens still running, (b, t), where the pass is run for them alone
            thin = None  # (`thin_fed`) the tokens still running, (b, t), where only they work out the memory's key code and read it
            thin_sets = None  # ... and the loaded sets each of them reads (`Loaded.pairs`; None: none)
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
                    # With a cap above D the objective takes the passes that ran, R = r (`slm.objectives`: a pass not run has ran
                    # and explore False, and nothing of it counts); without one, it holds the last of the D passes apart (no stop
                    # target, no `says`), and they stand padded (20 November, a third review's item B)
                    if rest and deep and top == D:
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
                    thin, thin_sets, spots = going
                else:
                    b, t = active.nonzero(as_tuple=True)  # (padding is fed: it stopped with the prompt)
                    if len(b) and len(b) <= max(64, B * T * self.alone_fed):  # (none running, which p_think's draw makes rare: the pass over everything, as before)
                        few = (b, t)
                    elif len(b) and self.thin_fed and c.expand:
                        thin, thin_sets = (b, t), sets.pairs(b, t) if isinstance(sets, Loaded) else None  # (a look at the card, with the one above)
                        spots = (b * n + torch.div(t, C, rounding_mode="floor"), t % C)  # their overlays and places in their chunks (`_thin_go`)
                        going = (thin, thin_sets, spots) if self.thin_once else None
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
            elif thin is not None:  # the blocks over everything; the key code, the reads, the norm and the stop of the running tokens alone (`thin_fed`)
                x, h, stop = self._thin_go(x, h, stop, lift, cis, on, thin, spots, seen, shared, sets, load_at, thin_sets, near, deep)
            else:
                y, h, q, z = think(x, lift, on, cis)
                if r == 0:  # the overlay as each chunk sees it: everything written by the chunks before
                    kq, kz = fold(_shift(q)), self.mem.each(z, lambda t: fold(_shift(t)))  # write keys: the token before
                    v, g = map(fold, self.mem.record(h, real))
                    if spent is not None:
                        spent.append(g.sum())
                    dM, seen = q.new_zeros(B, c.expand or c.dk, c.dv), []
                    zero = dM  # (the overlay before anything is written: the first chunk's write, where no set joins it, is `write_first`)
                    plan = self.mem.plan(kq, kz, v, g) if overlay and c.expand else None
                    write = self.quick_write if deep and self.quick_write is not None else self.mem.write  # (training: compiled)
                    # (`back_reuse`, training with the read inside a chunk: what each chunk's write reads is kept for `inside`)
                    backs = [] if (c.near and overlay and plan is not None and deep and self.back_reuse and self.mem.fast_near
                                   and (sets is None or isinstance(sets, Loaded))) else None
                    for s in range(n):
                        seen.append(dM)
                        if deep and s == n - 1:  # (training returns no overlay: what the last chunk adds and writes would never be read)
                            break
                        if sets is not None:  # sets loaded during this chunk join the overlay before it is consolidated
                            dM = sets.add_to(dM, s) if isinstance(sets, Loaded) else dM + torch.einsum("bs,bskv->bkv", (load_at // C == s).to(sets.dtype), sets)
                        if plan and backs is not None:
                            dM, read = (self.mem.write_first if dM is zero else write)(dM, *plan[s], keep=True)
                            backs.append(read)
                        elif plan:
                            dM = (self.mem.write_first if dM is zero else write)(dM, *plan[s])
                        elif overlay:
                            dM = self.mem.consolidate(dM, kq[:, s], kz[:, s], v[:, s], g[:, s])
                    last = seen[-1]  # (the overlay as the last chunk finds it)
                    seen = torch.stack(seen, 1)
                    shared = self.mem.shared(seen)  # (`one_back`: every read of these overlays, one backward)
                    if c.near and overlay:  # ... and, inside the chunk, what its tokens so far would write (`Overlay.inside`)
                        if backs is not None:  # (the writes' own reads, `Overlay.written_back`)
                            back = self.mem.written_back(backs, last, kz, seen, sets, shared)
                        else:
                            back = self.mem.recall(kz, seen, shared)
                        if sets is not None:
                            back = back + (sets.loaded(self.mem, kz, n) if isinstance(sets, Loaded) else self._loaded(kz, sets, load_at, n))
                        *near, both0 = self.mem.inside(one(kq), self.mem.each(kz, one), one(v), one(g), one(back), keep=True)
                        near = (*near, self.mem.each(kz, one))  # ... and the writes' codes, for `beyond`
                z = self.mem.each(z, fold)
                parts = [self.mem.recall(z, seen, shared)]  # what the overlay as each chunk sees it returns, ...
                if sets is not None:  # ... the sets loaded in the chunk so far, ...
                    parts.append(sets.loaded(self.mem, z, n) if isinstance(sets, Loaded) else self._loaded(z, sets, load_at, n))
                if near is not None and both0 is not None:  # ... and the chunk's own writes so far (pass 0: from `inside`'s overlaps), ...
                    parts.append(self.mem.nearby_first(self.mem.each(z, one), *near[:3], both0).unflatten(0, (B, n)))
                    both0 = None
                elif near is not None:  # ... through `o` once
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
            # Where those are all one tensor (a batch of stories in which every token stopped after its first pass: every pass's states and
            # the final ones are the states after pass 0), a view of it stands for the passes, not a stack of copies; the objective sees that (`slm.objectives`)
            # (20 November, a review's part 2, item 2); one pass alone is a view too, and that of the states a stride of 0 as well
            # (a slice of a stride-0 expand keeps it), as the objective looks for it (a third review's item B)
            stack = lambda part: torch.stack(part) if len(part) > 1 else part[0][None]
            return ([stack(part) for part in zip(*records)] + [table] + [keys] * bool(c.point) + [late] * (far is not None)
                    + ([(x.expand(max(len(xs), 2), *x.shape)[:len(xs)] if all(s is x for s in xs) else stack(xs), x)] if c.coda else []))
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
        h, q, z = self.mem.query(y[None])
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
            gate, counts = self._read_gate_parts(y, None if on is None else on[:, None], h[0])  # (the norm `query` made)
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
    # of a later pass's arithmetic) and read the memory (`_thin_read`; until 20 November the reads ran over every token, from
    # codes that were empty at the stopped tokens) (train.py --thin-fed / --no-thin-fed). The same numbers either way.
    thin_fed = True
    # With `thin_fed`, the running tokens are looked up once, at pass 1, and kept for the passes after it (build/es1/es2, 20 November):
    # until then each of passes 1-7 asked the card which tokens still ran (`nonzero`, a wait for the card each). A token that
    # stops at a later pass stays in the rows, held as it is (`blocks_rows`' `on`, and the pass's `where`, as a pass over
    # everything holds it): the same numbers to rounding (train.py --no-thin-once: a look each pass, as before).
    thin_once = True
    # With the read inside a chunk (`Config.near`) in training: what the write keys read from the overlay as their chunk finds it
    # (`Overlay.inside`'s `back`) is taken from what each chunk's write read already (`Overlay.written_back`; 21 November: a
    # review's T4, part A3), not read again for every token: the same numbers (to rounding where the write is compiled), their
    # gradients to rounding (train.py --no-back-reuse: read again, as before).
    back_reuse = True

    def _thin_query(self, yk):
        """`Overlay.query` of the running tokens' states yk (K, d) alone (`thin_pass`). -> their h (K, d) with `Config.mem_gate`
        (the read gate reads it, `_thin_read`), else None; their q (K, dk) with M, else None (`Overlay.out` reads no query
        without it); their key code (unit indices, unit weights), (K, active) each, which `_thin_read` reads with.
        Until 20 November the code was scattered back over every token, an empty one (unit 0 at weight 0) at the stopped
        tokens, and every read of the pass went through all of them; with M the norm and the query were made for every token
        (a review of that day, part 2, item 2 and the bonus)."""
        h = self.mem.norm(yk.to(self.mem.q.weight.dtype))
        q = F.normalize(self.mem.q(h), dim=-1)
        return h if self.c.mem_gate else None, q if self.mem.slow else None, self.mem.code(q)

    def _thin_go(self, x, h, stop, lift, cis, on, thin, spots, seen, shared, sets, load_at, pairs, near, deep):
        """A pass after the first with `thin_fed`: the blocks over everything, and for its rows (b, t) (K,) alone the memory's
        query (`thin_pass`), its read (`_thin_read`, and their chunk's own writes, `Overlay.nearby_at`, before it), the norm
        and the stop logit. spots: their overlays and places in their chunks (`forward`: kept with the rows under
        `thin_once`). -> x, h, stop after the pass. In training (`deep`, no `shared`, the sets `Loaded` or none) compiled:
        without a read inside a chunk (the first stage) the pass is one graph (`quick_thin_step`), with one (`nearby_at`
        waits for the card) the blocks and query are one and the read after it another (`quick_thin`, `quick_thin_read`), or,
        with `thin_near_step` where it does not wait (the Triton kernels: `_near_in_graph`), all three one (`quick_thin_near`).
        Until 20 November the norm and the stop were worked out over every token after the read, the last block's rows were
        laid into a (B, T, d) copy for the query and the read to take back out, and the read ran as written: the same numbers
        (forward exactly; their gradients to rounding: a token that does not run passes its norm's gradient on to the pass
        before; a review of that day, the third, item A)."""
        (b, t), (own, at), laid = thin, spots, seen.flatten(0, 1)
        quick = deep and shared is None and (sets is None or isinstance(sets, Loaded))
        compact, pk, pl = (sets.compact, *pairs) if isinstance(sets, Loaded) and pairs is not None else (None, None, None)
        if quick and pk is not None and min(len(compact), len(pk)) == 1:  # (one sheet or one pair: none of size 1 for the compiled read)
            compact, pk, pl = self._two_up(compact, pk, pl)
        if quick and stop._base is not None:  # (the pass over everything leaves a view, the thin pass none: a copy, one graph for both)
            stop = stop.clone()
        if quick and near is None and self.quick_thin_step is not None:
            x, h, stop, counts = self.quick_thin_step(x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl)
        elif quick and near is not None and self.thin_near_step and self.quick_thin_near is not None and self._near_in_graph(near, x):
            x, h, stop, counts = self.quick_thin_near(x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, *near[:3])
        else:
            yk, hk, q, z = (self.quick_thin if deep and self.quick_thin is not None else self.thin_pass)(x, lift, cis, on, b, t)
            more = []  # the reads after the overlays' and the loaded sets': the dense sets' (scoring), the chunk's own writes
            if sets is not None and not isinstance(sets, Loaded):
                more.append(self._loaded_rows(z, sets, load_at, b, t))
            if near is not None:
                more.append(self.mem.nearby_at(z, *near[:3], own, at))
            if quick and self.quick_thin_read is not None:
                x, h, stop, counts = self.quick_thin_read(x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, more)
            else:
                x, h, stop, counts = self._thin_read(x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, more, shared)
        if counts is not None and self._reads is not None:  # (E2) the read gate's numbers for the loss
            self._reads.append(counts)
        return x, h, stop

    @staticmethod
    def _two_up(compact, pk, pl):
        """The loaded sets a thin pass reads (compact (L, keys, dv), `Loaded.compact`; the pairs pk, pl (P,), `Loaded.pairs`)
        with no size of 1, for the compiled read (`quick_thin_step`, `quick_thin_read`): with open sizes dynamo still compiles
        a size of 1 as a graph of its own, a cold compile in the middle of a run where a batch loads one sheet or one running
        token reads one (a review of the third speed round, item A, 20 November). A sheet of zeros after the sets and, where
        there is one pair, a second: the same token reading that sheet. What it reads is an exact zero (its weights times
        zeros) added to that token's read; its gradient goes to the zero sheet, which nothing else reads, and an exact zero to
        the token's code weights. Each pass pads its own copy, so that `compact`'s gradient comes back one part a pass, in the
        same order as before. The same numbers. -> compact (L + 1, keys, dv), pk, pl (at least 2). Views, as those they stand
        for are (`compact_sets`: `write_sets`' (L, 1, keys, dv) at slot 0; `Loaded.pairs`: the columns of a nonzero): one that
        is not has a graph of its own, as `stop` would (`_thin_go`)."""
        L = len(compact)
        compact = torch.cat((compact, compact.new_zeros(1, *compact.shape[1:]))).unflatten(0, (L + 1, 1))[:, 0]
        if len(pk) == 1:  # (laid out as nonzero lays out its (P, 2): strides (1, P))
            pairs = pk.new_empty_strided((2, 2), (1, 2))
            pairs[:, 0], pairs[:, 1] = pk[0], torch.cat((pl, pl.new_full((1,), L)))
            pk, pl = pairs.unbind(1)
        return compact, pk, pl

    def _thin_read(self, x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, more=(), shared=None):
        """The memory's read of a pass with `thin_fed`, after its blocks and query (`thin_pass`: yk, the states of its rows
        (b, t) (K,) after the blocks, and hk, q, z, `_thin_query`'s), for those rows alone, as the pass over everything reads
        for them (`forward`): their overlays (`Overlay.picked` of `laid`, the overlays of the chunks end to end, at `own`, in
        place of `recall` over every token), the sets loaded in their chunk (compact, pk, pl: `Loaded.compact` and
        `Loaded.pairs` of the rows, None where none reads one; `Loaded.loaded_pairs` written out, as `_rows_step` has it),
        `more` (the dense sets' read, `_loaded_rows`, and the chunk's own writes, `Overlay.nearby_at`), through `o` once
        (`Overlay.out`), times the read gate (`Config.mem_gate`, from hk); then the norm and the stop logit of those rows.
        Rows that have stopped (`thin_once`: not `on`) and every other token stay as they were, and so do their norms and
        stop logits: since they were made only the running tokens have changed (what a pass reads back is added where a
        token goes on, `fed_into`, `reread`, `repoint`). -> x, h, stop after the pass, and with the gate and gradients
        (`_read_gate_parts`) its numbers for the loss, else None. Compiled (`quick_thin_read`; in `_thin_step`, `quick_thin_step`)."""
        onk = on[b, t]
        parts = [self.mem.picked(z, laid, own, shared)]
        if pk is not None:  # (none: no row reads a set in its chunk, where every token's read of them is a 0)
            (idx, val), (keys, dv) = z, compact.shape[-2:]
            got = F.embedding_bag(idx[pk] + pl[:, None] * keys, compact.reshape(-1, dv), per_sample_weights=val[pk].to(compact.dtype), mode="sum")
            parts.append(got.new_zeros(len(b), dv).index_add(0, pk, got))
        got, counts = self.mem.out(q, parts + list(more)), None
        if self.c.mem_gate:  # (E2) the read counts where the token's gate opens
            gate, counts = self._read_gate_parts(yk, onk, hk)
            got = got * gate
        new = torch.where(onk, yk + got, x[b, t]).to(x.dtype)
        hk = self.norm(new)
        return x.index_put((b, t), new), h.index_put((b, t), hk), stop.index_put((b, t), self.halt(hk).squeeze(-1)), counts

    def _thin_step(self, x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl):
        """`thin_pass` and `_thin_read` in one function: a pass after the first with `thin_fed` and no read inside a chunk (the
        first stage), compiled as one graph for any number of running tokens (`compile_conv`: `quick_thin_step`), as
        `_rows_step` is. -> x, h, stop after the pass, and the read gate's numbers (`_thin_read`)."""
        return self._thin_read(x, h, stop, *self.thin_pass(x, lift, cis, on, b, t), b, t, on, own, laid, compact, pk, pl)

    # With the read inside a chunk (the second stage) and nothing in it that waits for the card (`_near_in_graph`: the pairs
    # summed by the Triton kernels, slm/overlap_kernel.py), a pass with `thin_fed` as one compiled graph (`_thin_step_near`,
    # `quick_thin_near`) in place of two and `nearby_at` between them as written (21 November: a review's T4, part B). On since
    # its laps (N333, adopted D181; train.py --no-thin-near-step: off).
    thin_near_step = True

    def _thin_step_near(self, x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, table, weigh, err):
        """`_thin_step` with the read inside a chunk (`Config.near`, the second stage): `thin_pass`, the running tokens' read of
        their chunk's own writes before them (`Overlay.nearby_at`: table, weigh, err as `Overlay.inside` made them; at (K,) the
        tokens' places in their chunks) and `_thin_read`, in one function: compiled as one graph for any number of running
        tokens (`compile_conv`: `quick_thin_near`), as `_thin_step` is. The same operations as `_thin_go`'s three steps,
        in their order. -> x, h, stop after the pass, and the read gate's numbers (`_thin_read`)."""
        yk, hk, q, z = self.thin_pass(x, lift, cis, on, b, t)
        return self._thin_read(x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, [self.mem.nearby_at(z, table, weigh, err, own, at)])

    def _near_in_graph(self, near, x):
        """Whether the read inside a chunk `near` (`Overlay.inside`'s) can be in a compiled graph (`quick_thin_near`): nothing in
        it waits for the card. By matching keys (`fast_near`) where the pairs are summed by the Triton kernels (`on_triton`:
        `_Pairs` asks the card how many there are); from the table of the writes (embedding_bag) always."""
        return not isinstance(near[0], tuple) or on_triton(x)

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
        holds some that have stopped (`thin_once`): those stay as they were too. -> the states of (b, t) after the blocks,
        (K, d): nothing reads the others' (`_thin_query`, `_thin_read`; until 20 November the last block's rows were laid
        into a (B, T, d) copy for those to take back out: the third review of that day, item A)."""
        y = x + lift
        keep = None if on is None else on[b, t]
        new = y[b, t] if not len(self.loop) else None  # (no blocks in the loop: the states as they come, as `blocks` leaves them)
        for i, blk in enumerate(self.loop):
            new = blk.mlp(blk(y, cis, self.c.chunk, mlp=False)[b, t])
            new = new if keep is None else torch.where(keep, new, y[b, t])
            if i < len(self.loop) - 1:
                y = y.index_put((b, t), new)
        return new

    def thin_pass(self, x, lift, cis, on, b, t):
        """A pass after the first with `thin_fed`: its blocks (`blocks_rows` with `thin_mlp`, else `blocks`) and the memory's
        query of the running tokens (`_thin_query`) in one function, compiled as one graph (`compile_conv`: `quick_thin`).
        Until 20 November the query ran as written, 36 launches a pass on the card and twice that in its backward (build/es1/es2).
        -> the states of the tokens (b, t) after the blocks (K, d), and their h, q, (unit indices, unit weights) (`_thin_query`)."""
        yk = self.blocks_rows(x, lift, cis, b, t, on) if self.thin_mlp else self.blocks(x, lift, on, cis)[b, t]
        return (yk, *self._thin_query(yk))

    quick_thin = None  # set by `compile_conv()`: `thin_pass`, compiled (open sizes)
    quick_thin_read = None  # ... `_thin_read`, compiled (open sizes): the read after it, where a read inside a chunk comes between
    quick_thin_step = None  # ... `_thin_step`, compiled (open sizes): the two as one graph, where none does (the first stage)
    quick_thin_near = None  # ... `_thin_step_near`, compiled (open sizes): the three as one graph, where one does (`thin_near_step`)

    _reads = None  # inside `loss` with `Config.mem_gate`: per pass after the first, (sum of read probabilities, reads, tokens running)

    def _read_gate(self, y, on=None, h=None):
        """`Config.mem_gate` (E2): whether a running token reads the memory after a pass's blocks, at a pass after the first.
        y (..., d): the states after the blocks; on (..., 1) or None: the tokens running (for the loss's count). -> (..., 1):
        1 to read, 0 not, from the gate's logit on the memory's norm of y (the h `Overlay.query` makes): open above 0. With
        gradients it is the straight-through estimate (forward 1 or 0 exactly, backward the read probability's gradient),
        and `loss` gets the read probabilities for its cost (train.py --read-cost). h: that norm, where the caller has it
        (`_thin_read`, `_rows_step`; until 20 November it was made twice)."""
        gate, counts = self._read_gate_parts(y, on, h)
        if counts is not None and self._reads is not None:
            self._reads.append(counts)
        return gate

    def _read_gate_parts(self, y, on=None, h=None):
        """`_read_gate` with the loss's numbers returned, not recorded: for a compiled step (`_rows_step`, gated), which keeps
        no list. -> the gate (..., 1), and with gradients (sum of read probabilities, reads, tokens running), else None."""
        g = self.reads(self.mem.norm(y.to(self.mem.q.weight.dtype)) if h is None else h)
        shut = (g > 0).to(y.dtype)
        if not torch.is_grad_enabled():
            return shut, None
        p = torch.sigmoid(wide(g))  # (in 32 bits, as `halt` and `says` take theirs: in 16 a logit of 6.5 was a probability of 1, with no gradient)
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

    def compile_conv(self, workers=1, whole=False, rows=False, dynamic=None, prelude=False, graphs=False, coda=False):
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
        kernels()  # (slm/overlap_kernel.py, the read inside a chunk's Triton kernels, imported before anything is traced)
        SOFT["fn"] = torch.compile(_soft, dynamic=True)  # one graph for any number of rows
        SOFT["ce"] = torch.compile(_ce, dynamic=True)  # (the losses alone, where no gradient is wanted)
        if whole:
            assert not self.c.coda, "the whole pass compiled has not been tried with a coda"
            self.conv = torch.compile(self.forward, fullgraph=True)
        else:  # dynamic: True compiles one graph with open sizes from the start (the default compiles the first shape, then one with open sizes)
            self.quick = torch.compile(self.think, fullgraph=True, dynamic=dynamic, **({"mode": "reduce-overhead"} if graphs else {}))
            self.quick_sets = torch.compile(self.think, fullgraph=True, dynamic=dynamic) if graphs else None  # (`graphs`: the same, without graphs)
            self.quick_thin = torch.compile(self.thin_pass, dynamic=True)  # (compiled at its first call: `thin_fed`; open sizes, for the running tokens)
            self.quick_thin_read = torch.compile(self._thin_read, fullgraph=True, dynamic=True)  # ... the read after it, with a read inside a chunk between (`_thin_go`)
            self.quick_thin_step = torch.compile(self._thin_step, fullgraph=True, dynamic=True)  # ... and the two as one graph, without one (the first stage)
            self.quick_thin_near = torch.compile(self._thin_step_near, fullgraph=True, dynamic=True)  # ... and with one, where nothing in it waits (`thin_near_step`)
            # pass 0's chunk writes (build/es1/es2), open sizes from the start: one graph for every batch and number of chunks, one
            # for a batch of one (until 20 November it took the first shape, and with `plan`'s strides and the zero overlay it
            # reached PyTorch's limit of 8 graphs in the first steps and ran as written: a review's part 1, item 1)
            self.quick_write = torch.compile(self.mem.write_gathered, dynamic=True)
            self.quick_after = torch.compile(self._rows_after, dynamic=True)  # the end of each of `beyond`'s forced passes (build/es1/es2)
            self.quick_fed = torch.compile(self.fed_into, dynamic=True)  # what each pass reads back at the data's rows (build/es1/es2)
        if prelude and not whole:  # the blocks before the loop, in training (train.py's default from 20 November: --no-compile-prelude)
            self.quick_pre = torch.compile(self._prelude, fullgraph=True, dynamic=dynamic)
        if rows and not whole:  # a pass of the tokens run by themselves in training (`beyond`, `_rows_pass`): one graph for any number of them (train.py's default from 20 November: --no-compile-rows)
            self.quick_rows = torch.compile(self._rows_step, dynamic=True)
        if coda and self.c.coda and not whole:  # the blocks after the loop, in training (`slm.objectives`): over the held states with their keys|values
            # (one run), the rows of the other passes (open sizes: one graph for any number of rows and groups). Until 20 November none of the coda was
            # compiled (a review's part 2, item 3), and until the evening of that day the rows ran as written and every pass 0 ran a mixed attention
            # over 3C keys under a mask (the second review's part 2, item 1)
            self.quick_coda_kv = torch.compile(self._coda_kv, fullgraph=True, dynamic=dynamic)
            self.quick_coda_rows = torch.compile(self._coda_rows_run, fullgraph=True)  # (`_coda_rows` marks the sizes that vary)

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
        The targets and the tokens that explore are chosen, and the terms scored, in slm/objectives.py (`targets`, `objective`),
        from the training pass's result by name (`Passes`).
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
        # The model's part of `loss`: the batch's targets and the tokens that explore (`targets`), the memory sets, the pass over the
        # conversations, then the objective (`objective`), with the pass's result by name (`Passes`): slm/objectives.py
        dev, c = idx.device, self.c
        once = fed_next(idx) if c.fed_once else None  # positions whose next token is given: pass 0 alone, never explored (`Config.fed_once`)
        explore, at, given, aim, far = targets(c, idx, think, thoughts, points, p_seq, p_think, p_chain, calm, once, far)
        spent = []
        sets = None if sheets is None else compact_sets(self, sheets, load_at, spent, sheets_used, loads)  # `loads`: `slm.data.loads`, like `sheets_used`
        mine = []  # the pass's own writes, in a list of their own: a compiled pass is compiled again for every length of list it is handed
        fed, bare = None, False  # the rows each pass reads back (the CPU has them), and whether the batch has none at all
        if fed_rows is not None and not self.conv:
            order = fed_rows[torch.argsort(fed_rows[:, 1], stable=True)]  # by pass, each pass's rows in the batch's order
            fed = list(order[:, ::2].to(dev, non_blocking=True).split(torch.bincount(order[:, 1], minlength=1).tolist()))
            bare = not len(fed_rows)
        keyed = not (c.point and point_rows is not None and not len(point_rows))  # some place is scored: the keys for being pointed at are made
        cis = rope(0, idx.shape[1], c.hd, dev)
        run = Passes.read((self.conv if self.conv and far is None else self)(idx, explore=explore, deep=True, sets=sets, load_at=load_at, spent=mine, thoughts=given,
                                                         cis=cis, points=aim, **({"rest": True} if rest and not self.conv else {}),
                                                         **({} if far is None else {"far": far}),
                                                         **({} if self.conv else {"head": not (c.words and c.small_emb), "fed": fed, "keyed": keyed, "once": once})), c, far)
        idle = []  # weights that only parts not run here use: they get a gradient of zero, as when those parts ran on nothing (AdamW's)
        if not keyed:  # (the pointer's matrices spot, aim and after are Muon's: they get none, which Muon skips. Muon normalises its update,
            # so a gradient of zero moved them a full step along their old momentum, in every batch of stories: 20 November, a review's
            # part 1, item 1)
            idle += [p for name in ("none", "aim_gain", "spot_gain", "aim_scale") if hasattr(self, name) for p in (getattr(self, name),)]
        spent += mine
        return objective(self, run, idx, weight, cis, explore, at, given, aim, once, calm, sheets, spent, idle, points, point_rows, keyed, bare, rest,
                         delta, regret, calm_cost, halt_weight, says_weight, slot_weight, point_weight, write_cost, block)

    def init_state(self, B, device):
        return {
            "pos": 0,                                   # tokens consumed
            **Window.fresh(len(self.pre) + len(self.loop) + self.c.coda),  # the window's entries (slm/cache.py)
            **Pending.fresh(self.c, B, device, self.emb.weight.dtype),  # the memory's: the overlay, the key before, the chunk's writes (slm/memory.py)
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

        What a token leaves for later ones to attend to or point at (each block's keys|values, and
        with `point` the prelude's state and its key for being pointed at) is computed once and
        kept in the state, a token a slot: `Window` (slm/cache.py) owns the slots, the passes
        after the first `max_loops` that a few tokens ran (`st["deep"]`), the keys|values of the
        passes a stream did not run, and the slide at a chunk's end. What a token reads and writes of the memory is kept in
        the state too: `Pending` (slm/memory.py) owns the overlay, the chunk's writes so far, the read of them inside the
        chunk (`Config.near`) and their fold into the overlay at the chunk's end; `step` keeps the order of the passes.
        With a `coda` its blocks run once a token, on every stream's final state when the last
        stream has stopped, and keep one pass of keys|values each, after the loop's: a later
        token's coda reads this one's finished state, as `forward` reads it."""
        c, first, table = self.c, len(self.pre), self.table()
        B, C, D, top = len(tok), c.chunk, c.max_loops, c.top
        win = Window(st, B, C, D, top, first, len(self.loop), tok.device)  # this token's slot in every buffer of the window: `win.n`
        pend = Pending(self.mem, st, C, overlay, c.near)  # the overlay, the chunk's writes, and what this token reads of them

        cis = rope(st["pos"], 1, c.hd, tok.device, grown=True)
        x = F.embedding(tok, self.table(read=True))[:, None]
        for b, blk in enumerate(self.pre):
            x = blk.step(x, cis, win.held(b, 0))
        if c.point:  # only the new token is projected: the rest of the window was, when it was new
            here = F.rms_norm(x, x.shape[-1:])
            place, keys, origin = win.kept("place", here), win.kept("spot", self.spots(here)), st["pos"] - win.n  # the position the window starts at
        active, real = torch.ones(len(tok), 1, dtype=torch.bool, device=tok.device), (tok != PAD)[:, None]
        once = given_now(tok, st)[:, None] if c.fed_once else None  # streams whose next token is given: pass 0 alone (`Config.fed_once`)
        cut = stop_cut(thr, tok.device).reshape(-1, 1)
        st["tokens"] = st["tokens"] + real.sum()
        if "each" in st:
            st["each"][:, 1] += real[:, 0]
        heard, shown = len(said or ()), len(aimed or ())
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
                    y = blk.step(y, cis, win.held(b, r, active, few))
                win.ran(r, few)
                if bare:  # (the memory adds nothing: `y + 0`)
                    x = x.index_copy(0, few, y.to(x.dtype))
                else:
                    k = (self._read_gate(y)[:, 0, 0] > 0).nonzero()[:, 0] if c.mem_gate else None  # (E2) the streams whose gate opens
                    rd, yr = (few, y) if k is None else (few.index_select(0, k), y.index_select(0, k))
                    if len(rd):
                        h, q, code = self.mem.query(yr)
                        got = pend.pick(q, code, rd)
                        y = yr + got if k is None else y.index_copy(0, k, yr + got)
                    x = x.index_copy(0, few, y.to(x.dtype))
            else:
                y = x + self.passes[min(r, D - 1)]
                for b, blk in enumerate(self.loop, first):
                    y = torch.where(on, blk.step(y, cis, win.held(b, r, active)), y)
                win.ran(r)
                shut = None if not (r and c.mem_gate) or bare else self._read_gate(y)  # (E2) at a pass after the first: who reads
                if not bare and (shut is None or shut.any()):
                    h, q, code = self.mem.query(y)
            if few is not None or bare:  # (no overlay: nothing is kept to be written, and nothing is read)
                if bare and few is None:
                    x = torch.where(on, y, x)
            elif r == 0:
                pend.file(h, q, code, real)  # this token's write, kept for the chunk's end
            if few is None and not bare and shut is not None and not shut.any():
                x = torch.where(on, y, x)  # (E2) no stream reads at this pass
            elif few is None and not bare:
                got = pend.read(q, code)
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
                    x = x + self.repoint(h, place, keys, active, aimed=own, here=win.n)
                    if aimed is not None:
                        aimed.append(torch.where(own[0] >= 0, own[0] + origin, -1))
        # Everyone has stopped, or the cap has ended it. The passes a stream did not run see its frozen state, so their keys|values
        # are filed directly, without the attention and MLP work: every stream's passes left as one batch, a call a block.
        row, left = win.unfiled()
        if len(row):
            rest = x.index_select(0, row) + self.passes[left.clamp(max=D - 1), None]  # (stream and pass left, 1, d)
            for b, blk in enumerate(self.loop, first):  # their keys|values alone (`Block.kv`; until 19 November with their queries)
                win.fill(b, row, left, blk.kv(rest, cis))
        if c.coda:  # every stream's final state through the blocks after the loop, its keys|values filed for the tokens after it
            last = first + len(self.loop) + c.coda - 1 if head is False else None  # no logits wanted (a prompt fed): the last block files its keys|values alone
            for b, blk in enumerate(self.coda, first + len(self.loop)):
                if b == last:  # (`keys`, not `kv`: the same numbers as `step` files. Its queries, attention and MLP made only the logits)
                    win.held(b, 0)(blk.keys(x, cis)[1])
                else:
                    x = blk.step(x, cis, win.held(b, 0))
        for got, had in ((said, heard), (aimed, shown)):  # passes skipped because every stream had stopped said nothing: top - 1 a token
            if got is not None and len(got) > had:
                got += [got[-1].new_full(got[-1].shape, -1)] * (top - 1 - (len(got) - had))
        st["pos"] += 1
        if st["pos"] % C == 0:  # chunk full: fold it into the overlay and slide the windows
            pend.end()
            win.slide()  # with both halves full, the chunk just read is the chunk before from here on
        if isinstance(head, torch.Tensor):  # the streams that take the model's next token alone
            return F.linear(self.norm(x.index_select(0, head)), table)[:, 0]
        return F.linear(self.norm(x), table)[:, 0] if head else None

    @torch.no_grad()
    def prefill(self, toks, st, overlay=True):
        """Inference: a run of tokens a stream that the model is given, not ones it says (a prompt, a tool's result), toks
        (B, L), in one call where `step` takes them one at a time with head=False. -> how many of them it took: those before
        the first after which some stream's next token is not given (`given_now`); none without `Config.fed_once`. `step`
        takes the rest.

        Why. With `fed_once` such a token runs pass 0 alone, whatever the halt gate says, and nothing it does at pass 0 reads
        what a token after it does: so a run of them is the prelude, pass 0 of the loop and the coda over L tokens at once, each
        attending to the window up to itself, its memory read the overlay and its chunk's writes before it. A token a call it
        was about a hundred small operations a token (20 November, a review: docs/reviews/2026-11-20-design-perf-3.md, F).
        A run that crosses a chunk's end is taken a chunk's part at a time, the overlay written and the window slid between.
        The same state as `step`'s to rounding (batched products round otherwise; tests/test_core.py holds them in 64 bits)."""
        if not self.c.fed_once or not toks.shape[1]:  # (a run of no tokens: none taken)
            return 0
        once, turn, res = given_run(toks, st)
        n = int(once.all(0).cumprod(0).sum())
        if n:
            st["turn"], st["res"] = turn[:, n - 1].clone(), res[:, n - 1].clone()
        a, C = 0, self.c.chunk
        while a < n:
            b = min(n, a + C - st["pos"] % C)
            self._prefill(toks[:, a:b], st, overlay)
            a = b
        return n

    def _prefill(self, tok, st, overlay):
        """`prefill` for a run inside one chunk: `step`'s work for tokens that run pass 0 alone, in its order."""
        c, first = self.c, len(self.pre)
        (B, L), C, D = tok.shape, c.chunk, c.max_loops
        win = Window(st, B, C, D, c.top, first, len(self.loop), tok.device, L)  # the run's slots in every buffer of the window
        pend = Pending(self.mem, st, C, overlay, c.near)
        cis = rope(st["pos"], L, c.hd, tok.device, grown=True)  # (the table a conversation read as it comes keeps: `rope`)
        x = F.embedding(tok, self.table(read=True))
        for b, blk in enumerate(self.pre):
            x = blk.step(x, cis, win.run(b))
        if c.point:  # what a later pass points at: the prelude's state and its key
            here = F.rms_norm(x, x.shape[-1:])
            win.kept("place", here), win.kept("spot", self.spots(here))
        real = tok != PAD
        st["tokens"] = st["tokens"] + real.sum()
        if "each" in st:
            st["each"][:, 1] += real.sum(1)
        y = x + self.passes[0]
        for b, blk in enumerate(self.loop, first):
            y = blk.step(y, cis, win.run(b))
        if not overlay and not self.mem.slow:  # no overlay and no trained M: every read of the memory is zero, and nothing is written
            x = y
        else:
            h, q, code = self.mem.query(y)
            pend.file_run(h, q, code, real)
            x = y + pend.read_run(q, code)
        st["passes"] = st["passes"] + real.sum()  # (pass 0 of every token: the halt gate's word is not asked, `fed_once` stops them)
        if "each" in st:
            st["each"][:, 0] += real.sum(1)
        P = min(c.top, D + 1)  # the passes of keys|values a loop block keeps for a token (`Window`)
        if P > 1:  # the passes they did not run show their state after pass 0 (`Window.unfiled`, `Window.fill`)
            left = torch.arange(1, P, device=tok.device).clamp(max=D - 1)
            rest = (x[:, None] + self.passes[left][None, :, None]).flatten(0, 1)  # (stream and pass left, L, d)
            for b, blk in enumerate(self.loop, first):
                win.rest(b, blk.kv(rest, cis).unflatten(0, (B, P - 1)))
        if c.coda:  # no logits wanted: the last block files its keys|values alone
            last = first + len(self.loop) + c.coda - 1
            for b, blk in enumerate(self.coda, first + len(self.loop)):
                if b == last:  # (`kv`, without the queries `keys` makes: the same numbers to rounding as `step` files with `keys`)
                    win.run(b)(blk.kv(x, cis))
                else:
                    x = blk.step(x, cis, win.run(b))
        st["pos"] += L
        if st["pos"] % C == 0:  # chunk full: fold it into the overlay and slide the windows
            pend.end()
            win.slide()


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
