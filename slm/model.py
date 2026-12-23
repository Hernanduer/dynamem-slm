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
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from .layers import MoEMLP, RMSNorm, SplitCondGates, _kv_pack_kernels, _mlp_kernels, _moe_kernels, _thin_sdpa_kernels, block_mask_2chunk, block_mask_2chunk_doc, varlen_mask_2chunk_doc, wide
from .layers import QK_TOP, Block, relu2, rope  # (moved: all still importable from here)
from .head import HEAD, SOFT, _CAST_CACHE, _Head, _ce, _soft, cast_table_cached, head_cast_target  # (the same objects: `compile_conv` and train.py set their entries)
from .memory import Pending
from .memory import kernels, on_triton
from .memory import BLOCK, LexEntOverlay, Loaded, Overlay, _Lay, _Pairs, _Shared, _Top, compact_sets, exact, nearby_rows_scatter, nearby_rows_scatter_heads  # (moved: all still importable from here)
from .objectives import POINT_CE, Passes, _point_ce_smooth, objective, targets
from .tok import ASST, BOS, BYTES, END, EOT, ERR, PAD, RES, THINK, USER, VOCAB, Vocab
from .cache import Window
from .decode import DecodeMixin

_SPAN_KERNELS = None
_MHC_KERNELS = None
_AIM_KERNELS = None
_STEP_KERNELS = None
_ROWS_SDPA_KERNELS = None


def _rows_sdpa_kernels():
    global _ROWS_SDPA_KERNELS
    if _ROWS_SDPA_KERNELS is None:
        try:
            from . import rows_sdpa_kernel
        except ImportError:
            rows_sdpa_kernel = False
        _ROWS_SDPA_KERNELS = rows_sdpa_kernel
    return _ROWS_SDPA_KERNELS or None


def _span_kernels():
    global _SPAN_KERNELS
    if _SPAN_KERNELS is None:
        try:
            from . import span_kernel
        except ImportError:
            span_kernel = False
        _SPAN_KERNELS = span_kernel
    return _SPAN_KERNELS or None


def _mhc_kernels():
    global _MHC_KERNELS
    if _MHC_KERNELS is None:
        try:
            from . import mhc_kernel
        except ImportError:
            mhc_kernel = False
        _MHC_KERNELS = mhc_kernel
    return _MHC_KERNELS or None


def _aim_kernels():
    global _AIM_KERNELS
    if _AIM_KERNELS is None:
        try:
            from . import aim_kernel
        except ImportError:
            aim_kernel = False
        _AIM_KERNELS = aim_kernel
    return _AIM_KERNELS or None


def _step_kernels():
    global _STEP_KERNELS
    if _STEP_KERNELS is None:
        try:
            from . import step_kernel
        except ImportError:
            step_kernel = False
        _STEP_KERNELS = step_kernel
    return _STEP_KERNELS or None


_BLOCK_AR_KERNELS = None


def _block_ar_kernels():
    global _BLOCK_AR_KERNELS
    if _BLOCK_AR_KERNELS is None:
        try:
            from . import block_ar_kernel
        except ImportError:
            block_ar_kernel = False
        _BLOCK_AR_KERNELS = block_ar_kernel
    return _BLOCK_AR_KERNELS or None


def _low_dtype(t: torch.Tensor) -> torch.dtype:
    """Return bfloat16 under CUDA bf16 autocast (storage-only; math stays fp32 via `wide()`), else `t.dtype`."""
    if t.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16:
        return torch.bfloat16
    return t.dtype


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
    untied_vocab: bool = False  # separate non-base input (`vocab_in`) and output (`vocab`) word idea tables (requires in_proj)
    d_out: int = 0              # decoupled output head width (0 = legacy `d`; >0 adds SwiGLU `d -> d_out` + RMSNorm + `d_out`-wide output table)
    out_bias: bool = False      # per-token scalar output logit bias (`emb_bias` base + `vocab_bias` non-base in `vocab.pt`)
    spell_dim: int = 0          # D320: folded byte/positional-char spelling encoder hidden width added to word ideas (0 = off; 128 = +94,561 base weights)
    spell_out: bool = False     # D320: also project spelling encoder features into output `vocab` (+71,681 base weights at d=dw=384, id_dim=64, spell_dim=128)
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
    lex_min_id: int = 0       # lower bound for LexEntOverlay keys (0 -> VOCAB = 272 for legacy; > 272 skips Band 0 non-lex pieces in Unigram)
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
    # U4b and U2 (docs/reviews/2026-11-19-cot-gemini.md; D164 / N313): off by default, checkpoints keep their own.
    anchor: bool = False        # U4b: each pass starts from x + anchor * x_prelude (+d weights, starts at zero)
    step_drop: float = 0.0      # U2(a): share of intermediate chain steps withheld (not taught, not read back)
    whole_drop: float = 0.0     # N313 #3: share of multi-step chains whose every step is withheld (graded on final answer)
    self_feed: float = 0.0      # U2(b): share of chains reading back their own argmax thought & place (straight-through)
    silent_on: int = 0          # U2(c): silent passes allowed past max_loops without saying a thought (0: off)
    silent_explore: float = 0.0 # U2(c): share of explored produced task tokens forced through all silent_on passes
    # U1-H (N334): observable pass-0 entropy exploration + calm-only PonderNet on open text (off by default).
    ponder_calm: float = 0.0    # PonderNet price (nats/pass) for calm/open-text tokens; 0: off (task halt untouched)
    explore_ent: float = 0.0    # share of open-text tokens with highest pass-0 entropy H(p0) forced through passes 1..HARD_PASSES
    explore_rand: float = 0.0   # share of remaining open-text tokens randomly forced through passes 1..HARD_PASSES (easy calibration)
    pass0_full: int = 0         # 1: rest (story) batches, 2: all calm: pass 0 keeps full token loss weight when going on
    calm_later: float = 0.0     # U1-H2 (N337): weight multiplier on calm passes r>=1 (0: default 1/n share; e.g. 1.0 = full w/w.sum() each)
    # N325: mHC multi-lane loop residuals (1: standard single stream; K>1: S=K-1 private cross-pass scratchpad lanes, exact identity at init).
    lanes: int = 1
    # Loop-3 reasoning upgrades (D183+): all off by default, exact identity warm-start on existing checkpoints.
    halt_best: bool = False     # compare each pass against the best future pass (not ce[-1]); cost-sensitive BCE on calm (no vanishing grad)
    halt_delta: bool = False    # U4c: halt gate sees relative state change (x_r - x_{r-1}) / x_rms and its norm (+d+1 weights, starts at 0)
    step_gate: int = 0          # low-rank channel-wise fixed-point residual gate on r>=1: x + sigmoid(W2(silu(W1(h))))*(x_new - x) (0: off)
    attn_gate: bool = False     # Qwen head-wise sigmoid gate on SDPA output (+5,018 weights, init sigmoid(4.0)=0.982)
    v_res: bool = False         # ResFormer value residuals: mix pre[0] values into pre[1:] and loop[:] (+6 weights, exact 0 at init)
    explore_mode: str = "ent"   # U1-H open-text selection: "ent" = pass-0 entropy H(p0), "p2" = runner-up probability p_(2)
    loop_mid_kv: bool = False   # Align loop[1:] frozen K/V: stopped tokens keep their last loop[i-1] output (mid-loop space) instead of x_frozen+passes[r] (0 weights)
    pre_canon: bool = False     # Prelude-only width-4 causal depthwise conv residual (Allen-Zhu Canon-A, +2*4*d=1,536 weights, exact 0 at init)
    # v4/delib upgrades: off by default, exact 0.0 identity warm-start on existing checkpoints.
    step_gate_dx: bool = False  # update-aware step_gate: also sees rms_norm(x_new - x) (+d*step_gate weights, exact 0 at init)
    calm_focus: bool = False    # calm_later pass r>=1 token loss excludes u1_rand easy calibration tokens & weights by normalized pass-0 p_(2)/H(p0)
    rand_is: float = 0.0        # IS weight cap for u1_rand in calm halt (0 = legacy 20.0 if halt_best else 2.0)
    gate_drop: float = 0.0      # training-only: share of explore_ent open-text tokens bypassing step_gate (alpha=1.0) so loop learns on-manifold refinement
    # v5/reasoning upgrades: off by default, exact 0.0 identity warm-start on existing checkpoints.
    point_mid: bool = False     # span-mean pointer readback: adds mean(place[p0..p1]) * aimed_mid (+d weights, exact 0 at init)
    # v6/arch upgrades: off by default, exact 0.0 identity warm-start on existing checkpoints.
    lane_k: int = 0             # xHC sparse-update mHC: 0 = dense update of all S=lanes-1 lanes; 0 < k < S = top-k sparse write (dense read)
    pass_attn: int = 0          # Pass-AttnRes: low-rank dim R softmax depth attention over x_pre + last 3 passes (+2*d*R+d weights, exact 0 at init)
    # v7/v8 arch upgrades: off by default, exact 0.0 identity warm-start on existing checkpoints.
    point_ctx: bool = False     # ±1 boundary context around pointed span [p0-1, p1+1] (+2*d weights, exact 0.0 at init)
    aim_mlp: int = 0            # nonlinear ReLU^2 residual bottleneck before pointer query `aim` (+2*d*R weights, exact 0.0 at init)
    # v10 pointer positional addressing (DeepSeek MLA-style decoupled relative RoPE + query-conditioned distance bias).
    point_pos: bool = False     # query-conditioned 8-band log+linear relative-distance bias in `SLM.aims` (+16*d+16 weights, exact 0.0 at init)
    point_pos_cap: float = 0.0  # when > 0: zero-mean + `cap * tanh(pb / cap)` + re-center over valid window (eliminates `none` offset & recency runaway)
    point_rope: int = 0         # decoupled relative RoPE on last R dims of `point` keys/queries (0 <= R < point, R even; `none` stays NoPE)
    # v11 start-conditioned end pointer addressing (eliminates runaway 40-150 tok cross-sentence end-pointer jumps while keeping var_if intact).
    point_span: bool = False    # query-conditioned 8-band log+linear span-length bias on `w - first` in `score[:, 1]` (+8*d+8 weights, exact 0.0 at init)
    point_span_mono: bool = False  # v13: non-oscillating multi-scale decaying basis for `aim_span` (+0 extra weights; eliminates Fourier rebound at d=64..128)
    point_vis: bool = False     # v23: 2-channel signed query-conditioned visited-span pointer bias [v_prev, v_hist] (+4*d+4 weights, exact 0.0 at init)
    point_vis_cap: float = 1.0  # v23/v25: tanh soft clamp on `_aim_vis_bias` (1.0 = calibrated tie-breaker cap; 3.0 = legacy E206-E208)
    lex_ent: int = 0            # v14: pre-loop signed-CountSketch lexical entity overlay size K (0 = off; 1024 -> +37,444 base weights, exact 0.0 at init)
    lex_eta_min: float = 0.0    # minimum LexEntOverlay write step gain in [0, 1): gain = eta_min + (2 - eta_min)*sigmoid(eta) (+0 weights)
    retro_bind: int = 0         # v17 (D230): causal retrospective pointer-gathered dM binder head dim (0 = off; 64 -> +55,617 base weights)
    retro_heads: int = 1        # v18 (D235): number of independent retrospective pointer heads (1 = v17 default; 2 x 64 -> +55,617 over v17)
    mem_read_heads: int = 1     # v19: parallel dM read query heads (1 = default; 2 = +q_extra/+o_extra decoupled read head, zero write gate)
    set_decay: float = 0.0      # fraction decayed from dM right before adding each loaded memory set via <load>: dM <- (1 - set_decay)*dM + set (+0 weights)
    mem_decay: float = 0.0      # per-chunk decay fraction applied to dM right before consolidating a conversation chunk (static write_set untouched; +0 weights)
    lex_decay: float = 0.0      # per-chunk decay fraction applied to LexEntOverlay.dM right before folding chunk s-2 (+0 weights)
    # 2026 residual-handling upgrades (off/default by default -> exact 0.0 backward compatibility):
    pass_attn_heads: int = 1    # MHAR (arXiv:2607.27230): H per-subspace depth-attention heads in Pass-AttnRes / Loopback / InfiLoop (+0 weights)
    infiloop: bool = False      # InfiLoop (Oct 2026): O(d) streaming decayed attention residual replacing 4-slot phist ring
    loopback: bool = False      # Loopback (arXiv:2611.07226): delta-decoupled depth attention over norm(delta) with geometric decay + prelude bias
    simple_hc: bool = False     # SimpleHC (arXiv:2611.05984): Sinkhorn-free mHC (identity lane persistence + sparse write/read gates, no SxS mixing)
    mem_pre_loop: bool = False  # D293: move Overlay (dM) read & pass-0 write to entrance of loop[0] and drop within-chunk near (+0 weights)
    # PreTrainBench upgrades (off by default -> exact 0.0 backward compatibility):
    block_attn_res: bool = False  # Moonshot Block AttnRes across pre blocks and coda blocks (+(n_pre+coda)*d weights, zero-init)
    moe_experts: int = 0          # Sparse ReLU^2 MoE routed experts in pre[1:] & coda[:] (0: off)
    moe_top_k: int = 2            # routed experts active per token
    moe_dim: int = 512            # hidden width per routed expert
    moe_shared: int = 512         # always-on shared expert hidden width (0: no shared expert)
    moe_pre0: bool = False        # if True also make pre[0] MoE (default False keeps pre[0] dense like Gemini 4 Neon)
    moe_loop: bool = False        # if True also make loop[:] MoE blocks when moe_experts > 0 (Inkling-style per-pass re-routing)
    loop_split_gates: int = 0     # Inkling-style low-rank split cross-pass conditioning gates (Q, K, V, MLP) on loop passes r >= 1 (0: off)
    loop_mid_mlp_only: bool = False  # make middle loop block (loop[n_loop//2], n_loop>=3) MLP-only on passes r >= 1 (full Attn+MoE on pass 0)
    loop0_frozen_kv: bool = False    # freeze stopped tokens' loop[0] KV at pass 0 (like loop_mid_kv for loop[1:]): eliminates loop[0] stopped-token KV across passes & prefill/step fills (+0w)
    loop_deep_experts: int = 0       # dedicate K existing loop MoE experts to deep passes r >= loop_deep_from alongside shared expert with learned mixing (0: off)
    loop_deep_from: int = 8          # first 0-based loop pass index using dedicated deep experts (default: 8)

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
    raw = word if isinstance(word, bytes) else word.encode("utf-8")
    data, j = b"", 0
    while len(data) < 2 * dim:
        data += hashlib.blake2b(ID_SALT + raw + (b"/%d" % j if j else b""), digest_size=64).digest()
        j += 1
    x = [(int.from_bytes(data[2 * i:2 * i + 2], "big") + 0.5) / 32768 - 1 for i in range(dim)]
    n = math.sqrt(sum(v * v for v in x))
    return [v / n for v in x]


def unit_tags(n):
    """Tags (..., dim) from integers n in [0, 65536) as `hash_id` makes them from a hash: x = (n + 0.5) / 32768 - 1, length 1.
    Swap training draws its fresh tags this way, so that nothing in their numbers tells them from a word's own."""
    x = (n.double() + 0.5) / 32768 - 1
    return (x / x.norm(dim=-1, keepdim=True)).float()


_CUTS = {}
_CG_POOLS = {}  # module-level CUDA graph pool handles/streams keyed by device (keeps SLM deepcopy-safe)  # (threshold, device) -> its logit, for a threshold given as a number (`stop_cut`, a token a call)

_TURN, _RESULT = (ASST, USER, EOT, BOS), (ASST, RES, ERR, END, THINK)  # the tokens that open or close a turn's part, a result, or <think> (`fed_next`)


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
    """A result is open after this token, or opens with the next: the last of <asst>/<res>/<err>/<end>/<think> so far (`res`)
    opens a result (<res>/<err>), or this token is the <end> of a call (an <end> closing neither a result nor <think>)."""
    held = lambda t: (t == RES) | (t == ERR)
    return held(res) | ((tok == END) & ~held(before) & (before != THINK))


def _add_stat(st, key, delta):
    """Accumulate scalar counter (`tokens`, `passes`) in-place when already a 0-D tensor on the same device
    so CUDA-graph captured buffer pointers stay valid across turns and `prefill()` calls."""
    cur = st.get(key)
    if torch.is_tensor(cur) and cur.ndim == 0 and not cur.requires_grad:
        if torch.is_tensor(delta):
            if cur.device == delta.device:
                cur.add_(delta.to(cur.dtype))
                return
        else:
            cur.add_(delta)
            return
    st[key] = cur + delta


def given_now(tok, st):
    """`fed_next` a token a call: tok (B,), the state of `SLM.step` (it keeps the last turn and result tokens of each
    stream) -> (B,) bool, True where the next token is given."""
    turn, res = st.get("turn"), st.get("res")
    if turn is None:
        turn, res = torch.full_like(tok, PAD), torch.full_like(tok, PAD)
        st["turn"], st["res"] = turn, res
    before = res.clone()
    new_turn = torch.where(_isin(tok, _TURN), tok, turn)
    new_res = torch.where(_isin(tok, _RESULT), tok, res)
    if turn.shape == new_turn.shape and turn.device == new_turn.device and not turn.requires_grad:
        turn.copy_(new_turn)
        res.copy_(new_res)
    else:
        st["turn"], st["res"] = new_turn, new_res
        turn, res = new_turn, new_res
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


_RANGES = {}


def _arange(start, stop, device):
    """Cached 1D `torch.arange(start, stop, device=device)` for hot decode/beyond index tensors."""
    key = (start, stop, str(device))
    t = _RANGES.get(key)
    if t is None:
        t = torch.arange(start, stop, device=device)
        _RANGES[key] = t
    return t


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


class SpellEncoder(nn.Module):
    """D320: Folded byte / positional-character encoder projecting every vocab piece's exact spelling into idea space.

    Combines:
      1. Exact linear bag-of-bytes sum (linear letter-count features, e.g. 3x 'r' in 'strawberry').
      2. Multiplicative + additive forward/backward positional binding followed by width-3 Conv1d + ReLU^2
         (order-sensitive character/prefix/suffix/trigram spelling features).
      3. Piece byte-length embedding and word-start (Band 2 vs continuation/gap) embedding.

    Folded into `SLM.listed()` and cached in `SLM.table()` at eval/decode -> 0.000 ms decode overhead.
    """
    MAX_LEN = 20
    CHAR_DIM = 32
    LEN_DIM = 32
    WS_DIM = 32

    def __init__(self, idea_dim, spell_dim=128, spell_out=False, out_idea_dim=None):
        super().__init__()
        self.idea_dim = idea_dim
        self.in_idea_dim = idea_dim
        self.out_idea_dim = idea_dim if out_idea_dim is None else out_idea_dim
        self.spell_dim = spell_dim
        self.spell_out = bool(spell_out)
        self.byte_emb = nn.Embedding(257, self.CHAR_DIM, padding_idx=256)
        self.pos_fwd = nn.Parameter(torch.empty(self.MAX_LEN, self.CHAR_DIM))
        self.pos_bwd = nn.Parameter(torch.empty(self.MAX_LEN, self.CHAR_DIM))
        self.conv = nn.Conv1d(self.CHAR_DIM, spell_dim, kernel_size=3, padding=1)
        self.len_emb = nn.Embedding(self.MAX_LEN + 1, self.LEN_DIM)
        self.ws_emb = nn.Embedding(2, self.WS_DIM)
        feat_dim = spell_dim + self.CHAR_DIM + self.LEN_DIM + self.WS_DIM
        self.feat_norm = RMSNorm(feat_dim)
        self.proj_in = nn.Linear(feat_dim, self.in_idea_dim, bias=False)
        self.scale_in = nn.Parameter(torch.tensor(0.02))
        if self.spell_out:
            self.proj_out = nn.Linear(feat_dim, self.out_idea_dim, bias=False)
            self.scale_out = nn.Parameter(torch.tensor(0.02))
        self.quick_body = None  # set by SLM.compile_conv(): compiled static-shape body for full W-row table
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.byte_emb.weight, std=1.0)
        with torch.no_grad():
            self.byte_emb.weight[256].zero_()
        nn.init.normal_(self.pos_fwd, std=0.5)
        nn.init.normal_(self.pos_bwd, std=0.5)
        nn.init.normal_(self.conv.weight, std=1.0 / math.sqrt(3 * self.CHAR_DIM))
        nn.init.zeros_(self.conv.bias)
        nn.init.normal_(self.len_emb.weight, std=0.5)
        nn.init.normal_(self.ws_emb.weight, std=0.5)
        feat_dim = self.proj_in.in_features
        nn.init.normal_(self.proj_in.weight, std=1.0 / math.sqrt(feat_dim))
        if self.spell_out:
            nn.init.normal_(self.proj_out.weight, std=1.0 / math.sqrt(feat_dim))

    def _features_body_full(self, e, word_mask, word_ws, bwd_oh, len_oh):
        """Static-shape `(W, M)` body compiled by `SLM.compile_conv()` into 2 fused Triton kernels."""
        N, M = word_mask.shape
        dt = e.dtype
        m = word_mask.to(dt).unsqueeze(-1)                                 # (N, M, 1)
        pf = self.pos_fwd.to(dt).unsqueeze(0)                              # (1, M, C)
        pb = (bwd_oh.to(dt).view(N * M, M) @ self.pos_bwd.to(dt)).view(N, M, self.CHAR_DIM)
        inv_s = self.MAX_LEN ** -0.5
        bag = (e * m).sum(dim=1) * inv_s                                   # (N, C) exact linear bag-of-bytes
        z = (e * (1.0 + pf + pb) + pf + pb) * m                            # (N, M, C) fwd+bwd positional binding
        z_pad = F.pad(z, (0, 0, 1, 1))
        z3 = torch.cat((z_pad[:, :-2], z, z_pad[:, 2:]), dim=-1)           # (N, M, 3*C)
        w3 = self.conv.weight.permute(0, 2, 1).reshape(self.spell_dim, 3 * self.CHAR_DIM).to(dt)
        h = F.relu(F.linear(z3, w3, self.conv.bias.to(dt))).square()       # (N, M, H)
        pos = (h * m).sum(dim=1) * inv_s                                   # (N, H)
        lf = len_oh.to(dt) @ self.len_emb.weight.to(dt)                    # (N, LEN_DIM)
        w1 = word_ws.to(dt).unsqueeze(-1)
        w_ws = self.ws_emb.weight.to(dt)
        wf = w1 * w_ws[1] + (1.0 - w1) * w_ws[0]                           # (N, WS_DIM)
        return self.feat_norm(torch.cat((pos, bag, lf, wf), dim=-1))

    def features(self, word_bytes, word_bwd, word_mask, word_lens, word_ws,
                 bwd_oh=None, len_oh=None, csr_offs=None, csr_idx=None):
        """(N, M) byte/pos buffers -> (N, feat_dim) RMSNorm'd multi-view spelling representation.
        Zero-atomic Tensor-Core GEMM + optional Triton CSR backward + compiled body on CUDA."""
        N, M = word_bytes.shape
        dt = (torch.get_autocast_dtype("cuda")
              if (word_bytes.is_cuda and torch.is_autocast_enabled("cuda") and self.byte_emb.weight.dtype != torch.float64)
              else self.byte_emb.weight.dtype)
        if csr_offs is not None and on_triton(self.byte_emb.weight) and dt in (torch.bfloat16, torch.float16, torch.float32):
            from .spell_kernel import fast_byte_emb
            e = fast_byte_emb(word_bytes, self.byte_emb.weight, csr_offs, csr_idx, dt)
        else:
            e = self.byte_emb(word_bytes).to(dt)                           # (N, M, C)
        if bwd_oh is not None and len_oh is not None:
            if self.quick_body is not None and self.training and torch.is_grad_enabled() and not torch.compiler.is_compiling():
                return self.quick_body(e, word_mask, word_ws, bwd_oh, len_oh)
            return self._features_body_full(e, word_mask, word_ws, bwd_oh, len_oh)
        return self._features_body_full(
            e, word_mask, word_ws,
            F.one_hot(word_bwd, M).to(dt),
            F.one_hot(word_lens, M + 1).to(dt),
        )

    def project(self, feat, out=False):
        """Project (N, feat_dim) spelling features into word idea space (N, idea_dim)."""
        if out:
            return self.proj_out(feat) * self.scale_out
        return self.proj_in(feat) * self.scale_in


class SLM(DecodeMixin, nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.tok = c, BYTES  # tok: the Vocab whose word list `vocab` holds vectors for
        self._table = {}             # see table()
        assert c.words or not c.small_emb, "small byte vectors are projected by the words' matrices"
        assert not c.id_dim or (c.words and 0 < c.id_dim < c.dw), "a name tag is part of a word's row: give words, and dw above id_dim"
        if c.d_out:
            assert c.d_out > 0 and c.d_out > c.id_dim, "d_out must be positive and exceed id_dim"
            assert c.words and c.small_emb and c.untied_vocab and c.in_proj, "d_out requires words, small_emb, untied_vocab, and in_proj"
        out_w = c.d_out if c.d_out else c.dw
        out_d = c.d_out if c.d_out else c.d
        self.emb = nn.Embedding(c.vocab, c.dw if c.small_emb else c.d)
        if c.d_out:
            self.emb_out = nn.Embedding(c.vocab, c.d_out)
            self.out_fc = nn.Linear(c.d, 2 * c.d_out, bias=False)
            self.out_norm = RMSNorm(c.d_out)
        if c.words:
            assert not c.untied_vocab or c.in_proj, "untied_vocab requires in_proj=True"
            self.vocab = nn.Parameter(torch.randn(c.words, out_w - c.id_dim) / math.sqrt(out_w))  # memory, not base weights; output word ideas (or shared when tied)
            if c.untied_vocab:
                self.vocab_in = nn.Parameter(torch.randn(c.words, c.dw - c.id_dim) / math.sqrt(c.dw))  # memory, not base weights; input word ideas
            if c.id_dim:
                # The name tags: made from the word list's spelling whenever the model is given one (`tok`), never saved. Their
                # length is fixed (`Config.id_scale`): a buffer, saved with the weights and not trained, so that a checkpoint
                # of the tests that learned it as a weight (code-sp: 0.0773) loads with its own.
                self.register_buffer("word_ids", torch.zeros(c.words, c.id_dim), persistent=False)
                self.register_buffer("id_scale", torch.tensor(float(c.id_scale)))
            if c.spell_dim:
                assert c.spell_dim > 0 and (c.in_proj or c.spell_out), "spell_dim > 0 requires words and in_proj (or spell_out)"
                self.spell = SpellEncoder(c.dw - c.id_dim, spell_dim=c.spell_dim, spell_out=c.spell_out, out_idea_dim=out_w - c.id_dim)
                self.register_buffer("word_bytes", torch.full((c.words, SpellEncoder.MAX_LEN), 256, dtype=torch.long), persistent=False)
                self.register_buffer("word_bwd", torch.zeros((c.words, SpellEncoder.MAX_LEN), dtype=torch.long), persistent=False)
                self.register_buffer("word_mask", torch.zeros((c.words, SpellEncoder.MAX_LEN), dtype=torch.float32), persistent=False)
                self.register_buffer("word_lens", torch.zeros(c.words, dtype=torch.long), persistent=False)
                self.register_buffer("word_ws", torch.zeros(c.words, dtype=torch.long), persistent=False)
                self.register_buffer("_word_bwd_oh", torch.zeros((c.words, SpellEncoder.MAX_LEN, SpellEncoder.MAX_LEN), dtype=torch.bfloat16), persistent=False)
                self.register_buffer("_word_len_oh", torch.zeros((c.words, SpellEncoder.MAX_LEN + 1), dtype=torch.bfloat16), persistent=False)
                self.register_buffer("_spell_csr_offs", torch.zeros(257, dtype=torch.int32), persistent=False)
                self.register_buffer("_spell_csr_idx", torch.zeros(c.words * SpellEncoder.MAX_LEN, dtype=torch.int32), persistent=False)
            else:
                assert not c.spell_out, "spell_out requires spell_dim > 0"
            self.word = nn.Linear(out_w, out_d, bias=False)
            if c.in_proj:
                self.word_in = nn.Linear(c.dw, c.d, bias=False)
        else:
            assert not c.spell_dim and not c.spell_out, "spell_dim/spell_out require c.words > 0"
        if c.out_bias:
            self.emb_bias = nn.Parameter(torch.zeros(c.vocab))
            if c.words:
                self.vocab_bias = nn.Parameter(torch.zeros(c.words))  # memory, not base weights; per-word unigram logit bias
        self.pre = nn.ModuleList(Block(c, "pre", v_res=c.v_res and i > 0, use_moe=bool(c.moe_experts and (i > 0 or c.moe_pre0))) for i in range(c.n_pre))
        assert c.loop_split_gates >= 0, "loop_split_gates must be >= 0"
        assert not c.loop_mid_mlp_only or c.n_loop >= 3, "loop_mid_mlp_only requires n_loop >= 3"
        assert not c.loop0_frozen_kv or c.loop_mid_kv, "loop0_frozen_kv requires loop_mid_kv=True"
        assert c.loop_deep_experts >= 0, "loop_deep_experts must be >= 0"
        if c.loop_deep_experts > 0:
            assert c.moe_experts > 0 and c.moe_loop, "loop_deep_experts requires moe_experts > 0 and moe_loop=True"
            assert c.moe_experts - c.loop_deep_experts >= c.moe_top_k, "moe_experts - loop_deep_experts must be >= moe_top_k"
            assert c.loop_deep_from >= 1, "loop_deep_from must be >= 1"
        _mid_mlp = c.n_loop // 2 if (c.loop_mid_mlp_only and c.n_loop >= 3) else -1
        self.loop = nn.ModuleList(
            Block(
                c, "loop", v_res=c.v_res,
                use_moe=bool(c.moe_experts and c.moe_loop),
                split_gates=c.loop_split_gates,
                deep_experts=(c.loop_deep_experts if (c.moe_experts and c.moe_loop) else 0),
                split_gates_mlp_only=(i == _mid_mlp),
            )
            for i in range(c.n_loop)
        )
        if c.coda:  # (a model without a coda builds as it did)
            self.coda = nn.ModuleList(Block(c, "coda", use_moe=bool(c.moe_experts)) for _ in range(c.coda))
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
            inv_order = torch.stack([self.order[k].argsort() for k in range(c.slots)])
            inv_flip = torch.stack([self.flip[k][inv_order[k]] for k in range(c.slots)])
            self.register_buffer("_inv_order", inv_order, persistent=False)
            self.register_buffer("_inv_flip", inv_flip, persistent=False)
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
                assert 0 <= c.point_rope < c.point and c.point_rope % 2 == 0, "point_rope must be even and in [0, point)"
                self.none = nn.Parameter(torch.zeros(c.point - c.point_rope))
            else:
                assert 0 <= c.point_rope <= c.point and c.point_rope % 2 == 0, "point_rope must be even and in [0, point]"
            if c.point_rope:
                d_idx = torch.arange(2 * c.chunk, dtype=torch.float32)
                freqs = 1.0 / (10000.0 ** (torch.arange(0, c.point_rope, 2, dtype=torch.float32) / c.point_rope))
                ang = -d_idx[:, None] * freqs[None, :]  # <R(t) q, R(w) k> = <q, R(-(t-w)) k>
                self.register_buffer("_pt_cos", torch.cos(ang), persistent=False)
                self.register_buffer("_pt_sin", torch.sin(ang), persistent=False)
            if c.point_pos:  # query-conditioned 8-band relative-distance bias in SLM.aims (exact 0.0 at init)
                assert c.point_pos_cap >= 0.0, "point_pos_cap must be >= 0"
                self.aim_pos = nn.Linear(c.d, 16, bias=True)
                nn.init.zeros_(self.aim_pos.weight)
                nn.init.zeros_(self.aim_pos.bias)
            if c.point_span:  # v11: query-conditioned 8-band span-length bias on `w - first` in `score[:, 1]` (exact 0.0 at init)
                assert c.point_pos_cap >= 0.0, "point_pos_cap must be >= 0"
                self.aim_span = nn.Linear(c.d, 8, bias=True)
                nn.init.zeros_(self.aim_span.weight)
                nn.init.zeros_(self.aim_span.bias)
            if c.point_vis:  # v23: 2-channel signed query-conditioned visited-span pointer bias [v_prev, v_hist] (exact 0.0 at init)
                self.aim_vis = nn.Linear(c.d, 4, bias=True)
                nn.init.zeros_(self.aim_vis.weight)
                nn.init.zeros_(self.aim_vis.bias)
            if c.point_pos or c.point_span:
                d_idx = torch.arange(2 * c.chunk, dtype=torch.float32)
                d_lin = d_idx / float(2 * c.chunk)
                d_log = torch.log1p(d_idx) / math.log(2 * c.chunk + 1.0)
                bands = [d_lin, d_log]
                for k in (1, 2, 3):
                    a_b = math.pi * k * d_log
                    bands.append(torch.cos(a_b))
                    bands.append(torch.sin(a_b))
                self.register_buffer("_pt_pos_basis", torch.stack(bands, -1), persistent=False)  # (2C, 8)
            if c.point_span and c.point_span_mono:
                # v13b smooth centered multi-scale monotonic span basis (8 channels, +0 extra weights):
                # 6 smooth exponential decays (tau=1.0, 2.5, 6, 16, 48, 144) + log & linear slopes,
                # mapped to [-0.75, +0.75] so row norms & SVD conditioning match Fourier without oscillation or a d==0 spike.
                d_idx = torch.arange(2 * c.chunk, dtype=torch.float32)
                d_lin = d_idx / float(2 * c.chunk)
                d_log = torch.log1p(d_idx) / math.log(2 * c.chunk + 1.0)
                span_bands = [
                    0.75 * (2.0 * torch.exp(-d_idx / tau) - 1.0)
                    for tau in (1.0, 2.5, 6.0, 16.0, 48.0, 144.0)
                ] + [
                    0.75 * (2.0 * d_log - 1.0),
                    0.75 * (2.0 * d_lin - 1.0),
                ]
                self.register_buffer("_pt_span_basis", torch.stack(span_bands, -1), persistent=False)  # (2C, 8)
            assert not c.point_span_mono or c.point_span, "point_span_mono requires point_span=True"
            self.aimed = nn.Parameter(torch.zeros(2, c.d))      # how strongly each unit takes the states at those two tokens; starts at nothing
            if c.point_mid:  # v5: span-mean pointer readback over [p0..p1] (+d weights, exact 0.0 at init)
                self.aimed_mid = nn.Parameter(torch.zeros(c.d))
            if c.point_ctx:  # v7: ±1 causal boundary context around pointed span (+2*d weights, exact 0.0 at init)
                self.aimed_ctx = nn.Parameter(torch.zeros(2, c.d))
            if c.qk_norm:  # `qk_norm`: gains for the pointer's queries and keys, and one scale for its scores (it starts at 4: 4 * sqrt(point) at most)
                self.aim_gain, self.spot_gain = nn.Parameter(torch.ones(c.point)), nn.Parameter(torch.ones(c.point))
                self.aim_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        else:
            assert not c.point_mid, "point_mid requires point > 0"
            assert not c.point_ctx, "point_ctx requires point > 0"
            assert not c.point_vis, "point_vis requires point > 0"
            assert not c.point_pos and not c.point_rope and not c.point_pos_cap and not c.point_span, "point_pos/point_span/point_pos_cap/point_rope require point > 0"
        assert c.expand or not c.near, "the read inside a chunk is written for expanded keys"
        assert not (c.mem_pre_loop and c.near), "mem_pre_loop moves dM read/write before loop[0] and drops within-chunk near"
        depth = c.n_pre + c.coda + c.n_loop * c.max_loops
        for name, p in self.named_parameters():
            if (p.ndim == 2
                    and name not in ("mem.M", "passes", "vocab", "vocab_in", "fed", "aimed", "aimed_ctx", "aim_pos.weight", "aim_span.weight", "aim_vis.weight")
                    and not name.startswith("spell.")
                    and not name.endswith((".sg.m_up.weight",))):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * depth) if name.endswith(("proj.weight", "out.weight")) else 0.02)
            elif p.ndim == 3 and name.endswith(("moe.w_fc", "moe.w_out", "moe.w_fc_deep", "moe.w_out_deep")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * depth) if name.endswith(("moe.w_out", "moe.w_out_deep")) else 0.02)
        nn.init.zeros_(self.halt.weight)
        if c.small_emb:  # as the words' vectors start: the projection then gives both the size a full-width vector starts with
            nn.init.normal_(self.emb.weight, std=1 / math.sqrt(c.dw))
        if c.d_out:
            nn.init.normal_(self.emb_out.weight, std=1 / math.sqrt(c.d_out))
            nn.init.normal_(self.word.weight, std=0.02 * math.sqrt(c.d / c.d_out))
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
        if c.anchor:  # (U4b) how much of the prelude's state each pass starts from: starts at nothing (no-op at init)
            self.anchor = nn.Parameter(torch.zeros(c.d))
        if c.lanes > 1:  # (N325) mHC multi-lane loop residuals: S = lanes - 1 private cross-pass scratchpad lanes
            S = c.lanes - 1
            assert c.lane_k == 0 or 0 < c.lane_k < S, f"lane_k ({c.lane_k}) must be 0 or in 1..{S - 1}"
            self.mhc_in = nn.Parameter(torch.zeros(S, c.d))  # starts at 0 -> exact 0.0 identity warm-start on x
            g = torch.Generator().manual_seed(0x4D4843)
            self.mhc_out = nn.Parameter((torch.randint(0, 2, (S, c.d), generator=g) * 2 - 1).float() * 0.25)
            if c.simple_hc:  # SimpleHC (arXiv:2611.05984): identity persistence (M=I), learned read/write gates only
                self.mhc_gate = nn.Linear(c.d, 2 * S)  # [g_in (S), g_w (S)]
                nn.init.zeros_(self.mhc_gate.weight)
                nn.init.zeros_(self.mhc_gate.bias)
            else:
                self.mhc_gate = nn.Linear(c.d, S + S + S * S)  # [g_in (S), g_w (S), H_res (S*S)]
                nn.init.zeros_(self.mhc_gate.weight)
                bias = torch.zeros(S + S + S * S)
                bias[2 * S:] = (2.0 * torch.eye(S)).flatten()  # near-identity doubly-stochastic init with live gradient
                self.mhc_gate.bias.data.copy_(bias)
            if S <= 16:
                idx_s = torch.arange(S)
                self.register_buffer("_mhc_tie", idx_s[None, None, :] < idx_s[None, :, None], persistent=False)
        else:
            assert c.lane_k == 0 and not c.simple_hc, "lane_k and simple_hc require lanes > 1"
        assert c.pass_attn_heads >= 1 and c.d % c.pass_attn_heads == 0, "pass_attn_heads must be >= 1 and divide d"
        assert not (c.infiloop and c.loopback), "infiloop and loopback are mutually exclusive"
        assert not (c.infiloop and c.pass_attn), "infiloop replaces pass_attn (set pass_attn=0 with infiloop=True)"
        assert not c.loopback or c.pass_attn > 0, "loopback requires pass_attn > 0"
        if c.infiloop:  # InfiLoop (Oct 2026): exact O(d) streaming decayed attention residual across arbitrary loop depths
            nh = c.pass_attn_heads
            self.infiloop_s = nn.Linear(c.d, nh)
            nn.init.normal_(self.infiloop_s.weight, std=0.02)
            nn.init.zeros_(self.infiloop_s.bias)
            self.infiloop_r = nn.Linear(c.d, nh)
            nn.init.zeros_(self.infiloop_r.weight)
            nn.init.zeros_(self.infiloop_r.bias)
            self.infiloop_decay = nn.Parameter(torch.full((nh,), -1.5))  # -softplus(-1.5) ~= -0.20 per-pass log-decay
            self.ares_out = nn.Parameter(torch.zeros(c.d))  # exact 0.0 identity warm-start
        if c.pass_attn:  # v6/MHAR/Loopback: low-rank depth attention over [x_pre, last 3 passes/deltas]
            assert c.pass_attn > 0 and c.pass_attn % c.pass_attn_heads == 0, "pass_attn must be positive and divisible by pass_attn_heads"
            self.ares_q = nn.Linear(c.d, c.pass_attn, bias=False)
            self.ares_k = nn.Linear(c.d, c.pass_attn, bias=False)
            nn.init.normal_(self.ares_q.weight, std=0.02)
            nn.init.normal_(self.ares_k.weight, std=0.02)
            self.ares_out = nn.Parameter(torch.zeros(c.d))  # exact 0.0 identity warm-start
            H = self.PASS_HIST
            idx_h = torch.arange(H)
            r_h = torch.arange(H)[:, None]
            self.register_buffer("_phist_masks", (idx_h[None, :] == 0) | (idx_h[None, :] >= H - r_h), persistent=False)
            if c.loopback:  # Loopback (arXiv:2611.07226): separated prelude strength + geometric recency decay over deltas
                nh = c.pass_attn_heads
                self.lb_pre = nn.Parameter(torch.zeros(nh))
                self.lb_decay = nn.Parameter(torch.full((nh,), -1.5))
                ages = torch.tensor([0.0] + [float(H - 1 - i) for i in range(1, H)], dtype=torch.float32)
                pre_m = torch.tensor([1.0] + [0.0] * (H - 1), dtype=torch.float32)
                self.register_buffer("_lb_ages", ages, persistent=False)
                self.register_buffer("_lb_pre_mask", pre_m, persistent=False)
        if c.aim_mlp:  # v8: nonlinear ReLU^2 residual MLP before pointer query `aim` (+2*d*R weights, exact 0.0 at init)
            assert c.point > 0 and c.aim_mlp > 0, "aim_mlp requires point > 0 and aim_mlp > 0"
            self.aim_up = nn.Linear(c.d, c.aim_mlp, bias=False)
            self.aim_down = nn.Linear(c.aim_mlp, c.d, bias=False)
            nn.init.normal_(self.aim_up.weight, std=0.02)
            nn.init.zeros_(self.aim_down.weight)
        if c.halt_delta:  # (U4c) convergence-aware halt: sees relative state change (x_r - x_{r-1})/x_rms and its RMS magnitude (exact 0 at init)
            self.halt_delta = nn.Linear(c.d, 1, bias=False)
            self.halt_mag = nn.Linear(1, 1, bias=False)
            nn.init.zeros_(self.halt_delta.weight)
            nn.init.zeros_(self.halt_mag.weight)
        if c.step_gate:  # low-rank fixed-point residual update gate on passes r>=1 (sigmoid(3.0)=0.953 at init, live gradient)
            self.step_down = nn.Linear(c.d, c.step_gate, bias=False)
            self.step_up = nn.Linear(c.step_gate, c.d, bias=True)
            nn.init.normal_(self.step_down.weight, std=0.02)
            nn.init.zeros_(self.step_up.weight)
            nn.init.constant_(self.step_up.bias, 3.0)
            if c.step_gate_dx:  # update-aware step_gate: sees normalized candidate delta rms_norm(x_new - x) (exact 0 at init)
                self.step_dx = nn.Linear(c.d, c.step_gate, bias=False)
                nn.init.zeros_(self.step_dx.weight)
        else:
            assert not c.step_gate_dx, "step_gate_dx requires step_gate > 0"
        if c.attn_gate:  # Qwen head-wise attention gate: near-identity init (sigmoid(4.0)=0.982) for seamless checkpoint warm-start
            for blk in (*self.pre, *self.loop, *(self.coda if c.coda else ())):
                nn.init.zeros_(blk.agate.weight)
                nn.init.constant_(blk.agate.bias, 4.0)
        if c.lex_ent:  # v14: pre-loop signed-CountSketch lexical entity overlay (made last so base weight init/RNG stay untouched, o_ent = 0.0)
            self.lex_ent = LexEntOverlay(c.d, c.dv, K=c.lex_ent, decay=c.lex_decay, vocab_lo=c.lex_min_id or VOCAB, eta_min=c.lex_eta_min)
        self._lex_active = True  # v15: set False during Stage 1 (--lex-ent-stage2) to prevent story-only drift before LONG_OOW activates
        if c.block_attn_res:  # Moonshot Block AttnRes across pre blocks and coda blocks (zero-init pseudo-queries)
            if len(self.pre):
                self.pre_ar_q = nn.Parameter(torch.zeros(len(self.pre), c.d))
            if c.coda:
                self.coda_ar_q = nn.Parameter(torch.zeros(c.coda, c.d))

    @staticmethod
    def _block_ar(vs, q):
        """Moonshot Block Attention Residual over prior block deltas `vs` (list of M tensors `(..., d)`) with query `q (d,)`.
        Uses single-pass register-resident Triton kernel (`slm::block_ar{2,3,4}_fwd`) on CUDA for M in {2,3,4},
        eliminating FP32 intermediate materializations and multi-pass reads."""
        if len(vs) in (2, 3, 4) and on_triton(vs[-1]):
            bk = _block_ar_kernels()
            if bk is not None and bk.can_triton_block_ar(vs, q):
                return bk.block_ar_triton(vs, q)
        dt = vs[-1].dtype
        qf = wide(q)
        logits = []
        for v in vs:
            vf = wide(v)
            rms_inv = torch.rsqrt(vf.square().mean(dim=-1) + 1e-6)
            logits.append((vf * qf).sum(dim=-1) * rms_inv)
        w = torch.softmax(torch.stack(logits, dim=-1), dim=-1).to(dt)
        out = w[..., 0:1] * vs[0].to(dt)
        for j in range(1, len(vs)):
            out = out + w[..., j:j + 1] * vs[j].to(dt)
        return out

    def _mid_mlp_idx(self) -> int:
        """Index of middle loop block run MLP-only on passes `r >= 1`, or `-1` when disabled."""
        return len(self.loop) // 2 if (self.c.loop_mid_mlp_only and len(self.loop) >= 3) else -1

    def _is_deep_pass(self, r: int) -> bool:
        """True when loop pass `r` activates the dedicated deep loop MoE experts (`r >= loop_deep_from`)."""
        return bool(self.c.loop_deep_experts > 0 and r >= self.c.loop_deep_from)

    def _sg_msg(self, hn, begin, x, lift, on=None):
        """Cross-pass conditioning vector for `SplitCondGates` on loop passes r >= 1.
        RMS-normalized so unnormalized mHC/loopback deltas in `(begin - x)` cannot feed back
        into `ReLU^2` MoE across passes (`x -> x^2` blowup). Exact 0.0 on stopped (`~on`)
        tokens so bias-free gates preserve frozen-KV parity."""
        msg = hn + (begin - x) + (lift - self.passes[0])
        msg = F.rms_norm(wide(msg), (msg.shape[-1],), eps=1e-6)
        if on is not None:
            msg = torch.where(on, msg, 0)
        return msg.to(begin.dtype)

    @torch.no_grad()
    def _sync_moe_casts(self, dev):
        """Refresh persistent BF16/FP16 MoE expert weight shadow buffers once per optimizer step via 1 batched copy."""
        if not self.c.moe_experts or torch.compiler.is_compiling():
            return
        if not (isinstance(dev, torch.device) and dev.type == "cuda"):
            return
        if torch.cuda.is_current_stream_capturing():
            return
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        if dt is None:
            return
        mods = getattr(self, "_moe_mods", None)
        if mods is None:
            mods = self._moe_mods = [m for m in self.modules() if isinstance(m, MoEMLP)]
        dsts, srcs, dirty = [], [], []
        for m in mods:
            if not m.w_fc.is_cuda or dt not in (torch.bfloat16, torch.float16) or m.w_fc.dtype == dt:
                m._w_fc_cast = m._w_out_cast = m._w_cast_ver = None
                continue
            ver = (m.w_fc._version, m.w_fc.data_ptr(), m.w_out._version, m.w_out.data_ptr(), dt)
            if m._w_cast_ver == ver and m._w_fc_cast is not None and m._w_out_cast is not None:
                continue
            if (m._w_fc_cast is None or m._w_fc_cast.shape != m.w_fc.shape
                    or m._w_fc_cast.dtype != dt or m._w_fc_cast.device != m.w_fc.device):
                m._w_fc_cast = torch.empty_like(m.w_fc, dtype=dt)
                m._w_out_cast = torch.empty_like(m.w_out, dtype=dt)
            dsts.append(m._w_fc_cast); srcs.append(m.w_fc)
            dsts.append(m._w_out_cast); srcs.append(m.w_out)
            dirty.append((m, ver))
        if dsts:
            if len(dsts) > 1:
                torch._foreach_copy_(dsts, srcs)
            else:
                dsts[0].copy_(srcs[0])
            for m, ver in dirty:
                m._w_cast_ver = ver

    @torch.no_grad()
    def update_moe_biases(self, rate=1e-3):
        """Auxiliary-loss-free MoE load balancing (DeepSeek-V3 / Gemini 4 Neon): 1-launch batched Triton update per expert count on CUDA."""
        mods = getattr(self, "_moe_mods", None)
        if mods is None:
            mods = self._moe_mods = [m for m in self.modules() if isinstance(m, MoEMLP)]
        if not mods:
            return
        from .layers import _moe_kernels
        mk = _moe_kernels()
        if mk is not None and all(m.router_bias.is_cuda and m.router_bias.dtype == torch.float32 and m._moe_load.dtype == torch.float32 and m.n_experts <= 16 for m in mods):
            by_e = {}
            for m in mods:
                by_e.setdefault(m.n_experts, []).append(m)
            cache = getattr(self, "_moe_bias_ptrs_by_e", None)
            if cache is None:
                cache = self._moe_bias_ptrs_by_e = {}
            _inc_ver = getattr(torch._C, "_increment_version", None)
            for E, grp in by_e.items():
                sig = tuple((m.router_bias.data_ptr(), m._moe_load.data_ptr()) for m in grp)
                ent = cache.get(E)
                if ent is None or ent[0] != sig:
                    dev = grp[0].router_bias.device
                    bp = torch.tensor([m.router_bias.data_ptr() for m in grp], device=dev, dtype=torch.int64)
                    lp = torch.tensor([m._moe_load.data_ptr() for m in grp], device=dev, dtype=torch.int64)
                    ent = cache[E] = (sig, bp, lp)
                mk.update_moe_biases_batched(ent[1], ent[2], len(grp), E, float(rate))
            if _inc_ver is not None:
                _inc_ver([t for m in mods for t in (m.router_bias, m._moe_load)])
            return
        for m in mods:
            tot = m._moe_load.sum()
            has = (tot > 0).to(m.router_bias.dtype)
            frac = m._moe_load / tot.clamp(min=1.0)
            m.router_bias.add_(torch.sign((1.0 / m.n_experts) - frac) * has, alpha=rate)
            m.router_bias.sub_(m.router_bias.mean()).clamp_(-2.0, 2.0)
            m._moe_load.zero_()

    @torch.no_grad()
    def moe_bias_summary(self):
        """Compact summary of router bias range across MoE layers (for eval telemetry)."""
        bs = [m.router_bias.detach().abs().max().item() for m in self.modules() if isinstance(m, MoEMLP)]
        return (max(bs) if bs else 0.0), len(bs)

    @property
    def tok(self):
        return self._tok

    @tok.setter
    def tok(self, value):
        """The word list. With `id_dim` giving the model its word list makes the words' name tags (`hash_id`),
        and with `spell_dim` builds the non-persistent per-piece UTF-8 byte/position buffers for `SpellEncoder`."""
        self._tok = value
        if self.c.id_dim and len(value):
            assert len(value) == self.c.words, f"{len(value)} words for a table of {self.c.words}"
            with torch.no_grad():
                self.word_ids.copy_(torch.tensor([hash_id(value.hash_key(i), self.c.id_dim) for i in range(len(value))], dtype=torch.float32))
        if self.c.spell_dim and len(value):
            assert len(value) == self.c.words, f"{len(value)} words for a table of {self.c.words}"
            self._fill_spell_buffers(value)

    def _fill_spell_buffers(self, value):
        """Populate non-persistent `(word_bytes, word_bwd, word_mask, word_lens, word_ws)` from `Vocab` `value`."""
        M = SpellEncoder.MAX_LEN
        n = len(value)
        is_u = getattr(value, "is_unigram", False)
        w_lo = value.word_min_id if is_u else VOCAB
        raws = value.pieces if is_u else [w.encode("utf-8") for w in value.words]
        non_ws = () if is_u else (set(value.ending) | set(value.symbol))
        wb_l = [[256] * M for _ in range(n)]
        bwd_l = [[0] * M for _ in range(n)]
        msk_l = [[0.0] * M for _ in range(n)]
        wlen_l = [0] * n
        wws_l = [0] * n
        for i, raw in enumerate(raws):
            if len(raw) > M:
                raw = raw[:12] + raw[-(M - 12):]
            L = len(raw)
            if L:
                row_b = wb_l[i]
                row_r = bwd_l[i]
                row_m = msk_l[i]
                for t in range(L):
                    row_b[t] = raw[t]
                    row_r[t] = L - 1 - t
                    row_m[t] = 1.0
            wlen_l[i] = L
            if (is_u and VOCAB + i >= w_lo) or (not is_u and (VOCAB + i) not in non_ws):
                wws_l[i] = 1
        with torch.no_grad():
            wb_t = torch.tensor(wb_l, dtype=torch.long)
            bwd_t = torch.tensor(bwd_l, dtype=torch.long)
            msk_t = torch.tensor(msk_l, dtype=torch.float32)
            wlen_t = torch.tensor(wlen_l, dtype=torch.long)
            wws_t = torch.tensor(wws_l, dtype=torch.long)
            self.word_bytes.copy_(wb_t)
            self.word_bwd.copy_(bwd_t)
            self.word_mask.copy_(msk_t)
            self.word_lens.copy_(wlen_t)
            self.word_ws.copy_(wws_t)
            self._word_bwd_oh.copy_((F.one_hot(bwd_t, M).float() * msk_t.unsqueeze(-1)).to(torch.bfloat16))
            self._word_len_oh.copy_(F.one_hot(wlen_t, M + 1).to(torch.bfloat16))
            wb_flat = wb_t.view(-1)
            valid_pos = (wb_flat < 256).nonzero(as_tuple=False).view(-1)
            valid_b = wb_flat[valid_pos]
            order = torch.argsort(valid_b, stable=True)
            sorted_b = valid_b[order]
            sorted_pos = valid_pos[order].to(torch.int32)
            counts = torch.bincount(sorted_b, minlength=256)
            offs = torch.zeros(257, dtype=torch.int32)
            offs[1:] = counts.cumsum(0).to(torch.int32)
            self._spell_csr_offs.copy_(offs)
            self._spell_csr_idx.zero_()
            if len(sorted_pos):
                self._spell_csr_idx[:len(sorted_pos)].copy_(sorted_pos)

    def _spell_features(self, rows=None):
        """`(W, F)` or `(K, F)` spelling encoder features; cached once per training micro-step in `self._held`."""
        if rows is None:
            if self._held is not None:
                if "spell_feat" not in self._held:
                    self._held["spell_feat"] = self.spell.features(
                        self.word_bytes, self.word_bwd, self.word_mask, self.word_lens, self.word_ws,
                        bwd_oh=self._word_bwd_oh, len_oh=self._word_len_oh,
                        csr_offs=self._spell_csr_offs, csr_idx=self._spell_csr_idx,
                    )
                return self._held["spell_feat"]
            return self.spell.features(
                self.word_bytes, self.word_bwd, self.word_mask, self.word_lens, self.word_ws,
                bwd_oh=self._word_bwd_oh, len_oh=self._word_len_oh,
                csr_offs=self._spell_csr_offs, csr_idx=self._spell_csr_idx,
            )
        return self.spell.features(
            self.word_bytes[rows], self.word_bwd[rows], self.word_mask[rows], self.word_lens[rows], self.word_ws[rows]
        )

    def spell_delta(self, read=False, rows=None):
        """`(W, idea_dim)` or `(K, idea_dim)` spelling offset for input (`read=True`) or output (`read=False`), or None."""
        if not self.c.spell_dim:
            return None
        if not read and not self.c.spell_out:
            return None
        return self.spell.project(self._spell_features(rows=rows), out=not read)

    def n_params(self):
        """Base weights. The vocabulary table(s) and word logit biases are memory and are not counted (nor are the name
        tags and their length: buffers, made from the spelling and fixed)."""
        return sum(p.numel() for name, p in self.named_parameters() if name not in ("vocab", "vocab_in", "vocab_bias"))

    quick_project_out = None  # set by `compile_conv()`: compiled SwiGLU + RMSNorm output projection body

    def _project_out_act(self, ab):
        a, b = ab.chunk(2, dim=-1)
        return self.out_norm(F.silu(a) * b)

    def project_out(self, h):
        """Map normalized trunk hidden states `(..., d)` -> `(..., d_out)` (identity when `c.d_out == 0`)."""
        if not self.c.d_out:
            return h
        ab = self.out_fc(h)
        if self.quick_project_out is not None and self.training and torch.is_grad_enabled() and not torch.compiler.is_compiling() and ab.ndim == 2 and ab.shape[0] > 1:
            return self.quick_project_out(ab)
        return self._project_out_act(ab)

    def out_bias(self):
        """Per-token output logit bias `(V,)`, or None when `c.out_bias` is False. Cached outside training like `table`."""
        if not self.c.out_bias:
            return None
        if not self.c.words:
            return self.emb_bias
        def build():
            return torch.cat((self.emb_bias, self.vocab_bias))
        if self._held is not None or self.training or torch.is_grad_enabled():
            return build()
        stamp = [(p._version, p.data_ptr(), p.dtype) for p in (self.emb_bias, self.vocab_bias)]
        if self._table.get("out_bias", (None,))[0] != stamp:
            built = build()
            prev = self._table.get("out_bias")
            if (getattr(self, "_table_inplace", False) and prev is not None
                    and prev[1].shape == built.shape and prev[1].dtype == built.dtype and prev[1].device == built.device):
                prev[1].copy_(built)
                self._table["out_bias"] = stamp, prev[1]
            else:
                self._table["out_bias"] = stamp, built
        return self._table["out_bias"][1]

    def _out_bias(self):
        """`out_bias()`, made once a training step (`loss` holds it; swap training's `standing` appends fresh rows)."""
        if not self.c.out_bias:
            return None
        if self._held is None:
            return self.out_bias()
        if "out_bias" not in self._held:
            self._held["out_bias"] = self.out_bias()
        return self._held["out_bias"]

    def listed(self, read=False):
        """The words' own vectors, (words, dw) [or `(words, d_out)` when `not read and c.d_out`]: `vocab` (or `vocab_in`
        when `read and untied_vocab`), plus any D320 `SpellEncoder` spelling offset, followed by each word's name tag times
        `id_scale` when `id_dim > 0`."""
        v = self.vocab_in if (read and self.c.untied_vocab) else self.vocab
        if self.c.spell_dim:
            delta = self.spell_delta(read=read)
            if delta is not None:
                v = v + delta.to(v.dtype)
        if not self.c.id_dim:
            return v
        return torch.cat((v, self.id_scale * self.word_ids.to(v.dtype)), 1)

    def vectors(self, read=False):
        """Every token's own vector with `small_emb`, (V, dw) [or `(V, d_out)` when `not read and c.d_out`]: the bytes
        and protocol tokens, then the words (`listed`). `table` is these through `word` (or `word_in`, to read them)."""
        emb = self.emb.weight if (read or not self.c.d_out) else self.emb_out.weight
        return torch.cat((emb, self.listed(read=read)))

    _held = None  # inside `loss`: the vectors and tables of this step, made once (`table`, `_vectors`)

    def _vectors(self, read=False):
        """`vectors()`, made once a training step (`loss` holds them; swap training's `standing` puts its rows in them)."""
        read = bool(read and (self.c.untied_vocab or self.c.spell_dim or self.c.d_out))
        if self._held is None:
            return self.vectors(read=read)
        key = "vectors_in" if read else "vectors"
        if key not in self._held:
            self._held[key] = self.vectors(read=read)
        return self._held[key]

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
        emb_w = self.emb.weight if (read or not self.c.d_out) else self.emb_out.weight
        def build():
            if self.c.small_emb:  # bytes and protocol tokens are `dw` (or `d_out`) wide like the words, and one product projects them all.
                return proj(self._vectors(read=read)).to(emb_w.dtype)  # matches `emb_w.dtype` (fp32 under fp32+autocast training; bf16 under native `model.bfloat16()`)
            return torch.cat((emb_w, proj(self.listed(read=read))))
        if self._held is not None:  # inside one training step (`loss`): built once, read by every part of the step
            if read not in self._held:
                self._held[read] = build()
            return self._held[read]
        if self.training or torch.is_grad_enabled():
            return build()
        vtab = self.vocab_in if (read and self.c.untied_vocab) else self.vocab
        watched = (emb_w, vtab, proj.weight) + ((self.id_scale, self.word_ids) if self.c.id_dim else ())
        if self.c.spell_dim and (read or self.c.spell_out):
            watched = watched + tuple(self.spell.parameters()) + (self.word_bytes,)
        stamp = [(p._version, p.data_ptr(), p.dtype) for p in watched]
        if self._table.get(read, (None,))[0] != stamp:
            built = build()
            prev = self._table.get(read)
            if (getattr(self, "_table_inplace", False) and prev is not None
                    and prev[1].shape == built.shape and prev[1].dtype == built.dtype and prev[1].device == built.device):
                prev[1].copy_(built)
                self._table[read] = stamp, prev[1]
            else:
                self._table[read] = stamp, built
        return self._table[read][1]

    def train(self, mode=True):
        if not getattr(self, "_table_inplace", False):
            self._table = {}  # the weights are about to move, or just have
        return super().train(mode)

    def _open(self, idx, cis=None, keep_v=False, x_emb=None, compiled=True, bm_doc=None):
        """Embed idx (B, T) and run the prelude. -> x, rotary phases (and pre[0] values v0 when keep_v=True)."""
        (B, T), C, dev = idx.shape, self.c.chunk, idx.device
        assert T % C == 0, "length must be a multiple of the chunk size"
        cis = rope(0, T, self.c.hd, dev) if cis is None else cis
        x = F.embedding(idx, self.table(read=True)) if x_emb is None else x_emb
        if bm_doc is not None:
            use_q = compiled and self.quick_pre_doc is not None and torch.is_grad_enabled()
            out = self.quick_pre_doc(x, cis, bm_doc) if use_q else self._prelude(x, cis, bm=bm_doc)
        else:
            use_q = compiled and self.quick_pre is not None and torch.is_grad_enabled()
            bm = block_mask_2chunk(T, C, dev) if use_q else None
            out = self.quick_pre(x, cis, bm) if use_q else self._prelude(x, cis)
        if self.c.v_res and len(self.pre):
            x, v0 = out
        else:
            x, v0 = out, None
        return (x, cis, v0) if keep_v else (x, cis)

    pre_ckpt = True         # activation-checkpoint MoE prelude blocks during training (+0 weights, exact parity)

    def _prelude(self, x, cis, bm=None, ckpt=True):
        """The blocks before the loop: a function of its own so that it can be compiled.
        When MoE blocks are present in `pre`, checkpoints each MoE block (`use_reentrant=False`, matching
        `_coda_kv_ckpt`) so routed intermediates stay well below the 11 GB burst cap (incl. s2c K=8192)."""
        ar = self.c.block_attn_res and len(self.pre) > 0
        ckpt_moe = bool(ckpt and self.pre_ckpt and self.c.moe_experts and torch.is_grad_enabled())
        def _run(blk, x_, v0_=None, keep_v=False):
            if ckpt_moe and blk.moe is not None:
                if keep_v:
                    def _one(a, b, _b=blk):
                        return _b(a, b, self.c.chunk, keep_v=True, bm=bm)
                    return _grad_ckpt(_one, x_, cis, use_reentrant=False)
                if v0_ is None:
                    def _one(a, b, _b=blk):
                        return _b(a, b, self.c.chunk, bm=bm)
                    return _grad_ckpt(_one, x_, cis, use_reentrant=False)
                def _one(a, b, v, _b=blk):
                    return _b(a, b, self.c.chunk, v0=v, bm=bm)
                return _grad_ckpt(_one, x_, cis, v0_, use_reentrant=False)
            return blk(x_, cis, self.c.chunk, keep_v=keep_v, v0=v0_, bm=bm)
        if self.c.v_res and len(self.pre):
            if ar:
                vs = [x]
                h0, v0 = _run(self.pre[0], x, keep_v=True)
                vs.append(h0 - x)
                x = self._block_ar(vs, self.pre_ar_q[0])
                for i, blk in enumerate(self.pre[1:], 1):
                    hi = _run(blk, x, v0_=v0)
                    vs.append(hi - x)
                    x = self._block_ar(vs, self.pre_ar_q[i])
                return x, v0
            x, v0 = _run(self.pre[0], x, keep_v=True)
            for blk in self.pre[1:]:
                x = _run(blk, x, v0_=v0)
            return x, v0
        if ar:
            vs = [x]
            for i, blk in enumerate(self.pre):
                hi = _run(blk, x)
                vs.append(hi - x)
                x = self._block_ar(vs, self.pre_ar_q[i])
            return x
        for blk in self.pre:
            x = _run(blk, x)
        return x

    quick_pre = None  # set by `compile_conv(prelude=True)`: `_prelude`, compiled (a switch, to be timed on the card: train.py --compile-prelude)
    quick_pre_doc = quick_loop_doc = quick_loop_ckpt_doc = quick_think_doc = quick_think_ckpt_doc = None
    quick_coda_kv = quick_coda_kv_ckpt = quick_coda_rows = quick_coda_eval = None  # set by `compile_conv(coda=True)`
    quick_coda_prefix_kv = quick_coda_prefix_kv_ckpt = quick_coda_sparse_last = None
    quick_coda_kv_doc = quick_coda_kv_ckpt_doc = quick_coda_eval_doc = None
    quick_coda_packed = quick_coda_packed_ckpt = quick_coda_packed_eval = None
    coda_packed = True
    coda_ckpt = True        # activation-checkpoint `_coda_rows` (and multi-block `_coda_kv`) during training (+0 weights, exact parity)
    coda_row_chunk = 8192   # max rows per `_coda_rows` slice (rows are independent given held `kvs`; caps fresh-init 8-pass bursts)
    quiet_halt_chunk = 4096 # max tokens per `_quiet_halt` slice in `slm.objectives` (avoids (R, K, d) stack/fp32 temp spike)

    def _coda(self, x, cis, bm=None):
        """The blocks after the loop (`Config.coda`) over whole conversations: x (B, T, d), every token's final state, each
        read with the final states of the tokens before it in its window, as the blocks before the loop read the input.
        -> what the head scores, before its norm. `step` runs the same a token a call, once the token's last pass is done.

        Why (docs/reviews/2026-11-19-cot-gemini.md, E3). In the loop a token at pass r reads the tokens before it as they
        stand at pass r: at its first pass their first-pass states, whatever chain they ran after it. A token that stops
        after its first pass never reads what the token before it found. The coda reads every token's finished state."""
        if self.c.block_attn_res:
            vs = [x]
            for i, blk in enumerate(self.coda):
                hi = blk(x, cis, self.c.chunk, bm=bm)
                vs.append(hi - x)
                x = self._block_ar(vs, self.coda_ar_q[i])
            return x
        for blk in self.coda:
            x = blk(x, cis, self.c.chunk, bm=bm)
        return x

    def _coda_kv(self, x, cis, bm=None):
        """`_coda`, and each block's keys|values of what it read, (B, g, T, 2 * hd) a block, as `Block.keys` gives them:
        training reads both of the held states (`slm.objectives.said`), in one run. Until the evening of 20 November that was
        `_coda` and `_coda_finals`, two runs: every block but the last ran twice, and the first's keys|values were made twice
        (a review of that day's changes, finding 5)."""
        kvs = []
        if self.c.block_attn_res:
            vs = [x]
            for i, blk in enumerate(self.coda):
                hi, kv = blk(x, cis, self.c.chunk, keep=True, bm=bm)
                kvs.append(kv)
                vs.append(hi - x)
                x = self._block_ar(vs, self.coda_ar_q[i])
            return x, kvs
        for blk in self.coda:
            x, kv = blk(x, cis, self.c.chunk, keep=True, bm=bm)
            kvs.append(kv)
        return x, kvs

    def _coda_kv_ckpt(self, x, cis, bm=None):
        """Activation-checkpointed `_coda_kv` for multi-block codas (`coda >= 2`): checkpoints each coda block
        (`use_reentrant=False`) so forward keeps only block boundaries instead of every block's full-sequence MLP/QKV activations."""
        kvs = []
        if self.c.block_attn_res:
            vs = [x]
            for i, blk in enumerate(self.coda):
                def _one(x_, cis_, _blk=blk):
                    return _blk(x_, cis_, self.c.chunk, keep=True, bm=bm)
                hi, kv = _grad_ckpt(_one, x, cis, use_reentrant=False)
                kvs.append(kv)
                vs.append(hi - x)
                x = self._block_ar(vs, self.coda_ar_q[i])
            return x, kvs
        for blk in self.coda:
            def _one(x_, cis_, _blk=blk):
                return _blk(x_, cis_, self.c.chunk, keep=True, bm=bm)
            x, kv = _grad_ckpt(_one, x, cis, use_reentrant=False)
            kvs.append(kv)
        return x, kvs

    def _coda_prefix_kv(self, x, cis, bm=None):
        """Compiled-safe prefix for `_coda_kv_sparse`: runs `coda[0..-2]` densely over `(B, T)` + computes
        full `K, V` for `coda[-1]`, returning `(x_last, x_in, vs_prefix, kvs)`."""
        kvs = []
        vs = [x] if self.c.block_attn_res else None
        for i, blk in enumerate(self.coda[:-1]):
            hi, kv = blk(x, cis, self.c.chunk, keep=True, bm=bm)
            kvs.append(kv)
            if vs is not None:
                vs.append(hi - x)
                x = self._block_ar(vs, self.coda_ar_q[i])
            else:
                x = hi
        blk_last = self.coda[-1]
        x_in = blk_last.canon(x) if blk_last.canon is not None else x
        kv_last = blk_last.kv(x_in, cis)
        kvs.append(kv_last)
        return x, x_in, (tuple(vs) if vs is not None else ()), tuple(kvs)

    def _coda_prefix_kv_ckpt(self, x, cis, bm=None):
        """Activation-checkpointed `_coda_prefix_kv` for multi-block codas (`coda >= 2`)."""
        kvs = []
        vs = [x] if self.c.block_attn_res else None
        for i, blk in enumerate(self.coda[:-1]):
            def _one(x_, cis_, _blk=blk):
                return _blk(x_, cis_, self.c.chunk, keep=True, bm=bm)
            hi, kv = _grad_ckpt(_one, x, cis, use_reentrant=False)
            kvs.append(kv)
            if vs is not None:
                vs.append(hi - x)
                x = self._block_ar(vs, self.coda_ar_q[i])
            else:
                x = hi
        blk_last = self.coda[-1]
        x_in = blk_last.canon(x) if blk_last.canon is not None else x
        kv_last = blk_last.kv(x_in, cis)
        kvs.append(kv_last)
        return x, x_in, (tuple(vs) if vs is not None else ()), tuple(kvs)

    def _coda_sparse_last(self, x_last, x_in, kv_last, cis, kb, kt, *vs_prefix):
        """Compiled-safe sparse final block (`coda[-1]`): runs Q, SDPA, `proj`, MoE, and `BlockAttnRes`
        ONLY on the `K_c` supervised rows `(kb, kt)`."""
        blk_last = self.coda[-1]
        att_k = blk_last.attn_sparse_from_kv(x_in, kv_last, cis, self.c.chunk, kb, kt)
        hi_k = blk_last.mlp(att_k)
        if self.c.block_attn_res:
            vs_k = [v[kb, kt] for v in vs_prefix]
            vs_k.append(hi_k - x_last[kb, kt])
            return self._block_ar(vs_k, self.coda_ar_q[-1])
        return hi_k

    def _coda_kv_sparse(self, x, cis, kb, kt, ckpt_prefix=False, quick=False):
        """Sparse final-coda `_coda_kv`: runs `coda[0..-2]` densely over all `(B, T)` tokens, computes full `K, V`
        for `coda[-1]` (so causal keys and `_coda_rows` stay exact), and runs `coda[-1]`'s Q, SDPA, `proj`, MoE,
        and `BlockAttnRes` ONLY on the `K_c` supervised rows `(kb, kt)`. Bit-exact to `_coda_kv(x)[kb, kt]`."""
        if quick and not torch.compiler.is_compiling():
            if ckpt_prefix and self.quick_coda_prefix_kv_ckpt is not None:
                bm_c = block_mask_2chunk(x.shape[1], self.c.chunk, x.device)
                x_last, x_in, vs_prefix, kvs = self.quick_coda_prefix_kv_ckpt(x, cis, bm_c)
            elif (not ckpt_prefix) and self.quick_coda_prefix_kv is not None:
                bm_c = block_mask_2chunk(x.shape[1], self.c.chunk, x.device)
                x_last, x_in, vs_prefix, kvs = self.quick_coda_prefix_kv(x, cis, bm_c)
            else:
                x_last, x_in, vs_prefix, kvs = (self._coda_prefix_kv_ckpt if ckpt_prefix else self._coda_prefix_kv)(x, cis)
            if self.quick_coda_sparse_last is not None and len(kb) > 1:
                torch._dynamo.maybe_mark_dynamic(kb, 0)
                torch._dynamo.maybe_mark_dynamic(kt, 0)
                out_k = self.quick_coda_sparse_last(x_last, x_in, kvs[-1], cis, kb, kt, *vs_prefix)
            else:
                out_k = self._coda_sparse_last(x_last, x_in, kvs[-1], cis, kb, kt, *vs_prefix)
            return out_k, list(kvs)
        x_last, x_in, vs_prefix, kvs = (self._coda_prefix_kv_ckpt if ckpt_prefix else self._coda_prefix_kv)(x, cis)
        out_k = self._coda_sparse_last(x_last, x_in, kvs[-1], cis, kb, kt, *vs_prefix)
        return out_k, list(kvs)

    def _coda_finals(self, x, cis):
        """What the coda's blocks show a token of the tokens before it: each block's keys|values of the final states x
        (B, T, d), (B, g, T, 2 * hd) a block, as `Block.keys` gives them to a token a call.
        The keys|values alone (`Block.kv`), and a block run over every token only where a block after it reads what it gives:
        until 20 November the queries were made and dropped, and the last block (with one coda block, the only one) ran over
        every token for nothing (a review of that day, part 2, item 1)."""
        kvs = []
        vs = [x] if self.c.block_attn_res else None
        for i, blk in enumerate(self.coda):
            kvs.append(blk.kv(x, cis))
            if i + 1 < len(self.coda):
                hi = blk(x, cis, self.c.chunk)
                if vs is not None:
                    vs.append(hi - x)
                    x = self._block_ar(vs, self.coda_ar_q[i])
                else:
                    x = hi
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
        if isinstance(xs, (tuple, list)):
            held = (xs[0][1] if isinstance(xs[0], tuple) else xs[0]).to(fin.dtype)
            # Group sparse passes sharing the same (b_s, t_s) so all their wheres run on tiny (K, d) + one index_put.
            sparse_grps = []
            for ri in range(1, len(xs)):
                xi = xs[ri]
                if isinstance(xi, tuple):
                    _, _, val_k, bs, ts, sm = xi
                    if sparse_grps and sparse_grps[-1][2] is sm:
                        sparse_grps[-1][3].append((ri, val_k))
                    else:
                        sparse_grps.append((bs, ts, sm, [(ri, val_k)]))
                else:
                    held = torch.where((first == ri)[..., None], xi.to(fin.dtype), held)
            for bs, ts, _, grp in sparse_grps:
                if len(bs):
                    cur_k = held[bs, ts]
                    f_k = first[bs, ts]
                    for ri, val_k in grp:
                        cur_k = torch.where((f_k == ri)[:, None], val_k.to(fin.dtype), cur_k)
                    held = held.index_put((bs, ts), cur_k)
        else:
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
        vs = [u] if self.c.block_attn_res else None
        for i, (blk, kv) in enumerate(zip(self.coda, kvs)):
            q, own, gate = blk.qkv_gate(u, cis)
            fin = kv.unflatten(2, (n, C))
            before = torch.cat((torch.zeros_like(fin[:, :, :1]), fin[:, :, :-1]), 2)
            k, v = torch.cat((before, fin, own.unflatten(2, (n, C)).to(fin.dtype)), 3).transpose(1, 2).flatten(0, 1).chunk(2, -1)  # (B * n, g, 3C, hd)
            att = F.scaled_dot_product_attention(q.unflatten(2, (n, C)).transpose(1, 2).flatten(0, 1), k.to(q.dtype), v.to(q.dtype), attn_mask=see,
                                                 enable_gqa=blk.g != blk.h)  # (B * n, h, C, hd)
            hi = blk.finish(u, att.unflatten(0, (B, n)).transpose(1, 2).flatten(2, 3), gate, chunk_mlp=True)
            if vs is not None:
                vs.append(hi - u)
                u = self._block_ar(vs, self.coda_ar_q[i])
            else:
                u = hi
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
        chunk = self.coda_row_chunk
        if chunk >= 2 and len(b) > chunk and not torch.compiler.is_compiling():
            K = len(b)
            n_ch = (K + chunk - 1) // chunk
            base, rem = divmod(K, n_ch)
            parts, pos = [], 0
            for ci in range(n_ch):
                sz = base + (1 if ci < rem else 0)
                parts.append(self._coda_rows(u[pos:pos + sz], kvs, cis, b[pos:pos + sz], t[pos:pos + sz], quick))
                pos += sz
            return torch.cat(parts, 0)
        if u.is_cuda and self.coda_packed and len(b) > 0 and on_triton(u):
            ts_k = _thin_sdpa_kernels()
            if ts_k is not None and all(ts_k.can_triton_thin_sdpa_cfg(u, blk.qkv.weight.dtype, C, blk.h, blk.g, blk.hd) for blk in self.coda):
                use_q = quick and self.quick_coda_packed is not None
                if use_q and len(b) == 1:
                    return self._coda_rows(u.repeat(2, 1), kvs, cis, b.repeat(2), t.repeat(2), quick)[:1]
                do_ckpt = self.coda_ckpt and torch.is_grad_enabled() and not torch.compiler.is_compiling()
                if use_q:
                    if not torch.is_grad_enabled():
                        run = self.quick_coda_packed_eval or self.quick_coda_packed
                    elif do_ckpt and self.quick_coda_packed_ckpt is not None:
                        run = self.quick_coda_packed_ckpt
                    else:
                        run = self.quick_coda_packed
                else:
                    run = self._coda_rows_packed_ckpt if do_ckpt else self._coda_rows_packed
                return run(u, kvs, cis, b, t)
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
            run = self.quick_coda_rows if torch.is_grad_enabled() else (self.quick_coda_rows_eval or self.quick_coda_rows)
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
        vs = [us] if self.c.block_attn_res else None
        for i, (blk, kv) in enumerate(zip(self.coda, kvs)):
            q, new, gate = blk.qkv_gate(us[None], ci)  # the K rows as one row of K positions: (1, h, K, hd) and (1, g, K, 2 * hd)
            win = kv.transpose(1, 2)[gb[:, None], at.clamp(min=0)].to(q.dtype)  # (G, 2C, g, 2 * hd): the final states'
            mine = q.new_zeros(G, M, *new.shape[1::2]).index_put((grp, slot), new[0].transpose(0, 1))  # (G, M, g, 2 * hd)
            k, v = torch.cat((win, mine), 1).transpose(1, 2).chunk(2, -1)  # (G, g, 2C + M, hd)
            qq = q.new_zeros(G, M, *q.shape[1::2]).index_put((grp, slot), q[0].transpose(0, 1)).transpose(1, 2)  # (G, h, M, hd)
            att = F.scaled_dot_product_attention(qq, k, v, attn_mask=see, enable_gqa=blk.g != blk.h).transpose(1, 2)[grp, slot]  # (K, h, hd)
            hi = blk.finish(us[:, None], att[:, :, None], None if gate is None else gate[0].transpose(0, 1)[:, :, None], chunk_mlp=True)[:, 0]
            if vs is not None:
                vs.append(hi - us)
                us = self._block_ar(vs, self.coda_ar_q[i])
            else:
                us = hi
        return torch.empty_like(us).index_copy(0, order, us)

    def _coda_rows_run_eval(self, u, kvs, ci, order, grp, slot, gb, at, tq):
        """Distinct wrapper for `quick_coda_rows_eval` so Dynamo never collides with `quick_coda_rows` on `grad_mode`."""
        return self._coda_rows_run(u, kvs, ci, order, grp, slot, gb, at, tq)

    def _coda_rows_packed(self, u, kvs, cis, b, t):
        """Packed Triton coda attention over `(B, g, T, 2*hd)` held KV + per-row own KV (zero host sync, window copy, or bool mask)."""
        (B, _, T, _), C = kvs[0].shape, self.c.chunk
        ts_k = _thin_sdpa_kernels()
        order = (b * T + t).argsort()
        bs, ts_pos = b[order], t[order]
        at, bounds = ts_k.prepare_thin_sdpa_index(bs, ts_pos, B, T, C)
        us = u[order]
        ci = cis[ts_pos]
        vs = [us] if self.c.block_attn_res else None
        for i, (blk, kv) in enumerate(zip(self.coda, kvs)):
            q, new, gate = blk.qkv_gate(us[None], ci)
            att = ts_k.coda_sdpa_packed(q[0].transpose(0, 1), new[0].transpose(0, 1), kv, C, at, bounds)
            hi = blk.finish(us[:, None], att[:, :, None], None if gate is None else gate[0].transpose(0, 1)[:, :, None], chunk_mlp=True)[:, 0]
            if vs is not None:
                vs.append(hi - us)
                us = self._block_ar(vs, self.coda_ar_q[i])
            else:
                us = hi
        return torch.empty_like(us).index_copy(0, order, us)

    def _coda_rows_packed_ckpt(self, u, kvs, cis, b, t):
        """Activation-checkpointed `_coda_rows_packed`: runs index prep once and checkpoints the coda block stack
        as one segment per `<= coda_row_chunk` slice (`use_reentrant=False`, `chunk_mlp=True`), saving `us` once instead of per block."""
        (B, _, T, _), C = kvs[0].shape, self.c.chunk
        ts_k = _thin_sdpa_kernels()
        order = (b * T + t).argsort()
        bs, ts_pos = b[order], t[order]
        at, bounds = ts_k.prepare_thin_sdpa_index(bs, ts_pos, B, T, C)
        us = u[order]
        ci = cis[ts_pos]
        def _all(us_, ci_, at_, bounds_, *kvs_):
            vs_ = [us_] if self.c.block_attn_res else None
            for i, (blk, kv_) in enumerate(zip(self.coda, kvs_)):
                q, new, gate = blk.qkv_gate(us_[None], ci_)
                att = ts_k.coda_sdpa_packed(q[0].transpose(0, 1), new[0].transpose(0, 1), kv_, C, at_, bounds_)
                hi = blk.finish(us_[:, None], att[:, :, None], None if gate is None else gate[0].transpose(0, 1)[:, :, None], chunk_mlp=True)[:, 0]
                if vs_ is not None:
                    vs_.append(hi - us_)
                    us_ = self._block_ar(vs_, self.coda_ar_q[i])
                else:
                    us_ = hi
            return us_
        us = _grad_ckpt(_all, us, ci, at, bounds, *kvs, use_reentrant=False)
        return torch.empty_like(us).index_copy(0, order, us)

    def _coda_rows_packed_eval(self, u, kvs, cis, b, t):
        """Distinct wrapper for `quick_coda_packed_eval` so Dynamo never collides with `quick_coda_packed` on `grad_mode`."""
        return self._coda_rows_packed(u, kvs, cis, b, t)

    def coda_passes(self, xs, fin, cis):
        """Every pass of every token said through the coda, as it would say it had it stopped there (`_coda_mixed`): xs
        (R, B, T, d), the states after each pass (`forward` with `deep` gives them, and fin, the final states) -> (R, B, T, d),
        normed as the head reads them. For diagnostics that score each pass (hops.py)."""
        kvs = self._coda_finals(fin, cis)
        return torch.stack([self.norm(self._coda_mixed(x, kvs, cis)) for x in xs])

    def write_set(self, idx, sweeps=1, spent=None, x_emb=None, allow_compile=True):
        """The overlay a blank model writes after reading idx (B, n * chunk): a memory set, (B, keys, dv).

        The text is written chunk after chunk into the one overlay, exactly as a conversation is.
        Only the first loop pass is needed, because that is what fixes a token's write.
        `sweeps` repeats the write over the whole text. Each repeat corrects what the last one
        left wrong, so a set holds more (see probe.py); it costs no further pass of the model.
        `spent`, a list, collects the summed write gates, for the loss.
        """
        x, cis, v0 = self._open(idx, keep_v=True, x_emb=x_emb, compiled=allow_compile)
        begin = x + self.anchor * x if self.c.anchor else x
        compiled = allow_compile and torch.is_grad_enabled() and (self.quick is not None or self.quick_loop is not None)
        if self.c.mem_pre_loop:
            y = begin + self.passes[0]
            h, q, z = self.mem.query(y)
        elif compiled and self.quick is not None:                       # the conversations (build/es1/es2, 20 November): the same numbers to rounding
            once = self.quick if self.quick_sets is None else self.quick_sets  # (`graphs`: the sets' shapes change, no graph recorded)
            y, h, q, z = once(begin, self.passes[0], torch.ones_like(idx, dtype=torch.bool)[..., None], cis, **({} if v0 is None else {"v0": v0}))[:4]  # (`think`: every token runs)
            if self.mem.read_h > 1:
                q, z = q[..., 0, :], self.mem.each(z, lambda t: t[..., 0, :])
        else:
            y = begin + self.passes[0]
            for blk in self.loop:
                y = blk(y, cis, self.c.chunk, v0=v0)
            h, q, z = self.mem.query(y)
        fold = lambda t: t.unflatten(1, (-1, self.c.chunk))
        kq, kz = fold(_shift(q)), self.mem.each(z, lambda t: fold(_shift(t)))
        v_flat, g_flat = self.mem.record(h, idx != PAD)
        v, g = fold(v_flat), fold(g_flat)
        if spent is not None:
            spent.append(g.sum())
        if self.mem.retro_d:
            cis_r = rope(0, idx.shape[1], self.mem.retro_d, idx.device)
            rfn = self.quick_retro if (compiled and self.quick_retro is not None) else self.mem.retro_record
            kq_r, kz_r, v_r, g_r = rfn(h, v_flat, idx != PAD, cis_r, self.c.chunk)
            if spent is not None:
                spent.append(g_r.sum())
            fold_r = lambda t: t.unflatten(1, (-1, self.c.chunk * self.mem.retro_h))
            kq, kz, v, g = self.mem.join_writes(
                (kq, kz, v, g),
                (fold_r(kq_r), self.mem.each(kz_r, fold_r), fold_r(v_r), fold_r(g_r)),
                dim=2,
            )
        dM_dt = q.dtype if self.mem.half else torch.promote_types(q.dtype, torch.float32)
        dM = q.new_zeros(len(idx), self.c.expand or self.c.dk, self.c.dv, dtype=dM_dt)
        if self.c.expand and (compiled and self.quick_write is not None or not allow_compile):
            plan, zero = self.mem.plan(kq, kz, v, g, quick=self.quick_plan if compiled else None), dM
            wfn0 = (self.quick_write_first if self.quick_write_first is not None else self.mem.write_first) if compiled else self.mem.write_first
            wfn = (self.quick_write if self.quick_write is not None else self.mem.write) if compiled else self.mem.write
            for s in list(range(kq.shape[1])) * sweeps:
                dM = (wfn0 if dM is zero else wfn)(dM, *plan[s])  # (the first chunk into zeros: `write_first`)
            return dM
        for s in list(range(kq.shape[1])) * sweeps:
            dM = self.mem.consolidate(dM, kq[:, s], self.mem.each(kz, lambda t: t[:, s]), v[:, s], g[:, s])
        return dM

    def _sheet_encode(self, x_emb, valid, cis, cis_r=None):
        """Fused 1-head sheet encoder + optional retro_bind + `_plan_core` for compiled checkpointed `write_sets` (`S-2`)."""
        C = self.c.chunk
        out = self._prelude(x_emb, cis, ckpt=False)
        x, v0 = out if (self.c.v_res and len(self.pre)) else (out, None)
        begin = x + self.anchor * x if self.c.anchor else x
        y = begin + self.passes[0]
        if not self.c.mem_pre_loop:
            for blk in self.loop:
                y = blk(y, cis, C, v0=v0)
        h, q, z = self.mem.query(y)  # 1 head only (skips unused extra read heads' _Top)
        fold = lambda t: t.unflatten(1, (-1, C))
        kq, kz = fold(_shift(q)), self.mem.each(z, lambda t: fold(_shift(t)))
        v_flat, g_flat = self.mem.record(h, valid)
        v, g = fold(v_flat), fold(g_flat)
        sp = g.sum()
        if self.mem.retro_d:
            kq_r, kz_r, v_r, g_r = self.mem.retro_record(h, v_flat, valid, cis_r, C)
            sp = sp + g_r.sum()
            fold_r = lambda t: t.unflatten(1, (-1, C * self.mem.retro_h))
            kq, kz, v, g = self.mem.join_writes(
                (kq, kz, v, g),
                (fold_r(kq_r), self.mem.each(kz_r, fold_r), fold_r(v_r), fold_r(g_r)),
                dim=2,
            )
        idx_z, val_z = kz
        rows, scale = self.mem._plan_core(idx_z, val_z, g)
        slow = (kq @ self.mem.M.T) if self.mem.slow else None
        return rows, val_z, v, scale, sp, slow

    def _sheet_encode_ng(self, x_emb, valid, cis, cis_r=None):
        """Dedicated no_grad entry point for `_sheet_encode` (main-thread forward inside `use_reentrant=True` ckpt)."""
        return self._sheet_encode(x_emb, valid, cis, cis_r)

    def _sheet_encode_bwd(self, x_emb, valid, cis, cis_r=None):
        """Dedicated autograd-worker-thread entry point for `_sheet_encode` (avoids main-vs-worker `num_threads` guard)."""
        return self._sheet_encode(x_emb, valid, cis, cis_r)

    def _write_set_pair(self, idx, x_emb, sweeps, use_compiled=True, ckpt_bwd=False):
        """Checkpoint-friendly `write_set`: embeds outside checkpoint (swap-safe).
        Under `use_reentrant=True` checkpointing, forward runs in `no_grad` on the main thread
        (`quick_sheet_enc_ng` + in-place `write_*_ng`, zero `dM` copies) and backward recomputes with
        `grad` on the autograd worker thread (`quick_sheet_enc_bwd` + `quick_write*`), avoiding Dynamo's
        main-vs-worker `num_threads` recompile mismatch and per-thread `recompile_limit=8` default."""
        if use_compiled and self.c.expand and self.quick_sheet_enc is not None:
            grad_on = torch.is_grad_enabled()
            if grad_on and torch._dynamo.config.recompile_limit < 32:
                torch._dynamo.config.recompile_limit = 32
                torch._dynamo.config.cache_size_limit = 32
            T, dev = idx.shape[1], idx.device
            cis = rope(0, T, self.c.hd, dev)
            cis_r = rope(0, T, self.mem.retro_d, dev) if self.mem.retro_d else None
            enc = (self.quick_sheet_enc_bwd if (ckpt_bwd and self.quick_sheet_enc_bwd is not None) else self.quick_sheet_enc) if grad_on else self.quick_sheet_enc_ng
            rows, val_z, v, scale, sp, slow = enc(x_emb, idx != PAD, cis, cis_r)
            n = rows.shape[1]
            lay = _Lay.apply
            plan = list(zip(*map(lay, (rows, val_z)), lay(slow) if slow is not None else (None,) * n, *map(lay, (v, scale))))
            dM = val_z.new_zeros(len(idx), self.c.expand, self.c.dv)
            if grad_on:
                wfn0 = self.quick_write_first if self.quick_write_first is not None else self.mem.write_first_gathered
                wfn = self.quick_write if self.quick_write is not None else self.mem.write_gathered
                for si, s in enumerate(list(range(n)) * sweeps):
                    dM = (wfn0 if si == 0 else wfn)(dM, *plan[s])
            else:
                wfn0 = self.quick_write_first_ng if self.quick_write_first_ng is not None else self.mem.write_first_gathered_ng
                wfn = self.quick_write_ng if self.quick_write_ng is not None else self.mem.write_gathered_ng
                for si, s in enumerate(list(range(n)) * sweeps):
                    dM = (wfn0 if si == 0 else wfn)(dM, *plan[s])
            return dM, sp
        local_spent = []
        dM = self.write_set(idx, sweeps, local_spent, x_emb=x_emb, allow_compile=False)
        return dM, (sum(local_spent) if local_spent else dM.new_zeros(()))

    _SHEET_CKPT_TOKENS = 16384  # per-group token cap during checkpointed write_sets training (balances VRAM spikes vs launch overhead)
    _SHEET_UNCKPT_TOKENS = 8192   # cumulative sheet-token budget run uncheckpointed when sweeps <= _SHEET_UNCKPT_SWEEPS (CUDA bf16)
    _SHEET_UNCKPT_SWEEPS = 1
    _sheet_zerocopy = True   # skip out allocation + scatter when a single group covers all sheets in identity order (or new_empty when all filled)
    think_ckpt_p0 = None  # None = auto (skip pass-0 _think_ckpt under CUDA bf16 autocast unless high-explore Stage-1 burst)
    _burst_p0 = False       # internal per-step flag set by `_loss` during Stage-1 / fresh-init full-dense bursts
    _story_dense_cool = 8   # consecutive non-dense open-text (`rest`) steps required before clearing burst pass-0 ckpt
    _skip_last_write = True  # skip unused last-chunk retro_record & plan when deep=True (loop breaks at s == n - 1)
    _skip_zero_seen = True   # skip exact-zero seen[:, 0] reads in recall_heads, written_back, and n==1 _thin_read
    _reuse_kv_mid = True     # reuse up-to-date kv_mid[1:] in _windows/_windows_prep (skip recomputing loop[1:].kv + _mid_dense)
    rows_tail_cg = True      # reuse BeyondCGPool split CUDA graphs for story _rows_tail (r >= PASS_HIST - 1)
    rows_sdpa_indexed = True  # zero-copy unique-spot indexed Triton SDPA in _rows_tail / _rows_pass / beyond
    quick_win_kv0_batch = None

    def write_sets(self, sheets, sweeps=1, spent=None, used=None):
        """Memory sets for sheets (B, S, n * chunk), padded to a common length; an all-padding
        sheet gives an empty set. -> (B, S, keys, dv). Sheets are grouped by how many chunks they
        fill, so the padding costs nothing.
        used: the chunks each sheet fills, as a list (`slm.data.chunks_used`). Training reads it
        from the batch while that is still on the CPU; found here, it makes the host wait for the GPU."""
        flat, C = sheets.flatten(0, 1), self.c.chunk
        if used is None:
            used = (((flat != PAD).sum(1) + C - 1) // C).tolist()
        ckpt_sheets = self.c.n_loop >= 3 and torch.is_grad_enabled() and not torch.compiler.is_compiling()
        cap_tok = self._SHEET_CKPT_TOKENS if ckpt_sheets else 32768
        groups = [(n, rows[k:k + max(1, cap_tok // (n * C))]) for n in sorted(set(used) - {0}) for rows in ([i for i, u in enumerate(used) if u == n],)
                  for k in range(0, len(rows), max(1, cap_tok // (n * C)))]  # bounded work per call
        unckpt_left = (
            self._SHEET_UNCKPT_TOKENS
            if (ckpt_sheets and flat.is_cuda and self.c.expand and self.quick_sheet_enc is not None
                and sweeps <= self._SHEET_UNCKPT_SWEEPS
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16)
            else 0
        )
        # Zero-copy fast path: single group covering all sheets in identity order (eliminates 528 MB out=zeros + scatter + bwd gather).
        if self._sheet_zerocopy and len(groups) == 1 and len(groups[0][1]) == len(flat):
            n = groups[0][0]
            sub = flat[:, :n * C]
            pad1 = len(sub) == 1 and torch.is_grad_enabled() and (
                (self.c.expand and self.quick_sheet_enc is not None) if ckpt_sheets else (self.quick is not None or self.quick_loop is not None)
            )
            inp = torch.cat((sub, sub.new_full((1, sub.shape[1]), PAD)), 0) if pad1 else sub
            if ckpt_sheets:
                x_emb = F.embedding(inp, self.table(read=True))
                g_tok = inp.shape[0] * inp.shape[1]
                if unckpt_left >= g_tok:
                    got, sp = self._write_set_pair(inp, x_emb, sweeps, True)
                else:
                    use_re = bool(self.c.expand and self.quick_sheet_enc is not None and x_emb.requires_grad)
                    if use_re:
                        got, sp = _grad_ckpt(self._write_set_pair, inp, x_emb, sweeps, True, True, use_reentrant=True, preserve_rng_state=False)
                    else:
                        got, sp = _grad_ckpt(self._write_set_pair, inp, x_emb, sweeps, False, False, use_reentrant=False)
                if spent is not None:
                    spent.append(sp)
            else:
                got = self.write_set(inp, sweeps, spent)
            res = got[:1] if pad1 else got
            if res.dtype != self.mem.q.weight.dtype:
                res = res.to(self.mem.q.weight.dtype)
            return res.unflatten(0, sheets.shape[:2])
        all_filled = self._sheet_zerocopy and sum(len(rows) for _, rows in groups) == len(flat)
        alloc = self.mem.q.weight.new_empty if all_filled else self.mem.q.weight.new_zeros
        out = alloc(len(flat), self.c.expand or self.c.dk, self.c.dv)
        if groups:  # every group's rows in one copy to the card (until 19 November a pinned copy a group)
            ats = torch.tensor([i for _, rows in groups for i in rows])
            ats = (ats.pin_memory() if flat.is_cuda else ats).to(flat.device, non_blocking=True).split([len(rows) for _, rows in groups])
            for (n, _), at in zip(groups, ats):
                sub = flat[at, :n * C]
                pad1 = len(at) == 1 and torch.is_grad_enabled() and (
                    (self.c.expand and self.quick_sheet_enc is not None) if ckpt_sheets else (self.quick is not None or self.quick_loop is not None)
                )
                inp = torch.cat((sub, sub.new_full((1, sub.shape[1]), PAD)), 0) if pad1 else sub
                if ckpt_sheets:
                    x_emb = F.embedding(inp, self.table(read=True))
                    g_tok = inp.shape[0] * inp.shape[1]
                    if unckpt_left >= g_tok:
                        unckpt_left -= g_tok
                        got, sp = self._write_set_pair(inp, x_emb, sweeps, True)
                    else:
                        # Reentrant ckpt runs forward in no_grad (activates quick_sheet_enc_ng + in-place write_*_ng)
                        # and backward in enable_grad on the autograd worker thread without use_reentrant=False's
                        # forward-vs-recompute saved-tensor-count check colliding with Dynamo's num_threads guard (B-8).
                        use_re = bool(self.c.expand and self.quick_sheet_enc is not None and x_emb.requires_grad)
                        if use_re:
                            got, sp = _grad_ckpt(self._write_set_pair, inp, x_emb, sweeps, True, True, use_reentrant=True, preserve_rng_state=False)
                        else:
                            got, sp = _grad_ckpt(self._write_set_pair, inp, x_emb, sweeps, False, False, use_reentrant=False)
                    if spent is not None:
                        spent.append(sp)
                else:
                    got = self.write_set(inp, sweeps, spent)
                out[at] = got[:1] if pad1 else got
        return out.unflatten(0, sheets.shape[:2])

    def onward(self, h, stop, cut, given=None, r=None, gate=None):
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
        of thought, and a chain is what a pass says.
        U2(c) (`Config.silent_on` N): a token may also go on without a thought while r < max_loops - 1 + N."""
        if given is not None:
            says = given[..., 0] >= 0
        elif self.c.feed:
            says = (self.says(h) if gate is None else gate)[..., 0] > 0
        else:
            says = torch.zeros_like(stop, dtype=torch.bool)
        if self.c.silent_on and r is not None and r < self.c.max_loops - 1 + self.c.silent_on:
            says = torch.ones_like(says)
        return ~(stop > cut.clamp(max=0)) & says

    silent_share = 1 / 256  # U2(c), training: max share of a batch's positions running silent passes past max_loops (min 64)
    silent_seen = None
    HARD_PASSES = 1         # U1-H (D307/E292+E293): passes 1..HARD_PASSES explored on high-entropy + random-calibration open-text tokens
    u1_seen = None
    _u1_rand = None

    @staticmethod
    def _sinkhorn(logits, iters=4):
        """N325 (mHC): doubly-stochastic (..., S, S) matrix via Sinkhorn-Knopp in 32 bits (spectral norm <= 1)."""
        m = wide(logits)
        m = (m - m.amax(-1, keepdim=True)).exp()
        for _ in range(iters):
            m = m / m.sum(-1, keepdim=True).clamp(min=1e-6)
            m = m / m.sum(-2, keepdim=True).clamp(min=1e-6)
        return m

    def _mhc_read_2d(self, h, s):
        """N325 (mHC): flat 2D read from private scratchpad lanes s (N, S, d) using h (N, d) -> (N, d).
        Compiled as one graph for all pass paths (`quick_mhc_read`). Starts at exact 0 when `mhc_in == 0`."""
        S = self.c.lanes - 1
        with torch.amp.autocast(h.device.type, enabled=False):
            raw_in = F.linear(wide(h), wide(self.mhc_gate.weight[:S]), wide(self.mhc_gate.bias[:S]))
        if not torch.is_grad_enabled() and on_triton(s) and s.shape[-1] <= 512 and not torch.compiler.is_compiling():
            sk = _step_kernels()
            if sk is not None:
                return sk.mhc_read_step(raw_in, s, self.mhc_in).to(h.dtype)
        g_in = 2.0 * torch.sigmoid(wide(raw_in))
        return (g_in[:, :, None].to(s.dtype) * s * self.mhc_in.to(s.dtype)).sum(-2)

    def _mhc_gw(self, raw_w):
        """mHC/xHC write gate in [0, 1]: dense sigmoid when `lane_k == 0`, sparse top-k with straight-through router grad when `0 < lane_k < S`.
        Uses 100% fusable exact pairwise rank for S <= 16 (bit-exact to `topk`, eliminates `warpMergeSortKVInPlace` + `scatter_`)."""
        g_w = torch.sigmoid(raw_w)
        k = self.c.lane_k
        if 0 < k < raw_w.shape[-1]:
            if hasattr(self, "_mhc_tie"):
                a, b = raw_w[:, :, None], raw_w[:, None, :]
                rank = ((b > a) | ((b == a) & self._mhc_tie)).sum(-1)
                m = (rank < k).to(raw_w.dtype)
            else:
                top_i = raw_w.topk(k, dim=-1).indices
                m = torch.zeros_like(raw_w).scatter_(-1, top_i, 1.0)
            p = torch.softmax(raw_w, dim=-1)
            g_w = g_w * (m + (p - p.detach()))
        return g_w

    def _mhc_first_2d(self, h_new, delta):
        """N325 (mHC/xHC): exact r == 0 write when lanes s == 0 (`M @ 0 == 0`): skips Sinkhorn + einsum over all B*T tokens.
        h_new, delta: (N, d) -> (N, S, d). Compiled as one graph (`quick_mhc_first`)."""
        S = self.c.lanes - 1
        with torch.amp.autocast(h_new.device.type, enabled=False):
            raw_w = F.linear(wide(h_new), wide(self.mhc_gate.weight[S:2 * S]), wide(self.mhc_gate.bias[S:2 * S]))
        if (self.c.simple_hc and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                and on_triton(delta) and delta.shape[-1] <= 512 and S <= 16):
            sk = _step_kernels()
            if sk is not None:
                return sk.simple_hc_write_step(raw_w, delta, None, self.mhc_out, self.c.lane_k, first=True).to(h_new.dtype)
        g_w = self._mhc_gw(wide(raw_w))
        return (g_w[:, :, None] * wide(delta)[:, None, :] * wide(self.mhc_out)).to(_low_dtype(h_new))

    def _mhc_write_2d(self, h_new, delta, s, use_bmm=True, on=None):
        """N325 (mHC/xHC/SimpleHC): flat 2D norm-bounded update of private lanes s (N, S, d) from delta (N, d).
        Under `simple_hc`: s_next = (1 - g_w) * s + g_w * (mhc_out * delta) (identity persistence, zero Sinkhorn).
        Under mHC: s_next = (1 - g_w) * (M @ s) + g_w * (mhc_out * delta) with Sinkhorn doubly-stochastic M."""
        S = self.c.lanes - 1
        if self.c.simple_hc:
            with torch.amp.autocast(h_new.device.type, enabled=False):
                raw_w = F.linear(wide(h_new), wide(self.mhc_gate.weight[S:2 * S]), wide(self.mhc_gate.bias[S:2 * S]))
            if (not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                    and on_triton(s) and s.shape[-1] <= 512 and S <= 16):
                sk = _step_kernels()
                if sk is not None:
                    return sk.simple_hc_write_step(raw_w, delta, s, self.mhc_out, self.c.lane_k, on=on, first=False)
            g_w = self._mhc_gw(wide(raw_w))
            written = wide(delta)[:, None, :] * wide(self.mhc_out)
            out = ((1.0 - g_w)[:, :, None] * wide(s) + g_w[:, :, None] * written).to(s.dtype)
            return out if on is None else torch.where(on[:, None, None], out, s)
        raw = F.linear(h_new, self.mhc_gate.weight[S:], self.mhc_gate.bias[S:])
        # Use fused Triton `slm::mhc_write` for eager no_grad decode (15.5x faster than eager PyTorch).
        # Inside `torch.compile` training, Inductor fuses the native PyTorch path directly (custom_op breaks fusion).
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and on_triton(s):
            mk = _mhc_kernels()
            if mk is not None and mk.can_triton_mhc(s):
                return mk.mhc_write_fused(raw, delta, s, self.mhc_out, self.c.lane_k, on)
        raw = wide(raw)
        g_w = self._mhc_gw(raw[:, :S])
        M = self._sinkhorn(raw[:, S:].unflatten(-1, (S, S)))
        mixed = torch.bmm(M, wide(s)) if use_bmm else (M[:, :, :, None] * wide(s)[:, None, :, :]).sum(-2)
        written = wide(delta)[:, None, :] * wide(self.mhc_out)
        out = ((1.0 - g_w)[:, :, None] * mixed + g_w[:, :, None] * written).to(s.dtype)
        return out if on is None else torch.where(on[:, None, None], out, s)

    def _mhc_read(self, h, s):
        """N325 (mHC): what active tokens read from their private scratchpad lanes s (..., S, d) into the pass input."""
        fn = self.quick_mhc_read if self.training and self.quick_mhc_read is not None else self._mhc_read_2d
        return fn(h.reshape(-1, h.shape[-1]), s.reshape(-1, s.shape[-2], s.shape[-1])).view_as(h)

    def _mhc_write(self, h_new, delta, s, first=False, on=None):
        """N325 (mHC): norm-bounded doubly-stochastic update of private lanes s (..., S, d) from pass delta (..., d)."""
        S, d = self.c.lanes - 1, h_new.shape[-1]
        if first:
            fn = self.quick_mhc_first if self.training and self.quick_mhc_first is not None else self._mhc_first_2d
            if h_new.ndim == 2:  # avoid view() setting _base != None on pass-1 lk (prevents 2x Dynamo graph on quick_thin_mhc)
                return fn(h_new, delta)
            return fn(h_new.reshape(-1, d), delta.reshape(-1, d)).view(*h_new.shape[:-1], S, d)
        fn = self.quick_mhc_write if (on is None and self.training and self.quick_mhc_write is not None) else self._mhc_write_2d
        if h_new.ndim == 2:
            return fn(h_new, delta, s) if on is None else self._mhc_write_2d(h_new, delta, s, on=on)
        on_f = None if on is None else on.reshape(-1)
        out = fn(h_new.reshape(-1, d), delta.reshape(-1, d), s.reshape(-1, S, d)) if on is None else self._mhc_write_2d(
            h_new.reshape(-1, d), delta.reshape(-1, d), s.reshape(-1, S, d), on=on_f)
        return out.view_as(s)

    def _lanes_dense(self, lanes, B, T):
        """Materialize compact `lanes` state into dense (B, T, S, d) only when a full-batch pass runs at r >= 1."""
        kind = lanes[0]
        if kind == "dense":
            return lanes[1]
        if kind == "p0":
            return self._mhc_write(lanes[1], lanes[2] - lanes[3], None, first=True)
        _, b0, t0, lk, _ = lanes
        return lk.new_zeros(B, T, lk.shape[1], lk.shape[2]).index_put((b0, t0), lk)

    def _lanes_pick(self, lanes, b, t, B, T):
        """Extract compact (K, S, d) lane states for running rows (b, t) without allocating a full (B, T, S, d) tensor.
        -> (lk (K, S, d), updated_lanes_state, idx_k or None)."""
        kind = lanes[0]
        if kind == "p0":
            _, h0, xn0, bg0 = lanes
            lk = self._mhc_write(h0[b, t], xn0[b, t] - bg0[b, t], None, first=True)
            return lk, ("thin", b, t, lk, None), None
        if kind == "thin":
            _, b0, t0, lk_all, pos_map = lanes
            if b is b0 and t is t0:
                return lk_all, lanes, None
            if pos_map is None:
                pos_map = torch.full((B * T,), -1, dtype=torch.long, device=b.device)
                pos_map[b0 * T + t0] = torch.arange(len(b0), device=b.device)
                lanes = ("thin", b0, t0, lk_all, pos_map)
            idx_k = pos_map[b * T + t]
            return lk_all.index_select(0, idx_k), lanes, idx_k
        return lanes[1][b, t], lanes, None

    @staticmethod
    def _lanes_put(lanes, lk_new, b, t, idx_k):
        """Store updated compact (K, S, d) lane states back into `lanes` (zero copy when `idx_k is None`)."""
        if lanes[0] == "thin":
            if idx_k is None:
                return ("thin", lanes[1], lanes[2], lk_new, lanes[4])
            return ("thin", lanes[1], lanes[2], lanes[3].index_copy(0, idx_k, lk_new), lanes[4])
        return ("dense", lanes[1].index_put((b, t), lk_new))

    @staticmethod
    def _mid_dense(mid):
        """Materialize compact `mid` state `("thin", b0, t0, base, mk, pos_map)` into dense list[(B, T, d)]."""
        if mid is None or not isinstance(mid, tuple):
            return mid
        _, b0, t0, base, mk, _ = mid
        return [mb.index_put((b0, t0), m.to(mb.dtype)) for mb, m in zip(base, mk)]

    @staticmethod
    def _mid_pick(mid, b, t, B, T):
        """Extract compact list[(K, d)] mid-loop states for running rows `(b, t)` when `kv_mid` is active."""
        if isinstance(mid, tuple):
            _, b0, t0, base, mk, pos_map = mid
            if b is b0 and t is t0:
                return mk, mid, None
            if pos_map is None:
                pos_map = torch.full((B * T,), -1, dtype=torch.long, device=b.device)
                pos_map[b0 * T + t0] = torch.arange(len(b0), device=b.device)
                mid = ("thin", b0, t0, base, mk, pos_map)
            idx_k = pos_map[b * T + t]
            return [m.index_select(0, idx_k) for m in mk], mid, idx_k
        mk = [m[b, t] for m in mid]
        return mk, ("thin", b, t, mid, mk, None), None

    @staticmethod
    def _mid_put(mid_state, mk_new, idx_k):
        """Store updated compact list[(K, d)] mid-loop states back (zero copy when `idx_k is None`)."""
        _, b0, t0, base, mk, pos_map = mid_state
        if idx_k is None:
            return ("thin", b0, t0, base, mk_new, pos_map)
        return ("thin", b0, t0, base, [m.index_copy(0, idx_k, n.to(m.dtype)) for m, n in zip(mk, mk_new)], pos_map)

    @staticmethod
    def _kv_mid_dense(kv_mid):
        """Materialize compact `kv_mid` state `("thin", b0, t0, base, kv_k, ...)` into dense list[(B, g, T, 2*hd)]."""
        if kv_mid is None or not isinstance(kv_mid, tuple):
            return kv_mid
        _, b0, t0, base, kv_k = kv_mid[:5]
        return [kb.transpose(1, 2).index_put((b0, t0), kk.to(kb.dtype)).transpose(1, 2) for kb, kk in zip(base, kv_k)]

    @staticmethod
    def _kv_mid_gather_spots(kv_mid, sb, st, B, T):
        """Gather unique-spot KV `(U, g, 2*hd)` for `loop[1:]` directly from dense or compact `kv_mid` (zero 48 MB clone, zero sync)."""
        if not isinstance(kv_mid, tuple):
            return [kv[sb, :, st] for kv in kv_mid]
        _, b0, t0, base, kv_k = kv_mid[:5]
        if len(b0) == 0:
            return [kb[sb, :, st] for kb in base]
        from .sparse_gather import sparse_overlay_gather
        slot = torch.full((B, T), -1, dtype=torch.int32, device=sb.device)
        slot[b0, t0] = torch.arange(len(b0), dtype=torch.int32, device=sb.device)
        idx = slot[sb, st]
        hit = idx >= 0
        return [sparse_overlay_gather(kb[sb, :, st], kk, idx, hit, unique_idx=True) for kb, kk in zip(base, kv_k)]

    @staticmethod
    def _kv_mid_pick(kv_mid, b, t, make_shared=False):
        """Extract `(kv_base, kv_k, kv_shared, kv_state)` for running rows `(b, t)` so full-seq KV is never cloned across passes."""
        if isinstance(kv_mid, tuple):
            _, b0, t0, base, kv_k, kv_sh = kv_mid
            if b is b0 and t is t0:
                return base, kv_k, kv_sh, kv_mid
            kv_mid = SLM._kv_mid_dense(kv_mid)
        kv_k = [kb.transpose(1, 2)[b, t] for kb in kv_mid]
        kv_sh = None
        if make_shared and len(kv_mid) and kv_mid[0].is_cuda and on_triton(kv_mid[0]):
            ts = _thin_sdpa_kernels()
            if ts is not None:
                sh = [ts.thin_sdpa_shared(kb) for kb in kv_mid]
                if all(s is not None for s in sh):
                    kv_sh = sh
        return kv_mid, kv_k, kv_sh, ("thin", b, t, kv_mid, kv_k, kv_sh)

    @staticmethod
    def _kv_mid_put(kv_state, kv_k_new):
        """Store updated compact list[(K, g, 2*hd)] KV states back (zero full-seq copy)."""
        _, b0, t0, base, _, kv_sh = kv_state
        return ("thin", b0, t0, base, kv_k_new, kv_sh)

    PASS_HIST = 4  # v6 fast cached Pass-AttnRes ring: slot 0 = fixed x_pre, slots 1..3 = last 3 pass outputs; packed [h_norm, ares_k(h_norm)]
    _phist_1d = None

    def _phist_mask(self, r, device):
        """(H,) contiguous 1D bool mask (storage_offset == 0 ALWAYS so Dynamo duck-sizing never recompiles across r=1..3).
        Returns None for InfiLoop (single streaming summary slot, always valid)."""
        if self.c.infiloop:
            return None
        idx = min(r, self.PASS_HIST - 1)
        cache = self._phist_1d
        if cache is None or cache[0].device != device:
            cache = tuple(self._phist_masks[i].to(device).clone().contiguous() for i in range(self.PASS_HIST))
            self._phist_1d = cache
        return cache[idx]

    def _phist_entry(self, h_norm):
        """Pack pre-normed state `h_norm` (..., d) with its cached key `ares_k(h_norm)` (..., R) -> (..., d + R)."""
        dt = _low_dtype(h_norm)
        return torch.cat((h_norm.to(dt), self.ares_k(h_norm).to(dt)), dim=-1)

    def _infiloop_merge(self, prev_h, prev_l, h_new):
        """InfiLoop exact O(d) online-softmax merge of previous decayed summary `(prev_h, prev_l)` with new state `h_new`.
        Mathematically exact to full-history softmax with learned per-head content score + exponential temporal decay."""
        nh, d = self.c.pass_attn_heads, h_new.shape[-1]
        dh = d // nh
        gamma = -F.softplus(wide(self.infiloop_decay))
        s_new = wide(self.infiloop_s(h_new))
        l_dec = wide(prev_l) + gamma
        l_new = torch.logaddexp(l_dec, s_new)
        w_new = torch.sigmoid(s_new - l_dec)
        h_mix = (
            (1.0 - w_new)[..., None] * wide(prev_h).unflatten(-1, (nh, dh))
            + w_new[..., None] * wide(h_new).unflatten(-1, (nh, dh))
        ).flatten(-2)
        dt = _low_dtype(h_new)
        return torch.cat((h_mix.to(dt), l_new.to(dt)), dim=-1)[..., None, :]

    def _phist_init(self, x_pre, h0, delta0=None):
        """Build initial pass-history tensor from `x_pre` and pass-0 output `h0` (or `delta0` under `loopback`)."""
        if self.c.infiloop:
            h_pre = self.norm(x_pre)
            l_pre = wide(self.infiloop_s(h_pre))
            return self._infiloop_merge(h_pre, l_pre, h0)
        H = self.PASS_HIST
        e_pre = self._phist_entry(self.norm(x_pre))
        e0 = self._phist_entry(self.norm(delta0) if self.c.loopback else h0)
        buf = e0.new_zeros(*h0.shape[:-1], H, e0.shape[-1])
        buf[..., 0, :] = e_pre
        buf[..., H - 1, :] = e0
        return buf

    def _phist_push(self, ph, h_new, on=None, delta=None):
        """Branchless push of pass output `h_new` (or `delta` under `loopback`) into `ph` (ring or InfiLoop summary)."""
        if self.c.infiloop:
            d = h_new.shape[-1]
            nxt = self._infiloop_merge(ph[..., 0, :d], ph[..., 0, d:], h_new)
            return nxt if on is None else torch.where(on[..., None], nxt, ph)
        entry = self._phist_entry(self.norm(delta) if self.c.loopback else h_new)
        nxt = torch.cat((ph[..., :1, :], ph[..., 2:, :], entry[..., None, :]), dim=-2)
        return nxt if on is None else torch.where(on[..., None], nxt, ph)

    _lb_bias_cache = None

    def _loopback_bias(self, dtype):
        """Cached `(H, nh)` Loopback age/pre bias for `no_grad` inference (per-(device, dtype) in-place cache)."""
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            dev = self.lb_decay.device
            key = (dev, dtype)
            stamp = (self.lb_decay._version, self.lb_pre._version, dev, dtype)
            cache = self._lb_bias_cache
            if not isinstance(cache, dict):
                cache = {}
                self._lb_bias_cache = cache
            c = cache.get(key)
            if c is not None and c[0] == stamp:
                return c[1]
            gamma = -F.softplus(wide(self.lb_decay))
            bias = (self._lb_ages[:, None].to(dtype) * gamma[None, :]
                    + self._lb_pre_mask[:, None].to(dtype) * wide(self.lb_pre)[None, :]).to(dtype)
            if c is not None and c[1].shape == bias.shape and c[1].dtype == bias.dtype and c[1].device == bias.device:
                c[1].copy_(bias)
                cache[key] = (stamp, c[1])
                return c[1]
            cache[key] = (stamp, bias)
            return bias
        gamma = -F.softplus(wide(self.lb_decay))
        return self._lb_ages[:, None].to(dtype) * gamma[None, :] + self._lb_pre_mask[:, None].to(dtype) * wide(self.lb_pre)[None, :]

    def _ares_read_2d(self, hn, ph, hm=None):
        """Fast cached flat 2D depth-residual read: Pass-AttnRes / MHAR (`pass_attn_heads > 1`) / Loopback / InfiLoop.
        hn (N, d), ph (N, H, D_slot), hm (H,) bool or None -> (N, d). Exact 0.0 when `ares_out == 0`."""
        d, nh = hn.shape[-1], self.c.pass_attn_heads
        if self.c.infiloop:
            dh = d // nh
            bar_h = ph[:, 0, :d]
            g_r = 2.0 * torch.sigmoid(wide(self.infiloop_r(hn)))
            ctx = (g_r[:, :, None].to(bar_h.dtype) * bar_h.view(-1, nh, dh)).reshape(-1, d)
            return (ctx * self.ares_out.to(bar_h.dtype)).to(hn.dtype)
        R = self.c.pass_attn
        q = self.ares_q(hn)
        if nh == 1 and not self.c.loopback:
            if not torch.is_grad_enabled() and on_triton(ph) and d <= 512 and R <= 64 and not torch.compiler.is_compiling():
                sk = _step_kernels()
                if sk is not None:
                    return sk.ares_read_step(q, ph, self.ares_out, hm, d, R).to(hn.dtype)
            k = ph[..., d:]
            logits = (wide(k) * wide(q)[:, None, :]).sum(-1) / math.sqrt(R)
            if hm is not None:
                logits = logits.masked_fill(~hm[None, :], -1e9)
            attn = torch.softmax(logits, dim=-1).to(ph.dtype)
            ctx = (attn[:, :, None] * ph[..., :d]).sum(-2)
            return (ctx * self.ares_out.to(ph.dtype)).to(hn.dtype)
        dh, rh = d // nh, R // nh
        if (not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                and on_triton(ph) and dh <= 256 and rh <= 64 and ph.shape[1] <= 16):
            sk = _step_kernels()
            if sk is not None:
                bias = self._loopback_bias(torch.float32) if self.c.loopback else None
                return sk.ares_mhar_read_step(q, ph, self.ares_out, bias, hm, d, R, nh).to(hn.dtype)
        qh = q.view(-1, nh, rh)
        kh = ph[..., d:].view(-1, ph.shape[1], nh, rh)
        vh = ph[..., :d].view(-1, ph.shape[1], nh, dh)
        logits = (wide(kh) * wide(qh)[:, None, :, :]).sum(-1) / math.sqrt(rh)
        if self.c.loopback:
            bias = self._loopback_bias(logits.dtype)
            logits = logits + bias[None, :, :]
        if hm is not None:
            logits = logits.masked_fill(~hm[None, :, None], -1e9)
        attn = torch.softmax(logits, dim=1).to(ph.dtype)
        ctx = (attn[:, :, :, None] * vh).sum(1).reshape(-1, d)
        return (ctx * self.ares_out.to(ph.dtype)).to(hn.dtype)

    def _ares_read(self, hn, ph, hm):
        """Pass-AttnRes / MHAR / Loopback / InfiLoop read over arbitrary leading dims -> (..., d)."""
        fn = self.quick_ares_read if self.training and self.quick_ares_read is not None else self._ares_read_2d
        return fn(hn.reshape(-1, hn.shape[-1]), ph.reshape(-1, ph.shape[-2], ph.shape[-1]), hm).view_as(hn)

    def _phist_dense(self, phist, B, T):
        """Materialize compact depth-residual history into dense (B, T, H, D_slot) only when a full-batch pass runs at r >= 1."""
        kind = phist[0]
        if kind == "dense":
            return phist[1]
        if kind == "p0":
            return self._phist_init(phist[1], phist[2], (phist[3] - phist[4]) if self.c.loopback else None)
        _, b0, t0, pk, _ = phist
        return pk.new_zeros(B, T, pk.shape[1], pk.shape[2]).index_put((b0, t0), pk)

    def _phist_pick(self, phist, b, t, B, T):
        """Extract compact (K, H, D_slot) depth-residual history for running rows (b, t) without allocating dense (B, T, H, D_slot)."""
        kind = phist[0]
        if kind == "p0":
            _, x_pre, h0, xn0, bg0 = phist
            pk = self._phist_init(x_pre[b, t], h0[b, t], (xn0[b, t] - bg0[b, t]) if self.c.loopback else None)
            return pk, ("thin", b, t, pk, None), None
        if kind == "thin":
            _, b0, t0, pk_all, pos_map = phist
            if b is b0 and t is t0:
                return pk_all, phist, None
            if pos_map is None:
                pos_map = torch.full((B * T,), -1, dtype=torch.long, device=b.device)
                pos_map[b0 * T + t0] = torch.arange(len(b0), device=b.device)
                phist = ("thin", b0, t0, pk_all, pos_map)
            idx_k = pos_map[b * T + t]
            return pk_all.index_select(0, idx_k), phist, idx_k
        return phist[1][b, t], phist, None

    @staticmethod
    def _phist_put(phist, pk_new, b, t, idx_k):
        """Store updated compact (K, H, d) Pass-AttnRes history back into `phist`."""
        if phist[0] == "thin":
            if idx_k is None:
                return ("thin", phist[1], phist[2], pk_new, phist[4])
            return ("thin", phist[1], phist[2], phist[3].index_copy(0, idx_k, pk_new), phist[4])
        return ("dense", phist[1].index_put((b, t), pk_new))

    quick_mhc_read = None
    quick_mhc_first = None
    quick_mhc_write = None
    quick_ares_read = None
    quick_thin_mhc = None
    quick_thin_near_mhc = None
    quick_ent = None
    quick_pass0_halt = None
    quick_halt_only = None
    quick_step_gate = None
    quick_rows_full = None
    quick_rows_tail = None
    quick_aim_post = None
    quick_coda_rows_eval = None
    quick_sheet_enc = None
    quick_sheet_enc_ng = None
    quick_sheet_enc_bwd = None
    quick_write_ng = None
    quick_write_first_ng = None

    def _halt_params(self):
        ps = list(self.halt.parameters())
        if self.c.halt_delta:
            ps += list(self.halt_delta.parameters()) + list(self.halt_mag.parameters())
        return ps

    def _halt_2d(self, h, x_cur=None, x_prev=None):
        """Flat-2D stop gate logit (`(N, d)` -> `(N,)`).

        Rank-2 input keeps a single dynamic SymInt `N` so PyTorch 2.14's `FxGraphCache`
        never emits multi-dim `L['h'].size()[1]*L['t0']` backward guards (`KeyError: 'h'`)."""
        s = self.halt(h).squeeze(-1)
        if self.c.halt_delta and x_cur is not None and x_prev is not None:
            xc = wide(x_cur)
            xp = wide(x_prev)
            scale = xc.detach().abs().amax(dim=-1, keepdim=True).maximum(
                xp.detach().abs().amax(dim=-1, keepdim=True)
            ).clamp(min=1.0)
            inv_s = 1.0 / scale
            xc_s = xc * inv_s
            dx_s = xc_s - xp * inv_s
            eps_s = (1e-6 * inv_s * inv_s).clamp(min=1e-12)
            x_inv_s = xc_s.pow(2).mean(-1, keepdim=True).add(eps_s).rsqrt()
            rel = (dx_s * x_inv_s).to(h.dtype)
            rms = (dx_s.pow(2).mean(-1, keepdim=True).add(eps_s).sqrt() * x_inv_s).to(h.dtype)
            s = s + (self.halt_delta(rel) + self.halt_mag(rms)).squeeze(-1)
        return s

    def _halt(self, h, x_cur=None, x_prev=None):
        """Stop gate logit; with `halt_delta` (U4c) adds relative step vector (x_cur - x_prev)/x_rms and its RMS magnitude."""
        if (self.c.halt_delta and x_cur is not None and x_prev is not None
                and not torch.is_grad_enabled() and on_triton(h) and h.shape[-1] <= 512 and not torch.compiler.is_compiling()):
            sk = _step_kernels()
            if sk is not None:
                return sk.halt_delta_step(h, x_cur, x_prev, self.halt, self.halt_delta, self.halt_mag)
        return self._halt_2d(h, x_cur, x_prev)

    def _pass0_halt_2d(self, x, x_prev):
        """Flat-2D fused pass-0 norm + halt_delta logit (`(N, d)` -> `(N, d), (N,)`)."""
        h = self.norm(x)
        return h, self._halt_2d(h, x, x_prev)

    def _pass0_halt(self, x, x_prev):
        """Fused pass-0 norm + halt_delta logit; dispatches flat 2D `(N, d)` to `quick_pass0_halt` when compiled."""
        if (self.quick_pass0_halt is not None and self.training and torch.is_grad_enabled()
                and not torch.compiler.is_compiling() and x.numel() > x.shape[-1]):
            d = x.shape[-1]
            h, s = self.quick_pass0_halt(x.reshape(-1, d), x_prev.reshape(-1, d))
            return h.view_as(x), s.view(x.shape[:-1])
        return self._pass0_halt_2d(x, x_prev)

    def _step_gate_2d(self, h_in, dx=None, gd=None):
        """Flat 2D `step_gate` kernel (single rank-2 dynamic graph shared across dense & `_rows_tail`)."""
        z = self.step_down(h_in)
        if self.c.step_gate_dx and dx is not None:
            z = z + self.step_dx(F.rms_norm(dx, (dx.shape[-1],), eps=1e-6))
        a = torch.sigmoid(wide(self.step_up(F.silu(z)))).to(h_in.dtype)
        return torch.where(gd, a.new_ones(()), a) if gd is not None else a

    def _step_gate(self, h_in, dx=None, gd=None):
        """Per-channel fixed-point residual gate alpha in (0, 1) for passes r >= 1."""
        if (self.quick_step_gate is not None and self.training and torch.is_grad_enabled()
                and not torch.compiler.is_compiling() and h_in.numel() > h_in.shape[-1]):
            d = h_in.shape[-1]
            return self.quick_step_gate(
                h_in.reshape(-1, d),
                None if dx is None else dx.reshape(-1, d),
                None if gd is None else gd.reshape(-1, 1),
            ).view_as(h_in)
        return self._step_gate_2d(h_in, dx, gd)

    def _step_gate_apply(self, h_in, x_new, x_old):
        """`x_old + _step_gate(h_in, x_new - x_old) * (x_new - x_old)`."""
        if (not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                and x_old.is_cuda and x_old.shape[-1] <= 512):
            sk = _step_kernels()
            if sk is not None and sk.can_triton_step(x_old, 32):
                dx, dxn = sk.sub_rms_norm_step(x_new, x_old)
                z = self.step_down(h_in)
                if self.c.step_gate_dx:
                    z = z + self.step_dx(dxn)
                return sk.gated_add_step(x_old, dx, self.step_up(F.silu(z)))
        dx = x_new - x_old
        return (x_old + self._step_gate(h_in, dx) * dx).to(x_old.dtype)

    @staticmethod
    def _ent_chunk(z, proj, table, bias=None):
        lp = F.log_softmax(wide(F.linear(z if proj is None else F.linear(z, proj.T), table, bias)), -1)
        return -(lp.exp() * lp.clamp(min=-1e4)).sum(-1)

    @staticmethod
    def _p2_chunk(z, proj, table, bias=None):
        """Epistemic runner-up probability p_(2): peaks on 2-to-4-way reasoning decisions (yes/no, MC, tie-breaks),
        stays ~0 on both trivial tokens and high-entropy aleatoric prose tails (zero target peeking)."""
        lg = wide(F.linear(z if proj is None else F.linear(z, proj.T), table, bias))
        return (lg.topk(2, -1).values[..., 1] - torch.logsumexp(lg, -1)).exp()

    def _ent_hard(self, x0, h0, cis, ent_share, rand_share, valid, pre_bt=None, bm_doc=None):
        """U1-H (N334): select open-text positions to run passes 1..HARD_PASSES using ONLY observable pass-0 uncertainty
        (entropy H(p0) or runner-up probability p_(2), ZERO access to targets y!), plus a random calibration share."""
        out = torch.zeros(valid.shape, dtype=torch.bool, device=valid.device)
        rand_m = torch.zeros_like(out)
        factored = self.c.words and self.c.small_emb
        table, proj = (self._vectors(), self.word.weight) if factored else (self.table(), None)  # keep grad in self._held
        bias = self._out_bias()  # keep grad in self._held before no_grad
        with torch.no_grad():
            b, t = valid.nonzero(as_tuple=True) if pre_bt is None else pre_bt
            n = len(b)
            if not n:
                return out, rand_m
            k_ent = min(n, int(round(ent_share * n)))
            if k_ent:
                if self.c.coda:
                    if bm_doc is not None:
                        use_qe = self.training and self.quick_coda_eval_doc is not None
                        coda_out = self.quick_coda_eval_doc(x0, cis, bm_doc) if use_qe else self._coda(x0, cis, bm=bm_doc)
                    else:
                        use_qe = self.training and self.quick_coda_eval is not None
                        bm_e = block_mask_2chunk(x0.shape[1], self.c.chunk, x0.device) if use_qe else None
                        coda_out = self.quick_coda_eval(x0, cis, bm_e) if use_qe else self._coda(x0, cis)
                    z0 = self.norm(coda_out)
                else:
                    z0 = h0
                hs, ent = self.project_out(z0[b, t]), []
                use_p2_triton = self.c.explore_mode == "p2" and on_triton(hs) and hs.dtype in (torch.bfloat16, torch.float16, torch.float32)
                if use_p2_triton:
                    from .p2_kernel import p2_from_logits
                    blk = min(HEAD["block"], 2048)
                    dt_p = head_cast_target(hs, table)
                    low = cast_table_cached(table, dt_p)
                    lowp = None if proj is None else cast_table_cached(proj, dt_p)
                    lowb = None if bias is None else cast_table_cached(bias, dt_p)
                    buf = None
                    for s in range(0, n, blk):
                        e = min(s + blk, n)
                        m = e - s
                        zc = hs[s:e]
                        zcd = zc if zc.dtype == dt_p else zc.to(dt_p)
                        zz = zcd if lowp is None else F.linear(zcd, lowp.T)
                        if buf is not None:
                            if lowb is not None:
                                lg = torch.addmm(lowb, zz, low.T, out=buf[:m])
                            else:
                                lg = torch.mm(zz, low.T, out=buf[:m])
                        else:
                            lg = F.linear(zz, low, lowb) if lowb is not None else torch.mm(zz, low.T)
                            if n > blk and lg.is_contiguous():
                                buf = lg
                        ent.append(p2_from_logits(lg))
                else:
                    raw_fn = self._p2_chunk if self.c.explore_mode == "p2" else self._ent_chunk
                    ent_fn = self.quick_ent if self.training and self.quick_ent is not None else raw_fn
                    for s in range(0, n, HEAD["block"]):
                        zc = hs[s:s + HEAD["block"]]
                        ent.append((ent_fn if len(zc) > 1 else raw_fn)(zc, proj, table, bias))
                top = torch.cat(ent).topk(k_ent)
                out.index_put_((b[top.indices], t[top.indices]), torch.ones((), dtype=torch.bool, device=valid.device))
                if self.c.calm_focus:
                    sc = torch.zeros(valid.shape, dtype=torch.float32, device=valid.device)
                    sc.index_put_((b[top.indices], t[top.indices]), top.values.float())
                    self._u1_score = sc
            if rand_share > 0:
                rand_m = valid & ~out & (torch.rand(valid.shape, device=valid.device) < rand_share)
            if self.training and self.c.gate_drop > 0 and self.c.step_gate:
                self._u1_gdrop = out & (torch.rand(valid.shape, device=valid.device) < self.c.gate_drop)
            return out | rand_m, rand_m

    def _silent(self, go, far, pushed=None):
        """U2(c), training: tokens continuing past max_loops without a chain (gate says go or pushed by silent_explore),
        less `far`, capped at `silent_share` of batch positions (min 64). -> rows (K, 2), shoved (K,) bool or None."""
        if len(far):
            no = torch.zeros((), dtype=torch.bool, device=go.device)
            go = go.index_put((far[:, 0], far[:, 1]), no)
            pushed = None if pushed is None else pushed.index_put((far[:, 0], far[:, 1]), no)
        rows = (go if pushed is None else go | pushed).nonzero()
        most = max(64, int(go.numel() * self.silent_share))
        self.silent_seen = (go.sum(), go.new_zeros((), dtype=torch.long) if pushed is None else pushed.sum(), torch.tensor(min(len(rows), most)))
        if len(rows) > most:
            rows = rows[torch.randperm(len(rows), device=go.device)[:most].sort().values]
        return rows, None if pushed is None else pushed[rows[:, 0], rows[:, 1]]

    def slot(self, h, k):
        """States (..., d) as slot k reads them: score the result against the token table."""
        return h if k == 0 else h[..., self.order[k]] * self.flip[k]

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        if self.c.slots > 1 and hasattr(self, "order") and hasattr(self, "_inv_order"):
            inv_order = torch.stack([self.order[k].argsort() for k in range(self.c.slots)])
            inv_flip = torch.stack([self.flip[k][inv_order[k]] for k in range(self.c.slots)])
            self._inv_order.copy_(inv_order)
            self._inv_flip.copy_(inv_flip)

    def _feed_lookup(self, given, has, feeds, out_dtype, shared_feeds=None):
        """Look up thought slot embeddings for `given (..., slots)` masked by `has (..., slots)` -> `(..., d)`.
        When `feeds` is the raw input table `Tensor` (`table(read=True)`), permutes/flips/scales only the looked-up rows
        instead of materializing `slots` full `(V, d)` tables (~182 MiB saved per task step, bit-exact)."""
        c = self.c
        if isinstance(feeds, torch.Tensor):
            read = feeds
            back = None
            for k in range(c.slots):
                tok_k = given[..., k].clamp(min=0)
                w_k = has[..., k]
                if shared_feeds is not None:
                    e = self.mem.bag(tok_k.reshape(-1, 1), read, w_k.reshape(-1, 1).to(read.dtype), shared_feeds).view(*tok_k.shape, -1)
                else:
                    e = F.embedding(tok_k, read) * w_k[..., None]
                if k == 0:
                    term = e * self.fed[0]
                else:
                    term = e.index_select(-1, self._inv_order[k]) * (self._inv_flip[k] * self.fed[k])
                back = term if back is None else back + term
            return back.to(out_dtype)
        if shared_feeds is not None:
            return sum(
                self.mem.bag(
                    given[..., k].clamp(min=0).reshape(-1, 1),
                    feeds[k],
                    has[..., k].reshape(-1, 1).to(feeds[k].dtype),
                    shared_feeds[k],
                ).view(*given.shape[:-1], -1)
                for k in range(c.slots)
            ).to(out_dtype)
        return sum(F.embedding(given[..., k].clamp(min=0), feeds[k]) * has[..., k, None] for k in range(c.slots)).to(out_dtype)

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

    def reread(self, h, table, on, given=None, said=None, feeds=None, gate=None):
        """What the next pass reads back: the thought this pass said, embedded as input tokens are
        and laid where its slots read. -> (B, T, d), zero where no thought was said.

        h: the pass's states (B, T, d), normed. on: (B, T), the positions that go on to another pass.
        given: (B, T, slots) the thoughts the data has for this pass, -1 for none (training).
        Without it the thoughts are the model's own: slot k holds one where `says` holds that it
        and every slot before it do, and the token is the one the slot scores highest.
        said: a list that collects those tokens, (B, T, slots) with -1 for none.
        feeds: `self.feeds()`, when the caller has it already.
        gate: optional precomputed `self.says(h)` shared with `repoint`."""
        c = self.c
        if given is None:
            g = self.says(h) if gate is None else gate
            has = (g[..., :c.slots] > 0).cumprod(-1).bool() & on[..., None]
            if not torch.is_grad_enabled() and h.shape[0] <= 256 and h.shape[1] == 1:
                # Zero-sync batched fast path (eliminates up to 5 GPU->CPU syncs & runs all slots in ONE matmul!)
                feeds = feeds if feeds is not None else self.feeds()
                ob = self._out_bias()
                if c.slots == 1:
                    toks_all = F.linear(self.project_out(h), table, ob).argmax(-1).unsqueeze(0)
                else:
                    h_cat = torch.cat([self.slot(h, k) for k in range(c.slots)], dim=0)
                    toks_all = F.linear(self.project_out(h_cat), table, ob).argmax(-1).view(c.slots, h.shape[0], 1)
                out_sum = None
                given_cols = [] if said is not None else None
                for k in range(c.slots):
                    tok_k = toks_all[k]
                    hk = has[..., k]
                    if given_cols is not None:
                        given_cols.append(torch.where(hk, tok_k, -1))
                    term = F.embedding(tok_k, feeds[k]) * hk[..., None]
                    out_sum = term if out_sum is None else out_sum + term
                if said is not None:
                    said.append(torch.stack(given_cols, -1))
                return out_sum.to(h.dtype)
            given = torch.full(has.shape, -1, device=h.device)
            if not has.any():
                if said is not None:
                    said.append(given)
                return h.new_zeros(h.shape)
            ob = self._out_bias()
            for k in range(c.slots):
                m = has[..., k]
                if m.any():
                    given[..., k][m] = F.linear(self.project_out(self.slot(h[m], k)), table, ob).argmax(-1)
        has = (given >= 0) & on[..., None]
        if said is not None:
            said.append(torch.where(has, given, -1))
        feeds = feeds if feeds is not None else self.feeds()  # given thoughts take no data-dependent step: training never waits for the GPU here
        return self._feed_lookup(given, has, feeds, h.dtype)

    @staticmethod
    def _place_cs(place):
        """Prefix sum of `place` (B, L, d) along dim 1 -> (B, L + 1, d) in fp32 (or fp64 if place is fp64)."""
        hi = place.float() if place.element_size() < 4 else place
        return F.pad(hi.cumsum(1), (0, 0, 1, 0))

    def _span_read(self, place, b, p0, p1, place_cs=None, t=None):
        """Pointer readback for K rows at batch indices `b` and inclusive spans `[p0, p1]`:
        endpoints scaled by `aimed[0..1]`, optional span mean (`point_mid`), and optional ±1 causal boundary context (`point_ctx`)."""
        if self.c.point_mid and isinstance(place_cs, tuple):
            if self.c.point_ctx and t is not None:
                v0, v1, mid, vl, vr = _span_kernels().span_pent_read_shared(place, b, p0, p1, t, self.c.chunk, place_cs)
                return (v0 * self.aimed[0] + v1 * self.aimed[1] + mid.to(v0.dtype) * self.aimed_mid
                        + (vl * self.aimed_ctx[0] + vr * self.aimed_ctx[1]).to(v0.dtype))
            v0, v1, mid = _span_kernels().span_read_shared(place, b, p0, p1, place_cs)
            got = v0 * self.aimed[0] + v1 * self.aimed[1] + mid.to(v0.dtype) * self.aimed_mid
        else:
            got = place[b, p0] * self.aimed[0] + place[b, p1] * self.aimed[1]
            if self.c.point_mid:
                if place_cs is None and on_triton(place):
                    sk = _span_kernels()
                    if sk is not None and sk.can_triton_span(place):
                        mid = sk.span_mean(place, b, p0, p1)
                        got = got + mid.to(got.dtype) * self.aimed_mid
                    else:
                        p1c = torch.maximum(p0, p1)
                        cs = self._place_cs(place)
                        mid = (cs[b, p1c + 1] - cs[b, p0]) / (p1c - p0 + 1).to(cs.dtype)[:, None]
                        got = got + mid.to(got.dtype) * self.aimed_mid
                else:
                    p1c = torch.maximum(p0, p1)
                    cs = self._place_cs(place) if (place_cs is None or isinstance(place_cs, tuple)) else place_cs
                    mid = (cs[b, p1c + 1] - cs[b, p0]) / (p1c - p0 + 1).to(cs.dtype)[:, None]
                    got = got + mid.to(got.dtype) * self.aimed_mid
        if self.c.point_ctx:
            p1c = torch.maximum(p0, p1)
            C = self.c.chunk
            base = (t // C - 1).clamp(min=0) * C
            vl = place[b, (p0 - 1).clamp(min=0)] * (p0 > base).to(place.dtype)[:, None]
            vr = place[b, torch.minimum(p1c + 1, t)] * (p1c < t).to(place.dtype)[:, None]
            got = got + (vl * self.aimed_ctx[0] + vr * self.aimed_ctx[1]).to(got.dtype)
        return got

    def _fed_rows(self, h, b, t, on, given, aim, place, feeds, own=None, keys=None, place_cs=None, pts_all=None, pass_r=0, shared_feeds=None):
        """`reread` and `repoint` with the data's thoughts and places, for the rows (b, t) (K,) that have one: what the next
        pass reads back there, (K, d), to be added to those rows. given (K, slots) and aim (K, 2) or None: the data's, -1 for
        none; on (B, T): the tokens that go on. Elsewhere the two add nothing (19 November, build/es1: a review's T5; they were
        worked out over every position of every pass, where 0.7% of a task batch's positions have something to read back).
        own (K,) bool, U2(b): these rows read back the model's own argmax thought and place straight-through (`_own_rows`)."""
        c, o = self.c, on[b, t]
        has = (given >= 0) & o[:, None]
        back = self._feed_lookup(given, has, feeds, h.dtype, shared_feeds=shared_feeds)
        if aim is not None:
            got = self._span_read(place, b, aim[:, 0].clamp(min=0), aim[:, 1].clamp(min=0), place_cs, t=t)
            back = back + (got * ((aim[:, 0] >= 0) & o)[:, None]).to(h.dtype)
        if own is not None:
            j = own.nonzero()[:, 0]
            if len(j):
                got = self._own_rows(h[b[j], t[j]], b[j], t[j], o[j], given[j], None if aim is None else aim[j], place, keys, feeds, pts_all=pts_all, pass_r=pass_r)
                back = back.index_copy(0, j, got)
        return back

    def _own_rows(self, hk, b, t, o, given, aim, place, keys, feeds, pts_all=None, pass_r=0):
        """U2(b) (`Config.self_feed`): straight-through self-feeding of the model's own argmax thought and pointer place
        where the data supplies one (dropped passes have given < 0 / aim < 0 and read back zero).
        Only rows with an active slot/pointer are projected to avoid materializing (K, V) logits on empty slots."""
        c, table, ob = self.c, self.table(), self._out_bias()
        back = hk.new_zeros(hk.shape)
        for k in range(c.slots):
            m = ((given[:, k] >= 0) & o).nonzero()[:, 0]
            if len(m):
                logits = F.linear(self.project_out(self.slot(hk[m], k)), table, ob)
                p = torch.softmax(wide(logits), -1)
                st = F.embedding(logits.argmax(-1), feeds[k]) + (p - p.detach()).to(feeds[k].dtype) @ feeds[k]
                back = back.index_add(0, m, st.to(hk.dtype))
        if aim is not None and keys is not None:
            m = ((aim[:, 0] >= 0) & o).nonzero()[:, 0]
            if len(m):
                hm, bm, tm = hk[m], b[m], t[m]
                vis_m = None
                if c.point_vis and pts_all is not None and pass_r > 0:
                    base_m = (tm // c.chunk - 1).clamp(min=0) * c.chunk
                    vis_m = self.vis_from_points(pts_all, bm, torch.full_like(bm, pass_r), tm, base_m)
                if c.nowhere:
                    score, base, null_all = self.aims(hm, keys, bm, tm, with_null=True, vis=vis_m)
                else:
                    score, base = self.aims(hm, keys, bm, tm, vis=vis_m)
                w = torch.arange(score.shape[-1], device=hk.device)
                win = place[bm[:, None], (base[:, None] + w).clamp(max=place.shape[1] - 1)]
                s0, first = wide(score[:, 0]), score[:, 0].argmax(-1)
                if c.nowhere:
                    null = null_all[:, 0]
                    keep = score[:, 0].max(-1).values.float() > null.float()
                    p0 = torch.softmax(torch.cat((s0, wide(null)[:, None]), -1), -1)[:, :-1]
                else:
                    keep, p0 = torch.ones_like(first, dtype=torch.bool), torch.softmax(s0, -1)
                s1 = score[:, 1].masked_fill((w < first[:, None]) | (w >= first[:, None] + max(SPAN, 2 * c.chunk)), float("-inf"))
                last, p1 = s1.argmax(-1), torch.softmax(wide(s1), -1)
                at = torch.arange(len(m), device=hk.device)
                mix = lambda p: torch.einsum("kw,kwd->kd", (p - p.detach()).to(win.dtype), win)
                got = (win[at, first] * keep[:, None] + mix(p0)) * self.aimed[0] + (win[at, last] + mix(p1)) * keep[:, None] * self.aimed[1]
                if c.point_mid:
                    cs_w = self._place_cs(win)
                    mid_hard = (cs_w[at, last + 1] - cs_w[at, first]) / (last - first + 1).to(cs_w.dtype)[:, None]
                    mid_st = mid_hard.to(win.dtype) * keep[:, None] + 0.5 * (mix(p0) + mix(p1) * keep[:, None])
                    got = got + mid_st * self.aimed_mid
                if c.point_ctx:
                    hi_lim = tm - base
                    vl = win[at, (first - 1).clamp(min=0)] * ((first > 0) & keep).to(win.dtype)[:, None]
                    vr = win[at, torch.minimum(last + 1, hi_lim)] * ((last < hi_lim) & keep).to(win.dtype)[:, None]
                    got = got + (vl * self.aimed_ctx[0] + vr * self.aimed_ctx[1]).to(got.dtype)
                back = back.index_add(0, m, got.to(hk.dtype))
        return back

    def fed_into(self, x, h, b, t, on, given, aim, place, feeds, own=None, keys=None, place_cs=None, pts_all=None, pass_r=0, shared_feeds=None):
        """x (B, T, d) with `_fed_rows` added at the rows (b, t): in one function, so that training compiles it as one graph
        (`compile_conv`: `quick_fed`, open sizes; until 20 November about 24 launches a pass and three times that in the
        backward: build/es1/es2)."""
        return x.index_put((b, t), self._fed_rows(h, b, t, on, given, aim, place, feeds, own, keys, place_cs, pts_all=pts_all, pass_r=pass_r, shared_feeds=shared_feeds), accumulate=True)

    def _fed_into_k(self, xk, h_ref, idx_f, b, t, on, given, aim, place, feeds, place_cs=None, shared_feeds=None):
        """Add `_fed_rows` directly into compact `xk (K, d)` (zero 12 MB dense `x.index_put` clone across `thin_once` passes)."""
        delta = self._fed_rows(h_ref, b, t, on, given, aim, place, feeds, None, None, place_cs, shared_feeds=shared_feeds)
        valid = idx_f >= 0
        return xk.index_put((idx_f.clamp(min=0).long(),), torch.where(valid[:, None], delta, 0).to(xk.dtype), accumulate=True)

    quick_fed = None  # set by `compile_conv()`: `fed_into`, compiled
    quick_fed_k = None  # set by `compile_conv()`: `_fed_into_k`, compiled (compact thin_once path)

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

    _aim_drop = 0.0         # training-only pointer query & aim_mlp dropout (set inside `loss` try/finally; 0.0 at eval)
    _point_pos_drop = 0.0   # training-only stochastic dropout of `aim_pos` bias per query (0.0 at eval)
    _point_rope_drop = 0.0  # training-only stochastic dropout of `point_rope` rotated dims per query (0.0 at eval)

    def _aim_h(self, h):
        """Post-`aim_mlp` query state (K, d) with training-only dropout (`_aim_drop`)."""
        p = self._aim_drop if self.training else 0.0
        if self.c.aim_mlp:
            u = relu2(self.aim_up(h))
            if p > 0.0:
                u = F.dropout(u, p=p, training=True)
            h = h + self.aim_down(u)
        if p > 0.0:
            h = F.dropout(h, p=p, training=True)
        return h

    def _aim_q(self, h):
        """Pointer queries (K, 2, point) from normed pass state `h` (K, d), with optional ReLU^2 residual MLP (`aim_mlp`)
        and training-only dropout (`_aim_drop`)."""
        return self.aim(self._aim_h(h)).unflatten(-1, (2, -1))

    def _null_from_ask(self, ask_n):
        """Position-invariant `nowhere` score (K, 2) from normed/unnormed queries `ask_n` (K, 2, point)."""
        P, R = self.c.point, self.c.point_rope
        if R == 0:
            return (ask_n @ self.keyed_norm(self.none).to(ask_n.dtype) if self.c.qk_norm else ask_n @ self.none) / math.sqrt(P)
        C_d = P - R
        nk = (F.rms_norm(wide(self.none), (C_d,), eps=1e-6) * self.spot_gain[:C_d]) if self.c.qk_norm else self.none
        return (ask_n[..., :C_d] @ nk.to(ask_n.dtype)) / math.sqrt(C_d)

    def _spots_kn_full(self, keys):
        """Precompute normed `(B, T, P)` ahead keys ONCE per conversation (avoids 100x+ redundant norms in `aims`)."""
        if keys is None or not (self.c.ahead and self.c.point_rope == 0):
            return None
        P, T_k = self.c.point, keys.shape[1]
        k0, k1, k2 = keys[..., :P], keys[..., P:2 * P], keys[..., 2 * P:]
        k_full = k0
        if T_k > 1:
            k_full = k_full + F.pad(k1[:, 1:], (0, 0, 0, 1))
        if T_k > 2:
            k_full = k_full + F.pad(k2[:, 2:], (0, 0, 0, 2))
        return self.keyed_norm(k_full) if self.c.qk_norm else k_full

    def _aim_span_bias(self, s1, hq, base, valid, first_w, ks=None):
        """Start-conditioned `point_span` bias for end scores `s1` (K, 2C) given window start index `first_w` (K,)."""
        C = self.c.chunk
        w = torch.arange(2 * C, device=base.device)
        has_first = (first_w >= 0)
        fw_c = first_w.clamp(min=0)
        span_d = (w[None, :] - fw_c[:, None]).clamp(0, 2 * C - 1)
        sw = self.aim_span(hq)  # (K, 8)
        span_basis = self._pt_span_basis if self.c.point_span_mono else self._pt_pos_basis
        sb = torch.einsum("kb,kwb->kw", sw, span_basis[span_d].to(sw.dtype))
        end_valid = valid & (w[None, :] >= fw_c[:, None])
        if self.c.point_pos_cap > 0.0:
            acc = torch.float32 if sb.dtype in (torch.float16, torch.bfloat16) else sb.dtype
            sb_a = sb.to(acc)
            v = end_valid.to(acc)
            vc = v.sum(-1, keepdim=True).clamp(min=1.0)
            sb_a = sb_a - (sb_a * v).sum(-1, keepdim=True) / vc
            cap = float(self.c.point_pos_cap)
            sb_a = cap * torch.tanh(sb_a / cap)
            sb_a = sb_a - (sb_a * v).sum(-1, keepdim=True) / vc
            sb = sb_a.to(s1.dtype)
        else:
            sb = sb.to(s1.dtype)
        sb = sb * (end_valid & has_first[:, None]).to(sb.dtype)
        if ks is not None:
            sb = sb * ks.to(sb.dtype)
        return s1 + sb

    @torch.no_grad()
    def _vis_from_spans(self, spans, r, base):
        """v23: build (K, 2, 2C) float32 `[v_prev, v_hist]` from prior spans (K, R_use, 2) for queries at pass `r`
        (`int` or `(K,)`) and window start `base` `(K,)`. Real spans (`p0 >= 0`) mark `[p0, max(p0, p1)]`; `-1`/`-2` add 0.
        Exact O(K * (R_use + W)) prefix-sum implementation (avoids 3D `(K, R_use, W)` broadcast & reduction)."""
        W = 2 * self.c.chunk
        K, R_use, _ = spans.shape
        dev = spans.device
        if K == 0 or R_use == 0:
            return torch.zeros((K, 2, W), dtype=torch.float32, device=dev)
        p0 = spans[:, :, 0]
        p1 = torch.maximum(p0, spans[:, :, 1])
        k_idx = torch.arange(R_use, device=dev)[None, :]
        r_is_t = isinstance(r, torch.Tensor)
        r_col = r[:, None] if r_is_t else r
        valid_span = p0 >= 0
        ok_hist = (k_idx < r_col) & valid_span
        # Channel 0 (`v_prev`): at most one span per row at index `r - 1`.
        if r_is_t:
            r_m1 = r - 1
            in_rng = (r_m1 >= 0) & (r_m1 < R_use)
            idx_p = r_m1.clamp(0, R_use - 1)[:, None]
            prev_p0 = p0.gather(1, idx_p)[:, 0]
            prev_p1 = p1.gather(1, idx_p)[:, 0]
            has_prev = in_rng & (prev_p0 >= 0)
        elif 1 <= r <= R_use:
            prev_p0 = p0[:, r - 1]
            prev_p1 = p1[:, r - 1]
            has_prev = prev_p0 >= 0
        else:
            prev_p0 = prev_p1 = has_prev = None
        if has_prev is not None:
            at = base[:, None] + torch.arange(W, device=dev)[None, :]
            v_prev = (has_prev[:, None] & (at >= prev_p0[:, None]) & (at <= prev_p1[:, None])).float()
        else:
            v_prev = torch.zeros((K, W), dtype=torch.float32, device=dev)
        # Channel 1 (`v_hist`): exact interval overlap count via difference array + cumsum.
        lo_c = (p0 - base[:, None]).clamp_(0, W)
        hi1_c = (p1 - base[:, None] + 1).clamp_(0, W)
        w_add = ok_hist.to(torch.int32)
        diff = torch.zeros((K, W + 1), dtype=torch.int32, device=dev)
        diff.scatter_add_(1, lo_c, w_add)
        diff.scatter_add_(1, hi1_c, -w_add)
        v_hist = (0.5 * diff[:, :W].cumsum(1).float()).clamp_(max=1.0)
        return torch.stack((v_prev, v_hist), 1)                               # (K, 2, W)

    @torch.no_grad()
    def vis_from_points(self, pts, b, r, t, base):
        """v23: 2-channel visited-span features (K, 2, 2C) = `[v_prev, v_hist]` from prior passes `0..r-1` of `pts` (B, R_pts, 2, T)."""
        W = 2 * self.c.chunk
        K, dev = len(b), b.device
        if K == 0 or pts is None or pts.shape[1] == 0:
            return torch.zeros((K, 2, W), dtype=torch.float32, device=dev)
        spans = pts[b, :, :, t]  # (K, R_pts, 2)
        return self._vis_from_spans(spans, r, base)

    def _aim_vis_bias(self, hq, vis, dtype):
        """v23: 2-channel signed query-conditioned visited-span bias (K, 2, 2C), smoothly bounded in (-cap, +cap)."""
        cap = float(self.c.point_vis_cap)
        if cap <= 0.0:
            return torch.zeros((hq.shape[0], 2, vis.shape[-1]), dtype=dtype, device=hq.device)
        vw = self.aim_vis(hq).unflatten(-1, (2, 2))  # (K, 2 [start/end], 2 [v_prev/v_hist])
        acc = torch.float32 if vw.dtype in (torch.float16, torch.bfloat16) else vw.dtype
        vb = torch.einsum("kac,kcw->kaw", vw.to(acc), vis.to(acc))
        return (cap * torch.tanh(vb / cap)).to(dtype)

    def _aim_post(self, score, hq, ask_n, t, base, first_at=None, kp=None, ks=None, with_null=False, vis=None):
        """Fused post-dot-product pointer head (`aim_pos` + `aim_vis` + `aim_span` + causal mask + optional `nowhere`).
        Compiled as `quick_aim_post` during training to fuse ~25 eager fp32 reductions over `(K, 2C)`."""
        C = self.c.chunk
        w = torch.arange(2 * C, device=t.device)
        at = base[:, None] + w
        valid = (at <= t[:, None])
        if self.c.point_pos:
            dist = (t[:, None] - at).clamp(0, 2 * C - 1)
            pw = self.aim_pos(hq).unflatten(-1, (2, 8))  # (K, 2, 8)
            basis = self._pt_pos_basis[dist].to(pw.dtype)  # (K, 2C, 8)
            pb = torch.einsum("kab,kwb->kaw", pw, basis)
            if self.c.point_pos_cap > 0.0:
                acc = torch.float32 if pb.dtype in (torch.float16, torch.bfloat16) else pb.dtype
                pb_a = pb.to(acc)
                v = valid[:, None, :].to(acc)
                v_cnt = v.sum(-1, keepdim=True).clamp(min=1.0)
                pb_a = pb_a - (pb_a * v).sum(-1, keepdim=True) / v_cnt
                cap = float(self.c.point_pos_cap)
                pb_a = cap * torch.tanh(pb_a / cap)
                pb_a = pb_a - (pb_a * v).sum(-1, keepdim=True) / v_cnt
                pb = pb_a.to(score.dtype)
            else:
                pb = pb.to(score.dtype)
            if kp is not None:
                pb = pb * kp.to(pb.dtype)
            score = score + pb
        if self.c.point_vis and vis is not None:
            score = score + self._aim_vis_bias(hq, vis, score.dtype)
        if self.c.point_span:
            s0, s1 = score[:, 0], score[:, 1]
            if first_at is not None:
                first_w = torch.where(first_at >= 0, (first_at - base).clamp(0, 2 * C - 1), -1)
            else:
                first_w = s0.masked_fill(~valid, float("-inf")).argmax(-1)
            score = torch.stack((s0, self._aim_span_bias(s1, hq, base, valid, first_w, ks)), 1)
        masked = score.masked_fill((~valid)[:, None], float("-inf"))
        if with_null:
            return masked, self._null_from_ask(ask_n)
        return masked

    def _aim_dots(self, h, keys, b, t, kn_full=None):
        """Raw pointer dot products (K, 2, 2C), query state `hq`, normed queries `ask_n`, and window `base`."""
        C, P, R = self.c.chunk, self.c.point, self.c.point_rope
        K = len(b)
        base = (t // C - 1).clamp(min=0) * C
        hq = self._aim_h(h)
        ask = self.aim(hq).unflatten(-1, (2, P))
        ask_n = self.sharp(ask) if self.c.qk_norm else ask

        if self.c.ahead and R == 0 and K > 0:
            T_k = keys.shape[1]
            k0, k1 = keys[..., :P], keys[..., P:2 * P]
            if kn_full is None:
                kn_full = self._spots_kn_full(keys)
            t_m1 = (t - 1).clamp(min=0)
            k_bnd = torch.stack((k0[b, t], k0[b, t_m1] + k1[b, t]), 0)  # (2, K, P)
            kn_bnd = self.keyed_norm(k_bnd) if self.c.qk_norm else k_bnd
            kn_self, kn_prev = kn_bnd[0], kn_bnd[1]
            ak = _aim_kernels() if on_triton(ask_n) else None
            if ak is not None and ak.can_triton_aim(ask_n):
                score = ak.aim_scores_fused(ask_n, kn_full, kn_self, kn_prev, b, t, base, 2 * C)
            else:
                at = base[:, None] + torch.arange(2 * C, device=t.device)
                mine = kn_full[b[:, None], at.clamp(max=T_k - 1)]
                score = torch.einsum("kap,kwp->kaw", ask_n, mine.to(ask_n.dtype)) / math.sqrt(P)
                w_self = (t - base).clamp(0, 2 * C - 1)
                w_prev = torch.where(t > base, (w_self - 1).clamp(min=0), 2 * C - 1)
                s_self = (ask_n * kn_self[:, None, :].to(ask_n.dtype)).sum(-1) / math.sqrt(P)
                s_prev = (ask_n * kn_prev[:, None, :].to(ask_n.dtype)).sum(-1) / math.sqrt(P)
                idx2 = torch.stack((w_prev, w_self), -1)[:, None, :].expand(-1, 2, -1)
                score = score.scatter(-1, idx2, torch.stack((s_prev, s_self), -1).to(score.dtype))
        else:
            at = base[:, None] + torch.arange(2 * C, device=t.device)
            mine = keys[b[:, None], at.clamp(max=keys.shape[1] - 1)]  # (K, 2C, S)
            if self.c.ahead:
                mine = mine[..., :P]
                for j in (1, 2):
                    on = at + j
                    more = keys[b[:, None], on.clamp(max=keys.shape[1] - 1)][..., j * P:(j + 1) * P]
                    mine = mine + more * (on <= t[:, None])[..., None]
            if self.c.qk_norm:
                mine = self.keyed_norm(mine)
            if R:
                dist = (t[:, None] - at).clamp(0, 2 * C - 1)
                C_d = P - R
                cs = self._pt_cos[dist].to(mine.dtype)
                sn = self._pt_sin[dist].to(mine.dtype)
                mr = mine[..., C_d:].unflatten(-1, (R // 2, 2))
                x0, x1 = mr[..., 0], mr[..., 1]
                rot_r = torch.stack((x0 * cs - x1 * sn, x0 * sn + x1 * cs), -1).flatten(-2)
                if self.training and self._point_rope_drop > 0.0:
                    keep_r = (torch.rand(len(h), 1, 1, device=h.device) >= self._point_rope_drop).to(rot_r.dtype)
                    rot_r = rot_r * keep_r
                mine = torch.cat((mine[..., :C_d], rot_r), -1)
            score = torch.einsum("kap,kwp->kaw", ask_n, mine.to(ask_n.dtype)) / math.sqrt(P)
        return score, hq, ask_n, base

    def aims_split(self, h, keys, b, t, with_null=False, kn_full=None, vis=None):
        """Single-call split pointer scores for sampling (`PickTF`): computes dot products + `point_pos` + `point_vis` ONCE
        and returns `(s0_masked, s1_pos, hq, base, valid, null_all)` so start-conditioned `point_span` end scores
        can be evaluated via `aims_span_end` without re-running dot products."""
        score, hq, ask_n, base = self._aim_dots(h, keys, b, t, kn_full=kn_full)
        C = self.c.chunk
        w = torch.arange(2 * C, device=t.device)
        at = base[:, None] + w
        valid = (at <= t[:, None])
        if self.c.point_pos:
            dist = (t[:, None] - at).clamp(0, 2 * C - 1)
            pw = self.aim_pos(hq).unflatten(-1, (2, 8))
            basis = self._pt_pos_basis[dist].to(pw.dtype)
            pb = torch.einsum("kab,kwb->kaw", pw, basis)
            if self.c.point_pos_cap > 0.0:
                acc = torch.float32 if pb.dtype in (torch.float16, torch.bfloat16) else pb.dtype
                pb_a = pb.to(acc)
                v = valid[:, None, :].to(acc)
                v_cnt = v.sum(-1, keepdim=True).clamp(min=1.0)
                pb_a = pb_a - (pb_a * v).sum(-1, keepdim=True) / v_cnt
                cap = float(self.c.point_pos_cap)
                pb_a = cap * torch.tanh(pb_a / cap)
                pb_a = pb_a - (pb_a * v).sum(-1, keepdim=True) / v_cnt
                pb = pb_a.to(score.dtype)
            else:
                pb = pb.to(score.dtype)
            score = score + pb
        if self.c.point_vis and vis is not None:
            score = score + self._aim_vis_bias(hq, vis, score.dtype)
        s0_masked = score[:, 0].masked_fill(~valid, float("-inf"))
        null_all = self._null_from_ask(ask_n) if with_null else None
        return s0_masked, score[:, 1], hq, base, valid, null_all

    def aims_span_end(self, s1_pos, hq, base, valid, first_w):
        """Compute causally masked end scores (K, 2C) from `aims_split`'s `s1_pos` conditioned on window start `first_w`."""
        s1 = self._aim_span_bias(s1_pos, hq, base, valid, first_w) if self.c.point_span else s1_pos
        return s1.masked_fill(~valid, float("-inf"))

    def aims(self, h, keys, b, t, with_null=False, first_at=None, kn_full=None, vis=None):
        """How strongly rows (b, t), whose states are h (K, d), point at each position of their
        attention windows: the chunk before and their own up to themselves. keys: `spot` of every
        position, (B, T, point). -> scores (K, 2, 2 * chunk) for the first and for the last token
        of the stretch, -inf after t, and the position each window starts at (K,).
        with_null: also return `nulls` computed from the exact same query `ask` (shares dropout mask).
        first_at: optional gold start positions (K,) in absolute coordinates (-2/-1 for nowhere);
          at inference (None), start-conditioned `point_span` uses `score[:, 0].argmax(-1)`.
        kn_full: optional precomputed `_spots_kn_full(keys)` shared across passes.
        vis: optional (K, 2, 2C) `[v_prev, v_hist]` visited-span features for `Config.point_vis`."""
        K = len(b)
        score, hq, ask_n, base = self._aim_dots(h, keys, b, t, kn_full=kn_full)

        kp = ks = None
        if self.training and self._point_pos_drop > 0.0:
            if self.c.point_pos:
                kp = (torch.rand(K, 1, 1, device=h.device) >= self._point_pos_drop)
            if self.c.point_span:
                ks = (torch.rand(K, 1, device=h.device) >= self._point_pos_drop)
        use_post_c = self.training and self.quick_aim_post is not None and torch.is_grad_enabled() and K > 1
        if use_post_c:
            for td in (score, hq, ask_n, t, base, first_at, kp, ks, vis):
                if td is not None and td.ndim >= 1 and td.shape[0] > 1:
                    torch._dynamo.maybe_mark_dynamic(td, 0)
        post_fn = self.quick_aim_post if use_post_c else self._aim_post
        out_p = post_fn(score, hq, ask_n, t, base, first_at, kp, ks, with_null, vis)
        if with_null:
            return out_p[0], base, out_p[1]
        return out_p, base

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
        ask = self._aim_q(h)
        ask_n = self.sharp(ask) if self.c.qk_norm else ask
        return self._null_from_ask(ask_n)

    def sharp(self, ask):
        """`qk_norm`: the pointer's queries at unit size, times their gains and the pointer's scale."""
        return F.rms_norm(wide(ask), ask.shape[-1:], eps=1e-6) * self.aim_gain * self.aim_scale.exp()

    def keyed_norm(self, key):
        """`qk_norm`: a place's key (its own and what the places after it add, summed) at unit size, times its gains."""
        return F.rms_norm(wide(key), key.shape[-1:], eps=1e-6) * self.spot_gain

    def _aim_pick_decode(self, h_sel, keys, b, t_eff, kn_full=None, vis=None):
        """Fast decode pointer pick -> `(first, last, base, keep_or_None)`.
        Uses single-launch Triton `aim_post_pick_fused` on CUDA (replaces ~60 eager fp32 launches with 1 launch)."""
        c = self.c
        span_lim = max(SPAN, 2 * c.chunk)
        ak = _aim_kernels() if (not torch.is_grad_enabled() and not self.training and on_triton(h_sel)) else None
        if ak is not None:
            score, hq, ask_n, base = self._aim_dots(h_sel, keys, b, t_eff, kn_full=kn_full)
            if ak.can_triton_aim_post_pick(score):
                pw = self.aim_pos(hq) if c.point_pos else None
                pb = self._pt_pos_basis if c.point_pos else None
                vw = self.aim_vis(hq) if (c.point_vis and vis is not None and c.point_vis_cap > 0.0) else None
                sw = self.aim_span(hq) if c.point_span else None
                sb = (self._pt_span_basis if c.point_span_mono else self._pt_pos_basis) if c.point_span else None
                first, last, s0_max = ak.aim_post_pick_fused(
                    score, t_eff, base, span_lim,
                    pw=pw, pbasis=pb, pos_cap=c.point_pos_cap,
                    vw=vw, vis=vis, vis_cap=c.point_vis_cap,
                    sw=sw, sbasis=sb,
                )
                keep = (s0_max > self._null_from_ask(ask_n)[:, 0].float()) if c.nowhere else None
                return first, last, base, keep
        if c.nowhere:
            score, base, null_all = self.aims(h_sel, keys, b, t_eff, with_null=True, kn_full=kn_full, vis=vis)
            keep = score[:, 0].max(-1).values.float() > null_all[:, 0].float()
        else:
            score, base = self.aims(h_sel, keys, b, t_eff, kn_full=kn_full, vis=vis)
            keep = None
        first, w = score[:, 0].argmax(-1), _arange(0, score.shape[-1], h_sel.device)
        last = score[:, 1].masked_fill((w < first[:, None]) | (w >= first[:, None] + span_lim), float("-inf")).argmax(-1)
        return first, last, base, keep

    def repoint(self, h, place, keys, on, given=None, aimed=None, here=None, place_cs=None, gate=None, kn_full=None, vis_pts=None, vis_step=None, vis_out=None):
        """What the next pass reads back from the place this pass points at: the states the prelude
        left at the first and at the last token of the stretch, scaled by `aimed` (and with `point_mid`,
        the mean over the whole stretch `[first..last]`, scaled by `aimed_mid`). -> (B, T, d),
        zero where the pass points nowhere. The stretch can be any length: the pass names its two
        ends, and what stands between them is in the window for the next pass to read.

        place: the prelude's states, normed, (B, T, d); keys: `spot` of them.
        given: (B, 2, T) the positions the data has for this pass, -1 for none (training).
        Without it the place is the model's own: where `says` holds that the pass has a thought
        and points, the first token is the position its query scores highest in the window, and
        the last the best of that position and the SPAN - 1 after it.
        aimed: a list that collects the positions, (B, T, 2) with -1 for none.
        here: inference has one state a stream, h (B, 1, d): the newest token's, which stands at
        position `here` of `place`.
        gate: optional precomputed `self.says(h)` shared with `reread`.
        vis_pts: optional list of prior `(B, 2, T)` spans from `forward()` for `Config.point_vis`.
        vis_step: optional `(B, 2, 2C)` `[v_prev, v_hist]` tensor from `step()` for `Config.point_vis`.
        vis_out: optional list receiving this pass's chosen `(B, 2, T)` int32 spans (`-1` where inactive/nowhere)."""
        (B, T, d), c = h.shape, self.c
        skip_any_chk = False
        if given is None:
            g = self.says(h) if gate is None else gate
            has = (g[..., 0] > 0) & (g[..., -1] > 0) & on
            if (not torch.is_grad_enabled()) and (here is not None) and T == 1 and B <= 256:
                # Zero-sync inference fast path: skips `any()`/`nonzero()`/`b[keep]` GPU->CPU stalls!
                b = _arange(0, B, h.device)
                t_eff = here if torch.is_tensor(here) else torch.full((B,), here, dtype=torch.long, device=h.device)
                first, last, base, keep_n = self._aim_pick_decode(h[:, 0], keys, b, t_eff, kn_full=kn_full, vis=vis_step)
                keep = has[:, 0] if keep_n is None else (has[:, 0] & keep_n)
                given = torch.stack((torch.where(keep, base + first, -1), torch.where(keep, base + last, -1)), 1).unsqueeze(-1)
                skip_any_chk = True
            else:
                given = torch.full((B, 2, T), -1, device=h.device)
                if has.any():
                    b, t = has.nonzero(as_tuple=True)
                    t_eff = t if here is None else (here.index_select(0, b) if torch.is_tensor(here) else torch.full_like(t, here))
                    vis = None
                    if c.point_vis:
                        if vis_step is not None:
                            vis = vis_step[b]
                        elif vis_pts:
                            spans = torch.stack([vp[b, :, t] for vp in vis_pts], 1)
                            base_bt = (t_eff // c.chunk - 1).clamp(min=0) * c.chunk
                            vis = self._vis_from_spans(spans, len(vis_pts), base_bt)
                    first, last, base, keep = self._aim_pick_decode(h[b, t], keys, b, t_eff, kn_full=kn_full, vis=vis)
                    if keep is not None:
                        given[b, 0, t] = torch.where(keep, base + first, -1)
                        given[b, 1, t] = torch.where(keep, base + last, -1)
                    else:
                        given[b, 0, t], given[b, 1, t] = base + first, base + last
        has = (given[:, 0] >= 0) & on
        if aimed is not None:
            aimed.append(torch.where(has[..., None], given.transpose(1, 2), -1))
        if vis_out is not None:
            vis_out.append(torch.where(has[:, None, :], given, -1).to(torch.int32))
        if (not skip_any_chk) and (not torch.is_grad_enabled()) and (not has.any()):
            return h.new_zeros(h.shape)
        if (not torch.is_grad_enabled()) and (here is not None) and T == 1 and on_triton(place) and d <= 512:
            sk = _step_kernels()
            if sk is not None:
                cs = None
                if c.point_mid:
                    cs = self._place_cs(place) if (place_cs is None or isinstance(place_cs, tuple)) else place_cs
                return sk.repoint_read_step(
                    place, cs, given[:, 0, 0], given[:, 1, 0], has[:, 0], here,
                    self.aimed, self.aimed_mid if c.point_mid else None,
                    self.aimed_ctx if c.point_ctx else None,
                ).to(h.dtype)
        at = given.clamp(min=0)[..., None].expand(-1, -1, -1, d)  # (B, 2, T, d)
        got = place.gather(1, at[:, 0]) * self.aimed[0] + place.gather(1, at[:, 1]) * self.aimed[1]
        if c.point_mid:
            p0, p1 = given[:, 0].clamp(min=0), given[:, 1].clamp(min=0)
            p1c = torch.maximum(p0, p1)
            cs = self._place_cs(place) if (place_cs is None or isinstance(place_cs, tuple)) else place_cs
            mid = (cs.gather(1, (p1c + 1)[..., None].expand(-1, -1, d)) - cs.gather(1, p0[..., None].expand(-1, -1, d))) / (p1c - p0 + 1).to(cs.dtype)[..., None]
            got = got + mid.to(got.dtype) * self.aimed_mid
        if c.point_ctx:
            p0, p1 = given[:, 0].clamp(min=0), given[:, 1].clamp(min=0)
            p1c = torch.maximum(p0, p1)
            if here is None:
                pos = torch.arange(T, device=h.device)[None]
                base = (pos // c.chunk - 1).clamp(min=0) * c.chunk
                hi_t = pos
            else:
                base = 0
                hi_t = here[:, None] if torch.is_tensor(here) else torch.as_tensor(here, device=h.device)
            p_lo = (p0 - 1).clamp(min=0)[..., None].expand(-1, -1, d)
            p_hi = torch.minimum(p1c + 1, hi_t).clamp(max=place.shape[1] - 1)[..., None].expand(-1, -1, d)
            vl = place.gather(1, p_lo) * (p0 > base).to(place.dtype)[..., None]
            vr = place.gather(1, p_hi) * (p1c < hi_t).to(place.dtype)[..., None]
            got = got + (vl * self.aimed_ctx[0] + vr * self.aimed_ctx[1]).to(got.dtype)
        return (got * has[..., None]).to(h.dtype)

    def _pre_frozen(self):
        """True iff every parameter touched by `_open` + `lex_ent` has `requires_grad == False`."""
        v_in = getattr(self, "vocab_in", None) if self.c.untied_vocab else getattr(self, "vocab", None)
        if isinstance(v_in, nn.Parameter) and v_in.requires_grad:
            return False
        parts = (
            self.emb,
            self.word_in if (self.c.words and self.c.in_proj) else getattr(self, "word", None),
            getattr(self, "spell", None),
            self.pre,
            getattr(self, "lex_ent", None),
        )
        if self.c.block_attn_res and hasattr(self, "pre_ar_q") and self.pre_ar_q.requires_grad:
            return False
        return all(not p.requires_grad for m in parts if m is not None for p in m.parameters())

    COMPACT_MIN_K = 64  # active-row threshold for dynamic compaction in `beyond()` (below 64 fits in 1-2 warps: avoid sync stalls)

    def forward(self, idx, overlay=True, thr=0.5, explore=None, deep=False, sets=None, load_at=None, spent=None, thoughts=None, said=None,
                cis=None, points=None, aimed=None, rest=False, far=None, head=True, fed=None, keyed=True, count=None, once=None, selfed=None, pushed=None, ent_hard=None,
                ran=None, pick=None, cap=None, unstack=False, doc_id=None, retro_spent=None):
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
        self._sync_moe_casts(dev)
        C, n, table = c.chunk, idx.shape[1] // c.chunk, self.table() if head or not deep or thoughts is None else None
        D = c.max_loops
        top = c.top if cap is None else min(c.top, max(D, int(cap)))
        real = idx != PAD
        whole = dense = kept = None
        if top > 1 and D > 1 and deep and not rest and self.split and explore is not None:
            whole = (explore | ~real).all(1)
            dense = whole.nonzero()[:, 0]
            kept = sets.only(dense, B) if isinstance(sets, Loaded) else None
        ent_pre_bt = ent_hard[2].nonzero(as_tuple=True) if ent_hard is not None else None
        bm_doc = getattr(self, "_bm_doc", None)
        if doc_id is not None and bm_doc is None:
            bm_doc = varlen_mask_2chunk_doc(doc_id, C)
        doc_c = doc_id.view(B, n, C) if doc_id is not None else None
        doc_end = doc_c[:, :, -1] if doc_c is not None else None
        no_pre_grad = (ran is not None and torch.is_grad_enabled() and self._pre_frozen())
        if no_pre_grad:
            with torch.no_grad():
                x, cis, v0 = self._open(idx, cis, keep_v=True, bm_doc=bm_doc)
                lex_dM = None
                if c.lex_ent and overlay and self._lex_active:
                    x, lex_dM = self.lex_ent(idx, x, C, keep_last=False, doc_id=doc_id)
        else:
            x, cis, v0 = self._open(idx, cis, keep_v=True, bm_doc=bm_doc)
            lex_dM = None
            if c.lex_ent and overlay and self._lex_active:
                x, lex_dM = self.lex_ent(
                    idx, x, C, keep_last=not deep,
                    quick_prep=self.quick_lex_prep if deep else None,
                    quick_step=self.quick_lex_step if deep else None,
                    doc_id=doc_id,
                )
        x_pre = x
        if deep and c.halt_delta:
            self._x_pre = x
        xa = self.anchor * x if c.anchor else None  # U4b: prelude anchor added at each pass start
        lanes = None  # N325: private mHC cross-pass lanes (allocated on pass 0 write via `_mhc_write(..., first=True)`)
        phist = None  # v6: Pass-AttnRes compact right-aligned pass history (lazy on r == 0; zero alloc on 1-pass)
        reads = fed is None or any(len(f) for f in fed)  # anything read back after a pass (a batch of stories, `fed` empty: nothing)
        place = F.rms_norm(x, x.shape[-1:]) if c.point and (keyed or reads) else None  # what stands at each position, for a pass to point at
        _sk = _span_kernels() if (c.point_mid and place is not None and on_triton(place)) else None
        if _sk is not None and _sk.can_triton_span(place):
            place_cs = _sk.shared(place) if (deep and fed is not None) else None
        else:
            place_cs = self._place_cs(place) if c.point_mid and place is not None else None
        keys = self.spots(place) if c.point and keyed else None
        kn_full = self._spots_kn_full(keys) if (keys is not None and not deep) else None
        near, one = None, lambda t: t.flatten(0, 1)  # every chunk a batch entry of its own
        both0 = None  # (pass 0, `Overlay.near_reuse`) the overlaps of the chunks' writes with one another, which pass 0 reads with (`nearby_first`)
        if sets is not None and not overlay:
            sets = None
        active = torch.ones(B, T, dtype=torch.bool, device=dev)
        if once is None and c.fed_once:
            once = fed_next(idx)
        cut, passes, records = stop_cut(thr, dev), 0, []
        xs = [] if deep and ran is None and (c.coda or c.halt_delta) else None  # with a coda or halt_delta, every pass's states before the norm
        if c.feed and reads:
            if deep and selfed is None and fed is not None:
                feeds = self.table(read=True)
                shared_feeds = self.mem.shared(feeds) if (self.mem.one_back and torch.is_grad_enabled() and feeds.requires_grad) else None
            else:
                feeds = self.feeds()
                shared_feeds = (
                    tuple(self.mem.shared(f) for f in feeds)
                    if (deep and self.mem.one_back and torch.is_grad_enabled() and all(f.requires_grad for f in feeds))
                    else None
                )
        else:
            feeds = None
            shared_feeds = None
        # With `fed`, what a pass reads back is added at the rows that have something; the weights that make it (`fed`, `aimed`)
        # get their gradient there. Read back everywhere, they got a gradient (of zero, where nothing was read back) as soon as
        # one pass after the first ran: that pass reads the states the reading back added to. A zero added to the later passes'
        # vectors keeps that (AdamW decays a weight whose gradient is zero and skips one that has none).
        tie = 0 * sum(p.sum() for p in (self.fed, *((self.aimed, *((self.aimed_mid,) if c.point_mid else ()), *((self.aimed_ctx,) if c.point_ctx else ())) if c.point else ()))) if c.feed and fed is not None else 0
        fold = lambda t: t.unflatten(1, (n, C))  # (B, T, .) -> (B, chunks, C, .)
        think = self.quick if deep and self.quick else self.think  # compiled for training's shapes only: scoring stays as written
        if think is self.quick and self.quick_sets is not None and not torch.is_grad_enabled():  # (`graphs`: none recorded for scoring)
            think = self.quick_sets
        loop_fn = self.quick_loop if deep and self.quick_loop else self.loop_blocks
        if loop_fn is self.quick_loop and self.quick_loop_sets is not None and not torch.is_grad_enabled():
            loop_fn = self.quick_loop_sets
        fed_into = self.quick_fed if deep and self.quick_fed else self.fed_into  # (training: `fed`)
        has = lambda t, r: None if t is None else t[:, r] if r < t.shape[1] else t.new_full(t[:, 0].shape, -1)  # what the data gives pass r
        rows = None  # the tokens that go on after the first D passes, (K, 2): they are run by themselves (`beyond`)
        quiet = shoved = None  # U2(c), training: tokens continuing silently past D (`_silent`), and which were pushed
        assert selfed is None or fed is not None, "self-feeding reads back at the rows the data has (`fed`)"
        going = None  # (`thin_once`) the tokens that ran pass 1, (b, t), and their sets: the later passes' thin rows, with no look at the card
        thin_xh = None  # compact `(x_base, h_base, base_p0, xk, hk, stop_k, xak, b0, t0, slot_map)` across `thin_once` passes
        thin_moe_sh = None  # step-wide atomic-free shared `(dw_fc, dw_out)` accumulators across `loop` thin passes (r >= 1)
        use_compact_thin = (unstack and deep and c.mem_pre_loop and not c.near and selfed is None
                            and (not rest or self.HARD_PASSES > 1)
                            and (c.lanes > 1 or c.pass_attn or c.infiloop)
                            and (sets is None or isinstance(sets, Loaded)))
        forced_ent = None  # U1-H: open-text positions forced through passes 1..HARD_PASSES by pass-0 uncertainty + random calibration
        mid = None  # (`loop_mid_kv`) frozen loop[0..n_loop-2] outputs (B, T, d) so loop[1:] sees mid-loop space for stopped tokens
        kv_mid = None  # frozen loop[-1] KV (B, g, T, 2*hd) from pass 0 so thin_go skips stopped-token qkv/norm/RoPE in loop[-1]
        sg_mid = None  # (`loop_split_gates` + `loop_mid_kv`) frozen last-active `sg_msg` per token so dense/fallback `loop[1:]` matches cached `kv_mid`/`Window`
        vis_pts = [] if (c.point and c.point_vis and points is None and pick is None) else None  # v23: per-pass (B, 2, T) spans for inference point_vis
        hit_dense = False
        r = 0
        while r < top:
            few = None  # the real tokens still running, (b, t), where the pass is run for them alone
            thin = None  # (`thin_fed`) the tokens still running, (b, t), where only they work out the memory's key code and read it
            thin_sets = None  # ... and the loaded sets each of them reads (`Loaded.pairs`; None: none)
            v0_k = None  # pre-gathered `v0[b, :, t]` (K, g, hd) reused across `thin_once` passes & `loop[1:]`
            parted = False  # the pass is run in two parts (`_split_pass`)
            if r and r < D and deep and not rest and self.split and explore is not None:  # a training batch of tasks
                if dense is None:
                    whole = (explore | ~real).all(1)
                    dense = whole.nonzero()[:, 0]
                    kept = sets.only(dense, B) if isinstance(sets, Loaded) else None
                b, t = (active & ~whole[:, None]).nonzero(as_tuple=True)  # the running tokens of the other rows (padding too: a pass over everything runs it)
                if len(dense) < B and len(b) <= self._alone_cap(self.alone, B * T, C):
                    parted, few = True, (b, t) if len(b) else None
            if r and (rest or not deep or ran is not None):  # where the pass looks at the card anyway (scoring, a batch of stories, RLVR replay)
                if r <= self.HARD_PASSES and going is not None:
                    thin, thin_sets, spots, v0_k = going
                else:
                    b, t = (active & real).nonzero(as_tuple=True)  # padding is never read by a token before it, and its gate is never trained
                    if not len(b):  # every token has stopped, and the passes left would change nothing
                        # With a cap above D the objective takes the passes that ran, R = r (`slm.objectives`: a pass not run has ran
                        # and explore False, and nothing of it counts); without one, it holds the last of the D passes apart (no stop
                        # target, no `says`), and they stand padded (20 November, a third review's item B)
                        if rest and deep and top == D:
                            records += [(records[-1][0], stop, torch.zeros_like(active))] * (D - r)
                            if xs is not None:
                                xs += [xs[-1]] * (D - r)
                        break  # (until 19 November scoring looked at padding too, which could keep a pass running)
                    if r < D and len(b) <= self._alone_cap(self.alone, B * T, C):
                        few = (b, t)
                    elif r < D and deep and forced_ent is not None and self.thin_fed and (self.thin_mlp or not c.loop0_frozen_kv) and c.expand and (c.n_loop < 3 or len(b) * 2 <= B * T):
                        thin, thin_sets = (b, t), sets.pairs(b, t) if isinstance(sets, Loaded) else None
                        spots = (b * n + torch.div(t, C, rounding_mode="floor"), t % C)
                        v0_k = None if v0 is None else v0[b, :, t]
                        if self.thin_once and c.explore_ent > 0 and r < self.HARD_PASSES:
                            going = (thin, thin_sets, spots, v0_k)
            elif r and r < D and deep and once is not None and not parted and (self.alone_fed or self.thin_fed) and not torch.compiler.is_compiling():
                # A training batch of tasks with the fed positions held to pass 0 (`Config.fed_once`): only the tokens the model
                # produces run on, a sixth of a batch where all of them explore (the first stage's curriculum).
                if going is not None:  # the tokens that ran pass 1, kept (`thin_once`): those that stopped since are held as they are
                    thin, thin_sets, spots, v0_k = going
                else:
                    b, t = active.nonzero(as_tuple=True)  # (padding is fed: it stopped with the prompt)
                    if len(b) and len(b) <= self._alone_cap(self.alone_fed, B * T, C):  # (none running, which p_think's draw makes rare: the pass over everything, as before)
                        few = (b, t)
                    elif len(b) and self.thin_fed and (self.thin_mlp or not c.loop0_frozen_kv) and c.expand and (c.n_loop < 3 or len(b) * 2 <= B * T):
                        thin, thin_sets = (b, t), sets.pairs(b, t) if isinstance(sets, Loaded) else None  # (a look at the card, with the one above)
                        spots = (b * n + torch.div(t, C, rounding_mode="floor"), t % C)  # their overlays and places in their chunks (`_thin_go`)
                        v0_k = None if v0 is None else v0[b, :, t]
                        going = (thin, thin_sets, spots, v0_k) if self.thin_once else None
            if r >= D:
                rows = (far if quiet is None else quiet if far is None else torch.cat((far, quiet))) if deep else (active & real).nonzero()
                if deep or len(rows) <= self._alone_cap(1 / 32, B * T, C):
                    break
                rows = None  # a gate that has not learned to stop: so many go on that a pass over everything costs less
            on = active[..., None]
            lift = self.passes[min(r, D - 1)] + tie if r else self.passes[0]
            hm = self._phist_mask(r, dev) if (r and phist is not None) else None
            if thin is None and thin_xh is not None:
                x = thin_xh[0].index_put((thin_xh[7], thin_xh[8]), thin_xh[3])
                h = thin_xh[1].index_put((thin_xh[7], thin_xh[8]), thin_xh[4])
                thin_xh = None
            if parted:  # the rows that explore whole, then the others' running tokens alone
                mid = self._mid_dense(mid)
                if c.loop0_frozen_kv and kv_mid is not None:
                    kv_mid = self._kv_mid_dense(kv_mid)
                x, h, stop, lanes, mid, phist, sg_mid, kv_mid_out = self._split_pass(x, h, stop, dense, few, lift, cis, active, seen, sets, kept, load_at, near, shared,
                                                                                     think if self.quick_sets is None else self.quick_sets, xa, lanes, r, v0, mid, phist, hm, sg_mid=sg_mid,
                                                                                     kv_mid=(kv_mid if c.loop0_frozen_kv else None))  # (`graphs`: rows that change)
                kv_mid = kv_mid_out if c.loop0_frozen_kv else None
            elif few is not None:  # the pass for the running tokens alone (`_rows_pass`, or fused `_rows_tail` for story r..D-1)
                if (rest and deep and far is None and ran is None and not c.silent_on and r < D
                        and (forced_ent is None or r >= self.HARD_PASSES)
                        and (sets is None or isinstance(sets, Loaded)) and isinstance(seen, torch.Tensor)):
                    use_kvm_rt = self._reuse_kv_mid and kv_mid is not None
                    if not use_kvm_rt:
                        mid = self._mid_dense(mid)
                    x, h, stop, more_p = self._rows_tail(x, h, stop, active, real, few, r, D, top, tie, cis, seen, sets, near,
                                                         cut, xa, lanes, v0, mid, records, xs, count, shared, phist,
                                                         kv_mid=kv_mid if use_kvm_rt else None, unstack=unstack, sg_mid=sg_mid)
                    passes = passes + more_p
                    break
                mid = self._mid_dense(mid)
                if c.loop0_frozen_kv and kv_mid is not None:
                    kv_mid = self._kv_mid_dense(kv_mid)
                x, h, stop, lanes, mid, phist, sg_mid, kv_mid_out = self._rows_pass(x, h, stop, few, lift, cis, seen, sets, load_at, near, shared, xa, lanes, v0, mid, phist, hm, sg_mid=sg_mid, deep_mode=self._is_deep_pass(r),
                                                                                    kv_mid=(kv_mid if c.loop0_frozen_kv else None))
                kv_mid = kv_mid_out if c.loop0_frozen_kv else None
            elif thin is not None:  # the blocks over everything; the key code, the reads, the norm and the stop of the running tokens alone (`thin_fed`)
                dm_r = self._is_deep_pass(r)
                if use_compact_thin and near is None and (lanes is not None or phist is not None):
                    tb, tt = thin
                    if thin_xh is not None and (tb is not thin_xh[7] or tt is not thin_xh[8]):
                        x = thin_xh[0].index_put((thin_xh[7], thin_xh[8]), thin_xh[3])
                        h = thin_xh[1].index_put((thin_xh[7], thin_xh[8]), thin_xh[4])
                        thin_xh = None
                    if thin_xh is None:
                        base_p0 = x if xa is None else x + xa
                        sm_t = torch.full((B, T), -1, dtype=torch.int32, device=dev)
                        sm_t[tb, tt] = torch.arange(len(tb), dtype=torch.int32, device=dev)
                        if c.loop0_frozen_kv:
                            kv0_base = None
                        elif len(self.loop) and self.loop[0].canon is None and self.thin_mlp:
                            kv0_base = self.loop[0].kv_precompute_base(base_p0, passes=self.passes[:D] + tie)
                        else:
                            kv0_base = None
                        kv0_sh = None
                        if (kv0_base is not None and self.n628_shared_kv0 and base_p0.is_cuda
                                and torch.is_grad_enabled() and not torch.compiler.is_compiling()):
                            kp_c = _kv_pack_kernels()
                            blk0_k = self.loop[0]
                            if kp_c is not None and kp_c.USE_SHARED_DKV0 and kp_c.can_triton_kv_pack(kv0_base[0], blk0_k.g, blk0_k.hd):
                                kv0_sh = kp_c.kv0_pack_shared(kv0_base[0])
                        thin_idx_c = None
                        if len(self.loop) and base_p0.is_cuda:
                            ts_c = _thin_sdpa_kernels()
                            blk0_c = self.loop[0]
                            if ts_c is not None and ts_c.can_triton_thin_sdpa_cfg(base_p0, blk0_c.qkv.weight.dtype, C, blk0_c.h, blk0_c.g, blk0_c.hd):
                                thin_idx_c = ts_c.prepare_thin_sdpa_index(tb, tt, B, T, C)
                        thin_xh = [x, h, base_p0, x[tb, tt], h[tb, tt], stop[tb, tt], None if xa is None else xa[tb, tt], tb, tt, sm_t, kv0_base, thin_idx_c, kv0_sh]
                    if not dm_r and thin_moe_sh is None and deep and c.moe_experts > 0 and c.moe_loop and torch.is_grad_enabled() and x.is_cuda and not torch.compiler.is_compiling():
                        _mm_dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else thin_xh[3].dtype
                        _mk_m = _moe_kernels() if _mm_dt in (torch.bfloat16, torch.float16) else None
                        if (_mk_m is not None and len(self.loop) > 0
                                and all(blk.moe is not None and blk.moe.top_k == 2 and blk.moe.n_experts <= 16
                                        and blk.moe.act is relu2 for blk in self.loop)):
                            thin_moe_sh = [_mk_m.moe_dw_shared(blk.moe.w_fc, blk.moe.w_out) for blk in self.loop]
                    stop, lanes, mid, phist, kv_mid = self._thin_go_compact(
                        thin_xh, stop, lift, cis, on, thin, spots, seen, shared, sets, load_at, thin_sets, deep,
                        lanes, v0, mid, phist, hm, kv_mid, v0_k=v0_k, moe_shared=(None if dm_r else thin_moe_sh),
                        deep_mode=dm_r, pass_idx=min(r, D - 1),
                    )
                else:
                    if thin_xh is not None:
                        x = thin_xh[0].index_put((thin_xh[7], thin_xh[8]), thin_xh[3])
                        h = thin_xh[1].index_put((thin_xh[7], thin_xh[8]), thin_xh[4])
                        thin_xh = None
                    x, h, stop, lanes, mid, phist, kv_mid = self._thin_go(x, h, stop, lift, cis, on, thin, spots, seen, shared, sets, load_at, thin_sets, near, deep, xa, lanes, v0, mid, phist, hm, kv_mid, v0_k=v0_k, deep_mode=dm_r)
            elif r > 0 and deep and c.n_loop >= 3 and c.mem_pre_loop and near is None and torch.is_grad_enabled() and not torch.compiler.is_compiling():
                hit_dense = True
                mid = self._mid_dense(mid)
                dl = self._lanes_dense(lanes, B, T) if lanes is not None else None
                dp = self._phist_dense(phist, B, T) if phist is not None else None
                x, h, stop, dl, dp, mid, kv_mid, sg_mid = self._dense_pass_pre_loop_ckpt(
                    x, xa, dl, dp, mid, lift, on, cis, seen, shared, sets, load_at, v0, hm, stop, loop_fn, n, C, dev,
                    bm_doc=bm_doc, doc_c=doc_c, doc_end=doc_end, sg_mid=sg_mid, deep_mode=self._is_deep_pass(r),
                    kv_l0=(self._kv_mid_dense(kv_mid)[0] if (c.loop0_frozen_kv and kv_mid is not None) else None),
                )
                if dl is not None:
                    lanes = ("dense", dl)
                if dp is not None:
                    phist = ("dense", dp)
            else:
                mid = self._mid_dense(mid)
                x_prev = x
                begin = x if xa is None else x + xa
                hn_in = self.norm(x) if (r and (lanes is not None or phist is not None or c.step_gate or c.loop_split_gates)) else None
                if r and lanes is not None:
                    dl = self._lanes_dense(lanes, B, T)
                    lanes = ("dense", dl)
                    begin = begin + torch.where(on, self._mhc_read(hn_in, dl), 0)
                if r and phist is not None:
                    dp = self._phist_dense(phist, B, T)
                    phist = ("dense", dp)
                    begin = begin + torch.where(on, self._ares_read(hn_in, dp, hm), 0)
                sg_msg = self._sg_msg(hn_in, begin, x, lift, on) if (r and c.loop_split_gates) else None
                if sg_msg is not None and c.loop_mid_kv and len(self.loop) > 1:
                    sg_mid = sg_msg if sg_mid is None else torch.where(on, sg_msg, sg_mid)
                do_think_ckpt = (
                    deep and c.n_loop >= 3 and torch.is_grad_enabled() and not torch.compiler.is_compiling()
                    and (
                        r > 0
                        or (
                            self.think_ckpt_p0
                            if self.think_ckpt_p0 is not None
                            else (self._burst_p0 or not (begin.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16))
                        )
                    )
                )
                if c.mem_pre_loop:
                    y_in = begin + lift
                    h, q, z = self.mem.query_heads(y_in) if self.mem.read_h > 1 else self.mem.query(y_in)
                else:
                    sgkw = {}
                    if sg_msg is not None:
                        sgkw["sg_msg"] = sg_msg
                        if sg_mid is not None and sg_mid is not sg_msg:
                            sgkw["sg_mid"] = sg_mid
                    if r > 0 and c.loop_mid_mlp_only and len(self.loop) >= 3:
                        sgkw["r_gt0"] = True
                    if r > 0 and c.loop0_frozen_kv and kv_mid is not None:
                        sgkw["r_gt0"] = True
                        sgkw["kv_l0"] = self._kv_mid_dense(kv_mid)[0]
                    if self._is_deep_pass(r):
                        sgkw["deep_mode"] = True
                    if do_think_ckpt:
                        if bm_doc is not None:
                            t_ckpt = self.quick_think_ckpt_doc if self.quick_think_ckpt_doc is not None else self._think_ckpt
                            out_t = t_ckpt(begin, lift, on, cis, v0=v0, mid=mid, bm=bm_doc, **sgkw)
                        else:
                            t_ckpt = self.quick_think_ckpt if self.quick_think_ckpt is not None else self._think_ckpt
                            bm_t = block_mask_2chunk(T, C, dev) if self.quick_think_ckpt is not None else None
                            out_t = t_ckpt(begin, lift, on, cis, v0=v0, mid=mid, bm=bm_t, **sgkw) if bm_t is not None else t_ckpt(begin, lift, on, cis, v0=v0, mid=mid, **sgkw)
                    else:
                        vkw = {} if v0 is None else {"v0": v0}
                        if mid is not None:
                            vkw["mid"] = mid
                        vkw.update(sgkw)
                        if bm_doc is not None:
                            vkw["bm"] = bm_doc
                            tfn = self.quick_think_doc if (deep and self.quick_think_doc is not None and think is not self.think) else self.think
                            out_t = tfn(begin, lift, on, cis, **vkw)
                        else:
                            if think is self.quick or think is self.quick_sets:
                                vkw["bm"] = block_mask_2chunk(T, C, dev)
                            out_t = think(begin, lift, on, cis, **vkw)
                    y, h, q, z = out_t[:4]
                    if c.loop_mid_kv and len(self.loop) > 1:
                        mid, kv_mid = out_t[4], out_t[5]
                if r == 0:  # the overlay as each chunk sees it: everything written by the chunks before
                    q_w = q[..., 0, :] if self.mem.read_h > 1 else q
                    z_w = self.mem.each(z, lambda t: t[..., 0, :]) if self.mem.read_h > 1 else z
                    kq, kz = fold(_shift(q_w)), self.mem.each(z_w, lambda t: fold(_shift(t)))  # write keys: the token before
                    real_w = real if doc_end is None else (real & (doc_id == doc_end.repeat_interleave(C, dim=1)) & (F.pad(doc_id[:, :-1], (1, 0), value=-1) == doc_id))
                    v_flat, g_flat = self.mem.record(h, real_w)
                    v, g = fold(v_flat), fold(g_flat)
                    if spent is not None:
                        spent.append(g.sum())
                    skip_last = deep and self._skip_last_write and overlay
                    if skip_last and n == 1:
                        if self.mem.retro_d and (spent is not None or retro_spent is not None):
                            g_r_last = torch.sigmoid(wide(self.mem.retro_g(h))) * real_w[..., None]
                            g_r_sum = g_r_last.sum()
                            if spent is not None:
                                spent.append(g_r_sum)
                            if retro_spent is not None:
                                retro_spent.append(g_r_sum)
                        kq_w = kz_w = v_w = g_w = None
                    elif skip_last:
                        kq_w, v_w, g_w = kq[:, :-1], v[:, :-1], g[:, :-1]
                        kz_w = self.mem.each(kz, lambda t: t[:, :-1])
                        if self.mem.retro_d:
                            T_use = (n - 1) * C
                            cis_r = rope(0, T_use, self.mem.retro_d, dev)
                            rfn = self.quick_retro if self.quick_retro is not None else self.mem.retro_record
                            kq_r, kz_r, v_r, g_r = rfn(h[:, :T_use].contiguous(), v_flat[:, :T_use].contiguous(), real_w[:, :T_use].contiguous(), cis_r, C)
                            if spent is not None or retro_spent is not None:
                                g_r_last = torch.sigmoid(wide(self.mem.retro_g(h[:, T_use:]))) * real_w[:, T_use:, None]
                                g_r_sum = g_r.sum() + g_r_last.sum()
                                if spent is not None:
                                    spent.append(g_r_sum)
                                if retro_spent is not None:
                                    retro_spent.append(g_r_sum)
                            fold_r = lambda t: t.unflatten(1, (-1, C * self.mem.retro_h))
                            kq_w, kz_w, v_w, g_w = self.mem.join_writes(
                                (kq_w, kz_w, v_w, g_w),
                                (fold_r(kq_r), self.mem.each(kz_r, fold_r), fold_r(v_r), fold_r(g_r)),
                                dim=2,
                            )
                    else:
                        kq_w, kz_w, v_w, g_w = kq, kz, v, g
                        if self.mem.retro_d and overlay:
                            cis_r = rope(0, T, self.mem.retro_d, dev)
                            rfn = self.quick_retro if (deep and self.quick_retro is not None) else self.mem.retro_record
                            kq_r, kz_r, v_r, g_r = rfn(h, v_flat, real_w, cis_r, C)
                            if spent is not None or retro_spent is not None:
                                g_r_sum = g_r.sum()
                                if spent is not None:
                                    spent.append(g_r_sum)
                                if retro_spent is not None:
                                    retro_spent.append(g_r_sum)
                            fold_r = lambda t: t.unflatten(1, (-1, C * self.mem.retro_h))
                            kq_w, kz_w, v_w, g_w = self.mem.join_writes(
                                (kq, kz, v, g),
                                (fold_r(kq_r), self.mem.each(kz_r, fold_r), fold_r(v_r), fold_r(g_r)),
                                dim=2,
                            )
                    dM, seen = q.new_zeros(B, c.expand or c.dk, c.dv), []
                    zero = dM  # (the overlay before anything is written: the first chunk's write, where no set joins it, is `write_first`)
                    if overlay and c.expand:
                        plan = [] if kq_w is None else self.mem.plan(kq_w, kz_w, v_w, g_w, quick=self.quick_plan if deep else None)
                    else:
                        plan = None
                    write = self.quick_write if deep and self.quick_write is not None else self.mem.write  # (training: compiled)
                    write0 = self.quick_write_first if deep and self.quick_write_first is not None else self.mem.write_first
                    # (`back_reuse`, training with the read inside a chunk: what each chunk's write reads is kept for `inside`)
                    backs = [] if (c.near and overlay and plan is not None and deep and self.back_reuse and self.mem.fast_near
                                   and (sets is None or isinstance(sets, Loaded))) else None
                    s_decay, g_c = self.mem.set_decay, self.mem.chunk_gamma
                    eff_loaded = [] if (isinstance(sets, Loaded) and s_decay != 0.0) else None
                    eff_dense = sets.clone() if (sets is not None and not isinstance(sets, Loaded) and s_decay != 0.0) else None
                    for s in range(n):
                        seen.append(dM)
                        if sets is not None:  # sets loaded during this chunk join the overlay before it is consolidated
                            if isinstance(sets, Loaded):
                                if s_decay != 0.0:
                                    if s in sets.at:
                                        need_dM = not (deep and s == n - 1)
                                        dM_s, delta_s = sets.add_to_decayed(dM, s, s_decay, is_zero=(dM is zero), need_dM=need_dM)
                                        eff_loaded.append(delta_s)
                                        if need_dM:
                                            dM = dM_s
                                elif not (deep and s == n - 1):
                                    dM = sets.add_to(dM, s)
                            elif s_decay != 0.0:
                                hits = ((load_at >= 0) & (load_at // C == s)).nonzero(as_tuple=False)
                                if len(hits):
                                    order = torch.argsort(load_at[hits[:, 0], hits[:, 1]], stable=True)
                                    cur = dM
                                    for hi in order.tolist():
                                        rb, rs = hits[hi, 0].item(), hits[hi, 1].item()
                                        dj = sets[rb, rs].to(cur.dtype) - s_decay * cur[rb]
                                        eff_dense = eff_dense.index_put((hits[hi, 0:1], hits[hi, 1:2]), dj.to(eff_dense.dtype).unsqueeze(0))
                                        cur = cur.index_add(0, hits[hi, 0:1], dj.unsqueeze(0))
                                    if not (deep and s == n - 1):
                                        dM = cur
                            elif not (deep and s == n - 1):
                                dM = dM + torch.einsum("bs,bskv->bkv", (load_at // C == s).to(sets.dtype), sets)
                        if deep and s == n - 1:  # (training returns no overlay: what the last chunk adds and writes would never be read)
                            break
                        if doc_end is not None and s > 0 and dM is not zero:
                            dM = dM * (doc_end[:, s] == doc_end[:, s - 1])[:, None, None].to(dM.dtype)
                        decayed = (dM is not zero) and (g_c != 1.0)
                        if decayed:
                            dM = dM * g_c
                        if plan and backs is not None:
                            dM, read = (write0 if dM is zero else write)(dM, *plan[s], keep=True)
                            backs.append(read[:, :C] * (1.0 / g_c) if decayed else read[:, :C])
                        elif plan:
                            dM = (write0 if dM is zero else write)(dM, *plan[s])
                        elif overlay:
                            dM = self.mem.consolidate(dM, kq_w[:, s], self.mem.each(kz_w, lambda t: t[:, s]), v_w[:, s], g_w[:, s])
                    if eff_loaded is not None and eff_loaded:
                        eff_c = eff_loaded[0] if len(eff_loaded) == 1 else torch.cat(eff_loaded, 0)
                        if eff_c.dtype != sets.compact.dtype:
                            eff_c = eff_c.to(sets.compact.dtype)
                        if eff_c is not sets.compact:
                            eff_c = eff_c.unflatten(0, (len(sets.compact), 1))[:, 0]
                            sets = sets.with_compact(eff_c)
                    elif eff_dense is not None:
                        sets = eff_dense
                    last = seen[-1]  # (the overlay as the last chunk finds it)
                    seen = seen[0].unsqueeze(1) if len(seen) == 1 else torch.stack(seen, 1)
                    if deep and (self.quick is not None or self.quick_loop is not None):
                        torch._dynamo.maybe_mark_dynamic(seen, (0, 1))
                    shared = self.mem.shared(seen)  # (`one_back`: every read of these overlays, one backward)
                    if isinstance(sets, Loaded):
                        sets = sets.with_shared(self.mem.shared(sets.compact))  # (`one_back`: every read of loaded sets, one backward)
                    from . import fastpaths as _fp
                    if _fp._ACTIVE is not None:
                        _fp.note(
                            "one_back", "active" if self.mem.one_back else "off",
                            seen=shared is not None, seen_grad=bool(seen.requires_grad),
                            has_sets=isinstance(sets, Loaded),
                            sets=(isinstance(sets, Loaded) and sets.shared is not None),
                            sets_grad=(isinstance(sets, Loaded) and bool(sets.compact.requires_grad)),
                            feeds=0 if shared_feeds is None else (1 if isinstance(feeds, torch.Tensor) else len(shared_feeds)),
                        )
                    if c.near and overlay:  # ... and, inside the chunk, what its tokens so far would write (`Overlay.inside`)
                        if backs is not None:  # (the writes' own reads, `Overlay.written_back`)
                            back = self.mem.written_back(backs, last, kz, seen, sets, shared, zero_first=self._skip_zero_seen)
                        else:
                            back = self.mem.recall(kz, seen, shared)
                        if sets is not None:
                            back = back + (sets.loaded(self.mem, kz, n) if isinstance(sets, Loaded) else self._loaded(kz, sets, load_at, n))
                        *near, both0 = self.mem.inside(one(kq), self.mem.each(kz, one), one(v), one(g), one(back), keep=True, quick=self.quick_inside if deep else None)
                        near = (*near, self.mem.each(kz, one))  # ... and the writes' codes, for `beyond`
                z = self.mem.each(z, fold)
                if self.mem.read_h > 1:
                    if self._skip_zero_seen and n == 1 and (sets is not None or near is not None):
                        parts = []
                    else:
                        parts = [self.mem.recall_heads(z, seen, shared, skip_first=self._skip_zero_seen)]
                    if sets is not None:
                        if isinstance(sets, Loaded):
                            parts.append(sets.loaded_heads(self.mem, z, n))
                        else:
                            parts.append(torch.stack([self._loaded(self.mem.each(z, lambda t: t[..., hi, :]), sets, load_at, n) for hi in range(self.mem.read_h)], -2))
                    if near is not None and both0 is not None:
                        n0 = self.mem.nearby_first(self.mem.each(z, lambda t: one(t[..., 0, :])), *near[:3], both0).unflatten(0, (B, n))
                        if self.mem.read_h == 2:
                            n_ex = self.mem.nearby(self.mem.each(z, lambda t: one(t[..., 1, :])), *near[:3]).unflatten(0, (B, n))
                            parts.append(torch.stack((n0, n_ex), -2))
                        else:
                            n_ex = self.mem.nearby_heads(self.mem.each(z, lambda t: one(t[..., 1:, :])), *near[:3]).unflatten(0, (B, n))
                            parts.append(torch.cat((n0.unsqueeze(-2), n_ex), -2))
                        both0 = None
                    elif near is not None:
                        parts.append(self.mem.nearby_heads(self.mem.each(z, one), *near[:3]).unflatten(0, (B, n)))
                    got = self.mem.out_heads(fold(q), parts)
                else:
                    parts = [self.mem.recall(z, seen, shared)]  # what the overlay as each chunk sees it returns, ...
                    if sets is not None:  # ... the sets loaded in the chunk so far, ...
                        parts.append(sets.loaded(self.mem, z, n) if isinstance(sets, Loaded) else self._loaded(z, sets, load_at, n))
                    if near is not None and both0 is not None:  # ... and the chunk's own writes so far (pass 0: from `inside`'s overlaps), ...
                        parts.append(self.mem.nearby_first(self.mem.each(z, one), *near[:3], both0).unflatten(0, (B, n)))
                        both0 = None
                    elif near is not None:  # ... through `o` once
                        parts.append(self.mem.nearby(self.mem.each(z, one), *near[:3]).unflatten(0, (B, n)))
                    got = self.mem.out(fold(q), parts)
                if doc_c is not None and n > 1:
                    got = torch.cat((got[:, :1], got[:, 1:] * (doc_c[:, 1:] == doc_end[:, :-1, None])[..., None].to(got.dtype)), dim=1)
                if r and c.mem_gate:  # (E2) a pass after the first: the read counts where the token's gate opens
                    got = got * self._read_gate(y_in if c.mem_pre_loop else y, on, h=h).unflatten(1, (n, C))
                if c.mem_pre_loop:
                    got_flat = got.flatten(1, 2)
                    if r:
                        got_flat = torch.where(on, got_flat, 0)
                    y_mem = y_in + got_flat.to(y_in.dtype)
                    sgkw = {}
                    if sg_msg is not None:
                        sgkw["sg_msg"] = sg_msg
                        if sg_mid is not None and sg_mid is not sg_msg:
                            sgkw["sg_mid"] = sg_mid
                    if r > 0 and c.loop_mid_mlp_only and len(self.loop) >= 3:
                        sgkw["r_gt0"] = True
                    if r > 0 and c.loop0_frozen_kv and kv_mid is not None:
                        sgkw["r_gt0"] = True
                        sgkw["kv_l0"] = self._kv_mid_dense(kv_mid)[0]
                    if self._is_deep_pass(r):
                        sgkw["deep_mode"] = True
                    if do_think_ckpt:
                        if bm_doc is not None:
                            l_ckpt = self.quick_loop_ckpt_doc if self.quick_loop_ckpt_doc is not None else self._loop_ckpt
                            out_l = l_ckpt(y_mem, on, cis, v0=v0, mid=mid, bm=bm_doc, **sgkw)
                        else:
                            l_ckpt = self.quick_loop_ckpt if self.quick_loop_ckpt is not None else self._loop_ckpt
                            bm_t = block_mask_2chunk(T, C, dev) if self.quick_loop_ckpt is not None else None
                            out_l = l_ckpt(y_mem, on, cis, v0=v0, mid=mid, bm=bm_t, **sgkw) if bm_t is not None else l_ckpt(y_mem, on, cis, v0=v0, mid=mid, **sgkw)
                    else:
                        lkw = {} if v0 is None else {"v0": v0}
                        if mid is not None:
                            lkw["mid"] = mid
                        lkw.update(sgkw)
                        if bm_doc is not None:
                            lkw["bm"] = bm_doc
                            lfn = self.quick_loop_doc if (deep and self.quick_loop_doc is not None and loop_fn is not self.loop_blocks) else self.loop_blocks
                            out_l = lfn(y_mem, on, cis, **lkw)
                        else:
                            if loop_fn is self.quick_loop or loop_fn is self.quick_loop_sets:
                                lkw["bm"] = block_mask_2chunk(T, C, dev)
                            out_l = loop_fn(y_mem, on, cis, **lkw)
                    if c.loop_mid_kv and len(self.loop) > 1:
                        x_new, mid, kv_mid = out_l
                    else:
                        x_new = out_l
                else:
                    x_new = y + got.flatten(1, 2)
                if r and c.step_gate:
                    dx = x_new - x
                    gd = None if self._u1_gdrop is None else self._u1_gdrop[..., None]
                    x_new = x + self._step_gate(hn_in, dx, gd) * dx
                x = torch.where(on, x_new, x)
                if not r and deep and self.quick_pass0_halt is not None:
                    h, stop_new = self._pass0_halt(x, x_prev)
                else:
                    h = self.norm(x)
                    stop_new = self._halt(h, x, x_prev)
                if c.lanes > 1:
                    if r == 0:
                        lanes = ("p0", h, x_new, begin)  # lazy pass-0 write: delta computed only for running tokens at r >= 1
                    else:
                        dl = self._lanes_dense(lanes, B, T)
                        lanes = ("dense", torch.where(on[..., None], self._mhc_write(h, x_new - begin, dl), dl))
                if c.pass_attn or c.infiloop:
                    if r == 0:
                        phist = ("p0", x_pre, h, x_new, begin)  # lazy pass-0 ring/summary: materialized only for running tokens at r >= 1
                    else:
                        dp = self._phist_dense(phist, B, T)
                        phist = ("dense", self._phist_push(dp, h, on, delta=(x_new - begin) if c.loopback else None))
                stop = torch.where(on[..., 0], stop_new, stop) if (r and c.halt_delta) else stop_new
            if deep:
                if thin_xh is not None:
                    records.append((("sparse", thin_xh[1], thin_xh[4], thin_xh[7], thin_xh[8], thin_xh[9]), stop, active))
                    if xs is not None:
                        xs.append(("sparse", thin_xh[0], thin_xh[3], thin_xh[7], thin_xh[8], thin_xh[9]))
                else:
                    records.append((h, stop, active))
                    if xs is not None:
                        xs.append(x)
            passes = passes + (active & real).sum()
            if count is not None:
                count += active & real
            if r == 0 and ent_hard is not None:  # U1-H: pick high-entropy + random easy calibration tokens from pass 0 (no target peek)
                forced_ent, is_rand = self._ent_hard(x, h, cis, *ent_hard, pre_bt=ent_pre_bt, bm_doc=bm_doc)
                self._u1_rand = is_rand
                gate_open = (active & real & ~(stop > cut) & ent_hard[2]).sum()
                self.u1_seen = ((forced_ent & ~is_rand).sum(), is_rand.sum(), gate_open)
            own = r >= D - 1 and top > D  # going on past the first D passes: the gate's own word, and a thought said (`onward`)
            if pick is not None:
                active, given_r, where_r = pick.main_step(self, r, h, stop, cut, active, real, once, table, place, keys, kn_full=kn_full, top=top)
            elif own and deep:  # training: the tokens the data has a longer chain for go on, and no others
                if c.silent_on and far is not None and ran is None:  # U2(c): and those whose gate says so (or pushed), silently
                    quiet, shoved = self._silent(active & real & ~(stop > cut.clamp(max=0)), far, None if pushed is None else pushed & active & real)
                active = torch.zeros_like(active)
                if far is not None:
                    active.index_put_((far[:, 0], far[:, 1]), torch.ones((), dtype=torch.bool, device=dev))
            elif own:
                active = active & self.onward(h, stop, cut, None if thoughts is None else has(thoughts, r).transpose(1, 2), r)
            elif ran is not None:  # RLVR replay: run the exact pass count recorded during rollout
                active = (ran > r + 1) & real
            else:
                halt = stop > cut
                if explore is not None:
                    halt = halt & ~explore
                if forced_ent is not None and r < self.HARD_PASSES:
                    halt = halt & ~forced_ent
                active = active & ~halt
            if pick is None and ran is None and not r and once is not None:  # the fed positions stop after pass 0 (`Config.fed_once`)
                active = active & ~once
            if pick is not None:
                if c.feed and r < top - 1:
                    back = self.reread(h, table, active, given_r, said, feeds)
                    if c.point:
                        back = back + self.repoint(h, place, keys, active, where_r, aimed, place_cs=place_cs, kn_full=kn_full)
                    x = x + back
            elif c.feed and r < top - 1 and not (own and deep and far is None) and fed is not None:  # training: the rows the data reads back
                if thin_xh is not None and own:
                    x = thin_xh[0].index_put((thin_xh[7], thin_xh[8]), thin_xh[3])
                    h = thin_xh[1].index_put((thin_xh[7], thin_xh[8]), thin_xh[4])
                    thin_xh = None
                if r < len(fed) and len(fed[r]):
                    b, t = fed[r][:, 0].contiguous(), fed[r][:, 1].contiguous()
                    gr = thoughts[b, r, :, t] if (thoughts is not None and r < thoughts.shape[1]) else None
                    pr = None if (points is None or not c.point or r >= points.shape[1]) else points[b, r, :, t]
                    if gr is None:
                        pass
                    elif thin_xh is not None and selfed is None:
                        fk = self.quick_fed_k if deep and self.quick_fed_k is not None else self._fed_into_k
                        idx_f = thin_xh[9][b, t]
                        thin_xh[3] = fk(thin_xh[3], thin_xh[1], idx_f, b, t, active, gr, pr, place, feeds, place_cs=place_cs, shared_feeds=shared_feeds)
                    elif selfed is not None:
                        x = self.fed_into(x, h, b, t, active, gr, pr, place, feeds, selfed[b, t], keys, place_cs, pts_all=points, pass_r=r, shared_feeds=shared_feeds)
                    elif place_cs is not None:
                        x = fed_into(x, h, b, t, active, gr, pr, place, feeds, None, None, place_cs, shared_feeds=shared_feeds)
                    else:
                        x = fed_into(x, h, b, t, active, gr, pr, place, feeds, shared_feeds=shared_feeds)
            elif c.feed and r < top - 1 and not (own and deep and far is None):
                if thin_xh is not None:
                    x = thin_xh[0].index_put((thin_xh[7], thin_xh[8]), thin_xh[3])
                    h = thin_xh[1].index_put((thin_xh[7], thin_xh[8]), thin_xh[4])
                    thin_xh = None
                back = self.reread(h, table, active, None if thoughts is None else has(thoughts, r).transpose(1, 2), said, feeds)
                if c.point:
                    own_v = [] if vis_pts is not None else None
                    back = back + self.repoint(h, place, keys, active, has(points, r), aimed, place_cs=place_cs, kn_full=kn_full, vis_pts=vis_pts, vis_out=own_v)
                    if vis_pts is not None:
                        vis_pts.append(own_v[0])
                x = x + back
            r += 1
        if rest and deep and torch.is_grad_enabled() and not torch.compiler.is_compiling():
            self._story_dense_cool = 8 if hit_dense else max(0, self._story_dense_cool - 1)
        if thin_xh is not None:
            x = thin_xh[0].index_put((thin_xh[7], thin_xh[8]), thin_xh[3])
            h = thin_xh[1].index_put((thin_xh[7], thin_xh[8]), thin_xh[4])
            thin_xh = None
        late = None
        if rows is not None and len(rows):
            use_kvm_by = self._reuse_kv_mid and kv_mid is not None
            if not use_kvm_by:
                mid = self._mid_dense(mid)
            x, more, late = self.beyond(x, rows, r, cis, seen, sets, load_at, cut, table, feeds, place, keys, thoughts, points, said, aimed, deep, near, shared,
                                        count, **({} if xa is None else {"xa": xa}),
                                        **({} if quiet is None else {"free": len(rows) - len(quiet), "pushed": shoved}),
                                        **({} if selfed is None else {"own_fed": selfed}),
                                        **({} if lanes is None else {"lanes": lanes}),
                                        **({} if v0 is None else {"v0": v0}),
                                        **({} if mid is None else {"mid": mid}),
                                        **({} if not use_kvm_by else {"kv_mid": kv_mid}),
                                        **({} if place_cs is None else {"place_cs": place_cs}),
                                        **({} if phist is None else {"phist": phist}),
                                        **({} if ran is None else {"ran": ran}),
                                        **({} if pick is None else {"pick": pick}),
                                        **({} if kn_full is None else {"kn_full": kn_full}),
                                        **({} if cap is None else {"cap": top}),
                                        **({} if vis_pts is None else {"vis_pts": vis_pts}),
                                        **({} if shared_feeds is None else {"shared_feeds": shared_feeds}),
                                        **({} if sg_mid is None else {"sg_mid": sg_mid}))
            passes = passes + more
        if deep:  # with a coda, last: every pass's states before the norm and the final states
            # Where those are all one tensor (a batch of stories in which every token stopped after its first pass: every pass's states and
            # the final ones are the states after pass 0), a view of it stands for the passes, not a stack of copies; the objective sees that (`slm.objectives`)
            # (20 November, a review's part 2, item 2); one pass alone is a view too, and that of the states a stride of 0 as well
            # (a slice of a stride-0 expand keeps it), as the objective looks for it (a third review's item B)
            stack = lambda part: torch.stack(part) if len(part) > 1 else part[0][None]
            hs_r, stops_r, rans_r = zip(*records)
            h_out = tuple(hs_r) if (unstack and len(hs_r) > 1) else stack(hs_r)
            if xs is not None:
                xs_out = (x.expand(max(len(xs), 2), *x.shape)[:len(xs)] if all(s is x for s in xs)
                          else (tuple(xs) if (unstack and len(xs) > 1) else stack(xs)))
            else:
                xs_out = None
            if c.halt_delta and not c.coda:
                self._xs_halt = xs_out
            return ([h_out, stack(stops_r), stack(rans_r), table] + [keys] * bool(c.point) + [late] * (far is not None)
                    + ([(xs_out, x)] if c.coda else []))
        for kept in (said, aimed):  # passes skipped because every token had stopped said nothing
            if kept:
                kept += [kept[-1].new_full(kept[-1].shape, -1)] * (D - 1 - len(kept))
        if c.coda:  # what the head reads: every token's final state through the blocks after the loop
            x = self._coda(x, cis, bm=bm_doc)
        info = {"dM": dM, "passes": passes, "tokens": real.sum()}
        if c.lex_ent:
            info["lex_dM"] = lex_dM
        ob = self._out_bias()
        if not head:  # the final states and the table that scores them: a caller that wants a few positions scores those (`evaluate.spoken`)
            info["table"] = table
            if ob is not None:
                info["out_bias"] = ob
            return self.project_out(self.norm(x)), info
        return F.linear(self.project_out(self.norm(x)), table, ob), info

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

    def _aim_rows(self, h, place, keys, b, t, on, given=None, place_cs=None, kn_full=None, vis_k=None):
        """`repoint` for single tokens: h (K, d), the states of the tokens at (b, t); given (K, 2).
        -> what the next pass reads back (K, d), and the places (K, 2), -1 for none."""
        c = self.c
        if given is None:
            gate = self.says(h)
            has = (gate[:, 0] > 0) & (gate[:, -1] > 0) & on
            given = torch.full((len(b), 2), -1, device=h.device)
            if has.any():
                i = has.nonzero()[:, 0]
                vis = None
                if c.point_vis and vis_k:
                    spans = torch.stack([vk[i] for vk in vis_k], 1)
                    base_i = (t[i] // c.chunk - 1).clamp(min=0) * c.chunk
                    vis = self._vis_from_spans(spans, len(vis_k), base_i)
                if c.nowhere:
                    score, base, null_all = self.aims(h[i], keys, b[i], t[i], with_null=True, kn_full=kn_full, vis=vis)
                    keep = score[:, 0].max(-1).values.float() > null_all[:, 0].float()
                    i, score, base = i[keep], score[keep], base[keep]
                else:
                    score, base = self.aims(h[i], keys, b[i], t[i], kn_full=kn_full, vis=vis)
                first, w = score[:, 0].argmax(-1), torch.arange(score.shape[-1], device=h.device)
                last = score[:, 1].masked_fill((w < first[:, None]) | (w >= first[:, None] + max(SPAN, 2 * c.chunk)), float("-inf")).argmax(-1)
                given[i, 0], given[i, 1] = base + first, base + last
        has = (given[:, 0] >= 0) & on
        if place is None:
            return h.new_zeros(h.shape), torch.full((len(b), 2), -1, device=h.device, dtype=given.dtype)
        at = given.clamp(min=0)
        got = self._span_read(place, b, at[:, 0], at[:, 1], place_cs, t=t)
        return (got * has[:, None]).to(h.dtype), torch.where(has[:, None], given, -1)

    def _use_rows_idx(self, x):
        """Whether `_rows_tail` / `_rows_pass` / `beyond` can use zero-copy indexed Triton SDPA (`slm::rows_sdpa_idx_fwd`),
        avoiding `(K, 2*C, g, 2*hd)` window copies by reading unique-spot KV tables `(U, g, 2*hd)` via `(K, 2*C)` int32 indices."""
        if not (self.rows_sdpa_indexed and x.is_cuda and on_triton(x)):
            return False
        if _rows_sdpa_kernels() is None:
            return False
        C2 = 2 * self.c.chunk
        if C2 < 64 or (C2 % 64) != 0 or not len(self.loop):
            return False
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        if dt not in (torch.bfloat16, torch.float32) or x.dtype not in (torch.bfloat16, torch.float32):
            return False
        for blk in self.loop:
            if blk.hd < 16 or blk.hd > 128 or (blk.hd & (blk.hd - 1)) != 0:
                return False
            if blk.h % blk.g != 0 or (blk.h // blk.g) not in (1, 2, 4, 8):
                return False
            if blk.qkv.weight.dtype not in (torch.bfloat16, torch.float32):
                return False
        return True

    def _windows(self, x, lift, cis, b, t, v0=None, mid=None, xa=None, kv_mid=None, indexed=False, sg_mid=None):
        """For tokens (b, t) (K,) that a pass runs by themselves (`beyond`, `_rows_pass`): their attention windows, the chunk
        before and their own, as the pass shows them before the running tokens' own keys are laid over them: the states x plus
        optional anchor `xa` plus `lift`, through each block's keys|values (`Block.kv`), worked out once for each position that
        some window holds. Avoids full-(B, T) `x + xa` and `v0.transpose.flatten` copies by gathering only `spots`, and when
        up-to-date `kv_mid` is provided, gathers `loop[1:]` K/V straight from `kv_mid` instead of recomputing `blk.kv`.
        When `indexed=True`, returns compact `(U, g, 2*hd)` unique-spot KV tables plus `back_2d (K, 2*C)` int32 instead of
        materializing `(K, 2*C, g, 2*hd)` window copies."""
        C, T, dev = self.c.chunk, x.shape[1], x.device
        base = (t // C - 1).clamp(min=0) * C
        at = base[:, None] + torch.arange(2 * C, device=dev)  # (K, 2C): the positions of each token's window
        sees = (at <= t[:, None])[:, None, None]              # ... those it attends to
        spots, back = torch.unique((b[:, None] * T + at.clamp(max=T - 1)).flatten(), return_inverse=True)
        sb, st = torch.div(spots, T, rounding_mode="floor"), spots % T
        cis_s = cis.index_select(0, st)
        v0_s = None if v0 is None else v0[sb, :, st].transpose(0, 1)[None]
        x_s = x.flatten(0, 1).index_select(0, spots)
        if xa is not None:
            x_s = x_s + xa.flatten(0, 1).index_select(0, spots)
        sg_s = None if sg_mid is None else sg_mid.flatten(0, 1).index_select(0, spots)[None]
        wins = []
        mid_idx = self._mid_mlp_idx()
        kv_spots = self._kv_mid_gather_spots(kv_mid, sb, st, x.shape[0], T) if kv_mid is not None else None
        kv_pos = 0
        for i, blk in enumerate(self.loop):
            if i == mid_idx:
                continue
            if kv_spots is not None and (i > 0 or self.c.loop0_frozen_kv):
                kv_u = kv_spots[kv_pos]
                kv_pos += 1
            elif mid is not None and i > 0:
                shown = mid[i - 1].flatten(0, 1).index_select(0, spots)[None]
                kv_u = blk.kv(shown, cis_s, v0_s, sg_msg=sg_s)[0].transpose(0, 1)
            else:
                shown = (x_s + lift)[None]
                kv_u = blk.kv(shown, cis_s, v0_s)[0].transpose(0, 1)
            wins.append(kv_u if indexed else kv_u[back].unflatten(0, (len(b), 2 * C)))
        wi, wj = ((b[:, None] == b) & (t >= base[:, None]) & (t <= t[:, None])).nonzero(as_tuple=True)
        if indexed:
            return wins, sees, wi, wj, t[wj] - base[wi], back.view(len(b), 2 * C).to(torch.int32)
        return wins, sees, wi, wj, t[wj] - base[wi]

    def _win_kv0(self, x_s, lift, cis_s, v0_s, back, K):
        """Compiled loop[0] window K/V for `_rows_tail` from pre-gathered `x_s` (U, d) + pass vector `lift`."""
        return self.loop[0].kv((x_s + lift)[None], cis_s, v0_s)[0].transpose(0, 1)[back].unflatten(0, (K, 2 * self.c.chunk))

    def _win_kv0_batch(self, x_s, lifts, cis_s, v0_s):
        """Batched loop[0] unique-spot K/V for `_RowsTailCGFn` / `PreLoopBeyondCGPool`: `x_s` (U, d), `lifts` (S, d) -> `(S, U, g, 2*hd)`.
        Factors `RMSNorm(x_s + lift) @ W_kv^T` across all `S` passes so `U` frozen spots project ONCE instead of `S` times."""
        return self.loop[0].kv_batch_factored(x_s, lifts, cis_s, v0_s).transpose(1, 2).contiguous()

    def _windows_prep(self, x, xa, cis, b, t, v0=None, mid=None, kv_mid=None, indexed=False, sg_mid=None):
        """One-shot window prep for multi-pass `_rows_tail`: gathers `x_s`, `v0_s`, `cis_s`, computes (or gathers from
        `kv_mid`) frozen `loop[1:]` windows ONCE for all remaining passes `r..D-1`, and finds overlaps `(wi, wj, ww)`.
        When `indexed=True`, `wins_rest` stays `(U, g, 2*hd)` and `back` is returned as `(K, 2*C)` int32."""
        C, T, dev = self.c.chunk, x.shape[1], x.device
        base = (t // C - 1).clamp(min=0) * C
        at = base[:, None] + torch.arange(2 * C, device=dev)
        sees = (at <= t[:, None])[:, None, None]
        spots, back = torch.unique((b[:, None] * T + at.clamp(max=T - 1)).flatten(), return_inverse=True)
        sb, st = torch.div(spots, T, rounding_mode="floor"), spots % T
        cis_s = cis.index_select(0, st)
        v0_s = None if v0 is None else v0[sb, :, st].transpose(0, 1)[None]
        x_s = x.flatten(0, 1).index_select(0, spots)
        if xa is not None:
            x_s = x_s + xa.flatten(0, 1).index_select(0, spots)
        wins_rest = []
        mid_idx = self._mid_mlp_idx()
        if kv_mid is not None:
            kv_spots = self._kv_mid_gather_spots(kv_mid, sb, st, x.shape[0], T)
            kv_pos = 0
            for i in range(0 if self.c.loop0_frozen_kv else 1, len(self.loop)):
                if i == mid_idx:
                    continue
                kv_u = kv_spots[kv_pos]
                kv_pos += 1
                wins_rest.append(kv_u if indexed else kv_u[back].unflatten(0, (len(b), 2 * C)))
        elif mid is not None:
            sg_s = None if sg_mid is None else sg_mid.flatten(0, 1).index_select(0, spots)[None]
            for i in range(1, len(self.loop)):
                if i == mid_idx:
                    continue
                shown = mid[i - 1].flatten(0, 1).index_select(0, spots)[None]
                kv_u = self.loop[i].kv(shown, cis_s, v0_s, sg_msg=sg_s)[0].transpose(0, 1)
                wins_rest.append(kv_u if indexed else kv_u[back].unflatten(0, (len(b), 2 * C)))
        wi, wj = ((b[:, None] == b) & (t >= base[:, None]) & (t <= t[:, None])).nonzero(as_tuple=True)
        back_out = back.view(len(b), 2 * C).to(torch.int32) if indexed else back
        return x_s, cis_s, v0_s, back_out, wins_rest, sees, wi, wj, t[wj] - base[wi]

    def _rows_ready(self, b, t, n, sets, near):
        """What the memory reads of tokens (b, t) need, for every pass they run: the overlay of each (its chunk's, in `seen`
        laid end to end), the sets each reads (`Loaded.pairs`), and the read inside its chunk sliced for them (`near`)."""
        own = b * n + torch.div(t, self.c.chunk, rounding_mode="floor")
        pairs = sets.pairs(b, t) if isinstance(sets, Loaded) else None
        cut = None if near is None else (near[1][own, t % self.c.chunk], near[2].index_select(0, own), *(part.index_select(0, own) for part in near[3]))
        return own, pairs, cut

    def _rows_blocks(self, xk, lift, ck, wins, sees, wi, wj, ww, on=None, v0k=None, midk=None, r_meta=None, back_2d=None, win_shared=None, sg_msg=None, moe_shared=None, deep_mode=False, keep_kv=False):
        """A pass's blocks for tokens run by themselves: states xk (K, d), rotary phases ck (K, ...), their windows
        (`_windows`), each token's keys laid over its place in the windows it stands in; on (K,): those still running
        (None: all). -> the states after the blocks (and updated midk when midk is not None, plus new_kv when keep_kv)."""
        y = xk + lift
        new_midk = [] if midk is not None else None
        new_kv = [] if keep_kv else None
        K_r = len(xk)
        rk = _rows_sdpa_kernels() if (xk.is_cuda and on_triton(xk)) else None
        mid_idx = self._mid_mlp_idx()
        win_pos = 0
        for i, blk in enumerate(self.loop):
            msh_i = None if (moe_shared is None or deep_mode) else moe_shared[i]
            if i == mid_idx:
                sg_m = blk.sg.mlp_delta(sg_msg) if (blk.sg is not None and sg_msg is not None) else None
                out = blk.mlp(y, sg_m=sg_m, moe_dw_shared=msh_i, deep_mode=deep_mode)
            else:
                win = wins[win_pos]
                skv = None if win_shared is None else win_shared[win_pos]
                win_pos += 1
                if blk.sg is not None and sg_msg is not None:
                    sg_qkv, sg_m = blk.sg.all_deltas(sg_msg)
                    sg_q, sg_f = sg_qkv[None], sg_m[:, None]
                else:
                    sg_q = sg_f = None
                q, new, gate = blk.qkv_gate(y[None], ck, v0k, sg_qkv=sg_q)  # the K tokens as one row: (1, h, K, hd) and (1, g, K, 2 * hd)
                q_k = q[0].transpose(0, 1)
                new_k = new[0].transpose(0, 1).to(win.dtype)
                if keep_kv:
                    new_kv.append(new_k)
                if back_2d is not None:
                    if rk is not None and rk.can_rows_sdpa_idx(q_k, win, back_2d, new_k):
                        if r_meta is None:
                            tlim = sees[:, 0, 0].sum(-1, dtype=torch.int32).clamp(min=1) - 1
                            bounds = torch.searchsorted(wi, torch.arange(K_r + 1, device=wi.device, dtype=wi.dtype)).to(torch.int32)
                            r_meta = (tlim, bounds, wj.to(torch.int32), ww.to(torch.int32))
                        att = rk.rows_sdpa_indexed(q_k, win, back_2d, new_k, *r_meta, shared_kv=skv, chunk_grouped=True).unsqueeze(2)
                    else:
                        win_d = win[back_2d.long()]
                        k, v = win_d.index_put((wi, ww), new_k[wj]).transpose(1, 2).chunk(2, -1)
                        grp = blk.h // blk.g
                        qg = q_k.view(K_r, blk.g, grp, blk.hd)
                        sc = wide(torch.matmul(qg, k.transpose(-1, -2)) / math.sqrt(blk.hd)).masked_fill(~sees, -1e9)
                        att = torch.matmul(torch.softmax(sc, dim=-1).to(v.dtype), v).view(K_r, blk.h, 1, blk.hd)
                elif rk is not None and rk.can_rows_sdpa(q_k, win, new_k):
                    if r_meta is None:
                        tlim = sees[:, 0, 0].sum(-1, dtype=torch.int32).clamp(min=1) - 1
                        bounds = torch.searchsorted(wi, torch.arange(K_r + 1, device=wi.device, dtype=wi.dtype)).to(torch.int32)
                        r_meta = (tlim, bounds, wj.to(torch.int32), ww.to(torch.int32))
                    att = rk.rows_sdpa_overlay(q_k, win, new_k, *r_meta).unsqueeze(2)
                else:
                    k, v = win.index_put((wi, ww), new_k[wj]).transpose(1, 2).chunk(2, -1)
                    # Native GQA L_q=1 attention (avoids CUTLASS fmha_cutlassB 64x64 tile padding: 4.8-73.9x faster on K=48..256)
                    grp = blk.h // blk.g
                    qg = q_k.view(K_r, blk.g, grp, blk.hd)
                    sc = wide(torch.matmul(qg, k.transpose(-1, -2)) / math.sqrt(blk.hd)).masked_fill(~sees, -1e9)
                    att = torch.matmul(torch.softmax(sc, dim=-1).to(v.dtype), v).view(K_r, blk.h, 1, blk.hd)
                out = blk.finish(y[:, None], att, None if gate is None else gate[0].transpose(0, 1)[:, :, None], sg_m=sg_f,
                                 moe_dw_shared=msh_i, deep_mode=deep_mode)[:, 0]
            if midk is not None and i < len(self.loop) - 1:
                y = out if on is None else torch.where(on[:, None], out, midk[i])
                new_midk.append(y)
            else:
                y = out if on is None else torch.where(on[:, None], out, y)
        if keep_kv:
            return (y, new_midk, new_kv) if midk is not None else (y, new_kv)
        return (y, new_midk) if midk is not None else y

    def _rows_mem(self, y, b, t, own, laid, sets, load_at, pairs, cut, shared=None):
        """What tokens run by themselves read from the memory after a pass's blocks: their overlays (`pick`), the sets loaded
        in their chunk, and their chunk's own writes (`nearby_rows_scatter`). -> (K, d)."""
        if self.mem.read_h > 1:
            h, q, z = self.mem.query_heads(y[None])
            z = self.mem.each(z, lambda part: part[0])
            parts = [self.mem.picked_heads(z, laid, own, shared)]
            if isinstance(sets, Loaded):
                if pairs is not None:
                    parts.append(sets.loaded_pairs_heads(z, pairs, len(b)))
            elif sets is not None:
                parts.append(torch.stack([self._loaded_rows(self.mem.each(z, lambda part: part[:, hi]), sets, load_at, b, t) for hi in range(self.mem.read_h)], -2))
            if cut is not None:
                parts.append(nearby_rows_scatter_heads(self.mem, z, cut))
            return self.mem.out_heads(q[0], parts)
        h, q, z = self.mem.query(y[None])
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

    def _rows_mem_step(self, y, laid, own, compact, pk, pl, cut, on=None, gated=False, shared=None, shared_sets=None):
        """Tensor-only memory read (+ optional `mem_gate`) for `_rows_step` and `_rows_step_full`."""
        if self.mem.read_h > 1:
            h_m, q, z = self.mem.query_heads(y[None])
            z = self.mem.each(z, lambda part: part[0])
            parts = [self.mem.picked_heads(z, laid, own, shared)]
            if pk is not None:
                (idx, val), (keys, dv) = z, compact.shape[-2:]
                H = idx.shape[1]
                idt = torch.int32 if (idx.dtype == torch.int32 and len(compact) * keys < (1 << 30)) else torch.int64
                rows_s = (idx[pk].to(idt) + pl.to(idt)[:, None, None] * keys).flatten(0, 1)
                ge = self.mem.bag(rows_s, compact.reshape(-1, dv), val[pk].flatten(0, 1).to(compact.dtype), shared_sets).view(len(pk), H, dv)
                parts.append(ge.new_zeros(len(y), H, dv).index_add(0, pk, ge))
            if cut is not None:
                parts.append(nearby_rows_scatter_heads(self.mem, z, cut))
            got, counts = self.mem.out_heads(q[0], parts), None
        else:
            h_m, q, z = self.mem.query(y[None])
            z = self.mem.each(z, lambda part: part[0])
            parts = [self.mem.picked(z, laid, own, shared)]
            if pk is not None:
                (idx, val), (keys, dv) = z, compact.shape[-2:]
                idt = torch.int32 if (idx.dtype == torch.int32 and len(compact) * keys < (1 << 30)) else torch.int64
                rows_s = idx[pk].to(idt) + pl.to(idt)[:, None] * keys
                got = self.mem.bag(rows_s, compact.reshape(-1, dv), val[pk].to(compact.dtype), shared_sets)
                parts.append(got.new_zeros(len(y), dv).index_add(0, pk, got))
            if cut is not None:
                parts.append(nearby_rows_scatter(self.mem, z, cut))
            got, counts = self.mem.out(q[0], parts), None
        if gated:
            gate, counts = self._read_gate_parts(y, None if on is None else on[:, None], h_m[0])
            got = got * gate
        return got, counts

    def _rows_step(self, xk, lift, ck, wins, sees, wi, wj, ww, laid, own, compact, pk, pl, cut, on=None, gated=False, v0k=None, midk=None, back_2d=None, sg_msg=None, deep_mode=False):
        """`_rows_blocks` and `_rows_mem` for training's sets (`Loaded`: compact (L, keys, dv), pairs pk, pl) or none, in
        tensors alone, so that it can be compiled (`compile_conv(rows=True)`: `quick_rows`, one graph for any number of
        tokens). -> the states after the pass, (K, d) (those not `on` as they were). gated: with `Config.mem_gate`, in
        training, the read counts where the token's gate opens (`_read_gate`); -> the states and the gate's numbers for the
        loss (build/es1/es2, 20 November: until then the compiled step was not used with the gate)."""
        if self.c.mem_pre_loop:
            got, counts = self._rows_mem_step(xk + lift, laid, own, compact, pk, pl, cut, on, gated)
            xk_mem = xk + (got if on is None else torch.where(on[:, None], got, 0)).to(xk.dtype)
            out_b = self._rows_blocks(xk_mem, lift, ck, wins, sees, wi, wj, ww, on, v0k, midk, back_2d=back_2d, sg_msg=sg_msg, deep_mode=deep_mode)
            new, new_midk = out_b if midk is not None else (out_b, None)
        else:
            out_b = self._rows_blocks(xk, lift, ck, wins, sees, wi, wj, ww, on, v0k, midk, back_2d=back_2d, sg_msg=sg_msg, deep_mode=deep_mode)
            y, new_midk = out_b if midk is not None else (out_b, None)
            got, counts = self._rows_mem_step(y, laid, own, compact, pk, pl, cut, on, gated)
            new = y + got
        new = new if on is None else torch.where(on[:, None], new, xk)
        if midk is not None:
            return (new, counts, new_midk) if gated else (new, new_midk)
        return (new, counts) if gated else new

    quick_rows = None  # set by `compile_conv(rows=True)`: `_rows_step`, compiled
    quick_write = None  # set by `compile_conv()`: `Overlay.write_gathered`, compiled: pass 0's write of a chunk, in training
    quick_write_first = None  # set by `compile_conv()`: `Overlay.write_first_gathered`, compiled: chunk-0 write into zero overlay
    quick_plan = None  # set by `compile_conv()`: `Overlay._plan_core`, compiled: pass-0 crowding + scale + row offsets
    quick_inside = None  # set by `compile_conv()`: `Overlay._inside_tail`, compiled: pass-0 in-chunk crowding/weights
    quick_retro = None  # set by `compile_conv()` when `c.retro_bind > 0`: `Overlay.retro_record`, compiled
    quick_lex_prep = quick_lex_step = None  # set by `compile_conv()` when `c.lex_ent > 0`: batched prep + fused chunk fold/read

    def _rows_go(self, xk, lift, ck, wins, sees, wi, wj, ww, b, t, own, laid, sets, load_at, pairs, inner, shared, on=None, v0k=None, midk=None, back_2d=None, sg_msg=None, deep_mode=False, keep_kv=False):
        """A pass of tokens run by themselves: compiled (`quick_rows`) where it can be (training: its sets, no `shared`), else
        as written; scoring runs it as written, as evaluate.py does (until 20 November the compiled step ran in a run's own
        evaluations too: the same numbers to rounding). -> (K, d) (or ((K, d), new_midk[, new_kv]))."""
        if not keep_kv and self.quick_rows is not None and shared is None and (sets is None or isinstance(sets, Loaded)) and isinstance(laid, torch.Tensor) \
                and torch.is_grad_enabled():
            pk, pl = pairs if pairs is not None else (None, None)
            vkw = {}
            if v0k is not None:
                vkw["v0k"] = v0k
            if midk is not None:
                vkw["midk"] = midk
            if back_2d is not None:
                vkw["back_2d"] = back_2d
            if sg_msg is not None:
                vkw["sg_msg"] = sg_msg
            if deep_mode:
                vkw["deep_mode"] = True
            if self.c.mem_gate:  # (E2's gate: in training, inside the compiled step)
                out_r = self.quick_rows(xk, lift, ck, wins, sees, wi, wj, ww, laid, own, None if pk is None else sets.compact, pk, pl, inner, on, True, **vkw)
                new, counts = out_r[:2]
                if self._reads is not None:
                    self._reads.append(counts)
                return (new, out_r[2]) if midk is not None else new
            return self.quick_rows(xk, lift, ck, wins, sees, wi, wj, ww, laid, own, None if pk is None else sets.compact, pk, pl, inner, on, False, **vkw)
        if self.c.mem_pre_loop:
            y_in = xk + lift
            if not self.c.mem_gate:
                got = self._rows_mem(y_in, b, t, own, laid, sets, load_at, pairs, inner, shared)
                xk_mem = xk + (got if on is None else torch.where(on[:, None], got, 0)).to(xk.dtype)
            elif torch.is_grad_enabled():
                got = self._rows_mem(y_in, b, t, own, laid, sets, load_at, pairs, inner, shared) * self._read_gate(y_in, None if on is None else on[:, None])
                xk_mem = xk + (got if on is None else torch.where(on[:, None], got, 0)).to(xk.dtype)
            else:
                k = ((self._read_gate(y_in)[:, 0] > 0) & (True if on is None else on)).nonzero()[:, 0]
                xk_mem = xk
                if len(k):
                    part = None if pairs is None else sets.pairs(b[k], t[k])
                    cut = None if inner is None else tuple(p.index_select(0, k) for p in inner)
                    got = self._rows_mem(y_in.index_select(0, k), b[k], t[k], own[k], laid, sets, load_at, part, cut, shared)
                    xk_mem = xk.index_copy(0, k, (xk.index_select(0, k) + got).to(xk.dtype))
            out_b = self._rows_blocks(xk_mem, lift, ck, wins, sees, wi, wj, ww, on, v0k, midk, back_2d=back_2d, sg_msg=sg_msg, deep_mode=deep_mode, keep_kv=keep_kv)
            if keep_kv:
                new, new_midk, new_kv = (out_b[0], out_b[1], out_b[2]) if midk is not None else (out_b[0], None, out_b[1])
            else:
                new, new_midk, new_kv = (out_b[0], out_b[1], None) if midk is not None else (out_b, None, None)
        else:
            out_b = self._rows_blocks(xk, lift, ck, wins, sees, wi, wj, ww, on, v0k, midk, back_2d=back_2d, sg_msg=sg_msg, deep_mode=deep_mode, keep_kv=keep_kv)
            if keep_kv:
                y, new_midk, new_kv = (out_b[0], out_b[1], out_b[2]) if midk is not None else (out_b[0], None, out_b[1])
            else:
                y, new_midk, new_kv = (out_b[0], out_b[1], None) if midk is not None else (out_b, None, None)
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
        new = new if on is None else torch.where(on[:, None], new, xk)
        if keep_kv:
            return (new, new_midk, new_kv) if midk is not None else (new, new_kv)
        return (new, new_midk) if midk is not None else new

    alone = 1 / 32  # a pass after the first is run for its running tokens alone where they are at most this share of the batch (0: never)
    alone_fed = 1 / 32  # the same in a training batch of tasks with `Config.fed_once` (train.py --alone-fed; 0: never there)

    @staticmethod
    def _alone_cap(share, bt, chunk):
        """Row-count threshold for `_rows_pass` / `_rows_tail` (constant KV window memory across chunk sizes:
        unchanged at chunk=128, scaled by 128/chunk at chunk=512 so 2*chunk=1024 windows never bloat VRAM;
        `share >= 1` stays unbounded for tests that force the rows path)."""
        if share <= 0:
            return 0
        if share >= 1:
            return bt
        return max(64, int(bt * share * min(1.0, 128.0 / chunk)))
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
        """`Overlay.query` of the running tokens' states yk (K, d) alone (`thin_pass`)."""
        if self.mem.read_h > 1:
            h, qs, zs = self.mem.query_heads(yk)
            return h if self.c.mem_gate else None, qs if self.mem.slow else None, zs
        h = self.mem.norm(yk.to(self.mem.q.weight.dtype))
        q = F.normalize(self.mem.q(h), dim=-1)
        return h if self.c.mem_gate else None, q if self.mem.slow else None, self.mem.code(q)

    def _prep_compact_sets(self, sets, pairs, pad_for_compile: bool):
        """Extract `(compact, pk, pl, shared_sets, padded)` from `Loaded`, padding size-1 dims via `_two_up`
        when `pad_for_compile` is True (invalidating `shared_sets` when `len(pk) == 1` because `_two_up` slices
        `compact` into a fresh 2-sheet view)."""
        if not (isinstance(sets, Loaded) and pairs is not None):
            return None, None, None, None, False
        compact, pk, pl = sets.compact, pairs[0], pairs[1]
        shared_sets = sets.shared
        padded = False
        if pad_for_compile and min(len(compact), len(pk)) == 1:
            if len(pk) == 1:
                shared_sets = None
            compact, pk, pl = self._two_up(compact, pk, pl)
            padded = True
        return compact, pk, pl, shared_sets, padded

    def _thin_go_compact(self, thin_xh, stop, lift, cis, on, thin, spots, seen, shared, sets, load_at, pairs, deep,
                         lanes, v0, mid, phist, hm, kv_mid, v0_k=None, moe_shared=None, deep_mode=False, pass_idx=None):
        """Compact `thin_once` pass for `mem_pre_loop=True, near=None`: keeps `xk, hk, stop_k` in `(K, d)` and reuses
        `base_p0 = x_base + xa` across all passes `r = 1..D-1`, eliminating 20x 12 MB clones/scatters and 6x `x + xa`."""
        x_base, _, base_p0, xk, _, stop_k, xak, _, _, sm_t = thin_xh[:10]
        kv0_base = thin_xh[10] if len(thin_xh) > 10 else None
        thin_idx_c = thin_xh[11] if len(thin_xh) > 11 else None
        kv0_sh = thin_xh[12] if len(thin_xh) > 12 else None
        (b, t), (own, _) = thin, spots
        laid = None if (self._skip_zero_seen and seen.shape[1] == 1 and not seen.requires_grad and shared is None and self.mem.read_h > 1) else seen.flatten(0, 1)
        quick = deep and (sets is None or isinstance(sets, Loaded))
        compact, pk, pl, shared_sets, _ = self._prep_compact_sets(sets, pairs, quick)
        if quick:
            torch._dynamo.maybe_mark_dynamic(base_p0, (0, 1))
            if pk is not None:
                for td in (compact, pk, pl):
                    torch._dynamo.maybe_mark_dynamic(td, 0)
        gdk = None
        if self.c.gate_drop > 0 and self.c.step_gate:
            gdk = self._u1_gdrop[b, t, None] if self._u1_gdrop is not None else b.new_zeros((len(b), 1), dtype=torch.bool)
        use_kvm = self.thin_mlp and kv_mid is not None and mid is not None
        do_thin_ckpt = (self.thin_ckpt and self.c.n_loop >= 3 and torch.is_grad_enabled() and not torch.compiler.is_compiling())
        l0_only = bool(do_thin_ckpt and self.thin_ckpt_loop0_only and len(b) <= min(4096, (x_base.shape[0] * x_base.shape[1]) // 4))
        mid_state = mid_idx = kv_state = None
        kw = {}
        if v0 is not None:
            kw["v0"] = v0
            if use_kvm:
                kw["v0_k"] = v0[b, :, t] if v0_k is None else v0_k
        if mid is not None:
            if use_kvm:
                mk, mid_state, mid_idx = self._mid_pick(mid, b, t, x_base.shape[0], x_base.shape[1])
                kw["mid"] = mk
            else:
                mid = self._mid_dense(mid)
                kw["mid"] = mid
        if use_kvm:
            if do_thin_ckpt or (self.thin_compact_kv and self.c.n_loop >= 3 and not torch.compiler.is_compiling()):
                kv_base, kv_k, kv_sh, kv_state = self._kv_mid_pick(kv_mid, b, t, make_shared=(self.mem.one_back and deep))
                kw["kv_mid"] = kv_base
                kw["kv_k"] = kv_k
                if kv_sh is not None:
                    kw["kv_shared"] = kv_sh
                from . import fastpaths as _fp
                if _fp._ACTIVE is not None:
                    if kv_sh is not None:
                        _fp.note("thin_frozen", "active", layers=len(kv_sh), K=len(b))
                    else:
                        _fp.note("thin_frozen", "fallback" if (self.mem.one_back and deep and x_base.is_cuda) else "off",
                                 reason="no_kv_sh", K=len(b))
            else:
                kv_mid = self._kv_mid_dense(kv_mid)
                kw["kv_mid"] = kv_mid
        if gdk is not None:
            kw["gd"] = gdk
        if shared is not None:
            kw["shared"] = shared
        if shared_sets is not None:
            kw["shared_sets"] = shared_sets
        lk, lanes, idx_k = self._lanes_pick(lanes, b, t, x_base.shape[0], x_base.shape[1]) if lanes is not None else (None, None, None)
        phk, phist, p_idx = self._phist_pick(phist, b, t, x_base.shape[0], x_base.shape[1]) if phist is not None else (None, None, None)
        if phk is not None:
            kw["ph"], kw["hm"] = phk, hm
        if moe_shared is not None:
            kw["moe_shared"] = moe_shared
        if deep_mode:
            kw["deep_mode"] = True
        if kv0_base is not None:
            kw["kv0_lin"], kw["x0_sq"] = kv0_base[0], kv0_base[1]
            if len(kv0_base) == 4 and pass_idx is not None:
                kw["kv_lift"] = kv0_base[2][pass_idx]
                kw["inv_rms"] = kv0_base[3][pass_idx]
            if self.n628_shared_kv0 and kv0_sh is not None:
                kw["kv0_shared"] = kv0_sh
        if self.n628_slot_map and sm_t is not None:
            if quick:
                torch._dynamo.maybe_mark_dynamic(sm_t, (0, 1))
            kw["slot_map"] = sm_t
        if thin_idx_c is not None:
            kw["thin_idx"] = thin_idx_c
        qtc = self.quick_thin_mhc_compact_ckpt if (do_thin_ckpt and self.quick_thin_mhc_compact_ckpt is not None) else self.quick_thin_mhc_compact
        if do_thin_ckpt:
            kw["_l0_only"] = l0_only
        if quick and qtc is not None:
            out_m = qtc(base_p0, xk, stop_k, lift, cis, on, b, t, own, laid, compact, pk, pl, xak, lk, **kw)
        else:
            fn = self._thin_step_mhc_compact_ckpt if do_thin_ckpt else self._thin_step_mhc_compact
            out_m = fn(base_p0, xk, stop_k, lift, cis, on, b, t, own, laid, compact, pk, pl, xak, lk, **kw)
        new_xk, new_hk, sk_stop, counts = out_m[:4]
        po = 4
        if lk is not None:
            lk, po = out_m[po], po + 1
        if phk is not None:
            phk, po = out_m[po], po + 1
        if mid is not None:
            mid_out, po = out_m[po], po + 1
            mid = self._mid_put(mid_state, mid_out, mid_idx) if mid_state is not None else mid_out
        if use_kvm:
            kv_mid = self._kv_mid_put(kv_state, out_m[po]) if kv_state is not None else out_m[po]
        if lanes is not None:
            lanes = self._lanes_put(lanes, lk, b, t, idx_k)
        if phist is not None:
            phist = self._phist_put(phist, phk, b, t, p_idx)
        if counts is not None and self._reads is not None:
            self._reads.append(counts)
        thin_xh[3], thin_xh[4], thin_xh[5] = new_xk, new_hk, sk_stop
        stop = stop.index_put((b, t), sk_stop)
        return stop, lanes, mid, phist, kv_mid

    def _thin_go(self, x, h, stop, lift, cis, on, thin, spots, seen, shared, sets, load_at, pairs, near, deep, xa=None, lanes=None, v0=None, mid=None, phist=None, hm=None, kv_mid=None, v0_k=None, deep_mode=False):
        """A pass after the first with `thin_fed`: the blocks over everything, and for its rows (b, t) (K,) alone the memory's
        query (`thin_pass`), its read (`_thin_read`, and their chunk's own writes, `Overlay.nearby_at`, before it), the norm
        and the stop logit. Supports compiled-safe `shared` (`Overlay.one_back`) via `slm::bag_hook` and frozen `kv_mid`."""
        (b, t), (own, at) = thin, spots
        laid = None if (self._skip_zero_seen and seen.shape[1] == 1 and not seen.requires_grad and shared is None and self.mem.read_h > 1) else seen.flatten(0, 1)
        quick = deep and (sets is None or isinstance(sets, Loaded))
        compact, pk, pl, shared_sets, _ = self._prep_compact_sets(sets, pairs, quick)
        if quick and pk is not None:
            for td in (compact, pk, pl):
                torch._dynamo.maybe_mark_dynamic(td, 0)
        if quick and stop._base is not None:  # (the pass over everything leaves a view, the thin pass none: a copy, one graph for both)
            stop = stop.clone()
        # Pass gate_drop mask explicitly as a (K, 1) tensor when `gate_drop > 0` so Dynamo never guards on `self._u1_gdrop`!
        gdk = None
        if self.c.gate_drop > 0 and self.c.step_gate:
            gdk = self._u1_gdrop[b, t, None] if self._u1_gdrop is not None else b.new_zeros((len(b), 1), dtype=torch.bool)
        use_kvm = self.thin_mlp and kv_mid is not None and mid is not None
        do_thin_ckpt = (self.thin_ckpt and self.c.n_loop >= 3 and torch.is_grad_enabled() and not torch.compiler.is_compiling())
        l0_only = bool(do_thin_ckpt and self.thin_ckpt_loop0_only and len(b) <= min(4096, (x.shape[0] * x.shape[1]) // 4))
        mid_state = mid_idx = kv_state = None
        kw = {}
        if v0 is not None:
            kw["v0"] = v0
            if use_kvm:
                kw["v0_k"] = v0[b, :, t] if v0_k is None else v0_k
        if mid is not None:
            if use_kvm:
                mk, mid_state, mid_idx = self._mid_pick(mid, b, t, x.shape[0], x.shape[1])
                kw["mid"] = mk
            else:
                mid = self._mid_dense(mid)
                kw["mid"] = mid
        if use_kvm:
            if do_thin_ckpt or (self.thin_compact_kv and self.c.n_loop >= 3 and not torch.compiler.is_compiling()):
                kv_base, kv_k, kv_sh, kv_state = self._kv_mid_pick(kv_mid, b, t, make_shared=(self.mem.one_back and deep))
                kw["kv_mid"] = kv_base
                kw["kv_k"] = kv_k
                if kv_sh is not None:
                    kw["kv_shared"] = kv_sh
                from . import fastpaths as _fp
                if _fp._ACTIVE is not None:
                    if kv_sh is not None:
                        _fp.note("thin_frozen", "active", layers=len(kv_sh), K=len(b))
                    else:
                        _fp.note("thin_frozen", "fallback" if (self.mem.one_back and deep and x.is_cuda) else "off",
                                 reason="no_kv_sh", K=len(b))
            else:
                kv_mid = self._kv_mid_dense(kv_mid)
                kw["kv_mid"] = kv_mid
        if gdk is not None:
            kw["gd"] = gdk
        if shared is not None:
            kw["shared"] = shared
        if shared_sets is not None:
            kw["shared_sets"] = shared_sets
        if deep_mode:
            kw["deep_mode"] = True
        if lanes is not None or phist is not None:
            lk, lanes, idx_k = self._lanes_pick(lanes, b, t, x.shape[0], x.shape[1]) if lanes is not None else (None, None, None)
            phk, phist, p_idx = self._phist_pick(phist, b, t, x.shape[0], x.shape[1]) if phist is not None else (None, None, None)
            if phk is not None:
                kw["ph"], kw["hm"] = phk, hm
            qtm = self.quick_thin_mhc_ckpt if (do_thin_ckpt and self.quick_thin_mhc_ckpt is not None) else self.quick_thin_mhc
            if quick and near is None and qtm is not None:
                out_m = qtm(x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl, xa, lk, **({**kw, "_l0_only": l0_only} if do_thin_ckpt else kw))
                x, h, stop, counts = out_m[:4]
                po = 4
                if lk is not None:
                    lk, po = out_m[po], po + 1
                if phk is not None:
                    phk, po = out_m[po], po + 1
                if mid is not None:
                    mid_out, po = out_m[po], po + 1
                    mid = self._mid_put(mid_state, mid_out, mid_idx) if mid_state is not None else mid_out
                if use_kvm:
                    kv_mid = self._kv_mid_put(kv_state, out_m[po]) if kv_state is not None else out_m[po]
            elif quick and near is not None and self.thin_near_step and self.quick_thin_near_mhc is not None and self._near_in_graph(near, x):
                qtn = self.quick_thin_near_mhc_ckpt if (do_thin_ckpt and self.quick_thin_near_mhc_ckpt is not None) else self.quick_thin_near_mhc
                out_m = qtn(x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, *near[:3], xa, lk, **kw)
                x, h, stop, counts = out_m[:4]
                po = 4
                if lk is not None:
                    lk, po = out_m[po], po + 1
                if phk is not None:
                    phk, po = out_m[po], po + 1
                if mid is not None:
                    mid_out, po = out_m[po], po + 1
                    mid = self._mid_put(mid_state, mid_out, mid_idx) if mid_state is not None else mid_out
                if use_kvm:
                    kv_mid = self._kv_mid_put(kv_state, out_m[po]) if kv_state is not None else out_m[po]
            else:
                begin, bk, hnk = self._thin_begin_mhc(x, on, b, t, xa, lk, phk, hm, make_begin=not self.c.mem_pre_loop)
                pkw = {k: v for k, v in kw.items() if k not in ("gd", "shared", "shared_sets", "ph", "hm")}
                if self.c.loop_split_gates:
                    pkw["sg_k"] = self._sg_msg(hnk, bk, x[b, t], lift, on[b, t])
                if self.c.mem_pre_loop:
                    onk = on[b, t]
                    yk_in = bk + lift
                    hk_m, q, z = self._thin_query(yk_in)
                    more = []
                    if sets is not None and not isinstance(sets, Loaded):
                        if self.mem.read_h > 1:
                            more.append(torch.stack([self._loaded_rows(self.mem.each(z, lambda part: part[:, hi]), sets, load_at, b, t) for hi in range(self.mem.read_h)], -2))
                        else:
                            more.append(self._loaded_rows(z, sets, load_at, b, t))
                    got, counts = self._thin_mem_read(yk_in, hk_m, q, z, b, onk, own, laid, compact, pk, pl, more, shared, shared_sets=shared_sets)
                    begin_m = begin.index_put((b, t), bk + torch.where(onk, got, 0).to(x.dtype))
                    bfn = self._thin_blocks_ckpt if do_thin_ckpt else self._thin_blocks
                    out_b = bfn(begin_m, lift, cis, on, b, t, **({**pkw, "_l0_only": l0_only} if do_thin_ckpt else pkw))
                    yk = out_b[0] if mid is not None else out_b
                    if mid is not None:
                        mid = self._mid_put(mid_state, out_b[1], mid_idx) if mid_state is not None else out_b[1]
                    if use_kvm:
                        kv_mid = self._kv_mid_put(kv_state, out_b[2]) if kv_state is not None else out_b[2]
                    out_r = self._thin_finish(x, h, stop, yk, counts, b, t, onk, bk=bk, lk=lk, hnk=hnk, gd=gdk, ph=phk)
                else:
                    tpfn = (self.thin_pass_ckpt if do_thin_ckpt else (self.quick_thin if deep and self.quick_thin is not None else self.thin_pass))
                    out_p = tpfn(begin, lift, cis, on, b, t, **pkw)
                    yk, hk, q, z = out_p[:4]
                    if mid is not None:
                        mid = self._mid_put(mid_state, out_p[4], mid_idx) if mid_state is not None else out_p[4]
                    if use_kvm:
                        kv_mid = self._kv_mid_put(kv_state, out_p[5]) if kv_state is not None else out_p[5]
                    more = []
                    if sets is not None and not isinstance(sets, Loaded):
                        if self.mem.read_h > 1:
                            more.append(torch.stack([self._loaded_rows(self.mem.each(z, lambda part: part[:, hi]), sets, load_at, b, t) for hi in range(self.mem.read_h)], -2))
                        else:
                            more.append(self._loaded_rows(z, sets, load_at, b, t))
                    if near is not None:
                        more.append((self.mem.nearby_at_heads if self.mem.read_h > 1 else self.mem.nearby_at)(z, *near[:3], own, at, sorted_unique=True))
                    out_r = self._thin_read(x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, more, shared, bk=bk, lk=lk, hnk=hnk, gd=gdk, ph=phk, shared_sets=shared_sets)
                x, h, stop, counts = out_r[:4]
                po = 4
                if lk is not None:
                    lk, po = out_r[po], po + 1
                if phk is not None:
                    phk = out_r[po]
            if lanes is not None:
                lanes = self._lanes_put(lanes, lk, b, t, idx_k)
            if phist is not None:
                phist = self._phist_put(phist, phk, b, t, p_idx)
        else:
            begin = x if xa is None else x + xa
            qts = self.quick_thin_step_ckpt if (do_thin_ckpt and self.quick_thin_step_ckpt is not None) else self.quick_thin_step
            if quick and near is None and qts is not None:
                args = (x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl) + (() if begin is x else (begin,))
                out_s = qts(*args, **({**kw, "_l0_only": l0_only} if do_thin_ckpt else kw))
                x, h, stop, counts = out_s[:4]
                if mid is not None:
                    mid = self._mid_put(mid_state, out_s[4], mid_idx) if mid_state is not None else out_s[4]
                if use_kvm:
                    kv_mid = self._kv_mid_put(kv_state, out_s[5]) if kv_state is not None else out_s[5]
            elif quick and near is not None and self.thin_near_step and self.quick_thin_near is not None and self._near_in_graph(near, x):
                qtn = self.quick_thin_near_ckpt if (do_thin_ckpt and self.quick_thin_near_ckpt is not None) else self.quick_thin_near
                args = (x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, *near[:3]) + (() if begin is x else (begin,))
                out_s = qtn(*args, **kw)
                x, h, stop, counts = out_s[:4]
                if mid is not None:
                    mid = self._mid_put(mid_state, out_s[4], mid_idx) if mid_state is not None else out_s[4]
                if use_kvm:
                    kv_mid = self._kv_mid_put(kv_state, out_s[5]) if kv_state is not None else out_s[5]
            else:
                pkw = {k: v for k, v in kw.items() if k not in ("gd", "shared", "shared_sets")}
                if self.c.loop_split_gates:
                    pkw["sg_k"] = self._sg_msg(self.norm(x[b, t]), begin[b, t], x[b, t], lift, on[b, t])
                if self.c.mem_pre_loop:
                    onk = on[b, t]
                    bk = begin[b, t]
                    yk_in = bk + lift
                    hk_m, q, z = self._thin_query(yk_in)
                    more = []
                    if sets is not None and not isinstance(sets, Loaded):
                        if self.mem.read_h > 1:
                            more.append(torch.stack([self._loaded_rows(self.mem.each(z, lambda part: part[:, hi]), sets, load_at, b, t) for hi in range(self.mem.read_h)], -2))
                        else:
                            more.append(self._loaded_rows(z, sets, load_at, b, t))
                    got, counts = self._thin_mem_read(yk_in, hk_m, q, z, b, onk, own, laid, compact, pk, pl, more, shared, shared_sets=shared_sets)
                    begin_m = begin.index_put((b, t), bk + torch.where(onk, got, 0).to(x.dtype))
                    bfn = self._thin_blocks_ckpt if do_thin_ckpt else self._thin_blocks
                    out_b = bfn(begin_m, lift, cis, on, b, t, **({**pkw, "_l0_only": l0_only} if do_thin_ckpt else pkw))
                    yk = out_b[0] if mid is not None else out_b
                    if mid is not None:
                        mid = self._mid_put(mid_state, out_b[1], mid_idx) if mid_state is not None else out_b[1]
                    if use_kvm:
                        kv_mid = self._kv_mid_put(kv_state, out_b[2]) if kv_state is not None else out_b[2]
                    x, h, stop, counts = self._thin_finish(x, h, stop, yk, counts, b, t, onk, gd=gdk)
                else:
                    tpfn = (self.thin_pass_ckpt if do_thin_ckpt else (self.quick_thin if deep and self.quick_thin is not None else self.thin_pass))
                    out_p = tpfn(begin, lift, cis, on, b, t, **pkw)
                    yk, hk, q, z = out_p[:4]
                    if mid is not None:
                        mid = self._mid_put(mid_state, out_p[4], mid_idx) if mid_state is not None else out_p[4]
                    if use_kvm:
                        kv_mid = self._kv_mid_put(kv_state, out_p[5]) if kv_state is not None else out_p[5]
                    more = []  # the reads after the overlays' and the loaded sets': the dense sets' (scoring), the chunk's own writes
                    if sets is not None and not isinstance(sets, Loaded):
                        if self.mem.read_h > 1:
                            more.append(torch.stack([self._loaded_rows(self.mem.each(z, lambda part: part[:, hi]), sets, load_at, b, t) for hi in range(self.mem.read_h)], -2))
                        else:
                            more.append(self._loaded_rows(z, sets, load_at, b, t))
                    if near is not None:
                        more.append((self.mem.nearby_at_heads if self.mem.read_h > 1 else self.mem.nearby_at)(z, *near[:3], own, at, sorted_unique=True))
                    if quick and self.quick_thin_read is not None:
                        x, h, stop, counts = self.quick_thin_read(x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, more, shared=shared, gd=gdk, shared_sets=shared_sets)
                    else:
                        x, h, stop, counts = self._thin_read(x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, more, shared, gd=gdk, shared_sets=shared_sets)
        if counts is not None and self._reads is not None:  # (E2) the read gate's numbers for the loss
            self._reads.append(counts)
        return x, h, stop, lanes, mid, phist, kv_mid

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
        if len(pk) == 1:  # slice just the single referenced sheet + 1 zero sheet (avoids copying all L sheets per pass in `beyond()`)
            compact = torch.cat((compact.index_select(0, pl), compact.new_zeros(1, *compact.shape[1:]))).unflatten(0, (2, 1))[:, 0]
            pairs = pk.new_empty_strided((2, 2), (1, 2))
            pairs[:, 0], pairs[:, 1] = pk[0], torch.arange(2, device=pl.device, dtype=pl.dtype)
            return compact, *pairs.unbind(1)
        L = len(compact)
        compact = torch.cat((compact, compact.new_zeros(1, *compact.shape[1:]))).unflatten(0, (L + 1, 1))[:, 0]
        return compact, pk, pl

    def _thin_mem_read(self, yk, hk, q, z, b, onk, own, laid, compact, pk, pl, more=(), shared=None, shared_sets=None):
        """Memory recall + loaded sets + optional `mem_gate` for K thin rows -> `(got, counts)`."""
        if self.mem.read_h > 1:
            parts = [] if laid is None else [self.mem.picked_heads(z, laid, own, shared)]
            if pk is not None:
                (idx, val), (keys, dv) = z, compact.shape[-2:]
                H = idx.shape[1]
                idt = torch.int32 if (idx.dtype == torch.int32 and len(compact) * keys < (1 << 30)) else torch.int64
                rows_s = (idx[pk].to(idt) + pl.to(idt)[:, None, None] * keys).flatten(0, 1)
                ge = self.mem.bag(rows_s, compact.reshape(-1, dv), val[pk].flatten(0, 1).to(compact.dtype), shared_sets).view(len(pk), H, dv)
                parts.append(ge.new_zeros(len(b), H, dv).index_add(0, pk, ge))
            all_p = parts + list(more)
            if not all_p:
                v_ref = z[1] if isinstance(z, tuple) else z
                all_p = [v_ref.new_zeros(len(b), v_ref.shape[1], self.c.dv)]
            got, counts = self.mem.out_heads(q, all_p), None
        else:
            parts = [self.mem.picked(z, laid, own, shared)]
            if pk is not None:  # (none: no row reads a set in its chunk, where every token's read of them is a 0)
                (idx, val), (keys, dv) = z, compact.shape[-2:]
                idt = torch.int32 if (idx.dtype == torch.int32 and len(compact) * keys < (1 << 30)) else torch.int64
                rows_s = idx[pk].to(idt) + pl.to(idt)[:, None] * keys
                got = self.mem.bag(rows_s, compact.reshape(-1, dv), val[pk].to(compact.dtype), shared_sets)
                parts.append(got.new_zeros(len(b), dv).index_add(0, pk, got))
            got, counts = self.mem.out(q, parts + list(more)), None
        if self.c.mem_gate:  # (E2) the read counts where the token's gate opens
            gate, counts = self._read_gate_parts(yk, onk, hk)
            got = got * gate
        return got, counts

    def _thin_finish(self, x, h, stop, cand, counts, b, t, onk, bk=None, lk=None, hnk=None, gd=None, ph=None):
        """Post-pass update for K thin rows: `step_gate`, `where(onk)`, `norm`, `_halt`, `mhc_write`, `phist_push`."""
        xk = x[b, t]
        if self.c.step_gate:
            dx = cand - xk
            cand = xk + self._step_gate(self.norm(xk) if hnk is None else hnk, dx, gd) * dx
        new = torch.where(onk, cand, xk).to(x.dtype)
        hk = self.norm(new)
        sk_stop = self._halt(hk, new, xk)
        if self.c.halt_delta:
            sk_stop = torch.where(onk[:, 0], sk_stop, stop[b, t])
        out = (x.index_put((b, t), new), h.index_put((b, t), hk), stop.index_put((b, t), sk_stop), counts)
        if lk is not None:
            lk = self._mhc_write_2d(hk, new - bk, lk, on=onk[:, 0])
        if ph is not None:
            ph = self._phist_push(ph, hk, onk, delta=(new - bk) if self.c.loopback else None)
        if lk is not None and ph is not None:
            return (*out, lk, ph)
        if lk is not None:
            return (*out, lk)
        if ph is not None:
            return (*out, ph)
        return out

    thin_ckpt = True        # activation-checkpoint `_thin_blocks` on `n_loop >= 3` thin passes (r >= 1)
    thin_ckpt_loop0_only = True  # selective thin_ckpt: checkpoint only 24k-token `loop[0]`, keep K-token `loop[1:]` un-checkpointed!
    thin_compact_kv = True  # compact `kv_mid` + `thin_frozen_shared` on `n_loop >= 3` thin passes (independent of `thin_ckpt`)
    n628_slot_map = True    # N628 #1/#2: pass compact `sm_t` into `kv_pack` + direct `dkv_k` store in `thin_sdpa_frozen`
    n628_shared_kv0 = True  # N628 #3: single per-backward `dkv0` accumulator in `kv_pack_factored`
    n628_batch_sg = True    # N628 #5: batch homogeneous `SplitCondGates.all_deltas` across loop blocks
    kv_half = True     # store inference `Window` KV cache in bf16 on CUDA (2x less VRAM & SDPA BW, exact fp64/CPU)
    sparse_mid = False # optional sparse `loop[1:]` KV overlay (another 2.1x less VRAM for huge B>=128 evals)

    def _batch_loop_sg(self, sg_k, mid_idx):
        if not (self.n628_batch_sg and sg_k is not None):
            return None
        full_idx = [
            i for i, blk in enumerate(self.loop)
            if i != mid_idx and blk.sg is not None and not blk.sg.mlp_only
        ]
        if len(full_idx) < 2:
            return None
        sgs = [self.loop[i].sg for i in full_idx]
        s0 = sgs[0]
        if not all(
            sg.d == s0.d and sg.rank == s0.rank and sg.q_dim == s0.q_dim
            and sg.kv_dim == s0.kv_dim and sg.cap == s0.cap and (sg.up is not None) == (s0.up is not None)
            for sg in sgs[1:]
        ):
            return None
        return dict(zip(full_idx, SplitCondGates.batch_all_deltas(sgs, sg_k)))

    def _thin_blocks(self, x, lift, cis, on, b, t, v0=None, mid=None, kv_mid=None, kv_k=None, kv_shared=None, v0_k=None, bk_m=None, sg_k=None, moe_shared=None, kv0_lin=None, x0_sq=None, kv_lift=None, inv_rms=None, deep_mode=False, thin_idx=None, slot_map=None, kv0_shared=None):
        """Run `blocks_rows` (with `thin_mlp`) or `blocks` alone (no `_thin_query`), returning `yk` (or `(yk, ...)`)."""
        use_kvm = self.thin_mlp and kv_mid is not None and mid is not None
        use_l0_frozen = bool(self.c.loop0_frozen_kv and use_kvm)
        use_fkv0 = (not use_l0_frozen) and self.thin_mlp and kv0_lin is not None and (inv_rms is not None or x0_sq is not None) and len(self.loop) > 0 and self.loop[0].canon is None
        if bk_m is not None and not use_fkv0 and not use_l0_frozen:
            x = x.index_put((b, t), bk_m.to(x.dtype))
        if self.thin_mlp:
            out_b = self.blocks_rows(
                x, lift, cis, b, t, on, v0=v0, mid=mid, kv_mid=kv_mid if use_kvm else None, sorted_unique=True,
                kv_k=kv_k if use_kvm else None, kv_shared=kv_shared if use_kvm else None, v0_k=v0_k if use_kvm else None,
                sg_k=sg_k, moe_shared=moe_shared,
                kv0_lin=kv0_lin if use_fkv0 else None, x0_sq=x0_sq if use_fkv0 else None,
                kv_lift=kv_lift if use_fkv0 else None, inv_rms=inv_rms if use_fkv0 else None,
                bk_m=bk_m if (use_fkv0 or use_l0_frozen) else None,
                deep_mode=deep_mode, thin_idx=thin_idx,
                slot_map=slot_map, kv0_shared=(kv0_shared if use_fkv0 else None),
            )
        else:
            sg_full = None if sg_k is None else x.new_zeros(x.shape).index_put((b, t), sg_k.to(x.dtype))
            kv_l0 = (kv_mid[0] if (self.c.loop0_frozen_kv and kv_mid is not None) else None)
            out_b = self.blocks(x, lift, on, cis, v0=v0, mid=mid, sg_msg=sg_full, deep_mode=deep_mode, kv_l0=kv_l0)
        if mid is not None:
            if use_kvm:
                return out_b
            yk, new_mid = out_b
            if not self.thin_mlp:
                yk = yk[b, t]
            return yk, new_mid
        return out_b if self.thin_mlp else out_b[b, t]

    def _thin_blocks_ckpt(self, x, lift, cis, on, b, t, v0=None, mid=None, kv_mid=None, kv_k=None, kv_shared=None, v0_k=None, bk_m=None, sg_k=None, _l0_only=False, moe_shared=None, kv0_lin=None, x0_sq=None, kv_lift=None, inv_rms=None, deep_mode=False, thin_idx=None, slot_map=None, kv0_shared=None):
        """Compiled-safe activation-checkpointed `_thin_blocks` for `n_loop >= 3` thin passes (r >= 1).
        When `_l0_only` is True (steady-state `K <= min(4096, B*T//4)`) and compact `kv_mid`/`mid` are active,
        checkpoints ONLY the full-sequence `loop[0]` (`~2.1 GB` saved) while running K-token `loop[1:]`
        un-checkpointed (eliminates 2/3 of thin-pass recompute; bursts automatically fall back to full ckpt)."""
        use_kvm = self.thin_mlp and kv_mid is not None and mid is not None
        if _l0_only and use_kvm and len(self.loop) >= 2 and len(mid) > 0 and mid[0].ndim == 2:
            if self.c.loop0_frozen_kv:
                # loop[0] already runs on K tokens only via attn_thin_frozen_kv (no 24k-token activations to checkpoint!)
                return self._thin_blocks(
                    x, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared,
                    v0_k=v0_k, bk_m=bk_m, sg_k=sg_k, moe_shared=moe_shared, deep_mode=deep_mode, thin_idx=thin_idx,
                    slot_map=slot_map, kv0_shared=kv0_shared,
                )
            if thin_idx is None and x.is_cuda:
                ts = _thin_sdpa_kernels()
                blk0 = self.loop[0]
                if ts is not None and ts.can_triton_thin_sdpa_cfg(x, blk0.qkv.weight.dtype, self.c.chunk, blk0.h, blk0.g, blk0.hd):
                    thin_idx = ts.prepare_thin_sdpa_index(b, t, x.shape[0], x.shape[1], self.c.chunk)
            mid_idx = self._mid_mlp_idx()
            sg_batched = self._batch_loop_sg(sg_k, mid_idx)
            has_sg0_pre = sg_batched is not None and 0 in sg_batched
            has_v0 = v0 is not None
            has_bkm = bk_m is not None
            has_sgk = (not has_sg0_pre) and sg_k is not None
            has_tidx = thin_idx is not None
            has_m0 = (not deep_mode) and moe_shared is not None and moe_shared[0] is not None
            m0_bid = moe_shared[0][1] if has_m0 else None
            has_fkv0 = kv0_lin is not None and (inv_rms is not None or x0_sq is not None) and self.loop[0].canon is None
            has_kvl = has_fkv0 and kv_lift is not None and inv_rms is not None
            has_sm = slot_map is not None
            has_kv0sh = has_fkv0 and kv0_shared is not None
            kv0sh_bid = kv0_shared[1] if has_kv0sh else None
            keep = on[b, t]
            def _run_l0(x_, lift_, cis_, b_, t_, keep_, mid0_, *ex):
                p = 0
                v0_ = ex[p] if has_v0 else None; p += int(has_v0)
                bkm_ = ex[p] if has_bkm else None; p += int(has_bkm)
                sg_qkv_0, sg_m_0 = (ex[p], ex[p + 1]) if has_sg0_pre else (None, None); p += 2 * int(has_sg0_pre)
                sgk_ = ex[p] if has_sgk else None; p += int(has_sgk)
                tidx_ = (ex[p], ex[p + 1]) if has_tidx else None; p += 2 * int(has_tidx)
                m0_sh = (ex[p], m0_bid) if has_m0 else None; p += int(has_m0)
                kv0l_, x0s_ = (ex[p], ex[p + 1]) if has_fkv0 else (None, None); p += 2 * int(has_fkv0)
                kvl_, irms_ = (ex[p], ex[p + 1]) if has_kvl else (None, None); p += 2 * int(has_kvl)
                sm_ = ex[p] if has_sm else None; p += int(has_sm)
                kv0sh_ = (ex[p], kv0sh_bid) if has_kv0sh else None
                blk0 = self.loop[0]
                if has_sg0_pre:
                    sg_qkv, sg_m = sg_qkv_0, sg_m_0
                else:
                    sg_qkv, sg_m = blk0.sg.all_deltas(sgk_) if (blk0.sg is not None and sgk_ is not None) else (None, None)
                if has_fkv0:
                    att0 = blk0.attn_thin_tail(
                        x_, cis_, self.c.chunk, b_, t_, v0=v0_, thin_idx=tidx_, sg_qkv=sg_qkv,
                        kv0_lin=kv0l_, x0_sq=x0s_, lift=lift_, bk_m=bkm_, kv_lift=kvl_, inv_rms=irms_,
                        slot_map=sm_, kv0_shared=kv0sh_, bijective_act=True,
                    )
                else:
                    if bkm_ is not None:
                        x_ = x_.index_put((b_, t_), bkm_.to(x_.dtype))
                    att0 = blk0.attn_thin_tail(x_ + lift_, cis_, self.c.chunk, b_, t_, v0=v0_, thin_idx=tidx_, sg_qkv=sg_qkv, slot_map=sm_)
                out0 = blk0.mlp(att0, sg_m=sg_m, moe_dw_shared=m0_sh, deep_mode=deep_mode)
                return torch.where(keep_, out0, mid0_)
            l0_ex = (
                ((v0,) if has_v0 else ())
                + ((bk_m,) if has_bkm else ())
                + (sg_batched[0] if has_sg0_pre else ())
                + ((sg_k,) if has_sgk else ())
                + (thin_idx if has_tidx else ())
                + ((moe_shared[0][0],) if has_m0 else ())
                + ((kv0_lin, x0_sq) if has_fkv0 else ())
                + ((kv_lift, inv_rms) if has_kvl else ())
                + ((slot_map,) if has_sm else ())
                + ((kv0_shared[0],) if has_kv0sh else ())
            )
            new = _grad_ckpt(_run_l0, x, lift, cis, b, t, keep, mid[0], *l0_ex, use_reentrant=False)
            new_mid = [new]
            new_kv_mid = []
            kv_pos = 0
            for i in range(1, len(self.loop)):
                blk = self.loop[i]
                pre_i = new
                msh_i = None if (moe_shared is None or deep_mode) else moe_shared[i]
                if i == mid_idx:
                    sg_m = blk.sg.mlp_delta(sg_k) if (blk.sg is not None and sg_k is not None) else None
                    new = blk.mlp(pre_i, sg_m=sg_m, moe_dw_shared=msh_i, deep_mode=deep_mode)
                else:
                    if sg_batched is not None and i in sg_batched:
                        sg_qkv, sg_m = sg_batched[i]
                    else:
                        sg_qkv, sg_m = blk.sg.all_deltas(sg_k) if (blk.sg is not None and sg_k is not None) else (None, None)
                    att_k, kvi = blk.attn_thin_frozen_kv(
                        pre_i, kv_mid[kv_pos], cis, self.c.chunk, b, t, keep=keep,
                        v0=(v0 if v0_k is None else v0_k), thin_idx=thin_idx,
                        kv_prev=(None if kv_k is None else kv_k[kv_pos]),
                        shared_kv=(None if kv_shared is None else kv_shared[kv_pos]),
                        sg_qkv=sg_qkv, slot_map=slot_map,
                    )
                    kv_pos += 1
                    new = blk.mlp(att_k, sg_m=sg_m, moe_dw_shared=msh_i, deep_mode=deep_mode)
                    new_kv_mid.append(kvi)
                if i < len(self.loop) - 1:
                    new = torch.where(keep, new, mid[i])
                    new_mid.append(new)
                else:
                    new = torch.where(keep, new, pre_i)
            return new, new_mid, new_kv_mid
        has_v0 = v0 is not None
        has_v0k = v0_k is not None
        has_bkm = bk_m is not None
        has_sgk = sg_k is not None
        has_fkv0 = kv0_lin is not None and (inv_rms is not None or x0_sq is not None)
        has_kvl = has_fkv0 and kv_lift is not None and inv_rms is not None
        has_sm = slot_map is not None
        has_kv0sh = has_fkv0 and kv0_shared is not None
        kv0sh_bid = kv0_shared[1] if has_kv0sh else None
        n_mid = 0 if mid is None else len(mid)
        n_kv = 0 if kv_mid is None else len(kv_mid)
        has_kvk = kv_k is not None
        has_kvsh = kv_shared is not None
        kv_bids = tuple(s[1] for s in kv_shared) if has_kvsh else ()
        has_msh = (not deep_mode) and moe_shared is not None
        n_msh = len(moe_shared) if has_msh else 0
        msh_bids = tuple(s[1] for s in moe_shared) if has_msh else ()
        def _inner(x_, lift_, cis_, on_, b_, t_, *extra):
            p = 0
            ew = {"deep_mode": deep_mode}
            if has_v0:
                ew["v0"] = extra[p]
                p += 1
            if has_v0k:
                ew["v0_k"] = extra[p]
                p += 1
            if has_bkm:
                ew["bk_m"] = extra[p]
                p += 1
            if has_sgk:
                ew["sg_k"] = extra[p]
                p += 1
            if has_fkv0:
                ew["kv0_lin"] = extra[p]
                ew["x0_sq"] = extra[p + 1]
                p += 2
            if has_kvl:
                ew["kv_lift"] = extra[p]
                ew["inv_rms"] = extra[p + 1]
                p += 2
            if has_sm:
                ew["slot_map"] = extra[p]
                p += 1
            if has_kv0sh:
                ew["kv0_shared"] = (extra[p], kv0sh_bid)
                p += 1
            if n_mid:
                ew["mid"] = list(extra[p:p + n_mid])
                p += n_mid
            if n_kv:
                ew["kv_mid"] = list(extra[p:p + n_kv])
                p += n_kv
            if has_kvk:
                ew["kv_k"] = list(extra[p:p + n_kv])
                p += n_kv
            if has_kvsh:
                ew["kv_shared"] = [(extra[p + i], kv_bids[i]) for i in range(n_kv)]
                p += n_kv
            if has_msh:
                ew["moe_shared"] = [(extra[p + i], msh_bids[i]) for i in range(n_msh)]
                p += n_msh
            return self._thin_blocks(x_, lift_, cis_, on_, b_, t_, **ew)
        extra = (
            ((v0,) if has_v0 else ())
            + ((v0_k,) if has_v0k else ())
            + ((bk_m,) if has_bkm else ())
            + ((sg_k,) if has_sgk else ())
            + ((kv0_lin, x0_sq) if has_fkv0 else ())
            + ((kv_lift, inv_rms) if has_kvl else ())
            + ((slot_map,) if has_sm else ())
            + ((kv0_shared[0],) if has_kv0sh else ())
            + (tuple(mid) if n_mid else ())
            + (tuple(kv_mid) if n_kv else ())
            + (tuple(kv_k) if has_kvk else ())
            + (tuple(s[0] for s in kv_shared) if has_kvsh else ())
            + (tuple(s[0] for s in moe_shared) if has_msh else ())
        )
        return _grad_ckpt(_inner, x, lift, cis, on, b, t, *extra, use_reentrant=False)

    def _thin_read(self, x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, more=(), shared=None, bk=None, lk=None, hnk=None, gd=None, ph=None, near_t=None, dense_sets=None, shared_sets=None):
        """The memory's read of a pass with `thin_fed`, after its blocks and query (`thin_pass`).
        Reuses `hnk = norm(x[b, t])` when provided by `_thin_begin_mhc` and takes `gd` explicitly (no attribute guard)."""
        onk = on[b, t]
        got, counts = self._thin_mem_read(yk, hk, q, z, b, onk, own, laid, compact, pk, pl, more, shared, shared_sets=shared_sets)
        return self._thin_finish(x, h, stop, yk + got, counts, b, t, onk, bk=bk, lk=lk, hnk=hnk, gd=gd, ph=ph)

    def _thin_begin_mhc(self, x, on, b, t, xa, lk, ph=None, hm=None, make_begin=True):
        """Fused mHC / Pass-AttnRes pass-start input for `_thin_step_mhc` / `_thin_step_near_mhc`: adds active-only lane read
        and/or Pass-AttnRes read into `begin` and returns `hnk = norm(x[b, t])` so `_thin_read`'s `step_gate` reuses it."""
        xk = x[b, t]
        hnk = self.norm(xk)
        onk = on[b, t]
        bk = xk if xa is None else xk + xa[b, t]
        if lk is not None:
            bk = bk + torch.where(onk, self._mhc_read_2d(hnk, lk), 0).to(x.dtype)
        if ph is not None:
            bk = bk + torch.where(onk, self._ares_read_2d(hnk, ph, hm), 0).to(x.dtype)
        base = x if xa is None else x + xa
        begin = base.index_put((b, t), bk) if make_begin else base
        return begin, bk, hnk

    def _thin_step_mhc_compact(self, base_p0, xk, stop_k, lift, cis, on, b, t, own, laid, compact, pk, pl, xak, lk, v0=None, mid=None, kv_mid=None, gd=None, shared=None, ph=None, hm=None, kv_k=None, _ckpt=False, shared_sets=None, kv_shared=None, v0_k=None, _l0_only=False, moe_shared=None, kv0_lin=None, x0_sq=None, kv_lift=None, inv_rms=None, deep_mode=False, thin_idx=None, slot_map=None, kv0_shared=None):
        """Compact compiled graph for `mem_pre_loop=True, near=None` thin passes: zero `x+xa` recompute and zero dense `x`/`h`/`stop` `index_put`."""
        onk = on[b, t]
        hnk = self.norm(xk)
        bk = xk if xak is None else xk + xak
        if lk is not None:
            bk = bk + torch.where(onk, self._mhc_read_2d(hnk, lk), 0).to(xk.dtype)
        if ph is not None:
            bk = bk + torch.where(onk, self._ares_read_2d(hnk, ph, hm), 0).to(xk.dtype)
        yk_in = bk + lift
        hk_m, q, z = self._thin_query(yk_in)
        got, counts = self._thin_mem_read(yk_in, hk_m, q, z, b, onk, own, laid, compact, pk, pl, (), shared, shared_sets=shared_sets)
        bk_m = (bk + torch.where(onk, got, 0).to(xk.dtype)).to(base_p0.dtype)
        sg_k = self._sg_msg(hnk, bk, xk, lift, onk) if self.c.loop_split_gates else None
        out_b = (self._thin_blocks_ckpt(base_p0, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, bk_m=bk_m, sg_k=sg_k, _l0_only=_l0_only, moe_shared=moe_shared, kv0_lin=kv0_lin, x0_sq=x0_sq, kv_lift=kv_lift, inv_rms=inv_rms, deep_mode=deep_mode, thin_idx=thin_idx, slot_map=slot_map, kv0_shared=kv0_shared)
                 if _ckpt else self._thin_blocks(base_p0, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, bk_m=bk_m, sg_k=sg_k, moe_shared=moe_shared, kv0_lin=kv0_lin, x0_sq=x0_sq, kv_lift=kv_lift, inv_rms=inv_rms, deep_mode=deep_mode, thin_idx=thin_idx, slot_map=slot_map, kv0_shared=kv0_shared))
        yk = out_b[0] if mid is not None else out_b
        cand = yk
        if self.c.step_gate:
            dx = cand - xk
            cand = xk + self._step_gate(hnk, dx, gd) * dx
        new = torch.where(onk, cand, xk).to(xk.dtype)
        hk = self.norm(new)
        sk_stop = self._halt(hk, new, xk)
        if self.c.halt_delta:
            sk_stop = torch.where(onk[:, 0], sk_stop, stop_k)
        out = (new, hk, sk_stop, counts)
        if lk is not None:
            lk = self._mhc_write_2d(hk, new - bk, lk, on=onk[:, 0])
            out = (*out, lk)
        if ph is not None:
            ph = self._phist_push(ph, hk, onk, delta=(new - bk) if self.c.loopback else None)
            out = (*out, ph)
        return (*out, *out_b[1:]) if mid is not None else out

    def _thin_step_mhc_compact_ckpt(self, base_p0, xk, stop_k, lift, cis, on, b, t, own, laid, compact, pk, pl, xak, lk, v0=None, mid=None, kv_mid=None, gd=None, shared=None, ph=None, hm=None, kv_k=None, shared_sets=None, kv_shared=None, v0_k=None, _l0_only=False, moe_shared=None, kv0_lin=None, x0_sq=None, kv_lift=None, inv_rms=None, deep_mode=False, thin_idx=None, slot_map=None, kv0_shared=None):
        return self._thin_step_mhc_compact(base_p0, xk, stop_k, lift, cis, on, b, t, own, laid, compact, pk, pl, xak, lk, v0=v0, mid=mid, kv_mid=kv_mid, gd=gd, shared=shared, ph=ph, hm=hm, kv_k=kv_k, _ckpt=True, shared_sets=shared_sets, kv_shared=kv_shared, v0_k=v0_k, _l0_only=_l0_only, moe_shared=moe_shared, kv0_lin=kv0_lin, x0_sq=x0_sq, kv_lift=kv_lift, inv_rms=inv_rms, deep_mode=deep_mode, thin_idx=thin_idx, slot_map=slot_map, kv0_shared=kv0_shared)

    def _thin_step_mhc(self, x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl, xa, lk, v0=None, mid=None, kv_mid=None, gd=None, shared=None, ph=None, hm=None, kv_k=None, _ckpt=False, shared_sets=None, kv_shared=None, v0_k=None, _l0_only=False, deep_mode=False):
        """One compiled graph for a `thin_fed` pass with N325 mHC and/or Pass-AttnRes."""
        begin, bk, hnk = self._thin_begin_mhc(x, on, b, t, xa, lk, ph, hm, make_begin=not self.c.mem_pre_loop)
        onk = on[b, t]
        sg_k = self._sg_msg(hnk, bk, x[b, t], lift, onk) if self.c.loop_split_gates else None
        if self.c.mem_pre_loop:
            yk_in = bk + lift
            hk_m, q, z = self._thin_query(yk_in)
            got, counts = self._thin_mem_read(yk_in, hk_m, q, z, b, onk, own, laid, compact, pk, pl, (), shared, shared_sets=shared_sets)
            bk_m = bk + torch.where(onk, got, 0).to(x.dtype)
            out_b = (self._thin_blocks_ckpt(begin, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, bk_m=bk_m, sg_k=sg_k, _l0_only=_l0_only, deep_mode=deep_mode)
                     if _ckpt else self._thin_blocks(begin, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, bk_m=bk_m, sg_k=sg_k, deep_mode=deep_mode))
            yk = out_b[0] if mid is not None else out_b
            out_r = self._thin_finish(x, h, stop, yk, counts, b, t, onk, bk=bk, lk=lk, hnk=hnk, gd=gd, ph=ph)
            return (*out_r, *out_b[1:]) if mid is not None else out_r
        out_p = (self.thin_pass_ckpt if _ckpt else self.thin_pass)(begin, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, sg_k=sg_k, deep_mode=deep_mode)
        out_r = self._thin_read(x, h, stop, *out_p[:4], b, t, on, own, laid, compact, pk, pl, shared=shared, bk=bk, lk=lk, hnk=hnk, gd=gd, ph=ph, shared_sets=shared_sets)
        return (*out_r, *out_p[4:]) if mid is not None else out_r

    def _thin_step_mhc_ckpt(self, x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl, xa, lk, v0=None, mid=None, kv_mid=None, gd=None, shared=None, ph=None, hm=None, kv_k=None, shared_sets=None, kv_shared=None, v0_k=None, _l0_only=False, deep_mode=False):
        return self._thin_step_mhc(x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl, xa, lk, v0=v0, mid=mid, kv_mid=kv_mid, gd=gd, shared=shared, ph=ph, hm=hm, kv_k=kv_k, _ckpt=True, shared_sets=shared_sets, kv_shared=kv_shared, v0_k=v0_k, _l0_only=_l0_only, deep_mode=deep_mode)

    def _thin_step_near_mhc(self, x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, table, weigh, err, xa, lk, v0=None, mid=None, kv_mid=None, gd=None, shared=None, ph=None, hm=None, kv_k=None, _ckpt=False, shared_sets=None, kv_shared=None, v0_k=None, deep_mode=False):
        """One compiled graph for a Stage-2 `thin_fed` + `near` pass with N325 mHC and/or Pass-AttnRes."""
        begin, bk, hnk = self._thin_begin_mhc(x, on, b, t, xa, lk, ph, hm)
        sg_k = self._sg_msg(hnk, bk, x[b, t], lift, on[b, t]) if self.c.loop_split_gates else None
        out_p = (self.thin_pass_ckpt if _ckpt else self.thin_pass)(begin, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, sg_k=sg_k, deep_mode=deep_mode)
        yk, hk, q, z = out_p[:4]
        nb = (self.mem.nearby_at_heads if self.mem.read_h > 1 else self.mem.nearby_at)(z, table, weigh, err, own, at, sorted_unique=True)
        out_r = self._thin_read(x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, [nb], shared=shared, bk=bk, lk=lk, hnk=hnk, gd=gd, ph=ph, shared_sets=shared_sets)
        return (*out_r, *out_p[4:]) if mid is not None else out_r

    def _thin_step_near_mhc_ckpt(self, x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, table, weigh, err, xa, lk, v0=None, mid=None, kv_mid=None, gd=None, shared=None, ph=None, hm=None, kv_k=None, shared_sets=None, kv_shared=None, v0_k=None, deep_mode=False):
        return self._thin_step_near_mhc(x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, table, weigh, err, xa, lk, v0=v0, mid=mid, kv_mid=kv_mid, gd=gd, shared=shared, ph=ph, hm=hm, kv_k=kv_k, _ckpt=True, shared_sets=shared_sets, kv_shared=kv_shared, v0_k=v0_k, deep_mode=deep_mode)

    def _thin_step(self, x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl, begin=None, v0=None, mid=None, kv_mid=None, gd=None, shared=None, kv_k=None, _ckpt=False, shared_sets=None, kv_shared=None, v0_k=None, _l0_only=False, deep_mode=False):
        """`thin_pass` and `_thin_read` in one function: a pass after the first with `thin_fed` and no read inside a chunk."""
        beg = x if begin is None else begin
        onk = on[b, t]
        sg_k = self._sg_msg(self.norm(x[b, t]), beg[b, t], x[b, t], lift, onk) if self.c.loop_split_gates else None
        if self.c.mem_pre_loop:
            bk = beg[b, t]
            yk_in = bk + lift
            hk_m, q, z = self._thin_query(yk_in)
            got, counts = self._thin_mem_read(yk_in, hk_m, q, z, b, onk, own, laid, compact, pk, pl, (), shared, shared_sets=shared_sets)
            bk_m = bk + torch.where(onk, got, 0).to(x.dtype)
            out_b = (self._thin_blocks_ckpt(beg, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, bk_m=bk_m, sg_k=sg_k, _l0_only=_l0_only, deep_mode=deep_mode)
                     if _ckpt else self._thin_blocks(beg, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, bk_m=bk_m, sg_k=sg_k, deep_mode=deep_mode))
            yk = out_b[0] if mid is not None else out_b
            out_r = self._thin_finish(x, h, stop, yk, counts, b, t, onk, gd=gd)
            return (*out_r, *out_b[1:]) if mid is not None else out_r
        out_p = (self.thin_pass_ckpt if _ckpt else self.thin_pass)(beg, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, sg_k=sg_k, deep_mode=deep_mode)
        out_r = self._thin_read(x, h, stop, *out_p[:4], b, t, on, own, laid, compact, pk, pl, shared=shared, gd=gd, shared_sets=shared_sets)
        return (*out_r, *out_p[4:]) if mid is not None else out_r

    def _thin_step_ckpt(self, x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl, begin=None, v0=None, mid=None, kv_mid=None, gd=None, shared=None, kv_k=None, shared_sets=None, kv_shared=None, v0_k=None, _l0_only=False, deep_mode=False):
        return self._thin_step(x, h, stop, lift, cis, on, b, t, own, laid, compact, pk, pl, begin=begin, v0=v0, mid=mid, kv_mid=kv_mid, gd=gd, shared=shared, kv_k=kv_k, _ckpt=True, shared_sets=shared_sets, kv_shared=kv_shared, v0_k=v0_k, _l0_only=_l0_only, deep_mode=deep_mode)

    # With the read inside a chunk (the second stage) and nothing in it that waits for the card (`_near_in_graph`: the pairs
    # summed by the Triton kernels, slm/overlap_kernel.py), a pass with `thin_fed` as one compiled graph (`_thin_step_near`,
    # `quick_thin_near`) in place of two and `nearby_at` between them as written (21 November: a review's T4, part B). On since
    # its laps (N333, adopted D181; train.py --no-thin-near-step: off).
    thin_near_step = True

    def _thin_step_near(self, x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, table, weigh, err, begin=None, v0=None, mid=None, kv_mid=None, gd=None, shared=None, kv_k=None, _ckpt=False, shared_sets=None, kv_shared=None, v0_k=None, deep_mode=False):
        """`_thin_step` with the read inside a chunk (`Config.near`, the second stage)."""
        beg = x if begin is None else begin
        sg_k = self._sg_msg(self.norm(x[b, t]), beg[b, t], x[b, t], lift, on[b, t]) if self.c.loop_split_gates else None
        out_p = (self.thin_pass_ckpt if _ckpt else self.thin_pass)(beg, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid, kv_k=kv_k, kv_shared=kv_shared, v0_k=v0_k, sg_k=sg_k, deep_mode=deep_mode)
        yk, hk, q, z = out_p[:4]
        nb = (self.mem.nearby_at_heads if self.mem.read_h > 1 else self.mem.nearby_at)(z, table, weigh, err, own, at, sorted_unique=True)
        out_r = self._thin_read(x, h, stop, yk, hk, q, z, b, t, on, own, laid, compact, pk, pl, [nb], shared=shared, gd=gd, shared_sets=shared_sets)
        return (*out_r, *out_p[4:]) if mid is not None else out_r

    def _thin_step_near_ckpt(self, x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, table, weigh, err, begin=None, v0=None, mid=None, kv_mid=None, gd=None, shared=None, kv_k=None, shared_sets=None, kv_shared=None, v0_k=None, deep_mode=False):
        return self._thin_step_near(x, h, stop, lift, cis, on, b, t, own, at, laid, compact, pk, pl, table, weigh, err, begin=begin, v0=v0, mid=mid, kv_mid=kv_mid, gd=gd, shared=shared, kv_k=kv_k, _ckpt=True, shared_sets=shared_sets, kv_shared=kv_shared, v0_k=v0_k, deep_mode=deep_mode)

    def _near_in_graph(self, near, x):
        """Whether the read inside a chunk `near` (`Overlay.inside`'s) can be in a compiled graph (`quick_thin_near`): nothing in
        it waits for the card. By matching keys (`fast_near`) where the pairs are summed by the Triton kernels (`on_triton`:
        `_Pairs` asks the card how many there are); from the table of the writes (embedding_bag) always."""
        return not isinstance(near[0], tuple) or on_triton(x)

    def blocks(self, x, lift, on, cis, v0=None, mid=None, sg_msg=None, sg_mid=None, deep_mode=False, kv_l0=None):
        """`think` without the memory's query (`thin_fed`): a pass's blocks (always `r >= 1`). -> the states after them (and updated mid)."""
        y = x + lift
        new_mid = [] if mid is not None else None
        mid_idx = self._mid_mlp_idx()
        for i, blk in enumerate(self.loop):
            sg_i = sg_mid if (i > 0 and sg_mid is not None) else sg_msg
            if i == mid_idx:
                out = blk.mlp(y, sg_msg=sg_i, deep_mode=deep_mode)
            elif i == 0 and kv_l0 is not None:
                out = blk(y, cis, self.c.chunk, v0=v0, sg_msg=sg_i, deep_mode=deep_mode, kv_frozen=kv_l0, on=on)
            else:
                out = blk(y, cis, self.c.chunk, v0=v0, sg_msg=sg_i, deep_mode=deep_mode)
            if mid is not None and i < len(self.loop) - 1:
                y = torch.where(on, out, mid[i])
                new_mid.append(y)
            else:
                y = torch.where(on, out, y)
        return (y, new_mid) if mid is not None else y

    thin_mlp = False  # with `thin_fed`: the MLPs too run for the running tokens alone (`blocks_rows`; train.py --thin-mlp); the same numbers

    def blocks_rows(self, x, lift, cis, b, t, on=None, v0=None, mid=None, kv_mid=None, sorted_unique=False, kv_k=None, kv_shared=None, v0_k=None, sg_k=None, moe_shared=None, kv0_lin=None, x0_sq=None, kv_lift=None, inv_rms=None, bk_m=None, deep_mode=False, thin_idx=None, slot_map=None, kv0_shared=None):
        """`blocks` for the running tokens (b, t) (K,): `loop[0]` runs `attn_thin_tail` (or `attn_thin_frozen_kv`
        when `Config.loop0_frozen_kv` is enabled); when `kv_mid` is supplied, `loop[1:]` reuse pass-0's frozen KV."""
        use_l0_frozen = bool(self.c.loop0_frozen_kv and kv_mid is not None)
        use_fkv0 = (not use_l0_frozen) and kv0_lin is not None and (inv_rms is not None or x0_sq is not None) and len(self.loop) > 0 and self.loop[0].canon is None and (len(self.loop) == 1 or kv_mid is not None)
        y = None if (use_fkv0 or use_l0_frozen) else (x + lift)
        keep = None if on is None else on[b, t]
        if thin_idx is None and sorted_unique and len(self.loop) and x.is_cuda:
            ts = _thin_sdpa_kernels()
            blk0 = self.loop[0]
            if ts is not None and ts.can_triton_thin_sdpa_cfg(x, blk0.qkv.weight.dtype, self.c.chunk, blk0.h, blk0.g, blk0.hd):
                thin_idx = ts.prepare_thin_sdpa_index(b, t, x.shape[0], x.shape[1], self.c.chunk)
        compact_mid = mid is not None and len(mid) > 0 and mid[0].ndim == 2
        new = (x + lift)[b, t] if not len(self.loop) else None  # (no blocks in the loop: the states as they come, as `blocks` leaves them)
        new_mid = [] if mid is not None else None
        new_kv_mid = [] if kv_mid is not None else None
        mid_idx = self._mid_mlp_idx()
        sg_batched = self._batch_loop_sg(sg_k, mid_idx)
        kv_pos = 0
        for i, blk in enumerate(self.loop):
            msh_i = None if (moe_shared is None or deep_mode) else moe_shared[i]
            if i == mid_idx:
                sg_m = blk.sg.mlp_delta(sg_k) if (blk.sg is not None and sg_k is not None) else None
                pre_i = new
                new = blk.mlp(pre_i, sg_m=sg_m, moe_dw_shared=msh_i, deep_mode=deep_mode)
                if i < len(self.loop) - 1:
                    if mid is not None:
                        if compact_mid and kv_mid is not None:
                            new = new if keep is None else torch.where(keep, new, mid[i])
                            new_mid.append(new)
                        else:
                            new = new if keep is None else torch.where(keep, new, mid[i][b, t])
                            if kv_mid is None:
                                y = mid[i].index_put((b, t), new)
                                new_mid.append(y)
                            else:
                                new_mid.append(mid[i].index_put((b, t), new))
                    else:
                        new = new if keep is None else torch.where(keep, new, y[b, t])
                        y = y.index_put((b, t), new)
                else:
                    new = new if keep is None else torch.where(keep, new, pre_i)
            elif kv_mid is not None and (i > 0 or use_l0_frozen):
                if sg_batched is not None and i in sg_batched:
                    sg_qkv, sg_m = sg_batched[i]
                else:
                    sg_qkv, sg_m = blk.sg.all_deltas(sg_k) if (blk.sg is not None and sg_k is not None) else (None, None)
                pre_i = ((x[b, t] if bk_m is None else bk_m.to(x.dtype)) + lift.to(x.dtype)) if i == 0 else new
                att_k, kvi = blk.attn_thin_frozen_kv(pre_i, kv_mid[kv_pos], cis, self.c.chunk, b, t, keep=keep, v0=v0 if v0_k is None else v0_k, thin_idx=thin_idx,
                                                     kv_prev=None if kv_k is None else kv_k[kv_pos],
                                                     shared_kv=None if kv_shared is None else kv_shared[kv_pos],
                                                     sg_qkv=sg_qkv, slot_map=slot_map)
                kv_pos += 1
                new = blk.mlp(att_k, sg_m=sg_m, moe_dw_shared=msh_i, deep_mode=deep_mode)
                new_kv_mid.append(kvi)
                if i < len(self.loop) - 1:
                    if compact_mid:
                        new = new if keep is None else torch.where(keep, new, mid[i])
                        new_mid.append(new)
                    else:
                        new = new if keep is None else torch.where(keep, new, mid[i][b, t])
                        if new_mid is not None:
                            new_mid.append(mid[i].index_put((b, t), new))
                else:
                    new = new if keep is None else torch.where(keep, new, pre_i)
            else:
                if sg_batched is not None and i in sg_batched:
                    sg_qkv, sg_m = sg_batched[i]
                else:
                    sg_qkv, sg_m = blk.sg.all_deltas(sg_k) if (blk.sg is not None and sg_k is not None) else (None, None)
                if i == 0 and use_fkv0:
                    att0 = blk.attn_thin_tail(
                        x, cis, self.c.chunk, b, t, v0=v0, thin_idx=thin_idx, sg_qkv=sg_qkv,
                        kv0_lin=kv0_lin, x0_sq=x0_sq, lift=lift, bk_m=bk_m, kv_lift=kv_lift, inv_rms=inv_rms,
                        slot_map=slot_map, kv0_shared=kv0_shared, bijective_act=sorted_unique,
                    )
                else:
                    att0 = blk.attn_thin_tail(y, cis, self.c.chunk, b, t, v0=v0, thin_idx=thin_idx, sg_qkv=sg_qkv, slot_map=slot_map)
                new = blk.mlp(att0, sg_m=sg_m, moe_dw_shared=msh_i, deep_mode=deep_mode)
                if i < len(self.loop) - 1:
                    if mid is not None:
                        if compact_mid and kv_mid is not None:
                            new = new if keep is None else torch.where(keep, new, mid[i])
                            new_mid.append(new)
                        else:
                            new = new if keep is None else torch.where(keep, new, mid[i][b, t])
                            y = mid[i].index_put((b, t), new)
                            new_mid.append(y)
                    else:
                        new = new if keep is None else torch.where(keep, new, y[b, t])
                        y = y.index_put((b, t), new)
                else:
                    new = new if keep is None else torch.where(keep, new, y[b, t])
        if mid is not None:
            return (new, new_mid, new_kv_mid) if kv_mid is not None else (new, new_mid)
        return new

    def thin_pass(self, x, lift, cis, on, b, t, v0=None, mid=None, kv_mid=None, kv_k=None, kv_shared=None, v0_k=None, sg_k=None, deep_mode=False):
        """A pass after the first with `thin_fed`: its blocks (`blocks_rows` with `thin_mlp`, else `blocks`) and the memory's
        query of the running tokens (`_thin_query`) in one function, compiled as one graph (`compile_conv`: `quick_thin`)."""
        use_kvm = self.thin_mlp and kv_mid is not None and mid is not None
        if self.thin_mlp:
            out_b = self.blocks_rows(x, lift, cis, b, t, on, v0=v0, mid=mid, kv_mid=kv_mid if use_kvm else None, sorted_unique=True, kv_k=kv_k if use_kvm else None, kv_shared=kv_shared if use_kvm else None, v0_k=v0_k if use_kvm else None, sg_k=sg_k, deep_mode=deep_mode)
        else:
            sg_full = None if sg_k is None else x.new_zeros(x.shape).index_put((b, t), sg_k.to(x.dtype))
            out_b = self.blocks(x, lift, on, cis, v0=v0, mid=mid, sg_msg=sg_full, deep_mode=deep_mode)
        if mid is not None:
            if use_kvm:
                yk, new_mid, new_kv_mid = out_b
                return (yk, *self._thin_query(yk), new_mid, new_kv_mid)
            yk, new_mid = out_b
            if not self.thin_mlp:
                yk = yk[b, t]
            return (yk, *self._thin_query(yk), new_mid)
        yk = out_b if self.thin_mlp else out_b[b, t]
        return (yk, *self._thin_query(yk))

    def thin_pass_ckpt(self, x, lift, cis, on, b, t, v0=None, mid=None, kv_mid=None, kv_k=None, kv_shared=None, v0_k=None, sg_k=None, deep_mode=False):
        """Activation-checkpointed `thin_pass` for `n_loop >= 3` thin passes (r >= 1)."""
        use_kvm = self.thin_mlp and kv_mid is not None and mid is not None
        out_b = self._thin_blocks_ckpt(x, lift, cis, on, b, t, v0=v0, mid=mid, kv_mid=kv_mid if use_kvm else None, kv_k=kv_k if use_kvm else None, kv_shared=kv_shared if use_kvm else None, v0_k=v0_k if use_kvm else None, sg_k=sg_k, deep_mode=deep_mode)
        if mid is not None:
            if use_kvm:
                yk, new_mid, new_kv_mid = out_b
                return (yk, *self._thin_query(yk), new_mid, new_kv_mid)
            yk, new_mid = out_b
            return (yk, *self._thin_query(yk), new_mid)
        return (out_b, *self._thin_query(out_b))

    quick_thin = None  # set by `compile_conv()`: `thin_pass`, compiled (open sizes)
    quick_thin_read = None  # ... `_thin_read`, compiled (open sizes): the read after it, where a read inside a chunk comes between
    quick_thin_step = None  # ... `_thin_step`, compiled (open sizes): the two as one graph, where none does (the first stage)
    quick_thin_near = None  # ... `_thin_step_near`, compiled (open sizes): the three as one graph, where one does (`thin_near_step`)
    quick_thin_step_ckpt = None
    quick_thin_near_ckpt = None
    quick_thin_mhc_ckpt = None
    quick_thin_mhc_compact = None
    quick_thin_mhc_compact_ckpt = None
    quick_thin_near_mhc_ckpt = None

    _reads = None  # inside `loss` with `Config.mem_gate`: per pass after the first, (sum of read probabilities, reads, tokens running)
    _u1_rand = None
    _u1_score = None
    _u1_gdrop = None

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

    def _read_gate_parts(self, y, on=None, h=None, force_counts=False):
        """`_read_gate` with the loss's numbers returned, not recorded: for a compiled step (`_rows_step`, gated), which keeps
        no list. -> the gate (..., 1), and with gradients (sum of read probabilities, reads, tokens running), else None."""
        g = self.reads(self.mem.norm(y.to(self.mem.q.weight.dtype)) if h is None else h)
        shut = (g > 0).to(y.dtype)
        if not (torch.is_grad_enabled() or force_counts):
            return shut, None
        p = torch.sigmoid(wide(g))  # (in 32 bits, as `halt` and `says` take theirs: in 16 a logit of 6.5 was a probability of 1, with no gradient)
        w = torch.ones_like(p) if on is None else on.to(p.dtype)
        return shut + (p - p.detach()).to(y.dtype), torch.stack(((p * w).sum(), (shut.to(p.dtype) * w).sum(), w.sum()))

    def _rows_step_full(self, xk, lift, ck, wins, sees, wi, wj, ww, laid, own, compact, pk, pl, cut, on,
                        xak=None, sk=None, v0k=None, midk=None, gd=None,
                        given=None, aim=None, place=None, b=None, feeds=None, shared=None, place_cs=None, phk=None, hm=None, t=None, go_next=None,
                        back_2d=None, shared_sets=None, win_shared=None, shared_feeds=None, deep_mode=False):
        """One unified compiled graph for a single pass of K rows run by themselves (used by BOTH `beyond()` and
        story `_rows_tail`): fuses mHC/Pass-AttnRes read + anchor + `_rows_blocks` + memory query/recall/loaded/near +
        `mem_gate` + `step_gate` (sharing `norm(xk)`) + `norm` + `_halt(halt_delta)` + mHC/phist update + optional `_rows_after`."""
        hnk = self.norm(xk) if (sk is not None or phk is not None or self.c.step_gate or self.c.loop_split_gates) else None
        xk_in = xk if xak is None else xk + xak
        if sk is not None:
            xk_in = xk_in + torch.where(on[:, None], self._mhc_read_2d(hnk, sk), 0).to(xk.dtype)
        if phk is not None:
            xk_in = xk_in + torch.where(on[:, None], self._ares_read_2d(hnk, phk, hm), 0).to(xk.dtype)
        sg_msg = self._sg_msg(hnk, xk_in, xk, lift, on[:, None]) if self.c.loop_split_gates else None
        if self.c.mem_pre_loop:
            got, counts = self._rows_mem_step(xk_in + lift, laid, own, compact, pk, pl, cut, on, self.c.mem_gate, shared=shared, shared_sets=shared_sets)
            xk_mem = xk_in + torch.where(on[:, None], got, 0).to(xk.dtype)
            out_b = self._rows_blocks(xk_mem, lift, ck, wins, sees, wi, wj, ww, on, v0k, midk, back_2d=back_2d, win_shared=win_shared, sg_msg=sg_msg, deep_mode=deep_mode)
            cand, new_midk = out_b if midk is not None else (out_b, None)
        else:
            out_b = self._rows_blocks(xk_in, lift, ck, wins, sees, wi, wj, ww, on, v0k, midk, back_2d=back_2d, win_shared=win_shared, sg_msg=sg_msg, deep_mode=deep_mode)
            y, new_midk = out_b if midk is not None else (out_b, None)
            got, counts = self._rows_mem_step(y, laid, own, compact, pk, pl, cut, on, self.c.mem_gate, shared=shared, shared_sets=shared_sets)
            cand = y + got
        if self.c.step_gate:
            dx = cand - xk
            cand = xk + self._step_gate(hnk, dx, gd) * dx
        new = torch.where(on[:, None], cand, xk).to(xk.dtype)
        hk = self.norm(new)
        sk_stop = self._halt(hk, new, xk)
        if sk is not None:
            sk = self._mhc_write_2d(hk, new - xk_in, sk, use_bmm=False, on=on)
        if phk is not None:
            phk = self._phist_push(phk, hk, on[:, None], delta=(new - xk_in) if self.c.loopback else None)
        went = xn = None
        if given is not None:
            went = (on & (given[:, 0] != -1)) if go_next is None else (on & go_next)
            xn = new
            if feeds is not None:
                has = (given >= 0) & went[:, None]
                back = self._feed_lookup(given, has, feeds, hk.dtype, shared_feeds=shared_feeds)
                if aim is not None:
                    at = aim.clamp(min=0)
                    got_a = self._span_read(place, b, at[:, 0], at[:, 1], place_cs, t=t)
                    back = back + (got_a * ((aim[:, 0] >= 0) & went)[:, None]).to(hk.dtype)
                xn = xn + back
        return new, hk, sk_stop, counts, sk, new_midk, went, xn, phk

    def _rows_step_tail(self, xk, hk_prev, stop_prev, lift, ck, x_s, cis_s, v0_s, back, wins_rest, sees, wi, wj, ww,
                        laid, own, compact, pk, pl, cut, on, thr_k,
                        xak=None, sk=None, v0k=None, midk=None, gd=None, shared=None, phk=None, hm=None, indexed=False, shared_sets=None, win_shared=None, deep_mode=False):
        """Lean fused compiled step for story `_rows_tail`: computes `loop[0]` window KV inline (when `midk` is present),
        runs the single-pass row step, preserves stopped rows' previous `h/stop`, and computes `next_on` & `on.sum()`."""
        mid_idx = self._mid_mlp_idx()
        n_kv_exp = len(self.loop) - (1 if mid_idx >= 0 else 0)
        l0_frozen = bool(self.c.loop0_frozen_kv and midk is not None and len(wins_rest) == n_kv_exp)
        if indexed:
            if l0_frozen:
                wins = wins_rest
            elif midk is not None:
                win0 = self.loop[0].kv((x_s + lift)[None], cis_s, v0_s)[0].transpose(0, 1)
                wins = [win0] + wins_rest
            else:
                wins = [blk.kv((x_s + lift)[None], cis_s, v0_s)[0].transpose(0, 1) for i, blk in enumerate(self.loop) if i != mid_idx]
            back_2d = back
        else:
            if l0_frozen:
                wins = wins_rest
            elif midk is not None:
                win0 = self.loop[0].kv((x_s + lift)[None], cis_s, v0_s)[0].transpose(0, 1)[back].unflatten(0, (len(xk), 2 * self.c.chunk))
                wins = [win0] + wins_rest
            else:
                wins = [blk.kv((x_s + lift)[None], cis_s, v0_s)[0].transpose(0, 1)[back].unflatten(0, (len(xk), 2 * self.c.chunk)) for i, blk in enumerate(self.loop) if i != mid_idx]
            back_2d = None
        new, hk, sk_stop, counts, sk, new_midk, _, _, phk = self._rows_step_full(
            xk, lift, ck, wins, sees, wi, wj, ww, laid, own, compact, pk, pl, cut, on,
            xak=xak, sk=sk, v0k=v0k, midk=midk, gd=gd, shared=shared, phk=phk, hm=hm, back_2d=back_2d, shared_sets=shared_sets, win_shared=win_shared, deep_mode=deep_mode,
        )
        hk_cur = torch.where(on[:, None], hk, hk_prev)
        stop_cur = torch.where(on, sk_stop, stop_prev)
        next_on = on & ~(stop_cur > thr_k)
        on_sum = on.sum()
        return new, hk_cur, stop_cur, next_on, on_sum, counts, sk, new_midk, phk

    def _rows_tail_call(self, xk, hk_prev, stop_prev, lift, ck, x_s, cis_s, v0_s, back, wins_rest, sees, wi, wj, ww,
                        laid, own, sets, pairs, cut, on, thr_k,
                        xak=None, sk=None, v0k=None, midk=None, gd=None, shared=None, phk=None, hm=None, indexed=False, win_shared=None, deep_mode=False):
        """Invoke `quick_rows_tail` with `K == 1` padding and dynamic-dim marks (zero recompiles across story tail sizes)."""
        K = len(xk)
        compiled = self.quick_rows_tail is not None and torch.is_grad_enabled() and len(x_s) > 1
        compact, pk, pl, shared_sets, _ = self._prep_compact_sets(sets, pairs, compiled)
        pad1 = compiled and K == 1
        if pad1:
            rep = lambda t: None if t is None else torch.cat((t, t), 0)
            xk, hk_prev, stop_prev, ck, sees, own, thr_k = rep(xk), rep(hk_prev), rep(stop_prev), rep(ck), rep(sees), rep(own), rep(thr_k)
            back = torch.cat((back, back), 0)
            if not indexed:
                wins_rest = [rep(w) for w in wins_rest]
            wi = torch.cat((wi, wi.new_ones(1)))
            wj = torch.cat((wj, wj.new_ones(1)))
            ww = torch.cat((ww, ww[:1]))
            cut = None if cut is None else tuple(rep(p) for p in cut)
            on = torch.cat((on, on.new_zeros(1)))
            xak, sk, phk, gd = rep(xak), rep(sk), rep(phk), rep(gd)
            v0k = None if v0k is None else torch.cat((v0k, v0k), 2)
            midk = None if midk is None else [rep(m) for m in midk]
        fn = self.quick_rows_tail if compiled else self._rows_step_tail
        if compiled:
            for td in (xk, hk_prev, stop_prev, ck, sees, own, thr_k, on, xak, sk, phk, gd,
                       x_s, back, wi, wj, ww, compact, pk, pl, *(cut or ()), *(midk or ())):
                if td is not None:
                    torch._dynamo.maybe_mark_dynamic(td, 0)
            if v0k is not None:
                torch._dynamo.maybe_mark_dynamic(v0k, 2)
            torch._dynamo.mark_static(laid, 1)
            if indexed:
                torch._dynamo.mark_static(back, 1)
                for w in wins_rest:
                    torch._dynamo.maybe_mark_dynamic(w, 0)
            else:
                for w in wins_rest:
                    torch._dynamo.mark_static(w, 1)
            torch._dynamo.mark_static(sees, 3)
        new, hk_cur, stop_cur, next_on, on_sum, counts, sk, new_midk, phk = fn(
            xk, hk_prev, stop_prev, lift, ck, x_s, cis_s, v0_s, back, wins_rest, sees, wi, wj, ww,
            laid, own, compact, pk, pl, cut, on, thr_k,
            xak=xak, sk=sk, v0k=v0k, midk=midk, gd=gd, shared=shared, phk=phk, hm=hm, indexed=indexed, shared_sets=shared_sets, win_shared=win_shared,
            **({"deep_mode": True} if deep_mode else {}),
        )
        if counts is not None and self._reads is not None:
            self._reads.append(counts)
        if pad1:
            sl = lambda t: None if t is None else t[:1]
            new, hk_cur, stop_cur, next_on, sk, phk = sl(new), sl(hk_cur), sl(stop_cur), sl(next_on), sl(sk), sl(phk)
            new_midk = None if new_midk is None else [m[:1] for m in new_midk]
        return new, hk_cur, stop_cur, next_on, on_sum, sk, new_midk, phk

    @staticmethod
    def _mark_rows_invariant(laid, wins, sees, wi, wj, ww, cut, place, compact=None, pk=None, pl=None, back_2d=None):
        """Mark pass-invariant `beyond()` tensors once per segment rather than on every pass."""
        for td in (laid, wi, wj, ww, compact, pk, pl, back_2d, *(cut or ())):
            if td is not None:
                torch._dynamo.maybe_mark_dynamic(td, 0)
        torch._dynamo.mark_static(laid, 1)
        if back_2d is not None:
            torch._dynamo.mark_static(back_2d, 1)
            for w in wins:
                torch._dynamo.maybe_mark_dynamic(w, 0)
        else:
            for w in wins:
                torch._dynamo.mark_static(w, 1)
        torch._dynamo.mark_static(sees, 3)
        if place is not None:
            torch._dynamo.maybe_mark_dynamic(place, (0, 1))

    def _rows_full_call(self, xk, lift, ck, wins, sees, wi, wj, ww, laid, own, sets, pairs, cut, on,
                        xak=None, sk=None, v0k=None, midk=None, gd=None,
                        given=None, aim=None, place=None, b=None, feeds=None, shared=None, place_cs=None, phk=None, hm=None, t=None, go_next=None,
                        premarked=False, back_2d=None, win_shared=None, shared_feeds=None, deep_mode=False):
        """Invoke `quick_rows_full` (when compiled & grad-enabled) with size-1 padding (`K == 1` -> `2` with `on[1]=False`)
        and dynamic-dim marks on `xk/wi/wj/ww/compact/pk/pl/cut` so varying sizes share compiled graphs with zero recompiles.
        When `pk is None`, passes `None` directly to skip dummy `embedding_bag` allocation and backward."""
        K = len(xk)
        compiled = self.quick_rows_full is not None and torch.is_grad_enabled() and (back_2d is None or len(wins[0]) > 1)
        compact, pk, pl, shared_sets, fresh_pk = self._prep_compact_sets(sets, pairs, compiled)
        pad1 = compiled and K == 1
        if pad1:
            rep = lambda t: None if t is None else torch.cat((t, t), 0)
            xk, ck, sees, own = rep(xk), rep(ck), rep(sees), rep(own)
            if back_2d is not None:
                back_2d = rep(back_2d)
            else:
                wins = [rep(w) for w in wins]
            wi = torch.cat((wi, wi.new_ones(1)))
            wj = torch.cat((wj, wj.new_ones(1)))
            ww = torch.cat((ww, ww[:1]))
            cut = None if cut is None else tuple(rep(p) for p in cut)
            on = torch.cat((on, on.new_zeros(1)))
            if go_next is not None:
                go_next = torch.cat((go_next, go_next.new_zeros(1)))
            xak, sk, phk, gd = rep(xak), rep(sk), rep(phk), rep(gd)
            v0k = None if v0k is None else torch.cat((v0k, v0k), 2)
            midk = None if midk is None else [rep(m) for m in midk]
            given, aim, b, t = rep(given), rep(aim), rep(b), rep(t)
        fn = self.quick_rows_full if compiled else self._rows_step_full
        if compiled:
            torch._dynamo.maybe_mark_dynamic(xk, 0)
            if go_next is not None:
                torch._dynamo.maybe_mark_dynamic(go_next, 0)
            if premarked and not pad1:
                if fresh_pk:
                    for td in (compact, pk, pl):
                        torch._dynamo.maybe_mark_dynamic(td, 0)
            else:
                self._mark_rows_invariant(laid, wins, sees, wi, wj, ww, cut, place, compact, pk, pl, back_2d=back_2d)
        new, hk, sk_stop, counts, sk, new_midk, went, xn, phk = fn(
            xk, lift, ck, wins, sees, wi, wj, ww, laid, own, compact, pk, pl, cut, on,
            xak=xak, sk=sk, v0k=v0k, midk=midk, gd=gd, given=given, aim=aim, place=place, b=b, feeds=feeds, shared=shared, place_cs=place_cs, phk=phk, hm=hm, t=t, go_next=go_next,
            back_2d=back_2d, shared_sets=shared_sets, win_shared=win_shared, shared_feeds=shared_feeds,
            **({"deep_mode": True} if deep_mode else {}),
        )
        if counts is not None and self._reads is not None:
            self._reads.append(counts)
        if pad1:
            sl = lambda t: None if t is None else t[:1]
            new, hk, sk_stop, sk, went, xn, phk = sl(new), sl(hk), sl(sk_stop), sl(sk), sl(went), sl(xn), sl(phk)
            new_midk = None if new_midk is None else [m[:1] for m in new_midk]
        return new, hk, sk_stop, sk, new_midk, went, xn, phk

    def _rows_tail(self, x, h, stop, active, real, few, start_r, D, top, tie, cis, seen, sets, near,
                   cut, xa, lanes, v0, mid, records, xs, count, shared=None, phist=None, kv_mid=None, unstack=False, sg_mid=None):
        """Multi-pass fused rows loop for story passes `r = start_r .. D - 1` when `few` (K <= ~768, typically 25-45)
        tokens remain active: reuses `BeyondCGPool` CUDA graphs when guards match, otherwise computes `_windows_prep`
        and `_rows_ready` ONCE and runs each pass in `quick_rows_tail` with bit-exact stopped-token semantics."""
        (b, t), (B, T), n = few, x.shape[:2], seen.shape[1]
        if getattr(self, "rows_tail_cg", True) and getattr(self, "beyond_cg", False) and (kv_mid is not None or sg_mid is None):
            from .beyond_cg import try_rows_tail_cg
            cg_out = try_rows_tail_cg(
                self, x, h, stop, active, b, t, start_r, D, tie, cis, seen, sets, near,
                cut, xa, lanes, v0, mid, records, xs, count, shared, phist, kv_mid=kv_mid, unstack=unstack,
            )
            if cg_out is not None:
                return cg_out
        K = len(b)
        use_idx = self._use_rows_idx(x)
        x_s, cis_s, v0_s, back, wins_rest, sees, wi, wj, ww = self._windows_prep(x, xa, cis, b, t, v0, mid, kv_mid=kv_mid, indexed=use_idx, sg_mid=sg_mid)
        win_shared = None
        if use_idx and wins_rest and (D - start_r) > 1 and torch.is_grad_enabled():
            rk = _rows_sdpa_kernels()
            if rk is not None:
                l0_fr = bool(self.c.loop0_frozen_kv and kv_mid is not None)
                ws = ([rk.rows_sdpa_shared(w) for w in wins_rest] if l0_fr
                      else [None] + [rk.rows_sdpa_shared(w) for w in wins_rest])
                if any(s is not None for s in ws):
                    win_shared = ws
        own, pairs, inner = self._rows_ready(b, t, n, sets, near)
        laid = seen.flatten(0, 1)
        xk = x[b, t]
        hk_prev = h[b, t]
        stop_prev = stop[b, t]
        xak = None if xa is None else xa[b, t]
        v0k = None if v0 is None else v0[b, :, t].transpose(0, 1)[None].contiguous()
        midk = None if mid is None else (self._mid_pick(mid, b, t, B, T)[0] if isinstance(mid, tuple) else [m[b, t] for m in mid])
        ck = cis[t]
        cut_k = cut.expand(K).clone() if cut.ndim == 0 else cut[b, t]
        sk = None if lanes is None else self._lanes_pick(lanes, b, t, B, T)[0]
        phk = None if phist is None else self._phist_pick(phist, b, t, B, T)[0]
        gdk = None
        if self.c.gate_drop > 0 and self.c.step_gate:
            gdk = self._u1_gdrop[b, t, None] if self._u1_gdrop is not None else b.new_zeros((K, 1), dtype=torch.bool)
        on_k = torch.ones(K, dtype=torch.bool, device=x.device)
        more_passes = x.new_zeros((), dtype=torch.long)
        x_base, h_base = x, h
        slot_map = None
        if unstack:
            slot_map = torch.full((B, T), -1, dtype=torch.int32, device=x.device)
            slot_map[b, t] = torch.arange(K, dtype=torch.int32, device=x.device)
        for r2 in range(start_r, D):
            lift = self.passes[r2] + tie
            hm2 = self._phist_mask(r2, x.device) if phk is not None else None
            xk, hk_cur, stop_cur, next_on, on_sum, sk, midk, phk = self._rows_tail_call(
                xk, hk_prev, stop_prev, lift, ck, x_s, cis_s, v0_s, back, wins_rest, sees, wi, wj, ww,
                laid, own, sets, pairs, inner, on_k, cut_k,
                xak=xak, sk=sk, v0k=v0k, midk=midk, gd=gdk, shared=shared, phk=phk, hm=hm2, indexed=use_idx, win_shared=win_shared,
                deep_mode=self._is_deep_pass(r2),
            )
            hk_prev, stop_prev = hk_cur, stop_cur
            stop = stop.index_put((b, t), stop_cur)
            if unstack:
                h_rec = ("sparse", h_base, hk_cur, b, t, slot_map)
                x_rec = ("sparse", x_base, xk, b, t, slot_map)
                records.append((h_rec, stop, active))
                if xs is not None:
                    xs.append(x_rec)
            else:
                x = x.index_put((b, t), xk)
                h = h.index_put((b, t), hk_cur)
                records.append((h, stop, active))
                if xs is not None:
                    xs.append(x)
            more_passes = more_passes + on_sum
            if count is not None:
                count.index_put_((b, t), on_k.to(count.dtype), accumulate=True)
            if r2 < D - 1:
                on_k = next_on
                active = active.index_put((b, t), on_k)
                if not on_k.any():
                    if top == D:
                        if unstack:
                            records += [(h_rec, stop, torch.zeros_like(active))] * (D - 1 - r2)
                            if xs is not None:
                                xs += [x_rec] * (D - 1 - r2)
                        else:
                            records += [(h, stop, torch.zeros_like(active))] * (D - 1 - r2)
                            if xs is not None:
                                xs += [x] * (D - 1 - r2)
                    break
        if unstack:
            x = x_base.index_put((b, t), xk)
            h = h_base.index_put((b, t), hk_cur)
        return x, h, stop, more_passes

    def _rows_pass(self, x, h, stop, few, lift, cis, seen, sets, load_at, near, shared=None, xa=None, lanes=None, v0=None, mid=None, phist=None, hm=None, sg_mid=None, deep_mode=False, kv_mid=None):
        """One of the first `max_loops` passes, after the first, for the real tokens that still run (`few`, (b, t)) alone."""
        (b, t), n = few, seen.shape[1]
        keep_kv = bool(self.c.loop0_frozen_kv and kv_mid is not None)
        if self._use_rows_idx(x):
            wins, sees, wi, wj, ww, back_2d = self._windows(x, lift, cis, b, t, v0, mid, xa=xa, kv_mid=(kv_mid if keep_kv else None), indexed=True, sg_mid=sg_mid)
        else:
            wins, sees, wi, wj, ww = self._windows(x, lift, cis, b, t, v0, mid, xa=xa, kv_mid=(kv_mid if keep_kv else None), sg_mid=sg_mid)
            back_2d = None
        v0k = None if v0 is None else v0[b, :, t].transpose(0, 1)[None].contiguous()
        midk = None if mid is None else [m[b, t] for m in mid]
        xk_prev = x[b, t]
        hnk = self.norm(xk_prev) if (lanes is not None or phist is not None or self.c.step_gate or self.c.loop_split_gates) else None
        xk_in = xk_prev if xa is None else xk_prev + xa[b, t]
        if lanes is not None:
            lk, lanes, idx_k = self._lanes_pick(lanes, b, t, x.shape[0], x.shape[1])
            xk_in = xk_in + self._mhc_read(hnk, lk)
        if phist is not None:
            phk, phist, p_idx = self._phist_pick(phist, b, t, x.shape[0], x.shape[1])
            xk_in = xk_in + self._ares_read(hnk, phk, hm)
        sg_k = self._sg_msg(hnk, xk_in, xk_prev, lift) if self.c.loop_split_gates else None
        if sg_k is not None and self.c.loop_mid_kv and len(self.loop) > 1:
            sg_mid = (x.new_zeros(x.shape) if sg_mid is None else sg_mid).index_put((b, t), sg_k.to(x.dtype))
        own, pairs, inner = self._rows_ready(b, t, n, sets, near)
        out_g = self._rows_go(xk_in, lift, cis[t], wins, sees, wi, wj, ww, b, t, own, seen.flatten(0, 1), sets, load_at, pairs, inner, shared, v0k=v0k, midk=midk, back_2d=back_2d, sg_msg=sg_k, deep_mode=deep_mode, keep_kv=keep_kv)
        new_kv = None
        if midk is not None:
            if keep_kv:
                cand, new_midk, new_kv = out_g[0].to(x.dtype), out_g[1], out_g[2]
            else:
                cand, new_midk = out_g[0].to(x.dtype), out_g[1]
            mid = [m.index_put((b, t), nm.to(m.dtype)) for m, nm in zip(mid, new_midk)]
        elif keep_kv:
            cand, new_kv = out_g[0].to(x.dtype), out_g[1]
        else:
            cand = out_g.to(x.dtype)
        if new_kv is not None:
            kv_mid = [km.permute(0, 2, 1, 3).index_put((b, t), nk.to(km.dtype)).permute(0, 2, 1, 3) for km, nk in zip(kv_mid, new_kv)]
        if self.c.step_gate:
            dx = cand - xk_prev
            gd = None if self._u1_gdrop is None else self._u1_gdrop[b, t, None]
            new = (xk_prev + self._step_gate(hnk, dx, gd) * dx).to(x.dtype)
        else:
            new = cand
        hk = self.norm(new)
        if lanes is not None:
            lanes = self._lanes_put(lanes, self._mhc_write(hk, new - xk_in, lk), b, t, idx_k)
        if phist is not None:
            phist = self._phist_put(phist, self._phist_push(phk, hk, delta=(new - xk_in) if self.c.loopback else None), b, t, p_idx)
        return x.index_put((b, t), new), h.index_put((b, t), hk), stop.index_put((b, t), self._halt(hk, new, xk_prev)), lanes, mid, phist, sg_mid, kv_mid

    split = False  # training (train.py --split-rows): a pass after the first is run for the rows that explore whole and, apart, for the other rows' running tokens

    def _split_pass(self, x, h, stop, dense, few, lift, cis, active, seen, sets, kept, load_at, near, shared, think, xa=None, lanes=None, r=1, v0=None, mid=None, phist=None, hm=None, sg_mid=None, kv_mid=None):
        """One of the first `max_loops` passes, after the first, in a training batch whose rows are of two kinds (`split`):
        the rows that explore whole (`dense`, (Bd,), p_seq's draw) run every token, as a pass over everything does, and of
        the others only the real tokens still running (`few`, (b, t)) run, by themselves (`_rows_pass`). The rows are apart
        in everything a pass does (attention, the overlays, the sets, the read inside a chunk), so this is the pass over
        everything, as it leaves each row. -> x, h, stop, lanes, mid, phist, sg_mid after the pass. kept: the sets of the dense rows (`Loaded.only`).

        Why. From the second stage on (p_seq 0.5) half the rows of a task batch explore and run all eight passes; in the
        others a quarter of the tokens run a second pass and 4% the eighth (a review's T1, 19 November, build/es1)."""
        c, (B, T, d) = self.c, x.shape
        C, n = c.chunk, T // c.chunk
        if len(dense):
            xd = x.index_select(0, dense)
            xd_prev = xd
            on = active.index_select(0, dense)[..., None]
            begin_d = xd if xa is None else xd + xa.index_select(0, dense)
            dl = self._lanes_dense(lanes, B, T) if lanes is not None else None
            ld = dl.index_select(0, dense) if dl is not None else None
            dp = self._phist_dense(phist, B, T) if phist is not None else None
            pd = dp.index_select(0, dense) if dp is not None else None
            hnd = self.norm(xd) if (r and (ld is not None or pd is not None or c.step_gate or c.loop_split_gates)) else None
            if r and ld is not None:
                begin_d = begin_d + torch.where(on, self._mhc_read(hnd, ld), 0)
            if r and pd is not None:
                begin_d = begin_d + torch.where(on, self._ares_read(hnd, pd, hm), 0)
            sg_d = self._sg_msg(hnd, begin_d, xd, lift, on) if (r and c.loop_split_gates) else None
            sg_md = None
            if sg_d is not None and c.loop_mid_kv and len(self.loop) > 1:
                if sg_mid is None:
                    sg_mid = x.new_zeros(x.shape)
                sg_md = torch.where(on, sg_d, sg_mid.index_select(0, dense))
                sg_mid = sg_mid.index_copy(0, dense, sg_md.to(sg_mid.dtype))
            vkw = {} if v0 is None else {"v0": v0.index_select(0, dense)}
            if mid is not None:
                vkw["mid"] = [m.index_select(0, dense) for m in mid]
            if sg_d is not None:
                vkw["sg_msg"] = sg_d
                if sg_md is not None:
                    vkw["sg_mid"] = sg_md
            if c.loop_mid_mlp_only and len(self.loop) >= 3:
                vkw["r_gt0"] = True
            if c.loop0_frozen_kv and kv_mid is not None:
                vkw["r_gt0"] = True
                vkw["kv_l0"] = kv_mid[0].index_select(0, dense)
            if self._is_deep_pass(r):
                vkw["deep_mode"] = True
            if c.mem_pre_loop:
                y_in_d = begin_d + lift
                h_m, q, z = self.mem.query_heads(y_in_d) if self.mem.read_h > 1 else self.mem.query(y_in_d)
            else:
                out_t = think(begin_d, lift, on, cis, **vkw)
                y, h_m, q, z = out_t[:4]
                if mid is not None:
                    mid = [m.index_copy(0, dense, md.to(m.dtype)) for m, md in zip(mid, out_t[4])]
                if c.loop0_frozen_kv and kv_mid is not None and len(out_t) > 5:
                    kv_mid = [km.index_copy(0, dense, kd.to(km.dtype)) for km, kd in zip(kv_mid, out_t[5])]
            fold = lambda t: t.unflatten(1, (n, C))
            keys, dv = seen.shape[-2], seen.shape[-1]
            chunks = (dense[:, None] * n + torch.arange(n, device=x.device)).flatten()  # the chunks of these rows among all
            if self.mem.read_h > 1:
                idx, val = self.mem.each(z, fold)
                parts = [self.mem.bag((idx.flatten(-3, -2) + chunks.view(-1, n, 1, 1) * keys).flatten(0, -2), seen.reshape(-1, dv), val.flatten(-3, -2).flatten(0, -2), shared).view(*val.shape[:-1], dv)]
                if kept is not None:
                    parts.append(kept.loaded_heads(self.mem, (idx, val), n))
                if near is not None:
                    one = lambda t: t.flatten(0, 1)
                    parts.append(self.mem.nearby_heads((one(idx), one(val)), near[0], near[1].index_select(0, chunks), near[2].index_select(0, chunks), chunks).unflatten(0, (len(dense), n)))
                got = self.mem.out_heads(fold(q), parts).flatten(1, 2)
            else:
                idx, val = self.mem.each(z, fold)
                parts = [self.mem.bag((idx + chunks.view(-1, n, 1, 1) * keys).flatten(0, -2), seen.reshape(-1, dv), val.flatten(0, -2), shared).view(*val.shape[:-1], dv)]
                if kept is not None:
                    parts.append(kept.loaded(self.mem, (idx, val), n))
                if near is not None:
                    one = lambda t: t.flatten(0, 1)
                    parts.append(self.mem.nearby((one(idx), one(val)), near[0], near[1].index_select(0, chunks), near[2].index_select(0, chunks), chunks).unflatten(0, (len(dense), n)))
                got = self.mem.out(fold(q), parts).flatten(1, 2)
            if c.mem_pre_loop:
                if c.mem_gate:
                    got = got * self._read_gate(y_in_d, on, h=h_m)
                y_mem_d = y_in_d + torch.where(on, got, 0).to(xd.dtype)
                lfn = (self.quick_loop_sets or self.quick_loop) if torch.is_grad_enabled() else None
                if lfn is not None:
                    vkw["bm"] = block_mask_2chunk(T, C, x.device)
                else:
                    lfn = self.loop_blocks
                out_l = lfn(y_mem_d, on, cis, **vkw)
                if c.loop_mid_kv and len(self.loop) > 1:
                    x_new_d, mid_d, kv_d = out_l[0], out_l[1], out_l[2]
                    if mid is not None:
                        mid = [m.index_copy(0, dense, md.to(m.dtype)) for m, md in zip(mid, mid_d)]
                    if c.loop0_frozen_kv and kv_mid is not None:
                        kv_mid = [km.index_copy(0, dense, kd.to(km.dtype)) for km, kd in zip(kv_mid, kv_d)]
                else:
                    x_new_d = out_l
            else:
                x_new_d = y + (got * self._read_gate(y, on) if c.mem_gate else got)  # (E2: where the gate opens)
            if r and c.step_gate:
                dx_d = x_new_d - xd_prev
                x_new_d = xd_prev + self._step_gate(hnd, dx_d) * dx_d
            xd = torch.where(on, x_new_d, xd)
            hd = self.norm(xd)
            if ld is not None:
                lanes = ("dense", dl.index_copy(0, dense, torch.where(on[..., None], self._mhc_write(hd, x_new_d - begin_d, ld), ld)))
            if pd is not None:
                phist = ("dense", dp.index_copy(0, dense, self._phist_push(pd, hd, on, delta=(x_new_d - begin_d) if self.c.loopback else None)))
            sd = self._halt(hd, xd, xd_prev)
            if r and c.halt_delta:
                sd = torch.where(on[..., 0], sd, stop.index_select(0, dense))
            x, h, stop = x.index_copy(0, dense, xd), h.index_copy(0, dense, hd), stop.index_copy(0, dense, sd)
        if few is not None:
            x, h, stop, lanes, mid, phist, sg_mid, kv_mid = self._rows_pass(x, h, stop, few, lift, cis, seen, sets, load_at, near, shared, xa, lanes, v0, mid, phist, hm, sg_mid=sg_mid, deep_mode=self._is_deep_pass(r), kv_mid=kv_mid)
        return x, h, stop, lanes, mid, phist, sg_mid, kv_mid

    def beyond(self, x, rows, start, cis, seen, sets, load_at, cut, table, feeds, place, keys, thoughts=None, points=None, said=None, aimed=None, forced=False,
               near=None, shared=None, count=None, xa=None, free=None, own_fed=None, pushed=None, lanes=None, v0=None, mid=None, place_cs=None, phist=None,
               ran=None, pick=None, kn_full=None, cap=None, vis_pts=None, kv_mid=None, shared_feeds=None, sg_mid=None):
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
        free: with `forced`, U2(c): rows from `free` on are silent tokens (`_silent`), not chains;
        pushed ((K - free,) bool or None): those forced through all `silent_on` passes.
        own_fed: with `forced`, U2(b): (B, T) bool of chains reading back their own thoughts/places.
        count: (B, T) integers, as `forward`'s: each pass a token runs here is added at its place.
        -> x with those tokens' last states, the passes they ran, and (rows, positions, states
        after each pass (S, K, d), stop logits (S, K), which ran (S, K))."""
        if getattr(self, "beyond_cg", False) and (kv_mid is not None or sg_mid is None):
            from .beyond_cg import try_beyond_cg
            cg_out = try_beyond_cg(
                self, x, rows, start, cis, seen, sets, feeds, place, thoughts, points, forced, near, shared,
                count, xa, free, own_fed, lanes, v0, mid, place_cs, phist, ran, pick, said, aimed, cap, kv_mid=kv_mid,
                shared_feeds=shared_feeds,
            )
            if cg_out is not None:
                return cg_out
        c, (B, T, d), dev = self.c, x.shape, x.device
        C, D = c.chunk, c.max_loops
        top = c.top if cap is None else min(c.top, max(D, int(cap)))
        (b, t), K, lift = rows.unbind(1), len(rows), self.passes[D - 1]
        b_orig, t_orig, K_orig = b, t, K
        if self._use_rows_idx(x):
            wins, sees, wi, wj, ww, back_2d = self._windows(x, lift, cis, b, t, v0, mid, xa=xa, kv_mid=kv_mid, indexed=True, sg_mid=sg_mid)  # every pass from here on has the same vector: worked out once
            rk = _rows_sdpa_kernels()
            win_shared = [rk.rows_sdpa_shared(w) for w in wins] if (rk is not None and torch.is_grad_enabled()) else None
            if win_shared is not None and not any(ws is not None for ws in win_shared):
                win_shared = None
            from . import fastpaths as _fp
            if _fp._ACTIVE is not None:
                _fp.note("rows_shared", "eager_shared" if win_shared is not None else "indexed_unshared",
                         K=K, U=len(wins[0]), layers=len(wins))
        else:
            wins, sees, wi, wj, ww = self._windows(x, lift, cis, b, t, v0, mid, xa=xa, kv_mid=kv_mid, sg_mid=sg_mid)  # every pass from here on has the same vector: worked out once
            back_2d = None
            win_shared = None
            from . import fastpaths as _fp
            if _fp._ACTIVE is not None:
                _fp.note("rows_shared", "dense", K=K)
        v0k = None if v0 is None else v0[b, :, t].transpose(0, 1)[None].contiguous()
        midk = None if mid is None else (self._mid_pick(mid, b, t, B, T)[0] if isinstance(mid, tuple) else [m[b, t] for m in mid])
        xk, on, ck = x[b, t], torch.ones(K, dtype=torch.bool, device=dev), cis[t]
        xak = None if xa is None else xa[b, t]
        if lanes is None:
            sk = None
        elif isinstance(lanes, tuple):
            sk = self._lanes_pick(lanes, b, t, B, T)[0]
        else:
            sk = lanes[b, t]
        if phist is None:
            phk = None
        elif isinstance(phist, tuple):
            phk = self._phist_pick(phist, b, t, B, T)[0]
        else:
            phk = phist[b, t]
        own, pairs, inner = self._rows_ready(b, t, seen.shape[1], sets, near)  # each token's overlay (the one its chunk sees), sets and writes
        laid = seen.flatten(0, 1)
        cut = cut if cut.ndim == 0 else cut[b, t]
        has = lambda g, r: None if g is None else g[b, r, :, t] if r < g.shape[1] else g.new_full((len(b), g.shape[2]), -1)  # (K_cur, slots) or (K_cur, 2)
        recs, more, heard, shown = [], 0, [], []
        runs = None if ran is None else ran[b, t]
        last = (int(runs.max()) - 1) if runs is not None else ((thoughts.shape[1] if thoughts is not None else D - 1) if forced else top - 1)  # the last pass there can be
        if forced and runs is None and free is not None:
            last = max(last if free else 0, D + c.silent_on - 1)
        selfed = None if own_fed is None else own_fed[b, t]
        shove = None if pushed is None else torch.cat((pushed.new_zeros(K - len(pushed)), pushed))
        after = self.quick_after if forced and runs is None and pick is None and said is None and aimed is None and free is None and own_fed is None else None  # training: a pass's end compiled
        fused_beyond = (forced and pick is None and said is None and aimed is None and free is None and own_fed is None
                        and self.quick_rows_full is not None
                        and (sets is None or isinstance(sets, Loaded)) and isinstance(laid, torch.Tensor) and torch.is_grad_enabled())
        gdk_zero = b.new_zeros((K, 1), dtype=torch.bool) if (fused_beyond and c.gate_drop > 0 and c.step_gate) else None
        fd_all = (feeds if feeds is not None else self.feeds()) if (fused_beyond and c.feed) else None
        if fused_beyond:
            _c0, _p0, _l0 = (sets.compact, *pairs) if isinstance(sets, Loaded) and pairs is not None else (None, None, None)
            self._mark_rows_invariant(laid, wins, sees, wi, wj, ww, inner, place, _c0, _p0, _l0, back_2d=back_2d)
        # Dynamic active-row compaction (`free is None and selfed is None`): drops finished rows that no alive row attends to,
        # preserving bit-exact attention/KV semantics while cutting late-pass work & activations by 3-5x.
        alive = torch.arange(K, device=dev)
        K_cur = K
        compacted = False
        done_parts = []
        # When silent rows (free:) coexist with longer chains (:free), drop the finished silent rows at r == D + silent_on
        # so passes 16..24 only pay window/memory cost for the ~10-30 chain rows instead of all K rows.
        dropped, saved_silent = False, None
        vis_k = [vp[b, :, t] for vp in (vis_pts or ())] if (c.point and c.point_vis and points is None and pick is None) else None

        def _rec_append(h_c, stop_c, on_c, xk_c):
            if not forced:
                return
            if not compacted:
                recs.append((h_c, stop_c, on_c) + ((xk_c,) if c.coda else ()))
                return
            h_f = h_c.new_zeros((K_orig, h_c.shape[-1])).index_copy(0, alive, h_c)
            s_f = stop_c.new_zeros((K_orig,)).index_copy(0, alive, stop_c)
            o_f = on_c.new_zeros((K_orig,)).index_copy(0, alive, on_c)
            if c.coda:
                all_i = torch.cat([p[0] for p in done_parts] + [alive])
                all_x = torch.cat([p[1] for p in done_parts] + [xk_c])
                x_f = xk_c.new_empty((K_orig, d)).index_copy(0, all_i, all_x)
                recs.append((h_f, s_f, o_f, x_f))
            else:
                recs.append((h_f, s_f, o_f))

        r = start
        while r <= last:
            if free is None and selfed is None and r > start and K_cur > self.COMPACT_MIN_K and (r - start) % 6 == 1:
                keep_mask = on.clone()
                if len(wi):
                    keep_mask = keep_mask | torch.zeros(K_cur, dtype=torch.int32, device=dev).index_add(0, wj, on[wi].to(torch.int32)).bool()
                n_keep = int(keep_mask.sum().item())
                if n_keep == 0:
                    break
                if n_keep <= (K_cur * 2) // 3:
                    compacted = True
                    drop_mask = ~keep_mask
                    done_parts.append((alive[drop_mask], xk[drop_mask]))
                    keep_idx = keep_mask.nonzero()[:, 0]
                    if len(wi):
                        remap = torch.full((K_cur,), -1, dtype=torch.long, device=dev)
                        remap[keep_idx] = torch.arange(n_keep, device=dev)
                        wm = keep_mask[wi] & keep_mask[wj]
                        wi, wj, ww = remap[wi[wm]], remap[wj[wm]], ww[wm]
                    alive = alive[keep_idx]
                    xk, on, ck, b, t = xk[keep_idx], on[keep_idx], ck[keep_idx], b[keep_idx], t[keep_idx]
                    xak = None if xak is None else xak[keep_idx]
                    sk = None if sk is None else sk[keep_idx]
                    phk = None if phk is None else phk[keep_idx]
                    v0k = None if v0k is None else v0k[:, :, keep_idx]
                    midk = None if midk is None else [m[keep_idx] for m in midk]
                    vis_k = None if vis_k is None else [vk[keep_idx] for vk in vis_k]
                    if back_2d is not None:
                        back_2d = back_2d[keep_idx]
                    else:
                        wins = [w[keep_idx] for w in wins]
                    sees = sees[keep_idx]
                    own, pairs, inner = self._rows_ready(b, t, seen.shape[1], sets, near)
                    cut = cut if cut.ndim == 0 else cut[keep_idx]
                    runs = None if runs is None else runs[keep_idx]
                    gdk_zero = None if gdk_zero is None else gdk_zero[:n_keep]
                    K_cur = n_keep
                    if fused_beyond:
                        _c0, _p0, _l0 = (sets.compact, *pairs) if isinstance(sets, Loaded) and pairs is not None else (None, None, None)
                        self._mark_rows_invariant(laid, wins, sees, wi, wj, ww, inner, place, _c0, _p0, _l0, back_2d=back_2d)
            if forced and free is not None and not dropped and r >= D + c.silent_on:
                if free == 0:
                    break
                dropped, saved_silent = True, xk[free:]
                xk, on, ck, b, t = xk[:free], on[:free], ck[:free], b[:free], t[:free]
                xak = None if xak is None else xak[:free]
                sk = None if sk is None else sk[:free]
                phk = None if phk is None else phk[:free]
                v0k = None if v0k is None else v0k[:, :, :free]
                midk = None if midk is None else [m[:free] for m in midk]
                vis_k = None if vis_k is None else [vk[:free] for vk in vis_k]
                if back_2d is not None:
                    back_2d, sees = back_2d[:free], sees[:free]
                else:
                    wins, sees = [w[:free] for w in wins], sees[:free]
                keep_w = (wi < free) & (wj < free)
                wi, wj, ww = wi[keep_w], wj[keep_w], ww[keep_w]
                own, pairs, inner = self._rows_ready(b, t, seen.shape[1], sets, near)
                cut = cut if cut.ndim == 0 else cut[:free]
                selfed = None if selfed is None else selfed[:free]
                shove = None
                has = lambda g, r: None if g is None else g[b, r, :, t] if r < g.shape[1] else g.new_full((free, g.shape[2]), -1)
            if fused_beyond:
                hm = None if (phk is None or r >= self.PASS_HIST - 1) else self._phist_mask(r, dev)
                fd = fd_all if r < top - 1 else None
                xk, h, stop, sk, midk, went, xn, phk = self._rows_full_call(
                    xk, lift, ck, wins, sees, wi, wj, ww, laid, own, sets, pairs, inner, on,
                    xak=xak, sk=sk, v0k=v0k, midk=midk, gd=gdk_zero,
                    given=has(thoughts, r), aim=has(points, r) if c.point and fd is not None else None,
                    place=place, b=b, feeds=fd, shared=shared, place_cs=place_cs, phk=phk, hm=hm, t=t if c.point_ctx else None,
                    go_next=None if runs is None else (runs > r + 1),
                    premarked=True, back_2d=back_2d, win_shared=win_shared, shared_feeds=shared_feeds if fd is feeds else None,
                    deep_mode=self._is_deep_pass(r),
                )
                _rec_append(h, stop, on, xk)
                more = more + on.sum()
                if count is not None:
                    count.index_put_((b, t), on.to(count.dtype), accumulate=True)
                on, xk = went, xn
                r += 1
                continue
            hm = self._phist_mask(r, dev) if phk is not None else None
            if sk is not None or phk is not None:
                if phk is not None:
                    xk_in = (self.quick_beyond_in if forced and self.quick_beyond_in is not None else self._beyond_in_mhc)(xk, on, xak, sk, phk, hm)
                else:
                    xk_in = (self.quick_beyond_in if forced and self.quick_beyond_in is not None else self._beyond_in_mhc)(xk, on, xak, sk)
            else:
                xk_in = xk if xak is None else xk + xak
            sg_k = self._sg_msg(self.norm(xk), xk_in, xk, lift, on[:, None]) if c.loop_split_gates else None
            out_g = self._rows_go(xk_in, lift, ck, wins, sees, wi, wj, ww, b, t, own, laid, sets, load_at, pairs, inner, shared, on, v0k=v0k, midk=midk, back_2d=back_2d, sg_msg=sg_k, deep_mode=self._is_deep_pass(r))
            if midk is not None:
                xk_new, midk = out_g
            else:
                xk_new = out_g
            if after is not None:  # (`_rows_after`: the same numbers to rounding)
                fd = (feeds if feeds is not None else self.feeds()) if c.feed and r < top - 1 else None
                if (sk is not None or phk is not None) and self.quick_after_mhc is not None:
                    ma = (xk, xk_new, xk_in, on, sk, has(thoughts, r),
                          has(points, r) if c.point and fd is not None else None, place, b, fd)
                    mkw = {}
                    if place_cs is not None:
                        mkw["place_cs"] = place_cs
                    if phk is not None:
                        mkw["phk"] = phk
                    if c.point_ctx:
                        mkw["t"] = t
                    out_am = self.quick_after_mhc(*ma, **mkw)
                    xk, h, stop, went, xn, sk = out_am[:6]
                    if phk is not None:
                        phk = out_am[6]
                else:
                    xk_prev = xk
                    if c.step_gate:
                        dx_k = xk_new - xk_prev
                        xk_new = xk_prev + self._step_gate(self.norm(xk_prev), dx_k) * dx_k
                    xk = xk_new if xak is None and sk is None and phk is None and not c.step_gate else torch.where(on[:, None], xk_new, xk_prev)
                    args = (xk, on, has(thoughts, r), has(points, r) if c.point and fd is not None else None, place, b, fd)
                    if c.halt_delta or place_cs is not None or c.point_ctx:
                        args = args + (xk_prev if c.halt_delta else None,) + (place_cs,) + ((t,) if c.point_ctx else ())
                    h, stop, went, xn = after(*args)
                    if sk is not None:
                        sk = torch.where(on[:, None, None], self._mhc_write(h, xk_new - xk_in, sk), sk)
                    if phk is not None:
                        phk = self._phist_push(phk, h, on[:, None], delta=(xk_new - xk_in) if c.loopback else None)
                _rec_append(h, stop, on, xk)
                more = more + on.sum()
                if count is not None:
                    count.index_put_((b, t), on.to(count.dtype), accumulate=True)
                on, xk = went, xn
                r += 1
                continue
            xk_prev = xk
            if c.step_gate:
                dx_k = xk_new - xk_prev
                xk_new = xk_prev + self._step_gate(self.norm(xk_prev), dx_k) * dx_k
            xk = xk_new if xak is None and sk is None and phk is None and not c.step_gate else torch.where(on[:, None], xk_new, xk_prev)
            h = self.norm(xk)
            if sk is not None:
                sk = torch.where(on[:, None, None], self._mhc_write(h, xk_new - xk_in, sk), sk)
            if phk is not None:
                phk = self._phist_push(phk, h, on[:, None], delta=(xk_new - xk_in) if c.loopback else None)
            stop = self._halt(h, xk, xk_prev)
            if dropped:  # pad stopped silent rows back to K so stacked `late` keeps shape (S, K, ...)
                pad_k = K - free
                h_full = torch.cat((h, h.new_zeros(pad_k, h.shape[-1])))
                stop_full = torch.cat((stop, stop.new_zeros(pad_k)))
                on_full = torch.cat((on, on.new_zeros(pad_k)))
                recs.append((h_full, stop_full, on_full) + ((torch.cat((xk, saved_silent)),) if forced and c.coda else ()))
            else:
                _rec_append(h, stop, on, xk)
            more = more + on.sum()
            if count is not None:
                count.index_put_((b, t), on.to(count.dtype), accumulate=True)
            if pick is not None:
                on, given_k, where_k = pick.beyond_step(self, r, b, t, h, stop, cut, on, table, place, keys, kn_full=kn_full, top=top)
                if c.feed and r < top - 1:
                    h_list = [] if said is not None else None
                    back = self.reread(h[None], table, on[None], given_k[None], h_list, feeds)[0]
                    if h_list is not None:
                        m_h = h_list[0].reshape(K_cur, -1)
                        heard.append(m_h if not compacted else m_h.new_full((K_orig, m_h.shape[-1]), -1).index_copy(0, alive, m_h))
                    if c.point:
                        got, where = self._aim_rows(h, place, keys, b, t, on, where_k, place_cs, kn_full=kn_full)
                        back = back + got
                        if aimed is not None:
                            shown.append(where if not compacted else where.new_full((K_orig, 2), -1).index_copy(0, alive, where))
                    xk = xk + back
            else:
                chain = (has(thoughts, r)[:, 0] != -1) if (forced and thoughts is not None) else torch.zeros(len(b), dtype=torch.bool, device=dev) if forced else None  # (dropped steps are -3: chain still runs as long)
                on = on & ((runs > r + 1) if runs is not None else chain if forced and (free is None or dropped) else self.onward(h, stop, cut, has(thoughts, r), r) if not forced else
                           torch.where(torch.arange(K, device=dev) < free, chain, self.onward(h, stop, cut, has(thoughts, r), r)
                                       | (False if shove is None else shove & (r < D + c.silent_on - 1))))
                if c.feed and r < top - 1:
                    given = has(thoughts, r)
                    h_list = [] if said is not None else None
                    back = self.reread(h[None], table, on[None], None if given is None else given[None], h_list, feeds)[0]
                    if h_list is not None:
                        m_h = h_list[0].reshape(K_cur, -1)
                        heard.append(m_h if not compacted else m_h.new_full((K_orig, m_h.shape[-1]), -1).index_copy(0, alive, m_h))
                    if c.point:
                        got, where = self._aim_rows(h, place, keys, b, t, on, has(points, r), place_cs, kn_full=kn_full, vis_k=vis_k)
                        if vis_k is not None:
                            vis_k.append(where.to(torch.int32))
                        back = back + got
                        if aimed is not None:
                            shown.append(where if not compacted else where.new_full((K_orig, 2), -1).index_copy(0, alive, where))
                    if selfed is not None:
                        j = selfed.nonzero()[:, 0]
                        if len(j):
                            got_s = self._own_rows(h[j], b[j], t[j], on[j], given[j], None if not c.point or points is None else has(points, r)[j], place, keys, feeds, pts_all=points, pass_r=r)
                            back = back.index_copy(0, j, got_s)
                    xk = xk + back
            if (not forced or free is not None) and not on.any():
                break
            r += 1
        if dropped:
            xk = torch.cat((xk, saved_silent))
            b, t = rows.unbind(1)
        elif compacted:
            done_parts.append((alive, xk))
            all_i = torch.cat([p[0] for p in done_parts])
            all_x = torch.cat([p[1] for p in done_parts])
            xk = xk.new_empty((K_orig, d)).index_copy(0, all_i, all_x)
            b, t = b_orig, t_orig
        for kept, mine in ((said, heard), (aimed, shown)):  # as the passes before give them: a tensor a pass, over every position
            if kept:
                kept += [kept[-1].new_full(kept[-1].shape, -1).index_put((b, t), m.reshape(K_orig, -1)) for m in mine]
        late_out = (b, t, *(torch.stack(part) for part in zip(*recs))) if recs else None
        return x.index_put((b, t), xk.to(x.dtype)), more, late_out

    def _rows_after(self, xk, on, given, aim, place, b, feeds, xk_prev=None, place_cs=None, t=None):
        """The end of a forced pass of tokens run by themselves (`beyond` in training), in tensors alone, so that it is
        compiled as one graph (`compile_conv`: `quick_after`, open sizes): the gate's logit, which tokens go on (those the data
        has a further step for) and what the next pass reads back of the data's thought and place, as `reread` and
        `_aim_rows` work it out from given ones. Run as written it was about 30 launches a pass, its backward twice that,
        for up to 16 passes of a first-stage task batch (build/es1/es2, 20 November). xk (K, d) the states after the pass;
        on (K,); given (K, slots), aim (K, 2) or None: the data's for this pass; feeds: `feeds()`, or None where nothing is
        read back after this pass. -> h, stop logits (K,), on after the pass, xk with what is read back added."""
        h = self.norm(xk)
        stop = self._halt(h, xk, xk_prev)
        on = on & (given[:, 0] != -1)
        if feeds is not None:
            has = (given >= 0) & on[:, None]
            back = self._feed_lookup(given, has, feeds, h.dtype)
            if aim is not None:
                at = aim.clamp(min=0)
                got = self._span_read(place, b, at[:, 0], at[:, 1], place_cs, t=t)
                back = back + (got * ((aim[:, 0] >= 0) & on)[:, None]).to(h.dtype)
            xk = xk + back
        return h, stop, on, xk

    quick_after = None  # set by `compile_conv()`: `_rows_after`, compiled (open sizes)
    quick_beyond_in = None  # set by `compile_conv()` with lanes > 1: `_beyond_in_mhc`, compiled
    quick_after_mhc = None  # set by `compile_conv()` with lanes > 1: `_rows_after_mhc`, compiled

    def _beyond_in_mhc(self, xk, on, xak, sk, phk=None, hm=None):
        """Fused `beyond()` pass-start for N325 mHC and/or Pass-AttnRes (anchor + active reads in one compiled graph)."""
        base = xk if xak is None else xk + xak
        hnk = self.norm(xk)
        if sk is not None:
            base = base + torch.where(on[:, None], self._mhc_read_2d(hnk, sk), 0).to(xk.dtype)
        if phk is not None:
            base = base + torch.where(on[:, None], self._ares_read_2d(hnk, phk, hm), 0).to(xk.dtype)
        return base

    def _rows_after_mhc(self, xk, xk_new, xk_in, on, sk, given, aim, place, b, feeds, place_cs=None, phk=None, t=None):
        """Fused `beyond()` pass-end for N325 mHC and/or Pass-AttnRes (active update + `_rows_after` + state write)."""
        xk_prev = xk
        if self.c.step_gate:
            dx_k = xk_new - xk_prev
            xk_new = xk_prev + self._step_gate(self.norm(xk_prev), dx_k) * dx_k
        xk = torch.where(on[:, None], xk_new, xk_prev)
        h, stop, went, xn = self._rows_after(xk, on, given, aim, place, b, feeds, xk_prev if self.c.halt_delta else None, place_cs, t=t)
        if sk is not None:
            sk = torch.where(on[:, None, None], self._mhc_write_2d(h, xk_new - xk_in, sk), sk)
        if phk is not None:
            phk = self._phist_push(phk, h, on[:, None], delta=(xk_new - xk_in) if self.c.loopback else None)
            return xk, h, stop, went, xn, sk, phk
        return xk, h, stop, went, xn, sk

    def think(self, x, lift, on, cis, v0=None, mid=None, bm=None, sg_msg=None, sg_mid=None, r_gt0=False, deep_mode=False, kv_l0=None):
        """A pass's loop blocks, and what the pass asks the memory. x (B, T, d); lift: the pass's own
        vector; on (B, T, 1): the tokens still running (stopped ones stay frozen).
        -> the states after the blocks, and `Overlay.query` of them. A function of its own so
        that it can be compiled alone (`compile_conv`): it is the same graph for every pass."""
        y = x + lift
        want_mid = self.c.loop_mid_kv and len(self.loop) > 1
        new_mid = [] if want_mid else None
        kv_mids = [] if want_mid else None
        mid_idx = self._mid_mlp_idx()
        for i, blk in enumerate(self.loop):
            sg_i = sg_mid if (i > 0 and sg_mid is not None) else sg_msg
            if r_gt0 and i == mid_idx:
                out = blk.mlp(y, sg_msg=sg_i, deep_mode=deep_mode)
            elif want_mid and ((i > 0 and i != mid_idx) or (i == 0 and self.c.loop0_frozen_kv)):
                kv_fr = kv_l0 if (r_gt0 and i == 0 and kv_l0 is not None) else None
                out, kvi = blk(y, cis, self.c.chunk, keep=True, v0=v0, bm=bm, sg_msg=sg_i, deep_mode=deep_mode, kv_frozen=kv_fr, on=(on if kv_fr is not None else None))
                kv_mids.append(kvi)
            else:
                out = blk(y, cis, self.c.chunk, v0=v0, bm=bm, sg_msg=sg_i, deep_mode=deep_mode)
            if want_mid and i < len(self.loop) - 1:
                y = torch.where(on, out, y if mid is None else mid[i])
                new_mid.append(y)
            else:
                y = torch.where(on, out, y)
        mq = self.mem.query_heads(y) if self.mem.read_h > 1 else self.mem.query(y)
        return (y, *mq) + ((new_mid, kv_mids) if want_mid else ())

    def _think_ckpt(self, bx, lift, on, cis, v0=None, mid=None, bm=None, sg_msg=None, sg_mid=None, r_gt0=False, deep_mode=False, kv_l0=None):
        """Compiled-safe activation-checkpointed `think` for dense `n_loop >= 3` passes."""
        has_v0 = v0 is not None
        has_sg = sg_msg is not None
        has_sgm = sg_mid is not None
        has_kvl0 = kv_l0 is not None
        has_mid = mid is not None
        def _inner(bx_, lx_, ox_, cx_, *extra):
            ew = {"bm": bm, "r_gt0": r_gt0, "deep_mode": deep_mode}
            p = 0
            if has_v0:
                ew["v0"] = extra[p]
                p += 1
            if has_sg:
                ew["sg_msg"] = extra[p]
                p += 1
            if has_sgm:
                ew["sg_mid"] = extra[p]
                p += 1
            if has_kvl0:
                ew["kv_l0"] = extra[p]
                p += 1
            if has_mid:
                ew["mid"] = list(extra[p:])
            return self.think(bx_, lx_, ox_, cx_, **ew)
        extra = (
            ((v0,) if has_v0 else ())
            + ((sg_msg,) if has_sg else ())
            + ((sg_mid,) if has_sgm else ())
            + ((kv_l0,) if has_kvl0 else ())
            + (tuple(mid) if has_mid else ())
        )
        return _grad_ckpt(_inner, bx, lift, on, cis, *extra, use_reentrant=False)

    def loop_blocks(self, y, on, cis, v0=None, mid=None, bm=None, sg_msg=None, sg_mid=None, r_gt0=False, deep_mode=False, kv_l0=None):
        """`think` loop body alone (no `x + lift`, no `mem.query`): used by `Config.mem_pre_loop`, where the Overlay
        read runs at the entrance of `loop[0]` and feeds `y = begin + lift + got` into `self.loop`."""
        want_mid = self.c.loop_mid_kv and len(self.loop) > 1
        new_mid = [] if want_mid else None
        kv_mids = [] if want_mid else None
        mid_idx = self._mid_mlp_idx()
        for i, blk in enumerate(self.loop):
            sg_i = sg_mid if (i > 0 and sg_mid is not None) else sg_msg
            if r_gt0 and i == mid_idx:
                out = blk.mlp(y, sg_msg=sg_i, deep_mode=deep_mode)
            elif want_mid and ((i > 0 and i != mid_idx) or (i == 0 and self.c.loop0_frozen_kv)):
                kv_fr = kv_l0 if (r_gt0 and i == 0 and kv_l0 is not None) else None
                out, kvi = blk(y, cis, self.c.chunk, keep=True, v0=v0, bm=bm, sg_msg=sg_i, deep_mode=deep_mode, kv_frozen=kv_fr, on=(on if kv_fr is not None else None))
                kv_mids.append(kvi)
            else:
                out = blk(y, cis, self.c.chunk, v0=v0, bm=bm, sg_msg=sg_i, deep_mode=deep_mode)
            if want_mid and i < len(self.loop) - 1:
                y = torch.where(on, out, y if mid is None else mid[i])
                new_mid.append(y)
            else:
                y = torch.where(on, out, y)
        return (y, new_mid, kv_mids) if want_mid else y

    def _loop_ckpt(self, y, on, cis, v0=None, mid=None, bm=None, sg_msg=None, sg_mid=None, r_gt0=False, deep_mode=False, kv_l0=None):
        """Compiled-safe activation-checkpointed `loop_blocks` for dense `n_loop >= 3` passes under `mem_pre_loop`.
        When `moe_loop` is enabled, checkpoints each MoE block individually (matching `_prelude` / `_coda_kv_ckpt`)
        so only one block's routed intermediates live during backward recompute."""
        if not torch.is_grad_enabled():
            return self.loop_blocks(y, on, cis, v0=v0, mid=mid, bm=bm, sg_msg=sg_msg, sg_mid=sg_mid, r_gt0=r_gt0, deep_mode=deep_mode, kv_l0=kv_l0)
        if self.c.moe_loop and self.c.moe_experts:
            want_mid = self.c.loop_mid_kv and len(self.loop) > 1
            new_mid = [] if want_mid else None
            kv_mids = [] if want_mid else None
            mid_idx = self._mid_mlp_idx()
            for i, blk in enumerate(self.loop):
                sg_i = sg_mid if (i > 0 and sg_mid is not None) else sg_msg
                mlp_only_i = bool(r_gt0 and i == mid_idx)
                keep_i = bool(want_mid and ((i > 0 and i != mid_idx) or (i == 0 and self.c.loop0_frozen_kv)))
                use_kvfr = bool(r_gt0 and i == 0 and kv_l0 is not None)
                has_v0 = (not mlp_only_i) and v0 is not None
                has_sg = sg_i is not None
                def _one(y_, c_, *ex, _b=blk, _k=keep_i, _hv=has_v0, _hs=has_sg, _mo=mlp_only_i, _hf=use_kvfr):
                    p = 0
                    v_ = ex[p] if _hv else None
                    if _hv: p += 1
                    s_ = ex[p] if _hs else None
                    if _hs: p += 1
                    kf_ = ex[p] if _hf else None
                    on_ = ex[p + 1] if _hf else None
                    if _mo:
                        return _b.mlp(y_, sg_msg=s_, deep_mode=deep_mode)
                    return _b(y_, c_, self.c.chunk, keep=_k, v0=v_, bm=bm, sg_msg=s_, deep_mode=deep_mode, kv_frozen=kf_, on=on_)
                ex_in = ((v0,) if has_v0 else ()) + ((sg_i,) if has_sg else ()) + ((kv_l0, on) if use_kvfr else ())
                res = _grad_ckpt(_one, y, cis, *ex_in, use_reentrant=False)
                if keep_i:
                    out, kvi = res
                    kv_mids.append(kvi)
                else:
                    out = res
                if want_mid and i < len(self.loop) - 1:
                    y = torch.where(on, out, y if mid is None else mid[i])
                    new_mid.append(y)
                else:
                    y = torch.where(on, out, y)
            return (y, new_mid, kv_mids) if want_mid else y
        has_v0 = v0 is not None
        has_sg = sg_msg is not None
        has_sgm = sg_mid is not None
        has_kvl0 = kv_l0 is not None
        has_mid = mid is not None
        def _inner(yx_, ox_, cx_, *extra):
            ew = {"bm": bm, "r_gt0": r_gt0, "deep_mode": deep_mode}
            p = 0
            if has_v0:
                ew["v0"] = extra[p]
                p += 1
            if has_sg:
                ew["sg_msg"] = extra[p]
                p += 1
            if has_sgm:
                ew["sg_mid"] = extra[p]
                p += 1
            if has_kvl0:
                ew["kv_l0"] = extra[p]
                p += 1
            if has_mid:
                ew["mid"] = list(extra[p:])
            return self.loop_blocks(yx_, ox_, cx_, **ew)
        extra = (
            ((v0,) if has_v0 else ())
            + ((sg_msg,) if has_sg else ())
            + ((sg_mid,) if has_sgm else ())
            + ((kv_l0,) if has_kvl0 else ())
            + (tuple(mid) if has_mid else ())
        )
        return _grad_ckpt(_inner, y, on, cis, *extra, use_reentrant=False)

    def _dense_pass_pre_loop_ckpt(self, x, xa, dl, dp, mid, lift, on, cis, seen, shared, sets, load_at, v0, hm, stop, loop_fn, n, C, dev, bm_doc=None, doc_c=None, doc_end=None, sg_mid=None, deep_mode=False, kv_l0=None):
        """Activation-checkpointed full dense pass `r >= 1` for `mem_pre_loop=True, near=None, n_loop >= 3`.
        Only hit on high-active (>50%) burst passes (fresh-init steps ~1..50); checkpoints mHC/phist/mem/loop/step_gate
        as one segment so burst VRAM drops from ~16 GB to ~8 GB with 0% steady-state overhead."""
        c = self.c
        B, T = x.shape[0], x.shape[1]
        has_xa = xa is not None
        has_dl = dl is not None
        has_dp = dp is not None
        n_mid = 0 if mid is None else len(mid)
        has_v0 = v0 is not None
        has_sgm = sg_mid is not None
        has_kvl0 = kv_l0 is not None
        gd = None if (not c.step_gate or self._u1_gdrop is None) else self._u1_gdrop[..., None]
        has_gd = gd is not None
        has_shared = shared is not None
        if sets is None:
            sets_kind = None
        elif isinstance(sets, Loaded):
            sets_kind = "loaded_sh" if sets.shared is not None else "loaded"
        else:
            sets_kind = "dense"
        want_counts = bool(c.mem_gate and self._reads is not None)
        want_mid_out = bool(c.loop_mid_kv and len(self.loop) > 1)
        want_sgm_out = bool(c.loop_split_gates and want_mid_out)
        if bm_doc is not None:
            bm_l = bm_doc
            if c.moe_loop and c.moe_experts:
                loop_fn_use = self._loop_ckpt
            else:
                loop_fn_use = self.quick_loop_doc if (self.quick_loop_doc is not None and loop_fn is not self.loop_blocks) else self.loop_blocks
        else:
            if c.moe_loop and c.moe_experts:
                bm_l = None
                loop_fn_use = self._loop_ckpt
            else:
                bm_l = block_mask_2chunk(T, C, dev) if (loop_fn is self.quick_loop or loop_fn is self.quick_loop_sets) else None
                loop_fn_use = loop_fn
        fold = lambda t_: t_.unflatten(1, (n, C))

        def _inner(x_, lift_, on_, cis_, stop_, *extra):
            p = 0
            xa_ = extra[p] if has_xa else None
            if has_xa: p += 1
            dl_ = extra[p] if has_dl else None
            if has_dl: p += 1
            dp_ = extra[p] if has_dp else None
            if has_dp: p += 1
            mid_ = list(extra[p:p + n_mid]) if n_mid else None
            p += n_mid
            v0_ = extra[p] if has_v0 else None
            if has_v0: p += 1
            sgm_ = extra[p] if has_sgm else None
            if has_sgm: p += 1
            kvl0_ = extra[p] if has_kvl0 else None
            if has_kvl0: p += 1
            gd_ = extra[p] if has_gd else None
            if has_gd: p += 1
            seen_arg_ = extra[p]
            p += 1
            sets_arg_ = extra[p] if sets_kind is not None else None

            x_prev = x_
            begin = x_ if xa_ is None else x_ + xa_
            hn_in = self.norm(x_) if (dl_ is not None or dp_ is not None or c.step_gate or c.loop_split_gates) else None
            if dl_ is not None:
                begin = begin + torch.where(on_, self._mhc_read_2d(hn_in.reshape(-1, hn_in.shape[-1]), dl_.reshape(-1, dl_.shape[-2], dl_.shape[-1])).view_as(hn_in), 0)
            if dp_ is not None:
                begin = begin + torch.where(on_, self._ares_read_2d(hn_in.reshape(-1, hn_in.shape[-1]), dp_.reshape(-1, dp_.shape[-2], dp_.shape[-1]), hm).view_as(hn_in), 0)
            sg_msg = self._sg_msg(hn_in, begin, x_, lift_, on_) if c.loop_split_gates else None
            sgm_next = (sg_msg if sgm_ is None else torch.where(on_, sg_msg, sgm_)) if want_sgm_out else None
            y_in = begin + lift_
            h_m, q, z = self.mem.query_heads(y_in) if self.mem.read_h > 1 else self.mem.query(y_in)
            z = self.mem.each(z, fold)
            sh_use = (seen_arg_, shared[1]) if has_shared else None
            seen_use = seen if has_shared else seen_arg_
            if sets_kind == "loaded_sh":
                sets_use = sets.with_shared((sets_arg_, sets.shared[1]))
            elif sets_kind == "loaded":
                sets_use = sets.with_compact(sets_arg_)
            else:
                sets_use = sets_arg_
            if self.mem.read_h > 1:
                if self._skip_zero_seen and n == 1 and sets_use is not None:
                    parts = []
                else:
                    parts = [self.mem.recall_heads(z, seen_use, sh_use, skip_first=self._skip_zero_seen)]
                if sets_use is not None:
                    if isinstance(sets_use, Loaded):
                        parts.append(sets_use.loaded_heads(self.mem, z, n))
                    else:
                        parts.append(torch.stack([self._loaded(self.mem.each(z, lambda t_: t_[..., hi, :]), sets_use, load_at, n) for hi in range(self.mem.read_h)], -2))
                got = self.mem.out_heads(fold(q), parts)
            else:
                parts = [self.mem.recall(z, seen_use, sh_use)]
                if sets_use is not None:
                    parts.append(sets_use.loaded(self.mem, z, n) if isinstance(sets_use, Loaded) else self._loaded(z, sets_use, load_at, n))
                got = self.mem.out(fold(q), parts)
            if doc_c is not None and n > 1:
                got = torch.cat((got[:, :1], got[:, 1:] * (doc_c[:, 1:] == doc_end[:, :-1, None])[..., None].to(got.dtype)), dim=1)
            counts = None
            if c.mem_gate:
                g_r, counts = self._read_gate_parts(y_in, on_, h=h_m, force_counts=want_counts)
                got = got * g_r.unflatten(1, (n, C))
            y_mem = y_in + torch.where(on_, got.flatten(1, 2), 0).to(y_in.dtype)
            lkw = {} if v0_ is None else {"v0": v0_}
            if mid_ is not None:
                lkw["mid"] = mid_
            if bm_l is not None:
                lkw["bm"] = bm_l
            if sg_msg is not None:
                lkw["sg_msg"] = sg_msg
                if sgm_next is not None and sgm_next is not sg_msg:
                    lkw["sg_mid"] = sgm_next
            if c.loop_mid_mlp_only and len(self.loop) >= 3:
                lkw["r_gt0"] = True
            if kvl0_ is not None:
                lkw["r_gt0"] = True
                lkw["kv_l0"] = kvl0_
            if deep_mode:
                lkw["deep_mode"] = True
            out_l = loop_fn_use(y_mem, on_, cis_, **lkw)
            if want_mid_out:
                x_new, new_mid, new_kv_mid = out_l
            else:
                x_new, new_mid, new_kv_mid = out_l, None, None
            if c.step_gate:
                dx = x_new - x_
                x_new = x_ + self._step_gate(hn_in, dx, gd_) * dx
            x_out = torch.where(on_, x_new, x_)
            h_out = self.norm(x_out)
            stop_new = self._halt(h_out, x_out, x_prev)
            stop_out = torch.where(on_[..., 0], stop_new, stop_) if c.halt_delta else stop_new
            res = [x_out, h_out, stop_out]
            if want_counts:
                res.append(counts)
            if dl_ is not None:
                _s_m = dl_.shape[-2]
                _d_m = h_out.shape[-1]
                _w_m = self._mhc_write_2d(h_out.reshape(-1, _d_m), (x_new - begin).reshape(-1, _d_m), dl_.reshape(-1, _s_m, _d_m)).view_as(dl_)
                res.append(torch.where(on_[..., None], _w_m, dl_))
            if dp_ is not None:
                res.append(self._phist_push(dp_, h_out, on_, delta=(x_new - begin) if c.loopback else None))
            if want_mid_out:
                res.extend(new_mid)
                res.extend(new_kv_mid)
            if want_sgm_out:
                res.append(sgm_next)
            return tuple(res)

        extra = (
            ((xa,) if has_xa else ())
            + ((dl,) if has_dl else ())
            + ((dp,) if has_dp else ())
            + (tuple(mid) if n_mid else ())
            + ((v0,) if has_v0 else ())
            + ((sg_mid,) if has_sgm else ())
            + ((kv_l0,) if has_kvl0 else ())
            + ((gd,) if has_gd else ())
            + ((shared[0],) if has_shared else (seen,))
            + (() if sets_kind is None else ((sets.shared[0],) if sets_kind == "loaded_sh" else ((sets.compact,) if sets_kind == "loaded" else (sets,))))
        )
        out = _grad_ckpt(_inner, x, lift, on, cis, stop, *extra, use_reentrant=False)
        x_out, h_out, stop_out = out[0], out[1], out[2]
        idx = 3
        if want_counts:
            self._reads.append(out[idx])
            idx += 1
        dl_out = out[idx] if has_dl else None
        if has_dl:
            idx += 1
        dp_out = out[idx] if has_dp else None
        if has_dp:
            idx += 1
        if want_mid_out:
            k_m = len(self.loop) - 1
            k_kv = k_m + (1 if c.loop0_frozen_kv else 0) - (1 if self._mid_mlp_idx() >= 0 else 0)
            mid_out = list(out[idx:idx + k_m])
            kv_mid_out = list(out[idx + k_m:idx + k_m + k_kv])
            idx += k_m + k_kv
        else:
            mid_out, kv_mid_out = mid, None
        sgm_out = out[idx] if want_sgm_out else sg_mid
        return x_out, h_out, stop_out, dl_out, dp_out, mid_out, kv_mid_out, sgm_out

    conv = None   # set by `compile_conv(whole=True)`: the conversation pass, compiled
    quick_sets = None  # set by `compile_conv(graphs=True)`: `think` compiled without CUDA graphs, for the shapes that change
    quick = None  # set by `compile_conv()`: `think`, compiled
    quick_think_ckpt = None  # set by `compile_conv()` when `n_loop >= 3`: compiled checkpointed `think`
    quick_loop = None       # set by `compile_conv()` when `mem_pre_loop`: compiled `loop_blocks`
    quick_loop_sets = None  # ... without CUDA graphs, for shapes that change
    quick_loop_ckpt = None  # ... compiled checkpointed `loop_blocks` when `n_loop >= 3`

    _compile_sig = None

    def is_compiled(self, sig=None):
        """True if `compile_conv` has already installed wrappers (and matches `sig` when given), covering `quick_loop` under `mem_pre_loop`."""
        installed = (self.conv is not None) or (self.quick_loop is not None if self.c.mem_pre_loop else self.quick is not None)
        if not installed:
            return False
        return True if sig is None else (self._compile_sig == sig)

    def compile_conv(self, workers=1, whole=False, rows=False, dynamic=None, prelude=False, graphs=False, coda=False, doc_mask=False):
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
        import os
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", str(workers))
        import torch._inductor.config as inductor
        inductor.compile_threads = workers
        if hasattr(inductor, "combo_kernels"):
            inductor.combo_kernels = True
            if hasattr(inductor, "benchmark_combo_kernel"):
                inductor.benchmark_combo_kernel = False
        if "TORCHINDUCTOR_AUTOGRAD_CACHE_ALLOW_CUSTOM_AUTOGRAD" not in os.environ:
            try:
                import torch._functorch.config as _fc
                if hasattr(_fc, "autograd_cache_allow_custom_autograd_functions"):
                    _fc.autograd_cache_allow_custom_autograd_functions = True
            except ImportError:
                pass
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 32)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        try:
            import torch.fx.experimental._config as _fxc
            if hasattr(_fxc, "use_duck_shape"):
                _fxc.use_duck_shape = False
        except ImportError:
            pass
        kernels()  # (slm/overlap_kernel.py, the read inside a chunk's Triton kernels, imported before anything is traced)
        from .memory import _lex_kernels, _topk_kernels, _write_kernels
        _topk_kernels()
        _lex_kernels()
        _write_kernels()
        _span_kernels()
        _mhc_kernels()
        _aim_kernels()
        _thin_sdpa_kernels()
        _rows_sdpa_kernels()
        _mlp_kernels()
        _moe_kernels()
        _kv_pack_kernels()
        _block_ar_kernels()
        SOFT["fn"] = torch.compile(_soft, dynamic=True)  # one graph for any number of rows
        SOFT["ce"] = torch.compile(_ce, dynamic=True)  # (the losses alone, where no gradient is wanted)
        POINT_CE["fn"] = torch.compile(_point_ce_smooth, fullgraph=True)
        dyn = True if dynamic is None else dynamic
        if whole:
            assert not self.c.coda, "the whole pass compiled has not been tried with a coda"
            self.conv = torch.compile(self.forward, fullgraph=True)
        else:  # dynamic: True compiles one graph with open sizes from the start (avoids static write_sets B=22->2->24 recompiles)
            if self.c.mem_pre_loop:
                self.quick_loop = torch.compile(self.loop_blocks, fullgraph=True, dynamic=dyn, **({"mode": "reduce-overhead"} if graphs else {}))
                if self.c.n_loop >= 3:
                    self.quick_loop_ckpt = torch.compile(self._loop_ckpt, fullgraph=True, dynamic=dyn)
                self.quick_loop_sets = torch.compile(self.loop_blocks, fullgraph=True, dynamic=dyn) if graphs else None
            else:
                self.quick = torch.compile(self.think, fullgraph=True, dynamic=dyn, **({"mode": "reduce-overhead"} if graphs else {}))
                if self.c.n_loop >= 3:
                    self.quick_think_ckpt = torch.compile(self._think_ckpt, fullgraph=True, dynamic=dyn)
                self.quick_sets = torch.compile(self.think, fullgraph=True, dynamic=dyn) if graphs else None  # (`graphs`: the same, without graphs)
            self.quick_thin = torch.compile(self.thin_pass, dynamic=True)  # (compiled at its first call: `thin_fed`; open sizes, for the running tokens)
            self.quick_thin_read = torch.compile(self._thin_read, fullgraph=True, dynamic=True)  # ... the read after it, with a read inside a chunk between (`_thin_go`)
            self.quick_thin_step = torch.compile(self._thin_step, fullgraph=True, dynamic=True)  # ... and the two as one graph, without one (the first stage)
            self.quick_thin_near = torch.compile(self._thin_step_near, fullgraph=True, dynamic=True)  # ... and with one, where nothing in it waits (`thin_near_step`)
            if self.c.n_loop >= 3:
                self.quick_thin_step_ckpt = torch.compile(self._thin_step_ckpt, fullgraph=True, dynamic=True)
                self.quick_thin_near_ckpt = torch.compile(self._thin_step_near_ckpt, fullgraph=True, dynamic=True)
            # pass 0's chunk writes (build/es1/es2), open sizes from the start: one graph for every batch and number of chunks, one
            # for a batch of one (until 20 November it took the first shape, and with `plan`'s strides and the zero overlay it
            # reached PyTorch's limit of 8 graphs in the first steps and ran as written: a review's part 1, item 1)
            self.quick_write = torch.compile(self.mem.write_gathered, dynamic=True)
            self.quick_write_first = torch.compile(self.mem.write_first_gathered, dynamic=True)
            if self.c.n_loop >= 3 and self.c.expand:
                self.quick_sheet_enc = torch.compile(self._sheet_encode, fullgraph=True, dynamic=True)
                self.quick_sheet_enc_ng = torch.compile(self._sheet_encode_ng, fullgraph=True, dynamic=True)
                self.quick_sheet_enc_bwd = torch.compile(self._sheet_encode_bwd, fullgraph=True, dynamic=True)
                self.quick_write_ng = torch.compile(self.mem.write_gathered_ng, dynamic=True)
                self.quick_write_first_ng = torch.compile(self.mem.write_first_gathered_ng, dynamic=True)
            self.quick_plan = torch.compile(self.mem._plan_core, dynamic=True)
            self.quick_inside = torch.compile(self.mem._inside_tail, dynamic=True)
            self.quick_after = torch.compile(self._rows_after, dynamic=True)  # the end of each of `beyond`'s forced passes (build/es1/es2)
            self.quick_fed = torch.compile(self.fed_into, dynamic=True)  # what each pass reads back at the data's rows (build/es1/es2)
            self.quick_fed_k = torch.compile(self._fed_into_k, dynamic=True)
            if self.c.point:
                self.quick_aim_post = torch.compile(self._aim_post, fullgraph=True)
            if self.c.lanes > 1 or self.c.pass_attn or self.c.infiloop:  # N325 mHC / Pass-AttnRes / MHAR / Loopback / InfiLoop
                if self.c.lanes > 1:
                    self.quick_mhc_read = torch.compile(self._mhc_read_2d, fullgraph=True, dynamic=True)
                    self.quick_mhc_first = torch.compile(self._mhc_first_2d, fullgraph=True, dynamic=True)
                    self.quick_mhc_write = torch.compile(self._mhc_write_2d, fullgraph=True, dynamic=True)
                if self.c.pass_attn or self.c.infiloop:
                    self.quick_ares_read = torch.compile(self._ares_read_2d, fullgraph=True, dynamic=True)
                self.quick_thin_mhc = torch.compile(self._thin_step_mhc, fullgraph=True, dynamic=True)
                self.quick_thin_mhc_compact = torch.compile(self._thin_step_mhc_compact, fullgraph=True, dynamic=True)
                self.quick_thin_near_mhc = torch.compile(self._thin_step_near_mhc, fullgraph=True, dynamic=True)
                if self.c.n_loop >= 3:
                    self.quick_thin_mhc_ckpt = torch.compile(self._thin_step_mhc_ckpt, fullgraph=True, dynamic=True)
                    self.quick_thin_mhc_compact_ckpt = torch.compile(self._thin_step_mhc_compact_ckpt, fullgraph=True, dynamic=True)
                    self.quick_thin_near_mhc_ckpt = torch.compile(self._thin_step_near_mhc_ckpt, fullgraph=True, dynamic=True)
                self.quick_beyond_in = torch.compile(self._beyond_in_mhc, fullgraph=True, dynamic=True)
                self.quick_after_mhc = torch.compile(self._rows_after_mhc, dynamic=True)
            if self.c.explore_ent:  # U1-H: compiled pass-0 uncertainty chunk (entropy H(p0) or runner-up p_(2))
                self.quick_ent = torch.compile(self._p2_chunk if self.c.explore_mode == "p2" else self._ent_chunk, fullgraph=True, dynamic=True)
            if self.c.halt_delta:  # fuse ~10 eager fp32 halt_delta ops on pass 0 & calm _quiet_halt (flat 2D -> FXGraphCache-safe)
                self.quick_pass0_halt = torch.compile(self._pass0_halt_2d, fullgraph=True, dynamic=True)
                self.quick_halt_only = torch.compile(self._halt_2d, fullgraph=True, dynamic=True)
            if self.c.lex_ent:  # v14: batched prep + per-chunk fused fold/read (`_Lay` gives contiguous 0-offset slices -> 0 Dynamo recompiles)
                self.quick_lex_prep = torch.compile(self.lex_ent._prep_batch, dynamic=True)
                self.quick_lex_step = torch.compile(self.lex_ent._fold_and_read, dynamic=True)
            if self.mem.retro_d:
                self.quick_retro = torch.compile(self.mem.retro_record, fullgraph=True, dynamic=True)
            if self.c.spell_dim:
                self.spell.quick_body = torch.compile(self.spell._features_body_full, fullgraph=True, dynamic=False)
            if self.c.d_out:
                self.quick_project_out = torch.compile(self._project_out_act, fullgraph=True, dynamic=True)
        if prelude and not whole:  # the blocks before the loop, in training (train.py's default from 20 November: --no-compile-prelude)
            self.quick_pre = torch.compile(self._prelude, fullgraph=True, dynamic=dyn)
        if rows and not whole:  # a pass of the tokens run by themselves in training (`beyond`, `_rows_tail`, `_rows_pass`)
            self.quick_rows = torch.compile(self._rows_step, dynamic=True)
            self.quick_rows_full = torch.compile(self._rows_step_full, fullgraph=True, dynamic=True)
            self.quick_rows_tail = torch.compile(self._rows_step_tail, fullgraph=True, dynamic=True)
            self.quick_win_kv0_batch = torch.compile(self._win_kv0_batch, fullgraph=True, dynamic=True)
            self.beyond_cg = True
            self._beyond_cg_pool = None
            self._beyond_pre_cg_pool = None
        if coda and self.c.coda and not whole:  # the blocks after the loop, in training (`slm.objectives`): over the held states with their keys|values
            self.quick_coda_kv = torch.compile(self._coda_kv, fullgraph=True, dynamic=dyn)
            self.quick_coda_prefix_kv = torch.compile(self._coda_prefix_kv, fullgraph=True, dynamic=dyn)
            self.quick_coda_sparse_last = torch.compile(self._coda_sparse_last, fullgraph=True, dynamic=True)
            if len(self.coda) >= 2:
                self.quick_coda_kv_ckpt = torch.compile(self._coda_kv_ckpt, fullgraph=True, dynamic=dyn)
                self.quick_coda_prefix_kv_ckpt = torch.compile(self._coda_prefix_kv_ckpt, fullgraph=True, dynamic=dyn)
            self.quick_coda_rows = torch.compile(self._coda_rows_run, fullgraph=True)  # (`_coda_rows` marks the sizes that vary)
            self.quick_coda_rows_eval = torch.compile(self._coda_rows_run_eval, fullgraph=True)  # dedicated no_grad graph (distinct fn: no grad_mode collision)
            self.quick_coda_packed = torch.compile(self._coda_rows_packed, fullgraph=True, dynamic=True)
            self.quick_coda_packed_ckpt = torch.compile(self._coda_rows_packed_ckpt, fullgraph=True, dynamic=True)
            self.quick_coda_packed_eval = torch.compile(self._coda_rows_packed_eval, fullgraph=True, dynamic=True)
            if self.c.explore_ent:  # dedicated no_grad coda for `_ent_hard` so `quick_coda_kv` never recompiles on grad_mode
                self.quick_coda_eval = torch.compile(self._coda, fullgraph=True, dynamic=dyn)
        if doc_mask and not whole:
            if prelude:
                self.quick_pre_doc = torch.compile(self._prelude_doc, fullgraph=True, dynamic=dyn)
            if self.c.mem_pre_loop:
                self.quick_loop_doc = torch.compile(self._loop_blocks_doc, fullgraph=True, dynamic=dyn)
                if self.c.n_loop >= 3:
                    self.quick_loop_ckpt_doc = torch.compile(self._loop_ckpt_doc, fullgraph=True, dynamic=dyn)
            else:
                self.quick_think_doc = torch.compile(self._think_doc, fullgraph=True, dynamic=dyn)
                if self.c.n_loop >= 3:
                    self.quick_think_ckpt_doc = torch.compile(self._think_ckpt_doc, fullgraph=True, dynamic=dyn)
            if coda and self.c.coda:
                self.quick_coda_kv_doc = torch.compile(self._coda_kv_doc, fullgraph=True, dynamic=dyn)
                if len(self.coda) >= 2:
                    self.quick_coda_kv_ckpt_doc = torch.compile(self._coda_kv_ckpt_doc, fullgraph=True, dynamic=dyn)
                if self.c.explore_ent:
                    self.quick_coda_eval_doc = torch.compile(self._coda_doc, fullgraph=True, dynamic=dyn)
        self._compile_sig = (whole, rows, dynamic, prelude, graphs, coda, doc_mask)

    # Distinct thin wrappers for `quick_*_doc` so TorchDynamo (which keys caches by Python `__code__`)
    # never pools 8-tuple static `bm` graphs and 9-tuple `bm_doc` graphs into the same guard bucket.
    def _prelude_doc(self, x, cis, bm=None):
        return self._prelude(x, cis, bm=bm)

    def _loop_blocks_doc(self, *args, **kwargs):
        return self.loop_blocks(*args, **kwargs)

    def _loop_ckpt_doc(self, *args, **kwargs):
        return self._loop_ckpt(*args, **kwargs)

    def _think_doc(self, *args, **kwargs):
        return self.think(*args, **kwargs)

    def _think_ckpt_doc(self, *args, **kwargs):
        return self._think_ckpt(*args, **kwargs)

    def _coda_kv_doc(self, x, cis, bm=None):
        return self._coda_kv(x, cis, bm=bm)

    def _coda_kv_ckpt_doc(self, x, cis, bm=None):
        return self._coda_kv_ckpt(x, cis, bm=bm)

    def _coda_doc(self, x, cis, bm=None):
        return self._coda(x, cis, bm=bm)

    def compile_rlvr(self, workers=1):
        """Lightweight fast-startup leaf compilation for RLVR (~10-12s cold, ~1-2s warm, 0 flex_attention/ckpt stalls).

        Compiles ONLY the small pure-elementwise hot leaves (QK-norm+RoPE, mHC read/write, Pass-AttnRes read,
        step_gate, halt_delta, and chunked CE `SOFT`) while leaving whole-block `flex_attention` and `_rows_step_tail`
        in eager+Triton mode so RLVR never spends minutes in `ptxas` or recompiles across variable rollout lengths."""
        import os
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", str(workers))
        import torch._inductor.config as inductor
        inductor.compile_threads = workers
        if hasattr(inductor, "combo_kernels"):
            inductor.combo_kernels = True
            if hasattr(inductor, "benchmark_combo_kernel"):
                inductor.benchmark_combo_kernel = False
        if "TORCHINDUCTOR_AUTOGRAD_CACHE_ALLOW_CUSTOM_AUTOGRAD" not in os.environ:
            try:
                import torch._functorch.config as _fc
                if hasattr(_fc, "autograd_cache_allow_custom_autograd_functions"):
                    _fc.autograd_cache_allow_custom_autograd_functions = True
            except ImportError:
                pass
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 32)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        try:
            import torch.fx.experimental._config as _fxc
            if hasattr(_fxc, "use_duck_shape"):
                _fxc.use_duck_shape = False
        except ImportError:
            pass
        kernels()
        from .memory import _lex_kernels, _topk_kernels, _write_kernels
        _topk_kernels()
        _lex_kernels()
        _write_kernels()
        _span_kernels()
        _mhc_kernels()
        _aim_kernels()
        _thin_sdpa_kernels()
        _rows_sdpa_kernels()
        _mlp_kernels()
        _moe_kernels()
        _kv_pack_kernels()
        _block_ar_kernels()
        SOFT["fn"] = torch.compile(_soft, dynamic=True)
        SOFT["ce"] = torch.compile(_ce, dynamic=True)
        if self.c.lanes > 1:
            self.quick_mhc_read = torch.compile(self._mhc_read_2d, fullgraph=True, dynamic=True)
            self.quick_mhc_first = torch.compile(self._mhc_first_2d, fullgraph=True, dynamic=True)
            self.quick_mhc_write = torch.compile(self._mhc_write_2d, fullgraph=True, dynamic=True)
        if self.c.pass_attn or self.c.infiloop:
            self.quick_ares_read = torch.compile(self._ares_read_2d, fullgraph=True, dynamic=True)
        if self.c.halt_delta:
            self.quick_pass0_halt = torch.compile(self._pass0_halt_2d, fullgraph=True, dynamic=True)
            self.quick_halt_only = torch.compile(self._halt_2d, fullgraph=True, dynamic=True)
        if self.c.step_gate:
            self.quick_step_gate = torch.compile(self._step_gate_2d, fullgraph=True, dynamic=True)
        from .layers import enable_fast_qk_rope
        enable_fast_qk_rope()
        for grp in (self.pre, self.loop, self.coda if self.c.coda else ()):
            for blk in grp:
                if blk.qk:
                    blk._fast_qk_rope = True
        self._compile_sig = ("rlvr",)

    def loss(self, idx, weight, think, sheets=None, load_at=None, p_seq=0.5, p_think=0.25, delta=0.1, halt_weight=0.5, write_cost=0.0,
             thoughts=None, p_chain=0.0, says_weight=0.5, slot_weight=1.0, block=None, sheets_used=None, regret=0.0, rest=False, loads=None,
             points=None, point_rows=None, point_weight=1.0, calm=None, far=None, calm_cost=0.0, fed_rows=None, read_cost=0.0,
             step_drop=0.0, whole_drop=0.0, self_feed=0.0, task_ls=0.0, point_ls=0.0, aim_drop=0.0,
             point_pos_drop=0.0, point_rope_drop=0.0, task_zloss=0.0, no_says=None, doc_id=None,
             retro_write_cost=0.0, retro_write_target=0.08, aux_sample=1.0, sparse_coda=False):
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
        self._x_pre = self._xs_halt = self._bm_doc = None
        self._aim_drop = float(aim_drop)
        self._point_pos_drop = float(point_pos_drop)
        self._point_rope_drop = float(point_rope_drop)
        prev_cast_cache = _CAST_CACHE[0]
        _CAST_CACHE[0] = {}
        try:
            loss, stats = self._loss(idx, weight, think, sheets, load_at, p_seq, p_think, delta, halt_weight, write_cost, thoughts, p_chain, says_weight, slot_weight, block,
                                     sheets_used, regret, rest, loads, points, point_rows, point_weight, calm, far, calm_cost, fed_rows, step_drop, whole_drop, self_feed,
                                     task_ls=task_ls, point_ls=point_ls, task_zloss=task_zloss, no_says=no_says, doc_id=doc_id,
                                     retro_write_cost=retro_write_cost, retro_write_target=retro_write_target,
                                     aux_sample=aux_sample, sparse_coda=sparse_coda)
            if self._reads:  # (E2) `read_cost` times the mean read probability of the running tokens at the passes after the first
                p, opened, n = torch.stack(self._reads).sum(0)
                loss = loss + read_cost * p / n.clamp(min=1)
                stats["reads"] = (opened / n.clamp(min=1)).detach()  # the share of those that read
            return loss, stats
        finally:
            _CAST_CACHE[0] = prev_cast_cache
            self._held = self._reads = self._x_pre = self._xs_halt = self._bm_doc = self._u1_rand = self._u1_score = self._u1_gdrop = None
            self._aim_drop = self._point_pos_drop = self._point_rope_drop = 0.0

    def _loss(self, idx, weight, think, sheets, load_at, p_seq, p_think, delta, halt_weight, write_cost, thoughts, p_chain, says_weight, slot_weight, block,
              sheets_used, regret, rest, loads, points, point_rows, point_weight, calm, far, calm_cost, fed_rows, step_drop=0.0, whole_drop=0.0, self_feed=0.0,
              task_ls=0.0, point_ls=0.0, task_zloss=0.0, no_says=None, doc_id=None, retro_write_cost=0.0, retro_write_target=0.08,
              aux_sample=1.0, sparse_coda=False):
        # The model's part of `loss`: the batch's targets and the tokens that explore (`targets`), the memory sets, the pass over the
        # conversations, then the objective (`objective`), with the pass's result by name (`Passes`): slm/objectives.py
        dev, c = idx.device, self.c
        once = fed_next(idx) if c.fed_once else None  # positions whose next token is given: pass 0 alone, never explored (`Config.fed_once`)
        explore, at, given, aim, far = targets(c, idx, think, thoughts, points, p_seq, p_think, p_chain, calm, once, far)
        nf = 0 if far is None else len(far)
        if c.silent_on and c.top > c.max_loops and far is None:
            far = torch.zeros((0, 2), dtype=torch.long, device=dev)
        heard, aimh, drop, selfed = given, aim, None, None
        if (step_drop or whole_drop) and at is not None:
            item = given[:, :, 0] >= 0
            short = item.sum(1) < c.max_loops  # scope drops to chains inside max_loops (L <= 7): keep 8-24 hop `far` chains intact (N335)
            drop = torch.zeros_like(item)
            if step_drop:
                inter = item & torch.cat((item[:, 1:], torch.zeros_like(item[:, :1])), 1) & short[:, None]
                drop = drop | (inter & (torch.rand(item.shape, device=dev) < step_drop))
            if whole_drop and item.shape[1] >= 2:
                wd = item[:, 1] & short & (torch.rand(idx.shape, device=dev) < whole_drop)
                drop = drop | (item & wd[:, None])
            heard = torch.where(drop[:, :, None], -3, given)
            aimh = None if aim is None else torch.where(drop[:, :, None], -1, aim)
        if self_feed and at is not None:
            assert not self.conv, "self-feeding reads back at the data's rows: not with the whole pass compiled"
            selfed = (given[:, 0, 0] >= 0) & (torch.rand(idx.shape, device=dev) < self_feed)
            if fed_rows is None:
                fed_rows = ((given >= 0).any(2) | (aim[:, :, 0] >= 0 if aim is not None else False)).nonzero()
        pushed = None
        if c.silent_on and c.silent_explore and c.top > c.max_loops and not rest:
            pushed = explore & think & (torch.rand(idx.shape, device=dev) < c.silent_explore)
        self.silent_seen = None
        self.u1_seen = self._u1_rand = self._u1_score = self._u1_gdrop = None
        ent_hard = None
        if (c.explore_ent or c.explore_rand) and rest and not self.conv:
            nxt = F.pad(idx[:, 1:], (0, 1), value=PAD)
            valid = think & (F.pad(weight[:, 1:], (0, 1)) > 0) & (nxt != PAD)
            if once is not None:
                valid = valid & ~once
            ent_hard = (c.explore_ent, c.explore_rand, valid)
        self._sync_moe_casts(dev)
        spent = []
        sets = None if sheets is None else compact_sets(self, sheets, load_at, spent, sheets_used, loads)  # `loads`: `slm.data.loads`, like `sheets_used`
        mine = []  # the pass's own writes, in a list of their own: a compiled pass is compiled again for every length of list it is handed
        retro_mine = [] if (retro_write_cost > 0.0 and self.mem.retro_d) else None
        fed, bare = None, False  # the rows each pass reads back (the CPU has them), and whether the batch has none at all
        if fed_rows is not None and not self.conv:
            order = fed_rows[torch.argsort(fed_rows[:, 1], stable=True)]  # by pass, each pass's rows in the batch's order
            fed = list(order[:, ::2].to(dev, non_blocking=True).split(torch.bincount(order[:, 1], minlength=1).tolist()))
            bare = not len(fed_rows)
        keyed = not (c.point and point_rows is not None and not len(point_rows))  # some place is scored: the keys for being pointed at are made
        cis = rope(0, idx.shape[1], c.hd, dev)
        self._bm_doc = varlen_mask_2chunk_doc(doc_id, c.chunk) if doc_id is not None else None
        self._burst_p0 = bool((not rest and p_seq > 0.6) or (rest and self._story_dense_cool > 0))
        try:
            run = Passes.read((self.conv if self.conv and far is None else self)(idx, explore=explore, deep=True, sets=sets, load_at=load_at, spent=mine, thoughts=heard,
                                                             cis=cis, points=aimh, **({"rest": True} if rest and not self.conv else {}),
                                                             **({} if far is None else {"far": far}),
                                                             **({} if self.conv else {"head": not (c.words and c.small_emb), "fed": fed, "keyed": keyed, "once": once, "unstack": True}),
                                                             **({} if selfed is None else {"selfed": selfed}), **({} if pushed is None else {"pushed": pushed}),
                                                             **({} if ent_hard is None else {"ent_hard": ent_hard}),
                                                             **({} if doc_id is None else {"doc_id": doc_id}),
                                                             **({} if retro_mine is None else {"retro_spent": retro_mine})), c, far)
        finally:
            self._burst_p0 = False
        idle = []  # weights that only parts not run here use: they get a gradient of zero, as when those parts ran on nothing (AdamW's)
        if not keyed:  # (the pointer's matrices spot, aim and after are Muon's: they get none, which Muon skips. Muon normalises its update,
            # so a gradient of zero moved them a full step along their old momentum, in every batch of stories: 20 November, a review's
            # part 1, item 1)
            idle += [p for name in ("none", "aim_gain", "spot_gain", "aim_scale") if hasattr(self, name) for p in (getattr(self, name),)]
        spent += mine
        return objective(self, run, idx, weight, cis, explore, at, given, aim, once, calm, sheets, spent, idle, points, point_rows, keyed, bare, rest,
                         delta, regret, calm_cost, halt_weight, says_weight, slot_weight, point_weight, write_cost, block, drop=drop, nf=nf,
                         u1_rand=self._u1_rand, u1_score=self._u1_score, u1_gdrop=self._u1_gdrop, task_ls=0.0 if rest else float(task_ls), point_ls=float(point_ls),
                         task_zloss=0.0 if rest else float(task_zloss), no_says=no_says,
                         retro_spent=retro_mine, retro_write_cost=float(retro_write_cost), retro_write_target=float(retro_write_target),
                         aux_sample=float(aux_sample), sparse_coda=bool(sparse_coda))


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
    assert not getattr(model.tok, "is_unigram", False), "grow() is for legacy word lists, not Unigram vocabs"
    more = [w for w in dict.fromkeys(words) if w not in model.tok]
    if not more:
        return model
    out = SLM(replace(model.c, words=len(model.tok) + len(more))).to(model.vocab.device)
    state, had = model.state_dict(), model.vocab.detach()
    rare = had[-like:]
    state["vocab"] = torch.cat((had, rare.mean(0) + noise * rare.std(0) * torch.randn(len(more), had.shape[1], device=had.device)))
    if model.c.untied_vocab:
        had_in = model.vocab_in.detach()
        rare_in = had_in[-like:]
        state["vocab_in"] = torch.cat((had_in, rare_in.mean(0) + noise * rare_in.std(0) * torch.randn(len(more), had_in.shape[1], device=had_in.device)))
    if model.c.out_bias:
        had_b = model.vocab_bias.detach()
        state["vocab_bias"] = torch.cat((had_b, had_b[-like:].mean().expand(len(more))))
    out.load_state_dict(state)
    out.tok, out.mem.half = Vocab(model.tok.words + more), model.mem.half
    return out.train(model.training)


def save(model, folder, **extra):
    """Write model.pt (base weights) and, for a model with word tokens, vocab.pt (the word list and
    its vectors: with `id_dim` the idea parts alone, the tags are made again from the words on load) into `folder`."""
    weights, cfg = {k: v for k, v in model.state_dict().items() if k not in ("vocab", "vocab_in", "vocab_bias")}, asdict(model.c)
    del cfg["id_scale"]  # a name tag's length is the state dict's (`load`): so the code of before 19 November, and of code-sp / code-sf, loads it too
    torch.save({"cfg": cfg, "model": weights, **extra}, os.path.join(folder, "model.pt"))
    if model.c.words:
        vdata = {**model.tok.to_dict(), "vectors": model.vocab.detach().cpu()}
        if model.c.untied_vocab:
            vdata["vectors_in"] = model.vocab_in.detach().cpu()
        if model.c.out_bias:
            vdata["bias"] = model.vocab_bias.detach().cpu()
        torch.save(vdata, os.path.join(folder, "vocab.pt"))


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
        ck["model"]["vocab"], model.tok = vocab["vectors"], Vocab.from_dict(vocab)
        if model.c.untied_vocab:
            ck["model"]["vocab_in"] = vocab["vectors_in"]
        if model.c.out_bias:
            ck["model"]["vocab_bias"] = vocab["bias"]
    model.load_state_dict(ck["model"])
    if model.c.id_dim:  # the name tag's length is the state dict's (`save` keeps it out of the cfg, as code-sp / code-sf did)
        model.c.id_scale = model.id_scale.item()
    return model.eval()
