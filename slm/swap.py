"""Swap training (`train.py --swap K`; with the split table the recipe from 19 November: 64 rows, a = 1): in every training batch up to K of its words
stand in the model's table under a vector it has never seen, so that it learns to read and write exactly whatever vector
stands in its word table, whichever word it is. No base weights: the table is memory.

    plan = draw(idx, said, thoughts, sheets, load_at, words, K, lo, hi, generator, dw - id_dim, asked_first, id_dim)
    idx, thoughts, sheets = (plan.remap(t) for t in (idx, thoughts, sheets))
    with standing(model, plan.rows(model.vocab, model.id_scale if id_dim else None)):
        loss = model.loss(idx, ...)

What a word must be to be swapped (`draw`). It occurs in the batch's tokens, and in every row in which it occurs at all
(its tokens, the thoughts the data has for the passes, the fact sheets the row loads) it is shown before it is asked for:
its first occurrence stands where the model only reads (a user's turn or a tool result: loss mask 0), or in a fact sheet
from the place the sheet is loaded, before the first place where it is a target (a token of mask 1, or a thought, which the
passes of the position before say). So no word is asked for before the conversation has shown it. Of those, K at random;
where fewer are eligible the other rows are decoys: made from words that are nowhere in the batch, standing in the table
and asked for nowhere. With `asked_first` (train.py --swap-asked, its default) the K are drawn first among the eligible
words that the batch also asks for (a target token or a thought, after the showing), then among the other eligible words:
at the real batch size most eligible words are shown and never asked for, and a swapped word teaches writing only where
it is asked for (counted at the real batch size, 19 November: a task batch's swapped words stand as 78 target tokens
with it, 33 without).

A fresh row is |v| (a v^ + sqrt(1 - a^2) u^): v that word's own row of `vocab`, with its gradient (the word keeps learning
through it), u^ a random unit vector at right angles to v, a uniform in [lo, hi]; all new at every batch. Every token id
of the word (tokens, thoughts, sheets) becomes VOCAB + words + k, and the word's own row stays in the table: a decoy the
fresh row must beat. With the split table (`Config.id_dim`) v is the word's idea part and the fresh row ends in a
fresh name tag, a random unit vector drawn as `hash_id` makes one from a hash, times the model's `id_scale`: with
--swap-a 1,1 a fresh word is its word's idea exactly under another name.

Where a row first shows a swapped word (in a user's turn or a tool result, with no sheet loaded before that holds it) the
token is no target either: train.py takes away its --ctx-weight (`Plan.blind`), since nothing before it says what the
word is (the rule above, kept for the tokens the model is scored on at a tenth). Evaluation, the held-out stories, the
checkpoints and `save` never see a fresh row (`standing` ends with the loss).

Measured before it (note N262): the model of that morning, trained on nothing new, already wrote such a word exactly
85-89% of the time at a = 0.5-0.9 (its own words 94%) and recalled it through the overlay as well as its own words.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .model import unit_tags
from .tok import VOCAB

BIG = 1 << 30  # "never" for a first position


@dataclass
class Plan:
    """One batch's swap. k rows: `words` (k,) the word each fresh row is made from (its place in the word list); `real` (k,)
    whether the row stands for a word of the batch (its ids are remapped) or is a decoy; `a` (k,) the share of the word's
    own direction; `u` (k, dw) the random part, before it is set at right angles to the word's vector. `lut` (VOCAB + W + 1,):
    id + 1 -> the id it becomes (-1 stays -1). `eligible` (W,): the words that could be swapped. `blind` (B, T): the token
    where a swapped word first stands in a row that nothing before has shown it in (a sheet loaded before), a token the
    model only reads: its loss weight (--ctx-weight) is taken away, because no model can know that word there."""
    words: torch.Tensor
    real: torch.Tensor
    a: torch.Tensor
    u: torch.Tensor
    lut: torch.Tensor
    eligible: torch.Tensor
    blind: torch.Tensor
    tag: torch.Tensor = None  # (k, id_dim): with the split table (`Config.id_dim`), each fresh row's name tag, a unit vector drawn as a hash is
    whole: bool = False  # every row's a is 1 (`draw` with lo = hi = 1): `rows` takes the word's own vector as it is

    def remap(self, t):
        """Token ids (any shape, -1 = none) with the swapped words' ids replaced: one gather."""
        return None if t is None else self.lut[t + 1]

    def rows(self, vocab, scale=None, extra=None):
        """The fresh rows (k, dw), with the gradient into `vocab` through each one's word (and any optional per-word
        `extra` offset such as D320 `SpellEncoder` delta). With the split table `vocab` is the ideas, and each row is
        its idea so mixed followed by its fresh tag times `scale` (`SLM.id_scale`, the tags' fixed length): with a = 1
        the idea is the word's own, to the bit, and the row differs from it in the tag alone."""
        v = vocab[self.words] if extra is None else vocab[self.words] + extra.to(vocab.dtype)
        if self.whole:  # a = 1 for every row (--swap-a 1,1, the recipe): the mix below is v plus nothing, to the bit, gradient and all
            mix = v
        else:
            size = v.norm(dim=-1, keepdim=True)
            hat = (v / size).detach()
            u_raw = self.u if self.u.shape[1] == v.shape[1] else torch.randn(v.shape, device=v.device, dtype=self.u.dtype)
            u = u_raw - (u_raw * hat).sum(-1, keepdim=True) * hat
            u = u / u.norm(dim=-1, keepdim=True)
            a = self.a[:, None].to(v.dtype)
            mix = a * v + (1 - a * a).sqrt() * size * u
        if self.tag is None:
            return mix
        assert scale is not None, "a split table's fresh rows need its id_scale"
        return torch.cat((mix, scale * self.tag.to(mix.dtype)), 1)


SPREAD = 1024  # `firsts`: the columns the entries that are no word are spread over


def firsts(B, W, cols, pos, dev):
    """(B, W + 1): the first position at which each word stands in each row, BIG where it does not. cols, pos (B, X): the
    word's column (W for none) and the position of each entry. The entries that are no word, most of them, are spread over
    SPREAD columns past W, whose minima are thrown away: written to the one column W they all took their minimum in one
    place, a million writes to B places on the card (19 November, build/es1: a review's T6). Column W itself is only ever
    read sliced off (`draw`)."""
    spread = torch.where(cols == W, W + torch.arange(cols.shape[1], device=dev) % SPREAD, cols)
    return torch.full((B, W + SPREAD), BIG, dtype=torch.long, device=dev).scatter_reduce_(1, spread, pos, "amin")[:, :W + 1]


def draw(idx, said, thoughts, sheets, load_at, words, k, lo, hi, gen, dw, asked_first=False, tag=0, fixed=None):
    """The swap for one batch (see the module's text). idx (B, T) token ids; said (B, T) bool, the positions whose token
    the model must produce (loss mask 1); thoughts (B, passes, slots, T) the thoughts the data has for each position, -1
    none, or None; sheets (B, S, L) the fact sheets each row loads and load_at (B, S) from where (-1 never), or None;
    words: the number of word tokens; k: rows to make; [lo, hi]: the range of a; gen: the generator they are drawn with.
    asked_first: the eligible words the batch also asks for come before the other eligible words (the same draws: only
    the order of the picks changes). dw: the width of what is mixed (with the split table, the idea part); tag: with the
    split table the width of a name tag, drawn fresh for each row after everything else (so the rest is drawn as without
    it). fixed: (words,) bool, the columns never swapped (a list's endings, `slm.tok.ENDINGS`: "-s" is no word to stand in
    for), or None. All on the batch's device, with no wait for it."""
    (B, T), W, dev = idx.shape, words, idx.device
    # Every listed plain word (including single-letter a..z entries locked for math/code vars, t_rel_compose 2-slot
    # name keys, and D231 def_x_y prefixes) is eligible under the standard shown-before-asked rule; only `fixed`
    # entries (e.g., ENDINGS `-s..-ly`) are exempt.
    col = lambda t: torch.where((t >= VOCAB) & (t < VOCAB + W), t - VOCAB, W)  # a word's column, W for anything else
    c, pos = col(idx), torch.arange(T, device=dev).expand(B, T)
    shown = firsts(B, W, torch.where(said, W, c), pos, dev)  # where the row first shows the word, in its tokens
    asked = firsts(B, W, torch.where(said, c, W), pos, dev)  # ... and first asks for it
    in_tokens = ((shown < BIG) | (asked < BIG))[:, :W].any(0)
    if thoughts is not None:  # a thought filed at position t is said by the passes of t - 1: asked at t, as a token of mask 1 at t is
        cols = col(thoughts).flatten(1)  # (the entries that are no word spread as `firsts` spreads them)
        cols = torch.where(cols == W, W + 1 + torch.arange(cols.shape[1], device=dev) % SPREAD, cols)
        asked = torch.cat((asked, asked.new_full((B, SPREAD), BIG)), 1).scatter_reduce_(1, cols, torch.arange(T, device=dev).expand_as(thoughts).flatten(1), "amin")[:, :W + 1]
    loaded = torch.full_like(shown, BIG)
    if sheets is not None and load_at is not None:  # a loaded sheet's words are in memory from its load on: shown there
        on = (load_at >= 0)[..., None]
        loaded = firsts(B, W, torch.where(on, col(sheets), W).flatten(1), load_at.long()[..., None].expand_as(sheets).flatten(1), dev)
    shown, asked, loaded = shown[:, :W], asked[:, :W], loaded[:, :W]
    first = torch.minimum(shown, loaded)
    eligible = in_tokens & ((asked == BIG) | (first < asked)).all(0)
    if fixed is not None:
        eligible = eligible & ~fixed
    absent = ((first == BIG) & (asked == BIG)).all(0)  # nowhere in the batch: a decoy may be made from it
    key = torch.rand(W, generator=gen, device=dev)
    prio = torch.where(eligible, key + 4, torch.where(absent, key + 2, key))  # eligible first, then absent words
    if asked_first:  # ... and among the eligible, those the batch also asks for (after showing them: they are eligible)
        prio = prio + 2 * (eligible & (asked < BIG).any(0))
    top = prio.topk(k).indices
    real = eligible[top]
    a = lo + (hi - lo) * torch.rand(k, generator=gen, device=dev)
    u = torch.randn(k, dw, generator=gen, device=dev)
    lut = torch.arange(-1, VOCAB + W, device=dev)
    lut[VOCAB + 1 + top] = torch.where(real, VOCAB + W + torch.arange(k, device=dev), VOCAB + top)
    at = shown[:, top]  # (B, k): where each row first shows each word in its tokens; a sheet loaded there or later has not shown it yet
    new = real & (at < BIG) & (loaded[:, top] >= at)
    blind = torch.zeros(B, T + 1, dtype=torch.bool, device=dev).scatter_(1, torch.where(new, at, T), True)[:, :T]
    tags = unit_tags(torch.randint(0, 65536, (k, tag), generator=gen, device=dev)) if tag else None
    return Plan(top, real, a, u, lut, eligible, blind, tags, lo == hi == 1)


@contextmanager
def standing(model, rows, rows_in=None, bias_rows=None):
    """While this lasts, every table the model reads (`SLM.vectors`: its scoring table, its input table, the thoughts read
    back, the loss's head) is its own rows followed by `rows` (or `rows_in` for `read=True` when `untied_vocab=True`),
    and when `out_bias` is enabled its output bias is followed by `bias_rows` (or zeros).
    Afterwards the model is as it was: nothing of them is a parameter, a buffer or saved."""
    own = type(model).vectors
    model.vectors = lambda read=False: torch.cat((own(model, read=read), rows_in if (read and rows_in is not None) else rows))
    own_bias = type(model).out_bias if model.c.out_bias else None
    if own_bias is not None:
        b_add = bias_rows if bias_rows is not None else rows.new_zeros(len(rows), dtype=model.emb_bias.dtype)
        model.out_bias = lambda: torch.cat((own_bias(model), b_add))
    try:
        yield
    finally:
        del model.vectors
        if own_bias is not None:
            del model.out_bias
