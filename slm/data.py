"""Packed conversations as tensors: an endless training stream and fixed evaluation sets."""
import random
from itertools import accumulate

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from . import tasks
from .stories import story_conv
from .tasks import CUM, boosted, conversation, deepest, pack, pack_sheets, unpack
from .tok import BYTES, PAD


class Batches(IterableDataset):
    """Endless batches. Each has one conversation length, drawn from `lens`, and as many
    conversations as fit in `tokens`, so every batch costs about the same. With a story corpus,
    a share `p_story` of the batches hold stories instead of tasks.

    `mix` is the sampling weight of each task, kept in memory that the worker processes share
    with the trainer: what the trainer writes there, the next batches are drawn with (see
    train.py --adapt). `reach` is shared the same way: the most steps a chain of thought may
    have (`slm.tasks.REACH`), which training raises when its first stage is over. And `fit`: the
    most passes a chain may take and be kept whole (`slm.tasks.FIT`, 0 = REACH), which training's
    first stage sets to the second stage's reach (19 November, train.py --flex)."""

    def __init__(self, seed, tokens, lens, chunk, tok, stories=None, p_story=0.0, boost=None, scan=None):
        self.seed, self.tokens, self.lens, self.chunk, self.tok, self.scan = seed, tokens, lens, chunk, tok, scan
        cum = boosted(boost) if boost else CUM
        self.mix = torch.tensor([b - a for a, b in zip([0] + cum, cum)], dtype=torch.float64).share_memory_()
        self.stories, self.p_story = stories, p_story if stories is not None else 0.0
        self.reach = torch.tensor([tasks.REACH]).share_memory_()
        self.fit = torch.tensor([tasks.FIT or 0]).share_memory_()

    def __iter__(self):
        info = get_worker_info()
        r = random.Random(f"{self.seed}-{info.id if info else 0}")
        while True:
            n = r.choice(self.lens)
            tasks.REACH, tasks.FIT = int(self.reach), int(self.fit) or None
            if r.random() < self.p_story:
                n = min(n, 1024)  # a story is a few hundred tokens; longer rows add nothing
                convs = [story_conv(r, self.stories, n, self.tok) for _ in range(self.tokens // n)]
            else:
                cum = list(accumulate(self.mix.tolist()))
                convs = [conversation(r, n, self.chunk, self.tok, cum, narrow=tasks.NARROW, near=tasks.NEAR) for _ in range(self.tokens // n)]  # some about a few things only
            batch = as_tensor(convs, n, self.chunk, most_sheets(n))
            yield batch if self.scan is None else (*batch, self.scan(*batch))  # (after the draws: none of them is changed)


class Scan:
    """What training reads from a batch on the CPU before it is on the card (train.py), read in the loader's workers while
    the card runs the steps before: the main process had read it before every step, eight scans of up to two million
    numbers in the thread that launches the card's work (a third review of the speed, item E, 20 November). The same
    functions on the same batch: the same numbers. Settings fixed for the run: chunk, the size of a chunk; passes, the
    passes every token runs where a chain may go past them (`afar`), else None; swap, whether the swap's counts are kept
    (train.py --swap); unforced, the kind whose whole batches no token is forced in (--explore story=0), else None;
    calmable (kinds,) bool, the kinds whose tokens can be drawn to obey the gate."""

    def __init__(self, chunk, passes=None, swap=False, unforced=None, calmable=None):
        self.chunk, self.passes, self.swap, self.unforced, self.calmable = chunk, passes, swap, unforced, calmable

    def __call__(self, conv, sheets, load_at):
        """-> dict: used (`chunks_used`), rows (`pointed`), held (`loads`), story (a batch of stories, for the swap's counts),
        far (`afar`), rest (a batch of the unforced kind, none forced), quiet (some token can be calm), feeding (`fed`), and
        thinks (some thought of the data is a token: where none is, the swap's draw is given no thoughts, as none is a word)."""
        kind, turn = conv[:, 2], conv[:, 3]
        return dict(used=chunks_used(sheets, self.chunk), rows=pointed(conv), held=loads(load_at),
                    story=self.swap and bool(((kind == tasks.KINDS.index("story")) | (turn == 0)).all()),
                    far=None if self.passes is None else afar(conv, self.passes),
                    rest=self.unforced is not None and bool(((kind == self.unforced) | (turn == 0)).all()),
                    quiet=bool(self.calmable[kind.long()].any()), feeding=fed(conv), thinks=bool((unpack(conv)[0] >= 0).any()))


def most_sheets(max_len):
    """The most sheets a conversation of this length can load: its world's library has at most
    this many entries (`slm.tasks.conversation`)."""
    return max(2, max_len // 256)


def loader(seed, tokens, lens, chunk, tok=BYTES, workers=4, stories=None, p_story=0.0, boost=None, scan=None):
    """Yields batches as `as_tensor` builds them, encoded in vocabulary `tok`. `boost` replaces the
    sampling weight of some tasks for this stream, as in {"chain": 24}. With `scan` (a `Scan`), each
    batch comes with what it reads from it, a fourth entry."""
    return DataLoader(Batches(seed, tokens, lens, chunk, tok, stories, p_story, boost, scan), batch_size=None, num_workers=workers,
                      pin_memory=True, prefetch_factor=4, persistent_workers=True)


def fixed_convs(n, max_len, chunk, seed="eval", tok=BYTES):
    """The same n conversations every time; the training stream never uses these seeds."""
    return [conversation(random.Random(f"{seed}-{i}"), max_len, chunk, tok) for i in range(n)]


def chunks_used(sheets, chunk):
    """How many chunks each fact sheet of a batch fills, as a list in the order `SLM.write_sets`
    flattens them. Read from the batch while it is still on the CPU, it saves the model asking
    the GPU, which makes the host wait."""
    return (((sheets != PAD).sum(-1) + chunk - 1) // chunk).flatten().tolist()


def loads(load_at):
    """(L, 3): the row, the slot and the position of every fact sheet a batch loads, for `slm.model.compact_sets`. Read
    from the batch on the CPU, like `chunks_used`."""
    where = (load_at >= 0).nonzero()
    return torch.cat((where, load_at[load_at >= 0][:, None].long()), 1)


def pointed(conv):
    """(K, 3): batch row, pass and position of every place the thoughts of a packed batch point
    at, at the position that says it (the one before the token the thought is for). Read from
    the batch on the CPU, it saves the loss asking the GPU where they are."""
    return (unpack(conv)[1][:, :, 0, 1:] != -1).nonzero()  # -2: a pass that should point at nothing (`slm.tasks.pack`)


def fed(conv):
    """(K, 3): batch row, pass and position of every place where the next pass reads back a thought or a place the data
    gives, at the position that says it, for `SLM.loss` (`fed_rows`). Read from the batch on the CPU, as `pointed` is."""
    thoughts, points = unpack(conv)
    return ((thoughts[..., 1:] >= 0).any(2) | (points[:, :, 0, 1:] >= 0)).nonzero()


def afar(conv, passes):
    """(K, 2): batch row and position of every token whose chain of thought has `passes` steps or
    more, at the position that says it: the tokens that go on after the passes every token runs
    (`SLM.beyond`). None if the batch has no such chain. Read on the CPU, as `pointed` is."""
    thoughts = unpack(conv)[0]
    rows = (thoughts[:, passes - 1, 0, 1:] >= 0).nonzero() if thoughts.shape[1] >= passes else ()
    return rows if len(rows) else None


def as_tensor(convs, max_len, chunk, sheets=1):
    """-> three tensors: the conversations, int16 (N, 4 + steps * (SLOTS + POINT), max_len) holding tokens, loss mask,
    task id, turn number, the per-pass thoughts and the places they point at (see `pack`); the fact sheets each one loads, int16 (N, S, n * chunk); and from which
    position each is in memory, int32 (N, S), -1 where a conversation loads fewer than S.
    S is the most sheets one of them loads, and at least `sheets`: training gives every batch of
    one length the same S, so a compiled model sees one shape per length."""
    S = max(sheets, max(len(c.loads) for c in convs))
    slots = [(i * S + j, c.sheets[head], pos) for i, c in enumerate(convs) for j, (head, pos) in enumerate(sorted(c.loads.items()))]
    sheets = pack_sheets([text for _, text, _ in slots], chunk, convs[0].tok)
    out, at = np.full((len(convs) * S, sheets.shape[-1]), PAD, np.int16), np.full(len(convs) * S, -1, np.int32)
    if slots:
        where = [k for k, _, _ in slots]
        out[where], at[where] = sheets, [pos for _, _, pos in slots]
    steps = max(deepest(c) for c in convs)  # the batch's longest chain of thought: STEPS, unless the data is made with a larger REACH
    return (torch.from_numpy(np.stack([pack(c, max_len, steps) for c in convs])),
            torch.from_numpy(out.reshape(len(convs), S, -1)), torch.from_numpy(at.reshape(len(convs), S)))


def fixed_stories(corpus, n, max_len, chunk, tok, seed="eval"):
    """The same n rows of stories every time, as `as_tensor` packs them, and how many characters
    of story text the model has to produce in them."""
    convs = [story_conv(random.Random(f"{seed}-{i}"), corpus, max_len, tok) for i in range(n)]
    chars = sum(len(tok.dec([t for t, m in zip(turn.toks, turn.mask) if m], specials=False)) for c in convs for turn in c.turns)
    return as_tensor(convs, max_len, chunk), chars
