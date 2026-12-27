"""Packed conversations as tensors: an endless training stream and fixed evaluation sets."""
import random
import time
from itertools import accumulate, count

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
    first stage sets to the second stage's reach (19 November, train.py --flex).

    Each batch is drawn by a generator of its own, seeded by `seed` and the training step it is for: the steps from `start` + 1
    on, in the order the loader yields them (worker w of W makes the steps start + 1 + w, then + W each time; the batch's step
    is the scan's "step"). So a run carried on from step S (train.py --start-step S) is given the batches that the run that did
    not stop had from step S + 1, and the number of workers changes nothing. What changes during a run is read by the step
    too: `stage2` (step, reach), from after that step chains of up to `reach` steps (the second stage); and with `every` (the
    evaluations' interval of an adapting run) a batch is drawn with the mix that the evaluation before its step set (`mix_at`,
    the step of the evaluation that set `mix`: a worker that is ahead waits for it), not with whatever mix the worker had
    when it got there. (21 November, the user: "the random scattering of the data is upset by the resume". Until then each
    worker drew one stream seeded by the seed plus --start-step, so a run carried on saw other batches; --workers changed
    them; and a new mix or the second stage's reach began a few batches late, at whatever batch the workers had reached.)"""

    def __init__(self, seed, tokens, lens, chunk, tok, stories=None, p_story=0.0, boost=None, scan=None, start=0, mix_chat=0.0, wiki_sheets=None, p_sheet=0.0, p_oov_task=0.0, story_max=4096, think_story=0.0, doc_mask=False, adapt_streams=False):
        self.seed, self.tokens, self.lens, self.chunk, self.tok, self.scan, self.start = seed, tokens, lens, chunk, tok, scan, start
        assert self.tokens >= max(self.lens), f"batch tokens ({self.tokens}) must be >= max(lens) ({max(self.lens)})"
        self.story_max = int(story_max)
        self.think_story = float(think_story)
        self.doc_mask = bool(doc_mask)
        self.adapt_streams = bool(adapt_streams)
        cum = boosted(boost) if boost else CUM
        self.mix = torch.tensor([b - a for a, b in zip([0] + cum, cum)], dtype=torch.float64).share_memory_()
        self.stories, self.p_story = stories, p_story if stories is not None else 0.0
        self.mix_chat = float(mix_chat) if stories is not None else 0.0
        self.wiki_sheets, self.p_sheet, self.p_oov_task = wiki_sheets, float(p_sheet), float(p_oov_task)
        p_st0 = max(0.0, self.p_story - 0.5 * self.p_sheet) if self.p_story > 0 else 0.0
        p_tk0 = max(0.0, 1.0 - p_st0 - self.p_sheet)
        self.stream_p = torch.tensor([p_st0, self.p_sheet, p_tk0], dtype=torch.float64).share_memory_()
        has_wiki = wiki_sheets is not None and len(wiki_sheets) >= 2
        has_oov = len(getattr(wiki_sheets, "oov_defs", ())) >= 40 if wiki_sheets is not None else False
        self.sheet_mix = torch.tensor(tasks.sheet_mode_weights(has_wiki, has_oov), dtype=torch.float64).share_memory_()
        self.reach = torch.tensor([tasks.REACH]).share_memory_()
        self.fit = torch.tensor([tasks.FIT or 0]).share_memory_()
        self.mix_at = torch.tensor([start], dtype=torch.int64).share_memory_()
        self.every = 0      # train.py: --eval-every where the mix adapts (0: the mix never changes)
        self.stage2 = None  # train.py: (the step after which the second stage begins, its reach)
        self.stage2_min = None  # v15: per-task Stage-2 floor (applied deterministically by step > stage2[0], zero prefetch race)

    def __iter__(self):
        info = get_worker_info()
        w, W = (info.id, info.num_workers) if info else (0, 1)
        for step in count(self.start + 1 + w, W):
            r = random.Random(f"{self.seed}-{step}")
            if self.every:  # the mix of the last evaluation before this step
                need = max(self.start, (step - 1) // self.every * self.every)
                while int(self.mix_at) < need:
                    assert info, f"the batch of step {step} needs the mix of step {need}'s evaluation, and there is no other process to set it"
                    time.sleep(0.002)
            n = r.choice(self.lens)
            second = self.stage2 is not None and step > self.stage2[0]
            tasks.REACH, tasks.FIT = self.stage2[1] if second else int(self.reach), int(self.fit) or None
            # Split p_sheet 50/50 from stories and tasks (v17-t3) so Stage-2 task volume is never starved.
            if self.adapt_streams and (self.stage2 is None or second):
                sp = self.stream_p.tolist()
                p_st, p_sh = float(sp[0]), float(sp[1])
                sh_w = self.sheet_mix.tolist()
            else:
                p_sh = self.p_sheet if (self.p_sheet > 0 and (self.stage2 is None or second)) else 0.0
                p_st = max(0.0, self.p_story - 0.5 * p_sh) if self.p_story > 0 else 0.0
                sh_w = None
            u = r.random()
            is_story = False
            if u < p_st:
                is_story = True
                n = min(n, self.story_max)  # allow long multi-turn/article open-text sequences without clipping at 1024
                convs = [story_conv(r, self.stories, n, self.tok, think_story=self.think_story) for _ in range(self.tokens // n)]
            elif u < p_st + p_sh:
                n = min(n, max(512, self.chunk))  # cleared-context fact-sheet recall: S <= 2, pass-0 write_sets
                convs = [tasks.sheet_conv(r, n, self.chunk, self.tok, self.wiki_sheets, sheet_weights=sh_w) for _ in range(self.tokens // n)]
            elif (self.p_oov_task > 0 and (self.stage2 is None or second)
                  and self.wiki_sheets is not None and len(getattr(self.wiki_sheets, "oov_defs", ())) >= 40
                  and r.random() < self.p_oov_task):
                n = min(n, max(1024, self.chunk))  # D231 Phase 2: byte-spelled OOV-in-task recall-then-solve reasoning with <load>def_x_y<end> + thoughts
                convs = [tasks.oov_task_conv(r, n, self.chunk, self.tok, self.wiki_sheets.oov_defs) for _ in range(self.tokens // n)]
            else:
                w_mix = torch.maximum(self.mix, self.stage2_min) if (second and self.stage2_min is not None) else self.mix
                cum = list(accumulate(w_mix.tolist()))
                convs = [conversation(r, n, self.chunk, self.tok, cum, narrow=tasks.NARROW, near=tasks.NEAR,
                                      follow=tasks.FOLLOW_RATE, prose_cmp=tasks.PROSE_CMP, varied_body=tasks.VARIED_BODY,
                                      long_oow=tasks.LONG_OOW, stories=self.stories if self.mix_chat > 0 else None,
                                      mix_chat=self.mix_chat, think_story=self.think_story) for _ in range(self.tokens // n)]  # some about a few things only
            batch = as_tensor(convs, n, self.chunk, most_sheets(n))
            if self.scan is None:
                yield batch
            else:
                meta = {**self.scan(*batch), "step": step}
                if self.doc_mask and is_story:
                    meta["doc_id"] = pack_doc_ids(convs, n)
                yield (*batch, meta)  # (after the draws: none of them is changed)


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
        self.sheet_tids = (tasks.KINDS.index("lookup"), tasks.KINDS.index("lookup/again"), tasks.KINDS.index("lookup/miss"))

    def __call__(self, conv, sheets, load_at):
        """-> dict: used (`chunks_used`), rows (`pointed`), held (`loads`), story (a batch of stories, for the swap's counts),
        far (`afar`), rest (a batch of the unforced kind, none forced), quiet (some token can be calm), feeding (`fed`),
        thinks (some thought of the data is a token: where none is, the swap's draw is given no thoughts, as none is a word),
        and sheet (a dedicated cleared-context fact-sheet recall batch)."""
        kind, turn = conv[:, 2], conv[:, 3]
        held = loads(load_at)
        t0, t1, t2 = self.sheet_tids
        return dict(used=chunks_used(sheets, self.chunk), rows=pointed(conv), held=held,
                    story=self.swap and bool(((kind == tasks.KINDS.index("story")) | (turn == 0)).all()),
                    sheet=bool(len(held) and ((kind == t0) | (kind == t1) | (kind == t2) | (turn == 0)).all()),
                    far=None if self.passes is None else afar(conv, self.passes),
                    rest=self.unforced is not None and bool(((kind == self.unforced) | (turn == 0)).all()),
                    quiet=bool(self.calmable[kind.long()].any()), feeding=fed(conv), thinks=bool((unpack(conv)[0] >= 0).any()))


def most_sheets(max_len):
    """The most sheets a conversation of this length can load: its world's library has at most
    this many entries (`slm.tasks.conversation`). Capped at 32 so 16k/32k sequences never allocate huge empty sheet tensors."""
    return min(32, max(2, max_len // 256))


def loader(seed, tokens, lens, chunk, tok=BYTES, workers=4, stories=None, p_story=0.0, boost=None, scan=None, start=0, mix_chat=0.0, wiki_sheets=None, p_sheet=0.0, p_oov_task=0.0, story_max=4096, think_story=0.0, doc_mask=False, adapt_streams=False):
    """Yields batches as `as_tensor` builds them, encoded in vocabulary `tok`, those of the steps from `start` + 1 on (`Batches`).
    `boost` replaces the sampling weight of some tasks for this stream, as in {"chain": 24}. With `scan` (a `Scan`), each
    batch comes with what it reads from it, a fourth entry, and its step."""
    return DataLoader(Batches(seed, tokens, lens, chunk, tok, stories, p_story, boost, scan, start, mix_chat=mix_chat, wiki_sheets=wiki_sheets, p_sheet=p_sheet, p_oov_task=p_oov_task, story_max=story_max, think_story=think_story, doc_mask=doc_mask, adapt_streams=adapt_streams), batch_size=None, num_workers=workers,
                      pin_memory=True, prefetch_factor=4, persistent_workers=True)


def fixed_sheets(n_per_mode, max_len, chunk, tok=BYTES, wiki_sheets=None, seed="eval-sheets"):
    """Fixed per-mode fact-sheet evaluation batches `{mode: as_tensor(...)}` for dynamic stream balancing (`--adapt-streams`)."""
    has_wiki = wiki_sheets is not None and len(wiki_sheets) >= 2
    has_oov = len(getattr(wiki_sheets, "oov_defs", ())) >= 40 if wiki_sheets is not None else False
    base_w = tasks.sheet_mode_weights(has_wiki, has_oov)
    out = {}
    for mode, w in zip(tasks.SHEET_MODES, base_w):
        if w <= 0.0:
            continue
        convs = [tasks.sheet_conv(random.Random(f"{seed}-{mode}-{i}"), max_len, chunk, tok, wiki_sheets, force_mode=mode) for i in range(n_per_mode)]
        out[mode] = as_tensor(convs, max_len, chunk)
    return out


def fixed_convs(n, max_len, chunk, seed="eval", tok=BYTES):
    """The same n conversations every time; the training stream never uses these seeds."""
    return [conversation(random.Random(f"{seed}-{i}"), max_len, chunk, tok) for i in range(n)]


def fixed_convs_mix(n, max_len, chunk, cum, seed="eval", tok=BYTES):
    """Fixed conversations drawn by custom cumulative task weights `cum` (used by active equalizer `adapt_extra`)."""
    return [conversation(random.Random(f"{seed}-{i}"), max_len, chunk, tok, cum) for i in range(n)]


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


def pack_doc_ids(convs, max_len):
    """Monotonic non-decreasing document IDs `(N, max_len)` int16 matching `pack(c, max_len)`:
    position 0 (`BOS`) gets doc 0, each turn's tokens get `turn.doc`, and trailing `PAD` tokens get `last_doc + 1`
    so every position attends at least to itself (zero NaNs) while never crossing document or padding boundaries."""
    out = np.empty((len(convs), max_len), np.int16)
    for b, c in enumerate(convs):
        pos = 1
        out[b, 0] = 0
        last_doc = 0
        for t in c.turns:
            d = int(getattr(t, "doc", 0))
            m = min(len(t.toks), max_len - pos)
            if m <= 0:
                break
            out[b, pos:pos + m] = d
            pos += m
            last_doc = d
        if pos < max_len:
            out[b, pos:] = last_doc + 1
    return torch.from_numpy(out)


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
    convs = [story_conv(random.Random(f"{seed}-{i}"), corpus, max_len, tok, whole_docs=False) for i in range(n)]
    chars = sum(len(tok.dec([t for t, m in zip(turn.toks, turn.mask) if m], specials=False)) for c in convs for turn in c.turns)
    return as_tensor(convs, max_len, chunk), chars
