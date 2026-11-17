"""Synthetic curriculum: logic, file-tool use, conversational memory, and looking facts up.

Each task returns (prompt, policy). The policy is a scripted expert that acts through the real
harness tools; the recorded trace is the training target. A conversation is a run of turns that
share one world (files, stated facts, and a library of loadable entries), so later turns can
depend on earlier ones. Every fact is random, so the only thing worth learning is the procedure.

A task can also give its answer a chain of thought (`think`): what the model's loop should arrive
at pass by pass before it says the answer. Questions about links (`chain`, `deref`) do, one link
a pass; see the loss in model.py. Their `_multi` variants ask the same of things that take
several tokens to name, so that following a link does not depend on a name being one token.
`chain_and` has rules that need two things (`if a and p then b`): the chain names the second
thing in a pass of its own, and goes on only where the prompt says it is true.

    python -m slm.tasks --n 2            # print sample conversations
    python -m slm.tasks --dump out.jsonl --n 1000
"""
import argparse
import json
import random
import zlib
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path

import numpy as np

from .harness import MemFS, execute, load_set
from .tok import APPEND, ASST, BOS, BYTES, END, EOT, ERR, LOAD, LS, PAD, READ, RES, SEP, USER, WRITE, Vocab

WORDS = ("cat dog sun moon tree rock fish bird red blue green gold salt milk rain snow wind fire lake hill "
         "road ship door lamp book cup map box pen ink egg rice tea jam nut fig oak elm ant bee owl fox hen "
         "pig cow ram bat eel").split()
NAMES = "ann bob cal dan eve fay gus hal ivy jon kim lee mia ned pam roy sue tom uma vic wes zed".split()
STEMS = "a b c d f g x y notes log data todo out tmp list memo in res draft plan".split()
ATTRS = "code pin pet city color age job id".split()
LETTERS = "abcdefghijklmnopqrstuvwxyz"
# Plain English (`t_passage`): everyday words, all on the word list.
PEOPLE = ("tom lily ben mia sam anna max lucy tim sue jack sara bob amy leo emma lila mary john jane kim joe sally "
          "billy mark jen ann dan").split()
THINGS = ("ball kite book hat car doll cup toy box cake apple flower bike boat key bag bell coat drum lamp ring shoe "
          "spoon truck teddy balloon basket blanket bottle bucket").split()
COLORS = "red blue green yellow pink white black brown purple orange gray".split()
ANIMALS = "cat dog bird fish frog duck bear bunny mouse pig cow horse fox owl rabbit sheep turtle puppy kitten".split()
FOODS = "cake apples milk cookies bread soup candy carrots cheese juice pie pizza bananas berries eggs honey rice".split()
SPOTS = ("in the box", "on the bed", "under the tree", "in the park", "in the garden", "on the table", "by the door",
         "in the kitchen", "under the bed", "on the chair", "in the car", "by the lake", "in the house", "in the yard",
         "by the pond", "in the barn", "by the river", "on the hill", "in the room", "under the table")
STEPS = 7      # items a chain of thought can have: the loop's passes before its last (Config.max_loops - 1)
SLOTS = 2      # tokens one pass can say (Config.slots): as many as the loop has blocks, each fetching one (see `said`)
POINT = 2      # positions one pass can point at: the first and last token of a step that stands in the prompt (see `think`)
MAX_TEXT = 48  # files stay this small so a whole turn fits inside the attention window
ROOM = 120     # and a question about links is at most this many tokens, for the same reason
HARD = 0.85    # share of a chain question's easy "no"s that are redrawn (see `chain`)
DERIVED = 0.35 # share of the second things of `both` that are not said outright: they follow from something that is
WIDE = 0.5     # how often a question takes its words from a long list and not from its own short one (see `World.open`)
STOP = frozenset("if then is true and or not yes no false nothing".split())  # the words rules, their answers and their thoughts are written with
SPLIT = "train"  # for tests of a model: "short" = the short lists alone, "long" = the long ones alone, "held" = their held-out words alone (see `held`)
SPAN = (0, None)  # for tests of a model whose vocabulary has grown: the part of its word list the long lists of words are taken from
MANY = dict((kind, tuple(ws.split())) for kind, ws in (line.split(maxsplit=1) for line in Path(__file__).with_name("pools.txt").read_text().splitlines()))
PREPS = ("in", "on", "under", "by")  # a place is one of these, "the", and a thing
MAX_FILES = 8  # and the world stays this small however long the conversation runs


def rstr(r, lo=2, hi=6):
    return "".join(r.choice(LETTERS) for _ in range(r.randint(lo, hi)))


def num(r, hi=999):
    return str(r.randint(0, hi))


def yn(flag):
    return "yes" if flag else "no"


def say(answer):
    return lambda env: answer


def follow(nxt, at, goal=None):
    """Everything `at` leads to under the links `nxt`, one link at a time, as far as `goal` or the
    end. This is the chain of thought for a question about links."""
    path = []
    while at in nxt and at != goal:
        at = nxt[at]
        path.append(at)
    return path


def said(w, steps, spots=None):
    """A chain of thought as the loop says it: a pass for each step, holding the step's tokens
    (a word, two words). A step of more than SLOTS tokens (a string spelled in bytes) runs on
    into further passes, SLOTS tokens in each, unless the chain is pointed (`spots`): then a
    step is one pass whatever its length, which says its first SLOTS tokens and points at the
    whole of it.

    Two tokens a pass is what a loop of two blocks learns: the first block finds the step's
    first token, the second the token after it. With four slots the third and fourth stayed at
    chance (5-7% right) even when such chains were most of the training mix."""
    out = []
    for s in steps:
        toks = w.tok.enc(str(s))
        out += [tuple(toks[:SLOTS])] if spots else [tuple(toks[i:i + SLOTS]) for i in range(0, len(toks), SLOTS)]
    return tuple(out)


def cost(w, steps, pointed=False):
    """The passes a chain of thought takes."""
    return len(steps) if pointed else len(said(w, steps))


def place(w, prompt, at, step):
    """Where a step stands in the prompt: (first, last) token of `enc(prompt)` for the mention of
    `step` that starts at character `at`. None if the tokens there are not the step's own (a
    word that is spelled out because of what stands before it)."""
    toks, mine = w.tok.enc(prompt), w.tok.enc(str(step))
    n = len(w.tok.enc(prompt[:at]))
    for j in (n, n - 1):  # a word token takes the space before it with it
        if j >= 0 and toks[j:j + len(mine)] == mine:
            return j, j + len(mine) - 1
    return None


NOWHERE = (-1, -1)  # in a chain that points: this pass points at nothing


def think(w, steps, at=0, spots=None):
    """Give the turn being built a chain of thought: what the loop passes before a token of the
    answer should say, a step each (`said`). The whole chain has to fit in STEPS passes. `at`
    is the token of the answer the chain leads up to: its first, where the answer is decided,
    unless a later token is the one that takes working out.
    spots: for each step, where it stands in the prompt (`place`). The pass then points at it as
    well: a step of any length is one pass."""
    spots = spots if spots and all(spots) else None
    if 0 < cost(w, steps, spots) <= STEPS:
        w.trace[at] = said(w, steps, spots)
        if spots:
            w.spots[at] = tuple(spots)


def held(word):
    """One word in eight of every long list is never drawn in training (`World.open`). It still
    stands in stories and in files. Questions asked with these words alone (SPLIT = "held") tell
    whether a model has learned a rule or the words it was taught with
    (`runs/diag/held_words.py`)."""
    return zlib.crc32(word.encode()) % 8 == 0


_open = {}  # (id of a vocabulary, kind of list, SPLIT, SPAN) -> (the vocabulary, the words)


class World:
    """What a conversation's turns share: the files, the facts the user has stated, and a library
    of entries (headword -> {attribute: value}) that the harness can load into memory on request."""

    def __init__(self, r, entries=0, tok=BYTES):
        self.r, self.tok, self.fs, self.facts = r, tok, MemFS(), {}
        self.seen = {}     # fact key -> position of the last token of the turn that last mentioned it
        self.touch = None  # fact key the turn being built mentions
        self.kind = None   # set by a task to file the turn under a more specific name
        self.trace = {}    # set by a task through `think`: token of the answer -> its chain of thought, the tokens of each pass
        self.spots = {}    # and, for a chain that points, the (first, last) token of the prompt each pass points at
        self.library, self.loaded = {}, set()
        self.given = {}    # attribute -> values facts have given it so far
        for _ in range(entries):
            head = r.choice(self.open("name", NAMES)) if r.random() < 0.4 else self.word()
            many = r.random() < 0.2  # a long sheet, which takes several chunks to write
            attrs = dict.fromkeys(self.attr(many) for _ in range(r.randint(10, 40) if many else r.randint(2, 4)))
            self.library.setdefault(head, {a: self.value(a) for a in attrs})
        for _ in range(r.choice((0, 0, 1, 2, 3))):
            self.fs.files[self.fresh()] = self.content()

    def plain(self, lo, hi, ok=lambda s: True):
        """A random string that is not a vocabulary word, so it is always spelled in bytes."""
        while True:
            s = rstr(self.r, lo, hi)
            if s not in self.tok and ok(s):
                return s

    def word(self):
        """Mostly a pool word; sometimes any word of the vocabulary, or a string that is no word."""
        k = self.r.random()
        if k < 0.75:
            return self.r.choice(self.tok.words if k > 0.6 and len(self.tok) else WORDS)
        return self.plain(2, 6)

    def open(self, kind, short):
        """The words a question takes its names, things or symbols from: `short`, the task's own
        small list, or, WIDE of the time and with a word vocabulary, the long list of its kind:

            "word"   every word of the vocabulary that no rule is written with: the atoms of
                     implications, what an order ranks, the variables of a chain
            "name"   the names of the story corpus (`slm/pools.txt`, built by `make_pools.py`)
            "thing"  its things

        less the words held out (`held`). Until 16 November every task had its short list alone
        (48 atoms, 22 and 28 names, 30 things, 19 animals, 20 places), and a model that answered
        95-100% answered 14-48% of the same questions asked with other words of its vocabulary
        (`who` 14%, `color` 18%, `where` 29%, `order` 43%, `chain` 48%): it had learned the lists.
        SPLIT sets what a test draws: "short" the short lists alone, "long" the long ones alone,
        "held" the long ones' held-out words alone."""
        if not len(self.tok) or SPLIT == "short" or (SPLIT == "train" and self.r.random() >= WIDE):
            return short
        key = id(self.tok), kind, SPLIT, SPAN
        if key not in _open:
            many = self.tok.words[slice(*SPAN)] if kind == "word" else [x for x in MANY[kind] if x in self.tok]
            _open[key] = self.tok, tuple(x for x in many if len(x) > 1 and x not in STOP and held(x) == (SPLIT == "held"))
        return _open[key][1]

    def things(self, n, short, pool=WORDS):
        """n different names for the things a question about links is about. Each is `short()`
        (one token), a pair of words of `pool` (two), or a string that is no word (spelled in
        bytes); one in seven is long (three words, or five to eight bytes).
        Two names may start alike, so the first token does not always tell them apart; and half
        the long ones start as an earlier name does for two tokens, so that the two tokens a pass
        can say do not tell them apart either: only where the name stands does (`think`)."""
        r, out, ok = self.r, {}, lambda s: s not in ("if", "is", "then", "true")
        while len(out) < n:
            k, like = r.random(), [x for x in out if len(self.tok.enc(x)) > 1]
            if k < 0.85:
                name = short() if k < 0.35 else " ".join(r.sample(pool, 2)) if k < 0.6 else self.plain(2, 4, ok)
            elif like and r.random() < 0.5:  # long, and like an earlier name for its first two tokens
                was = r.choice(like)
                name = " ".join(was.split()[:2] + [r.choice(pool)]) if " " in was else was[:2] + self.plain(3, 6, ok)
                if name in self.tok or len(self.tok.enc(name)) < 3:
                    continue
            else:
                name = " ".join(r.sample(pool, 3)) if k < 0.92 else self.plain(5, 8, ok)
            out[name] = None
        return list(out)

    def attr(self, wide=False):
        """What a fact is about: mostly a pool attribute, sometimes (`wide`: mostly) any word of
        the vocabulary."""
        return self.r.choice(self.tok.words if self.r.random() < (0.9 if wide else 0.3) and len(self.tok) else ATTRS)

    def value(self, attr=None):
        """A fact's value. Now and then it repeats what another fact says about the same attribute,
        as real facts do (grass and trees are both green), so that the attribute alone never tells
        the answer and a question about a third thing still has to be looked up."""
        seen = self.given.setdefault(attr, [])
        if attr and seen and self.r.random() < 0.5:
            return self.r.choice(seen)
        digits = self.r.randint(1, 4)  # short numbers as often as long ones
        seen.append(self.r.choice((self.word(), num(self.r, 10 ** digits - 1), rstr(self.r, 3, 5))))
        return seen[-1]

    def line(self, lo=1, hi=3):
        return " ".join(self.word() for _ in range(self.r.randint(lo, hi)))

    def content(self):
        k = self.r.random()
        if k < 0.45:
            return self.line()
        if k < 0.75:
            return "\n".join(self.line(1, 2) for _ in range(self.r.randint(2, 3)))
        return num(self.r)

    def fresh(self):
        while True:
            name = self.r.choice(STEMS) + self.r.choice(("", "", "1", "2", "3")) + ".txt"
            if name not in self.fs.files:
                return name

    def old(self):
        return self.r.choice(sorted(self.fs.files)) if self.fs.files else None

    def tidy(self):
        """Past MAX_FILES a few files vanish between turns, as if the user had cleaned up."""
        if len(self.fs.files) > MAX_FILES:
            for name in self.r.sample(sorted(self.fs.files), len(self.fs.files) - MAX_FILES + 2):
                del self.fs.files[name]

    def some(self, p_missing=0.1):
        """Usually an existing file, sometimes a name that does not exist."""
        return self.fresh() if self.r.random() < p_missing else self.old() or self.fresh()

    def fact(self):
        """A stated fact's key; half the time the one mentioned longest ago, to stretch recall."""
        keys = sorted(self.facts)
        return min(keys, key=self.seen.get) if self.r.random() < 0.5 else self.r.choice(keys)

    def numfiles(self, n):
        """n files holding a number; missing ones appear as if the user had just created them."""
        names = sorted(f for f, t in self.fs.files.items() if t.isdigit())
        while len(names) < n:
            names.append(self.fresh())
            self.fs.files[names[-1]] = num(self.r)
        return self.r.sample(names, n)


class Rec:
    """Runs an expert policy's tool calls through the harness and records the token trace."""

    def __init__(self, w, base=0):
        self.w, self.fs, self.toks, self.mask = w, w.fs, [], []
        self.loads = []  # (entry, offset of the <end> from which it is in memory)
        self.base = base       # tokens of the turn before the first call: <user>, the prompt, <asst>
        self.result = ("", 0)  # the text of the last result, and the token of the turn at which it starts
        self.trace, self.spots = {}, {}  # a chain of thought for the answer that follows the calls (`think`)

    def spot(self, at, step):
        """Where `step` stands in the last result, for its mention that starts at character `at`
        of the result's text: the (first, last) token of the turn, or None (see `place`)."""
        text, start = self.result
        found = place(self.w, text, at, step)
        return found and (start + found[0], start + found[1])

    def asked(self, prompt, at, step):
        """Where `step` stands in the turn's prompt, for its mention that starts at character
        `at`: the (first, last) token of the turn, which begins <user>, then the prompt."""
        found = place(self.w, prompt, at, step)
        return found and (1 + found[0], 1 + found[1])

    def think(self, steps, at=0, spots=None):
        """A chain of thought for token `at` of the answer that follows the calls, as `think` gives
        a turn without calls. What the answer depends on is in the results, so the chain is made
        by the policy, after it has read them. spots: where each step stands (`spot`)."""
        spots = spots if spots and all(spots) else None
        if 0 < cost(self.w, steps, spots) <= STEPS:
            self.trace[at] = said(self.w, steps, spots)
            if spots:
                self.spots[at] = tuple(spots)

    def _record(self, op, args, ok, text):
        result = [RES if ok else ERR] + self.w.tok.enc(text) + [END]
        self.result = (text, self.base + len(self.toks) + len(args) + 3)  # after the op, its arguments, <end> and <res>
        self.toks += [op] + args + [END] + result
        self.mask += [1] * (len(args) + 2) + [0] * len(result)  # the model writes the call, not the result

    def _call(self, op, path="", body=None):
        enc = self.w.tok.enc
        args = enc(path) + ([SEP] + enc(body) if body is not None else [])
        ok, text = execute(self.fs, op, args, self.w.tok)
        self._record(op, args, ok, text)
        return text if ok else None

    def load(self, name):
        """Ask the harness for a memory set. -> whether there is one."""
        args = self.w.tok.enc(name)
        ok, text, new = load_set(self.w.library, self.w.loaded, args, self.w.tok)
        if new:
            self.loads.append((new, len(self.toks) + len(args) + 1))
        self._record(LOAD, args, ok, text)
        return ok

    def read(self, path):
        return self._call(READ, path)

    def write(self, path, text):
        self._call(WRITE, path, text)

    def append(self, path, text):
        self._call(APPEND, path, text)

    def ls(self):
        return self._call(LS).split()


def reader(f, fn):
    """Policy: read f and answer fn(text); a missing file is reported instead."""
    def policy(env):
        text = env.read(f)
        return f"no file {f}" if text is None else fn(text)
    return policy


def through(a, b, fn):
    """Policy: read a, write fn(text) to b."""
    def policy(env):
        text = env.read(a)
        if text is None:
            return f"no file {a}"
        env.write(b, fn(text))
        return "done"
    return policy


# ---- logic ---------------------------------------------------------------------------------

def bexpr(r, depth):
    """Random boolean expression -> (text, value, is_binary)."""
    if depth == 0 or r.random() < 0.2:
        v = r.random() < 0.5
        return ("true" if v else "false"), v, False
    if r.random() < 0.3:
        s, v, binary = bexpr(r, depth - 1)
        return (f"not ({s})" if binary else f"not {s}"), not v, False
    (a, va, ba), (b, vb, bb) = bexpr(r, depth - 1), bexpr(r, depth - 1)
    op = r.choice(("and", "or"))
    a, b = (f"({a})" if ba else a), (f"({b})" if bb else b)
    return f"{a} {op} {b}", (va and vb) if op == "and" else (va or vb), True


def expr(r, depth):
    """A small problem with a computed answer -> (text, answer)."""
    if r.random() < 0.5:
        s, v, _ = bexpr(r, r.randint(1, depth))
        return s, str(v).lower()
    a, b = r.randint(0, 99), r.randint(0, 99)
    return f"{a} + {b}", str(a + b)


def t_bool(w):
    s, v, _ = bexpr(w.r, w.r.randint(1, 3))
    return w.r.choice((f"eval {s}", f"what is {s}?", f"{s} = ?")), say(str(v).lower())


def chain(w, multi=False):
    """The rules of an implication chain and of a second, unrelated one, shuffled together, then a
    question. -> (prompt, answer, kind of question, path, the stated atom).

    "yes" needs every link from the stated atom to the asked one, so the number of hops is the
    number of steps of reasoning. The "no" questions are asked backwards along a chain, or
    between atoms that no run of rules connects (a link is left out, or they belong to different
    chains). Most are hard: the stated atom leads somewhere and the asked atom follows from
    something, so from its two ends the question looks like a "yes" and only following the links
    tells. Easy ones are mostly redrawn (HARD), or judging by the two ends would be right four
    times in five and a model would learn that instead. Word models get up to 10 atoms; in bytes
    that many rules would not fit the attention window.

    The path is what follows from the stated atom, link by link, up to the asked atom or the end
    of its run. Only questions whose path the loop has passes for are asked: a pass for each
    atom on it, STEPS in all (`cost`).

    An atom is one word (`World.open`: of the 48, or of the whole vocabulary); with `multi` it
    can also be two words or a string spelled in bytes (`World.things`), and the prompt is
    redrawn until it fits in ROOM tokens.
    """
    r, pool = w.r, w.open("word", WORDS)
    while True:
        n = r.randint(3, 10 if len(w.tok) else 4)
        extra = r.randint(2, 4 if len(w.tok) else 2)
        atoms = w.things(n + extra, lambda: r.choice(pool), pool) if multi else r.sample(pool, n + extra)
        cut = r.randrange(2, n - 1) if n > 3 and r.random() < 0.4 else n  # the link into atoms[cut] is left out
        runs = [run for run in (atoms[:cut], atoms[cut:n], atoms[n:]) if run]  # atoms linked end to end, 2 or more
        rules = [f"if {a} then {b}" for run in runs for a, b in zip(run, run[1:])]
        r.shuffle(rules)
        nxt = {x: y for run in runs for x, y in zip(run, run[1:])}
        follows, yes = set(nxt.values()), r.random() < 0.45
        for _ in range(40):  # look for a question the loop has passes for; if these rules have none, draw others
            if yes or r.random() < 0.36:  # along one run: forwards is yes, backwards is no
                run = r.choices(runs, weights=[len(run) - 1 for run in runs])[0]
                hops = max(r.randint(1, len(run) - 1) for _ in range(2))  # the deeper of two draws: long walks are the rare ones
                s = r.randrange(len(run) - hops)
                a, b, kind = (run[s], run[s + hops], f"yes, {hops:2d} hops") if yes else (run[s + hops], run[s], "no, asked backwards")
            else:
                (a, b), kind = map(r.choice, r.sample(runs, 2)), "no, not linked"
            hard = not yes and a in nxt and b in follows
            if not yes and not hard and r.random() < HARD:
                continue
            path = follow(nxt, a, b)
            if cost(w, path, multi) <= STEPS:
                break
        else:
            continue
        kind += ", hard" * hard
        prompt = f"{'. '.join(rules)}. {a} is true. is {b} true?"
        if len(w.tok.enc(prompt)) <= ROOM:
            return prompt, yn(kind.startswith("yes")), kind, path, a


def links(w, prompt, start, path, rule):
    """Where each step of a path stands in the prompt: its mention in the statement that leads
    to it from the step before, which is where it is read off. `rule(a, b)` is that statement."""
    out, text = [], ". " + prompt
    for a, b in zip([start] + path, path):
        whole = f". {rule(a, b)}."
        out.append(place(w, prompt, text.index(whole) + len(whole) - 1 - len(str(b)) - 2, b) if whole in text else None)
    return out


def t_chain(w, multi=False):
    """With `multi` the chain points: each pass says where its step stands, in the rule that
    leads to it, so a name of any length is one pass."""
    prompt, answer, _, path, a = chain(w, multi)
    think(w, path, spots=links(w, prompt, a, path, lambda a, b: f"if {a} then {b}") if multi else None)
    return prompt, say(answer)


def t_chain_multi(w):
    return t_chain(w, True)


def both(w):
    """An implication chain some of whose rules need two things: `if a and p then b` gives b only
    where p is true as well. -> (prompt, answer, kind of question, path, what the path met).

    The atoms, the runs and the question are those of `chain` (one-token atoms; a second,
    unrelated chain mixed in; `a is true. is b true?` at the end). Nearly half the rules get a
    second thing they need, written before or after the first (`if a and p then b`, `if p and a
    then b`). Where it is true the prompt says so among the rules, in any order (`p is true`);
    where it is not, nothing does.

    The path is the chain of thought, a lookup a pass. A plain rule is one step: what follows
    from where the chain stands. A rule with a second thing is two: a pass names the second
    thing, and the next pass, reading the name back, says what follows if the prompt says that
    thing is true. If it does not, the chain ends at the name and the answer is no. The path
    stops at the asked atom, at the end of its run, or at such a name. As in `chain`, only
    questions whose path the loop has passes for are asked.

    A second thing can also be worked out (DERIVED): nothing says `p is true`, but a rule gives
    it, `if d then p`, and `d is true` is said or is not. Whenever p is not said outright, the
    pass after its name answers "what gives p?": it says `d p`, what p follows from and p kept
    beside it (two tokens, one pass), or `nothing p` where no rule ends in p. After `d p` the
    next pass reads both back and takes the rule if the prompt says d is true; where it does
    not, and after `nothing p`, the chain has ended and the answer is no.

    Two layouts came before. The first had three passes (d; p again; the rule) and asked for two
    different things after the same thought (p read back: once "look for what gives it", once
    "take the rule"), which only the state carried over could tell apart. The second said `d p`
    where a rule gives p and ended the chain at p's name where none does: after 3,000 steps a
    model that answered "what gives p?" 72% right as a question said `no p` at that pass, every
    time (0 of 611): the name not being said had always meant "no" there, and that habit kept
    the first slot. Now it never does: a name that is not said is always looked up.

    Two of these lookups read a word that stands BEFORE the word looked up: d from p (`if d
    then p`), and p from x where the rule is written `if p and x then y`. Every other lookup
    of the tasks reads the word after. On 16 November `v22` named a second thing written after
    the first 90% of the time and one written before it 0.6% (of 174), and a model trained
    2,000 steps on worked-out second things named none of 553. `before` asks for these lookups
    alone.

    The name has a pass of its own because a pass does one lookup well. With the check inside
    the pass that takes the rule (find the rule, then see whether its other half is said), a
    model learned to take such rules and hardly checked them: after 4,000 steps it stopped at
    a missing second thing 49% of the time, 12,000 steps did not mend it, and it answered 86%
    of these questions. With the name in a pass of its own: 92%, and 97.5%.

    "yes" needs every rule on the way to hold. Half the "no"s are blocked: the rules link a to b
    and one on the way lacks its second thing, so from its two ends and from its links the
    question is a "yes", and only checking the second thing tells: following the links alone is
    right three times in four, and gets none of these. The others are the "no"s of `chain`, the
    easy ones mostly redrawn (HARD).

    what the path met: {"two": rules with a second thing it took, "after": how many of their
    second things (or what those follow from) are said after the rule, "derived": how many were
    worked out, "blocked": it ends at a name nothing says is true, "steps": what each step of
    the path takes, "where": for each step the statement it is read off and which word of it
    (None for `nothing p`: it stands nowhere), "end": why the path ends where it does}.
    """
    r = w.r
    while True:
        n, extra = r.randint(3, 9 if len(w.tok) else 4), r.randint(2, 3 if len(w.tok) else 2)
        pool = r.sample(w.open("word", WORDS), len(WORDS))
        atoms, spare = pool[:n + extra], pool[n + extra:]
        cut = r.randrange(2, n - 1) if n > 3 and r.random() < 0.4 else n  # the link into atoms[cut] is left out
        runs = [run for run in (atoms[:cut], atoms[cut:n], atoms[n:]) if run]
        nxt = {x: y for run in runs for x, y in zip(run, run[1:])}
        follows, k = set(nxt.values()), r.random()
        for _ in range(40):  # look for a question the loop has passes for; if these rules have none, draw others
            want = "yes" if k < 0.45 else "blocked" if k < 0.72 else "backwards" if r.random() < 0.36 else "apart"
            if want == "apart":
                (a, b), kind = map(r.choice, r.sample(runs, 2)), "no, not linked"
            else:  # along one run: forwards or backwards
                run = r.choices(runs, weights=[len(run) - 1 for run in runs])[0]
                hops = max(r.randint(1, len(run) - 1) for _ in range(2))  # the deeper of two draws: long walks are the rare ones
                s = r.randrange(len(run) - hops)
                a, b = (run[s + hops], run[s]) if want == "backwards" else (run[s], run[s + hops])
                kind = {"yes": f"yes, {hops:2d} hops", "blocked": "no, a rule lacks its second thing", "backwards": "no, asked backwards"}[want]
            hard = want in ("backwards", "apart") and a in nxt and b in follows
            if want in ("backwards", "apart") and not hard and r.random() < HARD:
                continue
            way = [a] + follow(nxt, a, b)[:-1] if want in ("yes", "blocked") else []  # the first thing of every rule from a to b
            stop = way[max(r.randrange(len(way)) for _ in range(2))] if want == "blocked" else None  # this rule lacks its second thing
            fresh, second, rule, stmts = iter(spare), {}, {}, []
            for x, y in nxt.items():
                if x != stop and r.random() > 0.45:
                    stmts.append(f"if {x} then {y}")
                    continue
                p, said = next(fresh), x != stop and (x in way[:way.index(stop) if stop else None] or r.random() < 0.65)
                d = next(fresh) if len(w.tok) and r.random() < DERIVED else None  # p is not said: it follows from d, which is said or is not
                second[x], rule[x] = (p, said, d), r.choice((f"if {x} and {p} then {y}", f"if {p} and {x} then {y}"))
                stmts += [rule[x]] + [f"if {d} then {p}"] * (d is not None) + [f"{d or p} is true"] * said
            r.shuffle(stmts)
            path, at, met = [], a, {"two": 0, "after": 0, "derived": 0, "blocked": False, "steps": [], "where": [], "start": a}
            while at in nxt and at != b:
                if at in second:
                    p, said, d = second[at]
                    path.append(p)
                    met["where"].append((rule[at], rule[at].split().index(p)))
                    met["steps"].append("the second thing of the next rule, named: it stands " + ("after" if f"{at} and {p}" in rule[at] else "before") + " the first")
                    if len(w.tok) and (d is not None or not said):  # p is not said outright: what gives it?
                        path.append(f"{d or 'nothing'} {p}")
                        met["steps"].append("what the second thing follows from, named" if d else "nothing gives the second thing, said")
                        met["where"].append((f"if {d} then {p}", 1) if d else None)
                    if not said:
                        met["blocked"] = True
                        break
                    after = stmts.index(rule[at]) < stmts.index(f"{d or p} is true")
                    met["two"], met["after"], met["derived"] = met["two"] + 1, met["after"] + after, met["derived"] + (d is not None)
                    met["steps"].append("a rule whose second thing " + ("was worked out" if d is not None else "was just named, and is said " + ("after it" if after else "before it")))
                else:
                    met["steps"].append("a plain rule")
                met["where"].append((rule[at], 5) if at in second else (f"if {at} then {nxt[at]}", 3))
                at = nxt[at]
                path.append(at)
            met["end"] = ("yes: the asked thing is reached" if at == b else "no: no rule goes on from here" if not met["blocked"] else
                          "no: nothing gives the second thing" if str(path[-1]).startswith("nothing ") else "no: the thing just named is nowhere said")
            if cost(w, path) <= STEPS - 1:  # the chain has a pass before its first step (`laid`)
                break
        else:
            continue
        kind += ", hard" * hard
        prompt = f"{'. '.join(stmts)}. {a} is true. is {b} true?"
        if len(w.tok.enc(prompt)) <= ROOM:
            return prompt, yn(want == "yes"), kind, path, met


def pointed(w, prompt, met):
    """Where each pass of a chain of `both` points: at the word its NEXT step says, in the
    statement that step is read off (`if p and x then y` for p named from x and for y; `if d
    then p` for d). The last pass points nowhere, and so does the pass before `nothing p`.
    The first place is the first step's own, for the pass before it (`laid`).
    -> a place a pass (`place`, or NOWHERE), or None where a word is not tokens of its own.

    Why the next step and not its own, as `links` has it. A pass that says a step has to find
    it, and attention finds the word AFTER a word it knows, not the word before one (`both`).
    A pass can point either way (`SLM.spots`), and what it points at comes back to the next
    pass as the word itself. So here no step after the first is looked up by attention: the
    pass before points at it and the pass says what it reads back. The first step is still
    looked up: its key is a word of the question, where the lookup works both ways (86-92%
    for the word before, 16 November)."""
    text, out = ". " + prompt, []
    for step in met["where"] + [None]:
        if step is None:
            out.append(NOWHERE)
            continue
        stmt, k = step
        words = stmt.split()
        out.append(place(w, prompt, text.index(f". {stmt}.") + sum(len(x) + 1 for x in words[:k]), words[k]))
    return out if all(out) else None


def laid(w, prompt, path, met):
    """The chain of thought of a `both` question as its passes have it: -> (what each pass says,
    where each points, what each pass has to do). The places are None where the chain does not
    point: it has no step, or a word of it is not tokens of its own (a model that reads bytes).

    The chain starts with a pass of its own: it says the thing the question gives (`a is true`)
    and points at the first step; from there every pass says what it reads back and points at
    the next. Without that pass the first one had to look its own step up AND point at the
    next: after 3,000 steps (`exp-v22-point`, 17 November) its place was right 57-82% of the
    time where a later pass's was 94-97%, and a wrong place hands the next pass a wrong word.
    Now no step of the chain is looked up by attention at all."""
    spots = pointed(w, prompt, met) if path else None
    if spots:
        return [met["start"]] + path, spots, ["the thing the question gives, said"] + met["steps"]
    return path, spots, met["steps"]


def t_chain_and(w):
    prompt, answer, _, path, met = both(w)
    steps, spots, _ = laid(w, prompt, path, met)
    think(w, steps, spots=spots)
    return prompt, say(answer)


def before(w, form):
    """One lookup in the statements of `both`, of the kinds its chains need and nothing else
    asked for until 16 November: half of them read the word that stands before the word looked
    up. -> (prompt, answer, kind of question).

        form "gives"   what gives p?       the first thing of the rule that ends in p: `if d then
                                           p` -> d. "nothing" where no rule ends in p
        form "with"    what goes with x?   the other thing of the rule that needs two: `if p and
                                           x then y` -> p for x (it stands before) and x for p
                                           (it stands after). "nothing" where x is in no such rule

    A thing that follows from a rule with two things is not asked for with "gives" (two things
    give it). Three questions in ten are answered "nothing", so the rule has to be found: a
    thing asked for stands somewhere in the statements either way."""
    r = w.r
    while True:
        prompt = both(w)[0]
        body = prompt[:prompt.rindex(". is ")]  # the statements, and which thing is true
        rules = [(st[3:].split(" then ")[0].split(" and "), st.split(" then ")[1]) for st in body.split(". ") if st.startswith("if ")]
        things, ends = list(dict.fromkeys(x for need, y in rules for x in (*need, y))), {y for _, y in rules}
        none = r.random() < 0.3
        if form == "gives":
            found = [(y, need[0], "a rule ends in it") for need, y in rules if len(need) == 1]
            lost = [(x, "nothing", "no rule ends in it") for x in things if x not in ends]
        else:
            found = [(need[i], need[1 - i], f"the other thing stands {('after', 'before')[i]} it") for need, _ in rules if len(need) == 2 for i in (0, 1)]
            lost = [(x, "nothing", "it is in no rule with two things") for x in things if not any(x in need for need, _ in rules if len(need) == 2)]
        if lost if none else found:
            x, answer, kind = r.choice(lost if none else found)
            return f"{body}. what {'gives' if form == 'gives' else 'goes with'} {x}?", answer, kind


def answered(w, prompt, answer, form):
    """The pass of thought of a `before` question: it says the thing asked
    about and points at where the answer stands in the statements, or NOWHERE where the answer
    is "nothing"; the answer is then the word read back.

    Why. These two questions read a word BEFORE the word they look up, which attention learns
    last and worst: from scratch 6% and 18% after 12,000 steps (`exp-fresh-a2`); "what gives
    p?" is right 3-7% of the time at the first pass and 65-87% at the second in a model
    fine-tuned on it, and fell from 88% to 62-68% when the steps of a chain got their full
    weight (17 November). A place's key holds what follows it (`SLM.spots`), so the pointer
    finds d by the `then p` after it, as a chain of `both` now does (`pointed`).
    -> (steps, spots) for `think`, or None where the answer is not tokens of its own."""
    body, ask = prompt.rsplit(". what ", 1)
    x = ask.rstrip("?").split()[-1]
    if answer == "nothing":
        return [x], [NOWHERE]
    if form == "gives":
        stmt = f"if {answer} then {x}"
    else:
        stmt = next(st for st in body.split(". ") if st.startswith((f"if {answer} and {x} then ", f"if {x} and {answer} then ")))
    words = stmt.split()
    k = 1 if words[1] == answer else 3
    spot = place(w, prompt, (". " + prompt).index(". " + stmt + ".") + sum(len(v) + 1 for v in words[:k]), answer)
    return ([x], [spot]) if spot else None


def t_gives(w):
    prompt, answer, _ = before(w, "gives")
    if got := answered(w, prompt, answer, "gives"):
        think(w, got[0], spots=got[1])
    return prompt, say(answer)


def t_with(w):
    prompt, answer, _ = before(w, "with")
    if got := answered(w, prompt, answer, "with"):
        think(w, got[0], spots=got[1])
    return prompt, say(answer)


def t_order(w):
    """Who is biggest or smallest, from a shuffled list of neighbours."""
    r = w.r
    names = r.sample(w.open("word", NAMES), r.randint(3, 5))  # names[0] > names[1] > ...
    rel = [f"{a} > {b}" for a, b in zip(names, names[1:])]
    r.shuffle(rel)
    q, a = ("who is biggest?", names[0]) if r.random() < 0.5 else ("who is smallest?", names[-1])
    return f"{'. '.join(rel)}. {q}", say(a)


def bigger(w):
    """"is a > b?" from the shuffled neighbours of an order of 4 to 10 names, with those of a second,
    unrelated order among them. -> (prompt, answer, kind of question, path).

    It is a question about links, like `chain`: the path follows a down its order, name by name,
    as far as b ("yes") or the smallest ("no": b was never met). A "no" is asked backwards, b
    above a in the same order. Most are hard: a is bigger than someone and b smaller than
    someone, so from its two ends the question looks like a "yes" and only following the
    order tells; the easy ones are mostly redrawn (HARD).

    Until 16 November the order had 3 to 5 names, which left almost no hard "no": none with 3
    names, with 4 only the pair whose statement stands in the prompt the other way round. Models
    answered 96% of them and said the steps of half.

    A "yes" and a "no" take the same number of steps: the walk is 1 to n - 3 names long either
    way (the deeper of two draws), down to b or down to the smallest. In the first version a
    "yes" was a long walk and a "no" a short one (10% of the one-step questions were a "yes",
    87% of the five-step ones), and after 2,000 steps a model said the steps of 95% of the
    walks and answered 48% of the short "yes"s: it went by the length.

    Two names of different orders are never asked about: nothing says which is bigger, and "no"
    would be a guess."""
    r, pool = w.r, w.open("word", NAMES)
    while True:
        n, other = r.randint(4, 10), r.choice((0, 0, 2, 3, 4))
        names = r.sample(pool, n + other)
        runs = [run for run in (names[:n], names[n:]) if run]  # each: biggest first
        rel = [f"{a} > {b}" for run in runs for a, b in zip(run, run[1:])]
        r.shuffle(rel)
        nxt, run, yes = {a: b for run in runs for a, b in zip(run, run[1:])}, names[:n], r.random() < 0.5
        deep = min(STEPS, max(r.randint(1, n - 3) for _ in range(2)))  # steps of the walk, the deeper of two draws: long ones are the rare ones
        if yes:
            i = r.randrange(n - deep)
            j = i + deep
        else:  # b above a, and a `deep` names above the smallest; hard where b is not the biggest
            i = n - 1 - deep
            j = r.randrange(1, i) if r.random() < HARD else 0
        kind = f"yes, {j - i} steps" if yes else "no, hard" if 0 < j and i < n - 1 else "no"
        return f"{'. '.join(rel)}. is {run[i]} > {run[j]}?", yn(yes), kind, follow(nxt, run[i], run[j])


def t_bigger(w):
    prompt, answer, _, path = bigger(w)
    think(w, path)
    return prompt, say(answer)


DIGITS = (1, 2, 2, 3, 3, 3)  # small numbers are asked about too, but half the operands still have three digits


def operands(r):
    return r.randint(0, 10 ** r.choice(DIGITS) - 1), r.randint(0, 10 ** r.choice(DIGITS) - 1)


def asked(r, q):
    return r.choice((f"what is {q}?", f"{q} = ?", q))


def columns(w, prompt, a, b, op):
    """Give a sum or a difference its chains of thought and return the answer.

    The sum is worked from the right as on paper. A pass does two things: it says the digit of
    the column it has just read and what that column carries (or borrows), 0 or 1, and it
    points at the two digits of the next column in the prompt: the first number's, then the
    second's. Where a number has no digit in that column, its end of the stretch rests on the
    sign between the two numbers. (With both ends on the one digit there is, 205 - 3 read back
    at its hundreds exactly as 205 - 203 does: the second layout had that, found by the review
    of 16 November.) The next pass reads all of it back: the carry and the two digits are
    then in its hands, and what it has to say is worked out from them alone. The first pass has
    read nothing: it says the carry the sum starts with, 0, and points at the last digits. A
    difference that comes out negative is the larger number less the smaller, after the sign.

    A first layout (16 November, 2,000 steps on `v22`) had a pass say the digit of the column
    it pointed at in that same pass. The place was right 84-90% of the time and the digit 42%:
    what is pointed at comes back a pass later, so the pass had to find the two digits for
    itself as well, and answers fell from 85% to 50% on sums of three digits.

    The answer is written from the left, so each of its digits has a chain of its own: the
    columns from the right up to its own, whose digit is the last thing said. The first digit
    has to know how long the answer is, so its chain goes through every column; a sum that
    carries out of the last one gets a pass more that says the 1 (`10`); and where the top
    columns come to nothing (102 - 59) the chain steps back down, saying each digit again and
    pointing at its column, to the first one that is written. Whatever the case, the token is
    the digit of the last pass.

    An earlier chain (push 6: each digit thinking the digits after it, a token a pass, nothing
    read back) did nothing for arithmetic and was taken out."""
    sa, sb, at = str(a), str(b), prompt.index(f"{a} {op} {b}")
    x, y = (b, a) if op == "-" and a < b else (a, b)
    sign = place(w, prompt, at + len(sa) + 1, op)
    here = lambda s, start, j: place(w, prompt, start + len(s) - 1 - j, s[len(s) - 1 - j]) if j < len(s) else sign
    says, aims, digits, c = ["0"], [], [], 0  # pass i says says[i] and points at aims[i]; the digit of column j is said by pass j + 1
    for j in range(max(len(sa), len(sb))):
        t = x // 10 ** j % 10 + (-1 if op == "-" else 1) * (y // 10 ** j % 10 + c)
        d, c = t % 10, int(not 0 <= t <= 9)
        pa, pb = here(sa, at, j), here(sb, at + len(sa) + 3, j)
        says, aims, digits = says + [f"{d}{c}"], aims + [pa and pb and (pa[0], pb[1])], digits + [d]
    aims = aims + aims[-1:]  # the pass that has read the last column has no column left to point at, and stays on it
    if c:  # a sum can carry out of its last column
        says, aims, digits = says + ["10"], aims + aims[-1:], digits + [1]
    answer = str(a - b if op == "-" else a + b)
    written = len(answer.lstrip("-"))
    for q in range(written):
        down = range(len(digits) - 2, q - 1, -1) if q == written - 1 else ()  # the first digit: every column, then back down past the empty ones
        chain, where = (says + [f"{digits[j]}0" for j in down], aims + [aims[j] for j in down]) if down else (says[:q + 2], aims[:q + 2])
        think(w, chain, len(answer) - 1 - q, where)
    return answer


def t_add(w):
    """Sums, differences and products are tasks of their own (until 16 November they were three
    of the six kinds of `arith`): they are where arithmetic misses, and under one name with
    even / odd and comparisons the adaptive mix could not tell. Sums and differences think
    (`columns`); products do not."""
    a, b = operands(w.r)
    prompt = asked(w.r, f"{a} + {b}")
    return prompt, say(columns(w, prompt, a, b, "+"))


def t_sub(w):
    a, b = operands(w.r)
    prompt = asked(w.r, f"{a} - {b}")
    return prompt, say(columns(w, prompt, a, b, "-"))


def t_mul(w):
    a, b = w.r.randint(2, 99), w.r.randint(2, 9)
    return asked(w.r, f"{a} * {b}"), say(str(a * b))


def t_arith(w):
    """What is asked of numbers without working a sum out: the largest or smallest of a list,
    even or odd, which of two is bigger."""
    r = w.r
    k, (a, b) = r.randrange(3), operands(r)
    if k == 0:
        xs, f = [r.randint(0, 99) for _ in range(r.randint(3, 5))], r.choice((max, min))
        return f"{f.__name__} of {' '.join(map(str, xs))}", say(str(f(xs)))
    if k == 1:
        p = r.choice(("even", "odd"))
        return f"is {a} {p}?", say(yn((a % 2 == 0) == (p == "even")))
    op = r.choice("<>")
    return f"is {a} {op} {b}?", say(yn(a < b if op == "<" else a > b))


def t_str(w):
    """Letter-level work is done on strings that are no vocabulary words, in and out: a word is
    one token and the model is not asked to know how it is spelled."""
    r = w.r
    k = r.randrange(6)
    if k == 0:
        s = w.plain(3, 8, lambda s: s[::-1] not in w.tok)
        return f"reverse {s}", say(s[::-1])
    if k == 1:
        s = w.plain(3, 8)
        return f"upper {s}", say(s.upper())
    if k == 2:
        s = w.plain(3, 8)
        return f"length of {s}", say(str(len(s)))
    if k == 3:
        s, c = "".join(r.choice("123") for _ in range(r.randint(3, 9))), r.choice("123")
        return f"count {c} in {s}", say(str(s.count(c)))
    if k == 4:
        ws, end = [w.word() for _ in range(r.randint(3, 5))], r.choice(("first", "last"))
        return f"{end} of {' '.join(ws)}", say(ws[0] if end == "first" else ws[-1])
    a = w.plain(2, 5)
    b = w.plain(2, 5, lambda b: a + b not in w.tok)
    return f"join {a} and {b}", say(a + b)


def t_sort(w):
    """Alphabetical order, a task of its own (until 16 November one of the kinds of `str`). It is
    asked of pool words and of strings spelled in bytes: of a word the model has to know the
    spelling, which nothing else teaches it."""
    r = w.r
    ws = [r.choice(WORDS) if r.random() < 0.75 else w.plain(2, 6) for _ in range(r.randint(3, 5))]
    return f"sort {' '.join(ws)}", say(" ".join(sorted(ws)))


def deref(w, multi=False, alike=False):
    """Variables set to numbers or to earlier variables, then one of them asked for.
    -> (prompt, answer, how many variables the answer has to be followed through, path, the variable asked for).

    The path is the variables the asked one leads to, in order, ending at the one that holds the
    number. They have to fit in STEPS, a pass each: that is as far as the loop can go.

    A variable is one letter or one word (`World.open`); with `multi` it can also be two words
    or a string spelled in bytes (`World.things`), and the prompt is redrawn until it fits in
    ROOM tokens.

    With `alike` the number asked for has two digits and another number in the prompt starts
    with the same one (h=51 and l=56). Models said the first digit and went on with the second
    of either: every miss of theirs on these questions was that."""
    r, short, pool = w.r, w.open("word", LETTERS), w.open("word", WORDS)
    while True:
        n = r.randint(3, 10 if len(w.tok) else 6)
        names, val, hops, stmts, ref = w.things(n, lambda: r.choice(short), pool) if multi else r.sample(short, n), {}, {}, [], {}
        for i, v in enumerate(names):
            if i == 0 or r.random() < 0.3:
                val[v], hops[v] = num(r, 99), 0
                if alike and i and r.random() < 0.7:  # a number that starts as an earlier one does
                    val[v] = r.choice(sorted(set(val.values()) - {"0", val[v]} or {"1"}))[0] + r.choice("0123456789")
                stmts.append(f"{v}={val[v]}")
            else:
                u = names[i - 1] if r.random() < 0.5 else r.choice(names[:i])  # often the one before: long chains
                val[v], hops[v], ref[v] = val[u], hops[u] + 1, u
                stmts.append(f"{v}={u}")
        rival = lambda v: len(val[v]) == 2 and any(x != val[v] and x[0] == val[v][0] for x in val.values())
        near = [v for v in names if cost(w, follow(ref, v), multi) <= STEPS and (rival(v) or not alike)]
        if not near:
            continue
        q = max(near, key=hops.get) if r.random() < 0.5 else r.choice(near)
        prompt = f"{'. '.join(stmts)}. {q}?"
        if len(w.tok.enc(prompt)) <= ROOM:
            return prompt, val[q], f"{hops[q]:2d} hops", follow(ref, q), q


def t_deref(w, multi=False, alike=False):
    """Each digit of the number is found through the chain, so each has the chain as its thoughts:
    the second digit of a number is not what follows its first digit somewhere in the prompt."""
    prompt, answer, _, path, q = deref(w, multi, alike)
    spots = links(w, prompt, q, path, lambda a, b: f"{a}={b}") if multi else None  # with `multi` the chain points, as in `t_chain`
    for at in range(len(w.tok.enc(answer))):
        think(w, path, at, spots)
    return prompt, say(answer)


def t_deref_alike(w):
    return t_deref(w, w.r.random() < 0.3, True)


def t_deref_multi(w):
    return t_deref(w, True)


def t_if(w):
    r = w.r
    a, b, op = r.randint(0, 99), r.randint(0, 99), r.choice("<>")
    x, y = r.sample(w.open("word", WORDS), 2)
    return f"if {a} {op} {b} say {x} else say {y}", say(x if (a < b if op == "<" else a > b) else y)


# ---- plain English -------------------------------------------------------------------------

def cap(s):
    return s[0].upper() + s[1:]


def passage(w, apart=None):
    """A few plain sentences, written as stories are, then a question they answer:

        Tom has a red ball. The cat is under the bed. Lily likes cake. Who has the ball?  -> Tom

    Every sentence is about different people, things and animals, so the answer has to be found,
    and a "no" asks about something the passage says of another (is the ball blue, when the kite
    is), so it cannot be told from the words of the question alone. A thing given away belongs
    to whoever got it, and no longer to the one who had it.

    A yes / no question takes two steps, finding what the passage says and comparing it with
    what is asked, so its thoughts are what the passage says: the colour, the food, the place
    (its first and last word), the owner (after the giver, if it changed hands). A "who"
    question is answered with a name, which starts with <cap>: the name is found before the
    first token is said, so it is that token's thought. It comes after the thing asked about,
    which is where the passage has to be entered: who a sentence is about is written at its
    last word (a token sees only what came before it), and that is ready a pass later than the
    words themselves. So: the thing, (the giver,) the name, and then the answer. "Does Tom
    have the ball?" finds the owner the same way, so its thoughts start with the thing too
    (when they started with the name, it stayed at three in four right while "who has the
    ball?" went to nine in ten), and so do those of "is the ball red?" (the colour first:
    a guess between the colours when the ball's stands before it, after "has a").

    "What does Tom have?" reads the same sentence forwards. It is there for the sentence, not
    for the question: read forwards, the thing is found by its owner, which makes the model
    write the owner at the thing; models that were never asked had it there half the time.

    A passage leans towards one kind of sentence, so that several people like something or
    have something. "Who likes eggs?" asked of a passage with one such sentence is answered
    without looking at the eggs, and models learned just that (right every time with one
    candidate, at chance with two); most of those questions are redrawn (HARD).

    Three kinds of question have to be told apart from others of their kind by the thing asked
    about, and models answered each of them from something cheaper:

        who    "who has the ball?", "who likes eggs?" when several people have or like something:
               they named one of them
        color  "what color is the ball?" after "Tom has a red ball." and another colour: the
               colour stands before the thing, as the name does; they named one of the colours
        where  "where is the cow?" when two places start with the same word ("in the house",
               "in the car"): they said "in the" and went on with either

    Models did not start to learn the first at a few turns in a hundred, and learned it in a
    thousand steps once the turns were there. So each is a task of its own (`apart` names it;
    None comes back when the passage has no such question) and `passage` leaves them out: the
    mix can then give each the share it needs for as long as it needs it (`train.py --adapt`).
    A colour is found like a name, from the thing, so the thing is its thought as well, for
    every colour question (the question does not tell which way its sentence runs)."""
    r = w.r
    n = r.randint(2, 5)
    people = r.sample(w.open("name", PEOPLE) if r.random() < 0.75 else w.open("word", PEOPLE), n + 1)  # a name can be any word: 185 names are a list to learn
    things = r.sample(w.open("thing", THINGS), n)
    animals = [x for x in r.sample(w.open("thing", ANIMALS), 2 * n) if x not in things][:n]  # what is somewhere: an animal, or any thing
    far = w.open("thing", ())  # places: the task's own 20, or a preposition and any thing
    near = [x for x in r.sample(far, min(len(far), 3 * n)) if x not in things + animals][:n]
    colors, foods = r.sample(COLORS, n), r.sample(FOODS, n)
    spots = [f"{r.choice(PREPS)} the {x}" for x in near] if len(near) == n else r.sample(SPOTS, n)
    said, lean = [], {"who": r.choice((0, 2)), "color": 0, "where": 1}.get(apart, r.randrange(4))  # the kind of sentence it needs
    color, owner, where, likes = {}, {}, {}, {}  # what the passage says, by kind of fact
    gone = {}                                    # thing -> who gave it away
    for i in range(n):
        who, thing, k = cap(people[i]), things[i], lean if r.random() < 0.4 else r.randrange(4)
        if k == 0:
            said.append(f"{who} has {'an' if colors[i][0] in 'aeiou' else 'a'} {colors[i]} {thing}.")
            color[thing], owner[thing] = colors[i], who
        elif k == 1:
            said.append(f"The {animals[i]} is {spots[i]}.")
            where[animals[i]] = spots[i]
        elif k == 2:
            said.append(f"{who} likes {foods[i]}.")
            likes[who] = foods[i]
        else:
            said.append(f"The {thing} is {colors[i]}.")
            color[thing] = colors[i]
    if owner and r.random() < 0.3:  # it changes hands: the last sentence about it counts
        thing = r.choice(sorted(owner))
        said.append(f"{owner[thing]} gave the {thing} to {cap(people[n])}.")
        gone[thing], owner[thing] = owner[thing], cap(people[n])
    hands = {t: ([gone[t].lower()] if t in gone else []) + [p.lower()] for t, p in owner.items()}  # who had it, in turn
    alike = lambda a: sum(s.split()[0] == where[a].split()[0] for s in where.values()) > 1
    wh = [("color" if t in owner and len(color) > 1 else "", f"what color is the {t}?", c, [t]) for t, c in color.items()]  # (task, question, answer, thoughts)
    wh += [("who" if len(owner) > 1 else "", f"who has the {t}?", p, [t] + hands[t]) for t, p in owner.items()]
    wh += [("who" if len(likes) > 1 else "", f"who likes {f}?", p, [f, p.lower()]) for p, f in likes.items()]
    wh += [("where" if alike(a) else "", f"where is the {a}?", s, []) for a, s in where.items()]
    wh += [("", f"what does {p} have?", t, []) for t, p in owner.items()] + [("", f"what does {p} like?", f, []) for p, f in likes.items()]
    mine = [x for x in wh if x[0] == (apart or "")]
    if apart:
        if not mine:
            return None
        _, q, a, steps = r.choice(mine)
    elif mine and r.random() < 0.6:
        while True:
            _, q, a, steps = r.choice(mine)
            if not (q.startswith("who") and r.random() < HARD):  # a "who" with one candidate
                break
    else:  # yes or no: half are true; a false one borrows what is said of another where it can
        facts, ask, pool = r.choice([(d, ask, pool) for d, ask, pool in (
            (color, "is the {0} {1}?", COLORS), (owner, "does {1} have the {0}?", [cap(x) for x in people]),
            (where, "is the {0} {1}?", spots), (likes, "does {0} like {1}?", FOODS)) if d])
        key = r.choice(sorted(facts))
        others = sorted(set(facts.values()) - {facts[key]}) or sorted(set(pool) - {facts[key]})
        if facts is owner and key in gone and r.random() < 0.7:
            others = [gone[key]]
        q, a = (ask.format(key, facts[key]), "yes") if r.random() < 0.5 else (ask.format(key, r.choice(others)), "no")
        steps = [key] + hands[key] if facts is owner else [key, facts[key]] if facts is color else facts[key].split()[::2] if facts is where else [facts[key]]
    think(w, steps)
    return " ".join(said) + " " + (cap(q) if r.random() < 0.5 else q), say(a)


def t_passage(w):
    return passage(w)


def t_apart(kind):
    """The task of passages that hold a question of this kind (see `passage`)."""
    def task(w):
        while True:
            out = passage(w, kind)
            if out:
                return out
    return task


t_who, t_color, t_where = t_apart("who"), t_apart("color"), t_apart("where")


# ---- file tools ----------------------------------------------------------------------------

def t_write(w):
    r = w.r
    f = w.fresh() if r.random() < 0.7 else w.some(0)
    s = num(r) if r.random() < 0.25 else w.line()

    def policy(env):
        env.write(f, s)
        return "done"
    return r.choice((f'write "{s}" to {f}', f'save "{s}" in {f}', f'put "{s}" in {f}')), policy


def t_read(w):
    f = w.some()
    return w.r.choice((f"read {f}", f"show {f}", f"what is in {f}?")), reader(f, lambda t: t)


def t_append(w):
    r = w.r
    f, s = w.some(0.3), w.line(1, 2)
    if len(w.fs.files.get(f, "")) + len(s) >= MAX_TEXT:
        return None

    def policy(env):
        env.append(f, s)
        return "done"
    return r.choice((f'append "{s}" to {f}', f'add "{s}" to {f}')), policy


def t_ls(w):
    return (w.r.choice(("list files", "ls", "what files are there?")),
            lambda env: " ".join(env.ls()) or "none")


def t_exists(w):
    """Half the files asked for are missing, and most of those are named like one that is there
    (notes1.txt beside notes.txt), so the whole name has to match, not its first word.

    It thinks after the listing has come back, in two lookups. The first pass says the asked
    name's first word and what follows it (a digit, or the dot) and points at those two tokens
    in the question. The second, with both read back, looks for exactly them in the listing:
    it says them again and points at them where they are, and at nothing where the name is not
    listed. The answer is then whether the pointer found a place: no judgement of a pass's
    state (is exactly this name listed?), which models did not learn, but a match the pointer
    makes or does not, against its place for "nowhere" (`SLM.nulls`). From scratch after
    14,000 steps: 100% of 82 turns, look-alikes listed or not (`exp-fresh-all-g0`, 17 November).

    What came before. Without thoughts the turn has one pass for both lookups, and `v22`
    matched the first word alone: a missing file with a look-alike listed was answered 58%
    right (chance), every other kind 77-100% (`runs/v22/exists-why.txt`), and 2,000 steps or
    every pass forced did not move it. A pass for every listed file that starts as the asked
    one does, in the listing's order: 60% and 44% of the questions that a model without it
    answered 76%, since finding the next look-alike in order is no single lookup and the asked
    name was never in hand to compare with. The two lookups with the second pass left out
    where the name is not listed, or with a pointer that had no "nowhere": 70% against 81%,
    and then 100% of the missing files with 51-54% of the listed ones, until the gate that
    says whether a pass points left that to the pointer (`SLM.loss`).

    Four times in ten another file named like the asked one is there as well, as if the user had
    just made it: otherwise a listed file that starts as the asked one does is the asked one
    two times in three, and that is all a model need look for."""
    r, f, stem = w.r, w.some(0.5), lambda name: name[:-4].rstrip("123")
    if f not in w.fs.files and w.fs.files and r.random() < 0.7:
        near = [stem(g) + d + ".txt" for g in [r.choice(sorted(w.fs.files))] for d in ("", "1", "2", "3") if stem(g) + d + ".txt" not in w.fs.files]
        f = r.choice(near) if near else f
    kin = [stem(f) + d + ".txt" for d in ("", "1", "2", "3") if stem(f) + d + ".txt" not in (*w.fs.files, f)]
    if kin and r.random() < 0.4:
        w.fs.files[r.choice(kin)] = w.content()

    def policy(env):
        names = env.ls()
        head, there = f[:len(stem(f)) + 1], " ".join(names)
        found = env.spot(f" {there} ".index(f" {f} "), head) if f in names else NOWHERE  # the pass that looks for the name is there either way
        env.think([head, head], spots=[env.asked(prompt, len(prompt) - len(f) - 1, head), found])
        return yn(f in names)
    prompt = f"is there a file {f}?"
    return prompt, policy


def t_copy(w):
    a, b = w.some(), w.fresh()
    return w.r.choice((f"copy {a} to {b}", f"duplicate {a} as {b}")), through(a, b, lambda t: t)


def t_xform(w):
    a, b = w.some(), w.fresh()
    prompt, fn = w.r.choice((
        (f"reverse lines of {a} into {b}", lambda t: "\n".join(t.split("\n")[::-1])),
        (f"first line of {a} into {b}", lambda t: t.split("\n")[0]),
        (f"last line of {a} into {b}", lambda t: t.split("\n")[-1]),
    ))
    return prompt, through(a, b, fn)


def t_fileq(w):
    r = w.r
    f = w.some()
    words = w.fs.files.get(f, "").split()
    k = r.randrange(4)
    if k == 0:
        return f"how many lines in {f}?", reader(f, lambda t: str(t.count("\n") + 1))
    if k == 1:
        return f"first line of {f}?", reader(f, lambda t: t.split("\n")[0])
    if k == 2:
        return f"last line of {f}?", reader(f, lambda t: t.split("\n")[-1])
    wd = r.choice(words) if words and r.random() < 0.5 else w.word()
    return f"does {f} contain {wd}?", reader(f, lambda t: yn(wd in t.split()))


def t_numq(w):
    r = w.r
    (f,), n, op = w.numfiles(1), r.randint(0, 999), r.choice("<>")
    return (f"is the number in {f} {op} {n}?",
            reader(f, lambda t: yn(int(t) < n if op == "<" else int(t) > n)))


def t_sum(w):
    a, b = w.numfiles(2)
    c = w.fresh() if w.r.random() < 0.5 else None

    def policy(env):
        total = str(int(env.read(a)) + int(env.read(b)))
        if c is None:
            return total
        env.write(c, total)
        return "done"
    return f"add {a} and {b}" + (f" into {c}" if c else ""), policy


def t_cond(w):
    r = w.r
    f = w.old()
    if f is None:
        return None
    wd = r.choice(w.fs.files[f].split()) if r.random() < 0.5 else w.word()
    (x, y), g = r.sample(w.open("word", WORDS), 2), w.fresh()

    def policy(env):
        env.write(g, x if wd in env.read(f).split() else y)
        return "done"
    return f'if {f} has {wd} write "{x}" to {g} else "{y}"', policy


def t_concat(w):
    if len(w.fs.files) < 2:
        return None
    (a, b), c = w.r.sample(sorted(w.fs.files), 2), w.fresh()
    if len(w.fs.files[a]) + len(w.fs.files[b]) >= MAX_TEXT:
        return None

    def policy(env):
        env.write(c, env.read(a) + "\n" + env.read(b))
        return "done"
    return f"join {a} and {b} into {c}", policy


def t_solve(w):
    f = w.fresh()
    s, ans = expr(w.r, 2)
    w.fs.files[f] = s  # appears between turns, as if the user had just saved it
    return f"solve {f}", reader(f, lambda t: ans)


def t_evalto(w):
    f = w.fresh()
    s, ans = expr(w.r, 2)

    def policy(env):
        env.write(f, ans)
        return "done"
    return f"eval {s} and write it to {f}", policy


# ---- memory --------------------------------------------------------------------------------

def fact_key(w):
    return f"{w.r.choice(w.open('name', NAMES))} {w.attr()}"


def lookup(w, key):
    """Expert for a question about a fact: answer from memory if it is there (the user stated it,
    or its entry is loaded); otherwise ask the harness for the headword's entry first."""
    head, attr = key.split()

    def policy(env):
        in_memory = key in w.facts or (head in w.loaded and attr in w.library[head])
        if not in_memory and not env.load(head):
            return "unknown"
        return w.facts.get(key) or w.library.get(head, {}).get(attr, "unknown")
    return policy


def ask(r, key):
    return r.choice((f"what is {key}?", f"recall {key}", f"{key}?"))


def t_remember(w):
    r = w.r
    k = r.choice(sorted(w.facts)) if w.facts and r.random() < 0.3 else fact_key(w)  # 30%: an update
    head, attr = k.split()
    if attr in w.library.get(head, {}):
        return None  # the user never contradicts the library
    w.facts[k], w.touch = w.value(attr), k
    v = w.facts[k]
    return r.choice((f"remember {k} is {v}", f"note: {k} is {v}", f"{k} is {v}. remember it")), say("ok")


def t_recall(w):
    r = w.r
    if w.facts and r.random() < 0.9:
        k = w.touch = w.fact()
    elif w.facts or r.random() < 0.2:
        k = fact_key(w)  # usually never stated
    else:
        return None
    return ask(r, k), lookup(w, k)


def t_lookup(w):
    """A question about a library entry. The model has to load the entry unless it already did."""
    r = w.r
    if not w.library:
        return None
    unloaded = sorted(set(w.library) - w.loaded)
    head = r.choice(unloaded) if unloaded and r.random() < 0.6 else r.choice(sorted(w.library))
    attr = r.choice(sorted(w.library[head])) if r.random() < 0.85 else w.attr()
    k = f"{head} {attr}"
    if k in w.facts:
        return None
    w.kind = "lookup/miss" if attr not in w.library[head] else "lookup/again" if head in w.loaded else "lookup"
    return ask(r, k), lookup(w, k)


def t_recall_write(w):
    if not w.facts:
        return None
    k = w.touch = w.fact()
    f, v = w.fresh(), w.facts[k]

    def policy(env):
        env.write(f, v)
        return "done"
    return w.r.choice((f"write {k} to {f}", f"save {k} in {f}")), policy


TASKS = [  # (name, generator, sampling weight)
    ("bool", t_bool, 4), ("chain", t_chain, 8), ("order", t_order, 2), ("bigger", t_bigger, 3), ("arith", t_arith, 2),
    ("add", t_add, 1), ("sub", t_sub, 1), ("mul", t_mul, 1), ("str", t_str, 4), ("sort", t_sort, 1),
    ("deref", t_deref, 6), ("if", t_if, 2), ("chain_multi", t_chain_multi, 4), ("deref_multi", t_deref_multi, 3), ("deref_alike", t_deref_alike, 4),
    ("chain_and", t_chain_and, 6), ("gives", t_gives, 3), ("with", t_with, 3),
    ("passage", t_passage, 10), ("who", t_who, 8), ("color", t_color, 6), ("where", t_where, 6),
    ("write", t_write, 6), ("read", t_read, 6), ("append", t_append, 4), ("ls", t_ls, 2),
    ("exists", t_exists, 2), ("copy", t_copy, 4), ("xform", t_xform, 4), ("fileq", t_fileq, 5),
    ("numq", t_numq, 2), ("sum", t_sum, 2), ("cond", t_cond, 3), ("concat", t_concat, 3),
    ("solve", t_solve, 3), ("evalto", t_evalto, 3),
    ("remember", t_remember, 8), ("recall", t_recall, 16), ("recall_write", t_recall_write, 5),
    ("lookup", t_lookup, 14),
]
CUM = list(accumulate(t[2] for t in TASKS))
# What training draws more of than the weights above (`train.py`, where --boost adds to these or changes one). The evaluation
# sets keep the weights above, so scores stay comparable from model to model. These are the chains: a model learns to say a
# chain whole only where it sees enough of them, and by their answers alone they look learned long before they are.
BOOST = {"chain_multi": 12, "deref_multi": 9, "chain_and": 24, "gives": 6, "with": 6}


def boosted(weights):
    """Cumulative sampling weights with some tasks' weights replaced, as in {"chain": 24}: training
    can see more of a task than the standard mix that evaluation uses."""
    assert set(weights) <= {t[0] for t in TASKS}, weights
    return list(accumulate(weights.get(name, w) for name, _, w in TASKS))
REMEMBER = [t[0] for t in TASKS].index("remember")
# Every name a turn can be filed under. "/far": the fact has left the attention window.
# "lookup/again": the entry is already loaded. "lookup/miss": the entry lacks the attribute.
# "story": text from a corpus rather than a task (see stories.py).
KINDS = [t[0] for t in TASKS] + ["recall/far", "recall_write/far", "lookup/again", "lookup/miss", "story"]
OVERLAY_ONLY = [KINDS.index(k) for k in ("recall/far", "recall_write/far", "lookup", "lookup/again")]


def task_name(tid):
    return KINDS[tid]


@dataclass
class Turn:
    tid: int
    prompt: str
    answer: str
    toks: list
    mask: list        # 1 where the model must produce the token
    fs_before: dict   # files when the prompt arrives
    fs_after: dict    # files once the expert has finished
    loads: list       # (entry, offset into toks of the <end> from which it is in memory)
    trace: dict = field(default_factory=dict)  # token of the answer -> its chain of thought: what the passes before it is said should say
    spots: dict = field(default_factory=dict)  # token of the answer -> the (first, last) token of the turn each pass points at
    start: int = 0    # where the answer starts in toks: after the prompt and, in a turn with tool calls, after the last result


@dataclass
class Conv:
    turns: list
    sheets: dict      # headword -> fact sheet, for every entry the harness could load
    loads: dict       # headword -> position of the <end> from which that entry is in memory
    tok: Vocab = BYTES  # the vocabulary the turns are encoded in


def build_turn(w, i, pos, chunk):
    name, fn, _ = TASKS[i]
    w.touch = w.kind = None
    w.trace, w.spots = {}, {}
    w.tidy()
    out = fn(w)
    if out is None:
        return None
    prompt, policy = out
    head = [USER] + w.tok.enc(prompt) + [ASST]
    before, env = dict(w.fs.files), Rec(w, len(head))
    answer = policy(env)
    tail, start = w.tok.enc(answer) + [EOT], len(head) + len(env.toks)
    spots = {at: tuple((i + 1, j + 1) if i >= 0 else NOWHERE for i, j in spots) for at, spots in w.spots.items()}  # the prompt starts after <user>
    for at, chain in env.trace.items():  # thoughts made after the calls; a pass can only point inside its attention window
        if at not in env.spots or start + at - min(i for i, _ in env.spots[at]) <= ROOM:
            w.trace[at] = chain
            spots.update({at: env.spots[at]} if at in env.spots else {})
    if w.touch is not None:
        if name.startswith("recall") and w.touch in w.seen:
            # far: every earlier mention sits before the previous chunk, out of attention's reach
            if w.seen[w.touch] // chunk < (pos + len(head)) // chunk - 1:
                name += "/far"
        w.seen[w.touch] = pos + len(head) + len(env.toks) + len(tail) - 1
    return Turn(KINDS.index(w.kind or name), prompt, answer, head + env.toks + tail,
                [0] * len(head) + env.mask + [1] * len(tail), before, dict(w.fs.files),
                [(entry, len(head) + at) for entry, at in env.loads], w.trace, spots, start)


def conversation(r, max_len, chunk, tok=BYTES, cum=CUM):
    """Turns sharing one world, encoded in vocabulary `tok`, sized to fit max_len tokens including <bos>.
    `cum`: cumulative task sampling weights (see `boosted`)."""
    w, turns, n, misses, last = World(r, r.randint(0, max(2, max_len // 256)), tok), [], 1, 0, None
    loads = {}
    while misses < 3:
        i = r.choices(range(len(TASKS)), cum_weights=cum)[0]
        if last == REMEMBER and r.random() < 0.5:
            i = REMEMBER  # facts often arrive in runs, which loads the memory densely
        saved = dict(w.fs.files), dict(w.facts), dict(w.seen), set(w.loaded)
        turn = build_turn(w, i, n, chunk)
        if turn is None or n + len(turn.toks) > max_len:
            w.fs.files, w.facts, w.seen, w.loaded = saved
            misses += turn is not None
            continue
        turns.append(turn)
        loads.update((entry, n + at) for entry, at in turn.loads)
        n, last = n + len(turn.toks), i
    sheets = {head: "\n".join(f"{head} {a} is {v}" for a, v in entry.items()) for head, entry in w.library.items()}
    return Conv(turns, sheets, loads, tok)


def pack(conv, max_len):
    """-> int16 array (4 + STEPS * (SLOTS + POINT), max_len): tokens, loss mask, task id, turn
    number (0 = <bos>/padding), then SLOTS rows per loop pass before the last: the thought that
    pass should say for the token at that position, a token per slot, -1 where there is none (in
    the first slot: where the pass should just say the token); then POINT rows per pass: the
    positions of the first and last token the pass should point at, -1 where it does not point,
    -2 where a pass of a chain that points should point at nothing (NOWHERE)."""
    rows, thoughts = [[BOS], [0], [0], [0]], np.full((STEPS, SLOTS, max_len), -1, np.int16)
    points = np.full((STEPS, POINT, max_len), -1, np.int16)
    for j, t in enumerate(conv.turns, 1):
        for at, chain in t.trace.items():  # a chain belongs to one token of the answer, counted from its first
            for r, item in enumerate(chain):
                thoughts[r, :len(item), len(rows[0]) + (t.start or t.mask.index(1)) + at] = item
        for at, spots in t.spots.items():
            for r, (i, k) in enumerate(spots):
                if i >= 0:
                    points[r, :, len(rows[0]) + (t.start or t.mask.index(1)) + at] = len(rows[0]) + i, len(rows[0]) + k
                else:  # NOWHERE: the pass says its step and points at nothing, which a pointer with a place for it is scored on
                    points[r, :, len(rows[0]) + (t.start or t.mask.index(1)) + at] = -2
        rows[0] += t.toks
        rows[1] += t.mask
        rows[2] += [t.tid] * len(t.toks)
        rows[3] += [j] * len(t.toks)
    out = np.zeros((4 + STEPS * (SLOTS + POINT), max_len), np.int16)
    out[0] = PAD
    out[:4, :len(rows[0])] = rows
    out[4:4 + STEPS * SLOTS], out[4 + STEPS * SLOTS:] = thoughts.reshape(-1, max_len), points.reshape(-1, max_len)
    return out


def unpack(conv):
    """The thoughts of a packed batch (N, rows, T) -> (N, STEPS, SLOTS, T) tokens, (N, STEPS, POINT, T) positions."""
    k = 4 + STEPS * SLOTS
    return conv[:, 4:k].unflatten(1, (STEPS, SLOTS)), conv[:, k:].unflatten(1, (STEPS, POINT))


def pack_sheets(texts, chunk, tok=BYTES):
    """Fact sheets as the model reads them: <bos>, the text, then padding to a whole number of
    chunks, the same for all. -> int16 (len(texts), n * chunk)."""
    rows = [[BOS] + tok.enc(text) for text in texts]
    out = np.full((len(rows), -(-max(map(len, rows), default=1) // chunk) * chunk), PAD, np.int16)
    for j, row in enumerate(rows):
        out[j, :len(row)] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--dump", help="write conversations to this JSONL file instead of printing")
    ap.add_argument("--words", help="word list to encode with (one word per line); bytes only without it")
    a = ap.parse_args()
    tok = Vocab(open(a.words).read().split()) if a.words else BYTES
    dec = tok.dec
    out = open(a.dump, "w") if a.dump else None
    for i in range(a.n):
        conv = conversation(random.Random(f"{a.seed}-{i}"), a.len, a.chunk, tok)
        if out:
            turns = [{"task": task_name(t.tid), "prompt": t.prompt, "answer": t.answer, "trace": dec(t.toks)}
                     for t in conv.turns]
            out.write(json.dumps({"entries": conv.sheets, "turns": turns}) + "\n")
            continue
        print(f"=== conversation {i}: {len(conv.turns)} turns, {1 + sum(len(t.toks) for t in conv.turns)} tokens")
        for head, text in conv.sheets.items():
            print(f"(entry {head}) {text!r}")
        for t in conv.turns:
            print(f"[{task_name(t.tid)}] {dec(t.toks)!r}")


if __name__ == "__main__":
    main()
