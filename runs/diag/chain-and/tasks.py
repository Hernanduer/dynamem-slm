"""Synthetic curriculum: logic, file-tool use, conversational memory, and looking facts up.

Each task returns (prompt, policy). The policy is a scripted expert that acts through the real
harness tools; the recorded trace is the training target. A conversation is a run of turns that
share one world (files, stated facts, and a library of loadable entries), so later turns can
depend on earlier ones. Every fact is random, so the only thing worth learning is the procedure.

A task can also give its answer a chain of thought (`think`): what the model's loop should arrive
at pass by pass before it says the answer. Questions about links (`chain`, `deref`) do, one link
a pass; see the loss in model.py. Their `_multi` variants ask the same of things that take
several tokens to name, so that following a link does not depend on a name being one token.
`chain_and` has rules that need two things (`if a and p then b`): a step is taken only where
the second is true as well.

    python -m slm.tasks --n 2            # print sample conversations
    python -m slm.tasks --dump out.jsonl --n 1000
"""
import argparse
import json
import os
import random
from dataclasses import dataclass, field
from itertools import accumulate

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
MAX_FILES = 8  # and the world stays this small however long the conversation runs
# A test switch for `both` (the environment's SLM_AND). "plain": a second thing is said or it is not, none is worked out.
# "named": the same questions, and the chain of thought names a rule's second thing in a pass of its own before the
# pass that takes the rule (or does not): checking it is then a lookup of the thought just read back.
AND = os.environ.get("SLM_AND", "")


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
            head = r.choice(NAMES) if r.random() < 0.4 else self.word()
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

    def things(self, n, short):
        """n different names for the things a question about links is about. Each is `short()`
        (one token), a pair of pool words (two), or a string that is no word (spelled in bytes);
        one in seven is long (three words, or five to eight bytes).
        Two names may start alike, so the first token does not always tell them apart; and half
        the long ones start as an earlier name does for two tokens, so that the two tokens a pass
        can say do not tell them apart either: only where the name stands does (`think`)."""
        r, out, ok = self.r, {}, lambda s: s not in ("if", "is", "then", "true")
        while len(out) < n:
            k, like = r.random(), [x for x in out if len(self.tok.enc(x)) > 1]
            if k < 0.85:
                name = short() if k < 0.35 else " ".join(r.sample(WORDS, 2)) if k < 0.6 else self.plain(2, 4, ok)
            elif like and r.random() < 0.5:  # long, and like an earlier name for its first two tokens
                was = r.choice(like)
                name = " ".join(was.split()[:2] + [r.choice(WORDS)]) if " " in was else was[:2] + self.plain(3, 6, ok)
                if name in self.tok or len(self.tok.enc(name)) < 3:
                    continue
            else:
                name = " ".join(r.sample(WORDS, 3)) if k < 0.92 else self.plain(5, 8, ok)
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

    def __init__(self, w):
        self.w, self.fs, self.toks, self.mask = w, w.fs, [], []
        self.loads = []  # (entry, offset of the <end> from which it is in memory)

    def _record(self, op, args, ok, text):
        result = [RES if ok else ERR] + self.w.tok.enc(text) + [END]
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

    An atom is one pool word; with `multi` it can also be two words or a string spelled in bytes
    (`World.things`), and the prompt is redrawn until it fits in ROOM tokens.
    """
    r = w.r
    while True:
        n = r.randint(3, 10 if len(w.tok) else 4)
        extra = r.randint(2, 4 if len(w.tok) else 2)
        atoms = w.things(n + extra, lambda: r.choice(WORDS)) if multi else r.sample(WORDS, n + extra)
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
    then b`). Whether it is true stands among the rules, in any order: `p is true` (said); or it
    follows from something that is, `if d then p. d is true` (worked out); or nothing says so
    (missing); or `if d then p` stands there and d is not true (idle).

    The path is what follows from a, a step at a time, up to b or to where it stops: the end of
    its run, or a rule whose second thing is not true. A second thing that is worked out is a
    step of its own, before the step it allows. As in `chain`, only questions whose path the
    loop has passes for are asked.

    "yes" needs every rule on the way to hold. Half the "no"s are blocked: the rules link a to b
    and one on the way lacks its second thing, so from its two ends and from its links the
    question is a "yes", and only checking the second thing tells: following the links alone is
    right three times in four, and gets none of these. The others are the "no"s of `chain`, the
    easy ones mostly redrawn (HARD).

    what the path met: {"two": rules with a second thing it took, "worked": second things it
    worked out, "block": how the rule that stopped it lacks its second thing (None: no such
    rule), "after": of the second things said, how many are said after their rule, "steps": what
    each step of the path takes, "end": why the path ends where it does}.
    """
    r = w.r
    while True:
        n, extra = r.randint(3, 9 if len(w.tok) else 4), r.randint(2, 3 if len(w.tok) else 2)
        pool = r.sample(WORDS, len(WORDS))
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
                true = x != stop and (x in way[:way.index(stop) if stop else None] or r.random() < 0.65)
                p, how = next(fresh), r.choice(("said", "said", "worked") if true else ("missing", "idle"))
                how = how if not AND else "said" if true else "missing"
                second[x], rule[x] = (p, how), r.choice((f"if {x} and {p} then {y}", f"if {p} and {x} then {y}"))
                stmts.append(rule[x])
                if how == "said":
                    stmts.append(f"{p} is true")
                elif how != "missing":
                    d = next(fresh)
                    stmts += [f"if {d} then {p}"] + [f"{d} is true"] * (how == "worked")
            r.shuffle(stmts)
            path, at, met, named = [], a, {"two": 0, "worked": 0, "block": None, "after": 0, "steps": [], "long": 0}, AND == "named"
            while at in nxt and at != b:
                p, how = second.get(at, (None, None))
                met["long"] += 1 + bool(how)
                if how and named:
                    path.append(p)
                    met["steps"].append("the second thing of the next rule, named")
                if how in ("missing", "idle"):
                    met["block"] = how
                    break
                after = how == "said" and stmts.index(rule[at]) < stmts.index(f"{p} is true")
                if how:
                    path += [p] * (how == "worked")
                    met["two"], met["worked"], met["after"] = met["two"] + 1, met["worked"] + (how == "worked"), met["after"] + after
                met["steps"] += ["the second thing of the next rule, worked out", "a rule whose second thing was just worked out"] if how == "worked" else \
                    [(("a rule whose second thing is said, after it" if after else "a rule whose second thing is said, before it") +
                      ", and was just named" * named) if how else "a plain rule"]
                at = nxt[at]
                path.append(at)
            met["end"] = "yes: the asked thing is reached" if at == b else "no: no rule goes on from here" if at not in nxt else \
                ("no: the next rule's second thing is nowhere said" + ", and was just named" * named) if met["block"] == "missing" else \
                "no: the next rule's second thing would follow from something not true"
            if AND and met["long"] > STEPS:  # the same questions whichever way the chain is thought
                continue
            if cost(w, path) <= STEPS:
                break
        else:
            continue
        kind += ", hard" * hard
        prompt = f"{'. '.join(stmts)}. {a} is true. is {b} true?"
        if len(w.tok.enc(prompt)) <= ROOM:
            return prompt, yn(want == "yes"), kind, path, met


def t_chain_and(w):
    prompt, answer, _, path, _ = both(w)
    think(w, path)
    return prompt, say(answer)


def t_order(w):
    """Who is bigger, from a shuffled list of neighbours. "is a > b" is a question about links,
    like `chain`: its thoughts follow a down the order, as far as b or the smallest. Half are
    "no", and where the order is long enough most of those have ends that look like a "yes"
    (a is bigger than someone, b smaller than someone)."""
    r = w.r
    names = r.sample(NAMES, r.randint(3, 5))  # names[0] > names[1] > ...
    rel = [f"{a} > {b}" for a, b in zip(names, names[1:])]
    r.shuffle(rel)
    k = r.random()
    if k < 0.3:
        q, a = "who is biggest?", names[0]
    elif k < 0.6:
        q, a = "who is smallest?", names[-1]
    else:
        n, yes = len(names), r.random() < 0.5
        pairs = [(i, j) for i in range(n) for j in range(n) if (i < j) == yes and i != j and (not yes or j - i <= STEPS)]
        hard = [(i, j) for i, j in pairs if not yes and i < n - 1 and j > 0]
        i, j = r.choice(hard if hard and r.random() < HARD else pairs)
        think(w, follow(dict(zip(names, names[1:])), names[i], names[j]))
        q, a = f"is {names[i]} > {names[j]}?", yn(yes)
    return f"{'. '.join(rel)}. {q}", say(a)


def t_arith(w):
    """No chain of thought here. One was tried (each digit thinking the digits after it, as sums
    are done on paper) and did nothing: what arithmetic lacked was examples."""
    r = w.r
    digits = (1, 2, 2, 3, 3, 3)  # small sums are asked too, but half the operands still have three digits
    k, a, b = r.randrange(6), r.randint(0, 10 ** r.choice(digits) - 1), r.randint(0, 10 ** r.choice(digits) - 1)
    if k == 0:
        q, ans = f"{a} + {b}", a + b
    elif k == 1:
        q, ans = f"{a} - {b}", a - b
    elif k == 2:
        a, b = r.randint(2, 99), r.randint(2, 9)
        q, ans = f"{a} * {b}", a * b
    elif k == 3:
        xs, f = [r.randint(0, 99) for _ in range(r.randint(3, 5))], r.choice((max, min))
        return f"{f.__name__} of {' '.join(map(str, xs))}", say(str(f(xs)))
    elif k == 4:
        p = r.choice(("even", "odd"))
        return f"is {a} {p}?", say(yn((a % 2 == 0) == (p == "even")))
    else:
        op = r.choice("<>")
        return f"is {a} {op} {b}?", say(yn(a < b if op == "<" else a > b))
    return r.choice((f"what is {q}?", f"{q} = ?", q)), say(str(ans))


def t_str(w):
    """Letter-level work is done on strings that are no vocabulary words, in and out: a word is
    one token and the model is not asked to know how it is spelled."""
    r = w.r
    k = r.randrange(7)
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
    n = r.randint(3, 5)
    if k == 4:  # alphabetical order is only asked of the pool words
        ws = [r.choice(WORDS) if r.random() < 0.75 else w.plain(2, 6) for _ in range(n)]
        return f"sort {' '.join(ws)}", say(" ".join(sorted(ws)))
    if k == 5:
        ws, end = [w.word() for _ in range(n)], r.choice(("first", "last"))
        return f"{end} of {' '.join(ws)}", say(ws[0] if end == "first" else ws[-1])
    a = w.plain(2, 5)
    b = w.plain(2, 5, lambda b: a + b not in w.tok)
    return f"join {a} and {b}", say(a + b)


def deref(w, multi=False, alike=False):
    """Variables set to numbers or to earlier variables, then one of them asked for.
    -> (prompt, answer, how many variables the answer has to be followed through, path, the variable asked for).

    The path is the variables the asked one leads to, in order, ending at the one that holds the
    number. They have to fit in STEPS, a pass each: that is as far as the loop can go.

    A variable is one letter; with `multi` it can also be two words or a string spelled in bytes
    (`World.things`), and the prompt is redrawn until it fits in ROOM tokens.

    With `alike` the number asked for has two digits and another number in the prompt starts
    with the same one (h=51 and l=56). Models said the first digit and went on with the second
    of either: every miss of theirs on these questions was that."""
    r = w.r
    while True:
        n = r.randint(3, 10 if len(w.tok) else 6)
        names, val, hops, stmts, ref = w.things(n, lambda: r.choice(LETTERS)) if multi else r.sample(LETTERS, n), {}, {}, [], {}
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
    x, y = r.sample(WORDS, 2)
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
    people, things, animals = r.sample(PEOPLE, n + 1), r.sample(THINGS, n), r.sample(ANIMALS, n)
    colors, spots, foods = r.sample(COLORS, n), r.sample(SPOTS, n), r.sample(FOODS, n)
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
            (color, "is the {0} {1}?", COLORS), (owner, "does {1} have the {0}?", [cap(x) for x in PEOPLE]),
            (where, "is the {0} {1}?", SPOTS), (likes, "does {0} like {1}?", FOODS)) if d])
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
    (notes1.txt beside notes.txt), so the whole name has to match, not its first word."""
    r, f = w.r, w.some(0.5)
    if f not in w.fs.files and w.fs.files and r.random() < 0.7:
        stem = r.choice(sorted(w.fs.files))[:-4].rstrip("123")
        near = [stem + d + ".txt" for d in ("", "1", "2", "3") if stem + d + ".txt" not in w.fs.files]
        f = r.choice(near) if near else f
    return f"is there a file {f}?", lambda env: yn(f in env.ls())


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
    (x, y), g = r.sample(WORDS, 2), w.fresh()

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
    return f"{w.r.choice(NAMES)} {w.attr()}"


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
    ("bool", t_bool, 4), ("chain", t_chain, 8), ("order", t_order, 4), ("arith", t_arith, 5),
    ("str", t_str, 5), ("deref", t_deref, 6), ("if", t_if, 2), ("chain_multi", t_chain_multi, 4), ("deref_multi", t_deref_multi, 3), ("deref_alike", t_deref_alike, 4),
    ("chain_and", t_chain_and, 6),
    ("passage", t_passage, 10), ("who", t_who, 8), ("color", t_color, 6), ("where", t_where, 6),
    ("write", t_write, 6), ("read", t_read, 6), ("append", t_append, 4), ("ls", t_ls, 2),
    ("exists", t_exists, 2), ("copy", t_copy, 4), ("xform", t_xform, 4), ("fileq", t_fileq, 5),
    ("numq", t_numq, 2), ("sum", t_sum, 2), ("cond", t_cond, 3), ("concat", t_concat, 3),
    ("solve", t_solve, 3), ("evalto", t_evalto, 3),
    ("remember", t_remember, 8), ("recall", t_recall, 16), ("recall_write", t_recall_write, 5),
    ("lookup", t_lookup, 14),
]
CUM = list(accumulate(t[2] for t in TASKS))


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
    before, env = dict(w.fs.files), Rec(w)
    answer = policy(env)
    head, tail = [USER] + w.tok.enc(prompt) + [ASST], w.tok.enc(answer) + [EOT]
    if w.touch is not None:
        if name.startswith("recall") and w.touch in w.seen:
            # far: every earlier mention sits before the previous chunk, out of attention's reach
            if w.seen[w.touch] // chunk < (pos + len(head)) // chunk - 1:
                name += "/far"
        w.seen[w.touch] = pos + len(head) + len(env.toks) + len(tail) - 1
    return Turn(KINDS.index(w.kind or name), prompt, answer, head + env.toks + tail,
                [0] * len(head) + env.mask + [1] * len(tail), before, dict(w.fs.files),
                [(entry, len(head) + at) for entry, at in env.loads], {} if env.toks else w.trace,
                {} if env.toks else {at: tuple((i + 1, j + 1) for i, j in spots) for at, spots in w.spots.items()})  # the prompt starts after <user>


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
    positions of the first and last token the pass should point at, -1 where it points nowhere."""
    rows, thoughts = [[BOS], [0], [0], [0]], np.full((STEPS, SLOTS, max_len), -1, np.int16)
    points = np.full((STEPS, POINT, max_len), -1, np.int16)
    for j, t in enumerate(conv.turns, 1):
        for at, chain in t.trace.items():  # a chain belongs to one token of the answer, counted from its first
            for r, item in enumerate(chain):
                thoughts[r, :len(item), len(rows[0]) + t.mask.index(1) + at] = item
        for at, spots in t.spots.items():
            for r, (i, k) in enumerate(spots):
                points[r, :, len(rows[0]) + t.mask.index(1) + at] = len(rows[0]) + i, len(rows[0]) + k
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
