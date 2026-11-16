"""How much the overlay holds.

    python probe.py runs/v1/model.pt

facts  N facts stated back to back, then up to --ask of them asked once each. Scored on the
       recalls whose fact has left the attention window by then, so only the overlay can supply it.
sets   K memory sets of 3 facts loaded one after another (a question each), then every other fact
       in them asked once. Scored on those later questions: all K sets have to coexist.
sheet  one memory set written from a sheet of N facts, loaded once, then up to --ask of its facts
       asked. Nothing but the set is in memory, so this is what one set holds.
"""
import argparse
import random

import torch

from evaluate import by_name, teacher_forced
from slm.data import as_tensor
from slm.model import load
from slm.tasks import ATTRS, KINDS, NAMES, WORDS, Conv, Rec, Turn, World, lookup, say
from slm.tok import ASST, EOT, USER


class Script:
    """One conversation built from given prompts, recorded the way the task generator records its own."""

    def __init__(self, r, chunk, tok):
        self.w, self.chunk, self.turns, self.loads, self.n, self.stated = World(r, 0, tok), chunk, [], {}, 1, {}
        self.sheets = None  # headword -> sheet text, when it is not simply the library's entries

    def turn(self, kind, prompt, policy, fact=None):
        """Add a turn. `fact` names a stated fact the turn mentions; a recall of one that has left
        the attention window is filed as "/far"."""
        env = Rec(self.w)
        answer = policy(env)
        head, tail = [USER] + self.w.tok.enc(prompt) + [ASST], self.w.tok.enc(answer) + [EOT]
        if kind == "recall" and self.stated[fact] // self.chunk < (self.n + len(head)) // self.chunk - 1:
            kind = "recall/far"
        loads = [(entry, len(head) + at) for entry, at in env.loads]
        self.loads.update((entry, self.n + at) for entry, at in loads)
        self.turns.append(Turn(KINDS.index(kind), prompt, answer, head + env.toks + tail,
                               [0] * len(head) + env.mask + [1] * len(tail), {}, {}, loads))
        self.n += len(self.turns[-1].toks)
        if fact:
            self.stated[fact] = self.n - 1

    def conv(self):
        sheets = {head: "\n".join(f"{head} {a} is {v}" for a, v in entry.items()) for head, entry in self.w.library.items()}
        return Conv(self.turns, self.sheets or sheets, self.loads, self.w.tok)


def fact_keys(w, n):
    """n distinct "head attribute" keys: names as headwords first (what stated facts are trained
    on), then the word pool, then made-up headwords."""
    keys = [f"{head} {attr}" for pool in (NAMES, WORDS) for head, attr in w.r.sample([(h, a) for h in pool for a in ATTRS], len(pool) * len(ATTRS))]
    seen = set(keys)
    while len(keys) < n:
        key = f"{w.plain(3, 5)} {w.r.choice(ATTRS)}"
        if key not in seen:
            seen.add(key)
            keys.append(key)
    return keys[:n]


def facts(r, n, chunk, tok, ask):
    s = Script(r, chunk, tok)
    for key in fact_keys(s.w, n):
        s.w.facts[key] = s.w.value()
        s.turn("remember", f"remember {key} is {s.w.facts[key]}", say("ok"), key)
    for key in r.sample(sorted(s.w.facts), min(n, ask)):
        s.turn("recall", f"what is {key}?", lookup(s.w, key), key)
    return s


def sheet(r, n, chunk, tok, ask):
    s = Script(r, chunk, tok)
    known = {key: s.w.value() for key in fact_keys(s.w, n)}
    (first, value), *rest = known.items()
    head, attr = first.split()
    s.w.library, s.sheets = {head: {attr: value}}, {head: "\n".join(f"{k} is {v}" for k, v in known.items())}
    s.turn("lookup", f"what is {first}?", lookup(s.w, first))  # this is the turn that loads the set
    for key, v in r.sample(rest, min(len(rest), ask)):
        s.turn("lookup/again", f"what is {key}?", say(v))
    return s


def sets(r, k, chunk, tok, ask):
    s, later = Script(r, chunk, tok), []
    s.w.library = {head: {a: s.w.value() for a in r.sample(ATTRS, 3)} for head in r.sample(NAMES + WORDS, k)}
    for head, entry in s.w.library.items():
        first, *rest = entry
        s.turn("lookup", f"what is {head} {first}?", lookup(s.w, f"{head} {first}"))
        later += [f"{head} {a}" for a in rest]
    for key in r.sample(later, len(later)):
        s.turn("lookup/again", f"what is {key}?", lookup(s.w, key))
    return s


def measure(model, build, sizes, kind, n_convs, seed, ask, sweeps=1):
    """-> [(size, tokens, share of `kind` turns fully correct, how many)]"""
    chunk, rows = model.c.chunk, []
    for size in sizes:
        scripts = [build(random.Random(f"{seed}-{size}-{i}"), size, chunk, model.tok, ask) for i in range(n_convs)]
        length = -(-max(s.n for s in scripts) // chunk) * chunk
        score = by_name(teacher_forced(model, as_tensor([s.conv() for s in scripts], length, chunk), sweeps=sweeps)[0])
        rows.append((size, length, score[kind, 0] / max(1, score[kind, 1]), score[kind, 1]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=24, help="conversations per size")
    ap.add_argument("--ask", type=int, default=100, help="at most this many facts are asked back")
    ap.add_argument("--facts", type=int, nargs="*", default=[25, 50, 100, 200, 400, 800, 1600])
    ap.add_argument("--sets", type=int, nargs="*", default=[4, 8, 16, 32, 64], help="at most 72")
    ap.add_argument("--sheet", type=int, nargs="*", default=[25, 50, 100, 200, 400, 800, 1600])
    ap.add_argument("--sweeps", type=int, default=8, help="how many times a set's write is repeated, as in `ingest`")
    ap.add_argument("--seed", default="probe")
    a = ap.parse_args()
    model = load(a.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    for title, build, sizes, kind in (("facts stated, then recalled from outside the attention window", facts, a.facts, "recall/far"),
                                      ("sets of 3 facts loaded, then the rest of their facts asked", sets, a.sets, "lookup/again"),
                                      ("one set written from a sheet of N facts, then its facts asked", sheet, a.sheet, "lookup/again")):
        print(title)
        for size, length, right, n in measure(model, build, sizes, kind, a.n, a.seed, a.ask, a.sweeps):
            print(f"  {size:5d}  ({length:6d} tokens in the conversation)  {right:6.1%} of {n} turns", flush=True)


if __name__ == "__main__":
    main()
