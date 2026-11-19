"""Checks of runs/diag/code-gn2 = runs/diag/code-t1 with wordings ADDED to `slm.tasks.WORDED` and nothing else
(19 November: item 2 of the review docs/reviews/2026-11-19-data-gemini-neon.md, "cue-varied WORDED expansion"),
against the copy it was made from. On the CPU, without torch, about 40 seconds. ("gn2", not "g2": runs/diag/code-g2
and g2_checks.py are the switches of 18 November.)

    cd runs/diag/code-gn2 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. python -B ../gn2_checks.py [--base ../code-t1] [--n 400]

The tree's tests against the copy (they import torch: about 30 seconds). The test file reads `../slm/words.txt` from
its own folder, so it cannot stand in the copy's root; it stands outside the copy, beside a link to the copy's `slm`:

    mkdir -p build/gn2/as-gn2/tests && cp tests/test_core.py build/gn2/as-gn2/tests/ && ln -s $PWD/runs/diag/code-gn2/slm build/gn2/as-gn2/slm
    cd build/gn2/as-gn2/tests && PYTHONPATH=$OLDPWD/runs/diag/code-gn2 python -B -m pytest -q test_core.py -p no:cacheprovider --rootdir .

85 pass in code-t1; in code-gn2 81 pass and 4 fail, each on a pinned seed (the stream after a reworded question is
another one, see 3b): the same assertions fail in code-t1 with other seeds, and what they measure is the same in both.

1. The table. Every old wording is there, in its place, the first first; nothing but additions; UNSEEN, STYLE, LEADS
   and ASKS are the base's. Each new wording: every word is one token in both word lists (4,096 and 8,192 words) and
   is not a held-out word; it fills the same holes as the old ones of its kind (`cmp`: the first thing before the
   second, which the pointer of a comparison of numbers needs); it is no UNSEEN wording of any kind (as it is, without
   its case and its last mark, with what STYLE may put before either, or with the same words around other holes) and
   not within one word of an UNSEEN wording of its own kind; it is not there twice.
2. The cue words: for each kind that got wordings, the words every old wording has and the words every wording has
   now; and which new wordings use a word that, within the kind, only an UNSEEN wording had (the test's own cue).
3. The same problems. (a) With VARIED = False (the first wording, bare: what `runs/diag/unseen.py` and the probes
   make) the two copies give the same conversations, token for token, thoughts and places too. (b) With the wordings
   on, as training draws them: how many conversations still ask the same problems (task, the question in its first
   wording, answer: `Turn.plain` does not depend on the wording drawn), and in which turn the two streams part.
   (c) The same with the wording drawn off the conversation's stream in both copies (here, in memory): what is left
   is what the length of a wording changes. In (b) and (c), wherever the two ask the same problem in their own
   wordings, the thoughts are the same: but for a comparison of two numbers whose first number opens the prompt in one
   wording and not in the other (`lesser` gives a shorter first number no chain of columns there, in the base too:
   two of its seven wordings of `cmp` start with the number), so the share of such wordings is to be kept.
4. How often a kind is asked in a new wording: each wording as often as another.
"""
import argparse
import collections
import hashlib
import importlib
import importlib.util
import random
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="../code-t1", help="the copy this one was made from")
ap.add_argument("--n", type=int, default=400, help="training conversations for check 3; check 4 makes four times as many")
a = ap.parse_args()
ROOT = Path("/home/lucas/agents/slm")
LISTS = {"4,096": ROOT / "runs/diag/code-next2/slm/words.txt", "8,192": ROOT / "slm/words.txt"}

import slm.tasks as G  # the copy: the directory this is run in
from slm.tok import VOCAB, Vocab

here, base = Path.cwd().resolve(), Path(a.base).resolve()
assert Path(G.__file__).resolve() == here / "slm" / "tasks.py", (G.__file__, here)
assert base != here and (base / "slm" / "tasks.py").exists(), base
spec = importlib.util.spec_from_file_location("slm_base", base / "slm" / "__init__.py", submodule_search_locations=[str(base / "slm")])
sys.modules["slm_base"] = pkg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pkg)
B = importlib.import_module("slm_base.tasks")  # the base, beside it under another name
assert Path(B.__file__).resolve() == base / "slm" / "tasks.py"
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
print(f"copy  {G.__file__}  md5 {md5(G.__file__)}")
print(f"base  {B.__file__}  md5 {md5(B.__file__)}")
others = [str(p.relative_to(here)) for p in sorted(here.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.name != "test_core.py"
          and p.parent.name != "tests" and not ((base / p.relative_to(here)).is_file() and md5(p) == md5(base / p.relative_to(here)))]
print(f"files of the copy that are not the base's: {others}")
fails = []


def check(ok, what, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}{(': ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        fails.append(what)


holes = lambda form: re.findall(r"\{(\d*)\}", form)
words = lambda form: re.findall(r"[a-z]+", re.sub(r"\{\d*\}", " ", form.lower()))
norm = lambda s: re.sub(r"\{\d*\}", "{}", s.lower()).rstrip("?.").strip()  # without its case, its last mark and the names of its holes
frame = lambda s: re.sub(r"\{\}(\s*\{\})*", "{}", norm(s))  # ... and with holes side by side as one: `{0} {2} {1}` is one thing asked about
units = lambda s: re.findall(r"\{\}|[a-z]+|[^a-z\s{}]", norm(s))


def distance(x, y):
    """Words to put in, take out or change to make one wording the other."""
    row = list(range(len(y) + 1))
    for i, p in enumerate(x, 1):
        row, last = [i] + [0] * len(y), row
        for j, q in enumerate(y, 1):
            row[j] = min(last[j] + 1, row[j - 1] + 1, last[j - 1] + (p != q))
    return row[-1]


# ---- 1. the table ----------------------------------------------------------------------------------
print("\n1. the table")
check(list(G.WORDED) == list(B.WORDED), "the same kinds of question, in the same order")
check(all(G.WORDED[k][:len(v)] == v for k, v in B.WORDED.items()), "every old wording in its place, the first first; nothing taken out or changed")
check(G.UNSEEN == B.UNSEEN and G.STYLE == B.STYLE and G.LEADS == B.LEADS and G.ASKS == B.ASKS and G.TAUGHT == B.TAUGHT and G.STOP == B.STOP,
      "UNSEEN, STYLE, LEADS, ASKS, TAUGHT and STOP are the base's")
check({k: p.pattern for k, p in G.FIRST.items()} == {k: p.pattern for k, p in B.FIRST.items()}, "FIRST (how `reword` knows a question) is the base's")
NEW = {k: v[len(B.WORDED[k]):] for k, v in G.WORDED.items() if len(v) > len(B.WORDED[k])}
print("  wordings a kind, before -> after: " + ", ".join(f"{k} {len(B.WORDED[k])} -> {len(G.WORDED[k])}" for k in NEW))
print(f"  {sum(map(len, NEW.values()))} new wordings in {len(NEW)} kinds; the other {len(G.WORDED) - len(NEW)} kinds as they were; "
      f"all kinds together {sum(map(len, B.WORDED.values()))} -> {sum(map(len, G.WORDED.values()))}")
lists = {name: Vocab(path.read_text().split()) for name, path in LISTS.items()}
check([len(t) for t in lists.values()] == [4096, 8192], "the two word lists have 4,096 and 8,192 words")
bad = [(k, f, x, name) for k, fs in NEW.items() for f in fs for x in words(f) for name, tok in lists.items() if x not in tok]
check(not bad, "every word of a new wording is in both word lists", bad)
fill, bad = ("7", "8", "<", "9", "6"), []
for k, fs in NEW.items():
    for f in fs:
        for name, tok in lists.items():
            for lead in ("", "7. ") + G.LEADS + G.ASKS:  # at the start, after a body, after what STYLE puts before it
                toks = tok.enc(lead + f.format(*fill))
                if any(t < 256 and chr(t).isalpha() for t in toks) or sum(t >= VOCAB for t in toks) != len(words(lead)) + len(words(f)):
                    bad.append((k, f, name, lead))
check(not bad, "... and is one word token where it stands: no letter of a new wording is spelled in bytes", bad)
bad = [(k, f, x) for k, fs in NEW.items() for f in fs for x in words(f) if G.held(x) and x not in G.TAUGHT]
check(not bad, "no word of a new wording is held out (`held`, less TAUGHT)", bad)
bad = []
for k, fs in NEW.items():
    old = [set(holes(f)) for f in B.WORDED[k]]
    for f in fs:
        h = holes(f)
        ok = set(h) <= set.union(*old) and set.intersection(*old) <= set(h) and len(h) == len(set(h))
        if k == "cmp":  # the two things in their order, and the sign or its word, one of the two
            ok = ok and len({"2", "3"} & set(h)) == 1 and f.index("{0}") < f.index("{1}")
        try:
            f.format(*fill[:max(int(x or 0) for hs in old for x in hs) + 1])
        except (IndexError, KeyError):
            ok = False
        if not ok:
            bad.append((k, f))
check(not bad, "a new wording fills the holes the old ones of its kind fill", bad)
unseen = [(k, u) for k, us in G.UNSEEN.items() for u in us]
bad = [(k, f, uk, u) for k, fs in NEW.items() for f in fs for uk, u in unseen for lead in ("",) + G.LEADS + G.ASKS
       if norm(lead + f) == norm(u) or norm(f) == norm(lead + u) or frame(lead + f) == frame(u) or frame(f) == frame(lead + u)]
check(not bad, "no new wording is an UNSEEN wording of any kind (case, last mark, what STYLE adds, other holes: all the same)", bad)
near = {k: min((distance(units(f), units(u)), f, u) for f in fs for u in G.UNSEEN[k]) for k, fs in NEW.items() if k in G.UNSEEN}
check(all(d > 1 for d, _, _ in near.values()), "no new wording is within one word of an UNSEEN wording of its kind",
      [(k, f, u) for k, (d, f, u) in near.items() if d < 2])
print("       the nearest pairs, in words to change: " + "; ".join(f"{k} {d}" for k, (d, f, u) in near.items()))
every = [(k, norm(f)) for k, fs in G.WORDED.items() for f in fs]
check(len(every) == len(set(every)), "no wording stands twice in its kind", [x for x, n in collections.Counter(every).items() if n > 1])
twins = sorted({(k, f, k2, f2) for k, fs in NEW.items() for f in fs for k2, fs2 in G.WORDED.items() if k2 != k for f2 in fs2 if frame(f) == frame(f2)})
print("  new wordings that another kind words the same way (told apart by what is asked about, as `what is {}?` is): "
      + ("; ".join(f"{k} {f!r} = {k2} {f2!r}" for k, f, k2, f2 in twins) or "none"))

# ---- 2. the cue words --------------------------------------------------------------------------------
print("\n2. the cue words: the words every wording of a kind has; then the three most used old words, in how many wordings before -> now")
small = set("a an the is it that do does did we i you to for in of out what which who me".split())  # not what a test's wording is known by
for k, fs in NEW.items():
    old, now = [set(words(f)) for f in B.WORDED[k]], [set(words(f)) for f in G.WORDED[k]]
    was, count = collections.Counter(x for ws in old for x in ws), collections.Counter(x for ws in now for x in ws)
    top = ", ".join(f"{x} {was[x]}/{len(old)} -> {count[x]}/{len(now)}" for x in sorted(was, key=lambda x: (-was[x], x))[:3])
    print(f"  {k:7s} every old wording: {' '.join(sorted(set.intersection(*old))) or '-':10s} every wording now: {' '.join(sorted(set.intersection(*now))) or '-':5s} | {top}")
    if k in G.UNSEEN:
        own = {x for u in G.UNSEEN[k] for x in words(u)} - set.union(*old) - small
        hit = sorted({(f, x) for f in fs for x in words(f) if x in own})
        stem = sorted({(f, x, y) for f in fs for x in words(f) for y in own if x != y and x[:4] == y[:4]})
        print(f"          words only its UNSEEN wordings had: {' '.join(sorted(own)) or '-'}; in a new wording: {hit or 'none'}" + (f"; of the same stem: {stem}" if stem else ""))

# ---- 3. the same problems ----------------------------------------------------------------------------
print(f"\n3. the same problems ({a.n} training conversations a run: the 4,096 words, the training weights, narrow and near as training")
print("   sets them, 512, 1024 and 2048 tokens in turn, a stream of its own each)")
tok, LENS = lists["4,096"], (512, 1024, 2048)


def watched(M):
    """`M.build_turn`, keeping of each call: the task drawn, where the turn starts, the kind of question, the stream after it,
    where the facts stood before it."""
    orig, log = M.build_turn, []

    def build_turn(w, i, pos, chunk):
        seen = hash(frozenset(w.seen.items()))  # where each fact was last mentioned: what a turn may ask for depends on it
        out = orig(w, i, pos, chunk)
        log.append((M.TASKS[i][0], pos, w.q[0] if w.q else None, hash(w.r.getstate()), seen))
        return out
    M.build_turn = build_turn
    return log


def run(tag, n=a.n):
    """n conversations of each copy from the same seeds -> {copy: conversations}, {copy: the calls of each conversation}."""
    out, calls = {}, {}
    for M in (G, B):
        out[M], calls[M] = [], []
        for i in range(n):
            at = len(logs[M])
            out[M].append(M.conversation(random.Random(f"{tag}-{i}"), LENS[i % len(LENS)], 128, tok, M.boosted(M.TRAIN), narrow=M.NARROW, near=M.NEAR))
            calls[M].append(logs[M][at:])
            del logs[M][at:]
    return out, calls


def alike(x, y):
    """How many turns two conversations go on asking the same problems."""
    n = 0
    while n < min(len(x.turns), len(y.turns)) and problem(x.turns[n]) == problem(y.turns[n]):
        n += 1
    return n


logs = {M: watched(M) for M in (G, B)}
whole = lambda c: ([(t.tid, t.prompt, t.answer, t.toks, t.mask, sorted(t.trace.items()), sorted(t.spots.items()), t.start, t.plain, t.loads) for t in c.turns], c.sheets, c.loads)
problem = lambda t: (G.task_name(t.tid).split("/")[0], t.plain, t.answer)  # (a recall is a recall whether its fact is far or not: that is a matter of tokens)
G.VARIED = B.VARIED = False
out, calls = run("plain")
check(all(whole(x) == whole(y) for x, y in zip(out[G], out[B])) and calls[G] == calls[B],
      f"(a) VARIED = False: {a.n} conversations, {sum(len(c.turns) for c in out[B])} turns, the same in both copies: tokens, masks, thoughts, places, answers, sheets, the stream")
G.VARIED = B.VARIED = True


def compare(label):
    out, calls = run("train")
    same = sum(alike(x, y) == len(x.turns) == len(y.turns) for x, y in zip(out[G], out[B]))
    pairs = [(s, t) for x, y in zip(out[G], out[B]) for s, t in zip(x.turns[:alike(x, y)], y.turns)]
    parted = collections.Counter()
    for x, y in zip(calls[G], calls[B]):  # the first call of `build_turn` after which the two streams are not the same
        k = next((j for j, (p, q) in enumerate(zip(x, y)) if p[3] != q[3]), None)
        if k is not None:
            parted[("a question of a kind that got wordings" if x[k][0] == y[k][0] and x[k][2] == y[k][2] and x[k][2] in NEW else "another turn")
                   + (", the turn or a fact before it at another token by then" if x[k][1] != y[k][1] or x[k][4] != y[k][4] else "")] += 1
    print(f"  {label}: {same} of {a.n} conversations ask the same problems all through; {len(pairs)} of the base's "
          f"{sum(len(c.turns) for c in out[B])} turns come before the two part (the copy makes {sum(len(c.turns) for c in out[G])})")
    print(f"       the streams part first in: {dict(parted) or 'nowhere'}")
    differ = sum(s.prompt != t.prompt for s, t in pairs)
    odd = [(s, t) for s, t in pairs if s.trace != t.trace or {k: len(v) for k, v in s.spots.items()} != {k: len(v) for k, v in t.spots.items()}]
    opens = [(s, t) for s, t in odd if G.task_name(s.tid) == "arith" and s.prompt[0].isdigit() != t.prompt[0].isdigit()]
    check(len(opens) == len(odd), f"     in those {len(pairs)} turns ({differ} worded or styled differently in the two): the same thoughts, as many places pointed at, "
                                  f"but for {len(opens)} comparisons of numbers where the first number opens one prompt and not the other (`lesser`: no chain of columns)",
          [(G.task_name(s.tid), s.prompt[-60:], t.prompt[-60:]) for s, t in odd if (s, t) not in opens][:5])
    cmps = {M: [t for c in out[M] for t in c.turns if M.task_name(t.tid) == "arith" and M.FIRST["cmp"].fullmatch(t.plain)] for M in (G, B)}
    print("       comparisons of numbers (`arith`) whose chain goes by columns: " + ", ".join(
        f"{name} {sum(bool(t.spots) for t in cmps[M])} of {len(cmps[M])} = {sum(bool(t.spots) for t in cmps[M]) / max(1, len(cmps[M])):.0%}" for name, M in (("the base", B), ("the copy", G))))


compare("(b) the wordings on, as training has them")
part = lambda k: sum(((v >> (8 - len(B.WORDED[k]).bit_length())) < len(B.WORDED[k])) != ((v >> (8 - len(G.WORDED[k]).bit_length())) < len(G.WORDED[k])) for v in range(256)) / 256
print("       why: `ask` draws the wording with random.choice, which takes 32-bit numbers from the conversation's stream until one is below")
print("       the count of wordings; with another count it takes another number of them, and every draw after it is another draw. How often")
print("       a question's first number is taken by one copy and not by the other: " + ", ".join(f"{k} {part(k):.0%}" for k in NEW))


def aside(M):
    """`M.ask` with its draws (the wording, the style) on a stream of their own: one number of the conversation's stream
    whatever the count of wordings."""
    orig = M.ask

    def ask(w, kind, *about, body="", capital=0.0):
        main = w.r
        w.r = random.Random(main.random())
        try:
            return orig(w, kind, *about, body=body, capital=capital)
        finally:
            w.r = main
    M.ask = ask
    return orig


asks = {M: aside(M) for M in (G, B)}
compare("(c) with the wording drawn off the stream in both")
for M in (G, B):
    M.ask = asks[M]

# ---- 4. how often a new wording is asked ------------------------------------------------------------
print(f"\n4. how often a kind is asked in a new wording ({4 * a.n} training conversations of the copy)")


class Spy:
    """A stream that keeps the wording drawn from it."""

    def __init__(self, r):
        self.r, self.form = r, None

    def choice(self, seq):
        x = self.r.choice(seq)
        if any(seq is forms for forms in G.WORDED.values()):
            self.form = x
        return x

    def __getattr__(self, name):
        return getattr(self.r, name)


drawn, plain, orig = collections.defaultdict(collections.Counter), collections.Counter(), G.ask


def ask(w, kind, *about, body="", capital=0.0):
    main, w.r = w.r, Spy(w.r)
    try:
        out = orig(w, kind, *about, body=body, capital=capital)
    finally:
        spy, w.r = w.r, main
    if kind:
        drawn[kind][spy.form] += 1
        plain[kind] += spy.form != G.WORDED[kind][0] and w.q[2] == G.WORDED[kind][0].format(*about)  # no room: asked the first way after all
    return out


G.ask = ask
for i in range(4 * a.n):
    G.conversation(random.Random(f"share-{i}"), LENS[i % len(LENS)], 128, tok, G.boosted(G.TRAIN), narrow=G.NARROW, near=G.NEAR)
G.ask = orig
total = new = 0
for k, fs in NEW.items():
    n, hit, each = sum(drawn[k].values()), sum(drawn[k][f] for f in fs), [drawn[k][f] for f in G.WORDED[k]]
    want = len(fs) / len(each)
    chi = sum((x - n / len(each)) ** 2 / (n / len(each)) for x in each)
    total, new = total + n, new + hit
    check(abs(hit / n - want) < 4 * (want * (1 - want) / n) ** 0.5 and chi < 2 * len(each) + 10,
          f"{k:7s} asked {n:5d} times, {hit:5d} in a new wording = {hit / n:5.1%} (as often as each other: {want:5.1%}); a wording {min(each):4d} to {max(each):4d} times, "
          f"chi2 {chi:4.1f} on {len(each) - 1}; the first way for want of room: {plain[k]}")
asked = sum(sum(c.values()) for c in drawn.values())
print(f"  of the {asked} questions with wordings in these conversations, {total} ({total / asked:.1%}) are of a kind that got wordings and {new} ({new / asked:.1%}) are asked in a new one")

print("\n" + ("ALL CHECKS PASS" if not fails else f"{len(fails)} CHECKS FAIL: {fails}"))
sys.exit(bool(fails))
