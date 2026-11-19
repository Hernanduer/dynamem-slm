"""Checks of runs/diag/code-nh (19 November), on the CPU, no model. code-nh is code-gn9 with the tree's slm/tasks.py of that
morning (md5 87b00b987756c918d400704f3e726d63: code-gn9's and the grammar words in TAUGHT) and three changes in that file, each
the user's decision of that day:
  A. hold-outs  ("I'm starting to think we should move away from these hold outs for grammar and what not ... and we should
                drop the hold outs on grammar and words entirely")
                words: `World.open` draws every word of the long lists for training and for SPLIT "long", the held-out ones
                (`held`) too (one-letter words and those of STOP stay out); SPLIT "short" and "held" draw what they drew.
                wordings: the 28 wordings of UNSEEN (two each of 14 kinds) are the last ways of their kinds in WORDED; UNSEEN
                is empty.
  B. 38 wordings ("Of course we should have false not be held out. Adopt those as you suggest."): the 38 ways code-gn2 added
                (as runs/diag/code-gp has them) are in WORDED, in code-gp's order, after each kind's own and before A's.
  C. bare false (the same words): `shown` lets training ask the one-word expression `false`, which `aside` holds out with one
                expression in eight; `aside` itself is unchanged ("holding out number pairs is fine").

    cd runs/diag/code-nh && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. ../../../.venv/bin/python -B ../nh_checks.py > ../../../build/nh/checks.out

The word list is the 4,096 words of runs/diag/code-next2/slm/words.txt. The tree's code (/home/lucas/agents/slm, PYTHONPATH
there) is run once, in a process of its own (`tree`), for what it draws; everything else runs here, in the copy.
0. The table: the copy's WORDED is, kind by kind, the tree's ways, then code-gp's 38 (B), then the tree's UNSEEN (A); the first
   way of every kind in its place; UNSEEN is empty; nothing else of the module's tables differs (STOP, TAUGHT, LEADS, ASKS,
   STYLE); no word of a wording is one the held-out split draws.
1. The training stream (`slm.data.Batches`: lengths 512-4096, the training weights, narrow and near; NH_N conversations):
   how often each way of each kind that has new ways is drawn (`ask`, seen through a stand-in for its random stream that
   takes nothing from it), the 66 new ways (A's 28, B's 38) against the others.
2. Every turn asked in one of the 66 new ways (in the training stream, in NH_N conversations of the test set and in 400 of
   the held-out split): its chains by the checks of tests/test_core.py::test_thoughts_follow_the_links_and_sit_on_the_answer
   (each pass that points points at what it says, inside the window; at most REACH passes); the column, comparison and walk
   checks of the tests of `add` / `sub` / `mul`, `arith` and `bigger`, where the places are in the question, with the
   places worked out here from the wording (not from the generator's search); and the same turn made again from the same
   world and the same random stream with the question in its FIRST way (`ask` hands it the first way, every draw the same):
   the same problem, the same answer and calls, the same chains, every pass pointing at the same tokens, at the same place
   where that is in what stands before the question.
3. Words (A): the long lists with SPLIT "train" hold every formerly held-out word that can be drawn (not one letter, not in
   STOP), as do those of "long"; the tree's held none. In the first 400 training conversations: how many of them were drawn
   and stand in a turn of a rule, an order or a passage, and the share of the long lists' draws that are formerly held-out
   words. The test streams (150 conversations a split, the seeds of build/held_check.py) and 150 training conversations,
   hashed in the tree and in the copy: (a) as they are; (b) with VARIED off (one way a question, nothing drawn for it);
   (c) the copy with the tree's WORDED (A's and B's wordings switched off); (d) the copy with the tree's WORDED, the tree's
   `World.open` and `aside` in place of `shown` (all three switched off): "short" and "held" are the tree's in (b) and (c),
   everything is the tree's in (d).
4. `aside` and the bare `false` (C): `aside`'s answers for 17,000 inputs with SPLIT "train" and "held", hashed in both; 20,000
   turns of `bool` drawn for training and for a test, in both, by the expression asked alone; in the training stream, the
   turns of `bool`, `solve` and `evalto` that ask `false` or `true` alone; and every problem `aside` rules on (an expression,
   a pair of numbers, a number), read off each turn of the training stream and of the held-out split's test stream: none of
   training's is one `aside` holds out but `false`, every one of the held-out split's is, and the two share none but `false`.
5. Examples.
"""
import copy
import hashlib
import os
import pickle
import random
import re
import subprocess
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "build" / "nh"
WORDS_TXT = HERE / "code-next2" / "slm" / "words.txt"
LENS, BATCH, CHUNK = (512, 1024, 2048, 4096), 24576, 128  # train.py's --lens and --batch-tokens, Config.chunk
N = int(os.environ.get("NH_N", 1500))  # conversations of the training stream (and of the test set, for 2)
ROLES = {"rule": ("chain", "chain_multi", "chain_and", "chain_not", "gives", "with", "every", "bool_var", "deref", "deref_multi", "deref_alike", "var_if"),
         "order": ("order", "bigger"), "passage": ("passage", "who", "color", "where", "either")}
WORKED = ("add", "sub", "mul", "sum", "solve", "evalto", "if", "arith", "numq", "var_if", "str")  # tests/test_core.py's


def vocab(T):
    return T.Vocab(WORDS_TXT.read_text().split())


def h(T, convs):
    """One hash over all a stream's turns hold: task, prompt, first wording, answer, tokens, mask, chains, places."""
    return hashlib.md5(repr([[(T.task_name(t.tid), t.prompt, t.plain, t.answer, tuple(t.toks), tuple(t.mask), sorted(t.trace.items()), sorted(t.spots.items()))
                              for t in c.turns] for c in convs]).encode()).hexdigest()[:12]


def streams(T, words):
    """build/held_check.py's streams: 150 training conversations of 2048, and 150 test conversations of each split."""
    out, was = {}, T.SPLIT
    T.SPLIT, T._open = "train", {}
    r = random.Random("held-check")
    out["training"] = h(T, [T.conversation(r, 2048, CHUNK, words, T.boosted(T.TRAIN), narrow=T.NARROW, near=T.NEAR) for _ in range(150)])
    for split in ("train", "short", "long", "held"):
        T.SPLIT = split
        out["test/" + split] = h(T, [T.conversation(random.Random(f"test-{i}"), 1024, CHUNK, words) for i in range(150)])
    T.SPLIT = was
    return out


def lists(T, words):
    """The long lists `World.open` gives each split (with SPLIT "train": WIDE at 1, so that it gives the long one)."""
    out, was, wide = {}, T.SPLIT, T.WIDE
    T.WIDE = 1.0
    for split in ("train", "long", "held"):
        T.SPLIT, T._open = split, {}
        w = T.World(random.Random(0), 0, words)
        out[split] = {kind: tuple(w.open(kind, ())) for kind in ("word", "name", "thing")}
    T.SPLIT, T.WIDE, T._open = was, wide, {}
    return out


def aside_hash(T):
    r = random.Random("nh-aside")
    xs = [(a, b) for a in range(100) for b in range(100)] + [(a,) for a in range(1000)] + [(r.randint(0, 999), r.randint(0, 999)) for _ in range(3000)]
    xs += [(T.bexpr(r, r.randint(0, 3))[0],) for _ in range(3000)]
    out, was = {}, T.SPLIT
    for split in ("train", "held"):
        T.SPLIT = split
        got = [T.aside(*x) for x in xs]
        out[split] = (len(xs), hashlib.md5(repr(xs).encode()).hexdigest()[:12], hashlib.md5(repr(got).encode()).hexdigest()[:12], sum(got))
    T.SPLIT = was
    return out


def lone(T, words):
    """20,000 turns of `bool` drawn for training (`World.training`, as `conversation` sets it) and for a test, with SPLIT
    "train" and "held": how many ask an expression of one word, by the word."""
    out, was = {}, T.SPLIT
    for split in ("train", "held"):
        T.SPLIT = split
        for training in (True, False):
            w, c = T.World(random.Random(f"nh-lone-{split}-{training}"), 0, words), Counter()
            w.training = training
            for _ in range(20000):
                w.trace, w.spots = {}, {}
                T.t_bool(w)
                x = w.q[1][0]
                c[x if x in ("true", "false") else "longer"] += 1
            out[split, training] = c
    T.SPLIT = was
    return out


def tree():
    """What the tree's code draws -> build/nh/tree.pkl."""
    import slm
    import slm.tasks as T
    assert Path(slm.__file__).resolve().parent == ROOT / "slm", slm.__file__
    words = vocab(T)
    out = dict(md5=hashlib.md5((ROOT / "slm/tasks.py").read_bytes()).hexdigest(), WORDED=T.WORDED, UNSEEN=T.UNSEEN, STOP=sorted(T.STOP),
               TAUGHT=sorted(T.TAUGHT), LEADS=T.LEADS, ASKS=T.ASKS, STYLE=T.STYLE, lists=lists(T, words), aside=aside_hash(T), lone=lone(T, words))
    out["varied"] = streams(T, words)
    T.VARIED = False
    out["plain"] = streams(T, words)
    T.VARIED = True
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(OUT / "tree.pkl", "wb"))


# ---- what the copy does ----------------------------------------------------------------------------------------------

def main():
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "tree"], cwd=ROOT, env=env, check=True)
    old = pickle.load(open(OUT / "tree.pkl", "rb"))
    import slm
    import slm.tasks as T
    from slm.tok import ASST, USER
    assert Path(slm.__file__).resolve().parent == HERE / "code-nh" / "slm", slm.__file__
    words = vocab(T)
    enc, dec = words.enc, lambda ids: words.dec(list(ids))
    FORMER = old["UNSEEN"]
    STEPS, QUIET, NOWHERE, SLOTS = T.STEPS, T.QUIET, T.NOWHERE, T.SLOTS

    print("0. the table")
    import ast
    gp = next(ast.literal_eval(n.value) for n in ast.parse((HERE / "code-gp/slm/tasks.py").read_text()).body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "WORDED")
    assert set(gp) == set(old["WORDED"]) and all(gp[k][:len(v)] == v for k, v in old["WORDED"].items())  # code-gp's: the tree's, then its own
    GN2 = {k: gp[k][len(v):] for k, v in old["WORDED"].items() if len(gp[k]) > len(v)}  # B
    EXTRA = {k: GN2.get(k, ()) + FORMER.get(k, ()) for k in T.WORDED if k in GN2 or k in FORMER}  # every new way, by kind
    md5 = hashlib.md5((HERE / "code-nh/slm/tasks.py").read_bytes()).hexdigest()
    print(f"   slm/tasks.py md5: the copy {md5}; the tree {old['md5']}")
    assert set(T.WORDED) == set(old["WORDED"]) and T.UNSEEN == {} and sum(map(len, FORMER.values())) == 28 and len(FORMER) == 14
    assert sum(map(len, GN2.values())) == 38
    for kind, forms in T.WORDED.items():
        assert forms == old["WORDED"][kind] + GN2.get(kind, ()) + FORMER.get(kind, ()), kind
        assert len(set(forms)) == len(forms) and forms[0] == old["WORDED"][kind][0]
    assert sorted(T.STOP) == old["STOP"] and sorted(T.TAUGHT) == old["TAUGHT"] and (T.LEADS, T.ASKS, T.STYLE) == (old["LEADS"], old["ASKS"], old["STYLE"])
    clash = [(k, f, k2) for k, fs in EXTRA.items() for f in fs for k2, fs2 in T.WORDED.items() if k2 != k and f in fs2]
    both = [(k, f) for k, fs in GN2.items() for f in fs if f in FORMER.get(k, ())]
    print(f"   every kind's ways are the tree's, then code-gp's ({sum(map(len, GN2.values()))} ways of {len(GN2)} kinds: B), then the tree's UNSEEN ways "
          f"({sum(map(len, FORMER.values()))} ways of {len(FORMER)} kinds: A); the first way of every kind in its place; UNSEEN empty; STOP, TAUGHT, LEADS, ASKS, STYLE the tree's")
    print(f"   ways a kind now (tree + B + A): " + ", ".join(f"{k} {len(old['WORDED'][k])}+{len(GN2.get(k, ()))}+{len(FORMER.get(k, ()))}" for k in EXTRA)
          + f"; a way of B that is also one of A: {both or 'none'}; a new way that is also a way of another kind: {clash or 'none'}")
    assert not both and not clash
    wordings = {x for fs in T.WORDED.values() for f in fs for x in re.findall(r"[a-z]+", re.sub(r"\{\d*\}", " ", f))}
    print(f"   words of the wordings that the held-out split draws (`held` less TAUGHT): {sorted(x for x in wordings if T.held(x) and x not in T.TAUGHT) or 'none'}; "
          f"not one token of the word list: {sorted(x for x in wordings if len(enc(x)) != 1) or 'none'}")

    # ---- the long lists (printed under 3) -----------------------------------------------------------------------------
    said3 = []
    new_lists = lists(T, words)
    for split in ("train", "long", "held"):
        for kind in ("word", "name", "thing"):
            a, b = set(old["lists"][split][kind]), set(new_lists[split][kind])
            assert (a == b) == (split == "held"), (split, kind)
    pools = {"word": words.words, "name": [x for x in T.MANY["name"] if x in words], "thing": [x for x in T.MANY["thing"] if x in words]}
    formerly = {kind: {x for x in pool if len(x) > 1 and x not in T.STOP and T.held(x)} for kind, pool in pools.items()}
    every = set().union(*formerly.values())
    for kind in ("word", "name", "thing"):
        now, was = set(new_lists["train"][kind]), set(old["lists"]["train"][kind])
        assert formerly[kind] <= now and not formerly[kind] & was and now == {x for x in pools[kind] if len(x) > 1 and x not in T.STOP}
        assert set(new_lists["long"][kind]) == now and set(new_lists["held"][kind]) == set(old["lists"]["held"][kind])
        said3.append(f"   long list {kind!r}: the tree's training draws from {len(was)} words, the copy's from {len(now)} (+{len(now) - len(was)}): every word of the list "
              f"but one-letter ones and STOP; formerly held-out and drawable {len(formerly[kind])} ({len(formerly[kind]) / len(now):.1%} of the list), all in it, none in "
              f"the tree's; SPLIT 'long' the same as training; SPLIT 'held' the tree's ({len(new_lists['held'][kind])} words)")
    said3.append(f"   formerly held-out words that can be drawn, all lists: {len(every)}")

    def hashes():
        """3 (the streams hashed) and 4, with the module as it is: nothing patched."""
        def old_open(self, kind, short):  # the tree's `World.open`, word for word
            if not len(self.tok) or T.SPLIT == "short" or (T.SPLIT == "train" and self.r.random() >= T.WIDE):
                return short
            key = "tree", id(self.tok), kind, T.SPLIT, T.SPAN
            if key not in T._open:
                many = self.tok.words[slice(*T.SPAN)] if kind == "word" else [x for x in T.MANY[kind] if x in self.tok]
                T._open[key] = self.tok, tuple(x for x in many if len(x) > 1 and x not in T.STOP and T.held(x) == (T.SPLIT == "held")
                                               and not (T.SPLIT == "held" and x in T.TAUGHT))
            return T._open[key][1]
        new_open, mine = T.World.open, {k: tuple(v) for k, v in T.WORDED.items()}

        def worded(table):
            T.WORDED.clear()
            T.WORDED.update(table)
        got = {"as is": streams(T, words)}
        T.VARIED = False
        got["VARIED off"] = streams(T, words)
        T.VARIED = True
        worded(old["WORDED"])
        got["wordings off"] = streams(T, words)
        T.World.open = old_open
        got["only C on"] = streams(T, words)
        shown = T.shown
        T.shown = lambda s, training=False: T.aside(s)  # the tree's: `aside` alone
        got["all off"] = streams(T, words)
        T.shown, T.World.open = shown, new_open
        worded(mine)
        assert T.WORDED == mine
        print("   streams hashed (150 conversations each; hash of tasks, prompts, answers, tokens, masks, chains and places): copy / tree")
        want = {"as is": set(), "VARIED off": {"test/short", "test/held"}, "wordings off": {"test/short", "test/held"},
                "only C on": {"test/train", "test/short", "test/long", "test/held"}, "all off": {"training", "test/train", "test/short", "test/long", "test/held"}}
        for mode, hs in got.items():
            ref = old["plain" if mode == "VARIED off" else "varied"]
            same = {k for k in hs if hs[k] == ref[k]}
            print(f"   {mode:12s} " + "; ".join(f"{k} {hs[k]}/{ref[k]} {'SAME' if hs[k] == ref[k] else 'differs'}" for k in hs))
            assert same == want[mode], (mode, same)
        print("   (as is: every stream differs, the ways are drawn from longer lists (A, B); VARIED off, and the wordings off (A's and B's): 'short' and "
              "'held' are the tree's, 'train', 'long' and the training stream draw the formerly held-out words (A); the wordings and the words off, the "
              "bare `false` on (C alone): every test stream is the tree's, the training stream is not; all three off: all five are the tree's)")

        print("4. aside")
        a, b = aside_hash(T), old["aside"]
        for split in ("train", "held"):
            print(f"   SPLIT {split!r}: {a[split][0]} inputs (hash {a[split][1]}), answers hash {a[split][2]} / tree {b[split][2]}, true for {a[split][3]} / tree {b[split][3]}")
            assert a[split] == b[split]
        print("   the same")
        mine_, theirs = lone(T, words), old["lone"]
        print("   20,000 turns of `bool` each, by the expression asked alone (copy / tree):")
        for key in (("train", True), ("train", False), ("held", True), ("held", False)):
            m_, t_ = mine_[key], theirs[key]
            print(f"      SPLIT {key[0]!r}, drawn {'for training' if key[1] else 'for a test'}: `true` {m_['true']} / {t_['true']}, `false` {m_['false']} / {t_['false']}, "
                  f"longer {m_['longer']} / {t_['longer']}")
            assert (m_ == t_) == (key != ("train", True)) and t_["false"] == (0 if key[0] == "train" else t_["false"])
        m_ = mine_["train", True]
        assert m_["false"] > 1000 and theirs["train", True]["false"] == 0 and abs(m_["false"] - m_["true"]) < 300  # training now asks either word alone about as often

    # ---- instruments: what `ask` draws, what the long lists give, and each turn made again in its first way -----------
    new_open = T.World.open
    log, force, rec, draws, iters, built = {}, [False], [False], [], [0], defaultdict(Counter)
    table_ids = {id(v): k for k, v in T.WORDED.items()}

    class Spy:
        """The random stream `ask` draws from, as it is: it keeps the way drawn (and hands back the first way when forced)."""

        def __init__(self, r):
            self.r = r

        def choice(self, seq):
            x = self.r.choice(seq)
            if id(seq) in table_ids:
                log["form"] = x
                return seq[0] if force[0] else x
            return x

        def __getattr__(self, name):
            return getattr(self.r, name)

    orig_ask = T.ask

    def ask(w, kind, *about, body="", capital=0.0):
        log["form"] = None
        main_r, w.r = w.r, Spy(w.r)
        try:
            return orig_ask(w, kind, *about, body=body, capital=capital)
        finally:
            w.r = main_r
            log["q"] = (kind, about)

    class Drawn(tuple):
        """A long list that notes each word drawn from it."""

        def __getitem__(self, i):
            x = tuple.__getitem__(self, i)
            if rec[0] and isinstance(i, int):
                draws.append((self.kind, x))
            return x

        def __iter__(self):
            iters[0] += rec[0]
            return tuple.__iter__(self)

    def open_(self, kind, short):
        got = new_open(self, kind, short)
        if got is short:
            return got
        d = Drawn(got)
        d.kind = kind
        return d

    orig_build = T.build_turn

    def build_turn(w, i, pos, chunk):
        before = copy.deepcopy(w, {id(w.tok): w.tok})
        del draws[:]
        log["form"] = log["q"] = None
        t = orig_build(w, i, pos, chunk)
        if t is None:
            return None
        t.q, t.form, t.draws = w.q, log["form"] if w.q and log["q"] == w.q[:2] else None, list(draws)
        t.twin = None
        if rec[0] and t.q and t.form:
            built[t.q[0]][t.form] += 1  # every turn made, those that then do not fit in the conversation too
        if t.q and t.form in EXTRA.get(t.q[0], ()):
            force[0], keep = True, rec[0]
            rec[0] = False
            try:
                t.twin = orig_build(before, i, pos, chunk)
            finally:
                force[0], rec[0] = False, keep
            if t.twin is not None:
                t.twin.q = before.q
        return t

    T.ask, T.World.open, T.build_turn = ask, open_, build_turn

    def asked_in(t):
        """Whether the question stands in the prompt in the way drawn: (the way, its text as it stands), or None (no room)."""
        kind, about, q = t.q
        text = t.form.format(*about)
        for x in (text, text.removesuffix("?")):
            if q.lower().endswith(x.lower()):
                return x
        return None

    def slot(t, k):
        """Where thing k of the question ends in the prompt (a character), from the wording alone."""
        kind, about, q = t.q
        x = asked_in(t)
        start = len(t.prompt) - len(x)
        return start + t.form.format(*("\0" if i == k else v for i, v in enumerate(about))).index("\0") + len(str(about[k]))

    last = lambda prompt, ch: len(enc(prompt[:ch])) - 1  # the token a text that ends at character ch ends with: a word, a digit

    def consistent(t, task, n):
        """tests/test_core.py::test_thoughts_follow_the_links_and_sit_on_the_answer, for one turn. n: where it starts (after <bos>)."""
        bad, first = [], n + t.start
        for at, chain in t.trace.items():
            if not (0 < len(chain) <= T.REACH and all(0 < len(item) <= SLOTS for item in chain)):
                bad.append(f"a chain of {len(chain)} passes")
            for r, (i, j) in enumerate(t.spots.get(at, ())):
                if (i, j) == QUIET:
                    if not (task in ("var_if", "if") or (r > 0 and task in ("passage", "who", "color", "where", "bool_var"))):
                        bad.append(f"QUIET at pass {r}")
                    continue
                if i < 0:
                    if (i, j) != NOWHERE or task not in ("chain_and", "chain_not", "gives", "with", "exists", "cond", "passage", "who", "color", "where", "bool_var",
                                                         "either", "every", "order", "bigger", "bool", "solve", "evalto"):
                        bad.append(f"nowhere at pass {r}")
                    elif task in ("bool", "solve", "evalto") and not (r == len(chain) - 1 and chain[r] == (t.toks[t.start + at],)):
                        bad.append("the value's pass")
                    elif task == "order" and not (r == len(chain) - 1 and dec(chain[r]).strip() == t.answer):
                        bad.append("the walk's end")
                    elif task == "bigger" and not (r == len(chain) - 1 and t.answer == "no"):
                        bad.append("the walk's end")
                    continue
                said = chain[r]
                if task in ("chain_and", "chain_not"):
                    ok = i == j and t.toks[i] == chain[r + 1][0]
                elif task in ("order", "bigger") and r + 1 < len(chain):
                    ok = i == j and (t.toks[i],) == chain[r + 1] and said[0] in ((t.toks[i - 4], t.toks[i + 2]) if task == "order" else (t.toks[i - 4],))
                elif task == "bigger":
                    inq = dec(t.toks[1:i + 1]).count(". ") == t.plain.count(". ")
                    ok = i == j and ((inq and (t.toks[i],) == said and t.answer == "yes") or (not inq and len(chain) == STEPS and t.toks[i - 4] == said[0]))
                elif task in ("gives", "with"):
                    ok = len(chain) == 1 and dec(t.toks[i:j + 1]).strip() == t.answer.strip()
                elif task == "bool_var":
                    truth = enc("true") + enc("false")
                    ok = (re.fullmatch(r"((and|or) )?(not )?[a-z]+", dec(t.toks[i:j + 1]).strip()) and (chain[r + 1][-1] in truth or t.toks[j] == chain[r + 1][-1])) \
                        if said[-1] in truth else (i == j and t.toks[i] in truth and t.toks[i - 2] == said[-1])
                elif task == "every":
                    ok = i == j and t.toks[i] == chain[r + 1][-1] and re.search(r"(every|no) \w+ is an? \w+$|^\w+ is an? \w+$|\. \w+ is an? \w+$", dec(t.toks[1:j + 1]).lower())
                elif task == "either":
                    before = dec(t.toks[1:j + 1]).lower()
                    if r == 0:
                        m = re.search(rf"the (\S+) is with (?:either )?{dec(chain[1]).strip()}$", before)
                        ok = m and m.group(1).startswith(dec(chain[0]).strip())
                    elif len(said) == 1:
                        ok = before.endswith(f"is not with {dec(said).strip()}")
                    else:
                        ok = chain[r][1:] == chain[r - 1] and re.search(rf"is with [^.]*\b{dec(chain[r + 1]).strip()}$", before)
                elif task in ("bool", "solve", "evalto") and chain[0] == tuple(enc("true")):
                    stretch = dec(t.toks[i:j + 1]).strip()
                    ok = re.fullmatch(r"((and|or) )?(not |\()*(true|false)|not \(.*(and|or) (not |\()*(true|false)|not", stretch)
                else:
                    ok = tuple(t.toks[i:i + SLOTS][:j - i + 1]) == said or task in WORKED
                if not ok:
                    bad.append(f"pass {r} says {dec(said)!r} and points at {dec(t.toks[i:j + 1])!r}")
                if not ((first + at - 1) // CHUNK - 1) * CHUNK <= n + i <= n + j < first:
                    bad.append(f"pass {r} points outside the window")
            if at >= 0:
                if not (t.toks[t.start + at] == (enc(t.answer) + [T.EOT])[at] and (at < len(enc(t.answer)) or task in ("deref", "deref_multi") and at == 1)):
                    bad.append(f"a chain on token {at} of the answer")
            elif task not in ("cond", "sum", "solve", "evalto"):
                bad.append(f"a chain on a call ({at})")
        if task in ("chain", "chain_multi"):
            *rules, stated, q = t.plain.rstrip("?").split(". ")
            nxt, at, trace, spots = dict(rule[3:].split(" then ") for rule in rules), stated.split(" is ")[0], list(t.trace.get(0, ())), list(t.spots.get(0, ()))
            while trace:
                was, at = at, nxt[at]
                name = enc(at)
                if task == "chain_multi":
                    i, j = spots.pop(0)
                    if not (trace.pop(0) == tuple(name[:SLOTS]) and t.toks[i:j + 1] == name and dec(t.toks[1:j + 1]).endswith(f"if {was} then {at}")):
                        bad.append(f"chain_multi: {at!r}")
                while name and task == "chain":
                    if trace.pop(0) != tuple(name[:SLOTS]):
                        bad.append(f"chain: {at!r}")
                    name = name[SLOTS:]
        if task == "deref_multi" and t.trace:
            *stmts, q = t.plain.rstrip("?").split(". ")
            ref, at, trace, spots = dict(st.split("=") for st in stmts), q, list(t.trace.get(0, ())), list(t.spots.get(0, ()))
            while trace:
                was, at = at, ref[at]
                i, j = spots.pop(0)
                if not (trace.pop(0) == tuple(enc(at)[:SLOTS]) and t.toks[i:j + 1] == enc(at) and dec(t.toks[1:j + 1]).endswith(f"{was}={at}")):
                    bad.append(f"deref_multi: {at!r}")
        return bad

    def in_question(t, task):
        """The checks of the tests of the tasks whose places are in the question, with the places from the wording."""
        bad, P, kind, about = [], enc(t.prompt), t.q[0], t.q[1]
        assert t.toks[0] == USER and t.toks[1:1 + len(P)] == P
        sp = {at: [(i - 1, j - 1) if i >= 0 else (i, j) for i, j in s] for at, s in t.spots.items()}  # as `w.spots` has them: places in the prompt
        digit = lambda i: int(dec([P[i]]))
        if task in ("add", "sub", "mul"):  # tests: sums are thought out a column a pass; a product is worked a column a pass
            op = {"add": "+", "sub": "-", "mul": "*"}[task]
            a, b = map(int, re.fullmatch(rf"(\d+) \{op} (\d+)", about[0]).groups())
            sa, sb, end = str(a), str(b), slot(t, 0)
            base = end - len(about[0])
            if base != t.prompt.index(f"{a} {op} {b}"):
                bad.append("the sum stands elsewhere")
            pos = lambda ch: last(t.prompt, ch + 1)  # the token of the character at ch: a digit, the sign
            answer = t.answer
            if answer != str(a + b if op == "+" else a - b if op == "-" else a * b) or not set(t.trace) == set(t.spots) == set(range(len(answer))):
                return bad + ["the answer or its chains"]
            for at, chain in t.trace.items():
                carry, column, spots = 0, [], sp[at]
                cols = len(sa) if op == "*" else max(len(sa), len(sb))
                sign = answer.startswith("-") and at == 0
                if not (len(chain) == len(spots) >= 2 and [dec([x]) for x in chain[0]] == ["0"]):
                    bad.append("its first pass")
                    continue
                for k in range(1, len(chain)):
                    d, c = (int(dec([x])) for x in chain[k])
                    i, j = spots[k - 1]
                    if k <= cols:
                        col = k - 1
                        if op == "*":
                            ok = i == pos(base + len(sa) - 1 - col) and j == pos(base + len(sa) + 3) and digit(i) == a // 10 ** col % 10 and digit(j) == b
                            total = digit(i) * b + carry
                            ok = ok and (d, c) == (total % 10, total // 10)
                        else:
                            has_a, has_b = len(sa) > col, len(sb) > col
                            ok = i == (pos(base + len(sa) - 1 - col) if has_a else pos(base + len(sa) + 1)) and j == (pos(base + len(sa) + 3 + len(sb) - 1 - col) if has_b else pos(base + len(sa) + 1))
                            up, low = digit(i) if has_a else 0, digit(j) if has_b else 0
                            if op == "-" and a < b and not sign:
                                up, low = low, up
                            total = up + low + carry if op == "+" else up - low - carry
                            ok = ok and (d, c) == (total % 10, int(not 0 <= total <= 9)) and (k < cols or spots[k] == spots[k - 1])
                        carry, column = c, column + [(i, j, d)]
                    elif k == cols + 1 and carry and op != "-":
                        ok = (d, c) == (carry, 0) and spots[k] == spots[k - 1]
                        carry, column = 0, column + [(i, j, d)]
                    else:
                        ok = op != "*" and column[-1][2] == 0 and c == 0 and (*spots[k], d) == column[2 * len(column) - 1 - k]
                    if not ok:
                        bad.append(f"{task}: pass {k} of the chain on token {at}")
                if sign and not (len(chain) == cols + 1 and c == 1):
                    bad.append(f"{task}: the sign's chain")
                if not sign and str(d) != answer[at]:
                    bad.append(f"{task}: the digit of token {at}")
        elif task == "arith" and kind == "cmp":  # test: a comparison of two numbers is worked as a difference
            a, b, op = about[:3]
            said = [dec(item).replace(" ", "") for item in t.trace[0]]
            if not t.spots:
                return bad if said == [op] else ["arith: no places, and not the operator"]
            sa, sb, spots = str(a), str(b), sp[0]
            ea, eb = last(t.prompt, slot(t, 0)), last(t.prompt, slot(t, 1))  # the last digit of each number, from the wording
            cols, borrow = max(len(sa), len(sb)), 0
            if not (said[0] == "0" and len(said) == len(spots) == cols + 1):
                return bad + ["arith: the chain's length"]
            for col in range(cols):
                i, j = spots[col]
                da, db = a // 10 ** col % 10, b // 10 ** col % 10
                ok = i == (ea - col if col < len(sa) else ea - len(sa)) and j == (eb - col if col < len(sb) else eb - len(sb))
                ok = ok and i < j and (col >= len(sa) or digit(i) == da) and (col >= len(sb) or digit(j) == db)
                total = da - db - borrow
                borrow = int(total < 0)
                if not (ok and said[1 + col] == f"{total % 10}{borrow}"):
                    bad.append(f"arith: column {col}")
            if borrow != (a < b):
                bad.append("arith: the last borrow")
        elif task == "bigger":  # test: a comparison in an order is walked down by the pointer
            *stmts, q = t.plain.split(". ")
            below = dict(s.split(" > ") for s in stmts)
            m = re.fullmatch(r"is (\w+) ([<>]) (\w+)\?", q)
            a, b = (m.group(1), m.group(3))[::1 if m.group(2) == ">" else -1]
            walk, at = [], a
            while at in below and at != b:
                at = below[at]
                walk.append(at)
            if 0 not in t.trace:
                return bad + ["bigger: no chain"]
            chain, spots = [dec(item) for item in t.trace[0]], sp.get(0, ())
            if not (chain == ([a] + walk)[:STEPS] and len(spots) == len(chain) and t.answer == ("yes" if at == b else "no")):
                return bad + ["bigger: the walk"]
            for r, (i, j) in enumerate(spots[:len(walk)]):
                if not (i == j and dec(P[i - 4:i + 1]) == f"{chain[r]} > {walk[r]}"):
                    bad.append(f"bigger: pass {r}")
            if len(walk) < STEPS and t.answer == "yes":  # b's place in the question, from the wording
                (i, j), k = spots[-1], about[:2].index(b)  # (a, b, >, bigger) or (b, a, <, smaller)
                if not (i == j == last(t.prompt, slot(t, k)) and dec([P[i]]) == b == chain[-1]):
                    bad.append(f"bigger: b's place {i} (the wording's {last(t.prompt, slot(t, k))})")
            elif len(walk) < STEPS and spots[-1] != NOWHERE:
                bad.append("bigger: the end of the walk")
        return bad

    def twin_check(t):
        """The turn against itself made again, asked the first way: -> (problems, how many passes point into the question)."""
        u, bad = t.twin, []
        if u is None:
            return ["made again, no turn"], 0
        base = lambda tid: T.task_name(tid).removesuffix("/far")  # ("/far": the fact was last told a chunk or more before the question, which the question's length can move)
        if (u.plain, u.answer, base(u.tid)) != (t.plain, t.answer, base(t.tid)):
            return [f"made again: {u.plain!r} -> {u.answer!r}"], 0
        plain = T.WORDED[t.q[0]][0].format(*t.q[1])
        if u.q[:2] != t.q[:2] or not any(u.q[2].lower().endswith(x.lower()) for x in (plain, plain.removesuffix("?"))):
            bad.append(f"made again, not the first way: {u.q[2]!r}")
        a, b = t.toks.index(ASST), u.toks.index(ASST)
        if t.toks[a:] != u.toks[b:] or t.mask[a:] != u.mask[b:]:
            bad.append("the answer or the calls differ")
        a_, b_ = (t.q[1][0], t.q[1][1]) if t.q[0] == "cmp" else (0, 0)
        if (T.task_name(t.tid) == "arith" and not t.spots and t.trace == {0: ((enc(t.q[1][2])[0],),)} and u.spots and re.match(r"\d", t.prompt)
                and len(str(a_)) < len(str(b_))):  # `lesser`: a shorter first number that opens the prompt has no token before it to rest on
            return ["FALLBACK"], 0
        if t.trace != u.trace:
            bad.append(f"the chains differ: {[(k, [dec(x) for x in v]) for k, v in t.trace.items()]} / {[(k, [dec(x) for x in v]) for k, v in u.trace.items()]}")
            return bad, 0
        qt = 1 + len(enc(t.prompt[:len(t.prompt) - len(t.q[2])].rstrip()))  # the question's first token, in each
        qu = 1 + len(enc(u.prompt[:len(u.prompt) - len(u.q[2])].rstrip()))
        if t.toks[:qt] != u.toks[:qu]:
            bad.append("what stands before the question differs")
        inq = 0
        for at in t.trace:
            s, v = t.spots.get(at, ()), u.spots.get(at, ())
            if len(s) != len(v):
                bad.append(f"places of the chain on token {at}: {len(s)} / {len(v)}")
                continue
            for r, ((i, j), (k, l)) in enumerate(zip(s, v)):
                if i < 0 or k < 0:
                    ok = (i, j) == (k, l)
                elif i >= qt or k >= qu:  # in the question: the same tokens at the two ends a pass points at (between them stands what the wording has)
                    ok, inq = i >= qt and k >= qu and (t.toks[i], t.toks[j]) == (u.toks[k], u.toks[l]), inq + 1
                else:
                    ok = (i, j) == (k, l)
                if not ok:
                    bad.append(f"pass {r} of the chain on token {at}: {dec(t.toks[i:j + 1]) if i >= 0 else (i, j)!r} at {i} / {dec(u.toks[k:l + 1]) if k >= 0 else (k, l)!r} at {k}")
        return bad, inq

    def train(seed, n):
        r, made = random.Random(seed), 0
        while made < n:
            size = r.choice(LENS)
            r.random()  # (a batch of stories, with `--p-story`)
            for _ in range(min(BATCH // size, n - made)):
                made += 1
                yield T.conversation(r, size, CHUNK, words, T.boosted(T.TRAIN), narrow=T.NARROW, near=T.NEAR)

    def problem(t, task):
        """What `aside` rules on in a turn, read off the turn (its question as `ask` keeps it, its first wording, its files):
        an expression of true and false, a pair of numbers, a number; None for a turn that has none."""
        kind, about = t.q[:2] if t.q else (None, ())
        nums = lambda text: tuple(int(x) for x in re.findall(r"\d+", text))
        either = lambda text: nums(text) if text[0].isdigit() else (text,)  # `expr`: "a + b", or an expression of true and false
        if task == "bool" and kind == "bool":
            return (about[0],)
        if task in ("add", "sub", "mul", "if") and kind in ("sum", "if"):
            return nums(about[0])
        if task == "arith" and kind == "even":
            return (about[0],)
        if task == "arith" and kind == "cmp":
            return tuple(about[:2])
        if task == "numq":
            return int(t.fs_before[about[0]]), about[1]
        if task == "sum":
            return int(t.fs_before[about[0]]), int(t.fs_before[about[1]])
        if task == "solve":
            return either(t.fs_before[about[0]])
        if task == "evalto":
            return either(about[0])
        if task == "var_if":
            ref = dict(st.split("=") for st in t.plain.split(". ") if re.fullmatch(r"[^ =]+=[^ =]+", st))
            a, _, b = about[0].split()
            v, n = (a, b) if b.isdigit() else (b, a)
            while not v.isdigit():
                v = ref[v]
            return int(v), int(n)
        if task == "bool_var":
            val = dict(re.findall(r"(\S+) is (true|false)\. ", t.plain))
            names = [x for x in re.sub(r"[()]", " ", about[0]).split() if x not in ("and", "or", "not")]
            shape = " ".join(x if x in ("and", "or", "not") else val[x] for x in re.sub(r"[()]", " ", about[0]).split())
            return (shape,) if len(names) > 1 or t.split == "held" else None  # training rules on two names or more (`valued`)
        return None
    kept = lambda *xs: zlib.crc32(" ".join(map(str, sorted(xs))).encode()) % 8 == 0  # `aside`'s checksum (tests/test_core.py's)
    problems, ruled, alone = defaultdict(set), defaultdict(Counter), Counter()

    def held_split():  # the held-out split's test stream: SPLIT "held" while each conversation is made
        for i in range(400):
            T.SPLIT = "held"
            try:
                yield T.conversation(random.Random(f"test-{i}"), 1024, CHUNK, words)
            finally:
                T.SPLIT = "train"

    drawn, fell, fallback, cmpstat, ported = defaultdict(Counter), Counter(), Counter(), Counter(), Counter()
    checked, fails, inqs, chained, examples = defaultdict(Counter), [], Counter(), Counter(), defaultdict(list)
    seen_words, roles, draws_all, convs = defaultdict(set), Counter(), Counter(), 0
    T._open = {}
    streams_ = [("training", train("nh-train-0", N)), ("test", (T.conversation(random.Random(f"test-{i}"), 1024, CHUNK, words) for i in range(N))),
                ("held", held_split())]
    for stream, made in streams_:
        rec[0] = stream == "training"
        for c_i, conv in enumerate(made):
            n = 1
            for t in conv.turns:
                task = T.task_name(t.tid)
                t.split = "held" if stream == "held" else "train"
                if stream in ("training", "held") and (key := problem(t, task)) is not None:  # 4: what `aside` rules on
                    problems[stream].add(key)
                    ruled[stream][task, "held out" if kept(*key) else "not"] += 1
                    if stream == "training" and key in (("true",), ("false",)):
                        alone[task, key[0]] += 1
                        if key == ("false",) and task == "bool" and t.trace and len(examples["false"]) < 1:
                            examples["false"].append(t)
                    if stream == "training" and kept(*key) and key != ("false",):
                        fails.append((stream, task, "aside", t.prompt, t.answer, [f"training asks what `aside` holds out: {key}"]))
                    if stream == "held" and not kept(*key):
                        fails.append((stream, task, "aside", t.prompt, t.answer, [f"the held-out split asks what `aside` leaves to training: {key}"]))
                if stream == "training" and t.q and t.form:
                    drawn[t.q[0]][t.form] += 1
                if stream == "training" and c_i < 400:  # 3: the words
                    role = next((k for k, v in ROLES.items() if task in v), None)
                    here = set(re.findall(r"[a-z]+", t.prompt.lower()))
                    for kind, x in t.draws:
                        draws_all[kind, x in formerly[kind]] += 1
                        if role and x in every and x in here:
                            seen_words[role].add(x)
                            if (len(examples["word", role]) < 3 and task in ("chain_multi", "chain_and", "passage", "where", "who") and t.spots
                                    and any(dec(item).strip() == x for chain in t.trace.values() for item in chain)):  # a pass says it
                                examples["word", role].append((t, x))
                if task == "arith" and t.q and t.q[0] == "cmp":
                    cmpstat[t.form, "a column a pass" if t.spots else "the operator"] += 1
                if t.q and t.form in EXTRA.get(t.q[0], ()):
                    if not asked_in(t):
                        fell[t.q[0], t.form] += 1
                    else:
                        bad = consistent(t, task, n) + in_question(t, task)
                        tb, inq = twin_check(t)
                        if tb == ["FALLBACK"]:
                            fallback[t.form] += 1
                        else:
                            bad += tb
                        checked[stream][t.q[0], t.form, task] += 1
                        chained[t.q[0], bool(t.trace), bool(t.spots)] += 1
                        inqs[task] += inq
                        ported[task] += task in ("add", "sub", "mul", "bigger") or task == "arith" and t.q[0] == "cmp"
                        if bad:
                            fails.append((stream, task, t.form, t.prompt, t.answer, bad[:3]))
                        elif len(examples[t.q[0], t.form, task]) < 2 and t.spots and (inq or t.q[0] in ("where", "has", "true", "var")) and t.answer not in ("it does not say", "no"):
                            examples[t.q[0], t.form, task].append(t)
                n += len(t.toks)
            convs += 1
            if c_i == 399 and stream == "training":
                print(f"   (the first 400 training conversations: {sum(len(v) for v in seen_words.values())} words seen in roles so far)", flush=True)
    rec[0] = False
    T.ask, T.World.open, T.build_turn = orig_ask, new_open, orig_build

    mark = lambda kind, f: "*" if f in FORMER.get(kind, ()) else "+" if f in GN2.get(kind, ()) else ""  # A's, B's
    print(f"1. the ways each kind with new ways is drawn in {N} training conversations (A's former UNSEEN ways marked *, B's code-gn2 ways +): in every turn"
          f" made, and in the turns kept (a turn that does not fit in what is left of its conversation is dropped, and short questions fit more often)")
    for kind in EXTRA:
        forms, line = T.WORDED[kind], f"   {kind:7s}"
        for name, c in (("made", built[kind]), ("kept", drawn[kind])):
            n_k, m = sum(c.values()), len(forms)
            e = n_k / m
            z = {f: (c[f] - e) / (n_k * (1 / m) * (1 - 1 / m)) ** 0.5 for f in forms}
            chi = sum((c[f] - e) ** 2 / e for f in forms)
            olds = [c[f] for f in forms if f not in EXTRA[kind]]
            line += (f" {name} {n_k:5d}, {e:4.0f} a way: the tree's {min(olds)}-{max(olds)}; " + " ".join(f"{mark(kind, f)}{c[f]}({z[f]:+.1f})" for f in EXTRA[kind])
                     + f"; chi2 {chi:4.1f} on {m - 1}.")
            assert all(c[f] for f in forms) and all(abs(z[f]) < 4 for f in EXTRA[kind]), (kind, name, c)
            assert name == "kept" or chi < 3 * (m - 1) + 15, (kind, c)
        print(line)
    print("   (a new way's count and its z, in the order of the table)")
    for kind in EXTRA:
        print(f"   {kind:7s} kept: " + "; ".join(f"{mark(kind, f)}{f!r} {drawn[kind][f]}" for f in T.WORDED[kind]))
    print(f"   drawn but asked the first way for want of room (ROOM): {dict(fell) or 'none'}")

    print("2. the turns asked in a new way (A's 28 and B's 38)")
    for stream in ("training", "test", "held"):
        by, grp = Counter(), Counter()
        for (kind, form, task), v in checked[stream].items():
            by[kind] += v
            grp["A" if form in FORMER.get(kind, ()) else "B"] += v
        print(f"   {stream}: {sum(by.values())} turns (A {grp['A']}, B {grp['B']}); by kind " + ", ".join(f"{k} {by[k]}" for k in EXTRA))
    print("   by way and task (training + test + held):")
    per = defaultdict(Counter)
    for stream in ("training", "test", "held"):
        for (kind, form, task), v in checked[stream].items():
            per[kind, form][task] += v
    for kind in EXTRA:
        for form in EXTRA[kind]:
            print(f"     {mark(kind, form)}{kind:7s} {form!r:40s} {sum(per[kind, form].values()):5d}: {dict(sorted(per[kind, form].items()))}")
            assert per[kind, form], (kind, form)
    print(f"   with a chain / with places, by kind: " + ", ".join(f"{k} {sum(v for (kk, c, s), v in chained.items() if kk == k and c)}/{sum(v for (kk, c, s), v in chained.items() if kk == k and s)}"
                                                         f" of {sum(v for (kk, c, s), v in chained.items() if kk == k)}" for k in EXTRA))
    print(f"   passes that point into the question itself, by task: {dict((k, v) for k, v in sorted(inqs.items()) if v)}; turns checked by the tests' own"
          f" working-out of their places, from the wording: {dict((k, v) for k, v in sorted(ported.items()) if v)}")
    print(f"   `arith`'s comparisons whose first number is the shorter and opens the prompt get `lesser`'s other chain, the operator, a pass (no token before"
          f" the number for a column it lacks to rest on): of the new ways {dict(fallback) or 'none'}. All of `arith`'s comparisons by way, all three streams:")
    for form in T.WORDED["cmp"]:
        col, op_ = cmpstat[form, "a column a pass"], cmpstat[form, "the operator"]
        print(f"     {mark('cmp', form) or ' '}{form!r:36s} a column a pass {col:4d}, the operator {op_:4d} ({op_ / max(col + op_, 1):.0%})")
    print(f"   failures (of 2, and of 4's problems): {len(fails)}")
    for f in fails[:20]:
        print(f"      {f}")

    print("3. words")
    for line in said3:
        print(line)
    print(f"   in the first 400 training conversations (of {N}): formerly held-out words drawn and standing in a turn of their role:")
    for role in ROLES:
        print(f"      {role:8s} {len(seen_words[role]):4d} different words ({', '.join(sorted(seen_words[role])[:12])}, ...)")
    union = set().union(*seen_words.values())
    print(f"      any of the three: {len(union)} of the {len(every)} formerly held-out words that can be drawn ({len(union) / len(every):.0%})")
    for kind in ("word", "name", "thing"):
        n_all, n_held = draws_all[kind, False] + draws_all[kind, True], draws_all[kind, True]
        print(f"   draws from the long list {kind!r}: {n_all}, of which formerly held-out {n_held} = {n_held / max(n_all, 1):.1%} "
              f"(their share of the list: {len(formerly[kind]) / len(new_lists['train'][kind]):.1%})")
        assert n_all and abs(n_held / n_all - len(formerly[kind]) / len(new_lists["train"][kind])) < 0.03
    print(f"   (the long lists were read whole {iters[0]} times while drawing: 0 means every draw above was counted)")
    assert len(union) > 0.5 * len(every) and iters[0] == 0

    hashes()
    print("   the problems `aside` rules on, read off the turns (training: the training stream; held: the held-out split's test stream, 400 conversations):")
    for stream in ("training", "held"):
        c = ruled[stream]
        print(f"      {stream:8s} " + ", ".join(f"{task} {c[task, 'held out']}/{c[task, 'held out'] + c[task, 'not']}" for task in sorted({t for t, _ in c}))
              + "  (held out by `aside` / all)")
    share = problems["training"] & problems["held"]
    print(f"      training asks `false` alone in {sum(v for (t_, x), v in alone.items() if x == 'false')} turns {dict((t_, v) for (t_, x), v in alone.items() if x == 'false')}, "
          f"`true` alone in {sum(v for (t_, x), v in alone.items() if x == 'true')} {dict((t_, v) for (t_, x), v in alone.items() if x == 'true')}; held out by `aside` and asked "
          f"in training: {sum(c[t_, 'held out'] for t_ in ('bool', 'solve', 'evalto') for c in [ruled['training']])} turns, all `false` alone; "
          f"problems of the held-out split that training asks too: {sorted(share)}")
    assert share <= {("false",)} and alone["bool", "false"] > 20 and not any(ruled["held"][t_, "not"] for t_ in {t for t, _ in ruled["held"]})
    assert sum(c[t_, "held out"] for t_ in ("bool", "solve", "evalto") for c in [ruled["training"]]) == sum(v for (t_, x), v in alone.items() if x == "false")

    print("5. examples: the turn, then a line a pass: what it says -> what it points at")

    def show(t, title):
        print(f"   ({title}) {t.prompt!r} -> {t.answer!r}   [first way: {t.plain!r}]")
        for at, chain in t.trace.items():
            s = t.spots.get(at, [None] * len(chain))
            for r, item in enumerate(chain):
                sp = s[r]
                where = "-" if sp is None else "QUIET" if tuple(sp) == QUIET else "nowhere" if tuple(sp) == NOWHERE else f"[{dec(t.toks[sp[0]:sp[1] + 1]).strip()}] at {sp[0]}"
                print(f"       token {at}, pass {r}: {dec(item).strip()!r} -> {where}")
    for group in ((("cmp", "{0} {2} {1}, is that so?", "bigger"), ("cmp", "is it right that {0} {2} {1}?", "bigger")),  # one of each group, the first there is
                  (("sum", "{} gives what?", "sub"), ("sum", "what comes out of {}?", "sub"), ("sum", "{} gives what?", "add"), ("sum", "what comes out of {}?", "add")),
                  (("where", "in what place is the {}?", "where"), ("where", "the {} is where?", "where"), ("has", "the {} belongs to who?", "either"))):
        k = next((k for k in group if examples[k]), None)
        if k:
            show(examples[k][0], f"{k[2]}, asked {k[1]!r}")
    k = next((k for k in (("where", "the {} is at which spot?", "where"), ("cmp", "{0} {2} {1}, yes or no?", "bigger"), ("has", "who is the owner of the {}?", "who"))
              if examples[k]), None)
    if k:
        show(examples[k][0], f"{k[2]}, asked {k[1]!r} (B)")
    if examples["false"]:
        show(examples["false"][0], "bool, `false` alone, in training (C)")
    for role in ("rule", "passage"):
        if examples["word", role]:
            t, x = examples["word", role][0]
            show(t, f"{T.task_name(t.tid)}, with the formerly held-out word {x!r}")
    assert not fails
    import resource
    print(f"   (peak memory: this process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB, the tree's {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024:.0f} MB)")
    print("ok")


if __name__ == "__main__":
    tree() if sys.argv[1:2] == ["tree"] else main()
