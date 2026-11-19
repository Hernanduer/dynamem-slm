"""The checks of code-gn3: `worked`'s chains of thought (sums, differences and products, a column a pass) after
item 3 of docs/reviews/2026-11-19-data-gemini-neon.md, against code-t1, the copy it was made from.

    cd runs/diag/code-gn3
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. ../../../.venv/bin/python -B ../gn3_checks.py [show] [pairs] [draws] [streams]

CPU only; it imports torch (slm.harness does) and runs no model. Nothing is written. With no part named, all four run
(about 9 minutes on one core; --top=200 --each=2000 for a quick look).

  show     the chains of some sums, before and after.
  pairs    every pair of numbers under 1,000 for + and for -, every number under 1,000 times every digit, and 20,000
           sums of numbers of up to five digits (a file can hold a total): every chain of both copies is REPLAYED, and
           the same pass is looked for with two different things to do (below).
  draws    20,000 turns of each task that works a sum, from the generators (`conversation` with that task alone), the
           same seeds in both copies: the turns are the same but for their chains, and every chain is replayed from the
           turn's own tokens, at the places its passes point at.
  streams  the training stream (`slm.data.Batches`' draws, without the tensors; both stages) and the evaluation
           streams: one hash of everything but the chains for each copy, the turns whose chains changed by task, and
           how long the chains are.

THE REPLAY. `a_pass` is one pass, written out: what it says and where it points, from what it has in its hands and
nothing else. In its hands:
  - the thought the pass before it said (`0`, or a digit and a carry), and the two tokens that pass pointed at, if it
    pointed (a digit each; anything else where a number has no digit in the column);
  - whether a column stands left of those two tokens (a digit before either of them: what stands before a token is in
    the state the prelude left there);
  - the operator, and which token of the answer the chain is for: the first, the digit after a "-", or a later digit;
  - for a later digit, whether the column in its hands is the digit's own. Which column a later digit is, its chain
    does not work out in either copy: it is the length of the answer, which the first digit's chain found;
  - the number of the pass (the model has a vector for it), which only the difference whose two top columns of three
    come to nothing needs (twice: see `a_pass`).
The rule it follows is the one `worked`'s docstring gives: a pass that has a column in its hands works it; a pass that
has none says what its thought leaves, the carry out of the last column and then the answer.
  Teacher-forced, as training is: every pass of a chain is given the data's thought and place of the pass before it,
and what it then says and where it then points has to be the data's; the pass after the chain has to ANSWER, and with
the token the data has. Left to itself: the same passes fed with their own thoughts and places have to say the data's
chain item for item and arrive at the token.
  code-t1's chains are replayed by the same pass with its layout's places (`stays`: no pass is silent, the pass with
no column left stays on the last). Its failures are the passes that have to do something else than work the column
they hold: the pass that answers, the pass that says the carry out, the passes that step back down.

THE SAME PASS, TWO THINGS TO DO (no rule of mine in it). Every pass of every chain, the pass that answers included, is
filed under what it has in its hands (the list above, without and with the number of the pass); a key under which the
data has two different outputs is a pass no function of those things can get right every time.
"""
import hashlib
import importlib
import importlib.util
import random
import sys
import time
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARITH = ("add", "sub", "mul", "sum", "solve", "evalto")  # the tasks whose chains `worked` makes
OP = {"add": "+", "sub": "-", "mul": "*", "sum": "+", "solve": "+", "evalto": "+"}


def load(copy, name):
    """A copy's `slm.tasks` under a name of its own, so that two copies live in one process."""
    root = (HERE / copy / "slm").resolve()
    spec = importlib.util.spec_from_file_location(name, root / "__init__.py", submodule_search_locations=[str(root)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    spec.loader.exec_module(pkg)
    T = importlib.import_module(name + ".tasks")
    assert Path(T.__file__).resolve().parent == root, T.__file__
    return T


# ---- one pass ------------------------------------------------------------------------------------------------

def a_pass(op, role, swap, r, thought, held, more, mine, stays=False):
    """One pass. -> ("say", the thought, where it points: "units" | "next" | "same" | "quiet") or ("answer", the token).

    op: + - *.  role: "first" (the answer's first token), "digit1" (the digit after a "-"), "later" (any digit after
    the first).  swap: the answer is below zero and its digits are those of b - a (the "-" stands before the token).
    r: the number of the pass, from 0.  thought: what the pass before said, None before the first.
    held: the two tokens the pass before pointed at, None if it did not point.  more: a column stands left of them.
    mine: (a later digit) the column held is the digit's own.
    stays: code-t1's layout, where every pass points: a pass with no column left to point at stays on the one it has
    read, the last pass of a later digit's chain points on, and the top column's pass says that column's digit
    whatever it comes to. (Its other passes, the carry out after the last column and the steps back down, are not
    here: there is no telling them, from what they hold, from a pass that works its column.)"""
    if thought is None:  # nothing read yet: the carry a sum starts with, and the units
        return "say", "0", "units"
    carry = int(thought[-1])
    if held is None:  # no column in its hands: what the thought leaves
        if role != "later" and op in "+*" and carry:
            return "say", f"{carry}0", "quiet"  # the carry out of the last column is a digit of its own
        if role == "first" and op == "-" and carry:
            return "answer", "-"  # a - b borrowed out of its last column: a is the smaller
        return "answer", thought[0]
    xa, xb = (int(x) if len(x) == 1 and x.isdigit() else 0 for x in held)  # a number without a digit there rests on something else
    if op == "*":
        t = xa * xb + carry
        d, c = t % 10, t // 10
    elif op == "+":
        t = xa + xb + carry
        d, c = t % 10, t // 10
    else:
        t = (xb - xa if swap else xa - xb) - carry
        d, c = t % 10, int(t < 0)
    if stays:
        return "say", f"{d}{c}", "next" if more else "same"
    if op != "+" and role != "later" and thought == "00" and r == 4:  # (the number of the pass, 1) the units read AGAIN after two
        return "say", f"{d}0", "quiet"                                # empty columns of three: their digit is the first, and the end
    if role == "later" and mine:
        return "say", f"{d}{c}", "quiet"  # its own column: the digit is the token
    if more:
        return "say", f"{d}{c}", "next"
    if role != "later" and d == 0 and c == 0 and len(thought) == 2:  # the top column came to nothing (a difference; a product by 0, which is not asked)
        if thought[0] != "0":
            return "say", thought[0] + "0", "quiet"  # the digit it has just read back is the first
        if r == 3:  # (the number of the pass, 2) the column under it came to nothing too, and of three columns the units are left
            return "say", "00", "units"
    return "say", f"{d}{c}", "quiet"  # the last column: nothing left to point at


class Sum:
    """A sum as a turn has it: the tokens, and the columns found from the places the first pass points at."""

    def __init__(self, tokens, op, units):
        self.tokens, self.op = tokens, op
        digit = lambda i: 0 <= i < len(tokens) and len(tokens[i]) == 1 and tokens[i].isdigit()
        self.digit, self.ends, self.runs = digit, units, []
        for end in units:  # each number: the digits that end where the first pass points
            n = 0
            while digit(end - n):
                n += 1
            self.runs.append("".join(tokens[end - n + 1:end + 1]))
        self.cols = len(self.runs[0]) if op == "*" else max(map(len, self.runs))
        # where each column's two digits stand; None where a number has no digit in the column (a product's second end stays on its one digit)
        self.at = [tuple(end if op == "*" and k == 1 else end - c if c < len(run) else None for k, (end, run) in enumerate(zip(units, self.runs)))
                   for c in range(self.cols)]

    def value(self):
        a, b = (int(x) for x in self.runs)
        return str(a - b if self.op == "-" else a * b if self.op == "*" else a + b)

    def column(self, spot):
        """Which column a place is: both its ends on that column's digits, or, where a number has run out, on
        something that is not a digit. None if it is none."""
        for c, at in enumerate(self.at):
            if all(spot[k] == i if i is not None else not self.digit(spot[k]) for k, i in enumerate(at)):
                return c
        return None

    def digits(self, c):
        """The two tokens of column c, as a pass that points at it by itself would read them back."""
        return tuple("_" if i is None else self.tokens[i] for i in self.at[c])


def replay(S, text, k, thoughts, spots, QUIET, stays=False):
    """One chain, teacher-forced and left to itself. S: the `Sum`; text: the number being written and k the token
    of it the chain is for. -> (the failures of the teacher-forced replay, each a kind; whether the passes left to
    themselves say the chain and arrive at the token; every pass as (key, key with the pass's number, output))."""
    neg = text.startswith("-")
    role = "first" if k == 0 else "digit1" if neg and k == 1 else "later"
    swap, q = neg and k > 0, len(text) - 1 - k  # q: the column of the digit
    kinds, cols = [], []
    for r, spot in enumerate(spots):
        c = None if spot == QUIET else S.column(spot)
        before = cols[-1] if cols else None
        kinds.append("quiet" if spot == QUIET else "none" if c is None else "units" if r == 0 and c == 0 else
                     "same" if c == before else "next" if before is not None and c == before + 1 else "units" if c == 0 else f"column {c}")
        cols.append(c)
    fails, passes, th, col, place = [], [], None, None, None
    for r in range(len(thoughts) + 1):
        held = None if col is None else (S.tokens[place[0]], S.tokens[place[1]])
        more = col is not None and col + 1 < S.cols
        out = a_pass(S.op, role, swap, r, th, held, more, col == q, stays)
        want = ("say", thoughts[r], kinds[r]) if r < len(thoughts) else ("answer", text[k])
        key = (S.op, role, swap, (None if role != "later" or col is None else (col > q) - (col < q)), th,
               held and tuple(x if len(x) == 1 and x.isdigit() else "_" for x in held), more)
        passes.append((key, key + (r,), want, r))
        if out != want:
            if want[0] == "answer":
                fails.append("the pass that answers has a column in its hands" + (": worked, it gives another digit" if out[1][0] != want[1] else ": worked, it gives the same digit"))
            elif out[0] == "answer":
                fails.append("a pass that should say a thought has nothing left to say")
            elif out[1] == want[1]:
                fails.append(f"points: the data has '{want[2]}', the pass '{out[2]}'")
            elif r > S.cols and S.op in "+*":
                fails.append("the pass that says the carry out has the last column in its hands again")
            elif r > S.cols:
                fails.append("a pass that steps back down says a digit it does not hold")
            else:
                fails.append("a column's pass says something else")
        if r < len(thoughts):
            th, col, place = thoughts[r], cols[r], None if spots[r] == QUIET else spots[r]
            if spots[r] != QUIET and cols[r] is None:
                fails.append("points at what is no column of the sum")
    said, th, col, token = [], None, None, None
    for r in range(len(thoughts) + 3):  # left to itself
        if col is not None and col >= S.cols:
            break
        out = a_pass(S.op, role, swap, r, th, None if col is None else S.digits(col), col is not None and col + 1 < S.cols, col == q, stays)
        if out[0] == "answer":
            token = out[1]
            break
        said.append(out[1:])
        th, col = out[1], 0 if out[2] == "units" else None if out[2] == "quiet" else col if out[2] == "same" else col + 1
    alone = token == text[k] and said == list(zip(thoughts, kinds))
    return fails, alone, passes


class Tally:
    """What the replays of one copy come to, by the kind of chain."""

    def __init__(self, stays=False):
        self.stays = stays
        self.chains, self.failed, self.kinds, self.alone = Counter(), Counter(), Counter(), Counter()
        self.outs = [defaultdict(Counter), defaultdict(Counter)]   # key -> output -> passes, without / with the pass's number
        self.where = [defaultdict(Counter), defaultdict(Counter)]  # key -> (kind of chain, which pass) -> passes
        self.lengths, self.first = Counter(), {}

    def add(self, kind, S, text, k, thoughts, spots, QUIET, note):
        fails, alone, passes = replay(S, text, k, thoughts, spots, QUIET, self.stays)
        self.chains[kind] += 1
        self.failed[kind] += bool(fails)
        self.alone[kind] += alone
        self.lengths[len(thoughts)] += 1
        for f in set(fails):
            self.kinds[f] += 1
            self.first.setdefault(f, note)
        for key, keyr, out, r in passes:
            which = "the pass that answers" if out[0] == "answer" else "a pass after the columns" if r > S.cols else "a column's pass" if r else "the first pass"
            for i, kk in enumerate((key, keyr)):
                self.outs[i][kk][out] += 1
                self.where[i][kk][kind, which] += 1

    def twice(self, i):
        """Passes filed under a key that has two outputs -> (kind of chain, which pass) -> passes."""
        out = Counter()
        for key, outs in self.outs[i].items():
            if len(outs) > 1:
                out.update(self.where[i][key])
        return out

    def report(self, name):
        n, bad = sum(self.chains.values()), sum(self.failed.values())
        print(f"  {name}: {n:,} chains replayed; teacher-forced, {bad:,} have a pass that fails ({bad / max(n, 1):.1%}); left to themselves the passes say the chain and arrive at its token in {sum(self.alone.values()):,}")
        for kind in sorted(self.chains):
            print(f"      {kind:<44} {self.chains[kind]:>9,} chains, {self.failed[kind]:>9,} fail, {self.alone[kind]:>9,} alone")
        for f, c in self.kinds.most_common():
            print(f"      FAIL {c:>9,} chains: {f}   (first: {self.first[f]})")
        for i, label in enumerate(("without the pass's number", "with the pass's number")):
            tw, total = self.twice(i), sum(sum(v.values()) for v in self.where[i].values())
            print(f"      the same pass with two things to do, {label}: {sum(tw.values()):,} of {total:,} passes ({sum(tw.values()) / max(total, 1):.1%})"
                  + "".join(f"\n          {c:>9,}  {k}: {w}" for (k, w), c in sorted(tw.items(), key=lambda x: -x[1])[:12]))


def kind_of(op, text, k, cols):
    """The kind of chain, for the tables."""
    neg, digits = text.startswith("-"), len(text.lstrip("-"))
    if k == 0 and neg:
        return "the sign of a difference below zero"
    if k > neg:
        return "a later digit"
    gone = cols - digits
    return ("first digit, a carry out" if gone < 0 else "first digit" if gone == 0 else f"first digit, {gone} top column{'s' * (gone > 1)} of {cols} gone")


# ---- the parts -----------------------------------------------------------------------------------------------

def written(a, op, b):
    """`a op b` as `columns` finds it in a question: a token a character. -> (tokens, here_a, here_b)."""
    sa, sb = str(a), str(b)
    sign = (len(sa) + 1,) * 2
    ha = lambda j: (len(sa) - 1 - j,) * 2 if j < len(sa) else sign
    hb = lambda j: (len(sa) + 3 + len(sb) - 1 - j,) * 2 if j < len(sb) else sign
    return list(f"{sa} {op} {sb}"), ha, hb


def show(copies):
    for q in ("45 - 743", "102 - 59", "504 - 498", "831 - 750", "54 - 53", "393 + 66", "95 + 7", "47 * 6"):
        a, op, b = q.split()
        for name, T, _ in copies:
            tokens, ha, hb = written(int(a), op, int(b))
            answer, chains = T.worked(int(a), int(b), op, ha, hb)
            spot = lambda s: "QUIET" if s == T.QUIET else f"({tokens[s[0]]},{tokens[s[1]]})"
            print(f"  {name:<9} {q} = {answer}: " + " | ".join(
                f"[{answer[k]}] " + " ".join(f"{c}>{spot(s)}" for c, s in zip(chain, where)) for chain, k, where in sorted(chains, key=lambda c: c[1])))


def pairs(copies, top=1000):
    def cases():
        for op, na, nb in (("-", top, top), ("+", top, top), ("*", top, 10)):
            for a in range(na):
                for b in range(nb):
                    yield a, op, b
        r = random.Random(0)
        for _ in range(20000):
            yield r.randint(0, 10 ** r.randint(1, 5) - 1), "+", r.randint(0, 10 ** r.randint(1, 5) - 1)
    for name, T, _ in copies:
        tally, t0, n, none = Tally(name == "code-t1"), time.time(), 0, Counter()
        for a, op, b in cases():
            tokens, ha, hb = written(a, op, b)
            answer, chains = T.worked(a, b, op, ha, hb)
            assert answer == str(a - b if op == "-" else a * b if op == "*" else a + b)
            n += 1
            S = Sum(tokens, op, (ha(0)[0], hb(0)[0]))
            assert S.value() == answer and all(len(c) == len(w) for c, _, w in chains)
            for k in set(range(len(answer))) - {k for _, k, _ in chains}:
                none[kind_of(op, answer, k, S.cols)] += 1
            for chain, k, where in chains:
                tally.add(f"{op} " + kind_of(op, answer, k, S.cols), S, answer, k, chain, where, T.QUIET, f"{a} {op} {b}, token {k}")
        print(f"pairs, {name}: {n:,} sums ({time.time() - t0:.0f} s); tokens of an answer without a chain: {dict(none) or 'none'}; passes a chain: "
              + ", ".join(f"{k}: {v:,}" for k, v in sorted(tally.lengths.items())))
        tally.report(name)


def chains_of(T, tok, t):
    """The chains of a turn that works a sum -> (the `Sum`, [(the number written, the token of it, thoughts, places)]),
    or a word for why not."""
    name = T.task_name(t.tid)
    if not t.trace:
        return "no chain (not a sum of two numbers)"
    if set(t.trace) != set(t.spots):
        return "a chain that does not point"
    tokens, out = [tok.dec([x]) for x in t.toks], []
    S = Sum(tokens, OP[name], next(iter(t.spots.values()))[0])
    for at in sorted(t.trace):
        if at >= 0:  # a token of the answer
            text, k = t.answer, at
            assert len(tok.enc(text)) == len(text) and tok.dec([t.toks[t.start + at]]) == text[k]
        else:  # a token of the number a call writes: the digits around it
            lo = hi = t.start + at
            while S.digit(lo - 1):
                lo -= 1
            while S.digit(hi + 1):
                hi += 1
            text, k = "".join(tokens[lo:hi + 1]), t.start + at - lo
        out.append((text, k, [tok.dec(list(item)) for item in t.trace[at]], list(t.spots[at])))
    return S, out


def turn_key(t):
    return (t.tid, t.prompt, t.answer, tuple(t.toks), tuple(t.mask), t.start, tuple(t.loads), t.plain, tuple(sorted(t.fs_after.items())))


def draws(copies, each=20000):
    for task in ARITH:
        made = []
        for name, T, tok in copies:
            cum = list(accumulate(int(n == task) for n, _, _ in T.TASKS))
            turns, i = [], 0
            while len(turns) < each:
                turns += T.conversation(random.Random(f"gn3-{task}-{i}"), 1024, 128, tok, cum).turns
                i += 1
            made.append(turns[:each])
        assert [turn_key(t) for t in made[0]] == [turn_key(t) for t in made[1]], task  # the same turns but for their chains
        for (name, T, tok), turns in zip(copies, made):
            tally, skipped = Tally(name == "code-t1"), Counter()
            for t in turns:
                got = chains_of(T, tok, t)
                if isinstance(got, str):
                    skipped[got] += 1
                    continue
                S, chains = got
                texts = {text for text, *_ in chains}
                assert len(texts) == 1 and S.value() == texts.pop(), (t.prompt, t.answer, S.runs, chains)  # the numbers pointed at make the number written
                if len(chains) != len(chains[0][0]):  # (as many chains as the number has tokens)
                    skipped["a turn with a token that has no chain"] += 1
                for text, k, thoughts, spots in chains:
                    tally.add(kind_of(S.op, text, k, S.cols), S, text, k, thoughts, spots, T.QUIET, f"{t.prompt!r} -> {text}, token {k}")
            print(f"draws, {task}, {name}: {len(turns):,} turns, the same in both copies but for their chains; {dict(skipped) or 'every turn has its chains'}")
            tally.report(name)


def stream(T, tok, seed, n, reach, lens=(512, 1024, 2048, 4096), tokens=24576):
    """The task conversations of `slm.data.Batches` for one worker, in its order: the same draws, without stories and
    without the tensors. -> [(the conversation, the length it was made for)]."""
    r, out, T.REACH = random.Random(f"{seed}-0"), [], reach
    cum = T.boosted(T.TRAIN)
    cum = list(accumulate(float(b - a) for a, b in zip([0] + cum, cum)))  # as the trainer's shared mix has them
    while len(out) < n:
        size = r.choice(lens)
        r.random()  # the draw for a batch of stories (none here)
        out += [(T.conversation(r, size, 128, tok, cum, narrow=T.NARROW, near=T.NEAR), size) for _ in range(tokens // size)]
    T.REACH = T.STEPS
    return out


def fixed(T, tok, seed, n, size, reach=None, split="train"):
    T.REACH, T.SPLIT = reach or T.STEPS, split
    out = [(T.conversation(random.Random(f"{seed}-{i}"), size, 128, tok), size) for i in range(n)]
    T.REACH, T.SPLIT = T.STEPS, "train"
    return out


def streams(copies):
    import numpy as np
    (_, OLD, tok_old), (_, NEW, tok_new) = copies
    specs = (("training, first stage (REACH 7), seed 0", lambda T, tok: stream(T, tok, 0, 480, T.STEPS), 7),
             ("training, second stage (REACH 24), seed 1", lambda T, tok: stream(T, tok, 1, 480, 24), 24),
             ("evaluation: evaluate.py's 'test', 512 of 1,024 tokens", lambda T, tok: fixed(T, tok, "test", 512, 1024), 7),
             ("evaluation: train.py's 'eval', 64 of 4,096 tokens", lambda T, tok: fixed(T, tok, "eval", 64, 4096), 7),
             ("evaluation: 'eval' with REACH 24, 64 of 4,096 tokens", lambda T, tok: fixed(T, tok, "eval", 64, 4096, 24), 24),
             ("evaluation: 'unseen' (the held-out split), 64 of 1,024 tokens", lambda T, tok: fixed(T, tok, "unseen", 64, 1024, split="held"), 7))
    for label, make, reach in specs:
        old, new = make(OLD, tok_old), make(NEW, tok_new)
        assert len(old) == len(new)
        hashes, turns, changed, lengths, longest, only = [hashlib.sha256(), hashlib.sha256()], Counter(), Counter(), [Counter(), Counter()], [0, 0], Counter()
        for (co, size), (cn, _) in zip(old, new):
            assert len(co.turns) == len(cn.turns) and co.sheets == cn.sheets and co.loads == cn.loads
            for h, T, c in zip(hashes, (OLD, NEW), (co, cn)):
                h.update(repr(([turn_key(t) for t in c.turns], sorted(c.sheets.items()), sorted(c.loads.items()))).encode())
                h.update(T.pack(c, size)[:4].tobytes())  # tokens, loss mask, task and turn of the packed rows
            assert np.array_equal(OLD.pack(co, size)[:4], NEW.pack(cn, size)[:4])
            for to, tn in zip(co.turns, cn.turns):
                name = OLD.task_name(to.tid)
                assert turn_key(to) == turn_key(tn)
                turns[name] += 1
                if (to.trace, to.spots) != (tn.trace, tn.spots):
                    changed[name] += 1
                    assert name in ARITH, name
                only["a chain the first copy alone has"] += len(set(to.trace) - set(tn.trace))
                only["a chain the second copy alone has"] += len(set(tn.trace) - set(to.trace))
                for i, t in enumerate((to, tn)):
                    longest[i] = max([longest[i]] + [len(c) for c in t.trace.values()])
                    if name in ARITH:
                        lengths[i].update(len(c) for c in t.trace.values())
        n = sum(turns.values())
        assert hashes[0].hexdigest() == hashes[1].hexdigest() and max(longest) <= reach
        print(f"streams, {label}: {len(old)} conversations, {n:,} turns; all but the chains sha256 {hashes[0].hexdigest()[:16]} = {hashes[1].hexdigest()[:16]}")
        print(f"    turns whose chains changed: {sum(changed.values()):,} of {n:,} ({sum(changed.values()) / n:.2%}): "
              + ", ".join(f"{k} {changed[k]:,} of {turns[k]:,}" for k in ARITH) + f"; any other task: {sum(v for k, v in changed.items() if k not in ARITH)}")
        print(f"    {dict(only)}; the longest chain of any task: {longest[0]} and {longest[1]} (the stage allows {reach})")
        for i, name in enumerate(c[0] for c in copies):
            total = sum(lengths[i].values())
            print(f"    {name:<9} passes a chain, the six tasks: " + ", ".join(f"{k}: {v:,}" for k, v in sorted(lengths[i].items()))
                  + f"  (mean {sum(k * v for k, v in lengths[i].items()) / max(total, 1):.2f} of {total:,})")


def main():
    parts = [p for p in sys.argv[1:] if p in ("show", "pairs", "draws", "streams")] or ["show", "pairs", "draws", "streams"]
    copies = []
    for name in ("code-t1", "code-gn3"):  # each copy with its own vocabulary, read from its own word list (the tree's, in both)
        T = load(name, "slm_" + name[5:])
        copies.append((name, T, T.Vocab((HERE / name / "slm/words.txt").read_text().split())))
    import slm.tasks
    assert Path(slm.tasks.__file__).resolve() == Path(copies[1][1].__file__).resolve(), "run it from inside code-gn3 with PYTHONPATH=."
    print("md5 of slm/tasks.py: " + ", ".join(f"{name} {hashlib.md5(Path(T.__file__).read_bytes()).hexdigest()}" for name, T, _ in copies))
    size = {k: int(v) for k, v in (x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))}  # --top=200 --each=2000: a quick look
    for part in parts:
        {"show": lambda: show(copies), "pairs": lambda: pairs(copies, size.get("top", 1000)), "draws": lambda: draws(copies, size.get("each", 20000)),
         "streams": lambda: streams(copies)}[part]()


if __name__ == "__main__":
    main()
