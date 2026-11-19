"""Checks of runs/diag/code-sp3's chain for `sort` (18 November, D087: layout 3, the least of the items left found a
comparison a pass), without a model:

    python3 -B runs/diag/sp3_checks.py        (from the repository's root; .venv's python)

1. code-sp3 is code-sp2 but for slm/tasks.py, and with layouts 1 and 2 its conversations, chains and places are
   code-sp1's own.
2. With layout 3 the conversations are token for token those of code-g3: prompts, answers, masks; only thoughts and
   places are added, and only on `sort` turns.
3. Every chain of layout 3, worked again here from the question and the answer: as many passes as items not said yet;
   each says the first two letters of the least item so far; a pass before the last points at that item and at the
   next one left (their first tokens), the last at the least alone, whole, and it is the word the answer says next.
   How many words of the answers have a chain, how long the chains are, and how many comparisons take the new item.
"""
import hashlib
import importlib
import os
import random
import sys
from collections import Counter
from pathlib import Path

R = "/home/lucas/agents/slm"
WORDS = Path(f"{R}/slm/words.txt").read_text().split()


def pkg(root, layout):
    os.environ["SLM_SORT_CHAIN"] = str(layout)
    for k in [k for k in sys.modules if k == "slm" or k.startswith("slm.")]:
        del sys.modules[k]
    sys.path.insert(0, root)
    T, tokm = importlib.import_module("slm.tasks"), importlib.import_module("slm.tok")
    sys.path.pop(0)
    return T, tokm


ok = True


def check(name, cond, more=""):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name + (": " + more if more else ""))


def convs(T, tok, only, n):
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name != "sort"}) if only == "sort" else T.CUM
    return [T.conversation(random.Random(f"sp3-{only}-{i}"), 512, 128, tok, cum) for i in range(n)]


md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
others = [f for f in ("train.py", "evaluate.py", "slm/model.py", "slm/data.py", "slm/stories.py", "slm/tok.py", "slm/harness.py", "slm/words.txt", "slm/pools.txt")]
check("code-sp3 is code-sp2 but for slm/tasks.py", all(md5(f"{R}/runs/diag/code-sp3/{f}") == md5(f"{R}/runs/diag/code-sp2/{f}") for f in others)
      and md5(f"{R}/runs/diag/code-sp3/slm/tasks.py") != md5(f"{R}/runs/diag/code-sp2/slm/tasks.py"))

N = {"sort": 60, "all": 40}
for layout in (1, 2):
    T1, tk1 = pkg(f"{R}/runs/diag/code-sp1", layout)
    old = {only: convs(T1, tk1.Vocab(WORDS), only, n) for only, n in N.items()}
    T, tk = pkg(f"{R}/runs/diag/code-sp3", layout)
    assert T.SORT_CHAIN == layout
    new = {only: convs(T, tk.Vocab(WORDS), only, n) for only, n in N.items()}
    same = all(len(a.turns) == len(b.turns) and all(x.toks == y.toks and x.mask == y.mask and x.trace == y.trace and x.spots == y.spots for x, y in zip(a.turns, b.turns))
               for only in N for a, b in zip(new[only], old[only]))
    check(f"layout {layout}: code-sp3 makes code-sp1's conversations, chains and places", same, f"{sum(len(c.turns) for only in N for c in new[only])} turns")

T0, tk0 = pkg(f"{R}/runs/diag/code-g3", 0)
old = {only: convs(T0, tk0.Vocab(WORDS), only, n) for only, n in N.items()}
T, tk = pkg(f"{R}/runs/diag/code-sp3", 3)
tok = tk.Vocab(WORDS)
assert T.SORT_CHAIN == 3
same, extra_elsewhere, stats, lens, shown = True, 0, Counter(), Counter(), 0
for only in N:
    for new_c, old_c in zip(convs(T, tok, only, N[only]), old[only]):
        same &= len(new_c.turns) == len(old_c.turns) and all(a.toks == b.toks and a.mask == b.mask and a.tid == b.tid for a, b in zip(new_c.turns, old_c.turns))
        for a, b in zip(new_c.turns, old_c.turns):
            if T.task_name(a.tid) != "sort":
                extra_elsewhere += a.trace != b.trace or a.spots != b.spots
                continue
            ws, out = a.prompt[a.prompt.lower().rindex("sort ") + 5:].split(), a.answer.split()
            stats["turns"] += 1
            stats["words of answers"] += len(out)
            good_turn = sorted(ws) == out and len(a.trace) <= len(out)
            left = list(ws)
            for k, at in enumerate(sorted(a.trace)):  # (chains are in the answer's order; a turn with a word that has none is counted below)
                if len(a.trace) != len(out):
                    break
                said = ["".join(chr(t) for t in step) for step in a.trace[at]]
                ends = [(tok.dec([a.toks[i]]).strip(), tok.dec([a.toks[j]]).strip(), tok.dec(a.toks[i:j + 1]).strip()) for i, j in a.spots[at]]
                head = lambda x: x if x in tok else x[0]  # what stands at an item's first token
                best, want_say, want_ends = left[0], [], []
                for c in left[1:]:
                    want_say.append(best[:2])
                    want_ends.append((head(best), head(c)))
                    stats["comparisons"] += 1
                    stats["comparisons that take the new item"] += c < best
                    if c < best:
                        best = c
                want_say.append(best[:2])
                good = said == want_say and [e[:2] for e in ends[:-1]] == want_ends and ends[-1][2] == best == out[k]
                good &= len(said) == len(left) and all(i <= j for i, j in a.spots[at])
                good &= tok.dec([a.toks[a.start + at]]).strip() in (best, "", best[:1])  # the chain sits on the word's first token (a space before bytes)
                left.remove(best)
                stats["chains"] += 1
                stats["chains right"] += good
                lens[len(said)] += 1
                if not good and shown < 5:
                    shown += 1
                    print("   WRONG:", a.prompt, "->", a.answer, "| word", out[k], "| said", said, "| points at", ends)
            stats["turns with a chain for every word"] += len(a.trace) == len(out)
check("layout 3: the conversations are code-g3's token for token, and no other task's chain is touched", same and not extra_elsewhere)
check("layout 3: every chain finds the least item left a comparison a pass and ends on the word the answer says",
      stats["chains"] == stats["chains right"] and stats["chains"] > 500,
      f"{stats['chains']} chains for {stats['words of answers']} words of {stats['turns']} sorts ({stats['turns with a chain for every word'] / stats['turns']:.1%} of the sorts have a chain for every word); "
      f"passes a chain: " + ", ".join(f"{n}: {c}" for n, c in sorted(lens.items()))
      + f"; {stats['comparisons that take the new item']} of {stats['comparisons']} comparisons take the new item")
print("ALL OK" if ok else "SOMETHING FAILED")
