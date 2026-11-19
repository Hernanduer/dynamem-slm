"""Checks of runs/diag/code-sp5's chains for `sort` (18 November, D090: layouts 4 and 5 = layouts 1 and 3 with a pass
of thought before every token of the answer, `lettered`), without a model:

    python3 -B runs/diag/sp5_checks.py        (from the repository's root; .venv's python)

1. code-sp5 is code-sp4 but for slm/tasks.py, and with layouts 0, 1 and 3 its conversations, chains and places are
   code-sp4's own.
2. With layouts 4 and 5 the conversations are token for token those of layouts 1 and 3, the chains of layouts 1 and 3
   stand where they stood, no other task's chain is touched, and what is added is worked again here: in a sort where
   every word has its chain, every other token of the answer has one pass: before a letter of a string in bytes it says
   that letter and points at one token of the question, which is that letter and lies inside the item the answer's
   word is; before <eot> it says `.` and points nowhere. Then every token of the answer has a chain.
3. The chains go through the packing of a batch: a thought and a place at the <eot>.
"""
import hashlib
import importlib
import os
import random
import sys
from collections import Counter
from pathlib import Path

R = "/home/lucas/agents/slm"
WORDS = Path(f"{R}/runs/diag/code-next2/slm/words.txt").read_text().split()


def pkg(root, layout):
    os.environ["SLM_SORT_CHAIN"] = str(layout)
    for k in [k for k in sys.modules if k == "slm" or k.startswith("slm.")]:
        del sys.modules[k]
    sys.path.insert(0, root)
    T, tokm, D = importlib.import_module("slm.tasks"), importlib.import_module("slm.tok"), importlib.import_module("slm.data")
    sys.path.pop(0)
    return T, tokm, D


ok = True


def check(name, cond, more=""):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name + (": " + more if more else ""))


def convs(T, tok, only, n):
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name != "sort"}) if only == "sort" else T.CUM
    return [T.conversation(random.Random(f"sp5-{only}-{i}"), 512, 128, tok, cum) for i in range(n)]


md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
others = ("train.py", "evaluate.py", "slm/model.py", "slm/data.py", "slm/stories.py", "slm/tok.py", "slm/harness.py", "slm/words.txt", "slm/pools.txt")
check("code-sp5 is code-sp4 but for slm/tasks.py", all(md5(f"{R}/runs/diag/code-sp5/{f}") == md5(f"{R}/runs/diag/code-sp4/{f}") for f in others)
      and md5(f"{R}/runs/diag/code-sp5/slm/tasks.py") != md5(f"{R}/runs/diag/code-sp4/slm/tasks.py"))

N = {"sort": 60, "all": 40}
base = {}
for layout in (0, 1, 3):
    T4, tk4, _ = pkg(f"{R}/runs/diag/code-sp4", layout)
    old = {only: convs(T4, tk4.Vocab(WORDS), only, n) for only, n in N.items()}
    T, tk, _ = pkg(f"{R}/runs/diag/code-sp5", layout)
    assert T.SORT_CHAIN == layout
    new = {only: convs(T, tk.Vocab(WORDS), only, n) for only, n in N.items()}
    same = all(len(a.turns) == len(b.turns) and all(x.toks == y.toks and x.mask == y.mask and x.trace == y.trace and x.spots == y.spots for x, y in zip(a.turns, b.turns))
               for only in N for a, b in zip(new[only], old[only]))
    check(f"layout {layout}: code-sp5 makes code-sp4's conversations, chains and places", same, f"{sum(len(c.turns) for only in N for c in new[only])} turns")
    base[layout] = new

for layout, under in ((4, 1), (5, 3)):
    T, tk, D = pkg(f"{R}/runs/diag/code-sp5", layout)
    tok = tk.Vocab(WORDS)
    assert T.SORT_CHAIN == layout
    same, elsewhere, kept, stats, shown, packed = True, 0, True, Counter(), 0, True
    for only in N:
        new = convs(T, tok, only, N[only])
        for new_c, old_c in zip(new, base[under][only]):
            same &= len(new_c.turns) == len(old_c.turns) and all(a.toks == b.toks and a.mask == b.mask and a.tid == b.tid for a, b in zip(new_c.turns, old_c.turns))
            for a, b in zip(new_c.turns, old_c.turns):
                if T.task_name(a.tid) != "sort":
                    elsewhere += a.trace != b.trace or a.spots != b.spots
                    continue
                kept &= all(a.trace.get(at) == chain and a.spots.get(at) == b.spots.get(at) for at, chain in b.trace.items())
                ws, out = a.prompt[a.prompt.lower().rindex("sort ") + 5:].split(), a.answer.split()
                answer = a.toks[a.start:]  # the answer's tokens and <eot>
                stats["sorts"] += 1
                more = sorted(set(a.trace) - set(b.trace))
                if not more:
                    stats["sorts left as they were (a word without its chain)"] += 1
                    continue
                good = sorted(a.trace) == list(range(len(answer))) and tok.dec([answer[-1]]) == "<eot>"  # every token has a chain
                good &= a.trace[len(answer) - 1] == ((ord("."),),) and a.spots[len(answer) - 1] == (T.NOWHERE,) and more[-1] == len(answer) - 1
                # the answer word by word: which word each added pass belongs to, and which letter of it
                word, letter, where = 0, 0, {}
                for at, t in enumerate(answer[:-1]):
                    piece = tok.dec([t])
                    if t >= tk.VOCAB:
                        word, letter = word + (at > 0), 0
                        where[at] = (word, None)
                    elif piece == " ":
                        word, letter = word + 1, 0
                        where[at] = (word, None)
                    else:
                        if at and answer[at - 1] >= tk.VOCAB:
                            word, letter = word + 1, 0
                        where[at] = (word, letter)
                        letter += 1
                for at in more[:-1]:
                    k, n = where[at]
                    (i, j), = a.spots[at]
                    stats["letter passes"] += 1
                    fine = n is not None and len(a.trace[at]) == 1 and a.trace[at][0] == (ord(out[k][n]),) and i == j and a.toks[i] == answer[at] == ord(out[k][n])
                    # the token pointed at lies in an item of the question that is the answer's word, at the same letter
                    q = tok.dec(a.toks[:a.start])
                    before = tok.dec(a.toks[:i])
                    item = (before.split()[-1] if before and not before[-1].isspace() else "") + tok.dec(a.toks[i:a.start]).split()[0].rstrip("?.")
                    fine &= item.startswith(out[k]) and len(before) - len(before.rstrip("abcdefghijklmnopqrstuvwxyz")) == n
                    good &= fine
                    if not fine and shown < 5:
                        shown += 1
                        print("   WRONG:", a.prompt, "->", a.answer, "| token", at, where[at], "| says", a.trace[at], "| points at", repr(tok.dec(a.toks[i:j + 1])), "in", repr(item))
                stats["sorts with a pass before every token"] += 1
                stats["of them right"] += good
                stats["passes added"] += len(more)
                stats["tokens of answers"] += len(answer)
        if only == "sort":  # through the packing of a batch: the <eot> of the first whole sort has its thought and its place
            conv, sheets, load_at = D.as_tensor(new[:8], 512, 128)
            thoughts, points = T.unpack(conv)
            c = new[0]
            pos = 1
            for t in c.turns:
                last = pos + len(t.toks) - 1
                if len(t.toks) - 1 - t.start in t.trace and t.trace[len(t.toks) - 1 - t.start] == ((ord("."),),):
                    packed &= int(thoughts[0, 0, 0, last]) == ord(".") and int(thoughts[0, 1, 0, last]) == -1 and int(points[0, 0, 0, last]) == -2
                    stats["<eot> thoughts seen in the batch"] += 1
                pos += len(t.toks)
    check(f"layout {layout}: the conversations are layout {under}'s token for token, its chains stand where they stood, and no other task's chain is touched", same and kept and not elsewhere)
    check(f"layout {layout}: in a sort with a chain for every word, every other token of the answer has its one pass (the letter, pointed at in its item; `.` before <eot>)",
          stats["of them right"] == stats["sorts with a pass before every token"] > 300,
          f"{stats['sorts with a pass before every token']} of {stats['sorts']} sorts; {stats['letter passes']} letter passes; {stats['passes added']} passes added for {stats['tokens of answers']} tokens of answers; "
          f"{stats['sorts left as they were (a word without its chain)']} sorts left as they were")
    check(f"layout {layout}: the thought and the place of the <eot> are in the packed batch", packed and stats["<eot> thoughts seen in the batch"] > 3, f"{stats['<eot> thoughts seen in the batch']} seen")
print("ALL OK" if ok else "SOMETHING FAILED")
