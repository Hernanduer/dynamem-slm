"""Checks of runs/diag/code-sp1's chain for `sort` (18 November, D087), without a model:

    python3 -B runs/diag/sp1_checks.py        (from the repository's root; .venv's python)

1. With either layout the conversations are token for token those of the copy it was made from (code-g3): prompts,
   answers, masks; only thoughts and places are added, and only on `sort` turns.
2. Every chain: its first pass says which word of the answer it is and points at the item that goes there; the passes
   after spell that item, two letters a pass; a pass points inside the question at tokens that are the item's (for a
   string in bytes: at the two characters the next pass says, the last at the whole of it); layout 2 points at the
   item before first and says its first two letters next. How many words of the answers have a chain, and how long.
"""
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


T0, tk0 = pkg(f"{R}/runs/diag/code-g3", 0)
tok0 = tk0.Vocab(WORDS)
convs0 = {}
for only in ("sort", "all"):
    cum = T0.boosted({name: 0 for name, _, _ in T0.TASKS if name != "sort"}) if only == "sort" else T0.CUM
    convs0[only] = [T0.conversation(random.Random(f"sp1-{only}-{i}"), 512, 128, tok0, cum) for i in range(60 if only == "sort" else 40)]

for layout in (1, 2):
    T, tk = pkg(f"{R}/runs/diag/code-sp1", layout)
    tok = tk.Vocab(WORDS)
    assert T.SORT_CHAIN == layout
    same, extra_elsewhere = True, 0
    stats, lens, shown = Counter(), Counter(), 0
    for only in ("sort", "all"):
        cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name != "sort"}) if only == "sort" else T.CUM
        for i, old in enumerate(convs0[only]):
            new = T.conversation(random.Random(f"sp1-{only}-{i}"), 512, 128, tok, cum)
            same &= len(new.turns) == len(old.turns) and all(a.toks == b.toks and a.mask == b.mask and a.tid == b.tid for a, b in zip(new.turns, old.turns))
            for a, b in zip(new.turns, old.turns):
                if T.task_name(a.tid) != "sort":
                    extra_elsewhere += a.trace != b.trace or a.spots != b.spots
                    continue
                ws = a.prompt[a.prompt.rindex("sort ") + 5:].split() if "sort " in a.prompt else None
                out = a.answer.split()
                stats["words of answers"] += len(out)
                stats["turns"] += 1
                for at, chain in a.trace.items():
                    spots, k = a.spots[at], None
                    said = ["".join(chr(t) for t in step) for step in chain]
                    k = int(said[0]) - 1
                    x = out[k]
                    letters = said[2:] if layout == 2 and k else said[1:]
                    good = "".join(letters) == x and all(len(s) <= 2 for s in said)
                    if layout == 2 and k:
                        good &= said[1] == out[k - 1][:2]
                    # the places: tokens of the prompt (a turn's tokens start with <user>, and spots are counted from it)
                    seen = [tok.dec(a.toks[i:j + 1]).strip() for i, j in spots]
                    item = [s for s in seen[(2 if layout == 2 and k else 1) - 1:]]
                    if x in tok:
                        good &= all(s == x for s in item)
                    else:
                        want = [x[n:n + 2] for n in range(0, len(x), 2)] + [x]
                        good &= item == want
                    if layout == 2 and k:
                        good &= seen[0] == out[k - 1]
                    good &= tok.dec([a.toks[a.start + at]]).strip() in (x, "", x[:1])  # the chain sits on the word's first token (a space before bytes)
                    stats["chains"] += 1
                    stats["chains right"] += good
                    lens[len(chain)] += 1
                    if not good and shown < 5:
                        shown += 1
                        print("   WRONG:", a.prompt, "->", a.answer, "| word", x, "| said", said, "| points at", seen)
                if only == "sort" and i == 0 and a is new.turns[0]:
                    print(f"   layout {layout}, an example: {a.prompt!r} -> {a.answer!r}")
                    for at in sorted(a.trace):
                        print(f"      before answer token {at} ({tok.dec([a.toks[a.start + at]])!r}): " + "  ".join(
                            f"{''.join(chr(t) for t in step)!r}@{tok.dec(a.toks[i:j + 1]).strip()!r}" for step, (i, j) in zip(a.trace[at], a.spots[at])))
    check(f"layout {layout}: the conversations are code-g3's token for token, and no other task's chain is touched", same and not extra_elsewhere)
    check(f"layout {layout}: every chain says the rank, spells its word and points at the item's own tokens",
          stats["chains"] == stats["chains right"] and stats["chains"] > 500,
          f"{stats['chains']} chains for {stats['words of answers']} words of {stats['turns']} sorts ({stats['chains'] / stats['words of answers']:.1%}); passes a chain: "
          + ", ".join(f"{n}: {c}" for n, c in sorted(lens.items())))
print("ALL OK" if ok else "SOMETHING FAILED")
