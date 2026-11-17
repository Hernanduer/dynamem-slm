"""Has a model learned its rules, or the words it was taught them with? The fixed test conversations
three times, by task: with every task's own short list of words (48 atoms, 22 and 28 names, 30
things ...), with the long lists training draws from (the vocabulary, the names and things of the
story corpus), and with the words held out of those lists, which no question in training uses
(`slm.tasks.held`, one word in eight). Same seeds. Teacher-forced, the model's own gate and
thoughts. Lists the tasks that use a list at all (those whose three columns differ, or all with a
third argument).
argv: checkpoint [conversations] [all]   (from a code folder that has slm.tasks.SPLIT, with PYTHONPATH=.)"""
import sys

import torch

import slm.tasks as T
from evaluate import by_name, grouped, teacher_forced
from slm.data import as_tensor, fixed_convs
from slm.model import load

model = load(sys.argv[1], "cuda" if torch.cuda.is_available() else "cpu")
n, cols = int(sys.argv[2]) if len(sys.argv) > 2 else 128, {}
for split in ("short", "long", "held"):
    T.SPLIT = split
    cols[split] = teacher_forced(model, as_tensor(fixed_convs(n, 1024, model.c.chunk, "test", model.tok), 1024, model.c.chunk), True, 0.5)[0]
T.SPLIT = "train"
named = {c: by_name(s) for c, s in cols.items()}
rate = lambda c, k: named[c][k, 0] / max(1, named[c][k, 1])
print(f"{sys.argv[1]}: {n} conversations of 1,024 tokens a column, teacher-forced")
print(f"{'task':18s}{'short lists':>13s}{'long lists':>13s}{'held-out words':>16s}{'turns':>8s}")
for k in T.KINDS:
    turns = min(named[c][k, 1] for c in cols)
    if turns >= 10 and (len(sys.argv) > 3 or max(rate(c, k) for c in cols) - min(rate(c, k) for c in cols) >= 0.03):
        print(f"{k:18s}{rate('short', k):13.1%}{rate('long', k):13.1%}{rate('held', k):16.1%}{turns:8d}")
print()
for g in ("logic", "english", "tools", "memory", "lookup", "all"):
    print(f"{g:18s}" + "".join(f"{grouped(cols[c])[g]:{w}.1%}" for c, w in (("short", 13), ("long", 13), ("held", 16))))
