"""A model whose vocabulary has grown (`slm.model.grow`, `train.py --grow`): do its questions work
with the words it has taken as with the words it had? The fixed test conversations four times, by
task, with the long lists alone: words of the first part of the list and of the part after it,
those training draws from and those held out of it (`slm.tasks.held`). Only the lists taken from
the vocabulary differ between the columns (atoms, ranked names, variables: `World.open("word")`);
people and things of passages come from slm/pools.txt in every column. Same seeds; teacher-forced,
the model's own gate and thoughts. The first two columns ask what held_words.py's "long" and
"held" ask a model with the first part alone.
argv: checkpoint [conversations] [words it had]   (from a code folder that has slm.tasks.SPAN, with PYTHONPATH=.)"""
import sys

import torch

import slm.tasks as T
from evaluate import by_name, grouped, teacher_forced
from slm.data import as_tensor, fixed_convs
from slm.model import load

model = load(sys.argv[1], "cuda" if torch.cuda.is_available() else "cpu")
n, had = int(sys.argv[2]) if len(sys.argv) > 2 else 128, int(sys.argv[3]) if len(sys.argv) > 3 else 4096
cols = {}
for name, split, span in (("had", "long", (0, had)), ("had, held out", "held", (0, had)), ("new", "long", (had, None)), ("new, held out", "held", (had, None))):
    T.SPLIT, T.SPAN = split, span
    cols[name] = teacher_forced(model, as_tensor(fixed_convs(n, 1024, model.c.chunk, "test", model.tok), 1024, model.c.chunk), True, 0.5)[0]
T.SPLIT, T.SPAN = "train", (0, None)
named = {c: by_name(s) for c, s in cols.items()}
rate = lambda c, k: named[c][k, 0] / max(1, named[c][k, 1])
print(f"{sys.argv[1]}: {len(model.tok):,} words, the first {had:,} against the rest; {n} conversations of 1,024 tokens a column, teacher-forced")
print(f"{'task':18s}" + "".join(f"{c:>16s}" for c in cols) + f"{'turns':>8s}")
for k in T.KINDS:
    turns = min(named[c][k, 1] for c in cols)
    if turns >= 10 and max(rate(c, k) for c in cols) - min(rate(c, k) for c in cols) >= 0.03:
        print(f"{k:18s}" + "".join(f"{rate(c, k):16.1%}" for c in cols) + f"{turns:8d}")
print()
for g in ("logic", "english", "tools", "memory", "lookup", "all"):
    print(f"{g:18s}" + "".join(f"{grouped(cols[c])[g]:16.1%}" for c in cols))
