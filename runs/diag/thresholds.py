"""Does the stop gate stop too soon? Score a model teacher-forced (its own gate and thoughts) at several
stop thresholds: a token stops looping once the gate's stop probability exceeds the threshold, so a
higher one thinks longer. 0.5 is what every run and score uses; 1.0 forces every pass. Also: the fact
sheets written with 8 sweeps where scoring and training write them with 1 (chat.py's ingest uses 8).
Prints the rows whose score moves by a point or more between the lowest and the highest threshold.
argv: checkpoint [conversations]   (from the project folder, with PYTHONPATH=.)"""
import sys

import torch

from evaluate import by_name, grouped, teacher_forced
from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import KINDS

model = load(sys.argv[1], "cuda" if torch.cuda.is_available() else "cpu")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
data = as_tensor(fixed_convs(n, 1024, model.c.chunk, "test", model.tok), 1024, model.c.chunk)
thrs = (0.5, 0.7, 0.9, 0.97, 0.995, 1.0)
cols = {f"{t}": teacher_forced(model, data, True, t) for t in thrs}
cols["0.5, 8 sweeps"] = teacher_forced(model, data, True, 0.5, sweeps=8)
named = {c: by_name(s) for c, (s, _) in cols.items()}
rate = lambda c, k: named[c][k, 0] / max(1, named[c][k, 1])
print(f"{sys.argv[1]}: {n} conversations of 1,024 tokens, teacher-forced, by stop threshold")
print(f"{'task':18s}" + "".join(f"{c:>15s}" for c in cols) + f"{'turns':>8s}")
for k in KINDS:
    turns = named["0.5"][k, 1]
    if turns and (max(rate(c, k) for c in cols) - min(rate(c, k) for c in cols) >= 0.01):
        print(f"{k:18s}" + "".join(f"{rate(c, k):15.1%}" for c in cols) + f"{turns:8d}")
print()
for g in ("logic", "english", "tools", "memory", "memory/far", "lookup", "all"):
    print(f"{g:18s}" + "".join(f"{grouped(s)[g]:15.1%}" for s, _ in cols.values()))
print(f"{'passes a token':18s}" + "".join(f"{p:15.3f}" for _, p in cols.values()))
