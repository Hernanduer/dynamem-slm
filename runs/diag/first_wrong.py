"""Which token of an answer goes wrong first? Teacher-forced (the tokens before are the right ones; the
model's own gate and thoughts), for every task: the turns with a wrong token, and of those the share whose
first wrong token is the answer's 1st, 2nd, 3rd, a later one, or the <eot> that ends it. With every pass
forced as well, to tell a miss of the stop gate from a miss of the passes.
argv: checkpoint [conversations]   (from the project folder, with PYTHONPATH=.)"""
import sys
from collections import Counter

import torch

from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import KINDS
from slm.tok import EOT

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load(sys.argv[1], dev)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
conv, sheets, load_at = as_tensor(fixed_convs(n, 1024, model.c.chunk, "test", model.tok), 1024, model.c.chunk)
print(f"{sys.argv[1]}: {n} conversations of 1,024 tokens, teacher-forced")
for thr, title in ((0.5, "the gate deciding"), (1.0, "every pass forced")):
    turns, first = Counter(), Counter()
    for s in range(0, len(conv), 32):
        idx, mask, tid, turn = conv[s:s + 32, :4].to(dev).long().unbind(1)
        with torch.no_grad():
            sets = model.write_sets(sheets[s:s + 32].to(dev).long())
            logits, _ = model(idx, thr=thr, sets=sets, load_at=load_at[s:s + 32].to(dev).long())
        wrong = ((logits[:, :-1].argmax(-1) != idx[:, 1:]) & (mask[:, 1:] > 0)).cpu()
        said, kind, turn, tok = (mask[:, 1:] > 0).cpu(), tid[:, 1:].cpu(), turn[:, 1:].cpu(), idx[:, 1:].cpu()
        for b in range(len(idx)):
            at, seen = {}, set()  # turn -> tokens of its answer so far
            for t in said[b].nonzero()[:, 0].tolist():
                u = turn[b, t].item()
                k = at.get(u, 0)
                at[u] = k + 1
                if k == 0:
                    turns[KINDS[kind[b, t]]] += 1
                if wrong[b, t] and u not in seen:
                    seen.add(u)
                    first[KINDS[kind[b, t]], "eot" if tok[b, t] == EOT else min(k, 3)] += 1
    print(f"\n{title}\n{'task':18s}{'turns':>7s}{'wrong':>7s}   first wrong token:   1st    2nd    3rd  later  <eot>")
    for k in KINDS:
        miss = sum(first[k, j] for j in (0, 1, 2, 3, "eot"))
        if miss >= 3:
            print(f"{k:18s}{turns[k]:7d}{miss:7d}" + " " * 22 + "".join(f"{first[k, j]:7d}" for j in (0, 1, 2, 3, "eot")))
