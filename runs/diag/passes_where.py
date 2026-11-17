"""Where do a model's passes go, with its stop gate deciding? The fixed test conversations: passes a
token and the share of all passes, at the positions that produce a token the model has to say (by
task), and at all the others (prompts, tool results, text the harness feeds).
argv: checkpoint [conversations]   (from a code folder, with PYTHONPATH=.)"""
import sys
from collections import Counter

import torch

from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import task_name
from slm.tok import PAD

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load(sys.argv[1], dev)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 96
conv, sheets, load_at = as_tensor(fixed_convs(n, 1024, model.c.chunk, "test", model.tok), 1024, model.c.chunk)
passes, count = Counter(), Counter()
with torch.no_grad():
    for s in range(0, len(conv), 16):
        idx, mask, tid = conv[s:s + 16, :3].to(dev).long().unbind(1)
        _, _, ran, *_ = model(idx, thr=0.5, deep=True, sets=model.write_sets(sheets[s:s + 16].to(dev).long()), load_at=load_at[s:s + 16].to(dev).long())
        spent, told, real = ran[:, :, :-1].sum(0), mask[:, 1:] > 0, idx[:, :-1] != PAD
        for t in tid[:, 1:][told].unique().tolist():
            mine = told & (tid[:, 1:] == t)
            passes[task_name(t)] += spent[mine].sum().item()
            count[task_name(t)] += mine.sum().item()
        passes["said"], count["said"] = passes["said"] + spent[told].sum().item(), count["said"] + told.sum().item()
        passes["fed"], count["fed"] = passes["fed"] + spent[real & ~told].sum().item(), count["fed"] + (real & ~told).sum().item()
total = passes["said"] + passes["fed"]
print(f"{sys.argv[1]}: {n} conversations of 1,024 tokens, gate deciding: {total / (count['said'] + count['fed']):.3f} passes a token")
print(f"{'positions':44s}{'tokens':>9s}{'passes a token':>16s}{'share of all passes':>21s}{'passes over one':>17s}")
rows = [("fed (prompts, tool results)", "fed"), ("said (the tokens the model has to produce)", "said")] + [(f"  said, {k}", k) for k in sorted(passes, key=lambda k: -passes[k]) if k not in ("fed", "said")]
for title, k in rows:
    print(f"{title:44s}{count[k]:9d}{passes[k] / count[k]:16.2f}{passes[k] / total:21.1%}{(passes[k] - count[k]) / (total - count['said'] - count['fed']):17.1%}")
