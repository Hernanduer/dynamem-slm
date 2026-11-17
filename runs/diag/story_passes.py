"""How many passes do story tokens take, and what would more passes buy? Held-out stories, the
same rows for every model: bits a character and passes a token with the stop gate deciding and
with every pass forced, and the share of tokens by the passes they took.
argv: checkpoint... (run from the project folder with PYTHONPATH=.)"""
import os
import sys

import torch
import torch.nn.functional as F

from slm.data import fixed_stories
from slm.model import load
from slm.stories import Corpus

dev = "cuda" if torch.cuda.is_available() else "cpu"
data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "tinystories")  # the project's, whatever code folder this runs from
held = os.path.join(data, "TinyStoriesV2-GPT4-valid.txt")
corpus = Corpus(held if os.path.exists(held) else os.path.join(data, "TinyStoriesV2-GPT4-train.txt"))
for ckpt in sys.argv[1:]:
    model = load(ckpt, dev)
    (conv, _, _), chars = fixed_stories(corpus, 64, 1024, model.c.chunk, model.tok)
    R = model.c.max_loops
    print(ckpt)
    with torch.no_grad():
        for thr, name in ((0.5, "gate deciding"), (1.0, "every pass forced")):
            nats, count, passes, hist = 0.0, 0, 0.0, torch.zeros(R + 1)
            for s in range(0, len(conv), 16):
                idx, mask = conv[s:s + 16, :2].to(dev).long().unbind(1)
                h, _, ran, table, *_ = model(idx, thr=thr, deep=True)
                m = mask[:, 1:] > 0
                ce = F.cross_entropy(F.linear(h[-1][:, :-1], table).float().flatten(0, 1), idx[:, 1:].flatten(), reduction="none").view(m.shape)
                spent = ran[:, :, :-1].sum(0)
                nats, count, passes = nats + (ce * m).sum().item(), count + m.sum().item(), passes + spent[m].sum().item()
                hist += torch.bincount(spent[m].long().cpu(), minlength=R + 1)[:R + 1]
            print(f"  {name:18s} {nats / chars / 0.6931:.3f} bits a character, {passes / count:.2f} passes a token; tokens by passes taken: "
                  + "  ".join(f"{k}: {v / count:.1%}" for k, v in enumerate(hist.tolist()) if v))
