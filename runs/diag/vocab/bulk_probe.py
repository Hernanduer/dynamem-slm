"""One of the things Gemini Neon could not judge (vocabulary review, 19 November): what do many swapped-in words cost
open text? N extra words are added to a trained model, each  |s| * (a * s^ + sqrt(1 - a^2) * u^)  from a known word s
drawn at random, and held-out stories that do not contain them are scored as train.py scores stories.

    cd runs/diag/code-nh && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. \
        ../../../.venv/bin/python -B ../vocab/bulk_probe.py ../../exp-mxh-dn-g0/model.pt STORIES.txt
"""
import math
import sys

import torch

from evaluate import text_loss
from slm.data import fixed_stories
from slm.model import grow, load
from slm.stories import Corpus

A, ROWS = 0.85, 48
torch.manual_seed(0)
base = load(sys.argv[1], "cpu").eval()
had = base.vocab.detach().clone()
for extra in (0, 16, 256, 1024, 2048):
    model = grow(base, ["zz" + "".join(chr(97 + int(c)) for c in str(i)) + "zz" for i in range(extra)]).eval() if extra else base
    if extra:
        g = torch.Generator().manual_seed(2)
        s = had[torch.randint(len(had), (extra,), generator=g)]
        u = torch.randn(s.shape, generator=g)
        u = u - (u * s).sum(1, keepdim=True) / (s * s).sum(1, keepdim=True) * s
        with torch.no_grad():
            model.vocab[len(had):] = s.norm(dim=1, keepdim=True) * (A * s / s.norm(dim=1, keepdim=True) + (1 - A * A) ** 0.5 * u / u.norm(dim=1, keepdim=True))
        model._table.clear()
    data, chars = fixed_stories(Corpus(sys.argv[2]), ROWS, 512, model.c.chunk, model.tok)
    with torch.no_grad():
        nats, n = text_loss(model, data)
    print(f"{extra:5} extra words active: {nats / n:.3f} nats a token, {nats / chars / math.log(2):.3f} bits a character ({n} tokens)", flush=True)
