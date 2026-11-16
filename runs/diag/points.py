"""How well does a pass point at its step, when the passes before it read back the data's own
thoughts and places (as in training)? Over every pointed step of every chain on the fixed test
conversations, by the length of the step in tokens: steps, share whose first token is named, whose
last is (taken as inference takes it: the best position from the model's own first on), both, and
how often the gate says the pass points. Every pass is run. argv: checkpoint [conversations]"""
import sys

import torch
import torch.nn.functional as F

from slm.data import as_tensor, fixed_convs
from slm.model import SPAN, load
from slm.tasks import unpack

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load(sys.argv[1], dev)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 96
conv, sheets, load_at = as_tensor(fixed_convs(n, 1024, model.c.chunk, "test", model.tok), 1024, model.c.chunk)
tally = {}
with torch.no_grad():
    for s in range(0, len(conv), 16):
        part = conv[s:s + 16].to(dev).long()
        at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))  # at the position that says it
        h, _, _, table, keys = model(part[:, 0], thr=1.0, deep=True, sets=model.write_sets(sheets[s:s + 16].to(dev).long()),
                                     load_at=load_at[s:s + 16].to(dev).long(), thoughts=at, points=aim)
        b, r, t = (aim[:, :, 0] >= 0).nonzero(as_tuple=True)
        score, base = model.aims(h[r, b, t].float(), keys.float(), b, t)
        first, w = score[:, 0].argmax(-1), torch.arange(score.shape[-1], device=dev)
        last = score[:, 1].masked_fill((w < first[:, None]) | (w >= first[:, None] + SPAN), float("-inf")).argmax(-1)
        gold, gate = aim[b, r, :, t] - base[:, None], model.says(h[r, b, t])[:, -1] > 0
        for size, f, l, g in zip((gold[:, 1] - gold[:, 0] + 1).tolist(), (first == gold[:, 0]).tolist(), (last == gold[:, 1]).tolist(), gate.tolist()):
            row = tally.setdefault("1" if size == 1 else "2" if size == 2 else "3-4" if size <= 4 else "5-8", [0, 0, 0, 0, 0])
            for i, v in enumerate((1, f, l, f and l, g)):
                row[i] += v
print("tokens in the step   steps   first    last    both    gate")
for size, (k, f, l, both, g) in sorted(tally.items()):
    print(f"{size:>18s} {k:7d} {f / k:7.1%} {l / k:7.1%} {both / k:7.1%} {g / k:7.1%}")
k, f, l, both, g = map(sum, zip(*tally.values()))
print(f"{'all':>18s} {k:7d} {f / k:7.1%} {l / k:7.1%} {both / k:7.1%} {g / k:7.1%}")
