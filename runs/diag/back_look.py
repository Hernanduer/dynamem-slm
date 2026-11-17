"""What does a model say, in both slots, at the pass that should say `d p` (what a second thing
follows from, and the thing beside it)? CPU, a few conversations, data's thoughts read back.
argv: checkpoint"""
import random
import sys
from collections import Counter

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import both, said, say, unpack

model = load(sys.argv[1], "cpu")
tok, scripts, asked = model.tok, [], []
for i in range(10):
    s, row = Script(random.Random(f"hops-chain_and-{i}"), model.c.chunk, tok), []
    while True:
        prompt, answer, kind, path, met = both(s.w)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn("chain_and", prompt, say(answer))
        if path:
            s.turns[-1].trace = {0: said(s.w, path)}
        row.append((prompt, answer, path, met["steps"] + [met["end"]]))
    scripts.append(s.conv())
    asked.append(row)
conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
word = lambda t: tok.dec([t]).strip()
seen, shown = Counter(), 0
with torch.no_grad():
    for s in range(0, len(conv), 5):
        part = conv[s:s + 5].long()
        idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
        at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))
        h, _, _, table, *_ = model(idx, thr=1.0, deep=True, thoughts=at if model.c.feed else None, points=aim if model.c.point else None)
        for b in range(len(part)):
            for j, (prompt, answer, path, steps) in enumerate(asked[s + b], 1):
                p = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1
                for r, what in enumerate(steps[:-1]):
                    if "follows from" not in what and "nothing gives" not in what:
                        continue
                    gold = [int(x) for x in at[b, r, :, p]]
                    out = [int(F.linear(model.slot(h[r][b, p], k), table).argmax()) for k in range(2)]
                    d, pp = word(gold[0]), word(gold[1])
                    name = lambda t: "the first, d or nothing" if word(t) == d else "p" if word(t) == pp else "yes/no" if word(t) in ("yes", "no") else "the next thing (y)" if r + 1 < len(path) and word(t) == str(path[r + 1]).split()[0] else "other"
                    seen["a rule gives it" if "follows from" in what else "nothing gives it", "right" if out == gold else f"says ({name(out[0]) if word(out[0]) != 'nothing' else 'nothing'}, {name(out[1])})"] += 1
                    if shown < 5:
                        shown += 1
                        print(prompt[:300])
                        print(f"   path {path} | at pass {r + 1} wants ({d}, {pp}) says ({word(out[0])}, {word(out[1])})")
print("what it says in (slot 0, slot 1) at that pass:")
for k, n in seen.most_common():
    print(f"  {str(k):40s} {n}")
