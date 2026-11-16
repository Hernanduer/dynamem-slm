"""Does the model follow links or judge from the two ends? Implication chains, answers with the
gate, split by what the two ends of the question look like. argv: checkpoint [conversations]"""
import random, sys
from collections import Counter, defaultdict
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import chain, say
model = load(sys.argv[1], "cpu")
tok, R = model.tok, model.c.max_loops
scripts, meta = [], []
for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 32):
    s, row = Script(random.Random(f"ends-{i}"), model.c.chunk, tok), []
    while True:
        prompt, answer, label, path = chain(s.w, False)
        if s.n + len(tok.enc(prompt)) + 5 > 1024:
            break
        s.turn("chain", prompt, say(answer)); row.append((prompt, answer, label, path))
    scripts.append(s.conv()); meta.append(row)
conv = as_tensor(scripts, 1024, model.c.chunk)[0][:, :4].long()
st = defaultdict(Counter)
with torch.no_grad():
    for s in range(0, len(conv), 8):
        idx, mask, _, turn = conv[s:s + 8].unbind(1)
        h, stop, _, table = model(idx, thr=1.0, deep=True)
        for b in range(len(idx)):
            for j, (prompt, answer, label, path) in enumerate(meta[s + b], 1):
                pos = ((mask[b] > 0) & (turn[b] == j)).nonzero()[0, 0].item() - 1
                at = next((r for r in range(R) if torch.sigmoid(stop[r, b, pos]) > 0.5), R - 1)
                said = tok.dec([F.linear(h[at, b, pos], table).argmax().item()], specials=False).strip()
                parts = prompt.split(". ")
                rules = [x[3:].split(" then ") for x in parts[:-2]]
                ante, cons = {a for a, _ in rules}, {c for _, c in rules}
                a_, b_ = parts[-2][:-8], parts[-1][3:-6]
                key = (label[:14].strip(), "stated atom leads on" if a_ in ante else "stated atom leads nowhere",
                       "asked atom follows from something" if b_ in cons else "asked atom follows from nothing")
                st[key]["n"] += 1; st[key]["yes"] += said == "yes"; st[key]["ok"] += said == answer
print(sys.argv[1])
print(f"  {'question':16s} {'stated atom':26s} {'asked atom':34s} {'says yes':>9s} {'right':>7s} {'turns':>6s}")
for key in sorted(st):
    c = st[key]
    print(f"  {key[0]:16s} {key[1]:26s} {key[2]:34s} {c['yes'] / c['n']:9.0%} {c['ok'] / c['n']:7.0%} {c['n']:6d}")
