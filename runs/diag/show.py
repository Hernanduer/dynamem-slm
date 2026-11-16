"""Print what each pass says (top two tokens) at the answer of a few implication-chain questions. argv: checkpoint"""
import random, sys
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import chain, say
model = load(sys.argv[1], "cpu")
tok, R = model.tok, model.c.max_loops
s, row = Script(random.Random("show-1"), model.c.chunk, tok), []
while True:
    prompt, answer, label, path = chain(s.w, False)
    if s.n + len(tok.enc(prompt)) + 5 > 1024:
        break
    s.turn("chain", prompt, say(answer)); row.append((prompt, answer, label, path))
conv = as_tensor([s.conv()], 1024, model.c.chunk)[0][:, :4].long()
idx, mask, _, turn = conv.unbind(1)
with torch.no_grad():
    h, stop, _, table = model(idx, thr=1.0, deep=True)
shown = {}
for j, (prompt, answer, label, path) in enumerate(row, 1):
    if shown.get(label[:6], 0) >= 2 or (label.startswith("no") and not path):
        continue
    shown[label[:6]] = shown.get(label[:6], 0) + 1
    pos = ((mask[0] > 0) & (turn[0] == j)).nonzero()[0, 0].item() - 1
    print(f"[{label}] {prompt}\n   path {path} then {answer}")
    for r in range(R):
        p = torch.softmax(F.linear(h[r, 0, pos], table), -1)
        top = p.topk(3)
        print(f"   pass {r + 1}: " + ", ".join(f"{tok.dec([i.item()], specials=False).strip()!r} {v:.2f}" for v, i in zip(top.values, top.indices)) + f"   stop {torch.sigmoid(stop[r, 0, pos]).item():.2f}")
