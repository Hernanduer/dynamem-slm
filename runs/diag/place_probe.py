"""Does the state the prelude leaves at a position (what a pointer reads back, `place`) hold the word that
stands two tokens BEFORE it? If it does, a pass that points at x where x stands in `if p and x then y`
hands p to the next pass, and at p in `if d then p` hands it d: no lookup of a word before a key is needed.
A linear map from the state to the input vector of the token k places before, fitted on half the
conversations, read on the other half: the nearest of the tokens of that conversation. CPU. argv: checkpoint"""
import random
import sys

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import both, said, say, unpack

model = load(sys.argv[1], "cpu").eval()
tok, scripts = model.tok, []
for i in range(16):
    s = Script(random.Random(f"place-{i}"), model.c.chunk, tok)
    while True:
        prompt, answer, kind, path, met = both(s.w)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn("chain_and", prompt, say(answer))
    scripts.append(s.conv())
conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
got, orig = [], model.repoint
model.repoint = lambda h, place, *a, **k: (got.append(place) if not got else None, orig(h, place, *a, **k))[1]
with torch.no_grad():
    idx = conv[:, 0].long()
    model(idx, thr=0.0)
    place, table = got[0].float(), model.table(read=True).float()
B, T, d = place.shape
word = lambda t: tok.dec([int(t)]).strip()
ids = idx.unique()
AND, THEN = (next(int(t) for t in ids if word(t) == w) for w in ("and", "then"))
print(f"{sys.argv[1]}: {B} conversations of chain_and questions, {T} tokens each; fitted on {B // 2}, read on the rest")
print(f"  {'the token k places before':40s}{'every position':>16s}{'after `and`':>14s}{'after `then`':>14s}")
for k in (0, 1, 2, 3, 4):
    t = torch.arange(max(k, 2), T)
    X, Y = place[:, t], table[idx[:, t - k]]
    fit, test = slice(0, B // 2), slice(B // 2, B)
    A, Bm = X[fit].flatten(0, 1), Y[fit].flatten(0, 1)
    W = torch.linalg.solve(A.T @ A + 1e-2 * torch.eye(d) * A.pow(2).sum(0).mean(), A.T @ Bm)
    right, kinds = {"all": [], "and": [], "then": []}, None
    for b in range(B // 2, B):
        cand = idx[b].unique()
        pred = F.normalize(X[b] @ W, dim=-1) @ F.normalize(table[cand], dim=-1).T
        ok = cand[pred.argmax(-1)] == idx[b, t - k]
        prev = idx[b, t - 1]
        right["all"].append(ok)
        right["and"].append(ok[prev == AND])
        right["then"].append(ok[prev == THEN])
    cell = lambda v: f"{torch.cat(v).float().mean():.1%} of {len(torch.cat(v))}"
    print(f"  k = {k}{' (the token itself)' if k == 0 else '':34s}{cell(right['all']):>16s}{cell(right['and']):>14s}{cell(right['then']):>14s}")
