"""Is the word two places back there to be read? At the words of `chain_and` rules that stand after
`and` (x in `if p and x then y`) and after `then` (p in `if d then p`), a linear read-out of the
word two places before, from what the position holds: the prelude's state (what a pointer reads
back) and the state after the first pass (what a later pass attends to). The read-out is a
least-squares map from the state to the INPUT VECTOR of the wanted word, fitted on two thirds
of the conversations and tried on the rest: the word is "read" where its vector is the nearest
of all word tokens' (and, more loosely, among the 5 nearest). The same for the word itself, as
a check of the method. CPU. argv: checkpoint [conversations, default 30]."""
import random
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import both, said, say, unpack

model = load(sys.argv[1], "cpu")
many = int(sys.argv[2]) if len(sys.argv) > 2 else 30
tok, scripts = model.tok, []
for i in range(many):
    s = Script(random.Random(f"hops-chain_and-{i}"), model.c.chunk, tok)
    while True:
        prompt, answer, kind, path, met = both(s.w)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn("chain_and", prompt, say(answer))
        if path:
            s.turns[-1].trace = {0: said(s.w, path)}
    scripts.append(s.conv())
conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
IF, AND, THEN = (tok.enc(f"x {w}")[-1] for w in ("if", "and", "then"))
rows = defaultdict(list)  # kind -> (conversation, state before the loop, state after the first pass, wanted token, own token)
with torch.no_grad():
    table = model.table(read=True).float()
    for s in range(0, len(conv), 5):
        part = conv[s:s + 5].long()
        idx = part[:, 0]
        at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))
        x, _ = model._open(idx)
        pre = F.rms_norm(x, x.shape[-1:]).float()
        h = model(idx, thr=1.0, deep=True, thoughts=at if model.c.feed else None, points=aim if model.c.point else None)[0]
        one = h[0].float()
        for b in range(len(part)):
            t = idx[b]
            beside = {int(t[j]) for j in range(1, len(t) - 1) if t[j - 1] == AND or t[j + 1] == AND}  # the things of rules with two
            for i in range(3, len(t)):
                if t[i - 1] == AND and t[i - 3] == IF:
                    kind = "after `and`: x in `if p and x`, wanted p"
                elif t[i - 1] == THEN and t[i - 3] == IF:
                    kind = "after `then`: p in `if d then p`, p a second thing, wanted d" if int(t[i]) in beside else "after `then`: y in a plain rule `if x then y`, wanted x"
                else:
                    continue
                rows[kind].append((s + b, pre[b, i], one[b, i], int(t[i - 2]), int(t[i])))
    words = torch.arange(271, len(table))  # the word tokens
    cand = F.normalize(table[words], dim=-1)
    cut = many * 2 // 3
    print(f"{sys.argv[1]}: the word two places back, read off a position ({many} conversations; fitted on {cut}, tried on the rest)")
    print(f"  {'the position':62s}{'tried':>7s}{'  before the loop: nearest, in 5':>33s}{'  after one pass: nearest, in 5':>32s}{'  the word itself (check)':>26s}")
    for kind, got in sorted(rows.items()):
        fit, test = [g for g in got if g[0] < cut], [g for g in got if g[0] >= cut]
        out = []
        for col, want in ((1, 3), (2, 3), (2, 4)):
            A, Y = torch.stack([g[col] for g in fit]), table[[g[want] for g in fit]]
            W = torch.linalg.lstsq(A.T @ A + 1e-2 * torch.eye(A.shape[1]), A.T @ Y).solution
            sims = F.normalize(torch.stack([g[col] for g in test]) @ W, dim=-1) @ cand.T
            gold = torch.tensor([g[want] for g in test]) - 271
            rank = (sims > sims.gather(1, gold[:, None])).sum(1)
            out.append((float((rank == 0).float().mean()), float((rank < 5).float().mean())))
        print(f"  {kind:62s}{len(test):7d}{out[0][0]:20.1%}{out[0][1]:13.1%}{out[1][0]:19.1%}{out[1][1]:13.1%}{out[2][0]:26.1%}")
