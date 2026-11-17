"""Which position does the look when the key of a lookup is a word of the question? For the direct
questions of `slm.tasks.before` ("what gives p?", "what goes with x?") a linear read-out of the
ANSWER word from the state after the first pass at three positions: the key's own (the last word
of the question), the "?" after it, and the position that says the answer. If the answer is
already at the key's position, that position looked it up and the answering position copies:
a route a thought read back cannot take (no position of the prompt ever sees a thought).
Least squares from the state to the answer's input vector, fitted on two thirds of the
conversations, tried on the rest; nearest of all word tokens. CPU. argv: checkpoint [conversations]."""
import random
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import before, say

model = load(sys.argv[1], "cpu")
many = int(sys.argv[2]) if len(sys.argv) > 2 else 36
tok, scripts, asked = model.tok, [], []
for i in range(many):
    s, row = Script(random.Random(f"before-{i}"), model.c.chunk, tok), []
    while True:
        form = ("gives", "with")[len(row) % 2]
        prompt, answer, kind = before(s.w, form)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn(form, prompt, say(answer))
        row.append(f"what {'gives' if form == 'gives' else 'goes with'} it? {kind}")
    scripts.append(s.conv())
    asked.append(row)
conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
rows = defaultdict(list)  # kind -> (conversation, [state at key, at "?", at the answering position], answer token, right)
with torch.no_grad():
    table = model.table(read=True).float()
    for s in range(0, len(conv), 6):
        part = conv[s:s + 6].long()
        idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
        logits, _ = model(idx)
        h = model(idx, thr=1.0, deep=True)[0]
        one = h[0].float()
        for b in range(len(part)):
            for j, kind in enumerate(asked[s + b], 1):
                p = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1
                if "nothing" in kind or " no rule" in kind or "in no rule" in kind:
                    continue
                rows[kind].append((s + b, [one[b, p - 2], one[b, p - 1], one[b, p]], int(idx[b, p + 1]), int(logits[b, p].argmax() == idx[b, p + 1])))
    cand, cut = F.normalize(table[271:], dim=-1), many * 2 // 3
    print(f"{sys.argv[1]}: the answer word, read off three positions after the first pass ({many} conversations; fitted on {cut}, tried on the rest)")
    print(f"  {'the question':58s}{'tried':>7s}{'answered':>10s}{'  at the key':>13s}{'  at the ?':>11s}{'  where it is said':>19s}")
    for kind, got in sorted(rows.items()):
        fit, test = [g for g in got if g[0] < cut], [g for g in got if g[0] >= cut]
        out = []
        for col in range(3):
            A, Y = torch.stack([g[1][col] for g in fit]), table[[g[2] for g in fit]]
            W = torch.linalg.lstsq(A.T @ A + 1e-2 * torch.eye(A.shape[1]), A.T @ Y).solution
            sims = F.normalize(torch.stack([g[1][col] for g in test]) @ W, dim=-1) @ cand.T
            gold = torch.tensor([g[2] for g in test]) - 271
            out.append(float(((sims > sims.gather(1, gold[:, None])).sum(1) == 0).float().mean()))
        print(f"  {kind:58s}{len(test):7d}{sum(g[3] for g in test) / len(test):10.1%}{out[0]:13.1%}{out[1]:11.1%}{out[2]:19.1%}")
