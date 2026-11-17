"""Was a model learning the passes of a worked-out second thing slowly, or not at all? The
probability it gives the right token at each kind of pass (data's thoughts read back, every pass
forced), and that token's rank. CPU, 16 conversations. argv: checkpoint..."""
import random
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import both, said, say, unpack

for ckpt in sys.argv[1:]:
    model = load(ckpt, "cpu")
    tok, scripts, asked = model.tok, [], []
    for i in range(12):
        s, row = Script(random.Random(f"hops-chain_and-{i}"), model.c.chunk, tok), []
        while True:
            prompt, answer, kind, path, met = both(s.w)
            if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
                break
            s.turn("chain_and", prompt, say(answer))
            if path:
                s.turns[-1].trace = {0: said(s.w, path)}
            steps = list(met["steps"])
            for k, (what, step) in enumerate(zip(steps, path)):  # which way round is the rule written whose second thing a pass names?
                if what == "the second thing of the next rule, named":
                    steps[k] = what + (": written before the first (if p and x)" if f"if {step} and " in prompt else ": written after it (if x and p)")
                elif what.startswith("a rule whose second thing was just named"):
                    p2 = path[k - 1]
                    steps[k] = "a rule whose second thing was just named" + (": written before the first (if p and x)" if f"if {p2} and " in prompt else ": written after it (if x and p)")
            row.append(steps + [met["end"]])
        scripts.append(s.conv())
        asked.append(row)
    conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
    prob, rank, top = defaultdict(list), defaultdict(list), defaultdict(list)
    with torch.no_grad():
        for s in range(0, len(conv), 4):
            part = conv[s:s + 4].long()
            idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
            at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))
            h, _, _, table, *_ = model(idx, thr=1.0, deep=True, thoughts=at if model.c.feed else None, points=aim if model.c.point else None)
            for b in range(len(part)):
                for j, steps in enumerate(asked[s + b], 1):
                    p = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1
                    gold = [int(x) for x in at[b, :, 0, p] if x >= 0] + [int(idx[b, p + 1])]
                    for r, (what, g) in enumerate(zip(steps, gold)):
                        logp = F.linear(h[r][b, p], table).float().log_softmax(-1)
                        prob[what].append(logp[g].exp().item())
                        rank[what].append(int((logp > logp[g]).sum()) + 1)
                        top[what].append(logp.max().exp().item())
    print(ckpt)
    print(f"  {'what the pass has to do':76s}{'passes':>7s}{'p(right)':>10s}{'rank 1':>8s}{'rank <= 3':>10s}{'median rank':>12s}{'p(said)':>9s}")
    for what in sorted(prob, key=lambda w: (w.startswith(("yes", "no")), w)):
        n, rk = len(prob[what]), sorted(rank[what])
        print(f"  {what:76s}{n:7d}{sum(prob[what]) / n:10.3f}{sum(x == 1 for x in rk) / n:8.1%}{sum(x <= 3 for x in rk) / n:10.1%}{rk[n // 2]:12d}{sum(top[what]) / n:9.3f}")
