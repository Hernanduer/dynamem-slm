"""Which step of a chain with two-thing rules (`slm.tasks.both`) does a model get wrong? Every
pass is scored on its own, with the data's thoughts read back before it (as in training): the
tokens the pass says against the step's, every slot the step fills (until 16 November, 22:00,
the first slot alone: a review's finding), and at the pass after the last step the answer. A
step of two tokens also shows how often its first alone is right. By what the pass has to
do; "first miss" counts the questions whose first wrong pass is of that kind.
argv: checkpoint... (from the project folder, with PYTHONPATH=.)"""
import random
import sys
from collections import Counter

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import both, said, say, unpack

dev = "cuda" if torch.cuda.is_available() else "cpu"
for ckpt in sys.argv[1:]:
    model = load(ckpt, dev)
    tok, scripts, asked = model.tok, [], []
    for i in range(128):
        s, row = Script(random.Random(f"hops-chain_and-{i}"), model.c.chunk, tok), []
        while True:
            prompt, answer, kind, path, met = both(s.w)
            if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
                break
            s.turn("chain_and", prompt, say(answer))
            if path:
                s.turns[-1].trace = {0: said(s.w, path)}
            row.append(met["steps"] + [met["end"]])
        scripts.append(s.conv())
        asked.append(row)
    conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
    right, count, first, lead, pairs = Counter(), Counter(), Counter(), Counter(), Counter()
    with torch.no_grad():
        for s in range(0, len(conv), 16):
            part = conv[s:s + 16].to(dev).long()
            idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
            at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))  # at the position that says it
            h, _, _, table, *_ = model(idx, thr=1.0, deep=True, thoughts=at if model.c.feed else None, points=aim if model.c.point else None)
            for b in range(len(part)):
                for j, steps in enumerate(asked[s + b], 1):
                    p = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1  # the position that says the answer's first token
                    gold = [[int(x) for x in at[b, r, :, p] if x >= 0] for r in range(at.shape[1]) if at[b, r, 0, p] >= 0] + [[int(idx[b, p + 1])]]
                    assert len(gold) == len(steps), (gold, steps)
                    out = [[int(F.linear(model.slot(h[r][b, p], k), table).argmax()) for k in range(len(g))] for r, g in enumerate(gold)]
                    ok = [o == g for o, g in zip(out, gold)]
                    for r, (what, good) in enumerate(zip(steps, ok)):
                        for key in (what, what + (", at the first pass" if r == 0 else ", at a later pass")):
                            right[key] += good
                            count[key] += 1
                            pairs[key] += len(gold[r]) > 1
                            lead[key] += len(gold[r]) > 1 and out[r][0] == gold[r][0]
                    count["whole"] += 1
                    right["whole"] += all(ok)
                    if not all(ok):
                        first[steps[ok.index(False)]] += 1
    print(f"{ckpt}: {count['whole']} questions, every pass right in {right['whole'] / count['whole']:.1%}")
    print(f"  {'what the pass has to do':88s}{'passes':>8s}{'right':>8s}{'first miss of its question':>28s}{'  first token of two':>21s}")
    for what in sorted(set(count) - {"whole"}, key=lambda w: (w.startswith(("yes", "no")), w)):
        print(f"  {what:88s}{count[what]:8d}{right[what] / count[what]:8.1%}" + (f"{first[what]:28d}" if " pass" not in what else f"{'':28s}")
              + (f"{lead[what] / pairs[what]:21.1%}" if pairs[what] else ""))
