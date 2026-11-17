"""`steps_and.py` for chains of `slm.tasks.both` that POINT (`slm.tasks.pointed`: each pass says its
step and points at where the next step is read off). Every pass alone, the data's thoughts and
places read back before it:

    said     the tokens the pass says against the step's (every slot)
    place    where the pass points against where the next step stands (its own query, argmax)
    nowhere  for a pass that should point at nothing: its gate says so

by what the pass has to do, and for `place` by what the NEXT step is: that is the lookup the
pointer does. argv: checkpoints. Run from a code folder that has `pointed` (runs/diag/code-point
or later)."""
import random
import sys
from collections import Counter

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm import tasks
from slm.tasks import NOWHERE, both, pointed, said, say, unpack

laid = getattr(tasks, "laid", None)  # code-point2 and later: the chain starts with a pass that says the question's thing

dev = "cuda" if torch.cuda.is_available() else "cpu"
for ckpt in sys.argv[1:]:
    model = load(ckpt, dev)
    tok, scripts, asked = model.tok, [], []
    for i in range(128 if dev == "cuda" else 24):
        s, row = Script(random.Random(f"hops-chain_and-{i}"), model.c.chunk, tok), []
        while True:
            prompt, answer, kind, path, met = both(s.w)
            if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
                break
            s.turn("chain_and", prompt, say(answer))
            steps, spots, does = laid(s.w, prompt, path, met) if laid else (path, pointed(s.w, prompt, met) if path else None, met["steps"])
            if steps:
                s.turns[-1].trace = {0: said(s.w, steps, spots)}
            if spots:
                s.turns[-1].spots = {0: tuple((i + 1, j + 1) if i >= 0 else NOWHERE for i, j in spots)}  # the prompt starts after <user>
            row.append((does + [met["end"]], bool(spots)))
        scripts.append(s.conv())
        asked.append(row)
    conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
    right, count, place, pointing, nowhere, still = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    with torch.no_grad():
        for s in range(0, len(conv), 16):
            part = conv[s:s + 16].to(dev).long()
            idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
            at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))  # at the position that says it
            h, _, _, table, keys = model(idx, thr=1.0, deep=True, thoughts=at, points=aim)
            for b in range(len(part)):
                for j, (steps, points) in enumerate(asked[s + b], 1):
                    p = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1  # the position that says the answer's first token
                    gold = [[int(x) for x in at[b, r, :, p] if x >= 0] for r in range(at.shape[1]) if at[b, r, 0, p] >= 0] + [[int(idx[b, p + 1])]]
                    assert len(gold) == len(steps), (gold, steps)
                    ok = []
                    for r, (what, g) in enumerate(zip(steps, gold)):
                        out = [int(F.linear(model.slot(h[r][b, p], k), table).argmax()) for k in range(len(g))]
                        ok.append(out == g)
                        when = ", at the first pass" if r == 0 else ", at a later pass"
                        for key in (what, what + when):
                            right[key] += out == g
                            count[key] += 1
                        if not points or r == len(gold) - 1:
                            continue
                        gate = model.says(h[r][b, p])
                        score, base = model.aims(h[r][b, p][None], keys, torch.tensor([b], device=dev), torch.tensor([p], device=dev))
                        found = float(model.finds(score)[0]) if getattr(model.c, "found", False) else 0.0  # code-point3: the best place's score counts in the gate
                        points_ = bool(gate[0] > 0) and bool(float(gate[-1]) + found > 0)
                        if getattr(model.c, "nowhere", False):  # code-point4: and only where a place beats the pointer's own "nowhere"
                            points_ = points_ and bool(score[0, 0].max() > model.nulls(h[r][b, p][None])[0, 0])
                        nxt = "then: " + steps[r + 1] if r + 1 < len(gold) - 1 else "then: the chain has ended"
                        if aim[b, r, 0, p] >= 0:
                            for key in (nxt, nxt + when):
                                pointing[key] += 1
                                place[key] += points_ and int(base) + int(score[0, 0].argmax()) == int(aim[b, r, 0, p])
                        else:
                            for key in (nxt, nxt + when):
                                still[key] += 1
                                nowhere[key] += not points_
                    count["whole"] += 1
                    right["whole"] += all(ok)
    print(f"{ckpt}: {count['whole']} questions, every pass says its step in {right['whole'] / count['whole']:.1%}")
    print(f"  {'what the pass has to say':92s}{'passes':>8s}{'said':>8s}")
    for what in sorted(set(count) - {"whole"}, key=lambda w: (w.startswith(("yes", "no")), w)):
        print(f"  {what:92s}{count[what]:8d}{right[what] / count[what]:8.1%}")
    print(f"  {'where the pass has to point: at the next step':92s}{'passes':>8s}{'place':>8s}")
    for what in sorted(pointing):
        print(f"  {what:92s}{pointing[what]:8d}{place[what] / pointing[what]:8.1%}")
    print(f"  {'where the pass has to point at nothing':92s}{'passes':>8s}{'nowhere':>8s}")
    for what in sorted(still):
        print(f"  {what:92s}{still[what]:8d}{nowhere[what] / still[what]:8.1%}")
