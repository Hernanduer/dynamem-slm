"""The lookups of `before` with the key a thought: `slm.tasks.keyed` ("what goes with what follows
a?", "what gives what goes with x?"). For each kind of question:

    whole     the answer, the model driving (its own thought read back, its gate deciding)
    thought   the first pass says the thing to look up (the data's layout, every pass run)
    answer    the pass after it says the answer, the data's thought read back

`answer` is the lookup keyed by a thought, alone. argv: checkpoints. Run from a code folder
that has `keyed` (runs/diag/code-next4 or later)."""
import random
import sys
from collections import Counter

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import keyed, said, say, unpack

dev = "cuda" if torch.cuda.is_available() else "cpu"
for ckpt in sys.argv[1:]:
    model = load(ckpt, dev)
    tok, scripts, asked = model.tok, [], []
    for i in range(96 if dev == "cuda" else 24):
        s, row = Script(random.Random(f"keyed-{i}"), model.c.chunk, tok), []
        while True:
            form = ("gives2", "with2")[len(row) % 2]
            prompt, answer, kind, thought = keyed(s.w, form)
            if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
                break
            s.turn(form, prompt, say(answer))
            s.turns[-1].trace = {0: said(s.w, [thought])}
            row.append(f"what {'gives what goes with' if form == 'gives2' else 'goes with what follows'} it? {kind}")
        scripts.append(s.conv())
        asked.append(row)
    conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
    whole, first, second, count = Counter(), Counter(), Counter(), Counter()
    with torch.no_grad():
        for s in range(0, len(conv), 16):
            part = conv[s:s + 16].to(dev).long()
            idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
            at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))
            logits, info = model(idx)
            h, _, _, table, *_ = model(idx, thr=1.0, deep=True, thoughts=at if model.c.feed else None, points=aim if model.c.point else None)
            for b in range(len(part)):
                for j, kind in enumerate(asked[s + b], 1):
                    p = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1  # the position that says the answer
                    say_ = lambda r: int(F.linear(model.slot(h[r][b, p], 0), table).argmax())
                    for key in (kind, "every question"):
                        whole[key] += int(logits[b, p].argmax() == idx[b, p + 1])
                        first[key] += int(say_(0) == at[b, 0, 0, p])
                        second[key] += int(say_(1) == idx[b, p + 1])
                        count[key] += 1
    print(f"{ckpt}: {count['every question']} questions")
    print(f"  {'':72s}{'whole':>8s}{'thought':>9s}{'answer':>8s}")
    for kind in sorted(count, key=lambda k: (k == "every question", k)):
        n = count[kind]
        print(f"  {kind:72s}{whole[kind] / n:8.1%}{first[kind] / n:9.1%}{second[kind] / n:8.1%} of {n:4d}")
