"""Can a model read the word that stands BEFORE the word it looks up? The two one-lookup questions
of `slm.tasks.before` on the statements of `both`, by kind, teacher-forced with the model's own
gate: "what gives p?" (the answer always stands before p: `if d then p`) and "what goes with x?"
(the other thing of a rule with two: after x in `if x and p`, before it in `if p and x`), and
"nothing" where no such rule is there.
argv: checkpoint... (from a code folder that has slm.tasks.before, with PYTHONPATH=.)"""
import random
import sys
from collections import Counter

import torch

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import before, say

dev = "cuda" if torch.cuda.is_available() else "cpu"
for ckpt in sys.argv[1:]:
    model = load(ckpt, dev)
    tok, scripts, asked = model.tok, [], []
    for i in range(96):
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
    right, count, passes = Counter(), Counter(), Counter()
    with torch.no_grad():
        for s in range(0, len(conv), 16):
            part = conv[s:s + 16].to(dev).long()
            idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
            logits, info = model(idx)
            said = logits.argmax(-1)
            for b in range(len(part)):
                for j, kind in enumerate(asked[s + b], 1):
                    p = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1  # the position that says the answer
                    for key in (kind, "every question"):
                        right[key] += int(said[b, p] == idx[b, p + 1])
                        count[key] += 1
    print(f"{ckpt}: {count['every question']} questions, the gate deciding")
    for kind in sorted(count, key=lambda k: (k == "every question", k)):
        print(f"  {kind:60s}{right[kind] / count[kind]:8.1%} of {count[kind]:4d}")
