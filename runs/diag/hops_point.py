"""Chains through names of several tokens, the model driving, split by the longest name on the
chain of thought (in tokens) and by whether a name on it starts as another name in the prompt
does for two tokens (the two a pass can say do not tell those apart). Same kind of questions as
hops.py asks. argv: checkpoint..."""
import random
import sys

import torch

from hops import score
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import SLOTS, chain, deref, say

for ckpt in sys.argv[1:]:
    model = load(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    tok = model.tok
    print(ckpt)
    for title, make, cut in (("implications", chain, lambda p: [x for rule in p.split(". ")[:-2] for x in rule[3:].split(" then ")]),
                             ("variables", deref, lambda p: [st.split("=")[0] for st in p.split(". ")[:-1]])):
        scripts, labels, name = [], [], make.__name__ + "_multi"
        for i in range(96):
            s, row = Script(random.Random(f"hops-{name}-{i}"), model.c.chunk, tok), []
            while True:
                prompt, answer, label, path, _ = make(s.w, True)
                if s.n + len(tok.enc(prompt)) + len(tok.enc(str(answer))) + 3 > 1024:
                    break
                s.turn(name, prompt, say(str(answer)))
                heads = [tuple(tok.enc(x)[:SLOTS]) for x in set(cut(prompt))]
                alike = any(heads.count(tuple(tok.enc(str(x))[:SLOTS])) > 1 for x in path)
                size = max((len(tok.enc(str(x))) for x in path), default=0)
                kind = "yes" if label.startswith("yes") else "no" if label.startswith("no") else "value"
                row.append(f"{kind:5s} | {len(path)} steps | " + ("no chain" if not path else "a name that starts like another" if alike else
                           "names of 1-2 tokens" if size <= 2 else "names of 3-4 tokens" if size <= 4 else "names of 5-8 tokens"))
            scripts.append(s.conv())
            labels.append(row)
        sc, rows = score(model, as_tensor(scripts, 1024, model.c.chunk), labels), {}
        for lab in {k[0] for k in sc}:  # by kind of name, then by depth
            kind, steps, names = lab.split(" | ")
            for key in ((names, "any depth"), (names, "1-3 steps" if int(steps[0]) <= 3 else "4-7 steps")):
                row = rows.setdefault(key, [0, 0, 0])
                row[0], row[1], row[2] = row[0] + sc[lab, "gate"], row[1] + sc[lab, "n"], row[2] + sc[lab, "passes"]
        for (names, depth), (right, n, passes) in sorted(rows.items()):
            if names != "no chain" or depth == "any depth":
                print(f"  {title:13s} {names:32s} {depth:10s} {right / n:6.1%} of {n:4d}, {passes / n:.2f} passes")
