"""Chains with multi-token atoms, split by whether the chain of thought would have fitted the old
layout (a pass per token: at most 7 tokens on the path) or only fits the new one (a pass per item).
A model trained on the old layout never saw the second kind. Same questions as hops.py asks.
Needs the code that packs a chain as items. argv: checkpoint..."""
import random
import sys

import torch

from hops import score
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import chain, deref, say

for ckpt in sys.argv[1:]:
    model = load(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    tok = model.tok
    print(ckpt)
    for title, make in (("implications, multi-token atoms", chain), ("variables, multi-token names", deref)):
        scripts, labels, name = [], [], make.__name__ + "_multi"
        for i in range(96):
            s, row = Script(random.Random(f"hops-{name}-{i}"), model.c.chunk, tok), []
            while True:
                prompt, answer, label, path, _ = make(s.w, True)
                if s.n + len(tok.enc(prompt)) + len(tok.enc(str(answer))) + 3 > 1024:
                    break
                s.turn(name, prompt, say(str(answer)))
                kind = "yes" if label.startswith("yes") else "no, hard" if label.endswith("hard") else "no, easy" if label.startswith("no") else "value"
                row.append(f"{kind:9s} | {'path of up to 7 tokens' if sum(len(tok.enc(str(x))) for x in path) <= 7 else 'longer path'}")
            scripts.append(s.conv())
            labels.append(row)
        sc = score(model, as_tensor(scripts, 1024, model.c.chunk), labels)
        for lab in sorted({k[0] for k in sc}):
            print(f"  {title:32s} {lab:36s} {sc[lab, 'gate'] / sc[lab, 'n']:6.1%} of {sc[lab, 'n']:4d}, {sc[lab, 'passes'] / sc[lab, 'n']:.2f} passes")
