"""Chains whose rules can need two things (`slm.tasks.both`, the task `chain_and`), the model
driving: its own thoughts, its own gate. By kind of question, and for the two kinds that tell
whether a second thing is checked: "yes" through rules with a second thing, and "no" where the
links lead from the stated atom to the asked one and a rule on the way lacks its second thing.
A model that follows the links and does not check gets every one of the latter wrong.
argv: checkpoint... (from the project folder, with PYTHONPATH=.)"""
import random
import sys

import torch

from hops import score
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import both, say

ROWS = (  # title, which questions
    ("every question", lambda q: True),
    ("yes", lambda q: q["yes"]),
    ("  no rule on the way has a second thing", lambda q: q["yes"] and q["two"] == 0),
    ("  1 rule on the way has one", lambda q: q["yes"] and q["two"] == 1),
    ("  2 or more have one", lambda q: q["yes"] and q["two"] >= 2),
    ("  every second thing is said before its rule", lambda q: q["yes"] and q["two"] and not q["after"]),
    ("  one or more is said after its rule", lambda q: q["yes"] and q["two"] and q["after"]),
    ("  every second thing stands after the first thing of its rule", lambda q: q["yes"] and q["two"] and not any("before the first" in s for s in q["how"])),
    ("  one or more stands before it (code that says so: from 16 November, 19:50)", lambda q: q["yes"] and any("before the first" in s for s in q["how"])),
    ("  none of them had to be worked out", lambda q: q["yes"] and q["two"] and not q.get("derived")),
    ("  one or more follows from something that is said", lambda q: q["yes"] and q.get("derived", 0) > 0),
    ("  1-3 steps", lambda q: q["yes"] and q["steps"] <= 3),
    ("  4-7 steps", lambda q: q["yes"] and q["steps"] >= 4),
    ("no: a rule on the way lacks its second thing", lambda q: q["kind"] == "blocked"),
    ("  the first rule is the one", lambda q: q["kind"] == "blocked" and q["steps"] == 1),
    ("  a later rule is", lambda q: q["kind"] == "blocked" and q["steps"] > 1),
    ("  nothing says it and no rule gives it", lambda q: q["kind"] == "blocked" and q["how"][-1].startswith(("the second thing of", "nothing gives"))),
    ("  a rule gives it, from something that is not said", lambda q: q["kind"] == "blocked" and q["how"][-1].startswith("what the second thing follows from")),
    ("no: asked backwards", lambda q: q["kind"] == "backwards"),
    ("no: not linked", lambda q: q["kind"] == "apart"),
)

for ckpt in sys.argv[1:]:
    model = load(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    tok, scripts, labels, asked = model.tok, [], [], []
    for i in range(128):
        s, row = Script(random.Random(f"hops-chain_and-{i}"), model.c.chunk, tok), []
        while True:
            prompt, answer, kind, path, met = both(s.w)
            if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
                break
            s.turn("chain_and", prompt, say(answer))
            asked.append({**met, "yes": answer == "yes", "steps": len(path), "how": met["steps"],
                          "kind": "yes" if answer == "yes" else "blocked" if "second" in kind else "backwards" if "backwards" in kind else "apart"})
            row.append(len(asked) - 1)
        scripts.append(s.conv())
        labels.append(row)
    sc = score(model, as_tensor(scripts, 1024, model.c.chunk), labels)
    print(f"{ckpt}: {len(asked)} questions")
    for title, which in ROWS:
        mine = [i for i, q in enumerate(asked) if which(q)]
        if mine:
            print(f"  {title:52s} {sum(sc[i, 'gate'] for i in mine) / len(mine):6.1%} of {len(mine):4d}, {sum(sc[i, 'passes'] for i in mine) / len(mine):.2f} passes")
    n = len(asked)
    print(f"  following the links without checking would score {sum(q['kind'] != 'blocked' for q in asked) / n:.1%}; always no, {sum(not q['yes'] for q in asked) / n:.1%}")
