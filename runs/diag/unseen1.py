"""Questions asked in a wording that training never shows.

`data1.py` compares a question's first wording with its other trained wordings (`slm.tasks.WORDED`): both are drawn in
training. Here the same problems are asked four ways: the first wording, another trained one, and two wordings no
training turn has, made only of words the model has as tokens. The answer and everything before the question are the
same in all four. (After a look at Tiny 2.1, whose test keeps one question template of every relation out of training.)

    cd runs/diag/code-rec1 && PYTHONPATH=. python ../unseen.py CKPT [conversations per wording, default 32]

The model drives (its own thoughts, the gate deciding)."""
import random
import re
import sys

import torch

from hops import score
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import ROOM, TASKS

GEN = {name: gen for name, gen, _ in TASKS}
KINDS = {  # kind -> (the tasks that ask it, the trained wordings (first first), the two unseen ones)
    "is it true": (("chain", "chain_and", "chain_not"), ("is {} true?", "does {} hold?", "can we say {}?"), ("is it true that {}?", "is {} right?")),
    "what gives": (("gives",), ("what gives {}?", "what leads to {}?"), ("which thing gives {}?", "what do we need for {}?")),
    "what goes with": (("with",), ("what goes with {}?", "what does {} go with?"), ("what comes with {}?", "what is found with {}?")),
    "who has": (("who",), ("who has the {}?", "who has got the {}?", "who owns the {}?"), ("who holds the {}?", "the {} belongs to who?")),
    "who likes": (("who",), ("who likes {}?", "who loves {}?"), ("tell me who likes {}.", "who is it that likes {}?")),
    "what color": (("color",), ("what color is the {}?", "which color is the {}?", "what is the color of the {}?"), ("the {} is what color?", "what color does the {} have?")),
    "where": (("where",), ("where is the {}?", "where can we find the {}?"), ("the {} is where?", "in what place is the {}?")),
    "who is biggest": (("order",), ("who is {}?", "who is the {}?", "which one is {}?"), ("which is the {} one?", "tell me who is {}.")),
}
WAYS = ("the first wording", "another trained wording", "unseen: a few words changed", "unseen: said another way")
TASK_KINDS = {}
for kind, (names, *_) in KINDS.items():
    for name in names:
        TASK_KINDS.setdefault(name, []).append(kind)


def ask(prompt, r):
    """-> (kind, the prompt in each of the four WAYS), or None if its question is none of the trained wordings."""
    cut = prompt.rfind(". ") + 2 if ". " in prompt else 0
    q = prompt[cut:]
    for kind, (_, trained, unseen) in KINDS.items():
        for t in trained:
            m = re.fullmatch(re.escape(t).replace(r"\{\}", "(.+)"), q, re.I)
            if m:
                fit = lambda s: (s[0].upper() + s[1:] if q[0].isupper() else s).format(m[1])
                other = r.choice(trained[1:])
                return kind, [prompt[:cut] + fit(w) for w in (trained[0], other, *unseen)]
    return None


def fill(model, way, n):
    scripts, labels, rows = [], [], []
    names = list(TASK_KINDS)
    for i in range(n):
        s, row, miss, k = Script(random.Random(f"unseen-{i}"), model.c.chunk, model.tok), [], 0, 0
        pick = random.Random(f"unseen-pick-{i}")  # the same choices whatever the wording: the four ways ask the same problems
        while miss < 20:
            name = names[k % len(names)]
            k += 1
            s.w.trace, s.w.spots = {}, {}
            got = GEN[name](s.w)
            made = got and ask(got[0], pick)
            if not made or max(len(model.tok.enc(p)) for p in made[1]) > ROOM:
                miss += 1
                continue
            kind, prompts = made
            if s.n + max(len(model.tok.enc(p)) for p in prompts) + 12 > 1024:
                break
            s.turn(name, prompts[way], got[1])
            rows.append(kind)
            row.append(len(rows) - 1)
        scripts.append(s.conv())
        labels.append(row)
    return score(model, as_tensor(scripts, 1024, model.c.chunk), labels), rows


ckpt, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32
torch.manual_seed(0)
model = load(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
spelt = sorted({w for _, _, unseen in KINDS.values() for u in unseen for w in re.findall(r"[a-z]+", u) if len(model.tok.enc(w)) != 1})
print(f"{ckpt}: the same problems asked four ways, {n} conversations each; words of the unseen wordings the model has no token for: {spelt or 'none'}")
got = [fill(model, way, n) for way in range(4)]
print(f"  {'question':18s}" + "".join(f"{w:>30s}" for w in WAYS) + f"{'turns':>7s}")
total = [[0, 0] for _ in WAYS]
for kind in KINDS:
    line, turns = f"  {kind:18s}", 0
    for way, (sc, rows) in enumerate(got):
        idx = [i for i, k in enumerate(rows) if k == kind]
        right = sum(sc[i, "gate"] for i in idx)
        total[way][0] += right; total[way][1] += len(idx)
        line += f"{right / max(1, len(idx)):30.1%}"
        turns = len(idx)
    print(line + f"{turns:7d}")
print(f"  {'every question':18s}" + "".join(f"{r / max(1, t):30.1%}" for r, t in total) + f"{total[0][1]:7d}")
