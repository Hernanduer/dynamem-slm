"""Questions asked in a wording that training never shows.

The same problems are asked four ways: the first wording, another trained one (`slm.tasks.WORDED`), and the two wordings
of `slm.tasks.UNSEEN`, which no training turn has and which are made only of words the model has as tokens. The answer
and everything before the question are the same in all four. A model that reads its questions answers the four alike;
one that knows them by their look does not. (After a look at Tiny 2.1, whose test keeps one question template of every
relation out of training. `unseen1.py` is the first version, with its own table of eight questions, for code folders
from before the wordings were one table: it made the numbers of note N089.)

    PYTHONPATH=. python runs/diag/unseen.py CKPT [conversations per wording, default 64]

The model drives (its own thoughts, the gate deciding). Run from a code folder (its slm/tasks.py asks the questions); the
scoring is here, not `hops.score`, so that the folder's own hops.py does not matter."""
import random
import re
import sys
from collections import Counter

import torch
import torch.nn.functional as F

import slm.tasks as T
from probe import Script
from slm.data import as_tensor
from slm.model import load

GEN = {name: gen for name, gen, _ in T.TASKS}
FILL = ("remember", "write")  # turns that give the others something to ask about; they are asked as they come and not scored
NAMES = FILL + ("chain", "chain_and", "chain_not", "gives", "with", "order", "who", "color", "where", "deref", "add", "sub", "bigger", "arith", "read", "recall")
WAYS = ("the first wording", "another trained wording", "unseen 1", "unseen 2")
T.VARIED = False  # a problem is made in its first wording, bare; the four ways are put on it here


def fill(model, way, n):
    enc = model.tok.enc
    scripts, labels, rows = [], [], []
    for i in range(n):
        s, row, miss, k, used = Script(random.Random(f"unseen-{i}"), model.c.chunk, model.tok), [], 0, 0, 1
        pick = random.Random(f"unseen-pick-{i}")  # the same choices whatever the wording: the four ways ask the same problems
        while miss < 40:
            name = NAMES[k % len(NAMES)]
            k += 1
            s.w.trace, s.w.spots, s.w.q, s.w.touch = {}, {}, None, None
            got = GEN[name](s.w)
            kind, fact = (s.w.q or (None,))[0], s.w.touch
            if not got or not (name in FILL or kind in T.UNSEEN and (name != "recall" or fact in s.stated)):
                miss += 1
                continue
            forms = (T.WORDED[kind][0], pick.choice(T.WORDED[kind][1:]), *T.UNSEEN[kind]) if name not in FILL else ()
            prompts = [T.first(s.w, got[0], form) for form in forms] or [got[0]] * 4
            most = max(len(enc(p)) for p in prompts)
            if most > T.ROOM:
                miss += 1
                continue
            if used + most + 24 > 1024:
                break
            s.turn(name, prompts[way], got[1], fact if name in ("remember", "recall") else None)
            used += len(s.turns[-1].toks) - len(enc(prompts[way])) + most  # the same in the four ways: they stop at the same turn
            rows.append(None if name in FILL else kind)
            row.append(len(rows) - 1)
        scripts.append(s.conv())
        labels.append(row)
    return score(model, as_tensor(scripts, 1024, model.c.chunk), labels), rows


@torch.no_grad()
def score(model, data, labels, thr=0.5, batch=16):
    """Is each turn right with the gate deciding, as the model is used: a pass over the conversation in which a token
    whose gate and thought say go on runs past the eighth pass, up to the model's cap (`SLM.beyond`), as `evaluate.py`'s
    columns and a conversation do. -> per label: right turns ("gate") and turns ("n").

    Until 19 November this was `hops.score`'s "gate" column, read from a pass with `deep`, which ends every token at the
    eighth pass: on a model with a cap of 100 a turn whose answer needs a later pass was scored on a cut answer (1 turn
    of about 370 on `exp-mxh-sf-g0`; the user: "fix the scorer even if it's only .3%"). Only the positions whose next
    token is to be produced are scored, and the pass ends when no real token is still running."""
    dev, out = next(model.parameters()).device, Counter()
    conv = data[0]
    for s in range(0, len(conv), batch):
        idx, mask, _, turn = conv[s:s + batch, :4].to(dev).long().unbind(1)
        told = mask[:, 1:] > 0  # positions whose next token the model has to produce
        states, info = model(idx, thr=thr, head=False)
        b, t = told.nonzero().unbind(1)
        wrong = torch.zeros_like(told).index_put((b, t), F.linear(states[b, t], info["table"]).argmax(-1) != idx[b, t + 1])
        for i in range(len(idx)):
            bad = set(turn[i, 1:][wrong[i]].tolist())
            for j, label in enumerate(labels[s + i], 1):
                out[label, "gate"] += j not in bad
                out[label, "n"] += 1
    return out


ckpt, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64
torch.manual_seed(0)
model = load(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
spelt = sorted({w for forms in T.UNSEEN.values() for u in forms for w in re.findall(r"[a-z]+", re.sub(r"\{\d*\}", " ", u)) if len(model.tok.enc(w)) != 1})
print(f"{ckpt}: the same problems asked four ways, {n} conversations each; words of the unseen wordings the model has no token for: {spelt or 'none'}")
got = [fill(model, way, n) for way in range(4)]
assert len({tuple(rows) for _, rows in got}) == 1, "the four ways did not ask the same problems"
print(f"  {'question':24s}" + "".join(f"{w:>26s}" for w in WAYS) + f"{'turns':>7s}   the two unseen wordings")
total, old = [[0, 0] for _ in WAYS], [[0, 0] for _ in WAYS]
for kind in T.UNSEEN:
    line, turns = f"  {T.WORDED[kind][0]:24s}", 0
    for way, (sc, rows) in enumerate(got):
        idx = [i for i, k in enumerate(rows) if k == kind]
        right = sum(sc[i, "gate"] for i in idx)
        for t in (total, old)[:1 + (kind in ("true", "gives", "with", "most", "has", "likes", "color", "where"))]:
            t[way][0] += right
            t[way][1] += len(idx)
        line += f"{right / max(1, len(idx)):26.1%}"
        turns = len(idx)
    print(line + f"{turns:7d}   " + " | ".join(T.UNSEEN[kind]))
print(f"  {'every question':24s}" + "".join(f"{r / max(1, t):26.1%}" for r, t in total) + f"{total[0][1]:7d}")
print(f"  {'the first eight (N089)':24s}" + "".join(f"{r / max(1, t):26.1%}" for r, t in old) + f"{old[0][1]:7d}")
