"""Does a model follow rules, or does it know the 48 words its rules were written with? Implication
questions (`slm.tasks.chain` with names of one token and of several, and `both`: rules with two
things) asked three times: with names from the 48 pool words, from the words of the vocabulary that
training may use as names, and from the words held out of that (one in eight: `slm.tasks.held`).
Same generators and seeds, so the questions differ in their words alone; the model driving (its own
thoughts and gate). For a model trained before 16 November's change both wider pools are new.
argv: checkpoint [conversations per row]   (from a code folder that has World.pool, with PYTHONPATH=.)"""
import sys

import torch

import slm.tasks as T
from hops import build, score
from slm.model import load

model = load(sys.argv[1], "cuda" if torch.cuda.is_available() else "cpu")
n, tok = int(sys.argv[2]) if len(sys.argv) > 2 else 48, model.tok
names = [x for x in tok.words if len(x) > 1 and x not in T.STOP]
pools = (("the 48 pool words", tuple(T.WORDS)),
         ("vocabulary words training may use", tuple(x for x in names if not T.held(x))),
         ("vocabulary words held out", tuple(x for x in names if T.held(x))))


def chain_and(w, multi):
    return T.both(w)


print(f"{sys.argv[1]}: {n} conversations of 1,024 tokens a row, the model driving; names from 48, {len(pools[1][1])} and {len(pools[2][1])} words")
print(f"{'questions':34s}{'names from':36s}{'all':>7s}{'yes':>8s}{'hard no':>9s}{'other no':>10s}{'passes':>8s}{'turns':>7s}")
for title, make, multi in (("implication chains", T.chain, False), ("chains, names of 1 or more tokens", T.chain, True), ("rules with two things", chain_and, False)):
    for where, pool in pools:
        T.World.pool = lambda self, pool=pool: pool
        sc = score(model, *build(make, multi, n, 1024, model))
        kinds = sorted({k[0] for k in sc})
        yes = [k for k in kinds if k.startswith("yes")]
        hard = [k for k in kinds if k not in yes and ("hard" in k or "lacks" in k)]
        part = lambda rows: f"{sum(sc[k, 'gate'] for k in rows) / max(1, sum(sc[k, 'n'] for k in rows)):.1%}"
        turns = sum(sc[k, "n"] for k in kinds)
        print(f"{title:34s}{where:36s}{part(kinds):>7s}{part(yes):>8s}{part(hard):>9s}{part([k for k in kinds if k not in yes and k not in hard]):>10s}"
              f"{sum(sc[k, 'passes'] for k in kinds) / turns:8.2f}{turns:7d}")
