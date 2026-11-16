"""train.py with the task mix cut down.

    ONLY=chain,deref [MAXN=6] [ATOMS=bytes] python only.py <train.py args>

MAXN   most atoms in an implication chain (the generator's own limit otherwise)
ATOMS  bytes: chain atoms are made-up three-letter strings that are not on the word list
"""
import os
import random
from itertools import accumulate

import slm.tasks as T

keep = set(os.environ["ONLY"].split(","))
assert keep <= {t[0] for t in T.TASKS}, keep
T.CUM = list(accumulate(t[2] if t[0] in keep else 0 for t in T.TASKS))
MAXN = int(os.environ.get("MAXN", 0))
POOL = T.WORDS
if os.environ.get("ATOMS") == "bytes":
    listed, r, POOL = set(open("/home/lucas/agents/slm/slm/words.txt").read().split()), random.Random(0), []
    while len(POOL) < 50:
        s = r.choice("bdfgklmnprstvz") + r.choice("aeiou") + r.choice("bdfgklmnprstvz")
        if s not in listed and s not in POOL:
            POOL.append(s)


def chain(w):
    """slm.tasks.chain with the atom pool and the longest chain set from outside."""
    r = w.r
    big = MAXN or (10 if len(w.tok) else 4)
    n = r.randint(3, big)
    atoms = r.sample(POOL, n + r.randint(2, 4 if big > 4 else 2))
    cut = r.randrange(2, n - 1) if n > 3 and r.random() < 0.4 else n
    runs = [run for run in (atoms[:cut], atoms[cut:n], atoms[n:]) if run]
    rules = [f"if {a} then {b}" for run in runs for a, b in zip(run, run[1:])]
    r.shuffle(rules)
    k = r.random()
    if k < 0.65:
        run = r.choices(runs, weights=[len(run) - 1 for run in runs])[0]
        hops = r.randint(1, len(run) - 1)
        s = r.randrange(len(run) - hops)
        a, b, kind = (run[s], run[s + hops], f"yes, {hops:2d} hops") if k < 0.45 else (run[s + hops], run[s], "no, asked backwards")
    else:
        (a, b), kind = map(r.choice, r.sample(runs, 2)), "no, not linked"
    return f"{'. '.join(rules)}. {a} is true. is {b} true?", T.yn(kind.startswith("yes")), kind


if MAXN or POOL is not T.WORDS:
    T.chain = chain

if __name__ == "__main__":
    import train
    train.main()
