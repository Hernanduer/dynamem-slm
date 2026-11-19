"""A check of the scoring path: the model's own kinds of question (made by the frozen code's generators), asked the way the
benchmarks are asked (each as the first turn of a fresh conversation, answered by `common.answer`), graded strict.
If this is high, a low benchmark score is the model's and not the harness's.

    cd runs/diag/code-gn9 && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:../bench ../../../.venv/bin/python ../bench/sanity.py CKPT [n per task]"""
import random
import sys
from collections import Counter

import slm.tasks as T
from common import answer, load_model, norm
from probe import Script

GEN = {name: gen for name, gen, _ in T.TASKS}
NAMES = ("passage", "who", "color", "where", "every", "either", "chain", "chain_and", "chain_not", "gives", "order", "bigger")

model = load_model(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 25
prompts, golds, names = [], [], []
for name in NAMES:
    got, i = 0, 0
    while got < n and i < 50 * n:
        s = Script(random.Random(f"sanity-{name}-{i}"), model.c.chunk, model.tok)
        i += 1
        made = GEN[name](s.w)
        if not made:
            continue
        p, policy = made
        a = policy(None) if callable(policy) else policy
        if not isinstance(a, str):
            continue
        prompts.append(p)
        golds.append(a)
        names.append(name)
        got += 1
replies = answer(model, prompts)
right, total = Counter(), Counter()
for name, g, (rep, calls, trunc, _) in zip(names, golds, replies):
    total[name] += 1
    right[name] += calls == 0 and not trunc and norm(rep) == norm(g)
for name in NAMES:
    print(f"{name:10s} {right[name]:3d}/{total[name]:3d}")
print(f"{'all':10s} {sum(right.values())}/{sum(total.values())} = {sum(right.values()) / sum(total.values()):.1%}")
for p, g, (rep, *_ ) in list(zip(prompts, golds, replies))[::max(1, len(prompts) // 6)]:
    print(f"  {p[:150]!r} -> want {g!r}, said {rep!r}")
