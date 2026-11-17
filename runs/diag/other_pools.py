"""Which tasks are tied to the words of their pools? The fixed test conversations as they are, and
again with one pool of `slm.tasks` at a time (the logic atoms, the names, the attributes, the
people, things, colours, animals and foods of the passages) replaced by as many words of the
vocabulary that no task conversation uses. Same seeds, so the questions differ in those words
alone. Teacher-forced, the model's own gate and thoughts. Lists the tasks that move.
argv: checkpoint [conversations]   (from a code folder, with PYTHONPATH=.)"""
import random
import sys

import torch

import slm.tasks as T
from evaluate import by_name, teacher_forced
from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tok import PAD

model = load(sys.argv[1], "cuda" if torch.cuda.is_available() else "cpu")
n, tok = int(sys.argv[2]) if len(sys.argv) > 2 else 64, model.tok
seen = as_tensor(fixed_convs(300, 1024, model.c.chunk, "train", tok), 1024, model.c.chunk)[0][:, 0].long()
seen = set(seen[seen != PAD].unique().tolist())
free = [w for i, w in enumerate(tok.words) if tok.enc(w)[0] not in seen and len(w) >= 3]
random.Random(0).shuffle(free)


def scores():
    data = as_tensor(fixed_convs(n, 1024, model.c.chunk, "test", tok), 1024, model.c.chunk)
    return by_name(teacher_forced(model, data, True, 0.5)[0])


base = scores()
rate = lambda s, k: s[k, 0] / max(1, s[k, 1])
print(f"{sys.argv[1]}: {n} conversations of 1,024 tokens, teacher-forced; {len(free)} vocabulary words appear in no task conversation")
print(f"as they are: {sum(v for (k, j), v in base.items() if j == 0) / sum(v for (k, j), v in base.items() if j == 1):.1%} of {sum(v for (k, j), v in base.items() if j == 1)} turns")
for name in ("WORDS", "NAMES", "ATTRS", "PEOPLE", "THINGS", "COLORS", "ANIMALS", "FOODS"):
    old = getattr(T, name)
    setattr(T, name, type(old)(free[:len(old)]) if not isinstance(old, str) else old)
    try:
        new = scores()
    except Exception as e:  # a generator that needs more of its pool than being words
        print(f"{name}: {type(e).__name__}: {e}")
        continue
    finally:
        setattr(T, name, old)
    moved = sorted((rate(new, k) - rate(base, k), k) for k in {k for k, j in base} if min(base[k, 1], new[k, 1]) >= 15 and abs(rate(new, k) - rate(base, k)) >= 0.04)
    total = sum(v for (k, j), v in new.items() if j == 0) / sum(v for (k, j), v in new.items() if j == 1)
    print(f"{name} ({len(old)} words: {' '.join(old[:4])} ... -> {' '.join(free[:4])} ...): all {total:.1%}; "
          + ("; ".join(f"{k} {rate(base, k):.0%} -> {rate(new, k):.0%} ({new[k, 1]})" for d, k in moved) or "no task moves 4 points"))
