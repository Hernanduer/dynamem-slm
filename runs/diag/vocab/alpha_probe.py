"""Gemini Neon's claim (vocabulary review, 19 November): give an unseen word a vector near a known word's and the model
writes the known word; give it a vector far from it and the model writes it exactly. Reproduced here on a trained model,
nothing trained: each new word gets  |s| * (a * s^ + sqrt(1 - a^2) * u^)  with s its near word's vector and u^ a random
unit vector at right angles to it, and is then asked for in question kinds whose answer is the word itself.

    cd runs/diag/code-nh && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=.:../bench \
        ../../../.venv/bin/python -B ../vocab/alpha_probe.py ../../exp-mxh-dn-g0/model.pt
"""
import random
import sys
from collections import Counter, defaultdict

import torch

from common import answer, load_model
from slm.model import grow

PAIRS = [("exceptional", "amazing"), ("marvelous", "wonderful"), ("incorporate", "add"), ("sandra", "mary"),
         ("felicia", "lily"), ("gazebo", "shed"), ("vermilion", "red"), ("crimson", "pink"), ("journeyed", "went"),
         ("automobile", "car"), ("feline", "cat"), ("canine", "dog"), ("physician", "doctor"), ("infant", "baby"),
         ("vessel", "boat"), ("cottage", "house"), ("abysmal", "terrible"), ("discard", "throw"), ("tempest", "storm"),
         ("pergola", "fence"), ("daniel", "tom"), ("purchase", "buy"), ("hallway", "hall"), ("reply", "answer")]
ALONE = [("where", "The pig is under the {x}. The owl is in the yard. What spot is the pig at?", "under the {x}"),
         ("who", "{X} likes berries. Sue likes carrots. Jose likes pie. Who is the one that likes berries?", "{X}"),
         ("if", "say {x} if {hi} > {lo} else juice", "{x}"),
         ("if", "Ok, say ship if {lo} > {hi}, and {x} if not", "{x}"),
         ("var_if", "wilbur={hi}. push={n}. if wilbur > {lo} then say {x}, else say cup", "{x}"),
         ("order", "{x} > mia. mia > sue. tell me who is biggest.", "{x}"),
         ("either", "The curtain is not with Max. The curtain is with Max or {X}. The curtain is with who?", "{X}"),
         ("gives", "if cup then lake. lamp is true. if {x} then cup. what is it that gives cup?", "{x}")]
NEAR = [("where", "The pig is under the {x}. The owl is under the {s}. What spot is the pig at?", "under the {x}"),
        ("who", "{X} likes berries. {S} likes carrots. Jose likes pie. Who is the one that likes berries?", "{X}"),
        ("if", "say {x} if {hi} > {lo} else {s}", "{x}"),
        ("order", "{x} > {s}. {s} > sue. tell me who is biggest.", "{x}")]
# The numbers of a comparison are drawn for each word and form (the same for every model and mix), both of two digits:
# with one pair for all words (13 > 5, until 12:40 on 19 November) one comparison a model got wrong emptied a whole form.

base = load_model(sys.argv[1])
pairs = [(n, s) for n, s in PAIRS if n not in base.tok and s in base.tok]
print(f"{len(pairs)} pairs of {len(PAIRS)}; left out:", [p for p in PAIRS if p not in pairs])
pairs = pairs[:16]
model = grow(base, [n for n, _ in pairs]).eval()
ids = {w: model.tok.words.index(w) for pair in pairs for w in pair}
had = base.vocab.detach().clone()
drawn = model.vocab.detach().clone()  # what `grow` gives a new word: a rare word's mean, with noise


def setup(a):
    """The new words' vectors for this mix; None: what `grow` drew; "same": the known words themselves are asked for."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, s in pairs:
            v = had[ids[s]]
            u = torch.randn(v.shape, generator=g)
            u = u - (u @ v) / (v @ v) * v
            mix = v.norm() * (a * v / v.norm() + (1 - a * a) ** 0.5 * u / u.norm()) if a is not None else drawn[ids[n]]
            model.vocab[ids[n]] = mix
    model._table.clear()


def ask(tag, swap=False):
    rows = []
    for n, s in pairs:
        x, d = (s, n) if swap else (n, s)  # swap: the known word is the answer (the question kinds' own ceiling)
        for where, forms in (("alone", ALONE), ("near", NEAR)):
            for kind, q, a in forms:
                r = random.Random(f"{n}-{where}-{kind}-{q[:12]}")  # by the unseen word, whichever of the pair is asked for
                hi = r.randint(40, 99)
                f = {"x": x, "X": x.capitalize(), "s": d, "S": d.capitalize(), "hi": hi, "lo": r.randint(10, hi - 15), "n": r.randint(10, 99)}
                rows.append((where, kind, x, d, q.format(**f), a.format(**f)))
    got = answer(model, [r[4] for r in rows], batch=64, max_gen=12)
    hit, wrote, by = Counter(), Counter(), defaultdict(Counter)
    for (where, kind, x, d, q, a), (reply, *_) in zip(rows, got):
        r = reply.strip()
        ok = r == a
        hit[where] += ok
        hit[where, "n"] += 1
        by[kind][ok] += 1
        if not ok:
            low = r.lower().split()
            wrote["the near word" if d in low else "nothing" if not low else "another word"] += 1
            if len(by["eg"]) < 4:
                by["eg"][f"{a!r} -> {r!r}"] += 1
    kinds = "  ".join(f"{k} {c[True]}/{c[True] + c[False]}" for k, c in by.items() if k != "eg")
    print(f"{tag:>12}  alone {hit['alone']:3}/{hit['alone', 'n']}  with the near word beside it {hit['near']:3}/{hit['near', 'n']}"
          f"  | misses: {dict(wrote)}\n{'':14}{kinds}\n{'':14}{list(by['eg'])}", flush=True)


setup(None)
ask("known words", swap=True)
ask("grow's draw")
for a in (0.0, 0.5, 0.8, 0.85, 0.9, 0.95, 1.0):
    setup(a)
    ask(f"a = {a}")
