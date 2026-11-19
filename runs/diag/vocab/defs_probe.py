"""What does a short dictionary definition give, with nothing trained? (19 November, D108: Simple English Wiktionary,
definitions "within relatively strict word count".)

    .venv/bin/python -I runs/diag/vocab/defs_probe.py data/dict/simplewiktionary/defs.tsv runs/exp-mxh-df-g0/vocab.pt [BENCH.jsonl ...]

1. Cover: how many of the model's words, and of the unlisted words of the benchmark prompts given, have a definition.
2. How simple the definitions are for us: the share of their words that are on the model's list, by word limit.
3. A vector from a definition, the plainest way: the mean of the vectors of the first N listed words of a word's first
   definition (the word itself and its inflections left out; frequent words weighted down). For the words the model has,
   where does the word's own vector rank against that mean among all words? This is the floor a learned way of
   composing a definition has to beat."""
import json
import math
import re
import sys
from collections import defaultdict

import torch

defs = defaultdict(list)
for line in open(sys.argv[1], encoding="utf-8"):
    w, pos, d = line.rstrip("\n").split("\t")
    defs[w.lower()].append((pos, d))
v = torch.load(sys.argv[2], map_location="cpu")
words, vec = v["words"], v["vectors"].float()
at = {w: i for i, w in enumerate(words)}
unit = vec / vec.norm(dim=1, keepdim=True)
toks = lambda d: re.findall(r"[a-z]+", d.lower())
have = [w for w in words if w in defs]
print(f"1. {len(defs)} words defined; of the model's {len(words)} words {len(have)} have a definition ({len(have) / len(words):.0%})")
for path in sys.argv[3:]:
    miss = set()
    for line in open(path):
        r = json.loads(line)
        miss.update(w.lower() for w in re.findall(r"[A-Za-z]+", r.get("prompt", "")) if w.lower() not in at)
    got = [w for w in miss if w in defs]
    print(f"   {path.split('/')[-1]}: {len(miss)} unlisted words, {len(got)} defined ({len(got) / max(1, len(miss)):.0%}); not defined e.g. {sorted(miss - set(got))[:8]}")

first = {w: toks(d[0][1]) for w, d in defs.items()}
n_tok = sum(len(t) for t in first.values())
on = sum(x in at for t in first.values() for x in t)
print(f"2. first definitions: {n_tok / len(first):.1f} words on average, {on / n_tok:.0%} of their words on the list;"
      f" every word on the list: {sum(all(x in at for x in t) for t in first.values()) / len(first):.0%} of them")
for n in (6, 8, 12, 16, 24):
    short = [t for t in first.values() if len(t) <= n]
    print(f"   {n:2} words or fewer: {len(short) / len(first):.0%} of the first definitions")


def own(w, x):  # the word itself or an inflection of it
    return x == w or x.startswith(w[:max(4, len(w) - 2)]) and abs(len(x) - len(w)) <= 3


print("3. the word's own vector against the mean of its definition's words (words the model has, the first definition):")
for n in (4, 8, 12, 16, 24):
    for name, weight in (("plain mean", lambda i: 1.0), ("frequent words weighted down", lambda i: math.log(2 + i))):
        ranks = []
        for w in have:
            ids = [at[x] for x in first[w] if x in at and not own(w, x)][:n]
            if len(ids) < 2:
                continue
            m = sum(weight(i) * vec[i] for i in ids)
            score = unit @ (m / m.norm())
            ranks.append(int((score > score[at[w]]).sum()))
        r = torch.tensor(ranks)
        print(f"   first {n:2} listed words, {name:28}: {len(ranks)} words; own vector first {float((r == 0).float().mean()):.1%}, in the first ten"
              f" {float((r < 10).float().mean()):.1%}, in the first hundred {float((r < 100).float().mean()):.1%}, median place {int(r.median()) + 1}")
