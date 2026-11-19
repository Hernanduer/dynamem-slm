"""Gemini Neon's claim (vocabulary review, 19 November): the word table holds an ending as one shift, so a word's vector
plus the shift lands on its inflected form. Checked on every pair of the list (stem, stem + ending), leaving the pair
itself out of the mean shift: where does the inflected form rank among all words by cosine (the stem itself aside)?

    .venv/bin/python -I runs/diag/vocab/morph_probe.py runs/exp-mxh-dn-g0/vocab.pt
"""
import sys

import torch

v = torch.load(sys.argv[1], map_location="cpu")
words, vec = v["words"], v["vectors"].float()
at = {w: i for i, w in enumerate(words)}
unit = vec / vec.norm(dim=1, keepdim=True)
print(len(words), "words,", vec.shape[1], "numbers each")
for end in ("ing", "ed", "s", "er", "ly", "est"):
    pairs = [(at[w], at[w + end]) for w in words if len(w) > 2 and w + end in at]
    if len(pairs) < 8:
        print(f"-{end}: only {len(pairs)} pairs")
        continue
    a, b = torch.tensor(pairs).T
    diff = vec[b] - vec[a]
    top1 = top5 = plain1 = 0
    for k in range(len(pairs)):
        shift = (diff.sum(0) - diff[k]) / (len(pairs) - 1)
        for with_shift in (True, False):
            p = vec[a[k]] + (shift if with_shift else 0)
            score = unit @ (p / p.norm())
            score[a[k]] = -2
            rank = int((score > score[b[k]]).sum())
            if with_shift:
                top1 += rank == 0
                top5 += rank < 5
            else:
                plain1 += rank == 0
    cos = torch.nn.functional.cosine_similarity(diff, diff.mean(0, keepdim=True)).mean()
    print(f"-{end:3} {len(pairs):4} pairs: with the shift first {top1 / len(pairs):.0%}, in the first five {top5 / len(pairs):.0%};"
          f" without the shift first {plain1 / len(pairs):.0%}; a pair's own shift against the mean shift, cosine {cos:.2f}")
