"""The other half of Gemini Neon's claim (vocabulary review, 19 November): how much of a word's meaning does the model
keep when an unseen word stands in its place with a vector  |s| * (a * s^ + sqrt(1 - a^2) * u^)  (s the known word's)?
Held-out stories in which 16 known words are frequent are scored as train.py scores stories, once as they are, once
with each known word replaced by its unseen partner (one token for one token, so the rows are the same), for each mix.
Also with the unseen words spelled in bytes, as a word outside the list is today.

    cd runs/diag/code-nh && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. \
        ../../../.venv/bin/python -B ../vocab/meaning_probe.py ../../exp-mxh-dn-g0/model.pt HELD.txt OUTDIR
"""
import math
import os
import re
import sys

import torch

from evaluate import text_loss
from slm.data import fixed_stories
from slm.model import grow, load
from slm.stories import Corpus

PAIRS = [("exceptional", "amazing"), ("marvelous", "wonderful"), ("incorporate", "add"), ("sandra", "mary"),
         ("felicia", "lily"), ("gazebo", "shed"), ("vermilion", "red"), ("crimson", "pink"), ("journeyed", "went"),
         ("feline", "cat"), ("canine", "dog"), ("physician", "doctor"), ("vessel", "boat"), ("cottage", "house"),
         ("abysmal", "terrible"), ("discard", "throw")]
ROWS = 64
ckpt, src, out = sys.argv[1:4]
to = {s: n for n, s in PAIRS}
pat = re.compile(r"\b(" + "|".join(to) + r")\b", re.I)
texts = [t for t in open(src, encoding="utf-8", errors="replace").read().split("<|endoftext|>") if len(pat.findall(t)) >= 4][:400]
swap = lambda m: to[m.group(0).lower()].capitalize() if m.group(0)[0].isupper() else to[m.group(0).lower()]
os.makedirs(out, exist_ok=True)
for name, body in (("orig", texts), ("swapped", [pat.sub(swap, t) for t in texts])):
    path = os.path.join(out, name + ".txt")
    for p in (path, path + ".idx.npy"):
        if os.path.exists(p):
            os.remove(p)
    open(path, "w", encoding="utf-8").write("<|endoftext|>".join(body) + "<|endoftext|>")
print(len(texts), "stories with four or more of the 16 known words;", sum(len(pat.findall(t)) for t in texts), "places in all")

torch.manual_seed(0)
base = load(ckpt, "cpu").eval()
model = grow(base, [n for n, _ in PAIRS]).eval()
ids = {w: model.tok.words.index(w) for pair in PAIRS for w in pair}
had = base.vocab.detach().clone()
new = torch.tensor([272 + ids[n] for n, _ in PAIRS])


def score(m, name):
    data, chars = fixed_stories(Corpus(os.path.join(out, name + ".txt")), ROWS, 512, m.c.chunk, m.tok)
    with torch.no_grad():
        nats, n = text_loss(m, data)
    idx, mask = data[0][:, 0].long(), data[0][:, 1]
    places = int((torch.isin(idx, new) & (mask > 0)).sum()) if m is model else 0
    return nats, n, chars, places


n0, t0, c0, _ = score(base, "orig")
print(f"{'as they are':>22}  {n0 / t0:.3f} nats a token  {n0 / c0 / math.log(2):.3f} bits a character  ({t0} tokens)")
nb, tb, cb, _ = score(base, "swapped")
print(f"{'spelled in bytes':>22}  {nb / tb:.3f} nats a token  {nb / cb / math.log(2):.3f} bits a character  ({tb} tokens)", flush=True)
for a in (0.0, 0.5, 0.8, 0.9, 0.95, 1.0):
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, s in PAIRS:
            v = had[ids[s]]
            u = torch.randn(v.shape, generator=g)
            u = u - (u @ v) / (v @ v) * v
            model.vocab[ids[n]] = v.norm() * (a * v / v.norm() + (1 - a * a) ** 0.5 * u / u.norm())
    model._table.clear()
    na, ta, ca, places = score(model, "swapped")
    print(f"{'a = ' + str(a):>22}  {na / ta:.3f} nats a token  {na / ca / math.log(2):.3f} bits a character  ({ta} tokens,"
          f" {places} of them an unseen word: {(na - n0) / max(1, places):+.2f} nats for each)", flush=True)
