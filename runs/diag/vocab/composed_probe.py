"""Can the model make a word's idea from its definition? (19 November, D106, D108; the `define` task of runs/diag/code-def2.)
Known words with a definition in define.tsv are replaced in held-out stories by a new token (one for one), in two groups:
words the define task HOLDS OUT (`slm.tasks.undefined`: the model never saw their definitions) and words it trained on.
The new token's row is an idea followed by its own name tag (the hash of its made-up spelling), and the idea is one of:
  its own idea                       the floor: only the name tag is new
  the nearest other word's idea      the best a borrowed idea can do (known only because the word is a known word)
  composed from its definition       the idea part of the vector with which the model scores words where it answers the
                                     masked definition (its first one), at a row's usual length
  the same, centred                  less the mean of that vector over the trained words' definitions (what every answer shares)
  the same, through a fitted map     a linear map (ridge, with a bias) from that vector to a word's own idea, fitted on the
                                     words the define task trains and used on the others too: how much of a word's idea the
                                     vector holds at best; 48 x 48 + 48 numbers that would have to live somewhere
  the word it would say              the idea of the listed word that vector ranks first (no form of the word itself)
  the 5 / 20 / 100 words it would say   their ideas, weighted by the model's own probabilities among them
  a random idea
The words: content words whose first definition in the dictionary names the word itself in its first four words ("A journey
is ...": the sense the stories use; "felt" the cloth and "saw" the tool are thereby left out), as defs_meaning_probe.py.
The measure is meaning_probe.py's: the story loss added for each replaced word, predicting it and reading on.

    cd runs/diag/code-def2 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. ../../../.venv/bin/python -B \
        ../vocab/composed_probe.py ../../exp-mxh-sfd-g0/model.pt DEFINE.tsv DEFS.tsv HELD.txt OUTDIR
"""
import os
import re
import statistics
import sys
from collections import Counter

import torch

import slm.tasks as T
from evaluate import text_loss
from slm.data import fixed_stories
from slm.model import grow, load
from slm.stories import Corpus
from slm.tok import ASST, BOS, PAD, USER

ROWS, WORDS = 64, 24
ckpt, define, tsv, src, out = sys.argv[1:6]
torch.manual_seed(0)
base = load(ckpt, "cpu").eval()
assert base.c.id_dim, "a split-table model: the composed vector's idea part is what is kept"
T.load_defs(define)
K = base.c.dw - base.c.id_dim
known, vec = base.tok.words, base.vocab.detach().clone()  # the ideas, (words, K)
at = {w: i for i, w in enumerate(known)}
typical = vec.norm(dim=1).mean()
unit = vec / vec.norm(dim=1, keepdim=True)
first, kinds, named = {}, {}, {}
for line in open(tsv, encoding="utf-8"):
    w, pos, d = line.rstrip("\n").split("\t")
    first.setdefault(w.lower(), pos)
    named.setdefault(w.lower(), w.lower() in re.findall(r"[a-z]+", d.lower())[:4])
    kinds.setdefault(w.lower(), set()).add(pos)


def content(w):
    return first.get(w) in ("noun", "verb", "adj") and kinds[w] <= {"noun", "verb", "adj", "adv"} and named[w]


def form(x, w):
    return x == w or x.startswith(w[:max(4, len(w) - 2)])


@torch.no_grad()
def vector(texts, batch=32):
    """build/dd/define_probe.py's: for each masked definition, the vector that scores words where the answer is said, (n, dw)."""
    res, C = [], base.c.chunk
    for s in range(0, len(texts), batch):
        rows = [[BOS, USER] + base.tok.enc(T.WORDED["define"][0].format(t)) + [ASST] for t in texts[s:s + batch]]
        idx = torch.full((len(rows), -(-max(map(len, rows)) // C) * C), PAD, dtype=torch.long)
        for i, r in enumerate(rows):
            idx[i, :len(r)] = torch.tensor(r)
        h, _ = base(idx, head=False)
        res.append(h[torch.arange(len(rows)), torch.tensor([len(r) - 1 for r in rows])] @ base.word.weight)
    return torch.cat(res)


defined = [w for w in known if w in T.DEFS and len(w) > 2 and not T.asking(w)]
Z = dict(zip(defined, vector([T.DEFS[w][0] for w in defined])[:, :K]))  # each word's first definition -> the idea part of the scoring vector
fit = [w for w in defined if not T.undefined(w)]
zbar = torch.stack([Z[w] for w in fit]).mean(0)
norm = torch.nn.functional.normalize
X, Y = torch.stack([norm(Z[w], dim=0) for w in fit]), torch.stack([vec[at[w]] for w in fit])
xm, ym = X.mean(0), Y.mean(0)
MAP = torch.linalg.solve((X - xm).T @ (X - xm) + 1.0 * torch.eye(K), (X - xm).T @ (Y - ym))  # ridge 1.0
texts = open(src, encoding="utf-8", errors="replace").read().split("<|endoftext|>")[:6000]
count = Counter(re.findall(r"[a-z]+", " ".join(texts).lower()))
os.makedirs(out, exist_ok=True)
for group, held in (("held out of the define task", True), ("trained in the define task", False)):
    pool = [w for w in defined if T.undefined(w) == held and content(w)]
    chosen = sorted(pool, key=lambda w: -count[w])[:WORDS]
    comp = {w: norm(Z[w], dim=0) * typical for w in chosen}
    score_all = {w: Z[w] @ vec.T for w in chosen}  # the idea part's score of every listed word
    rank = [int((score_all[w] > score_all[w][at[w]]).sum()) + 1 for w in chosen]
    said = {}
    for w in chosen:
        s = score_all[w].clone()
        s[[i for i, x in enumerate(known) if form(x, w)]] = -1e9
        said[w] = s.topk(100)
    print(f"\n{group}: {len(pool)} content words of the list; the {len(chosen)} most frequent in the stories. By the idea part the right word is "
          f"first for {sum(r == 1 for r in rank)}, in the first ten for {sum(r <= 10 for r in rank)}, median place {statistics.median(rank):.0f}")
    print("   " + "  ".join(f"{w}>{'/'.join(known[i] for i in said[w].indices[:3].tolist())}" for w in chosen))
    to = {w: w + "zq" for w in chosen}
    pat = re.compile(r"\b(" + "|".join(to) + r")\b", re.I)
    keep = [t for t in texts if len(pat.findall(t)) >= 3][:400]
    swap = lambda m: to[m.group(0).lower()].capitalize() if m.group(0)[0].isupper() else to[m.group(0).lower()]
    tag = "held" if held else "trained"
    for name, body in ((f"{tag}-orig", keep), (f"{tag}-swapped", [pat.sub(swap, t) for t in keep])):
        path = os.path.join(out, name + ".txt")
        for p in (path, path + ".idx.npy"):
            if os.path.exists(p):
                os.remove(p)
        open(path, "w", encoding="utf-8").write("<|endoftext|>".join(body) + "<|endoftext|>")
    model = grow(base, [to[w] for w in chosen]).eval()
    new = {w: model.tok.words.index(to[w]) for w in chosen}
    ids = torch.tensor([272 + i for i in new.values()])

    def score(m, name):
        data, chars = fixed_stories(Corpus(os.path.join(out, name + ".txt")), ROWS, 512, m.c.chunk, m.tok)
        with torch.no_grad():
            nats, n = text_loss(m, data)
        idx, mask = data[0][:, 0].long(), data[0][:, 1]
        return nats, n, int((torch.isin(idx, ids) & (mask > 0)).sum())

    def nearest(w):
        sc = unit @ unit[at[w]]
        sc[[i for i, x in enumerate(known) if form(x, w)]] = -2
        return vec[int(sc.argmax())]

    def several(w, k):
        p = torch.softmax(said[w].values[:k], 0)
        v = (p[:, None] * vec[said[w].indices[:k]]).sum(0)
        return v / v.norm() * typical

    def mapped(w):
        v = (norm(Z[w], dim=0) - xm) @ MAP + ym
        return v / v.norm() * typical

    def random_idea(w, g):
        u = torch.randn(K, generator=g)
        return u / u.norm() * vec[at[w]].norm()

    n0, t0, _ = score(base, f"{tag}-orig")
    print(f"{'as they are':>36}  {n0 / t0:.3f} nats a token ({t0} tokens, {len(keep)} stories)")
    g = torch.Generator().manual_seed(1)
    ways = [("its own idea", lambda w: vec[at[w]]),
            ("the nearest other word's idea", nearest),
            ("composed from its definition", lambda w: comp[w]),
            ("the same, centred", lambda w: norm(Z[w] - zbar, dim=0) * typical),
            ("the same, through a fitted map", mapped),
            ("the word it would say", lambda w: vec[int(said[w].indices[0])]),
            ("the 5 words it would say", lambda w: several(w, 5)),
            ("the 20 words it would say", lambda w: several(w, 20)),
            ("the 100 words it would say", lambda w: several(w, 100)),
            ("a random idea", lambda w: random_idea(w, g))]
    for name, make in ways:
        with torch.no_grad():
            for w in chosen:
                model.vocab[new[w]] = make(w)
        model._table.clear()
        na, ta, places = score(model, f"{tag}-swapped")
        print(f"{name:>36}  {na / ta:.3f} nats a token ({places} replaced words: {(na - n0) / max(1, places):+.2f} nats for each)", flush=True)
    for name, make in (("composed", lambda w: comp[w]), ("centred", lambda w: norm(Z[w] - zbar, dim=0)), ("through the map", mapped), ("the nearest other word", nearest)):
        cos = torch.stack([torch.cosine_similarity(make(w), vec[at[w]], 0) for w in chosen])
        print(f"   cosine with the word's own idea, {name}: mean {float(cos.mean()):.2f}, from {float(cos.min()):.2f} to {float(cos.max()):.2f}")
