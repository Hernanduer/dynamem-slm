"""Does a dictionary definition give the model the idea of a word, with nothing trained? (19 November, D108, N264.)
Known words that have a definition are replaced in held-out stories by a new token (one for one), and the new token's
vector comes from one of: the word's own vector (the floor), its own mixed at 0.85 with a random part (the reference
of the other probes), the HEAD WORD of its first definition ("A journey is a long trip" -> trip; "If you journey, you
travel there" -> travel), the mean of the definition's first 12 listed words (frequent words weighted down), a random
vector. The measure is meaning_probe.py's: the loss added for each replaced word, predicting it and reading on.

    cd runs/diag/code-nf && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. ../../../.venv/bin/python -B \
        ../vocab/defs_meaning_probe.py ../../exp-mxh-df-g0/model.pt DEFS.tsv HELD.txt OUTDIR
"""
import math
import os
import re
import sys
from collections import Counter

import torch

from evaluate import text_loss
from slm.data import fixed_stories
from slm.model import grow, load
from slm.stories import Corpus

ROWS, WORDS = 64, 32
CUT = re.compile(r" (?:that|which|who|whose|where|when|of|for|to|with|in|on|at|from|by|or|and|used|often|made|but|because|if|so|than|as) |[,;.:!?]")
SKIP = set("a an the very quite really more most too some any your their its his her not no it you they something someone somebody "
           "is are was be been being can will do does have has had".split())

ckpt, tsv, src, out = sys.argv[1:5]
torch.manual_seed(0)
base = load(ckpt, "cpu").eval()
known, vec = base.tok.words, base.vocab.detach().clone()
at = {w: i for i, w in enumerate(known)}
first, kinds = {}, {}
for line in open(tsv, encoding="utf-8"):
    w, pos, d = line.rstrip("\n").split("\t")
    first.setdefault(w.lower(), (pos, d))
    kinds.setdefault(w.lower(), set()).add(pos)


def plain(w):
    """A word of content whose first definition is of the word as the stories use it: a noun, verb or adjective with no
    sense as a pronoun, preposition and the like, and a definition that names the word itself in its first four words
    ("A journey is ...", "If you journey ..."): a page of a past form ("felt": a cloth) is thereby left out."""
    pos, d = first[w]
    return pos in ("noun", "verb", "adj") and kinds[w] <= {"noun", "verb", "adj", "adv"} and w in re.findall(r"[a-z]+", d.lower())[:4]


def head(w, pos, d):
    """The listed word that names what the definition says the word is, or None."""
    low = " " + d.lower() + " "
    if " not " in low or " opposite " in low:
        return None
    if pos == "verb":
        m = re.search(r", (?:you|they|it|he|she|we) (.*)", low)
        rest = m.group(1) if m else None
        take = "first"
    else:
        m = re.search(r" (?:is|are|means|was) (?:a |an |the |one of the |a kind of |a type of |any )?(.*)", low)
        rest = m.group(1) if m else (low.strip() if pos == "adj" else None)
        take = "last" if pos in ("noun", "name") else "first"
    if not rest:
        return None
    chunk = CUT.split(" " + rest + " ")[0] if take == "last" else rest
    cand = [x for x in re.findall(r"[a-z]+", chunk) if x in at and x not in SKIP and x != w and not x.startswith(w[:max(4, len(w) - 2)])]
    if not cand:
        return None
    return cand[-1] if take == "last" else cand[0]


texts = open(src, encoding="utf-8", errors="replace").read().split("<|endoftext|>")[:6000]
count = Counter(re.findall(r"[a-z]+", " ".join(texts).lower()))
pool = [(w, head(w, *first[w])) for w in known if w in first and len(w) > 2 and plain(w)]
pool = [(w, h) for w, h in pool if h]
chosen = sorted(pool, key=lambda p: -count[p[0]])[:WORDS]
print(f"{len(pool)} of the list's content words with a definition of their own give a head word; the {WORDS} most frequent in the stories:")
print("   " + "  ".join(f"{w}>{h}" for w, h in chosen))
to = {w: w + "zq" for w, _ in chosen}
pat = re.compile(r"\b(" + "|".join(to) + r")\b", re.I)
keep = [t for t in texts if len(pat.findall(t)) >= 4][:400]
swap = lambda m: to[m.group(0).lower()].capitalize() if m.group(0)[0].isupper() else to[m.group(0).lower()]
os.makedirs(out, exist_ok=True)
for name, body in (("orig", keep), ("swapped", [pat.sub(swap, t) for t in keep])):
    path = os.path.join(out, name + ".txt")
    for p in (path, path + ".idx.npy"):
        if os.path.exists(p):
            os.remove(p)
    open(path, "w", encoding="utf-8").write("<|endoftext|>".join(body) + "<|endoftext|>")

model = grow(base, [to[w] for w, _ in chosen]).eval()
new = {w: model.tok.words.index(to[w]) for w, _ in chosen}
ids = torch.tensor([272 + i for i in new.values()])
typical = vec.norm(dim=1).mean()


def score(m, name):
    data, chars = fixed_stories(Corpus(os.path.join(out, name + ".txt")), ROWS, 512, m.c.chunk, m.tok)
    with torch.no_grad():
        nats, n = text_loss(m, data)
    idx, mask = data[0][:, 0].long(), data[0][:, 1]
    return nats, n, int((torch.isin(idx, ids) & (mask > 0)).sum())


def mixed(v, a, g):
    u = torch.randn(v.shape, generator=g)
    u = u - (u @ v) / (v @ v) * v
    return v.norm() * (a * v / v.norm() + (1 - a * a) ** 0.5 * u / u.norm())


def mean_of(w):
    pos, d = first[w]
    got = [at[x] for x in re.findall(r"[a-z]+", d.lower()) if x in at and x != w and not x.startswith(w[:max(4, len(w) - 2)])][:12]
    m = sum(math.log(2 + i) * vec[i] for i in got)
    return m / m.norm() * typical


n0, t0, _ = score(base, "orig")
print(f"{'as they are':>44}  {n0 / t0:.3f} nats a token ({t0} tokens)")
unit = vec / vec.norm(dim=1, keepdim=True)


def nearest(w, among=None):
    """The listed word nearest to w's own vector (among: only these), no form of w itself: what the best choice of a
    near word could give, known only because w is a known word."""
    sc = unit @ unit[at[w]]
    ok = [i for i in (among if among is not None else range(len(known))) if known[i] != w and not known[i].startswith(w[:max(4, len(w) - 2)])]
    return vec[max(ok, key=lambda i: float(sc[i]))] if ok else vec[at[w]]


def in_def(w):
    return [at[x] for x in set(re.findall(r"[a-z]+", first[w][1].lower())) if x in at]


ways = [("its own vector", lambda w, h, g: vec[at[w]]),
        ("the nearest other word of the table", lambda w, h, g: nearest(w)),
        ("the nearest word within its definition", lambda w, h, g: nearest(w, in_def(w))),
        ("its own at 0.85", lambda w, h, g: mixed(vec[at[w]], 0.85, g)),
        ("the definition's head word", lambda w, h, g: vec[at[h]]),
        ("the head word at 0.85", lambda w, h, g: mixed(vec[at[h]], 0.85, g)),
        ("the mean of the definition's words", lambda w, h, g: mean_of(w)),
        ("a random vector", lambda w, h, g: mixed(vec[at[w]], 0.0, g))]
for name, make in ways:
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for w, h in chosen:
            model.vocab[new[w]] = make(w, h, g)
    model._table.clear()
    na, ta, places = score(model, "swapped")
    print(f"{name:>44}  {na / ta:.3f} nats a token ({places} replaced words: {(na - n0) / max(1, places):+.2f} nats for each)", flush=True)
cos = torch.nn.functional.cosine_similarity(torch.stack([vec[at[w]] for w, _ in chosen]), torch.stack([vec[at[h]] for _, h in chosen]))
print(f"cosine of a word with its head word: mean {float(cos.mean()):.2f}, from {float(cos.min()):.2f} to {float(cos.max()):.2f}")
