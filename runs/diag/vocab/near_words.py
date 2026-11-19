"""A first harness-side prototype of "vocabulary swapped in" (19 November, D106; note N262): every word of a
benchmark's prompts that is outside the model's word list gets a token and a vector, nothing trained:

    vector = |b| * (A * b^ + sqrt(1 - A^2) * u^)

b: the vector of a near known word (plus the table's mean shift for an ending), u^: a unit vector made from the word's
spelling, at right angles to b. The near word comes from, in this order: the word's stem if the list has it (visits ->
visit + the -s shift), a small table written by hand for the four small benchmarks (it stands in for a thesaurus), and
for a word that is always capitalised, a known person's name picked by its spelling. Anything else stays bytes.

    cd runs/diag/code-nh && CUDA_VISIBLE_DEVICES= PYTHONPATH=. ../../../.venv/bin/python -B \
        ../vocab/near_words.py ../../exp-mxh-dn-g0/model.pt PROMPTS.jsonl OUT_FOLDER [A]

PROMPTS.jsonl: a scorer's output (its "prompt" fields are the prompts as asked). OUT_FOLDER gets model.pt, vocab.pt."""
import hashlib
import json
import re
import sys
from collections import Counter

import torch

from slm.model import grow, load, save
from slm.tasks import PEOPLE

HAND = {  # unlisted word -> a near word of the list
    "sandra": "anna", "daniel": "tom", "travelled": "went", "journeyed": "walked", "discarded": "dropped", "cinema": "theater",
    "container": "basket", "suitcase": "bag", "wolves": "wolf", "north": "above", "south": "below", "rhino": "hippo",
    "rectangle": "shape", "sphere": "ball",
    "agent": "thing", "positioned": "placed", "relation": "place", "position": "place", "lower": "low", "directly": "just",
    "parallel": "next", "horizontal": "flat", "diagonally": "across", "slightly": "little", "vertical": "tall",
    "angle": "corner", "degree": "point", "degrees": "points", "center": "middle", "labeled": "named", "gap": "space",
    "relative": "next", "located": "placed", "horizontally": "across", "vertically": "up", "righthand": "right",
    "lefthand": "left", "approximately": "about",
    "cigarette": "pipe", "disk": "plate", "chemical": "medicine", "drug": "pill", "document": "paper", "cash": "money",
    "bomb": "rocket", "tissue": "napkin", "beer": "juice",
}
ENDS = (("ing", "ing"), ("ed", "ed"), ("es", "s"), ("s", "s"), ("ly", "ly"), ("d", "ed"))  # the ending cut, the shift used

ckpt, src, out = sys.argv[1:4]
A = float(sys.argv[4]) if len(sys.argv) > 4 else 0.85
torch.manual_seed(0)
base = load(ckpt, "cpu").eval()
known, vec = base.tok.words, base.vocab.detach()
at = {w: i for i, w in enumerate(known)}

shift = {}
for end in ("ing", "ed", "s", "ly"):
    pairs = [(at[w], at[w + end]) for w in known if len(w) > 2 and w + end in at]
    a, b = torch.tensor(pairs).T
    shift[end] = (vec[b] - vec[a]).mean(0)

seen, caps, mid = Counter(), Counter(), Counter()
for line in open(src):
    r = json.loads(line)
    if "prompt" not in r:
        continue
    for m in re.finditer(r"[A-Za-z]+", r["prompt"]):
        w = m.group(0)
        if w.lower() in at:
            continue
        seen[w.lower()] += 1
        caps[w.lower()] += w[0].isupper()
        mid[w.lower()] += w[0].isupper() and not re.search(r"(^|[.!?]\s*)$", r["prompt"][:m.start()])
used = set(re.findall(r"[a-z]+", " ".join(json.loads(line).get("prompt", "") for line in open(src)).lower()))
people = [p for p in PEOPLE if p in at and p not in used] or [p for p in PEOPLE if p in at]

new, how = {}, Counter()
for w, n in seen.items():
    stem = next(((w[:-len(cut)], s) for cut, s in ENDS if w.endswith(cut) and len(w) - len(cut) > 2 and w[:-len(cut)] in at), None)
    if w in HAND and HAND[w] in at:
        new[w], kind = vec[at[HAND[w]]], "by hand"
    elif caps[w] == n and mid[w]:
        pick = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "big") % len(people)
        new[w], kind = vec[at[people[pick]]], "a name"
    elif stem:
        new[w], kind = vec[at[stem[0]]] + shift[stem[1]], "stem + ending"
    else:
        kind = "left in bytes"
    how[kind] += n
    how[kind, "words"] += 1
total = sum(seen.values())
print(f"{len(seen)} unlisted words, {total} places: " + "; ".join(
    f"{k} {how[k, 'words']} words ({how[k] / total:.0%} of the places)" for k in ("by hand", "a name", "stem + ending", "left in bytes")))
left = [w for w in seen if w not in new]
print("   left in bytes, most frequent:", " ".join(sorted(left, key=lambda w: -seen[w])[:25]))

model = grow(base, sorted(new)).eval()
with torch.no_grad():
    for w, b in new.items():
        g = torch.Generator().manual_seed(int.from_bytes(hashlib.blake2b(b"tag:" + w.encode(), digest_size=7).digest(), "big"))
        u = torch.randn(b.shape, generator=g)
        u = u - (u @ b) / (b @ b) * b
        model.vocab[model.tok.words.index(w)] = b.norm() * (A * b / b.norm() + (1 - A * A) ** 0.5 * u / u.norm())
save(model, out)
print(f"   {len(new)} words added at {A}: {out}/model.pt, {len(model.tok.words)} words in its table")
