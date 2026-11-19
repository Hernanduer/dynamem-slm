"""What training on each benchmark would need: the size of its training split, the share of training items (prompt and
answer) whose every word is a token of the word list, the most frequent words that are not, and the prompt lengths in tokens.
Reads our own clean train.jsonl files (written by convert_*.py), never a raw download.

    cd runs/diag/code-gn9 && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. ../../../.venv/bin/python ../bench/train_needs.py \
        ../code-next2/slm/words.txt ../../exp-mxh-dh-g0/vocab.pt OUT.txt babi proofwriter stepgame boxes clutrr mctest"""
import json
import re
import statistics
import sys
from collections import Counter

import torch

from slm.tok import Vocab

words_txt, vocab_pt, out, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
words = [w.strip() for w in open(words_txt) if w.strip()]
model_words = torch.load(vocab_pt, map_location="cpu")["words"]
tok = Vocab(words)
root = "/home/lucas/agents/slm/data/bench"
lines = [f"word list {words_txt}: {len(words)} words; the model's own list (vocab.pt) is {'the same' if list(model_words) == words else 'DIFFERENT'}"]


def oov(text, names=False):
    """Words of text that are spelled letter by letter; names=True leaves out capitalised words (the names, which a
    converter could map to listed names one for one)."""
    return [w.lower() for w in re.findall(r"[A-Za-z]+", text)
            if not (w.lower() in tok and w in (w.lower(), w.capitalize())) and not (names and w[:1].isupper())]


for name in names:
    n, clean, named, miss, lens = 0, 0, 0, Counter(), []
    with open(f"{root}/{name}/train.jsonl") as f:
        for line in f:
            d = json.loads(line)
            bad = oov(d["prompt"]) + oov(d["answer"])
            n += 1
            clean += not bad
            named += not (oov(d["prompt"], True) + oov(d["answer"], True))
            miss.update(bad)
            lens.append(len(tok.enc(d["prompt"])) + 3)
    lens.sort()
    p90 = lens[int(0.9 * (len(lens) - 1))]
    lines.append(f"{name}: train items {n}; every word a token {clean / n:.1%} ({named / n:.1%} with capitalised words, the names, mapped); prompt tokens median {statistics.median(lens):.0f}, "
                 f"90th percentile {p90}, over 1000: {sum(x > 1000 for x in lens) / n:.1%}; distinct words not on the list {len(miss)}")
    lines.append("   most frequent words not on the list: " + ", ".join(f"{w} {c}" for w, c in miss.most_common(15)))
    print(lines[-2], lines[-1], sep="\n", flush=True)
with open(out, "w") as f:
    f.write("\n".join(lines) + "\n")
