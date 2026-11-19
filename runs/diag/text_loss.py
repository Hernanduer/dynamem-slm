"""How well does a model read English text, by where the text comes from? (18 November, D088: the user's thought that
the wordings never trained fail for "lack of english familiarity")

    cd runs/diag/CODE && PYTHONPATH=. python -B ../text_loss.py CKPT[,CKPT...] NAME=CORPUS.txt [NAME=CORPUS.txt ...]

Each corpus is a file of texts separated by <|endoftext|> (TinyStories' held-out file; the files runs/diag/text_held.py
writes). For each: the same 256 rows of 512 tokens every time, made as training makes its rows of stories ("tell a
story .." before each text), scored as train.py scores its held-out stories: the loss over the tokens of the texts,
in nats a token and in bits a character of text (the second compares across texts that tokenize differently). GPU
under 4 GB."""
import math
import sys

import torch

from evaluate import text_loss
from slm.data import fixed_stories
from slm.model import load
from slm.stories import Corpus
from slm.tok import VOCAB


def main():
    ckpts, files = sys.argv[1].split(","), [x.split("=", 1) for x in sys.argv[2:]]
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    models = [load(c, "cuda") for c in ckpts]
    names = ["/".join(c.split("/")[-2:-1]) for c in ckpts]
    print(f"{'':20s} {'tokens':>8s} {'bytes':>6s}   " + "   ".join(f"{n[:26]:>26s}" for n in names))
    for name, path in files:
        row = []
        for model in models:
            data, chars = fixed_stories(Corpus(path), 256, 512, model.c.chunk, model.tok)
            with torch.no_grad():
                nats, n = text_loss(model, data)
            idx, mask = data[0][:, 0].long(), data[0][:, 1]
            byte = ((idx < VOCAB) & (mask > 0)).sum().item() / max(1, (mask > 0).sum().item())
            row.append(f"{nats / n:6.3f} nats {nats / chars / math.log(2):6.3f} bits/chr")
        print(f"{name:20s} {n:8d} {byte:6.1%}   " + "   ".join(f"{r:>26s}" for r in row), flush=True)


if __name__ == "__main__":
    main()
