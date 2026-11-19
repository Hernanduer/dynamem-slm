"""How many passes does a model spend on running text, and what do they buy? (18 November, evening: a review's claim
that the stop gate, which `--explore story=0` never trains on story text, lets story tokens run on, so that a batch
of stories never ends early in training.)

    cd runs/diag/CODE && PYTHONPATH=. python -B ../story_stops.py CKPT[,CKPT...] NAME=CORPUS.txt [NAME=CORPUS.txt ...]

(runs/diag/story_passes.py, of 16 November, asks the same of the models of that day from the project folder; this one runs
from a frozen code folder, on any text, and counts the batches that end early.)

Each corpus is a file of texts separated by <|endoftext|>. For each: the same 64 rows of 1,024 tokens every time, made
as training makes its rows of stories, run as training runs a batch of stories (`deep`, nothing forced, the gate at a
half). Printed: the share of real tokens still running at each pass, passes a token, the share of rows of 8 in which
some token is still running at the last pass (such a batch runs every pass), and the loss in bits a character with one
pass, with the gate, and with every pass. GPU under 4 GB."""
import math
import sys

import torch

from evaluate import text_loss
from slm.data import fixed_stories
from slm.model import load
from slm.stories import Corpus
from slm.tok import PAD


def main():
    ckpts, corpora = sys.argv[1].split(","), [a.split("=", 1) for a in sys.argv[2:]]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    for ckpt in ckpts:
        model = load(ckpt, dev)
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}; the read inside a chunk: {getattr(model.c, 'near', False)})")
        for name, path in corpora:
            data, chars = fixed_stories(Corpus(path), 64, 1024, model.c.chunk, model.tok)
            conv = data[0]
            ran_at, real_n, full = None, 0, []
            with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                for s in range(0, len(conv), 8):
                    idx = conv[s:s + 8, 0].to(dev).long()
                    ran = model(idx, deep=True)[2]  # (passes, B, T): the token ran that pass
                    real = idx != PAD
                    part = (ran & real).flatten(1).sum(1).double()
                    ran_at, real_n = part if ran_at is None else ran_at + part, real_n + real.sum().item()
                    full.append(bool((ran[-1] & real).any()))
            share = (ran_at / real_n).tolist()
            bits = {}
            for label, thr in (("one pass", 0.0), ("the gate", 0.5), ("every pass", 2.0)):
                total, count = text_loss(model, data, thr=thr)
                bits[label] = total / math.log(2) / chars
            print(f"   {name:10s} running at pass 1..{len(share)}: " + " ".join(f"{100 * x:.1f}%" for x in share) + f" | passes a token {sum(share):.2f}"
                  f" | batches of 8 rows with a token running at the last pass: {sum(full)} of {len(full)}"
                  f" | bits a character: " + ", ".join(f"{k} {v:.4f}" for k, v in bits.items()))


if __name__ == "__main__":
    main()
