"""Print stories a trained model tells, each in a fresh conversation.

    python tell.py runs/v8/model.pt
    python tell.py runs/v8/model.pt --temp 0.7 --n 3 "tell a story about dog and ball"
"""
import argparse

import torch

from slm.harness import MemFS, Session
from slm.model import load

PROMPTS = ["tell a story", "write a story", "tell a story about dog and ball", "tell a story about rain"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("prompts", nargs="*", default=PROMPTS)
    ap.add_argument("--n", type=int, default=2, help="stories per prompt")
    ap.add_argument("--temp", type=float, default=0.7, help="sampling temperature; 0 always takes the likeliest token")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_intermixed_args()  # options may come before the prompts
    torch.manual_seed(a.seed)
    model = load(a.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    for prompt in a.prompts:
        for _ in range(a.n):
            sess = Session(model, MemFS(), temp=a.temp)
            answer, _ = sess.send(prompt)
            n = sess.state["pos"]
            print(f"> {prompt}\n{answer}\n  [{n} tokens, {float(sess.state['passes']) / n:.2f} loops/token]\n")


if __name__ == "__main__":
    main()
