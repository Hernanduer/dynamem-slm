"""Time evaluation and inference of whatever code folder this is run from, on fixed data:

  the evaluation train.py runs every --eval-every steps (64 held-out conversations of 4,096 tokens,
  teacher-forced: gate deciding, without the overlay, one pass only, every pass; and 256 rows of
  held-out stories), then closed-loop inference through the harness, 32 conversations in lockstep,
  and one conversation at a time (as chat.py runs).

    cd <code folder> && PYTHONPATH=. python -B /home/lucas/agents/slm/runs/diag/bench_infer.py --label "what this is"

Prints seconds for each, and the scores, which two versions of the code that compute the same
thing must agree on. --bf16 runs everything in 16-bit autocast, as training does. A step of the
closed loop is one call of `SLM.step`: a token for every stream. The GPU is shared: compare runs
made in turn.
"""
import argparse
import time

import torch

from evaluate import ALL_LOOPS, ONE_LOOP, closed_loop, teacher_forced, text_loss
from slm.data import as_tensor, fixed_convs, fixed_stories
from slm.model import load
from slm.stories import Corpus

ap = argparse.ArgumentParser()
ap.add_argument("--resume", default="/home/lucas/agents/slm/runs/v21/model.pt")
ap.add_argument("--label", default="")
ap.add_argument("--bf16", action="store_true")
ap.add_argument("--stories", default="/home/lucas/agents/slm/data/tinystories/TinyStoriesV2-GPT4-valid.txt")
a = ap.parse_args()
dev = "cuda"
model = load(a.resume, dev)
chunk, tok = model.c.chunk, model.tok
held_out = as_tensor(fixed_convs(64, 4096, chunk, tok=tok), 4096, chunk)
stories, chars = fixed_stories(Corpus(a.stories), 256, 512, chunk, tok)
convs = fixed_convs(32, 1024, chunk, "test", tok)
right = lambda score: f"{sum(v for (t, j), v in score.items() if j == 0)}/{sum(v for (t, j), v in score.items() if j == 1)}"


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
        out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, out


steps, step = [0], model.step


def counted(*args, **kw):
    steps[0] += 1
    return step(*args, **kw)


model.step = counted
with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):  # kernels chosen, memory pooled
    teacher_forced(model, (held_out[0][:8], held_out[1][:8], held_out[2][:8]))
    closed_loop(model, convs[:2])
print(f"{a.label}{' (bf16)' if a.bf16 else ''}")
total = 0.0
for name, kw in (("gate deciding", {}), ("no overlay", {"overlay": False}), ("one pass only", {"thr": ONE_LOOP}), ("every pass", {"thr": ALL_LOOPS})):
    dt, (score, loops) = timed(lambda: teacher_forced(model, held_out, **kw))
    total += dt
    print(f"  teacher-forced, {name:14s} {dt:6.2f} s   right {right(score)}, {loops:.2f} passes a token")
dt, (nats, n) = timed(lambda: text_loss(model, stories))
total += dt
print(f"  stories                        {dt:6.2f} s   {nats / chars / 0.6931:.4f} bits a character")
print(f"  one evaluation of train.py     {total:6.2f} s")
steps[0] = 0
dt, (score, loops) = timed(lambda: closed_loop(model, convs))
print(f"  closed loop, 32 in lockstep    {dt:6.2f} s   right {right(score)}, {loops:.2f} passes a token, {steps[0]} steps, {dt / steps[0] * 1e3:.2f} ms a step")
steps[0], dt, good = 0, 0.0, [0, 0]
for conv in fixed_convs(3, 512, chunk, "test", tok):
    d, (score, _) = timed(lambda: closed_loop(model, [conv]))
    dt += d
    good = [good[0] + sum(v for (t, j), v in score.items() if j == 0), good[1] + sum(v for (t, j), v in score.items() if j == 1)]
print(f"  closed loop, one at a time     {dt:6.2f} s   right {good[0]}/{good[1]}, {steps[0]} tokens, {dt / steps[0] * 1e3:.2f} ms a token")
