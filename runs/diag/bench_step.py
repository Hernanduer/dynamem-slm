"""Time a training step of whatever code folder this is run from, on the same fixed batches every
time: every length of conversation, half the batches stories, a trained model's weights, learning
rate 0 (so the stop gate behaves the same in every repeat and every version of the code).

    cd <code folder> && PYTHONPATH=. python -B /home/lucas/agents/slm/runs/diag/bench_step.py --label "what this is"

The step is train.py's: batch read on the CPU, copied without waiting, loss, backward, clipping,
optimizer. Prints thousands of tokens a second and peak GPU memory for each repeat, and the loss
of the first step, which two versions of the code that compute the same thing must agree on.
The GPU is shared: compare repeats run in turn, and distrust a repeat far below its fellows.
"""
import argparse
import copy
import time

import torch
import torch.nn.functional as F

from slm.data import Batches, chunks_used, pointed
from slm.model import load
from slm.stories import Corpus
from slm.tasks import KINDS, OVERLAY_ONLY, unpack
from slm.tok import PAD

ap = argparse.ArgumentParser()
ap.add_argument("--resume", default="/home/lucas/agents/slm/runs/v21/model.pt")
ap.add_argument("--label", default="")
ap.add_argument("--tokens", type=int, default=24576)
ap.add_argument("--lens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
ap.add_argument("--batches", type=int, default=16, help="distinct batches, cycled")
ap.add_argument("--steps", type=int, default=32, help="timed steps a repeat")
ap.add_argument("--repeat", type=int, default=2)
ap.add_argument("--p-seq", type=float, nargs="+", default=[0.5])
ap.add_argument("--stories", default="/home/lucas/agents/slm/data/tinystories/TinyStoriesV2-GPT4-train.txt")
ap.add_argument("--story-share", type=float, default=1.0, help="share of their forced passes story tokens keep (train.py --explore story=...)")
ap.add_argument("--rest", action="store_true", help="with --story-share 0: a batch of stories ends when every token has stopped (train.py does so; code from push 24 on)")
ap.add_argument("--regret", type=float, default=0.0, help="train.py --halt-regret (code from push 24 on)")
ap.add_argument("--compile", nargs="?", const="pass", choices=("pass", "whole"),
                help="compile as train.py --compile does (one pass's blocks, or the whole forward); the first pass over the batches is the compiling")
ap.add_argument("--gpu-gb", type=float, default=11.0)
a = ap.parse_args()

dev = "cuda"
torch.set_float32_matmul_precision("high")
torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
base = load(a.resume, "cpu")
corpus, fixed = Corpus(a.stories), []
for i in range(a.batches):
    n, story = a.lens[i % len(a.lens)], (i // len(a.lens)) % 2
    conv, sheets, load_at = next(iter(Batches(100 + i, a.tokens, [n], base.c.chunk, base.tok, corpus if story else None, float(story))))
    fixed.append((conv.pin_memory(), sheets.pin_memory(), load_at.pin_memory()))
overlay_only = torch.tensor(OVERLAY_ONLY, device=dev)
keep = torch.ones(len(KINDS), device=dev)
keep[KINDS.index("story")] = a.story_share


def one_step(model, opt, batch, p_seq):
    conv, sheets, load_at = batch
    used, rows = chunks_used(sheets, model.c.chunk), pointed(conv)
    more = {"rest": True} if a.rest and a.story_share == 0 and bool(((conv[:, 2] == KINDS.index("story")) | (conv[:, 3] == 0)).all()) else {}
    if a.regret:
        more["regret"] = a.regret
    conv, sheets, load_at, rows = (t.to(dev, non_blocking=True) for t in (conv, sheets, load_at, rows))
    thoughts, points = (t.long() for t in unpack(conv))
    idx, mask, tid = conv[:, 0].long(), conv[:, 1].float(), conv[:, 2]
    hard = torch.where(torch.isin(tid, overlay_only), 4.0, 1.0)
    weight = (mask * hard + 0.1 * (1 - mask)) * (idx != PAD)
    think = F.pad(mask[:, 1:], (0, 1)) > 0
    calm = torch.rand(tid.shape, device=dev) >= keep[tid.long()] if a.story_share < 1 else None
    if "rest" in more:  # the <bos> of each row too, as train.py does
        calm = torch.ones_like(calm)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = model.loss(idx, weight, think, sheets.long(), load_at.long(), p_seq, 0.25, thoughts=thoughts, slot_weight=8.0, sheets_used=used,
                             points=points if model.c.point else None, point_rows=rows, point_weight=8.0, calm=calm, **more)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss


for p_seq in a.p_seq:
    for rep in range(a.repeat):
        if a.compile:
            torch._dynamo.reset()
        model = copy.deepcopy(base).to(dev).train()
        model.mem.half = True
        if a.compile:
            model.compile_conv(**({"whole": True} if a.compile == "whole" else {}))
        opt = torch.optim.AdamW(model.parameters(), lr=0.0, fused=True)
        torch.manual_seed(0)
        t0 = time.time()
        first = [one_step(model, opt, b, p_seq) for b in fixed][0].item()  # every shape once: kernels chosen, memory pooled, graphs compiled
        torch.cuda.synchronize()
        warm = time.time() - t0
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(1)
        t0, tokens = time.perf_counter(), 0
        for s in range(a.steps):
            one_step(model, opt, fixed[s % len(fixed)], p_seq)
            tokens += fixed[s % len(fixed)][0].shape[0] * fixed[s % len(fixed)][0].shape[2]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"p_seq {p_seq}  {a.label:34s} {tokens / dt / 1e3:6.1f}k tokens/s  peak {torch.cuda.max_memory_allocated() / 2**30:4.1f} GB  "
              f"first loss {first:.4f}  (first pass over the batches {warm:.0f} s)", flush=True)
        del model, opt
        torch.cuda.empty_cache()
