"""GPU timing of the rewrites in fast.py against the training step as it is. NOT RUN YET: for a quiet
GPU (check nvidia-smi first; the local card is shared). From the project folder:

    PYTHONPATH=.:<scratch>/prof .venv/bin/python -B <scratch>/prof/gpu_bench.py --gpu-gb 11
    ... --variants current lean all all+compile --p-seq 1.0      # the first 40% of a run from scratch
    ... --sync-debug                                              # list every place a step waits for the GPU

Variants (join with "+"):
  current   SLM.loss as it is; train.py's blocking copies of the batch
  lean      current with --lean
  topk      top-k of the key expansion with the sparse backward
  head      the one-pass cross-entropy head (no logits kept, no --lean needed)
  nosync    rope cached on the GPU, sheet grouping from the CPU batch, batch copied with non_blocking
  all       topk + head + nosync
  compile   torch.compile on the conversation pass (SLM.forward)

Each variant runs the same fixed list of batches (every length, half of them stories), first once
untimed (compiling every shape), then `--steps` timed steps.
"""
import argparse
import contextlib
import copy
import time
import warnings

import torch
import torch.nn.functional as F

import fast
from slm.data import Batches
from slm.model import load
from slm.stories import Corpus
from slm.tasks import OVERLAY_ONLY
from slm.tok import PAD

ap = argparse.ArgumentParser()
ap.add_argument("--resume", default="runs/v18/model.pt")
ap.add_argument("--variants", nargs="+", default=["current", "lean", "topk", "head", "all", "all+compile"])
ap.add_argument("--tokens", type=int, default=24576)
ap.add_argument("--lens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
ap.add_argument("--batches", type=int, default=16, help="distinct batches, cycled")
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--p-seq", type=float, nargs="+", default=[1.0, 0.5])
ap.add_argument("--stories", default="data/tinystories/TinyStoriesV2-GPT4-train.txt")
ap.add_argument("--gpu-gb", type=float, default=11.0)
ap.add_argument("--block", type=int, default=32768, help="rows per block of the one-pass head")
ap.add_argument("--sync-debug", action="store_true")
a = ap.parse_args()

dev = "cuda"
torch.set_float32_matmul_precision("high")
torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
base = load(a.resume, "cpu")
corpus = Corpus(a.stories)
fixed = []
for i in range(a.batches):
    n, story = a.lens[i % len(a.lens)], (i // len(a.lens)) % 2
    conv, sheets, load_at = next(iter(Batches(100 + i, a.tokens, [n], base.c.chunk, base.tok, corpus if story else None, float(story))))
    fixed.append((conv.pin_memory(), sheets.pin_memory(), load_at.pin_memory()))
overlay_only = torch.tensor(OVERLAY_ONLY, device=dev)


def one_step(model, opt, batch, p_seq, kinds):
    conv, sheets, load_at = batch
    if "nosync" in kinds:
        used = fast.chunks_used(sheets, model.c.chunk)
        conv, sheets, load_at = (t.to(dev, non_blocking=True) for t in (conv, sheets, load_at))
        idx, mask, tid = conv[:, 0].long(), conv[:, 1].float(), conv[:, 2]
        thoughts, sheets, load_at, kw = conv[:, 4:].long(), sheets.long(), load_at.long(), ({"sheets_used": used} if "head" in kinds else {})
    else:  # as train.py does it
        idx, mask, tid = conv[:, 0].to(dev).long(), conv[:, 1].to(dev).float(), conv[:, 2].to(dev)
        thoughts, sheets, load_at, kw = conv[:, 4:].to(dev).long(), sheets.to(dev).long(), load_at.to(dev).long(), {}
    if "head" in kinds:
        kw["block"] = a.block
    hard = torch.where(torch.isin(tid, overlay_only), 4.0, 1.0)
    weight = (mask * hard + 0.1 * (1 - mask)) * (idx != PAD)
    think = F.pad(mask[:, 1:], (0, 1)) > 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, stats = model.loss(idx, weight, think, sheets, load_at, p_seq, 0.25, thoughts=thoughts, **kw)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def run(variant, p_seq):
    kinds = set(variant.split("+"))
    if "all" in kinds:
        kinds |= {"topk", "head", "nosync"}
    model = copy.deepcopy(base).to(dev).train()
    model.mem.half, model.lean = True, "lean" in kinds
    fast.apply(model, topk_sparse="topk" in kinds, head="head" in kinds, nosync="nosync" in kinds)
    if "nosync" not in kinds:
        fast.model_mod.rope = fast._rope
    if "compile" in kinds:
        model.forward = torch.compile(model.forward, fullgraph=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0, fused=True)  # lr 0: the gate behaves the same in every variant
    torch.manual_seed(0)
    t0 = time.time()
    for b in fixed:  # every shape once: compiles, autotuning, allocator
        one_step(model, opt, b, p_seq, kinds)
    torch.cuda.synchronize()
    warm = time.time() - t0
    if a.sync_debug:
        torch.cuda.set_sync_debug_mode("warn")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            one_step(model, opt, fixed[0], p_seq, kinds)
        torch.cuda.set_sync_debug_mode(0)
        print(f"  {variant}: {len(caught)} host syncs in one step")
        for w in caught[:40]:
            print("    ", str(w.message).split("\n")[0][:150])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0, tokens = time.perf_counter(), 0
    for s in range(a.steps):
        b = fixed[s % len(fixed)]
        one_step(model, opt, b, p_seq, kinds)
        tokens += b[0].shape[0] * b[0].shape[2]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"p_seq {p_seq}  {variant:22s} {tokens / dt / 1e3:6.1f}k tokens/s  peak {torch.cuda.max_memory_allocated() / 2**30:5.1f} GB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2**30:5.1f} reserved  (first pass over the batches {warm:.0f} s)", flush=True)
    fast.model_mod.rope = fast._rope


print(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}; {a.tokens:,} tokens a step, {a.batches} batches of lengths {a.lens}, half stories")
for p_seq in a.p_seq:
    for v in a.variants:
        try:
            run(v, p_seq)
        except torch.OutOfMemoryError:
            print(f"p_seq {p_seq}  {v:22s} out of memory under {a.gpu_gb} GB")
        except Exception as e:  # one variant failing should not end the run
            print(f"p_seq {p_seq}  {v:22s} failed: {type(e).__name__}: {str(e)[:200]}")
        torch.cuda.empty_cache()
