"""Times the training step of whichever code folder it is run from (PYTHONPATH=.), on fixed batches,
as gpu_bench.py does: every batch once untimed, then --steps timed steps, at each p_seq. Works with the
code before and after the speedups (it passes `sheets_used` and copies without blocking only where the
code has them).  argv: see below."""
import argparse, copy, os, time, warnings
import torch, torch.nn.functional as F
import slm.data
from slm.data import Batches
from slm.model import SLM, load
from slm.stories import Corpus
from slm.tasks import OVERLAY_ONLY, SLOTS, STEPS
from slm.tok import PAD

ap = argparse.ArgumentParser()
ap.add_argument("--resume", default="/home/lucas/agents/slm/runs/v20/model.pt")
ap.add_argument("--label", default="")
ap.add_argument("--tokens", type=int, default=24576)
ap.add_argument("--lens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
ap.add_argument("--batches", type=int, default=16)
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--repeat", type=int, default=2)
ap.add_argument("--p-seq", type=float, nargs="+", default=[1.0, 0.5])
ap.add_argument("--stories", default="/home/lucas/agents/slm/data/tinystories/TinyStoriesV2-GPT4-train.txt")
ap.add_argument("--gpu-gb", type=float, default=11.0)
ap.add_argument("--lean", action="store_true")
ap.add_argument("--compile", action="store_true")
ap.add_argument("--block", type=int, default=0)
a = ap.parse_args()
dev = "cuda"
torch.set_float32_matmul_precision("high")
torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
base, corpus, new = load(a.resume, "cpu"), Corpus(a.stories), hasattr(slm.data, "chunks_used") and not os.environ.get("SLM_WAITS")
fixed = []
for i in range(a.batches):
    n, story = a.lens[i % len(a.lens)], (i // len(a.lens)) % 2
    conv, sheets, load_at = next(iter(Batches(100 + i, a.tokens, [n], base.c.chunk, base.tok, corpus if story else None, float(story))))
    fixed.append((conv.pin_memory(), sheets.pin_memory(), load_at.pin_memory()))
overlay_only = torch.tensor(OVERLAY_ONLY, device=dev)
kw = {"slot_weight": 8.0}
if a.block:
    kw["block"] = a.block

def one_step(model, opt, batch, p_seq):
    conv, sheets, load_at = batch
    more = dict(kw)
    if new:
        more["sheets_used"] = slm.data.chunks_used(sheets, model.c.chunk)
        conv, sheets, load_at = (t.to(dev, non_blocking=True) for t in (conv, sheets, load_at))
        idx, mask, tid, thoughts, sheets, load_at = conv[:, 0].long(), conv[:, 1].float(), conv[:, 2], conv[:, 4:].long(), sheets.long(), load_at.long()
    else:
        idx, mask, tid = conv[:, 0].to(dev).long(), conv[:, 1].to(dev).float(), conv[:, 2].to(dev)
        thoughts, sheets, load_at = conv[:, 4:].to(dev).long(), sheets.to(dev).long(), load_at.to(dev).long()
    hard = torch.where(torch.isin(tid, overlay_only), 4.0, 1.0)
    weight = (mask * hard + 0.1 * (1 - mask)) * (idx != PAD)
    think = F.pad(mask[:, 1:], (0, 1)) > 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, stats = model.loss(idx, weight, think, sheets, load_at, p_seq, 0.25, thoughts=thoughts.unflatten(1, (STEPS, SLOTS)), **more)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

for p_seq in a.p_seq:
    for rep in range(a.repeat):
        if a.compile:
            torch._dynamo.reset()  # each repeat compiles its own graphs, one for each length
        model = copy.deepcopy(base).to(dev).train()
        model.mem.half = True
        if hasattr(SLM, "lean"):
            model.lean = a.lean
        if a.compile:
            model.compile_conv()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0, fused=True)
        torch.manual_seed(0)
        t0 = time.time()
        for b in fixed:
            one_step(model, opt, b, p_seq)
        torch.cuda.synchronize()
        warm = time.time() - t0
        if rep == 0:  # how often one step makes the host wait for the GPU
            torch.cuda.set_sync_debug_mode("warn")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                one_step(model, opt, fixed[0], p_seq)
            torch.cuda.set_sync_debug_mode(0)
            waits = sum("synchroniz" in str(w.message) for w in caught)
        torch.cuda.reset_peak_memory_stats()
        t0, tokens = time.perf_counter(), 0
        for s in range(a.steps):
            b = fixed[s % len(fixed)]
            one_step(model, opt, b, p_seq)
            tokens += b[0].shape[0] * b[0].shape[2]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"p_seq {p_seq}  {a.label:26s} {tokens / dt / 1e3:6.1f}k tokens/s  peak {torch.cuda.max_memory_allocated() / 2**30:5.1f} GB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2**30:5.1f} reserved  {waits:3d} waits a step  (first pass {warm:.0f} s)", flush=True)
        del model, opt
        torch.cuda.empty_cache()
