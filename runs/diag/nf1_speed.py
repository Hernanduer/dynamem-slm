"""What a training step costs with the read inside a chunk as a table and by matching keys (runs/diag/code-nf1):

    cd runs/diag/code-nf1 && PYTHONPATH=. python -B ../nf1_speed.py CKPT [CONVERSATIONS of 512 tokens, default 16] [LAPS, default 8]

The training loss and its backward pass on one batch of the test set's conversations, in 16-bit autocast as train.py
runs it (nothing compiled), turn about: without the read, with the table, with the keys. Milliseconds a step (the
least and the median of the laps) and the peak memory of each. On a card that is shared the times are disturbed:
read the three against each other. SPEED_GB caps the memory (default 4)."""
import os
import sys
import time

import torch
import torch.nn.functional as F

import slm.data as D
import slm.tasks as T
from slm.model import Config, load

if "near" not in Config.__dataclass_fields__:
    raise SystemExit("Config.near was retired; run this historical diagnostic from its frozen code snapshot (e.g. runs/diag/code-nf1).")
from slm.tok import PAD

CKPT, B, LAPS = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16, int(sys.argv[3]) if len(sys.argv) > 3 else 8
dev = "cuda"
cap = float(os.environ.get("SPEED_GB", 4))
torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / torch.cuda.get_device_properties(0).total_memory))
model = load(CKPT, dev)
c = model.c
model.mem.half, model.mem.fast_crowd = True, True
model.train()
conv, sheets, load_at = D.as_tensor(D.fixed_convs(B, 512, c.chunk, "test", model.tok), 512, c.chunk)
used, rows, far = D.chunks_used(sheets, c.chunk), D.pointed(conv), D.afar(conv, c.max_loops)
conv, sheets, load_at, rows = conv.to(dev), sheets.to(dev).long(), load_at.to(dev).long(), rows.to(dev)
far = None if far is None else far.to(dev)
thoughts, points = (t.long() for t in T.unpack(conv))
idx, mask = conv[:, 0].long(), conv[:, 1].float()
weight = (mask + 0.1 * (1 - mask)) * (idx != PAD)
think = F.pad(mask[:, 1:], (0, 1)) > 0
print(f"{'/'.join(CKPT.split('/')[-2:])} on {torch.cuda.get_device_name(0)}: {B} conversations of 512 tokens = {B * 512 // c.chunk} chunks; cap {cap:g} GB", flush=True)


def step(p_seq):
    torch.manual_seed(1)
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = model.loss(idx, weight, think, sheets, load_at, p_seq, 0.25, write_cost=0.0, thoughts=thoughts, p_chain=0.0, slot_weight=8.0, sheets_used=used,
                             points=points, point_rows=rows, point_weight=8.0, calm=None, regret=4.0, rest=False, far=far)
    loss.backward()
    torch.cuda.synchronize()
    return loss.item()


KINDS = (("without the read", False, False), ("the table", True, False), ("by keys", True, True))
for p_seq in (1.0, 0.5):
    times, peaks, losses = {k[0]: [] for k in KINDS}, {}, {}
    for lap in range(LAPS + 1):
        for name, near, fast in KINDS:
            model.c.near, model.mem.fast_near = near, fast
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.time()
            losses[name] = step(p_seq)
            if lap:  # the first lap warms up
                times[name].append(1e3 * (time.time() - t))
            peaks[name] = torch.cuda.max_memory_allocated() / 2**30
    base = sorted(times["without the read"])
    print(f"every token runs every pass in {p_seq:.0%} of the conversations:")
    for name, _, _ in KINDS:
        t = sorted(times[name])
        print(f"   {name:18s} least {t[0]:6.1f} ms  median {t[len(t) // 2]:6.1f} ms  (+{t[0] - base[0]:5.1f} / +{t[len(t) // 2] - base[len(base) // 2]:5.1f} over none)   peak {peaks[name]:.2f} GB   loss {losses[name]:.5f}", flush=True)
