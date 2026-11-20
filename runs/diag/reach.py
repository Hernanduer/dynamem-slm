"""Chains of thought by their length: is the answer right, and is the chain said whole? For the longer chains of a second stage
of training (slm.tasks.REACH, train.py --reach).

    cd runs/diag/code-cap1 && PYTHONPATH=. python -B ../reach.py CKPT [CKPT ...] [--reach 24] [--cap 100] [--n 96]

Conversations made with the given REACH (the same for every checkpoint), scored as evaluate.teacher_forced scores them with
chains: the model reads the conversation, the gate decides its passes, and a turn counts as said whole when every pass says the
item the data has for it, points where it points, and no thought follows the chain's end. --cap: a checkpoint trained without a
cap is given this one for the scoring (its passes after the 8th share the 8th's vector), so that what it does past 7 steps shows.
Run from a code folder that has the cap (slm.model.Config.cap)."""
import argparse, random, sys
from collections import Counter
from dataclasses import replace

import torch

import slm.tasks as T
from evaluate import chain_misses
from slm.data import as_tensor
from slm.model import SLM, load
from slm.tasks import STEPS, conversation, task_name, unpack

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="+")
ap.add_argument("--reach", type=int, default=24)
ap.add_argument("--cap", type=int, default=100)
ap.add_argument("--n", type=int, default=96, help="conversations of 1,024 tokens")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":  # the card is shared
    torch.cuda.set_per_process_memory_fraction(min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
BANDS = ((1, 3), (4, 7), (8, 11), (12, 15), (16, 99))
band = lambda L: next(f"{lo}-{hi}" if hi < 99 else f"{lo}+" for lo, hi in BANDS if lo <= L <= hi)
for path in a.ckpt:
    model = load(path, dev)
    if model.c.top <= a.reach:  # a model trained with 8 passes and no more: the same weights under a cap
        opened = SLM(replace(model.c, cap=a.cap)).to(dev).eval()
        opened.load_state_dict(model.state_dict())
        opened.tok, opened.mem.half, model = model.tok, model.mem.half, opened
    T.REACH = a.reach
    convs = [conversation(random.Random(f"reach-test-{i}"), 1024, model.c.chunk, model.tok) for i in range(a.n)]
    T.REACH = STEPS
    conv, sheets, load_at = as_tensor(convs, 1024, model.c.chunk)
    out, passes = Counter(), Counter()
    with torch.no_grad():
        for s in range(0, len(conv), 16):
            part = conv[s:s + 16].to(dev).long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            said, aimed = [], []
            # The final states, scored only where a token is to be produced (as evaluate.spoken does; until 19 November the whole
            # (16, 1024, words) logits, 280 MB, of which a sixth was read).
            states, info = model(idx, sets=model.write_sets(sheets[s:s + 16].to(dev).long()), load_at=load_at[s:s + 16].to(dev).long(), said=said, aimed=aimed,
                                 head=False)
            b_, t_ = (mask[:, 1:] > 0).nonzero().unbind(1)
            wrong = torch.zeros_like(mask[:, 1:], dtype=torch.bool).index_put(
                (b_, t_), torch.nn.functional.linear(states[b_, t_], info["table"]).argmax(-1) != idx[b_, t_ + 1])
            gold, spot = (t[..., 1:].permute(1, 0, 3, 2) for t in unpack(part))
            did = [torch.stack(said)[:, :, :-1], torch.stack(aimed)[:, :, :-1]]
            n = max(len(gold), len(did[0]))
            even = lambda t: torch.cat((t, t.new_full((n - len(t), *t.shape[1:]), -1)))
            miss = chain_misses(even(gold), even(spot), *map(even, did))
            ran = (did[0][..., 0] >= 0).sum(0)  # passes that said a thought, a position
            for b, c in enumerate(convs[s:s + 16]):
                for j, t in enumerate(c.turns, 1):
                    L = max((len(ch) for ch in t.trace.values()), default=0)
                    if not L:
                        continue
                    mine = turn[b, 1:] == j
                    key = (task_name(t.tid).split("/")[0], band(L))
                    out[key, "n"] += 1
                    out[key, "answer"] += not bool(wrong[b][mine].any())
                    out[key, "whole"] += not bool(miss[b][mine].any())
                    out[key, "both"] += not bool((wrong[b] | miss[b])[mine].any())
                    out[key, "said"] += int(ran[b][mine].max())
    print(f"{path}: {a.n} conversations of 1,024 tokens with chains of up to {a.reach} steps; cap {model.c.top}; {info['passes'].item() / info['tokens'].item():.2f} passes a token in the last batch")
    print(f"  {'task':12s} {'steps':>6s} {'turns':>6s} {'answer':>8s} {'chain':>8s} {'both':>8s} {'passes that say a thought':>26s}")
    tasks_ = sorted({k[0] for k, _ in out})
    for name in tasks_ + ["all"]:
        for lo, hi in BANDS:
            bd = band(lo)
            keys = [(tk, bd) for tk in (tasks_ if name == "all" else [name])]
            n = sum(out[k, "n"] for k in keys)
            if n:
                print(f"  {name:12s} {bd:>6s} {n:6d} " + " ".join(f"{sum(out[k, c] for k in keys) / n:8.1%}" for c in ("answer", "whole", "both")) + f" {sum(out[k, 'said'] for k in keys) / n:26.1f}")
