"""What does a switch of runs/diag/code-g2 that has no weights, or weights at their start, do to a trained model as it is?
(18 November: `near`, the overlay read inside the chunk, needs no training to be looked at.)

    cd runs/diag/code-g2 && PYTHONPATH=. python -B ../near_probe.py CKPT [CONVERSATIONS, default 60] [SWITCH, default near]

SWITCH `-`: the checkpoint as it is only (the recalls by chunk of any model, on the GPU: rec_chunk.py runs on the CPU).
For the checkpoint as it is and with the switch turned on:
1. recalls by where the fact was last told (as runs/diag/rec_chunk.py: conversations of `recall` and `remember` alone,
   and mixed conversations at the test set's weights), percent of turns right, teacher-forced, the gates as scored;
2. the test set (256 conversations of 1,024 tokens, `evaluate.py`'s teacher-forced column): all, the groups, and every
   task that moves by 5 points or more.
On the GPU when there is one, under a cap of 4 GB (the card is shared with a training), 16 conversations a batch.
"""
import random
import re
import sys
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.data import as_tensor, fixed_convs
from slm.model import load

CKPT, N, SWITCH = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60, sys.argv[3] if len(sys.argv) > 3 else "near"
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
else:
    torch.set_num_threads(2)
model = load(CKPT, dev)
tok, c = model.tok, model.c
assert SWITCH == "-" or not getattr(c, SWITCH), f"{CKPT} already has {SWITCH}"
KINDS = ("told in the same chunk", "told in the chunk before", "told two or more chunks before", "not told (unknown / a lookup)")


def recalls(only, n):
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in only}) if only != ["all"] else T.CUM
    convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
    conv, sheets, load_at = as_tensor(convs, 512, c.chunk)
    out, said = Counter(), Counter()
    for s in range(0, len(conv), 16):
        part = conv[s:s + 16].to(dev).long()
        idx, mask, tid, turn = part[:, :4].unbind(1)
        with torch.no_grad():
            logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 16].to(dev).long(), 1), load_at=load_at[s:s + 16].to(dev).long())
        guess = logits[:, :-1].argmax(-1)
        wrong = (guess != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            told = {}  # (who, what) -> token position where the latest statement of it ends
            for t in sorted(set(turn[b].tolist()) - {0}):
                here = turn[b] == t
                name = T.task_name(tid[b][here][-1].item())
                pos = here.nonzero()[:, 0]
                text = tok.dec(idx[b][here & (mask[b] == 0)].tolist())
                if name == "remember":
                    m = re.search(r"(\w+) (\w+) is (\S+)", text)
                    if m:
                        told[m[1], m[2]] = pos[-1].item()
                elif name in ("recall", "recall/far"):
                    key = next((k for k in told if re.search(rf"\b{k[0]} {k[1]}\b", text)), None)
                    if key is None:
                        kind = KINDS[3]
                    else:
                        d = pos[0].item() // c.chunk - told[key] // c.chunk
                        kind = KINDS[0] if d == 0 else KINDS[1] if d == 1 else KINDS[2]
                    out[kind, 1] += 1
                    miss = wrong[b][here[1:]]
                    out[kind, 0] += not miss.any().item()
                    if miss.any() and kind == KINDS[0]:  # what is said instead, at the first wrong token
                        at = (miss.nonzero()[0, 0] + here[1:].nonzero()[0, 0]).item()
                        said[tok.dec([guess[b, at].item()]).strip() or "(space)"] += 1
    return out, said


def test_set():
    data = as_tensor(fixed_convs(256, 1024, c.chunk, "test", tok), 1024, c.chunk)
    score, passes = E.teacher_forced(model, data, True, 0.5)
    return E.by_name(score), E.grouped(score), passes


res = {}
for on in (False, True):
    if SWITCH != "-":
        setattr(model.c, SWITCH, on)
    model._table = {}
    alone, said = recalls(["recall", "remember"], N)
    mixed, _ = recalls(["all"], 200)
    res[on] = alone, said, mixed, *test_set()
    if dev == "cuda":
        print(f"({SWITCH} {'on' if on else 'off'}: peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB on the card)", flush=True)
    if SWITCH == "-":  # nothing to turn on: the second column is the first
        res[True] = res[False]
        break

print(f"{'/'.join(CKPT.split('/')[-2:])}, as it is" + (f" -> with {SWITCH} turned on (no training)" if SWITCH != "-" else " (both columns)"))
for title, i, n in (("recall and remember alone", 0, N), ("mixed conversations", 2, 200)):
    print(f"recalls by where the fact was last told, {title}, {n} conversations of 512 tokens:")
    for k in KINDS:
        a, b = res[False][i], res[True][i]
        if a[k, 1]:
            print(f"   {k:32s}{100 * a[k, 0] / a[k, 1]:5.0f}% -> {100 * b[k, 0] / b[k, 1]:3.0f}%   of {a[k, 1]}")
for on in (False, True):
    print(f"   said instead in a same-chunk recall, {SWITCH} {'on' if on else 'off'}: " + ", ".join(f"{w!r} {n}" for w, n in res[on][1].most_common(6)))
(na, ga, pa), (nb, gb, pb) = res[False][3:], res[True][3:]
print("the test set (256 conversations of 1,024 tokens, teacher-forced):")
print("   " + "   ".join(f"{g} {ga[g]:.1%} -> {gb[g]:.1%}" for g in (*E.GROUPS, "all")) + f"   passes a token {pa:.2f} -> {pb:.2f}")
moved = sorted(((nb[k, 0] / nb[k, 1] - na[k, 0] / na[k, 1], k) for k in E.KINDS if na[k, 1] >= 20), key=lambda t: t[0])
print("   down 5 or more: " + (", ".join(f"{k} {na[k, 0] / na[k, 1]:.0%} -> {nb[k, 0] / nb[k, 1]:.0%} ({na[k, 1]})" for d, k in moved if d <= -0.05) or "none"))
print("   up 5 or more:   " + (", ".join(f"{k} {na[k, 0] / na[k, 1]:.0%} -> {nb[k, 0] / nb[k, 1]:.0%} ({na[k, 1]})" for d, k in reversed(moved) if d >= 0.05) or "none"))
