"""A model trained with the read inside a chunk (`near`): what does the read do to its answers? (18 November: exp-mixn-g0,
the base model with the read on the mixed text, answers `who` 48% and `color` 66% where every earlier run has 82-96%.)

    cd runs/diag/code-nf3 && PYTHONPATH=. python -B ../near_off.py CKPT [TASKS, default who,color] [CONVERSATIONS, default 256]

1. The test set teacher-forced (`evaluate.py`'s column) with the read as trained and with it turned off (no training):
   all, the groups, every task that moves by 5 points or more.
2. For TASKS, with the read on and off: turns right, what is said at the first wrong token (the most frequent), where
   the asked-about thing was told (the same chunk as the question or an earlier one), and a few turns in full.
On the GPU under a cap of 4 GB, 16 conversations a batch.
"""
import sys
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.data import as_tensor, fixed_convs
from slm.model import Config, load

if "near" not in Config.__dataclass_fields__:
    raise SystemExit("Config.near was retired; run this historical diagnostic from its frozen code snapshot (e.g. runs/diag/code-nf3).")

CKPT, TASKS, N = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "who,color").split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 256
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
model = load(CKPT, dev)
tok, c = model.tok, model.c
assert c.near, f"{CKPT} was not trained with near"
convs = fixed_convs(N, 1024, c.chunk, "test", tok)
data = as_tensor(convs, 1024, c.chunk)


def turns():
    conv, sheets, load_at = data
    out = {name: [] for name in TASKS}
    for s in range(0, len(conv), 16):
        part = conv[s:s + 16].to(dev).long()
        idx, mask, tid, turn = part[:, :4].unbind(1)
        with torch.no_grad():
            logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 16].to(dev).long(), 1), load_at=load_at[s:s + 16].to(dev).long())
        guess = logits[:, :-1].argmax(-1)
        wrong = (guess != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            for t in sorted(set(turn[b].tolist()) - {0}):
                here = turn[b] == t
                name = T.task_name(tid[b][here][-1].item())
                if name not in out:
                    continue
                pos = here.nonzero()[:, 0]
                asked = tok.dec(idx[b][here & (mask[b] == 0)].tolist())
                gold = tok.dec(idx[b][here & (mask[b] > 0)].tolist())
                miss = wrong[b][here[1:]]
                said = None
                if miss.any():
                    at = (miss.nonzero()[0, 0] + here[1:].nonzero()[0, 0]).item()
                    said = (tok.dec([guess[b, at].item()]).strip() or "(space)", tok.dec([idx[b, at + 1].item()]).strip())
                out[name].append((asked, gold, said, pos[0].item() // c.chunk == pos[-1].item() // c.chunk, s + b))
    return out


res = {}
for on in (True, False):
    model.c.near = on
    model._table = {}
    score, passes = E.teacher_forced(model, data, True, 0.5)
    res[on] = E.by_name(score), E.grouped(score), passes, turns()
(na, ga, pa, ta), (nb, gb, pb, tb) = res[True], res[False]
print(f"{'/'.join(CKPT.split('/')[-2:])}: the read as trained -> turned off; {N} conversations of 1,024 tokens, teacher-forced")
print("   " + "   ".join(f"{g} {ga[g]:.1%} -> {gb[g]:.1%}" for g in (*E.GROUPS, "all")) + f"   passes a token {pa:.2f} -> {pb:.2f}")
moved = sorted(((nb[k, 0] / nb[k, 1] - na[k, 0] / na[k, 1], k) for k in E.KINDS if na[k, 1] >= 20), key=lambda t: t[0])
print("   down 5 or more with the read off: " + (", ".join(f"{k} {na[k, 0] / na[k, 1]:.0%} -> {nb[k, 0] / nb[k, 1]:.0%} ({na[k, 1]})" for d, k in moved if d <= -0.05) or "none"))
print("   up 5 or more with the read off:   " + (", ".join(f"{k} {na[k, 0] / na[k, 1]:.0%} -> {nb[k, 0] / nb[k, 1]:.0%} ({na[k, 1]})" for d, k in moved[::-1] if d >= 0.05) or "none"))
for name in TASKS:
    for on in (True, False):
        rows = res[on][3][name]
        if not rows:
            continue
        right = sum(r[2] is None for r in rows)
        one = [r for r in rows if r[3]]
        said = Counter(r[2][0] for r in rows if r[2])
        print(f"{name}, the read {'on ' if on else 'off'}: {right / len(rows):.0%} of {len(rows)} turns right; the turn inside one chunk: {sum(r[2] is None for r in one) / max(1, len(one)):.0%} of {len(one)}, "
              f"over two: {sum(r[2] is None for r in rows if not r[3]) / max(1, len(rows) - len(one)):.0%} of {len(rows) - len(one)}; said at the first wrong token: " + ", ".join(f"{w!r} {n}" for w, n in said.most_common(8)))
    for asked, gold, said, _, i in [r for r in res[True][3][name] if r[2]][:5]:
        print(f"      [{i}] ...{asked[-230:]!r} -> {gold.strip()!r}; said {said[0]!r} for {said[1]!r}")
