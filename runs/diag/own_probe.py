"""What a model's own chains of thought are beside the data's, by task (18 November; for the tests of D079).

    cd runs/diag/code-own1 && PYTHONPATH=. python -B ../own_probe.py CKPT [CONVERSATIONS] [SURE]

On the GPU when there is one (a few seconds; 11 GB at most). On the CPU it goes two conversations at a time: do not
run it there beside a training.

The model is run as at inference over conversations of the second stage's data (chains of up to 24 steps): its own
gates, its own thoughts read back. For every token the data has a chain for:
    wrong             the model does not say the token
    same              it does, and its chain is the data's, places included
    shorter           it does, with fewer steps than the data has
    other             it does, with as many steps, one of them not the data's
    right, not taken  it does, with a chain that is longer than the data's or has a pass without a thought
and how sure it is of the token (its probability). With SURE the tokens it is less sure of than that are counted as
`code-own1`'s `own_chains` treats them: their chain is not taken. Needs a code folder with `SLM.own_chains`.
"""
import sys
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F

import slm.tasks as tasks
from slm.data import as_tensor, chunks_used, fixed_convs
from slm.model import load
from slm.tasks import task_name, unpack
from slm.tok import PAD

CKPT, N, SURE = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 96, float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":  # the card is shared: fail at 11 GB rather than fill it
    torch.cuda.set_per_process_memory_fraction(min(1.0, 11 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
ROWS = 16 if dev == "cuda" else 2  # on the CPU a pass over 8 conversations took 9 GB of host memory beside a training (18 November)
model = load(CKPT, dev).eval()
c, tok, L = model.c, model.tok, 1024
tasks.REACH = 24
conv, sheets, load_at = as_tensor(fixed_convs(N, L, c.chunk, "own-probe", tok), L, c.chunk)
KINDS = ("wrong", "same", "shorter", "other", "right, not taken")
kinds, conf, shown, passes = Counter(), defaultdict(list), Counter(), Counter()
dec = lambda item: tok.dec([x for x in item.tolist() if x >= 0]).strip()
with torch.no_grad():
    for s in range(0, N, ROWS):
        part, used = conv[s:s + ROWS].to(dev), chunks_used(sheets[s:s + ROWS], c.chunk)
        thoughts, points = (t.long() for t in unpack(part))
        idx, tid = part[:, 0].long(), F.pad(part[:, 2, 1:], (0, 1))
        given, aim = F.pad(thoughts[..., 1:], (0, 1), value=-1), F.pad(points[..., 1:], (0, 1), value=-1)
        sets = model.write_sets(sheets[s:s + ROWS].to(dev).long(), used=used)
        new, place, _ = model.own_chains(idx, given, aim, sets, load_at[s:s + ROWS].to(dev).long(), SURE)
        said, aimed = [], []
        logits, _ = model(idx, sets=sets, load_at=load_at[s:s + ROWS].to(dev).long(), said=said, aimed=aimed)
        gold = F.pad(idx[:, 1:], (0, 1), value=PAD)
        right = logits.argmax(-1) == gold
        sure = logits.float().log_softmax(-1).gather(-1, gold[..., None])[..., 0].exp()
        P = given.shape[1]
        own, spot = torch.stack(said, 1).transpose(2, 3), torch.stack(aimed, 1).transpose(2, 3)  # (B, n, slots or 2, T)
        if own.shape[1] < P:
            own, spot = (F.pad(x, (0, 0, 0, 0, 0, P - x.shape[1]), value=-1) for x in (own, spot))
        wanted, steps, mine = (given[:, :, 0] >= 0).sum(1), (new[:, :, 0] >= 0).sum(1), (own[:, :, 0] >= 0).sum(1)
        took = (new != given).any(1).any(1) | (place != aim).any(1).any(1)
        for r, t in (wanted > 0).nonzero().tolist():
            name, n, k = task_name(int(tid[r, t])).split("/")[0], int(wanted[r, t]), int(mine[r, t])
            if not right[r, t]:
                kind = "wrong"
            elif took[r, t]:
                kind = "shorter" if steps[r, t] < n else "other"
            else:
                kind = "same" if k == n and bool((own[r, :P, :, t] == given[r, :, :, t]).all()) else "right, not taken"
            kinds[name, kind] += 1
            conf[kind].append(float(sure[r, t]))
            passes["data"] += n
            passes["model"] += k
            if kind in ("shorter", "other", "right, not taken") and shown[name, kind] < 1:
                shown[name, kind] += 1
                print(f"{name}, {kind}: answer token {tok.dec([int(gold[r, t])])!r} (probability {float(sure[r, t]):.3f})\n   data  {[dec(given[r, i, :, t]) for i in range(n)]}\n"
                      f"   model {[dec(own[r, i, :, t]) for i in range(k)]}")
names = sorted({k[0] for k in kinds}, key=lambda n: -sum(v for k, v in kinds.items() if k[0] == n))
print(f"\ntokens with a chain in {N} conversations of {L} tokens, chains of up to 24 steps; own chains taken at a probability of {SURE} or more")
print(f"{'task':14s}{'tokens':>8s}{'wrong':>8s}{'same':>8s}{'shorter':>9s}{'other':>8s}{'right, not taken':>18s}")
tot = Counter()
for n in names:
    row = [kinds[n, k] for k in KINDS]
    tot.update(dict(zip(KINDS, row)))
    print(f"{n:14s}{sum(row):8d}" + "".join(f"{v / sum(row):{w}.1%}" for v, w in zip(row, (8, 8, 9, 8, 18))))
print(f"{'all':14s}{sum(tot.values()):8d}" + "".join(f"{tot[k] / sum(tot.values()):{w}.1%}" for k, w in zip(KINDS, (8, 8, 9, 8, 18))))
print(f"steps of thought on those tokens: the data's chains {passes['data']:,}, the model's own {passes['model']:,} ({passes['model'] / passes['data']:.1%})")
print("the token's probability in the free run:")
for k in KINDS[1:] + KINDS[:1]:
    v = sorted(conf[k])
    if v:
        print(f"   {k:18s}{len(v):5d} tokens: median {v[len(v) // 2]:.3f}; at 0.9 or more {sum(x >= 0.9 for x in v) / len(v):.1%}")
