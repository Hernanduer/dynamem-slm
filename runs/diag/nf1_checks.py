"""Checks of runs/diag/code-nf1 (= code-g3 + `Overlay.fast_near`: the read inside a chunk by matching keys; 18 November):

    cd runs/diag/code-nf1 && PYTHONPATH=. python -B ../nf1_checks.py [CKPT trained with --near]

1. The memory's functions alone, in 64 bits, on codes with keys shared as real ones are (tokens repeated, gates shut):
   `inside`, `nearby` and `nearby_rows` give the table form's numbers to 1e-12, and so do their gradients.
2. A model trained with the read (CPU, 64 bits, two conversations): the training loss and every gradient are the table
   form's to 1e-9; the logits of a scoring pass to 1e-9.
3. The same in 32 bits: how far the two forms are apart, and whether any first choice moves."""
import random
import sys

import torch
import torch.nn.functional as F

import slm.data as D
import slm.tasks as T
from slm.model import Config, Overlay, load

if "near" not in Config.__dataclass_fields__:
    raise SystemExit("Config.near was retired; run this historical diagnostic from its frozen code snapshot (e.g. runs/diag/code-nf1).")
from slm.tok import PAD

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/home/lucas/agents/slm/runs/exp-g2-near-g0/model.pt"
torch.set_num_threads(2)
ok = True


def check(name, cond, more=""):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name + (": " + more if more else ""), flush=True)


model = load(CKPT)
assert model.c.near, "a checkpoint trained with --near"
mem, c = model.mem, model.c
K, A, C = len(mem.R), mem.active, c.chunk

# 1. the functions alone
mem64 = model.double().mem
g = torch.Generator().manual_seed(3)
N = 3


def codes(n):  # sparse codes with whole codes repeated (the same token again) and single keys shared
    base = torch.stack([torch.randperm(K, generator=g)[:A] for _ in range(40)])
    pick = torch.randint(0, 40, (N, n), generator=g)
    idx = base[pick]
    fresh = torch.rand(N, n, generator=g) < 0.3  # ... and some tokens with keys of their own
    idx = torch.where(fresh[..., None], torch.stack([torch.randperm(K, generator=g)[:A] for _ in range(N * n)]).view(N, n, A), idx)
    return idx, torch.rand(N, n, A, generator=g, dtype=torch.float64).requires_grad_()


widx, wval = codes(C)
ridx, rval = codes(C)
kq = torch.randn(N, C, c.dk, generator=g, dtype=torch.float64)
v = torch.randn(N, C, mem64.v.out_features, generator=g, dtype=torch.float64).requires_grad_()
gate = torch.rand(N, C, 1, generator=g, dtype=torch.float64)
gate[:, -20:] = 0  # padding
gate.requires_grad_()
back = torch.randn_like(v)
own, at = torch.tensor([0, 2, 2, 1, 0]), torch.tensor([5, 127, 0, 64, 100])
out = {}
for fast in (False, True):
    mem64.fast_near = fast
    near = mem64.inside(kq, (widx, wval), v, gate, back)
    whole = mem64.nearby((ridx, rval), *near)
    rows = mem64.nearby_rows((ridx[own, at], rval[own, at]), *near, own, at)
    loss = (whole * torch.arange(whole.numel(), dtype=torch.float64).view_as(whole).cos()).sum() + (rows * rows).sum()
    grads = torch.autograd.grad(loss, (wval, rval, v, gate))
    out[fast] = near[1], near[2], whole, rows, *grads
mem64.fast_near = False
names = ("weigh", "err", "nearby", "nearby_rows", "d/d write codes", "d/d read codes", "d/d values", "d/d gates")
worst = {n: (a - b).abs().max().item() for n, a, b in zip(names, out[False], out[True])}
check("the functions alone, 64 bits: the key-matching form gives the table form's numbers and gradients", all(x < 1e-12 for x in worst.values()) and out[False][2].abs().max() > 1e-3,
      ", ".join(f"{n} {x:.1e}" for n, x in worst.items()) + f" (the read itself up to {out[False][2].abs().max().item():.2f}; rows equal to the whole: "
      f"{(out[True][3] - out[True][2][own, at]).abs().max().item():.1e})")

# 2. and 3. a trained model
tok = model.tok
convs = [T.conversation(random.Random(f"nf1-{i}"), 512, C, tok, T.CUM) for i in range(2)]
T.REACH = 24
only = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in ("chain", "deref", "chain_and", "remember", "recall")})
long = (T.conversation(random.Random(f"nf1-long-{i}"), 512, C, tok, only) for i in range(200))
convs.append(next(x for x in long if max(len(chain) for t in x.turns for chain in t.trace.values()) > c.max_loops))  # chains past the 8 passes: `beyond` and `nearby_rows`
conv, sheets, load_at = D.as_tensor(convs, 512, C)
used, rows, far = D.chunks_used(sheets, C), D.pointed(conv), D.afar(conv, c.max_loops)
thoughts, points = (t.long() for t in T.unpack(conv))
idx, mask = conv[:, 0].long(), conv[:, 1].float()
think = F.pad(mask[:, 1:], (0, 1)) > 0
print(f"   3 conversations of 512 tokens; tokens with a chain past the {c.max_loops} passes: {0 if far is None else len(far)}", flush=True)
assert far is not None and len(far), "no chain runs past the passes every token has: `nearby_rows` would not be run"
for bits, kind, tol in ((64, torch.float64, 1e-9), (32, torch.float32, None)):
    model = model.to(kind)
    weight = ((mask + 0.1 * (1 - mask)) * (idx != PAD)).to(kind)
    res = {}
    for fast in (False, True):
        model.mem.fast_near = fast
        model.mem.fast_crowd = True
        model.train()
        torch.manual_seed(1)
        model.zero_grad(set_to_none=True)
        loss, stats = model.loss(idx, weight, think, sheets.long(), load_at.long(), 0.5, 0.25, write_cost=0.0, thoughts=thoughts, p_chain=0.0, slot_weight=8.0,
                                 sheets_used=used, points=points, point_rows=rows, point_weight=8.0, calm=None, regret=4.0, rest=False, far=far)
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).double()
        model.eval()
        model.mem.fast_crowd = False
        with torch.no_grad():
            logits, info = model(idx, sets=model.write_sets(sheets.long(), 1), load_at=load_at.long())
        res[fast] = loss.item(), grad, logits.double(), float(info["passes"])
    model.mem.fast_near = False
    (la, ga, za, pa), (lb, gb, zb, pb) = res[False], res[True]
    dl, dg, dz = abs(la - lb), (ga - gb).abs().max().item(), (za - zb).abs().max().item()
    moved = (za.argmax(-1) != zb.argmax(-1)).sum().item()
    more = f"loss {la:.6f}: apart {dl:.1e}; gradients (largest {ga.abs().max().item():.3f}) apart {dg:.1e}; logits apart {dz:.1e}; first choices that move: {moved} of {za.shape[0] * za.shape[1]}; passes {pa:.0f} and {pb:.0f}"
    if tol:
        check(f"a trained model, {bits} bits: the loss, the gradients and a scoring pass are the table form's", dl < tol and dg < tol and dz < tol and moved == 0 and pa == pb, more)
    else:
        check(f"a trained model, {bits} bits: the two forms differ by rounding only", dl < 1e-3 * abs(la) and dg < 1e-2 * ga.abs().max().item() and moved <= 2, more)
print("ALL OK" if ok else "SOMETHING FAILED")
