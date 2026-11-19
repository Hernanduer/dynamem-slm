"""Checks of runs/diag/code-o3 (18 November, evening), on the CPU, small models, 64 bits. code-o3 is code-o2 with a
switch of training, from a review of the model's speed (docs/reviews/2026-11-18-model-performance-opus.md, A1):

    fed_one   a given token's loss has its gradient at ONE of the passes it ran, drawn each step, with the token's whole
              weight; its other passes are scored for the stop gate alone, without a gradient (`shares`, `_quiet`).
              train.py --fed-one, the default in this copy; `SLM.loss(fed_one=False)` by default.

    cd runs/diag/code-o3 && PYTHONPATH=. python -B ../o1_checks.py FILE     off: the code before (FILE from code-lg6, see o1_checks.py)
    cd runs/diag/code-o3 && PYTHONPATH=. python -B ../o3_checks.py

1. `shares`: off, every pass that says the token has an equal share. On, a token to produce is as before; a given
   token has all of it on one of the passes that say it; the shares of a token add up to 1 either way; each of a
   token's passes is drawn as often as the others.
2. The loss with the switch = the same weights with every row through `_Head` ("plain"): the loss, what it reports and
   every gradient, with sets, two slots, places, chains past `max_loops`, the read inside a chunk.
3. Against the loss without the switch: the stop gate's part, the thoughts' part and the write cost are the same to
   the digit (the gate's targets are the same cross-entropies); the token part is another number.
4. The rows without weight go through `_quiet` (counted)."""
import torch

import o1_checks as O
import slm.model as M
from slm.model import shares

torch.set_num_threads(2)
ok = True


def check(name, cond, more=""):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name + (": " + more if more else ""), flush=True)


# 1: the shares
g = torch.Generator().manual_seed(3)
token = (torch.rand(8, 5, 40, generator=g) < 0.6).double()
token[:, 0, :5] = 0  # tokens that ran no pass
think = torch.rand(5, 40, generator=g) < 0.3
even = token / token.sum(0).clamp(min=1)
check("off: an equal share for every pass that says the token", torch.equal(shares(token, think, False), even))
one = shares(token, think, True, gen=torch.Generator().manual_seed(5))
fed = ~think
check("on: a token to produce is as before", torch.equal(one[:, think], even[:, think]))
check("on: a given token has all of it on one of the passes that say it", bool(((one[:, fed] == 1).sum(0) == (token[:, fed].sum(0) > 0)).all())
      and bool(((one[:, fed] == 0) | (one[:, fed] == 1)).all()) and bool((one <= token).all()), f"{int(fed.sum())} given tokens, {int((token[:, fed].sum(0) > 0).sum())} of them ran")
check("the shares of a token add up to 1, or to 0 if it ran no pass", torch.allclose(one.sum(0), (token.sum(0) > 0).double()) and torch.allclose(even.sum(0), (token.sum(0) > 0).double()))
tok1 = torch.zeros(8, 1, 20000, dtype=torch.double)
tok1[[1, 2, 5, 7]] = 1  # four passes ran
drawn = shares(tok1, torch.zeros(1, 20000, dtype=torch.bool), True, gen=torch.Generator().manual_seed(9)).sum((1, 2)) / 20000
check("each of a token's passes is drawn as often as the others", bool((drawn[[1, 2, 5, 7]] - 0.25).abs().max() < 0.015) and float(drawn[[0, 3, 4, 6]].sum()) == 0,
      "shares of the draws " + " ".join(f"{x:.3f}" for x in drawn.tolist()))

# 2-4: the loss
rows = {"quiet": 0, "head": 0}
quiet, head = M._quiet, M._Head.forward


def counted_quiet(h, *a, **k):
    rows["quiet"] += len(h)
    return quiet(h, *a, **k)


M._quiet = counted_quiet


def step(near, fast, sets, p_seq, calm, fed_one):
    m = O.model(near, fast)
    idx, weight, think, sheets, load_at, thoughts, pts, hold = O.batch(sets)
    m.train()
    m.zero_grad()
    torch.manual_seed(1)
    loss, told = m.loss(idx, weight, think, sheets, load_at, p_seq, thoughts=thoughts, slot_weight=3.0, write_cost=0.3, block=50, points=pts,
                        point_weight=5.0, regret=4.0, calm=hold if calm else None, fed_one=fed_one)
    loss.backward()
    return loss.item(), {k: float(v) for k, v in told.items()}, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}


for near, fast, sets, p_seq, calm in ((False, False, "some", 1.0, False), (True, True, "some", 1.0, False), (True, True, "some", 0.5, True), (True, False, "none", 0.5, False)):
    before = rows["quiet"]
    l1, t1, g1 = step(near, fast, sets, p_seq, calm, True)
    n_quiet = rows["quiet"] - before
    l2, t2, g2 = step(near, fast, sets, p_seq, calm, "plain")
    l0, t0, g0 = step(near, fast, sets, p_seq, calm, False)
    worst = max(float((g1[k] - g2[k]).abs().max() / max(1.0, float(g2[k].abs().max()))) for k in g2)
    name = f"near={near} fast={fast} sets={sets} p_seq={p_seq} calm={calm}"
    check(f"{name}: the loss = the same weights with every row through the head", abs(l1 - l2) <= 1e-12 * abs(l2) and worst <= 1e-10 and g1.keys() == g2.keys()
          and max(abs(t1[k] - t2[k]) for k in t2) <= 1e-12, f"loss {l1:.12f} (differs by {abs(l1 - l2):.1e}), gradients by {worst:.1e}")
    check(f"{name}: the gate's part, the thoughts' and the write cost are as without the switch; the token part is not",
          all(abs(t1[k] - t0[k]) <= 1e-12 for k in ("halt", "says", "write")) and abs(t1["tok"] - t0["tok"]) > 1e-6,
          f"halt {t1['halt']:.6f} / {t0['halt']:.6f}, tok {t1['tok']:.4f} / {t0['tok']:.4f}")
    check(f"{name}: rows without weight scored for the gate alone", n_quiet > 50, f"{n_quiet} rows (three passes and 256 tokens here)")
print("ALL OK" if ok else "SOMETHING FAILED")
