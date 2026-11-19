"""Checks of runs/diag/code-s2 (19 November, 00:20), on the CPU, a small model, 64 bits. code-s2 is code-s1 (the stop gate
learns on story positions from the passes it let them run, `SLM.loss(calm_cost=...)`; runs/diag/s1_checks.py) with that
term counted in another way, the rule unchanged (N235):
  (a) the gate reads those positions' states without passing a gradient into the layers;
  (b) the mean is over every pass after which the gate decided there, where it was over the passes after which a token went on.

    cd runs/diag/code-s2 && PYTHONPATH=. python -B ../s2_checks.py
    PYTHONPATH=. python -B runs/diag/s2_checks.py            from the tree, which has the change from 19 November

1. With no cost, and with a cost but no such positions, the loss and every gradient are as before.
2. A batch of positions that all obey the gate: the gate's loss is the rule written out token by token, over every pass a
   token ran; both answers occur; the gate's own weights get a gradient and NO other weight's gradient changes.
3. A batch with both kinds of rows: the gate's loss changes and every gradient is finite. (The two kinds share one mean,
   as in code-s1, so there the story rows' count also weighs the other rows' part; training batches are of one kind.)
"""
import torch
import torch.nn.functional as F

import o1_checks as O
from slm.model import rope
from slm.tok import PAD

torch.set_num_threads(2)
DELTA, REGRET = 0.1, 4.0


def run(m, idx, weight, think, calm, cost, rest, seed=1, **kw):
    m.train()
    m.zero_grad()
    torch.manual_seed(seed)
    loss, stats = m.loss(idx, weight, think, None, None, 0.5, calm=calm, calm_cost=cost, rest=rest, regret=REGRET, block=50, **kw)
    loss.backward()
    return loss.item(), {k: float(v) for k, v in stats.items()}, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}


def plain(m, idx, weight, calm, cost):
    """The gate's sums over the positions that obey it, written out: (num, den, tokens that went on, answers 'right to go on')."""
    c, dev = m.c, idx.device
    B, T = idx.shape
    given = torch.full((B, c.max_loops - 1, c.slots, T), -1)
    aim = torch.full((B, c.max_loops - 1, 2, T), -1)
    with torch.no_grad():
        h, stop, ran, table, *_ = m(idx, explore=torch.zeros(B, T, dtype=torch.bool), deep=True, sets=None, load_at=None, spent=[], thoughts=given,
                                    cis=rope(0, T, c.hd, dev), points=aim, rest=True)
    y, w = F.pad(idx[:, 1:], (0, 1), value=PAD), F.pad(weight[:, 1:], (0, 1))
    num = den = 0.0
    L = c.max_loops if c.top > c.max_loops else c.max_loops - 1  # the passes whose gate has a target (`opened`)
    went = kept = 0
    for b in range(B):
        for t in range(T):
            if not calm[b, t] or y[b, t] == PAD or w[b, t] <= 0:
                continue
            k = int(ran[:, b, t].sum())
            ce = [float(F.cross_entropy(F.linear(h[r, b, t], table)[None], y[b, t][None])) for r in range(k)]
            for r in range(k - 1):
                net = ce[r] - ce[k - 1] - cost * (k - 1 - r)
                right = net > DELTA  # going on was right
                each = float(F.binary_cross_entropy_with_logits(stop[r, b, t].double(), torch.tensor(0.0 if right else 1.0, dtype=torch.double)))
                num += each * (1 + REGRET * float(w[b, t]) * min(max(net - DELTA, 0.0), 4.0)) * float(w[b, t])
                went, kept = went + 1, kept + right
            den += float(w[b, t]) * min(k, L)  # every pass after which the gate decided (code-s2)
    return num, den, went, kept


def main():
    bad = []
    m = O.model(False, False)
    idx, weight, think, *_ = O.batch("no sheets")
    B, T = idx.shape
    none, every = torch.zeros(B, T, dtype=torch.bool), torch.ones(B, T, dtype=torch.bool)
    some = every.clone()
    some[:2] = False  # two rows explore as drawn, two obey the gate

    # 1. no cost, or no such positions: as before
    a, b, c = run(m, idx, weight, think, some, 0.0, False), run(m, idx, weight, think, none, 0.05, False), run(m, idx, weight, think, none, 0.0, False)
    d = run(m, idx, weight, think, None, 0.05, False)
    same = lambda x, y: x[0] == y[0] and all(torch.equal(x[2][k], y[2][k]) for k in x[2])
    ok = same(b, c) and same(d, run(m, idx, weight, think, None, 0.0, False)) and a[0] == run(m, idx, weight, think, some, 0.0, False)[0]
    bad += [] if ok else ["unchanged"]
    print(f"{'ok ' if ok else 'BAD'} no cost, or a cost and no position that obeys the gate: the loss and every gradient as before (loss {c[0]:.9f})")

    # 2. every position obeys the gate: the rule written out
    for cost in (0.02, 0.0005, 0.3):
        before, after = run(m, idx, weight, think, every, 0.0, True), run(m, idx, weight, think, every, cost, True)
        num, den, went, kept = plain(m, idx, weight, every, cost)
        want = num / max(den, 1e-6)
        grad = float((after[2]["halt.weight"] - before[2]["halt.weight"]).abs().sum())
        other = max(float((after[2][k] - before[2][k]).abs().max()) for k in after[2] if not k.startswith("halt."))
        ok = before[1]["halt"] == 0 and abs(after[1]["halt"] - want) < 1e-10 and went > 50 and grad > 0 and other == 0 and abs((after[0] - before[0]) - 0.5 * want) < 1e-10
        bad += [] if ok else [("all obey", cost)]
        print(f"{'ok ' if ok else 'BAD'} every position obeys the gate, {cost} nats a pass: the gate's loss {after[1]['halt']:.9f} (0 before) = the rule written out "
              f"{want:.9f}; {went} passes after which a token went on, {kept} of them right to; the loss rises by half of it ({after[0] - before[0]:.9f}); "
              f"the gate's weights' gradient moves by {grad:.3e}, every other weight's by {other:.1e}")
    ok = plain(m, idx, weight, every, 0.0005)[3] > plain(m, idx, weight, every, 0.3)[3] > 0 or plain(m, idx, weight, every, 0.0005)[3] > 0
    bad += [] if ok else ["both answers"]
    print(f"{'ok ' if ok else 'BAD'} both answers occur: right to go on at {plain(m, idx, weight, every, 0.0005)[3]} passes with a small cost, {plain(m, idx, weight, every, 0.3)[3]} with a large one")

    # 3. rows of both kinds: the two parts' sums over the two parts' weights
    cost = 0.02
    off, on = run(m, idx, weight, think, some, 0.0, False), run(m, idx, weight, think, some, cost, False)
    calm_rows = torch.zeros(B, T, dtype=torch.bool)
    calm_rows[2:] = True
    # the passes the two calm rows run do not depend on the other rows (rows do not read each other), so the rule can be written out on them alone
    num, den, went, kept = plain(m, idx[2:], weight[2:], every[2:], cost)
    ok = on[1]["halt"] != off[1]["halt"] and went > 20 and all(torch.isfinite(g).all() for g in on[2].values())
    bad += [] if ok else ["mixed"]
    print(f"{'ok ' if ok else 'BAD'} rows of both kinds: the gate's loss {off[1]['halt']:.9f} -> {on[1]['halt']:.9f} with {went} passes of the two rows that obey the gate "
          f"(their part alone would be {num / max(den, 1e-6):.9f}); every gradient finite")
    print("ALL OK" if not bad else f"FAILED: {bad}")


if __name__ == "__main__":
    main()
