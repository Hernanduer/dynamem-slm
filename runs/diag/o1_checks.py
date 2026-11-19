"""Checks of runs/diag/code-o1 (18 November, evening), on the CPU, small models, 64 bits. code-o1 is code-lg6 with
the exact rewrites of a review of the model's speed (docs/reviews/2026-11-18-model-performance-opus.md):

    C1      the loss head's softmax chain as one function (`_soft`), compiled on the card
    C3      only the memory sets a batch loads (`Loaded`, `compact_sets`), their places read from the batch on the CPU
    C5      a later slot's reshuffle on that slot's rows only
    C2 (1)  the read inside a chunk, for the tokens that go on past `max_loops`, by matching keys directly

    cd runs/diag/code-lg6 && PYTHONPATH=. python -B ../o1_checks.py dump FILE     the code before
    cd runs/diag/code-o1  && PYTHONPATH=. python -B ../o1_checks.py FILE

(With O1_KW="qk_norm=True, ortho_end=True" in both commands: the same with switches of the model on, for a copy that has
the rewrites and the switches, code-c1, against the copy that has the switches alone, code-n2.)

1. The training loss, what it reports and every gradient are the code before's (FILE): every token running every pass
   and half of them; sets loaded (two in a row in different chunks, two in one chunk, a row with one, a row with none),
   a batch that loads none, and no sheets at all; thoughts in two slots; places pointed at; a write cost; chains past
   `max_loops`, so that `beyond` runs; the read inside a chunk off, on, and on by matching keys (`fast_near`). In the
   new code each case is run twice: the loaded sets' places found on the device, and given from the CPU as training
   gives them (`slm.data.loads`).
2. Scoring (no gradients, the gates deciding, dense sets) gives the code before's outputs, also where tokens go on
   past `max_loops` with the read inside a chunk.
3. The rewritten paths are the ones taken (counted, in the new code).
"""
import os
import random
import sys

import torch

import slm.data as D
import slm.model as M
from slm.model import SLM, Config
from slm.tok import PAD, VOCAB

torch.set_num_threads(2)
KW = dict(d=48, n_head=4, mlp=96, chunk=16, dk=32, dv=16, max_loops=3, expand=256, active=8, words=50, in_proj=True, slots=2, feed=True,
          point=16, ahead=True, nowhere=True, kv_heads=2, n_pre=2, no_m=True, small_emb=True, after_spot=True, cap=12)
KW.update(eval("dict(" + os.environ.get("O1_KW", "") + ")"))  # switches of the model both copies have, e.g. O1_KW="qk_norm=True, ortho_end=True" (code-n2 against code-c1)
NEW = hasattr(M, "compact_sets")
COUNT = {}


def counted(owner, name):
    f = getattr(owner, name)
    def run(*a, **k):
        COUNT[name] = COUNT.get(name, 0) + 1
        if name == "nearby_rows_dense":
            COUNT["tokens read past max_loops"] = COUNT.get("tokens read past max_loops", 0) + len(a[6])
        return f(*a, **k)
    setattr(owner, name, run)


if NEW:
    counted(M, "nearby_rows_dense")
    for name in ("add_to", "loaded", "loaded_rows"):
        counted(M.Loaded, name)


def places(B, R, T, C, share=0.15):
    """Random places for passes to point at, as the data packs them (tests/test_core.py): (B, R, 2, T), the first and last
    position, for the token at each position, inside the window of the position before it."""
    out = torch.full((B, R, 2, T), -1)
    for b, r, p in (torch.rand(B, R, T) < share).nonzero().tolist():
        if p >= 2:
            lo = max((p - 1) // C - 1, 0) * C
            first = random.Random(b * 1000 + r * 100 + p).randint(lo, p - 1)
            out[b, r, :, p] = torch.tensor([first, random.Random(p).randint(first, p - 1)])
    return out


def model(near, fast):
    """A small model in which the stop gate, the overlay, the thoughts and the pointer all matter."""
    torch.manual_seed(0)
    m = SLM(Config(**KW)).double().eval()
    with torch.no_grad():
        m.halt.weight.normal_(std=0.5)
        m.halt.bias.zero_()
        m.mem.o.weight.mul_(20)
        m.passes.normal_(std=0.03)
        m.says.weight.normal_(std=0.5)
        m.says.bias.fill_(-0.3)
        m.fed.normal_(std=0.5)
        m.aimed.normal_(std=0.5)
        m.mem.gate.bias.fill_(1.0)  # most tokens write
    m.mem.fast_crowd = True
    m.c.near, m.mem.fast_near = near, fast
    return m


def batch(sets):
    """Four conversations of 64 tokens (four chunks). sets: 'some', 'none' (sheets that are all padding) or 'no sheets'."""
    g = torch.Generator().manual_seed(7)
    rnd = lambda *shape: torch.rand(*shape, generator=g)
    ints = lambda hi, *shape: torch.randint(0, hi, shape, generator=g)
    R = KW["max_loops"] - 1
    idx = ints(256 + 50, 4, 64)
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:] = PAD
    sheets, load_at = 1 + ints(255, 4, 2, 32), torch.tensor([[5, 40], [20, -1], [-1, -1], [33, 38]])
    sheets[0, 1, 16:], sheets[1, 1], sheets[2], sheets[3, 0, 20:] = PAD, PAD, PAD, PAD
    if sets != "some":
        sheets, load_at = torch.full_like(sheets, PAD), torch.full_like(load_at, -1)
    weight, think = rnd(4, 64).double() * (idx != PAD), rnd(4, 64) < 0.3
    thoughts = torch.where(rnd(4, R + 3, 2, 64) < 0.15, ints(256, 4, R + 3, 2, 64), -1)
    thoughts[..., 1, :] = torch.where(thoughts[..., 0, :] >= 0, thoughts[..., 1, :], -1)
    assert (thoughts[:, :R, 1] >= 0).any() and (thoughts[:, R + 1, 0] >= 0).any()  # a second slot within the passes of all; chains that go on
    torch.manual_seed(3)  # `places` draws from the global generator
    pts = torch.full((4, R + 3, 2, 64), -1)
    pts[:, :R] = places(4, R, 64, 16)
    calm = rnd(4, 64) < 0.3
    if sets == "no sheets":
        sheets = load_at = None
    return idx, weight, think, sheets, load_at, thoughts, pts, calm


def train_case(near, fast, sets, p_seq, calm, given):
    m = model(near, fast)
    idx, weight, think, sheets, load_at, thoughts, pts, quiet = batch(sets)
    m.train()
    m.zero_grad()
    torch.manual_seed(1)
    kw = {"loads": D.loads(load_at.int())} if given and load_at is not None else {}
    loss, stats = m.loss(idx, weight, think, sheets, load_at, p_seq, thoughts=thoughts, slot_weight=3.0, write_cost=0.3, block=50, points=pts,
                         point_weight=5.0, regret=4.0, calm=quiet if calm else None, **kw)
    loss.backward()
    flat = stats.items() if isinstance(stats, dict) else enumerate(stats)
    told = {str(k): float(v) for k, v in flat if isinstance(v, (int, float)) or (torch.is_tensor(v) and v.numel() == 1)}
    return loss.item(), told, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}


def score_case(near, fast, seed):
    m = model(near, fast).eval()
    with torch.no_grad():
        torch.manual_seed(seed)
        m.halt.bias.fill_(-1.5)  # few tokens stop early: some go on past `max_loops`
        m.says.bias[-1] = -2.0   # ... the passes that say nothing are rarer, so more of them say a thought to read back
        idx, _, _, sheets, load_at, _, _, _ = batch("some")
        logits, _ = m(idx, sets=m.write_sets(sheets), load_at=load_at)
    return logits, None


TRAIN = [(near, fast, sets, p, calm) for near, fast in ((False, False), (True, False), (True, True)) for sets in ("some", "none", "no sheets")
         for p, calm in ((1.0, False), (0.5, False), (0.5, True))]
SCORE = [(near, fast, seed) for near, fast in ((False, False), (True, False), (True, True)) for seed in (0, 1)]


def main():
    if sys.argv[1] == "dump":
        assert not NEW, "dump from the code before"
        torch.save({"train": {c: train_case(*c, False) for c in TRAIN}, "score": {c: score_case(*c) for c in SCORE}}, sys.argv[2])
        return print(f"{len(TRAIN)} training cases and {len(SCORE)} scoring cases written to {sys.argv[2]}")
    assert NEW, "compare from code-o1"
    old, bad, n = torch.load(sys.argv[1]), [], 0
    for c in TRAIN:
        loss0, told0, grads0 = old["train"][c]
        for given in (False, True):
            loss, told, grads = train_case(*c, given)
            worst = max(float((grads[k] - grads0[k]).abs().max() / max(1.0, float(grads0[k].abs().max()))) for k in grads0) if grads.keys() == grads0.keys() else float("inf")
            said = max((abs(told[k] - told0[k]) for k in told0), default=0.0) if told.keys() == told0.keys() else float("inf")
            live = sum(float(v.abs().sum()) > 0 for v in grads.values())
            ok = abs(loss - loss0) <= 1e-12 * max(1.0, abs(loss0)) and worst <= 1e-10 and said <= 1e-10
            n += 1
            bad += [] if ok else [(c, given)]
            print(f"{'ok ' if ok else 'BAD'} train near={c[0]!s:5} fast={c[1]!s:5} sets={c[2]:9} p_seq={c[3]} calm={c[4]!s:5} places {'given' if given else 'found'}: "
                  f"loss {loss:.12f} (diff {abs(loss - loss0):.1e}), gradients of {len(grads)} ({live} not zero) differ by {worst:.1e}, what it reports by {said:.1e}")
    for c in SCORE:
        logits0, before = old["score"][c][0], COUNT.get("tokens read past max_loops", 0)
        logits = score_case(*c)[0]
        diff, far = float((logits - logits0).abs().max()), COUNT.get("tokens read past max_loops", 0) - before
        ok = diff <= 1e-10 and (far > 0 or not c[0])  # with the read inside a chunk, some tokens must have gone on past `max_loops` and read
        n += 1
        bad += [] if ok else [c]
        print(f"{'ok ' if ok else 'BAD'} score near={c[0]!s:5} fast={c[1]!s:5} seed={c[2]}: outputs differ by {diff:.1e}; {far} reads inside a chunk past max_loops")
    print("the new paths, calls:", COUNT)
    need = {"nearby_rows_dense", "add_to", "loaded", "loaded_rows"}
    if need - COUNT.keys():
        bad.append(("never called", sorted(need - COUNT.keys())))
    print(f"ALL OK, {n} checks" if not bad else f"FAILED: {bad}")


if __name__ == "__main__":
    main()
