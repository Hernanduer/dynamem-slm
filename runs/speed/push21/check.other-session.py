"""The rewrites in fast.py against SLM.loss as it is, in float64 on the CPU: loss, statistics and
the gradient of every parameter, over task and story batches, lengths, p_seq, p_chain and --lean.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=.:<scratch>/prof .venv/bin/python -B <scratch>/prof/check.py
"""
import copy
import itertools
import sys

import torch

import fast
from opcount import batch, prepare
from slm.model import load


def run(model, data, p_seq, p_chain, seed, cpu_used=False):
    idx, weight, think, sheets, load_at, thoughts = data
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    kw = {"sheets_used": fast.chunks_used(sheets, model.c.chunk)} if cpu_used else {}
    loss, stats = model.loss(idx, weight, think, sheets, load_at, p_seq, 0.25, thoughts=thoughts, p_chain=p_chain, **kw)
    loss.backward()
    return loss.detach(), {k: float(v) for k, v in stats.items()}, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "runs/v18/model.pt"
    base = load(path).double().train()
    variants = {"topk_sparse": dict(topk_sparse=True, head=False), "head": dict(topk_sparse=False, head=True),
                "both": dict(topk_sparse=True, head=True), "all": dict(topk_sparse=True, head=True, nosync=True)}
    worst = {}
    cases = 0
    for (n, story), p_seq, p_chain, lean in itertools.product([(512, 0), (512, 1), (1024, 0), (2048, 0)], [1.0, 0.5, 0.0], [0.0, 0.5], [False, True]):
        if story and p_chain:
            continue
        data = prepare(*batch(base, n, 2048, story, 7))
        base.lean = lean
        ref_loss, ref_stats, ref_grad = run(base, data, p_seq, p_chain, 3)
        for name, kw in variants.items():
            m = fast.apply(copy.deepcopy(base), **kw)
            m.lean = lean
            loss, stats, grad = run(m, data, p_seq, p_chain, 3, cpu_used=name == "all")
            assert grad.keys() == ref_grad.keys(), (name, set(grad) ^ set(ref_grad))
            dl = abs(float(loss - ref_loss))
            ds = max(abs(stats[k] - ref_stats[k]) for k in ref_stats)
            dg = max(float((grad[k] - ref_grad[k]).abs().max() / ref_grad[k].abs().max().clamp(min=1e-30)) for k in ref_grad)
            w = worst.setdefault(name, [0.0, 0.0, 0.0])
            worst[name] = [max(w[0], dl), max(w[1], ds), max(w[2], dg)]
        cases += 1
        print(f"len {n:4d} {'stories' if story else 'tasks  '} p_seq {p_seq} p_chain {p_chain} lean {lean!s:5}  loss {float(ref_loss):.6f}  "
              + "  ".join(f"{k}: worst so far loss {v[0]:.1e} stats {v[1]:.1e} grad (relative to its largest) {v[2]:.1e}" for k, v in worst.items() if k == "all"), flush=True)
    print(f"\n{cases} cases, float64:")
    for k, v in worst.items():
        print(f"  {k:12s} largest difference: loss {v[0]:.1e}, statistics {v[1]:.1e}, gradient {v[2]:.1e} of the largest gradient entry")


if __name__ == "__main__":
    main()
