"""The stop gate's threshold swept on a checkpoint, no training:

    cd runs/diag/code-var2z && PYTHONPATH=. python -B ../gate_sweep.py CKPT [conversations]

A token stops once its gate's stop probability is over the threshold (0.5 in every score so far), so a higher threshold
thinks longer. For each threshold: the percent of turns right over everything and by group (teacher-forced, the test set of
the code folder it is run from), the passes a token, and the tasks that move by 5 points or more across the sweep.
Proposed by a review of 17 November: with every pass forced exp-var-g0 gets `bigger` 96.7% against 82.5% with its gate, at
8.00 passes a token against 1.30. The question is what a threshold in between buys, and at what cost in passes."""
import sys

import torch

import evaluate as E
from slm.model import load

THRS = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)


def main():
    ckpt, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 256
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 7 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    model = load(ckpt, dev)
    convs = E.fixed_convs(n, 1024, model.c.chunk, "test", model.tok)
    data = E.as_tensor(convs, 1024, model.c.chunk)
    got = {t: E.teacher_forced(model, data, True, t) for t in THRS}
    named = {t: E.by_name(s) for t, (s, _) in got.items()}
    pct = lambda t, name: 100 * named[t][name, 0] / max(1, named[t][name, 1])
    print(f"{ckpt}: {n} conversations of 1,024 tokens, teacher-forced; the threshold on the gate's stop probability across")
    print(f"{'':18s}" + "".join(f"{t:>8.2f}" for t in THRS) + "   turns")
    print(f"{'passes a token':18s}" + "".join(f"{p:8.2f}" for _, p in got.values()))
    for g in ("all", *E.GROUPS):
        print(f"{g:18s}" + "".join(f"{100 * E.grouped(s)[g]:8.1f}" for s, _ in got.values()))
    print("tasks that move by 5 points or more across the sweep:")
    for name in E.KINDS:
        turns = named[0.5][name, 1]
        if turns and max(pct(t, name) for t in THRS) - min(pct(t, name) for t in THRS) >= 5:
            print(f"{name:18s}" + "".join(f"{pct(t, name):8.1f}" for t in THRS) + f"{turns:8d}")


if __name__ == "__main__":
    main()
