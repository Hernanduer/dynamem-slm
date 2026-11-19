"""A few tasks alone, many turns of each, for tests of whether a task is learned (17 November, night):

    cd runs/diag/CODE && PYTHONPATH=. python -B ../task_probe.py CONVERSATIONS TASK[,TASK...] CKPT [CKPT ...]

Conversations of the named tasks only (in the test set's proportions between them, its wordings, chains of up to 7 steps),
the same for every checkpoint that has the same vocabulary. Teacher-forced, percent of turns right: `gate` as scored
everywhere (a token stops where its gate says), `every` with every pass forced. A task with tool calls counts as its
turns do in evaluate.py (every token the model must produce, the calls included)."""
import random
import sys

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load


def main():
    n, only, ckpts = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 6 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in only})
    print(f"{n} conversations of 512 tokens, the tasks {', '.join(only)} only; percent of turns right, teacher-forced (gate / every pass), and the turns")
    print(f"{'':40s}" + "".join(f"{t:>20s}" for t in only) + f"{'passes':>8s}")
    for ckpt in ckpts:
        model = load(ckpt, dev)
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, model.c.chunk, model.tok, cum) for i in range(n)]
        data = E.as_tensor(convs, 512, model.c.chunk)
        (gate, passes), (every, _) = E.teacher_forced(model, data), E.teacher_forced(model, data, thr=1.0)
        g, e = E.by_name(gate), E.by_name(every)
        cell = lambda t: f"{100 * g[t, 0] / max(1, g[t, 1]):.1f} / {100 * e[t, 0] / max(1, e[t, 1]):.1f} ({g[t, 1]})"
        print(f"{'/'.join(ckpt.split('/')[-2:]):40s}" + "".join(f"{cell(t):>20s}" for t in only) + f"{passes:8.2f}")


if __name__ == "__main__":
    main()
