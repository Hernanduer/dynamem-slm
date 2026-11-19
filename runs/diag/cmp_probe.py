"""The two comparison tasks alone, for the test of the comparison read (runs/diag/code-cmp1, 17 November):

    cd runs/diag/code-cmp1 && PYTHONPATH=. python -B ../cmp_probe.py CONVERSATIONS CKPT [CKPT ...]

Conversations of `if` and `var_if` turns only (the test set's weights between the two, its wordings, chains of up to 7
steps), the same for every checkpoint. Teacher-forced, the percent of turns right:
  gate       as scored everywhere: a token stops where its own gate says (0.5)
  every      every pass forced
  chain      gate, and the turn's chain of thought said whole as well (`evaluate.chain_misses`)
  no places  gate, for a model with the comparison read: the two places NOT given. How much of its score is the read.
A model without the read is never given the places. The chain of this copy has a step the earlier data did not (the
operator, before "yes"/"no"), so `chain` of a model trained on the earlier data is low by construction: read its `gate`."""
import random
import sys

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load

ONLY = ("if", "var_if")


def main():
    n, ckpts = int(sys.argv[1]), sys.argv[2:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 6 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in ONLY})
    print(f"{n} conversations of 512 tokens, `if` and `var_if` only; percent of turns right, teacher-forced")
    print(f"{'':44s}{'task':8s}{'turns':>7s}{'gate':>8s}{'every':>8s}{'chain':>8s}{'no places':>11s}{'passes':>8s}")
    for ckpt in ckpts:
        model = load(ckpt, dev)
        convs = [T.conversation(random.Random(f"cmp-probe-{i}"), 512, model.c.chunk, model.tok, cum) for i in range(n)]
        data = E.as_tensor(convs, 512, model.c.chunk)
        runs = {"gate": E.teacher_forced(model, data), "every": E.teacher_forced(model, data, thr=1.0),
                "chain": E.teacher_forced(model, data, chains=True)}
        if model.c.cmp:
            runs["no places"] = E.teacher_forced(model, data, oracle=False)
        named = {k: E.by_name(s) for k, (s, _) in runs.items()}
        name = "/".join(ckpt.split("/")[-2:]) + f" ({model.n_params():,}{', read ' + str(model.c.cmp) if model.c.cmp else ''})"
        for task in ONLY:
            pct = lambda k: f"{100 * named[k][task, 0] / max(1, named[k][task, 1]):.1f}" if k in named else "-"
            print(f"{name:44s}{task:8s}{named['gate'][task, 1]:7d}{pct('gate'):>8s}{pct('every'):>8s}{pct('chain'):>8s}{pct('no places'):>11s}{runs['gate'][1]:8.2f}")
            name = ""


if __name__ == "__main__":
    main()
