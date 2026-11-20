"""Does the loop earn its passes? Questions that need several steps of reasoning, sorted by how
many, scored after each forced pass and with the halt gate deciding.

    python hops.py runs/v4/model.pt

If thinking in a loop works, the long-hop rows get better from pass to pass and the gate takes
more passes on them. If every row is as good after two passes as after the last, the loop is idle.
A model trained on chains of thought has its answer only after it has said the chain, a pass for
each link (two for a link named by more than two tokens); before that it is saying its thoughts,
which count as wrong here.

Each kind of question is asked twice: about things named by one token, and about things that
can take several (two words, or a string spelled in bytes). A "no" marked hard is one whose two
ends look like a "yes": only following the links answers it.
"""
import argparse
import random
from collections import Counter

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load, rope
from slm.tasks import chain, deref, say


def build(make, multi, n_convs, length, model):
    """Conversations of nothing but `make` questions -> packed tensors, and each turn's label."""
    tok, scripts, labels, name = model.tok, [], [], make.__name__ + "_multi" * multi
    for i in range(n_convs):
        s, row = Script(random.Random(f"hops-{name}-{i}"), model.c.chunk, tok), []
        while True:
            prompt, answer, label, *_ = make(s.w, multi)
            if s.n + len(tok.enc(prompt)) + len(tok.enc(str(answer))) + 3 > length:
                break
            s.turn(name, prompt, say(str(answer)))
            row.append(label)
        scripts.append(s.conv())
        labels.append(row)
    return as_tensor(scripts, length, model.c.chunk), labels


@torch.no_grad()
def score(model, data, labels, thr=0.5, batch=16):
    """-> per label: turns right after each forced pass; turns right, passes spent on the answer
    and turns that took 3 or more passes, with the gate deciding; and the number of turns.

    The gate's answer is read as the model is used: a token whose gate and thought say go on runs
    past the first `max_loops` passes, up to the model's cap (`SLM.beyond`). Until 19 November it
    was read from the pass with `deep`, which ends every token at pass `max_loops`: on a model with
    a cap of 100 a turn whose answer needs a later pass was scored on a cut answer (1 turn of about
    370 on `exp-mxh-sf-g0`). The passes spent are counted in the same pass (`count`), every pass a
    token runs; until 20 November they came from a third pass with `deep`, which counted the first
    `max_loops` only."""
    dev, R, out = next(model.parameters()).device, model.c.max_loops, Counter()
    conv = data[0]
    for s in range(0, len(conv), batch):
        idx, mask, _, turn = conv[s:s + batch, :4].to(dev).long().unbind(1)
        told = mask[:, 1:] > 0  # positions whose next token the model has to produce
        forced, _, _, table, *more = model(idx, thr=1.0, deep=True)
        if model.c.coda:  # what a token says goes through the block after the loop: each pass as the token would say it had it stopped there
            forced = model.coda_passes(*more[-1], rope(0, idx.shape[1], model.c.hd, dev))
        ran = torch.zeros_like(idx)  # the passes each token runs, the gate deciding
        gated = model(idx, thr=thr, head=False, count=ran)[0]  # the gate's answer as the model is used: on past pass `max_loops` where the gate says so
        b, t = told.nonzero().unbind(1)  # ... and only these positions are scored (until 19 November every position of every pass)
        wrong = [torch.zeros_like(told).index_put((b, t), F.linear(h[b, t], table).argmax(-1) != idx[b, t + 1]) for h in (*forced, gated)]
        spent = ran[:, :-1]
        for b in range(len(idx)):
            bad = [set(turn[b, 1:][w[b]].tolist()) for w in wrong]
            for j, label in enumerate(labels[s + b], 1):
                mine = told[b] & (turn[b, 1:] == j)
                for r in range(R):
                    out[label, r] += j not in bad[r]
                out[label, "gate"] += j not in bad[R]
                out[label, "passes"] += spent[b][mine].float().mean().item()
                out[label, "deep"] += (spent[b][mine] >= 3).any().item()
                out[label, "n"] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=96, help="conversations per kind of question")
    ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    model = load(a.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    R = model.c.max_loops
    for title, make, multi in (("implication chains", chain, False), ("variable chains", deref, False),
                               ("implication chains, atoms of one or several tokens", chain, True),
                               ("variable chains, names of one or several tokens", deref, True)):
        sc = score(model, *build(make, multi, a.n, a.len, model), a.thr)
        names = sorted({k[0] for k in sc})
        print(f"{title}: turns right after r forced passes | with the gate: right, passes on the answer, share taking 3+ passes")
        print(f"  {'':27s}" + "".join(f"{r + 1:>8d}" for r in range(R)) + "   |" + f"{'right':>8s}{'passes':>8s}{'3+':>8s}{'turns':>8s}")
        for name in names + ["all"]:
            rows = names if name == "all" else [name]
            n = sum(sc[k, "n"] for k in rows)
            cell = lambda key, pct=True: f"{sum(sc[k, key] for k in rows) / n:{'8.1%' if pct else '8.2f'}}"
            print(f"  {name:27s}" + "".join(cell(r) for r in range(R)) + "   |" + cell("gate") + cell("passes", False) + cell("deep") + f"{n:8d}")


if __name__ == "__main__":
    main()
