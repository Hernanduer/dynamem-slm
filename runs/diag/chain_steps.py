"""Which step of a chain of thought fails? Each pass scored by itself, with the chain BEFORE it given as the data has it:

    cd runs/diag/CODE && PYTHONPATH=. python -B ../chain_steps.py CONVERSATIONS TASK[,TASK...] CKPT [CKPT ...]

Conversations of the named tasks only (as runs/diag/task_probe.py makes them). Every pass is run, and after each pass the
thought read back is the data's, not the model's own (as in training), so a pass is asked its own step with everything
before it right. A step is counted by what it has to say: a name (a variable, a word), a number, an operator (< >),
two signs (how two numbers compare, tens and units), yes / no; then the token of the answer the chain leads to; and, on a second line, by the pass it is (pass 1, pass 2, ...). Percent of such passes whose first token is the one due (and,
for steps of two tokens, both). So a chain that is said whole in half the turns shows here whether one kind of step is at
chance or every step loses a little. For a model with the comparison read (code-cmp1) the two places are given as well."""
import random
import sys
from collections import Counter

import torch
import torch.nn.functional as F

import evaluate as E
import slm.tasks as T
from slm.model import load


def kind(text):
    text = text.strip()
    signs = len(text) == 2 and set(text) <= set("<>=")  # how two numbers compare digit by digit (code-vif1)
    return "number" if text.isdigit() else "signs" if signs else "operator" if text in ("<", ">") else "yes/no" if text in ("yes", "no") else "name"


def main():
    n, only, ckpts = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in only})
    pair = getattr(T, "PAIR", None)
    for ckpt in ckpts:
        model = load(ckpt, dev)
        tok, c = model.tok, model.c
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
        conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
        right, total = Counter(), Counter()
        for s in range(0, len(conv), 16):
            part = conv[s:s + 16].to(dev).long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            thoughts, points = T.unpack(part)
            at = F.pad(thoughts[..., 1:], (0, 1), value=-1)   # (B, steps, slots, T): the chain for the token after position t
            aim = F.pad(points[..., 1:], (0, 1), value=-1)
            kw = {}
            if pair is not None:
                if getattr(c, "cmp", 0):
                    kw["pairs"] = torch.where(aim <= pair, pair - aim, -1)
                aim = torch.where(aim <= pair, -1, aim)
            sets = model.write_sets(sheets[s:s + 16].to(dev).long())
            with torch.no_grad():
                h, stop, ran, table, *_ = model(idx, explore=torch.ones_like(idx, dtype=torch.bool), deep=True, sets=sets, load_at=load_at[s:s + 16].to(dev).long(),
                                                thoughts=at, points=aim if c.point else None, **kw)
                first = F.linear(h, table).argmax(-1)                                   # (R, B, T)
                second = F.linear(model.slot(h, 1), table).argmax(-1) if c.slots > 1 else None
            for b, t in (at[:, 0, 0] >= 0).nonzero().tolist():
                name = T.task_name(tid[b, t + 1].item())
                steps = int((at[b, :, 0, t] >= 0).sum())
                for r in range(steps):
                    gold = [g for g in at[b, r, :, t].tolist() if g >= 0]
                    k = kind(tok.dec(gold))
                    ok = first[r, b, t].item() == gold[0] and (len(gold) < 2 or second[r, b, t].item() == gold[1])
                    for key in ((name, k), (name, f"pass {r + 1}")):
                        right[key] += ok
                        total[key] += 1
                if steps < len(h):
                    right[name, "the answer's token"] += first[steps, b, t].item() == idx[b, t + 1].item()
                    total[name, "the answer's token"] += 1
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {n} conversations, each pass with the data's chain before it")
        for name in only:
            keys = [k for k in total if k[0] == name]
            order = ["name", "number", "signs", "operator", "yes/no", "the answer's token"]
            kinds = sorted((k for k in keys if k[1] in order), key=lambda k: order.index(k[1]))
            passes = sorted((k for k in keys if k[1] not in order), key=lambda k: int(k[1].split()[1]))
            print(f"  {name:12s}" + "   ".join(f"{k[1]}: {100 * right[k] / total[k]:.1f}% of {total[k]}" for k in kinds))
            print(f"  {'':12s}" + "   ".join(f"{k[1]}: {100 * right[k] / total[k]:.0f}% of {total[k]}" for k in passes))


if __name__ == "__main__":
    main()
