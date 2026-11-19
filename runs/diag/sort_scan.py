"""The comparison chain of `sort` (runs/diag/code-sp3, layout 3): which of its passes hold? (18 November, D087)

    cd runs/diag/code-sp3 && SLM_SORT_CHAIN=3 PYTHONPATH=. python -B ../sort_scan.py CONVERSATIONS CKPT [CKPT ...]

Conversations of sort alone (as sort_probe.py makes them). Two readings of every word of every answer:
1. Each pass asked by itself, the data's chain before it (as runs/diag/chain_steps.py): does it say the first two
   letters of the least item so far? The first pass names the first item not said yet; a pass after it has two items
   in its hands and names the lesser: counted apart where the least stays and where the new item is taken. Then the
   answer's token with the whole chain given.
2. The model thinking its own way: is its first pass the data's (what it says, where it points), is the whole chain,
   does its last pass point at the item the answer says next, is the answer's token right (and where that last pass
   pointed right); by the word's place in the answer (first, between, last). GPU under 4 GB."""
import random
import sys
from collections import Counter

import torch
import torch.nn.functional as F

import slm.data as D
import slm.tasks as T
from slm.model import load


def main():
    n, ckpts = int(sys.argv[1]), sys.argv[2:]
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name != "sort"})
    for ckpt in ckpts:
        model = load(ckpt, dev)
        tok, c = model.tok, model.c
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
        conv, sheets, load_at = D.as_tensor(convs, 512, c.chunk)
        res, forced = Counter(), Counter()
        for s in range(0, len(conv), 16):
            part = conv[s:s + 16].to(dev).long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            thoughts, points = T.unpack(part)
            gold = F.pad(thoughts[..., 1:], (0, 1), value=-1)  # (B, passes, slots, T): the chain for the token after position t
            spot = F.pad(points[..., 1:], (0, 1), value=-1)
            sets, at = model.write_sets(sheets[s:s + 16].to(dev).long(), 1), load_at[s:s + 16].to(dev).long()
            said, aimed = [], []
            with torch.no_grad():
                out = model(idx, explore=torch.ones_like(idx, dtype=torch.bool), deep=True, sets=sets, load_at=at, thoughts=gold, points=spot)
                h, table = out[0], out[3]
                first, second = F.linear(h, table).argmax(-1), F.linear(model.slot(h, 1), table).argmax(-1)  # (R, B, T)
                logits, _ = model(idx, sets=sets, load_at=at, said=said, aimed=aimed)
            mine = torch.stack(said, 1).transpose(2, 3)    # (B, passes, slots, T), at the position that says it
            place = torch.stack(aimed, 1).transpose(2, 3)  # (B, passes, 2, T)
            P = min(mine.shape[1], gold.shape[1])
            guess, y = logits.argmax(-1), F.pad(idx[:, 1:], (0, 1))
            has = gold[:, 0, 0] >= 0
            for b, t in has.nonzero().tolist():
                steps = int((gold[b, :, 0, t] >= 0).sum().item())
                here = (turn[b] == turn[b, t + 1]) & has[b]
                order, count = int(here[:t].sum().item()), int(here.sum().item())
                where = "first" if order == 0 else "last" if order == count - 1 else "between"
                # 1. each pass with the data's chain before it
                for r in range(steps):
                    want = [g for g in gold[b, r, :, t].tolist() if g >= 0]
                    ok = first[r, b, t].item() == want[0] and (len(want) < 2 or second[r, b, t].item() == want[1])
                    kind = "the first pass (the first item left)" if r == 0 else \
                        "a comparison, the new item is taken" if spot[b, r, 0, t] != spot[b, r - 1, 0, t] else "a comparison, the least stays"
                    forced[kind, "n"] += 1
                    forced[kind, "right"] += ok
                if steps < len(h):
                    forced["the answer's token, the chain given", "n"] += 1
                    forced["the answer's token, the chain given", "right"] += first[steps, b, t].item() == y[b, t].item()
                # 2. its own way
                ran = int((mine[b, :, 0, t] >= 0).sum().item())
                first_ok = (mine[b, 0, :, t] == gold[b, 0, :, t]).all().item() and (place[b, 0, :, t] == spot[b, 0, :, t]).all().item()
                whole = (mine[b, :P, :, t] == gold[b, :P, :, t]).all().item() and (place[b, :P, :, t] == spot[b, :P, :, t]).all().item() and not (mine[b, P:, 0, t] >= 0).any().item()
                last_ok = ran > 0 and (place[b, ran - 1, :, t] == spot[b, steps - 1, :, t]).all().item()
                right = (guess[b, t] == y[b, t]).item()
                for key in (where, "all", f"chain of {steps}"):
                    res[key, "n"] += 1
                    res[key, "first"] += first_ok
                    res[key, "whole"] += whole
                    res[key, "last"] += last_ok
                    res[key, "answer"] += right
                    res[key, "answer, last right"] += right and last_ok
                    res[key, "ran"] += ran
                    res[key, "steps"] += steps
        print(f"{'/'.join(ckpt.split('/')[-2:])}: {n} conversations of sort; {res['all', 'n']} words of answers")
        print("   each pass with the data's chain before it: " + "   ".join(f"{k}: {forced[k, 'right'] / max(1, forced[k, 'n']):.1%} of {forced[k, 'n']}" for k in
              ("the first pass (the first item left)", "a comparison, the least stays", "a comparison, the new item is taken", "the answer's token, the chain given")))
        for key in ["first", "between", "last", "all"] + sorted(k for k, m in res if m == "n" and k.startswith("chain of")):
            m = res[key, "n"]
            print(f"   its own way, {key:9s} ({m:5d}): the first pass the data's {res[key, 'first'] / m:.0%}; the chain whole {res[key, 'whole'] / m:.0%}; the last pass points at the item {res[key, 'last'] / m:.0%}; "
                  f"the answer's token {res[key, 'answer'] / m:.0%}, and {res[key, 'answer, last right'] / max(1, res[key, 'last']):.0%} where it pointed right; passes {res[key, 'ran'] / m:.1f} (the data's {res[key, 'steps'] / m:.1f})")


if __name__ == "__main__":
    main()
