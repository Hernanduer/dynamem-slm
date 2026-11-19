"""The letter chain of `sort` (runs/diag/code-sp1): does the first pass point at the right item? (18 November, D087)

    cd runs/diag/code-sp1 && SLM_SORT_CHAIN=1 PYTHONPATH=. python -B ../sort_point.py CONVERSATIONS CKPT [CKPT ...]

Conversations of sort alone (as sort_probe.py makes them), the model thinking its own way. The first pass of a word's
chain has nothing before it, so what it does is the model's own choice of the next item: where it points, against the
data's place; by which word of the answer it is (first, between, last). Then the same for the whole chain (every pass
says and points as the data has it) and for the answer's word. GPU under 4 GB."""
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
        thoughts, points = (t.long() for t in T.unpack(conv))
        res = Counter()
        for s in range(0, len(conv), 16):
            part = conv[s:s + 16].to(dev).long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            said, aimed = [], []
            with torch.no_grad():
                logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 16].to(dev).long(), 1), load_at=load_at[s:s + 16].to(dev).long(), said=said, aimed=aimed)
            mine = torch.stack(said, 1).transpose(2, 3)   # (B, passes, slots, T), at the position that says it
            place = torch.stack(aimed, 1).transpose(2, 3)  # (B, passes, 2, T)
            gold = F.pad(thoughts[s:s + 16].to(dev)[..., 1:], (0, 1), value=-1)
            spot = F.pad(points[s:s + 16].to(dev)[..., 1:], (0, 1), value=-1)
            P = min(mine.shape[1], gold.shape[1])
            guess = logits.argmax(-1)
            y = F.pad(idx[:, 1:], (0, 1))
            has = (gold[:, 0, 0] >= 48) & (gold[:, 0, 0] <= 57)  # positions that say a word of a sorted answer next: its chain starts with the rank (layout 4 has other chains too: a letter, `.`)
            for b, t in has.nonzero().tolist():
                rank = int(chr(gold[b, 0, 0, t].item()))
                turn_here = turn[b] == turn[b, t + 1]
                last = int(has[b][turn_here].sum().item())
                where = "first" if rank == 1 else "last" if rank == last else "between"
                first_place = (place[b, 0, :, t] == spot[b, 0, :, t]).all().item()
                first_say = (mine[b, 0, :, t] == gold[b, 0, :, t]).all().item()
                steps = int((gold[b, :, 0, t] >= 0).sum().item())
                whole = (mine[b, :P, :, t] == gold[b, :P, :, t]).all().item() and (place[b, :P, :, t] == spot[b, :P, :, t]).all().item() and not (mine[b, P:, 0, t] >= 0).any().item()
                letters = (mine[b, 1:steps, :, t] == gold[b, 1:steps, :, t]).all().item()
                for key in (where, "all"):
                    res[key, "n"] += 1
                    res[key, "pass 1 points at the item"] += first_place
                    res[key, "pass 1 says the rank"] += first_say
                    res[key, "the letters as the data has them"] += letters
                    res[key, "the chain whole"] += whole
                    res[key, "the answer's token"] += (guess[b, t] == y[b, t]).item()
                    res[key, "the answer's token, pass 1 pointing right"] += (guess[b, t] == y[b, t]).item() and first_place
                    res[key, "passes said"] += int((mine[b, :, 0, t] >= 0).sum().item())
        print(f"{'/'.join(ckpt.split('/')[-2:])}: {n} conversations of sort; {res['all', 'n']} words of answers")
        for key in ("first", "between", "last", "all"):
            m = res[key, "n"]
            print(f"   {key:8s} ({m:5d}): pass 1 points at the item {res[key, 'pass 1 points at the item'] / m:.0%}, says the rank {res[key, 'pass 1 says the rank'] / m:.0%}; letters {res[key, 'the letters as the data has them'] / m:.0%}; "
                  f"the chain whole {res[key, 'the chain whole'] / m:.0%}; the answer's token {res[key, chr(116) + 'he answer' + chr(39) + 's token'] / m:.0%}, "
                  f"and {res[key, 'the answer' + chr(39) + 's token, pass 1 pointing right'] / max(1, res[key, 'pass 1 points at the item']):.0%} where pass 1 pointed right; passes said {res[key, 'passes said'] / m:.1f}")


if __name__ == "__main__":
    main()
