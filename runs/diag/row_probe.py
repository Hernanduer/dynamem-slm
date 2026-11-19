"""Does a task get worse when it is asked several times in a row? (18 November, night)

    cd runs/diag/CODE && PYTHONPATH=. python -B ../row_probe.py CONVERSATIONS TASK[,TASK...] CKPT [CKPT ...]

Conversations of the named tasks only (as runs/diag/task_probe.py makes them), so every turn has only turns of those
tasks before it. Teacher-forced with the gates as scored everywhere. By how many turns stand before the turn in its
conversation (0, 1, 2-3, 4-7, 8-15, 16+): percent of turns right, and the turns; then, pass by pass over the chains of
thought the data has for the turn, percent of passes that say their step as the data has it and percent of pointing
passes that point at the data's two ends (a pass the model adds after a chain's end is not counted here).
Found with it: `add` is right 87-93% of the time in mixed conversations and about half the time among sums alone."""
import random
import sys
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load

EDGES = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 15), (16, 999)]


def main():
    n, only, ckpts = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in only})
    for ckpt in ckpts:
        model = load(ckpt, dev)
        tok, c = model.tok, model.c
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
        conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
        right, total, passes, said_ok, pointed, aim_ok = (Counter() for _ in range(6))
        for s in range(0, len(conv), 32):
            part = conv[s:s + 32].to(dev).long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            said, aimed = [], []
            with torch.no_grad():
                logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 32].to(dev).long(), 1), load_at=load_at[s:s + 32].to(dev).long(), said=said, aimed=aimed)
            wrong = (logits[:, :-1].argmax(-1) != idx[:, 1:]) & (mask[:, 1:] > 0)
            # the chains at the position that says the token, as the scorer lines them up (evaluate.teacher_forced)
            gold, spot = (t[..., 1:].permute(1, 0, 3, 2) for t in T.unpack(part))  # (pass, row, position, slot or end)
            did = [torch.stack(said)[:, :, :-1], torch.stack(aimed)[:, :, :-1]]
            m = max(len(gold), len(did[0]))
            even = lambda t: torch.cat((t, t.new_full((m - len(t), *t.shape[1:]), -1)))
            gold, spot, did = even(gold), even(spot), [even(did[0]), even(did[1])]
            item = gold[..., 0] >= 0                                   # a pass the data has a step for
            word = item & (did[0] == gold).all(-1)                     # ... said as the data has it
            aim = spot[..., 0] >= 0                                    # a pass the data points with
            hit = aim & (did[1] == spot).all(-1)                       # ... at the same two ends
            for b in range(len(idx)):
                for k, t in enumerate(sorted(set(turn[b].tolist()) - {0})):
                    here = turn[b] == t
                    name = T.task_name(tid[b][here][-1].item())
                    key = (name, next(i for i, (lo, hi) in enumerate(EDGES) if lo <= k <= hi))
                    mine = (here & (mask[b] > 0))[1:]
                    right[key] += not wrong[b][mine].any().item()
                    total[key] += 1
                    passes[key] += item[:, b][:, mine].sum().item()
                    said_ok[key] += word[:, b][:, mine].sum().item()
                    pointed[key] += aim[:, b][:, mine].sum().item()
                    aim_ok[key] += hit[:, b][:, mine].sum().item()
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {n} conversations of {', '.join(only)} alone; by the turns before it: answers right (turns) | passes of thought said as the data has them, places pointed at as the data has them")
        for name in only:
            cells = []
            for i, (lo, hi) in enumerate(EDGES):
                k = (name, i)
                if total[k]:
                    extra = f" | {100 * said_ok[k] / max(1, passes[k]):.0f}, {100 * aim_ok[k] / max(1, pointed[k]):.0f}"
                    cells.append(f"{lo if lo == hi else f'{lo}-{hi}' if hi < 999 else f'{lo}+'} before: {100 * right[k] / total[k]:.0f}% ({total[k]}){extra}")
            print(f"  {name:8s}" + "   ".join(cells))


if __name__ == "__main__":
    main()
