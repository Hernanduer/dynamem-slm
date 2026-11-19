"""What a model says on plain `if` questions: right by pass, by what the question is like, and examples.
Run from a frozen code folder: PYTHONPATH=. python if_look.py CKPT [task]"""
import random, sys
from collections import Counter
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import TASKS
GEN = {name: gen for name, gen, _ in TASKS}
ckpt, task = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "if")
model = load(ckpt, "cpu")
R = model.c.max_loops
scripts, rows = [], []
for i in range(24):
    s, row = Script(random.Random(f"iflook-{i}"), model.c.chunk, model.tok), []
    while True:
        s.w.trace, s.w.spots = {}, {}
        prompt, policy = GEN[task](s.w)[:2]
        if s.n + len(model.tok.enc(prompt)) + 12 > 1024:
            break
        s.turn(task, prompt, policy)
        row.append((prompt, s.turns[-1].answer))
    scripts.append(s.conv()); rows.append(row)
data = as_tensor(scripts, 1024, model.c.chunk)[0]
by, shown, said_as = Counter(), [], Counter()
with torch.no_grad():
    for s0 in range(0, len(data), 8):
        idx, mask, _, turn = data[s0:s0 + 8, :4].long().unbind(1)
        told = mask[:, 1:] > 0
        forced, _, _, table, *_ = model(idx, thr=1.0, deep=True)
        gated, _, ran, *_ = model(idx, thr=0.5, deep=True)
        preds = [F.linear(h[:, :-1], table).argmax(-1) for h in (*forced, gated[-1])]
        spent = ran[:, :, :-1].sum(0)
        for b in range(len(idx)):
            for j, (prompt, answer) in enumerate(rows[s0 + b], 1):
                mine = told[b] & (turn[b, 1:] == j)
                ok = [bool((p[b][mine] == idx[b, 1:][mine]).all()) for p in preds]
                out = model.tok.dec(preds[R][b][mine].tolist()).replace("<eot>", "").strip()
                first = model.tok.dec(preds[0][b][mine].tolist()).replace("<eot>", "").strip()
                keys = [("all", "")]
                if task == "if":
                    w = prompt.split()
                    if w[0] == "if":
                        a, op, c, x, y, word = int(w[1]), w[2], int(w[3]), w[5], w[8], "if a op b say x else say y"
                    else:
                        x, a, op, c, y, word = w[1], int(w[3]), w[4], int(w[5]), w[7], "say x if a op b else y"
                    true = a < c if op == "<" else a > c
                    d = abs(a - c)
                    keys += [("wording", word), ("the comparison is", str(true)), ("sign", op), ("the two numbers differ by", "0" if d == 0 else "1-9" if d < 10 else "10-29" if d < 30 else "30+"),
                             ("digits", f"{len(str(a))} and {len(str(c))}")]
                    kind = "right" if out == answer else "the other word" if out in (x, y) else "yes / no" if out in ("yes", "no") else "a number" if out.isdigit() else "something else"
                    said_as[kind] += 1
                    keys += [("the right word stands", "first" if answer == x else "second")]
                    for v, name in ((first, "pass 1"),):
                        said_as[name + ": " + ("right" if v == answer else "the other word" if v in (x, y) else "something else")] += 1
                for k in keys:
                    for r in range(R):
                        by[k, r] += ok[r]
                    by[k, "gate"] += ok[R]; by[k, "n"] += 1; by[k, "passes"] += spent[b][mine].float().mean().item()
                if len(shown) < 14:
                    shown.append(f"   {prompt!r:58s} -> {answer!r:10s} first pass {first!r:10s} gate {out!r:10s} ({spent[b][mine].float().mean().item():.1f} passes)")
print(f"{ckpt}: {by[('all', ''), 'n']} `{task}` turns in conversations of that task alone, teacher-forced")
print(f"  {'':52s}" + "".join(f"{'pass ' + str(r + 1):>8s}" for r in range(R)) + f"{'gate':>8s}{'passes':>8s}{'turns':>7s}")
for k in sorted({k for k, _ in by}, key=lambda k: (k[0] != "all", k)):
    n = by[k, "n"]
    print(f"  {(k[0] + ': ' + k[1]) if k[1] else 'every question':52s}" + "".join(f"{by[k, r] / n:8.1%}" for r in range(R)) + f"{by[k, 'gate'] / n:8.1%}{by[k, 'passes'] / n:8.2f}{n:7d}")
if said_as:
    n = by[("all", ""), "n"]
    print("  what the answer is: " + ", ".join(f"{k} {v / n:.1%}" for k, v in sorted(said_as.items())))
print("\n".join(shown))
