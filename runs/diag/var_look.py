"""What a model does on var_if by what the question is like: the kind, how far the variable's number is from the one in
the question, which side the variable stands on, the sign, the variables on the way. The model drives (its own thoughts).
Run from a frozen code folder: PYTHONPATH=. python var_look.py CKPT"""
import random, re, sys
from collections import Counter
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import TASKS
GEN = {name: gen for name, gen, _ in TASKS}
model = load(sys.argv[1], "cpu")
R = model.c.max_loops
scripts, rows = [], []
for i in range(40):
    s, row = Script(random.Random(f"varlook-{i}"), model.c.chunk, model.tok), []
    while True:
        s.w.trace, s.w.spots = {}, {}
        prompt, policy = GEN["var_if"](s.w)[:2]
        if s.n + len(model.tok.enc(prompt)) + 12 > 1024:
            break
        s.turn("var_if", prompt, policy)
        row.append((prompt, s.turns[-1].answer))
    scripts.append(s.conv()); rows.append(row)
data = as_tensor(scripts, 1024, model.c.chunk)[0]
by = Counter()
with torch.no_grad():
    for s0 in range(0, len(data), 8):
        idx, mask, _, turn = data[s0:s0 + 8, :4].long().unbind(1)
        told = mask[:, 1:] > 0
        gated, _, ran, table, *_ = model(idx, thr=0.5, deep=True)
        pred = F.linear(gated[-1][:, :-1], table).argmax(-1)
        for b in range(len(idx)):
            for j, (prompt, answer) in enumerate(rows[s0 + b], 1):
                mine = told[b] & (turn[b, 1:] == j)
                ok = bool((pred[b][mine] == idx[b, 1:][mine]).all())
                out = model.tok.dec(pred[b][mine].tolist()).replace("<eot>", "").strip()
                *stmts, q = prompt.split(". ")
                ref = dict(st.split("=") for st in stmts)
                m = (re.fullmatch(r"if (\S+) ([<>]) (\S+) say (\S+) else say (\S+)", q) or re.fullmatch(r"is (\S+) ([<>]) (\S+)\?", q)
                     or re.fullmatch(r"say (\S+) if (\S+) ([<>]) (\S+) else (\S+)", q))
                g = m.groups()
                a, op, c, x, y = (*g[1:4], g[0], g[4]) if q.startswith("say ") else g if q.startswith("if ") else (*g, "yes", "no")
                var, n = (c, int(a)) if a.isdigit() else (a, int(c))
                at, hops = var, 0
                while not ref[at].isdigit():
                    at, hops = ref[at], hops + 1
                v = int(ref[at]); d = abs(v - n)
                holds = (v < n) == ((op == "<") == (not a.isdigit()))
                keys = [("all", ""), ("kind", "the comparison alone" if q.startswith("is ") else "a word"), ("the comparison", "holds" if holds else "does not hold"),
                        ("the numbers differ by", "1-4" if d < 5 else "5-9" if d < 10 else "10-29" if d < 30 else "30+"),
                        ("the variable stands", "on the right" if a.isdigit() else "on the left"), ("sign", op), ("variables on the way", str(min(hops, 4)) + ("+" if hops >= 4 else ""))]
                said = "right" if ok else "the other of the two" if out in (x, y) else "something else"
                for k in keys:
                    by[k, "ok"] += ok; by[k, "n"] += 1
                by[("all", ""), said] += 1
n = by[("all", ""), "n"]
print(f"{sys.argv[1]}: {n} var_if turns in conversations of var_if alone, teacher-forced, the model's own thoughts")
for k in sorted({k for k, _ in by}, key=lambda k: (k[0] != "all", k)):
    print(f"  {(k[0] + ': ' + k[1]) if k[1] else 'every question':48s}{by[k, 'ok'] / by[k, 'n']:8.1%}{by[k, 'n']:7d}")
print("  the answer is: " + ", ".join(f"{k} {by[('all', ''), k] / n:.1%}" for k in ("right", "the other of the two", "something else")))
