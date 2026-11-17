"""Which pass of a sum's chain of thought goes wrong? Sums and differences alone (`slm.tasks.columns`),
every pass scored on its own with the data's thoughts and places read back before it, as in training:
the two tokens the pass says (a digit and a carry) and the place it points at. By what the pass has
just read, and for differences by the sign of the result:

    the carry a sum starts with      nothing read yet
    a column, both digits there      the two numbers each have a digit in it
    a column, one digit there        one number is shorter
    the 1 carried out                a sum that grows a digit
    a digit said again               stepping back down past columns that came to nothing
    the digit written                the pass after the chain: the answer's token

One sum a conversation: in a conversation of sums alone the digits of the sums before fill the window
a pass points into, which no training conversation looks like (the place then scores 40-60% for a
model whose places are 93% right on mixed conversations).

Run from the folder of the code the model was trained with (the layout of the chain is the data's).
argv: checkpoint [sums, default 400]"""
import random
import sys
from collections import Counter

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import SPAN, load
from slm.tasks import t_add, t_sub, unpack

dev = "cpu"
model = load(sys.argv[1], dev)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
tok, scripts, asked = model.tok, [], []
for i in range(n):
    s, row = Script(random.Random(f"sums-{i}"), model.c.chunk, tok), []
    for _ in range(1):
        name, task = s.w.r.choice((("add", t_add), ("sub", t_sub)))
        s.w.trace, s.w.spots = {}, {}
        prompt, policy = task(s.w)
        answer = policy(None)
        s.turn(name, prompt, policy)
        s.turns[-1].trace = dict(s.w.trace)
        s.turns[-1].spots = {at: tuple((i + 1, j + 1) for i, j in spots) for at, spots in s.w.spots.items()}  # the prompt starts after <user>
        a, b = (int(x) for x in prompt.replace("?", " ").split() if x.isdigit())
        row.append((name, a, b, answer, dict(s.w.trace)))
    scripts.append(s.conv())
    asked.append(row)
conv, sheets, load_at = as_tensor(scripts, model.c.chunk, model.c.chunk)
word = lambda t: tok.dec([int(t)]).strip()
st = Counter()
with torch.no_grad():
    for s in range(0, len(conv), 50):
        part = conv[s:s + 50].long()
        idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
        at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))
        h, _, _, table, keys = model(idx, thr=1.0, deep=True, thoughts=at, points=aim)
        for b in range(len(part)):
            for j, (name, x, y, answer, trace) in enumerate(asked[s + b], 1):
                first = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1  # the position that says the answer's first token
                cols = max(len(str(x)), len(str(y)))
                sign = name if name == "add" else "sub, result below 0" if x < y else "sub, result 0 or more"
                for k, chain in trace.items():
                    p = first + k
                    for r in range(len(chain) + 1):
                        if r == len(chain):
                            kind, gold = "the digit written", [int(idx[b, p + 1])]
                        else:
                            col = r - 1
                            kind = ("the carry a sum starts with" if r == 0 else
                                    "a column, both digits there" if r <= cols and min(len(str(x)), len(str(y))) > col else
                                    "a column, one digit there" if r <= cols else
                                    "the 1 carried out" if name == "add" and r == cols + 1 and word(chain[r][0]) == "1" and word(chain[r - 1][1]) == "1" else "a digit said again")
                            gold = [int(t) for t in at[b, r, :, p] if t >= 0]
                        out = [int(F.linear(model.slot(h[r][b, p], q), table).argmax()) for q in range(len(gold))]
                        for key in ((kind, sign), (kind, "all")):
                            st[key, "passes"] += 1
                            st[key, "whole"] += out == gold
                            st[key, "digit"] += out[0] == gold[0]
                            st[key, "carry"] += len(gold) > 1 and out[1] == gold[1]
                        if r < len(chain) and aim[b, r, 0, p] >= 0:
                            score, base = model.aims(h[r][b, p][None], keys, torch.tensor([b]), torch.tensor([p]))
                            i = int(score[0, 0].argmax())
                            w = torch.arange(score.shape[-1])
                            k2 = int(score[0, 1].masked_fill((w < i) | (w >= i + SPAN), float("-inf")).argmax())
                            for key in ((kind, sign), (kind, "all")):
                                st[key, "pointed"] += 1
                                st[key, "place"] += [int(base) + i, int(base) + k2] == [int(t) for t in aim[b, r, :, p]]
print(f"{sys.argv[1]}: {n} sums and differences, one a conversation, every pass alone")
print(f"  {'what the pass has just read':34s}{'':24s}{'passes':>8s}{'both':>8s}{'digit':>8s}{'carry':>8s}{'place':>8s}")
for kind in ("the carry a sum starts with", "a column, both digits there", "a column, one digit there", "the 1 carried out", "a digit said again", "the digit written"):
    for sign in ("all", "add", "sub, result 0 or more", "sub, result below 0"):
        key = (kind, sign)
        c = st[key, "passes"]
        if c:
            q = st[key, "pointed"]
            print(f"  {kind if sign == 'all' else '':34s}{sign:24s}{c:8d}{st[key, 'whole'] / c:8.1%}{st[key, 'digit'] / c:8.1%}"
                  + (f"{st[key, 'carry'] / c:8.1%}" if kind not in ("the digit written", "the carry a sum starts with") else f"{'-':>8s}") + (f"{st[key, 'place'] / q:8.1%}" if q else f"{'-':>8s}"))
