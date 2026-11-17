"""At which pass is the answer of a direct question of `before` there? Every pass run; the answer read at each."""
import random, sys
from collections import Counter
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import before, say
model = load(sys.argv[1], "cpu")
tok, scripts, asked = model.tok, [], []
for i in range(24):
    s, row = Script(random.Random(f"before-{i}"), model.c.chunk, tok), []
    while True:
        form = ("gives", "with")[len(row) % 2]
        prompt, answer, kind = before(s.w, form)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn(form, prompt, say(answer))
        row.append(f"what {'gives' if form == 'gives' else 'goes with'} it? {kind}")
    scripts.append(s.conv()); asked.append(row)
conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
right, count, used = Counter(), Counter(), Counter()
with torch.no_grad():
    for s in range(0, len(conv), 6):
        part = conv[s:s + 6].long()
        idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
        h, stop, ran, table, *_ = model(idx, thr=1.0, deep=True)
        _, info = model(idx)
        hg, _, rang, *_ = model(idx, deep=True)
        for b in range(len(part)):
            for j, kind in enumerate(asked[s + b], 1):
                p = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1
                count[kind] += 1
                used[kind] += int(rang[:, b, p].sum())
                for r in range(len(h)):
                    right[kind, r] += int(F.linear(model.slot(h[r][b, p], 0), table).argmax() == idx[b, p + 1])
print(f"{sys.argv[1]}: the answer read at each pass (every pass run), and the passes the gate runs")
print(f"  {'':58s}{'n':>5s}" + "".join(f"{'pass ' + str(r + 1):>9s}" for r in range(8)) + f"{'gate runs':>11s}")
for kind in sorted(count):
    print(f"  {kind:58s}{count[kind]:5d}" + "".join(f"{right[kind, r] / count[kind]:9.1%}" for r in range(8)) + f"{used[kind] / count[kind]:11.2f}")
