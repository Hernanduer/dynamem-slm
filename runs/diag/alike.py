"""How much of a model's error is "went on from a look-alike"? For every wrong turn: which answer token is the
first wrong one, and does what was said there follow the same token somewhere earlier in the conversation
(the model said "5" and went on as another value that starts with 5 does; "in the" and went on as another
place does)? Teacher-forced, the gate deciding. argv: checkpoint [conversations] [task to print examples of]"""
import sys
from collections import Counter
import torch
from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import task_name

model = load(sys.argv[1], "cpu")
n, show = int(sys.argv[2]) if len(sys.argv) > 2 else 96, sys.argv[3] if len(sys.argv) > 3 else None
convs = fixed_convs(n, 1024, model.c.chunk, "test", model.tok)
data = as_tensor(convs, 1024, model.c.chunk)[0][:, :4].long()
st, tok, shown = Counter(), model.tok, 0
with torch.no_grad():
    for s in range(0, len(data), 8):
        idx, mask, _, turn = data[s:s + 8].unbind(1)
        said = model(idx)[0][:, :-1].argmax(-1)
        wrong = (said != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            row = idx[b].tolist()
            for j, t in enumerate(convs[s + b].turns, 1):
                name = task_name(t.tid).split("/")[0]
                at = ((mask[b, 1:] > 0) & (turn[b, 1:] == j)).nonzero()[:, 0]  # at[i] + 1 is where answer token i stands
                st[name, "turns"] += 1
                bad = wrong[b, at].nonzero()[:, 0]
                if not len(bad):
                    continue
                i = int(bad[0])
                p = int(at[i]) + 1                       # the position of the first wrong answer token
                pair = (row[p - 1], int(said[b, p - 1]))  # the token before it, and what was said after that
                seen = any((row[k], row[k + 1]) == pair for k in range(p - 2))
                kind = "first answer token" if i == 0 else "a later token, as after the same token earlier" if seen else "a later token, otherwise"
                st[name, "wrong"] += 1
                st[name, kind] += 1
                if show == name and i > 0 and shown < 12:
                    shown += 1
                    got = "".join(tok.dec([x]) for x in said[b, at].tolist()).strip()
                    print(f"[{name}, {kind}] {t.prompt!r} want {t.answer!r} got {got!r}"[:330])
kinds = ("first answer token", "a later token, as after the same token earlier", "a later token, otherwise")
print(f"{'task':14s} {'turns':>6s} {'wrong':>6s}   " + "   ".join(kinds))
tot = Counter()
for name in sorted({k for k, _ in st}, key=lambda x: -st[x, "wrong"]):
    if st[name, "wrong"]:
        print(f"{name:14s} {st[name, 'turns']:6d} {st[name, 'wrong']:6d}   " + "   ".join(f"{st[name, k]:{len(k)}d}" for k in kinds))
    for k in ("turns", "wrong") + kinds:
        tot[k] += st[name, k]
print(f"{'all':14s} {tot['turns']:6d} {tot['wrong']:6d}   " + "   ".join(f"{tot[k]:{len(k)}d}" for k in kinds))
