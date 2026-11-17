"""exists with its second pass always there: at that pass (the data's thoughts and places read back), the pointer's
score at the listed name against its 'nowhere' and against the best other place. CPU. argv: checkpoint [conversations]."""
import random, sys
from collections import defaultdict
import torch, torch.nn.functional as F
from slm.data import as_tensor
from slm.model import load
from slm.tasks import conversation, task_name, unpack
from slm.tok import END, RES
model = load(sys.argv[1], "cpu")
n, tok = int(sys.argv[2]) if len(sys.argv) > 2 else 96, model.tok
convs = [conversation(random.Random(f"test-{i}"), 1024, model.c.chunk, tok) for i in range(n)]
conv, sheets, load_at = as_tensor(convs, 1024, model.c.chunk)
stem = lambda name: name[:-4].rstrip("123")
rows = defaultdict(list)
with torch.no_grad():
    for s in range(0, n, 8):
        part = conv[s:s + 8].long()
        idx, mask, tid, turn = part[:, :4].unbind(1)
        at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))
        h, stop, ran, table, keys = model(idx, thr=1.0, deep=True, thoughts=at, points=aim, sets=model.write_sets(sheets[s:s + 8].long()), load_at=load_at[s:s + 8].long())
        for b in range(len(idx)):
            for j, t in enumerate(convs[s + b].turns, 1):
                if task_name(t.tid) != "exists":
                    continue
                ps = ((turn[b] == j) & (at[b, 0, 0] >= 0)).nonzero()
                if not len(ps) or at[b, 1, 0, int(ps[0])] < 0:
                    continue
                p = int(ps[0])
                asked, res = t.prompt[len("is there a file "):-1], t.toks.index(RES)
                listing = tok.dec(t.toks[res + 1:t.toks.index(END, res)]).split()
                alike = sum(stem(x) == stem(asked) and x != asked for x in listing)
                score, base = model.aims(h[1][b, p][None], keys, torch.tensor([b]), torch.tensor([p]))
                sc, null = score[0, 0], float(model.nulls(h[1][b, p][None])[0, 0])
                gate = model.says(h[1][b, p])
                goal = int(aim[b, 1, 0, p])
                if goal >= 0:
                    g = goal - int(base)
                    other = sc.clone(); other[g] = float("-inf")
                    rows["yes", min(alike, 1)].append((float(sc[g]) - null, float(other.max()) - null, int(sc.argmax()) == g, float(gate[-1])))
                else:
                    rows["no", min(alike, 1)].append((float("nan"), float(sc.max()) - null, False, float(gate[-1])))
print(f"{sys.argv[1]}: the second pass of exists, {n} conversations; scores are minus the pointer's 'nowhere'")
q = lambda v: " / ".join(f"{float(x):6.1f}" for x in torch.tensor(v).quantile(torch.tensor([0.1, 0.5, 0.9])))
for (ans, alike), got in sorted(rows.items()):
    a, o, top, g = zip(*got)
    line = f"  {ans:3s}, {'a look-alike listed' if alike else 'no look-alike listed':20s} n {len(got):3d}  best other place 10/50/90%: {q(o)}"
    if ans == "yes":
        line += f"   the name's place: {q(a)}   it is the best place {sum(top) / len(top):.0%}, and above 'nowhere' {sum(x > 0 for x in a) / len(a):.0%}"
    print(line + f"   gate says it points {sum(x > 0 for x in g) / len(g):.0%}")
