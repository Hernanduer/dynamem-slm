"""Does a model think what a tool turn's chain of thought asks? For `exists` and `cond` turns: is every thought
said at its pass (passes forced), is the token after the chain right, and how that goes with the turn being
right when the gate decides. Needs a generator whose tool turns carry thoughts (push 19).
argv: checkpoint [conversations]"""
import sys
from collections import Counter
import torch, torch.nn.functional as F
from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import task_name

model = load(sys.argv[1], "cpu")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 96
convs = fixed_convs(n, 1024, model.c.chunk, "test", model.tok)
data = as_tensor(convs, 1024, model.c.chunk)[0].long()
st, tok, shown = Counter(), model.tok, Counter()
with torch.no_grad():
    for s in range(0, len(data), 8):
        idx, mask, _, turn = data[s:s + 8, :4].unbind(1)
        thoughts = data[s:s + 8, 4:]
        forced, _, _, table = model(idx, thr=1.0, deep=True)
        said = torch.stack([F.linear(h[:, :-1], table).argmax(-1) for h in forced])  # (pass, batch, position - 1)
        gated = model(idx)[0][:, :-1].argmax(-1)
        wrong = (gated != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            bad = set(turn[b, 1:][wrong[b]].tolist())
            for j, t in enumerate(convs[s + b].turns, 1):
                name = task_name(t.tid)
                if name not in ("exists", "cond") or not t.trace:
                    continue
                (at, chain), = t.trace.items()
                pos = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0, 0]) + at
                assert tuple(thoughts[b, :len(chain), pos].tolist()) == tuple(chain)
                thought_ok = all(int(said[r, b, pos - 1]) == chain[r] for r in range(len(chain)))
                after_ok = int(said[len(chain), b, pos - 1]) == int(idx[b, pos])
                key = f"{name}, {len(chain)} thought{'s' if len(chain) > 1 else ''}"
                for k in (name, key):
                    st[k, "n"] += 1
                    st[k, "thoughts right"] += thought_ok
                    st[k, "token after them right"] += after_ok
                    st[k, "that token right, given the thoughts are"] += after_ok and thought_ok
                    st[k, "turn right with the gate"] += j not in bad
                if not thought_ok and shown[name] < 4:
                    shown[name] += 1
                    print(f"  [{name}] {t.prompt!r} want {t.answer!r} | files {sorted(t.fs_before)} | thoughts wanted {[tok.dec([x]) for x in chain]} said {[tok.dec([int(said[r, b, pos - 1])]) for r in range(len(chain))]}"[:330])
for k in sorted({k for k, _ in st}):
    n = st[k, "n"]
    print(f"{k:22s} n {n:4d}  thoughts right {st[k, 'thoughts right'] / n:6.1%}  token after them right {st[k, 'token after them right'] / n:6.1%}"
          f"  (given right thoughts {st[k, 'that token right, given the thoughts are'] / max(st[k, 'thoughts right'], 1):6.1%})  turn right with the gate {st[k, 'turn right with the gate'] / n:6.1%}")
