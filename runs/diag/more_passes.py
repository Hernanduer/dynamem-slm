"""Let a model trained with 4 loop passes run more, untrained: do deeper questions come out right?

argv: checkpoint, passes, then which trained pass embedding each pass uses (e.g. 0 1 2 2 2 2 2 3).
Variable chains asked 0-7 links deep (training asked at most 3), scored after each forced pass
and with the stop gate deciding.
"""
import random, sys
from collections import Counter, defaultdict
from dataclasses import replace
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import SLM, load
from slm.tasks import LETTERS, follow, num, say

old = load(sys.argv[1], "cpu")
N, rows = int(sys.argv[2]), [int(x) for x in sys.argv[3:]]
assert len(rows) == N
model = SLM(replace(old.c, max_loops=N)).eval()
model.tok = tok = old.tok
state = old.state_dict()
state["passes"] = state["passes"][rows]
model.load_state_dict(state)


def deref_at(w, want):
    """slm.tasks.deref, asked about a variable exactly `want` links from its number."""
    r = w.r
    while True:
        names, val, hops, stmts, ref = r.sample(LETTERS, 10), {}, {}, [], {}
        for i, v in enumerate(names):
            if i == 0 or r.random() < 0.3:
                val[v], hops[v] = num(r, 99), 0
                stmts.append(f"{v}={val[v]}")
            else:
                u = names[i - 1] if r.random() < 0.5 else r.choice(names[:i])
                val[v], hops[v], ref[v] = val[u], hops[u] + 1, u
                stmts.append(f"{v}={u}")
        asked = [v for v in names if hops[v] == want]
        if asked:
            q = r.choice(asked)
            return f"{'. '.join(stmts)}. {q}?", val[q], follow(ref, q)


scripts, meta = [], []
for i in range(40):
    s, row, k = Script(random.Random(f"deep-{i}"), model.c.chunk, tok), [], i
    while True:
        prompt, answer, path = deref_at(s.w, k % 8)
        if s.n + len(tok.enc(prompt)) + 6 > 1024:
            break
        s.turn("deref", prompt, say(str(answer)))
        row.append((k % 8, path, str(answer)))
        k += 1
    scripts.append(s.conv()); meta.append(row)
conv = as_tensor(scripts, 1024, model.c.chunk)[0][:, :4].long()
out, shown = defaultdict(Counter), Counter()
with torch.no_grad():
    for s in range(0, len(conv), 8):
        idx, mask, _, turn = conv[s:s + 8].unbind(1)
        h, stop, _, table = model(idx, thr=1.0, deep=True)
        gated, _, ran, _ = model(idx, thr=0.5, deep=True)
        told = mask[:, 1:] > 0
        wrong = [(F.linear(x[:, :-1], table).argmax(-1) != idx[:, 1:]) & told for x in (*h, gated[-1])]
        for b in range(len(idx)):
            for j, (hops, path, answer) in enumerate(meta[s + b], 1):
                mine = told[b] & (turn[b, 1:] == j)
                first = mine.nonzero()[0, 0].item()  # the <asst> position
                c = out[hops]
                c["n"] += 1
                for r in range(N + 1):
                    c[r] += not (wrong[r][b] & mine).any().item()
                c["passes"] += ran[:, b, first].sum().item()
                said = [tok.dec([F.linear(h[r, b, first], table).argmax().item()], specials=False) for r in range(N)]
                want = (path + [answer[0]] * N)[:N]
                c["thoughts"] += said[:len(path)] == path[:N]
                if shown[hops] < 1 and hops >= 4:
                    shown[hops] += 1
                    print(f"  e.g. {hops} links: should think {path} then say {answer}; passes said {said}")
print(f"pass embeddings used: {rows}")
print("links   " + "".join(f"{r + 1:>7d}" for r in range(N)) + "   |   gate  passes  thoughts right   turns")
for hops in sorted(out):
    c = out[hops]
    print(f"{hops:5d}   " + "".join(f"{c[r] / c['n']:7.0%}" for r in range(N)) + f"   | {c[N] / c['n']:6.0%} {c['passes'] / c['n']:7.2f} {c['thoughts'] / c['n']:15.0%} {c['n']:7d}")
