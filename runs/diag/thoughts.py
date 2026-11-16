"""What each pass says at the answer of a chain question, against the path it should follow."""
import random, sys
from collections import Counter, defaultdict
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import chain, say

model = load(sys.argv[1], "cpu")
tok, R = model.tok, model.c.max_loops
scripts, meta = [], []
for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 32):
    s, row = Script(random.Random(f"thoughts-{i}"), model.c.chunk, tok), []
    while True:
        prompt, answer, label = chain(s.w)
        if s.n + len(tok.enc(prompt)) + 5 > 1024:
            break
        s.turn("chain", prompt, say(answer))
        row.append((prompt, answer, label, list(s.w.path)))
    scripts.append(s.conv()); meta.append(row)
conv = as_tensor(scripts, 1024, model.c.chunk)[0][:, :4].long()
stats, shown = defaultdict(Counter), Counter()
with torch.no_grad():
    for s in range(0, len(conv), 8):
        idx, mask, _, turn = conv[s:s + 8].unbind(1)
        h, stop, _, table = model(idx, thr=1.0, deep=True)
        for b in range(len(idx)):
            for j, (prompt, answer, label, path) in enumerate(meta[s + b], 1):
                pos = ((mask[b] > 0) & (turn[b] == j)).nonzero()[0, 0].item() - 1  # the <asst> position
                said = [tok.dec([F.linear(h[r, b, pos], table).argmax().item()], specials=False) for r in range(R)]
                stops = [round(torch.sigmoid(stop[r, b, pos]).item(), 2) for r in range(R)]
                want = (path + [answer] * R)[:R]
                key = f"{label[:3]} path {len(path)}"
                stats[key]["n"] += 1
                for r in range(R):
                    stats[key][r] += said[r] == want[r]
                first_stop = next((r for r in range(R) if stops[r] > 0.5), R - 1)
                stats[key]["gated"] += said[first_stop] == answer
                # would the two-ends shortcut say yes?
                rules = [x.split(" then ") for x in prompt.split(". ")[:-2]]
                ante, cons = {a[3:] for a, _ in rules}, {c for _, c in rules}
                a_, b_ = prompt.split(". ")[-2].split(" is ")[0], prompt.split(". is ")[-1].split(" true")[0]
                if label.startswith("no, not"):
                    k2 = "not linked, ends look like yes" if (a_ in ante and b_ in cons) else "not linked, ends say no"
                    stats[k2]["n"] += 1; stats[k2]["gated"] += said[first_stop] == answer
                    for r in range(R): stats[k2][r] += said[r] == want[r]
                if said[first_stop] != answer and shown[label[:6]] < 4:
                    shown[label[:6]] += 1
                    print(f"[{label}] {prompt}\n    should say {want} then stop; said {said}, stop prob {stops}")
print("\nshare of passes saying what they should (thought or answer), and right answers with the gate")
for key in sorted(stats):
    c = stats[key]
    print(f"  {key:32s}" + "".join(f"{c[r] / c['n']:8.1%}" for r in range(R)) + f"   | {c['gated'] / c['n']:6.1%}  ({c['n']})")
