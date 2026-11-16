"""What each pass says at the answer of an implication-chain question, against the path it should
follow, and how the wrong ones go wrong. argv: checkpoint [conversations] [multi: 0/1]"""
import random, sys
from collections import Counter, defaultdict
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import chain, say

model = load(sys.argv[1], "cpu")
n_conv = int(sys.argv[2]) if len(sys.argv) > 2 else 24
multi = len(sys.argv) > 3 and sys.argv[3] == "1"
tok, R = model.tok, model.c.max_loops
first = lambda s: tok.dec([tok.enc(s)[0]], specials=False)
scripts, meta = [], []
for i in range(n_conv):
    s, row = Script(random.Random(f"thoughts-{i}"), model.c.chunk, tok), []
    while True:
        prompt, answer, label, path = chain(s.w, multi)
        if s.n + len(tok.enc(prompt)) + 5 > 1024:
            break
        s.turn("chain", prompt, say(answer))
        row.append((prompt, answer, label, path))
    scripts.append(s.conv()); meta.append(row)
conv = as_tensor(scripts, 1024, model.c.chunk)[0][:, :4].long()
stats, how, size = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
with torch.no_grad():
    for s in range(0, len(conv), 8):
        idx, mask, _, turn = conv[s:s + 8].unbind(1)
        h, stop, _, table = model(idx, thr=1.0, deep=True)
        for b in range(len(idx)):
            for j, (prompt, answer, label, path) in enumerate(meta[s + b], 1):
                pos = ((mask[b] > 0) & (turn[b] == j)).nonzero()[0, 0].item() - 1  # the <asst> position
                said = [tok.dec([F.linear(h[r, b, pos], table).argmax().item()], specials=False).strip() for r in range(R)]
                stops = [torch.sigmoid(stop[r, b, pos]).item() for r in range(R)]
                want = ([first(p) for p in path] + [answer] * R)[:R]
                parts = prompt.split(". ")
                rules = [x[3:].split(" then ") for x in parts[:-2]]
                a_, b_ = parts[-2][:-8], parts[-1][3:-6]
                key = f"{label[:14]:14s} path {len(path)}"
                at = next((r for r in range(R) if stops[r] > 0.5), R - 1)
                ok = said[at] == answer
                stats[key]["n"] += 1; stats[key]["gated"] += ok; stats[key]["passes"] += at + 1
                for r in range(R):
                    stats[key][r] += said[r] == want[r]
                big = "rules 2-4" if len(rules) <= 4 else "rules 5-8" if len(rules) <= 8 else "rules 9+"
                size[label[:14], big]["n"] += 1; size[label[:14], big]["ok"] += ok
                if not ok:
                    d = next((r for r in range(R) if said[r] != want[r]), None)
                    atoms = {first(x) for rule in rules for x in rule}
                    kind = said[d] if said[d] in ("yes", "no") else "the asked atom" if said[d] == first(b_) else "the stated atom" if said[d] == first(a_) else "another atom of the prompt" if said[d] in atoms else "something else"
                    stage = "first pass off the path" if d is None else f"pass {d + 1}: should say {'the answer' if d >= len(path) else 'thought ' + str(d + 1)}, says {kind}"
                    late = "" if d is None or stops[d] > 0.5 or at != d else ""
                    how[label[:14]][stage] += 1
                    how[label[:14]]["stopped before the path ended" if at < len(path) else "stopped at the right pass" if at == len(path) else "stopped late"] += 0  # placeholder keeps keys ordered
                    stats[key]["stop early"] += at < len(path); stats[key]["stop late"] += at > len(path)
print(f"{sys.argv[1]}  multi={multi}\nshare of passes saying what they should (thought or answer) | right with the gate, passes taken, wrong ones stopping early / late")
for key in sorted(stats):
    c = stats[key]
    print(f"  {key:24s}" + "".join(f"{c[r] / c['n']:7.0%}" for r in range(R)) + f"  | {c['gated'] / c['n']:6.1%} {c['passes'] / c['n']:5.2f}  {c['stop early']:3d} {c['stop late']:3d}  ({c['n']})")
print("right with the gate, by number of rules in the prompt")
for key in sorted(size):
    print(f"  {key[0]:14s} {key[1]:10s} {size[key]['ok'] / size[key]['n']:6.1%}  ({size[key]['n']})")
print("where the wrong ones first leave the expected sequence")
for label in sorted(how):
    tot = sum(how[label].values())
    for stage, n in how[label].most_common(6):
        if n:
            print(f"  {label:14s} {n / tot:5.0%}  {stage}")
