"""Is there any yes/no signal on chains? Margin logit(yes)-logit(no) at the answer, by label.
And for variable chains: what does the model say when it is wrong?"""
import sys, random
from collections import Counter, defaultdict
import torch, torch.nn.functional as F
from hops import build
from slm.model import load
from slm.tasks import chain, deref

model = load(sys.argv[1], "cuda")
tok = model.tok
YES, NO = tok.enc("yes")[-1], tok.enc("no")[-1]
print("yes/no ids", tok.enc("yes"), tok.enc("no"))

@torch.no_grad()
def run(make, n=48, length=1024):
    data, labels = build(make, n, length, model)
    conv = data[0]
    out = []
    for s in range(0, len(conv), 16):
        idx, mask, _, turn = conv[s:s + 16].cuda().long().unbind(1)
        h, _, _, table = model(idx, thr=1.0, deep=True)
        logits = [F.linear(x[:, :-1], table) for x in h]
        told = mask[:, 1:] > 0
        for b in range(len(idx)):
            for j, label in enumerate(labels[s + b], 1):
                pos = (told[b] & (turn[b, 1:] == j)).nonzero().flatten()
                out.append((label, idx[b], pos, [l[b] for l in logits]))
    return out

rows = run(chain)
by = defaultdict(list)
for label, idx, pos, logits in rows:
    p = pos[0]
    by[label].append([(l[p, YES] - l[p, NO]).item() for l in logits])
print("chains: mean margin yes-no at the answer, after each pass (n)")
allm = []
for label in sorted(by):
    m = torch.tensor(by[label])
    print(f"  {label:22s}" + "".join(f"{v:8.2f}" for v in m.mean(0)) + f"   sd {m[:, -1].std():.2f}  ({len(m)})")
    allm += [(label.startswith("yes"), v[-1]) for v in by[label]]
pos_ = torch.tensor([v for y, v in allm if y]); neg_ = torch.tensor([v for y, v in allm if not y])
auc = (pos_[:, None] > neg_[None]).float().mean().item()
print(f"  AUC of the margin, yes against no: {auc:.3f}")
for name in ("no, asked backwards", "no, not linked"):
    neg = torch.tensor([v[-1] for v in by[name]])
    print(f"  AUC yes against '{name}': {(pos_[:, None] > neg[None]).float().mean().item():.3f}")

rows = run(deref)
kinds = defaultdict(Counter)
shown = 0
for label, idx, pos, logits in rows:
    pred = logits[-1][pos].argmax(-1)
    want = idx[1:][pos]
    if (pred == want).all():
        kinds[label]["right"] += 1
        continue
    # find the prompt text of this turn
    start = pos[0].item()
    while idx[start] != 258 and start > 0:  # <user>
        start -= 1
    prompt = tok.dec(idx[start + 1:pos[0] + 1].tolist(), specials=False)
    got = tok.dec(pred.tolist()[:-1], specials=False)
    right = tok.dec(want.tolist()[:-1], specials=False)
    lits = [s.split("=")[1] for s in prompt.rstrip("?").split(". ")[:-1] if s.split("=")[1].isdigit()]
    kinds[label]["wrong: another number in the prompt" if got in lits else "wrong: not in the prompt"] += 1
    if shown < 12:
        shown += 1
        print(f"  [{label}] {prompt!r} want {right!r} got {got!r}")
print("variable chains: what the answers are")
for label in sorted(kinds):
    n = sum(kinds[label].values())
    print(f"  {label:10s}" + "  ".join(f"{k} {v / n:.0%}" for k, v in sorted(kinds[label].items())) + f"  ({n})")
