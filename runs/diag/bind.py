"""Is who a sentence is about written at the thing it is about? In "Max likes eggs." a token sees only what
came before it, so a question that starts from "eggs" can reach Max only if the state at "eggs" holds him.
A linear read-out is fitted from the state at the food ("P likes F.") or the thing ("P has a C X.") to the
name, on some conversations, and tested on others. For comparison: the token's own word, and the word
before it. argv: checkpoint [conversations]"""
import random, re, sys
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import t_passage

model = load(sys.argv[1], "cpu")
tok, n_convs = model.tok, int(sys.argv[2]) if len(sys.argv) > 2 else 60
rows, used = [], {}  # (conversation, kind, state after the prelude, final state, name id, own id, id of the word before, state between the loop blocks)
for c in range(n_convs):
    s, turns = Script(random.Random(f"bind-{c}"), model.c.chunk, tok), []
    while True:
        s.w.trace = {}
        prompt, policy = t_passage(s.w)
        answer = policy(None)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn("passage", prompt, policy)
        turns.append(prompt)
    conv = as_tensor([s.conv()], 1024, model.c.chunk)[0][:, :4].long()
    idx, mask, _, turn = conv.unbind(1)
    with torch.no_grad():
        x, cis = model._open(idx)
        pre, mid = x[0], model.loop[0](x + model.passes[0], cis, model.c.chunk)[0]   # into the loop, and between its two blocks on the first pass
        hs, _, ran, table = model(idx, deep=True)
        h, ran = hs[-1, 0], ran[:, 0].sum(0)
    ids = idx[0].tolist()
    for j, prompt in enumerate(turns, 1):
        q = prompt[prompt.rindex(". ") + 2:].lower()
        first = ((mask[0] > 0) & (turn[0] == j)).nonzero()[0, 0].item()   # the first answer token; it is predicted one position earlier
        kind = ("who likes F" if q.startswith("who likes") else "who has the X" if q.startswith("who has") else "what does P like" if q.startswith("what does")
                else "what color is the X" if q.startswith("what color") else "where is the A" if q.startswith("where") else "yes / no")
        named = kind.startswith("who")
        used[kind] = used.get(kind, []) + [(ran[first - 1].item(), ran[first].item() if named else 0)]
        span = (turn[0] == j).nonzero()[:, 0]
        lo, hi = span[0].item(), span[-1].item() + 1
        at = lo
        for sent in prompt[:prompt.rindex(". ") + 1].split(". "):
            m = re.match(r"(\w+) (likes|has an?) (.+?)\.?$", sent)
            if not m or " gave " in sent:
                continue
            name, obj = tok.enc(m.group(1).lower())[0], tok.enc(m.group(3).split()[-1])[0]
            try:
                p = ids.index(name, at, hi)       # the name, then its food or thing, in this turn
                o = ids.index(obj, p, hi)
            except ValueError:
                continue
            at = o
            if o - p == (2 if m.group(2) == "likes" else 4):
                rows.append((c, "likes" if m.group(2) == "likes" else "has", pre[o], h[o], name, obj, ids[o - 1], mid[o], ran[o].item()))
print(f"{len(rows):,} sentences from {n_convs} conversations")

def fit(x, y, train):
    """Test accuracy of a linear read-out of y from x."""
    classes = sorted(set(y.tolist()))
    y = torch.tensor([classes.index(v) for v in y.tolist()])
    mu, sd = x[train].mean(0), x[train].std(0) + 1e-6
    x = (x - mu) / sd
    w = torch.zeros(x.shape[1], len(classes), requires_grad=True)
    b = torch.zeros(len(classes), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x[train] @ w + b, y[train]) + 1e-3 * w.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return ((x[~train] @ w + b).argmax(1) == y[~train]).float().mean().item(), len(classes)

conv_of = torch.tensor([r[0] for r in rows])
train = conv_of < int(0.75 * n_convs)
for kind in ("likes", "has"):
    pick = torch.tensor([r[1] == kind for r in rows])
    print(f"\n'{'P likes F.' if kind == 'likes' else 'P has a C X.'}': {int(pick.sum())} sentences, read from the state at the {'food' if kind == 'likes' else 'thing'}")
    print(f"  passes the {'food' if kind == 'likes' else 'thing'} itself runs: {sum(r[8] for r in rows if r[1] == kind) / int(pick.sum()):.2f}")
    for where, col in (("after the prelude", 2), ("between loop blocks", 7), ("final state", 3)):
        x = torch.stack([r[col] for r in rows])[pick].float()
        for what, lab in (("the name", 4), ("the word before it", 6)):
            y = torch.tensor([r[lab] for r in rows])[pick]
            acc, k = fit(x, y, train[pick])
            shuffled = fit(x, y[torch.randperm(len(y), generator=torch.Generator().manual_seed(0))], train[pick])[0]
            print(f"  {where:18s} -> {what:19s} right {acc:6.1%} of held-out sentences ({k} classes; with shuffled labels {shuffled:.1%})")

print("\npasses run where the answer starts, the gate deciding (and at the name itself, after <cap>):")
for kind, v in sorted(used.items()):
    print(f"  {kind:22s} n {len(v):4d}  {sum(a for a, _ in v) / len(v):.2f}" + (f"   at the name {sum(b for _, b in v) / len(v):.2f}" if kind.startswith("who") else ""))
