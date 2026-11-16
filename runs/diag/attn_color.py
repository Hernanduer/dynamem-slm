"""Where the answer position looks on "what color is the X?" when the passage says "P has a C X" (the colour stands before the X): for the prelude and each
loop block of the first three passes, the share of each head's attention that lands on the thing asked
about (in the passage), on the right name, on other names, and on the verbs. argv: checkpoint [conversations]"""
import random, re, sys
from collections import defaultdict
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import t_passage

model = load(sys.argv[1], "cpu")
tok, C, n_convs = model.tok, model.c.chunk, int(sys.argv[2]) if len(sys.argv) > 2 else 30
calls, real = [], F.scaled_dot_product_attention

def spy(q, k, v, attn_mask=None, **kw):
    calls.append((q, k, attn_mask))
    return real(q, k, v, attn_mask=attn_mask, **kw)

stages = ["prelude"] + [f"pass {r + 1}, block {b + 1}" for r in range(3) for b in range(2)]
mass, count, right = defaultdict(float), defaultdict(int), defaultdict(int)
for c in range(n_convs):
    s, turns = Script(random.Random(f"attn-{c}"), C, tok), []
    while True:
        s.w.trace = {}
        prompt, policy = t_passage(s.w)
        answer = policy(None)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn("passage", prompt, policy)
        turns.append((prompt, answer))
    conv = as_tensor([s.conv()], 1024, C)[0][:, :4].long()
    idx, mask, _, turn = conv.unbind(1)
    calls.clear()
    F.scaled_dot_product_attention = spy
    with torch.no_grad():
        logits, _ = model(idx)
    F.scaled_dot_product_attention = real
    ids = idx[0].tolist()
    for j, (prompt, answer) in enumerate(turns, 1):
        m = re.search(r"[Ww]hat (color is the) (\w+)\?$", prompt)
        passage = prompt[:prompt.rindex(". ") + 1]
        if not m or not re.search(rf" has an? \w+ {m.group(2)}\.", passage):
            continue
        kind = "what color, after 'has a'"
        if len(re.findall(r" has an? |The \w+ is \w+\.", passage)) < 2:
            continue
        span = (turn[0] == j).nonzero()[:, 0]
        lo, first = span[0].item(), ((mask[0] > 0) & (turn[0] == j)).nonzero()[0, 0].item()
        p = first - 1                                  # predicts the colour
        obj, name = tok.enc(m.group(2))[0], tok.enc(answer)[0]
        names = {tok.enc(w)[0] for w in re.findall(r"has an? (\w+) |is (\w+)\.", passage) for w in w if w}
        verbs = {tok.enc(w)[0] for w in ("likes", "has")}
        q_at = max(t for t in range(lo, p) if ids[t] == obj)               # the thing, in the question
        where = {"the thing, in the passage": [t for t in range(lo, q_at) if ids[t] == obj],
                 "the thing, in the question": [q_at],
                 "the right colour": [t for t in range(lo, q_at) if ids[t] == name],
                 "other colours": [t for t in range(lo, q_at) if ids[t] in names and ids[t] != name],
                 "the verbs": [t for t in range(lo, q_at) if ids[t] in verbs]}
        ok = logits[0, p].argmax().item() == name
        right[kind] += ok
        count[kind] += 1
        for at, label in ((p, "where the colour is said"),):
            chunk, i = at // C, at % C
            for stage, (q, k, am) in zip(stages, calls):
                w = (q[chunk, :, i] @ k[chunk].transpose(-1, -2)[:, :, :].transpose(-1, -2).transpose(-1, -2)) if False else torch.einsum("hd,hjd->hj", q[chunk, :, i], k[chunk]) / q.shape[-1] ** 0.5
                w = w.masked_fill(~am[chunk, 0, i], float("-inf")).softmax(-1)          # (heads, 2C): the chunk before, then this one
                for what, ts in where.items():
                    cols = [t - (chunk - 1) * C for t in ts if t >= (chunk - 1) * C]
                    got = w[:, cols].sum(-1) if cols else torch.zeros(len(w))
                    for head in range(len(w)):
                        mass[kind, label, stage, what, head] += got[head].item()
for kind in sorted(count):
    print(f"\n{kind}, two or more coloured things: {count[kind]} questions, colour right {right[kind] / count[kind]:.0%}")
    for label in ("where the colour is said",):
        print(f"  {label}: the head that looks there most, and the share of its attention")
        for stage in stages:
            line = f"    {stage:16s}"
            for what in ("the thing, in the passage", "the right colour", "other colours", "the thing, in the question", "the verbs"):
                best = max(range(model.c.n_head), key=lambda h: mass[kind, label, stage, what, h])
                line += f" | {what} {mass[kind, label, stage, what, best] / count[kind]:4.0%} (head {best})"
            print(line)
