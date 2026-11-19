"""Does a model say its chains of thought itself, with its gates deciding, as at inference?
For every chain of thought the data has on the fixed test conversations, by task: is every item
said right in its pass (every slot's token, and nothing in the slots the item leaves empty), what
share of the items are, and for what share of them the gate opened at all; and, for a model that
points, at what share of the steps the data points at it points at the same first and last token.
Then the thoughts said where the data has none. Needs a model that reads its thoughts back
(Config.feed).
argv: checkpoint [conversations]"""
import sys
from collections import Counter

import torch

from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import SLOTS, task_name, unpack

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load(sys.argv[1], dev)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 96
assert model.c.feed and model.c.slots == SLOTS
conv, sheets, load_at = as_tensor(fixed_convs(n, 1024, model.c.chunk, "test", model.tok), 1024, model.c.chunk)
st, extra, tokens = Counter(), Counter(), 0
with torch.no_grad():
    for s in range(0, len(conv), 16):
        part = conv[s:s + 16].to(dev).long()
        idx, mask, tid = part[:, 0], part[:, 1], part[:, 2]
        gold, spot = (t[..., 1:].permute(1, 0, 3, 2) for t in unpack(part))  # (pass, batch, position, slot or end), at the position that says it
        said, aimed = [], []
        model(idx, sets=model.write_sets(sheets[s:s + 16].to(dev).long()), load_at=load_at[s:s + 16].to(dev).long(), said=said, aimed=aimed)
        said = torch.stack(said)[:, :, :-1]
        # a model with a cap above its max_loops says as many passes of thoughts as its tokens ran, the data as many as its longest chain has
        deep = max(len(said), len(gold))
        even = lambda t: torch.cat((t, t.new_full((deep - len(t), *t.shape[1:]), -1)))
        said, gold, spot = even(said), even(gold), even(spot)
        placed = spot[..., 0] >= 0                                 # the steps the data points at
        there = (even(torch.stack(aimed)[:, :, :-1]) == spot).all(-1) & placed if aimed else torch.zeros_like(placed)
        item = gold[..., 0] >= 0                                   # (pass, batch, position)
        right = (said == gold).all(-1) & item
        opened = (said[..., 0] >= 0) & item
        for b, p in (gold[0, :, :, 0] >= 0).nonzero().tolist():    # every chain: the position before its token
            name, k = task_name(int(tid[b, p + 1])), int(item[:, b, p].sum())
            for key in (name, "all"):
                st[key, "chains"] += 1
                st[key, "whole"] += int(right[:, b, p].sum()) == k
                st[key, "items"] += k
                st[key, "items right"] += int(right[:, b, p].sum())
                st[key, "opened"] += int(opened[:, b, p].sum())
                st[key, "first wrong at 1"] += not right[0, b, p]
                st[key, "placed"] += int(placed[:, b, p].sum())
                st[key, "there"] += int(there[:, b, p].sum())
        stray = (said[..., 0] >= 0) & ~item                        # a thought where the data has none
        chained = (gold[0, :, :, 0] >= 0)[None].expand_as(stray)
        extra["after a chain's end"] += int((stray & chained).sum())
        extra["where there is no chain"] += int((stray & ~chained).sum())
        tokens += int((mask[:, 1:] > 0).sum())
print(f"{'task':14s}{'chains':>8s}{'whole':>8s}{'items':>8s}{'right':>8s}{'gate':>8s}{'1st wrong':>11s}{'pointed':>9s}{'place':>8s}")
for name in sorted({k[0] for k in st} - {"all"}) + ["all"]:
    c, i = st[name, "chains"], st[name, "items"]
    k = st[name, "placed"]
    print(f"{name:14s}{c:8d}{st[name, 'whole'] / c:8.1%}{i:8d}{st[name, 'items right'] / i:8.1%}{st[name, 'opened'] / i:8.1%}{st[name, 'first wrong at 1'] / c:11.1%}"
          f"{k:9d}" + (f"{st[name, 'there'] / k:8.1%}" if k and model.c.point else f"{'-':>8s}"))
print(f"thoughts said where the data has none, per 1,000 tokens the model produces: "
      + ", ".join(f"{k} {v / tokens * 1000:.2f}" for k, v in extra.items()) + f"  ({tokens} tokens)")
