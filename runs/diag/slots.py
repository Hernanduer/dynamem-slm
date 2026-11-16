"""How well is each slot of a thought said when the passes before it read back the data's own
items (as in training)? Per slot, over every item of every chain on the fixed test conversations:
tokens, share the slot scores highest, and mean loss in nats. Every pass is run (the gate does not
decide). A model that points reads back the data's places too.
argv: checkpoint [conversations]"""
import sys

import torch
import torch.nn.functional as F

from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import SLOTS, unpack

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load(sys.argv[1], dev)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 96
conv, sheets, load_at = as_tensor(fixed_convs(n, 1024, model.c.chunk, "test", model.tok), 1024, model.c.chunk)
right, loss, count = torch.zeros(SLOTS), torch.zeros(SLOTS), torch.zeros(SLOTS)
with torch.no_grad():
    for s in range(0, len(conv), 16):
        part = conv[s:s + 16].to(dev).long()
        idx = part[:, 0]
        at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))  # at the position that says it
        h, _, _, table, *_ = model(idx, thr=1.0, deep=True, sets=model.write_sets(sheets[s:s + 16].to(dev).long()),
                                   load_at=load_at[s:s + 16].to(dev).long(), thoughts=at if model.c.feed else None,
                                   points=aim if model.c.point else None)
        for k in range(min(SLOTS, model.c.slots)):
            gold = at[:, :, k].transpose(0, 1)                     # (pass, batch, position)
            m = gold >= 0
            lsm = F.log_softmax(F.linear(model.slot(h[:-1][m], k), table).float(), -1)
            right[k] += (lsm.argmax(-1) == gold[m]).sum().item()
            loss[k] -= lsm.gather(1, gold[m][:, None]).sum().item()
            count[k] += m.sum().item()
for k in range(SLOTS):
    if count[k]:
        print(f"slot {k}: {int(count[k]):5d} tokens, {right[k] / count[k]:6.1%} right, loss {loss[k] / count[k]:.3f}")
