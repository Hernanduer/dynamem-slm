"""Same data and same loss from two code folders? Run once in each (PYTHONPATH=.), then compare the two outputs.
argv: output file, 'old' (the frozen candidate: its options given) or 'new' (the tree: no options)."""
import inspect, random, sys
import torch
import torch.nn.functional as F
import slm.tasks as T
from slm.data import Batches, as_tensor, chunks_used, fixed_convs, pointed
from slm.model import load
from slm.tasks import OVERLAY_ONLY, conversation, pack, task_name, unpack
from slm.tok import PAD, Vocab

R = "/home/lucas/agents/slm"
tok = Vocab(open(f"{R}/runs/diag/code-next2/slm/words.txt").read().split())
out = {}
# 1. conversations: 150 seeds, packed as training packs them; the task of each turn by name
rows = []
for seed in range(150):
    conv = conversation(random.Random(f"equiv-{seed}"), 1024, 128, tok)
    p = pack(conv, 1024)
    rows.append((torch.as_tensor(p)[[0, 1, 3] + list(range(4, len(p)))].clone(), [task_name(t.tid) for t in conv.turns]))
out["convs"] = rows
# 2. the training stream with the standing boosts: the first two batches
boost = {"chain_multi": 12, "deref_multi": 9, "chain_and": 24, "gives": 6, "with": 6} if sys.argv[2] == "old" else T.BOOST
it = iter(Batches(0, 24576, [512, 1024, 2048, 4096], 128, tok, None, 0.0, boost))
out["stream"] = [tuple(t.clone() if i else t[:, [0, 1, 3] + list(range(4, t.shape[1]))].clone() for i, t in enumerate(next(it))) for _ in range(2)]
# 3. the loss of the candidate's weights on one batch, as train.py calls it
model = load(f"{R}/runs/exp-fresh-all-g0/model.pt", "cpu").train()
conv, sheets, load_at = as_tensor(fixed_convs(6, 512, 128, "equiv", model.tok), 512, 128)
used, rowsp = chunks_used(sheets, 128), pointed(conv)
thoughts, points = (t.long() for t in unpack(conv))
idx, mask, tid = conv[:, 0].long(), conv[:, 1].float(), conv[:, 2]
names = [task_name(int(k)) for k in OVERLAY_ONLY]
hard = torch.where(torch.isin(tid, torch.tensor(OVERLAY_ONLY)), 4.0, 1.0)
weight = (mask * hard + 0.1 * (1 - mask)) * (idx != PAD)
think = F.pad(mask[:, 1:], (0, 1)) > 0
extra = {"chain_weight": 1.0} if "chain_weight" in inspect.signature(model.loss).parameters else {}
assert bool(extra) == (sys.argv[2] == "old")
for p_seq in (1.0, 0.5, 0.0):
    torch.manual_seed(3)
    with torch.no_grad():
        loss, stats = model.loss(idx, weight, think, sheets.long(), load_at.long(), p_seq, 0.25, thoughts=thoughts, slot_weight=8.0, sheets_used=used,
                                 points=points, point_rows=rowsp, point_weight=8.0, regret=4.0, **extra)
    out[f"loss {p_seq}"] = (loss.double().item(), {k: v.double().item() for k, v in stats.items()})
out["overlay only"], out["weights"], out["cfg"] = names, model.n_params(), {k: v for k, v in vars(model.c).items()}
torch.save(out, sys.argv[1])
print(sys.argv[2], "convs", len(rows), "loss", [out[f"loss {p}"][0] for p in (1.0, 0.5, 0.0)], out["loss 0.0"][1], "weights", out["weights"])
