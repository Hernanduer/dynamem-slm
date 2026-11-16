"""The turns of some tasks a model gets wrong: the prompt, the answer wanted and what was said instead
(teacher-forced, the gate deciding; every answer token is read with the right ones before it).
argv: checkpoint, conversations, task names..."""
import sys
from collections import Counter
import torch
from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import task_name

model = load(sys.argv[1], "cpu")
n, want = int(sys.argv[2]), set(sys.argv[3:])
convs = fixed_convs(n, 1024, model.c.chunk, "test", model.tok)
data = as_tensor(convs, 1024, model.c.chunk)[0][:, :4].long()
st, tok = Counter(), model.tok
with torch.no_grad():
    for s in range(0, len(data), 8):
        idx, mask, _, turn = data[s:s + 8].unbind(1)
        said = model(idx)[0][:, :-1].argmax(-1)
        wrong = (said != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            for j, t in enumerate(convs[s + b].turns, 1):
                name = task_name(t.tid)
                if name.split("/")[0] not in want:
                    continue
                at = ((mask[b, 1:] > 0) & (turn[b, 1:] == j)).nonzero()[:, 0]
                st[name, "n"] += 1
                if wrong[b, at].any():
                    st[name, "wrong"] += 1
                    got = "".join(tok.dec([x]) for x in said[b, at].tolist()).strip()
                    files = " | files: " + "; ".join(f"{k}={v!r}" for k, v in t.fs_before.items()) if getattr(t, "fs_before", None) else ""
                    print(f"[{name}] {t.prompt!r} want {t.answer!r} got {got!r}{files}"[:400])
for name in sorted({k for k, _ in st}):
    print(f"{name:20s} n {st[name, 'n']:4d}  wrong {st[name, 'wrong']:3d}")
