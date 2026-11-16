"""How file-existence and has-word questions go wrong. Uses the generator the checkpoint was
trained with (pass the tasks module path to import as slm.tasks via PYTHONPATH). argv: checkpoint [n]"""
import re, sys
from collections import Counter
import torch
from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import task_name
model = load(sys.argv[1], "cpu")
tok = model.tok
convs = fixed_convs(int(sys.argv[2]) if len(sys.argv) > 2 else 200, 1024, model.c.chunk, "test", tok)
data = as_tensor(convs, 1024, model.c.chunk)[0][:, :4].long()
st, shown = Counter(), 0
with torch.no_grad():
    for s in range(0, len(data), 8):
        idx, mask, _, turn = data[s:s + 8].unbind(1)
        logits, _ = model(idx)
        pred = logits[:, :-1].argmax(-1)
        wrong = (pred != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            bad = set(turn[b, 1:][wrong[b]].tolist())
            for j, t in enumerate(convs[s + b].turns, 1):
                if task_name(t.tid) != "exists":
                    continue
                f = re.match(r"is there a file (\S+)\?", t.prompt).group(1)
                files = sorted(t.fs_before)
                stem = re.sub(r"\d*\.txt$", "", f)
                near = any(g != f and re.sub(r"\d*\.txt$", "", g) == stem for g in files)
                key = (t.answer, "a file with the same stem is there" if near else "no similar name", f"{min(len(files), 6):d}{'+' if len(files) >= 6 else ''} files")
                st[key[:2], "n"] += 1; st[key[:2], "ok"] += j not in bad
                st[("files", key[2]), "n"] += 1; st[("files", key[2]), "ok"] += j not in bad
                if j in bad and shown < 6:
                    shown += 1
                    where = (turn[b, 1:] == j) & wrong[b]
                    first = where.nonzero()[0, 0].item()
                    print(f"  wrong: {t.prompt} (answer {t.answer}); files: {' '.join(files)}; first wrong token: wanted {tok.dec([idx[b, first + 1].item()])!r}, said {tok.dec([pred[b, first].item()])!r}")
for key in sorted({k[0] for k in st}):
    print(f"  {str(key):60s} {st[key, 'ok'] / st[key, 'n']:5.0%}  ({st[key, 'n']})")
