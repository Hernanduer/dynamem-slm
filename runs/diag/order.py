"""Is "is a > b?" answered from the two ends? argv: checkpoint [n]"""
import re, sys
from collections import Counter
import torch
from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import task_name
model = load(sys.argv[1], "cpu")
convs = fixed_convs(int(sys.argv[2]) if len(sys.argv) > 2 else 300, 1024, model.c.chunk, "test", model.tok)
data = as_tensor(convs, 1024, model.c.chunk)[0][:, :4].long()
st = Counter()
with torch.no_grad():
    for s in range(0, len(data), 8):
        idx, mask, _, turn = data[s:s + 8].unbind(1)
        logits, _ = model(idx)
        wrong = (logits[:, :-1].argmax(-1) != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            bad = set(turn[b, 1:][wrong[b]].tolist())
            for j, t in enumerate(convs[s + b].turns, 1):
                m = re.search(r"\. is (\w+) > (\w+)\?$", t.prompt) if task_name(t.tid) == "order" else None
                if not m:
                    continue
                rel = [x.split(" > ") for x in t.prompt[:m.start()].split(". ")]
                left, right = {a for a, _ in rel}, {b for _, b in rel}
                looks = m.group(1) in left and m.group(2) in right
                key = (t.answer, "ends look like yes" if looks else "an end rules it out", f"{len(rel) + 1} names")
                for k in (key[:2], ("names", key[2])):
                    st[k, "n"] += 1; st[k, "ok"] += j not in bad
print(sys.argv[1])
for key in sorted({k[0] for k in st}):
    print(f"  {str(key):44s} {st[key, 'ok'] / st[key, 'n']:5.0%}  ({st[key, 'n']})")
