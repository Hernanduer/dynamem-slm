"""What goes with a wrong answer to "is there a file X?"? The fixed test conversations, teacher-forced with the
model's own gate; every `exists` turn by its answer and by what the conversation said about X before: nothing,
X was listed or written earlier and is still there, or was there earlier and is gone / has never been there but
a file named alike is. Prints the share right for each, then some wrong turns.
argv: checkpoint [conversations]   (from a code folder, with PYTHONPATH=.)"""
import random
import sys
from collections import Counter

import torch

from slm.data import as_tensor
from slm.model import load
from slm.tasks import conversation, task_name
from slm.tok import END, RES

model = load(sys.argv[1], "cuda" if torch.cuda.is_available() else "cpu")
n, tok = int(sys.argv[2]) if len(sys.argv) > 2 else 64, model.tok
convs = [conversation(random.Random(f"test-{i}"), 1024, model.c.chunk, tok) for i in range(n)]
conv, sheets, load_at = as_tensor(convs, 1024, model.c.chunk)
right, shown = Counter(), []
stem = lambda name: name[:-4].rstrip("123")
with torch.no_grad():
    for s in range(0, n, 16):
        idx, mask, tid, turn = conv[s:s + 16, :4].to(next(model.parameters()).device).long().unbind(1)
        logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 16].to(idx.device).long()), load_at=load_at[s:s + 16].to(idx.device).long())
        wrong = (logits[:, :-1].argmax(-1) != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            bad, before = set(turn[b, 1:][wrong[b]].tolist()), ""
            for j, t in enumerate(convs[s + b].turns, 1):
                if task_name(t.tid) == "exists":
                    asked, res = t.prompt[len("is there a file "):-1], t.toks.index(RES)
                    listing = tok.dec(t.toks[res + 1:t.toks.index(END, res)]).split()
                    alike = sum(stem(x) == stem(asked) and x != asked for x in listing)
                    seen = asked in before.split() or asked in before.replace(",", " ").replace("?", " ").split()
                    kind = (t.answer, "named before in the conversation" if seen else "never named before", f"{min(alike, 2)} other listed files named alike", f"{'1-3' if len(listing) < 4 else '4-8'} files listed")
                    for k in (kind[:1], kind[:2], (kind[0], kind[2]), (kind[0], kind[3]), kind[:3]):
                        right[k, j not in bad] += 1
                    if j in bad and len(shown) < 12:
                        shown.append(f"  asked {asked}; listing: {' '.join(listing)}; right answer {t.answer}; named before: {seen}")
                before += " " + t.prompt + " " + tok.dec(t.toks)
print(f"{sys.argv[1]}: {n} conversations, teacher-forced, gate deciding")
for k in sorted({k for k, _ in right}, key=lambda k: (len(k), k)):
    tot = right[k, True] + right[k, False]
    if tot >= 8:
        print(f"  {', '.join(k):95s} {right[k, True] / tot:6.1%} of {tot}")
print("some wrong turns:")
print("\n".join(shown))
