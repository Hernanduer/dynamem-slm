"""Is a fact recalled while it is still only in view? (18 November, night)

    cd runs/diag/CODE && PYTHONPATH=. python -B ../rec_chunk.py TASKS CONVERSATIONS CKPT [CKPT ...]

TASKS: a comma list (conversations of those alone, as runs/diag/task_probe.py makes them: recall,remember) or `all`
(mixed conversations, the test set's weights). Each recall turn is filed by where the fact it asks for was last told:
in the same chunk as the question, in the chunk before, two or more chunks before, or never (unknown, or a lookup).
Percent of turns right (teacher-forced, the gates as scored everywhere) and the turns. Found with it: exp-var-g0
recalls a fact told in the same chunk 12% of the time (28% in mixed conversations), 88-94% once the chunk has ended."""
import random, re, sys
from collections import Counter
import torch
import evaluate as E
import slm.tasks as T
from slm.model import load
only = sys.argv[1].split(",")
for ckpt in sys.argv[3:]:
    model = load(ckpt, "cpu"); tok, c = model.tok, model.c
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in only}) if only != ["all"] else T.CUM
    convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(int(sys.argv[2]))]
    conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
    n = Counter()
    for s in range(0, len(conv), 32):
        part = conv[s:s + 32].long(); idx, mask, tid, turn = part[:, :4].unbind(1)
        with torch.no_grad():
            logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 32].long(), 1), load_at=load_at[s:s + 32].long())
        wrong = (logits[:, :-1].argmax(-1) != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            told = {}  # (who, what) -> token position where the latest statement of it ends
            for t in sorted(set(turn[b].tolist()) - {0}):
                here = turn[b] == t
                name = T.task_name(tid[b][here][-1].item())
                pos = here.nonzero()[:, 0]
                text = tok.dec(idx[b][here & (mask[b] == 0)].tolist())
                if name == "remember":
                    m = re.search(r"(\w+) (\w+) is (\S+)", text)
                    if m:
                        told[m[1], m[2]] = pos[-1].item()
                elif name in ("recall", "recall/far"):
                    key = next((k for k in told if re.search(rf"\b{k[0]} {k[1]}\b", text)), None)
                    if key is None:
                        kind = "not told (unknown / a lookup)"
                    else:
                        q = pos[0].item()
                        d = q // c.chunk - told[key] // c.chunk
                        kind = "told in the same chunk" if d == 0 else "told in the chunk before" if d == 1 else "told two or more chunks before"
                    n[kind, 1] += 1
                    n[kind, 0] += not wrong[b][here[1:]].any().item()
    print(f"{'/'.join(ckpt.split('/')[-2:])}: " + "   ".join(f"{k}: {100 * n[k, 0] / n[k, 1]:.0f}% of {n[k, 1]}" for k in sorted({k for k, _ in n})))
