"""A task that asks several kinds of question, scored by kind (18 November, night):

    cd runs/diag/CODE && PYTHONPATH=. python -B ../kind_probe.py CONVERSATIONS TASK[,TASK...] CKPT [CKPT ...]

Conversations of the named tasks only, as runs/diag/task_probe.py makes them (the same ones). Teacher-forced with the
gates as scored everywhere; a turn is right when every token the model must produce is. The kind is read off the
question's text (`KINDS`: the first whose words are in it), since the generators do not name it: `str` asks six things
(reverse, upper, length, count, first / last, join), `arith` three (the largest or smallest of a list, even or odd, a
comparison); `sub` and `add` are split by the sign of the answer and the digits of the longer number. One line a task: percent of turns right and the turns, by kind."""
import random
import re
import sys
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load

KINDS = {
    "str": [("reverse", r"revers|backward"), ("upper", r"upper|capital|caps"), ("length", r"length|long|how many (letters|char)"), ("count", r"count|how many|times"),
            ("first / last", r"\b(first|last)\b"), ("join", r"join|glue|put .* together|concat|\band\b")],
    "arith": [("even / odd", r"\b(even|odd)\b"), ("largest / smallest of a list", r"max|min|biggest|smallest|largest|lowest|highest"), ("comparison", r".")],
    "sort": [("3 items", r"^(\S+ ){0,40}\S+$")],
    "sub": [], "add": [],
}


def main():
    n, only, ckpts = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in only})
    for ckpt in ckpts:
        model = load(ckpt, dev)
        tok, c = model.tok, model.c
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
        conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
        right, total, other = Counter(), Counter(), Counter()
        for s in range(0, len(conv), 32):
            part = conv[s:s + 32].to(dev).long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            sets = model.write_sets(sheets[s:s + 32].to(dev).long(), 1)
            with torch.no_grad():
                logits, _ = model(idx, sets=sets, load_at=load_at[s:s + 32].to(dev).long())
            wrong = (logits[:, :-1].argmax(-1) != idx[:, 1:]) & (mask[:, 1:] > 0)
            for b in range(len(idx)):
                for t in sorted(set(turn[b].tolist()) - {0}):
                    here = turn[b] == t
                    name = T.task_name(tid[b][here][-1].item())
                    if name not in KINDS:
                        continue
                    asked = tok.dec(idx[b][here & (mask[b] == 0)].tolist())  # what the model is given: the question (and any results)
                    kind = next((k for k, pat in KINDS[name] if re.search(pat, asked.lower())), "other")
                    if name == "sort":
                        kind = f"{len(tok.dec(idx[b][here & (mask[b] > 0)].tolist()).replace('<eot>', '').split())} items"
                    m = re.search(r"(\d+) ([-+]) (\d+)", asked)
                    if name in ("sub", "add") and m:  # by the sign of the answer and by the longer number's digits
                        kind = ("below zero" if int(m[1]) < int(m[3]) and name == "sub" else "not below zero" if name == "sub" else "sum") + f", {max(len(m[1]), len(m[3]))} digits"
                    if kind == "other":
                        other[asked[:60]] += 1
                    right[name, kind] += not wrong[b][here[1:]].any().item()
                    total[name, kind] += 1
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {n} conversations")
        for name in only:
            keys = sorted(k for k in total if k[0] == name)
            print(f"  {name:8s}" + "   ".join(f"{k[1]}: {100 * right[k] / total[k]:.0f}% of {total[k]}" for k in keys))
        if other:
            print("  not placed:", dict(other.most_common(5)))


if __name__ == "__main__":
    main()
