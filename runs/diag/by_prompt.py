"""Tasks that hold several kinds of question (arithmetic by operation and length, strings by operation,
orders by length, exists by how many listed files are named like the asked one): each kind's score, told
apart by the prompt or the turn's thoughts. Teacher-forced, the model's own gate and thoughts, and with
every pass forced. Works with the task file before and after 16 November's split of arith, str and order.
argv: checkpoint [conversations]   (from the project folder, with PYTHONPATH=.)"""
import re
import sys
from collections import Counter

import torch

from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import task_name


def kind(name, t):
    prompt = t.prompt
    if name in ("arith", "add", "sub", "mul"):
        if prompt.startswith(("max of", "min of")):
            return "min / max of a list"
        if re.fullmatch(r"is \d+ (even|odd)\?", prompt):
            return "even / odd"
        if re.fullmatch(r"is \d+ [<>] \d+\?", prompt):
            return "is a < b"
        op = re.search(r"\d+ ([-+*]) \d+", prompt)
        if op:
            digits = max(len(x) for x in re.findall(r"\d+", prompt))
            return f"a {op.group(1)} b, the longer has {digits} digit{'s' * (digits > 1)}"
    if name in ("str", "sort"):
        return prompt.split()[0]
    if name in ("order", "bigger"):
        if prompt.endswith(("biggest?", "smallest?")):
            return "who is biggest / smallest"
        said, steps = prompt.count(">") - 1, len(t.trace.get(0, ()))
        return f"is a > b: {t.answer:3s}, {'3-4' if said < 5 else '5-7' if said < 8 else '8 or more'} statements, {'0-2' if steps < 3 else '3-7'} steps"
    if name == "exists":
        return f"{t.answer:3s}, {len(t.trace.get(0, ())) if t.trace else 0} listed files named alike (a pass of thought each)"
    return None


dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load(sys.argv[1], dev)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
convs = fixed_convs(n, 1024, model.c.chunk, "test", model.tok)
conv, sheets, load_at = as_tensor(convs, 1024, model.c.chunk)
score = {}
for thr in (0.5, 1.0):
    right = Counter()
    for s in range(0, len(conv), 32):
        idx, mask, tid, turn = conv[s:s + 32, :4].to(dev).long().unbind(1)
        with torch.no_grad():
            sets = model.write_sets(sheets[s:s + 32].to(dev).long())
            logits, _ = model(idx, thr=thr, sets=sets, load_at=load_at[s:s + 32].to(dev).long())
        wrong = ((logits[:, :-1].argmax(-1) != idx[:, 1:]) & (mask[:, 1:] > 0)).cpu()
        turn = turn[:, 1:].cpu()
        for b in range(len(idx)):
            missed = set(turn[b][wrong[b]].tolist())
            for j, t in enumerate(convs[s + b].turns, 1):
                k = kind(task_name(t.tid), t)
                if k:
                    right[task_name(t.tid), k, 0] += j not in missed
                    right[task_name(t.tid), k, 1] += 1
    score[thr] = right
print(f"{sys.argv[1]}: {n} conversations of 1,024 tokens, teacher-forced\n{'task':8s}{'kind of question':52s}{'gate':>8s}{'every pass':>12s}{'turns':>7s}")
for name, k in sorted({key[:2] for key in score[0.5]}):
    turns = score[0.5][name, k, 1]
    print(f"{name:8s}{k:52s}{score[0.5][name, k, 0] / turns:8.1%}{score[1.0][name, k, 0] / turns:12.1%}{turns:7d}")
