"""Where the chains of the three logic tasks of 18 November first go wrong, by kind of pass:

    cd runs/diag/code-lg2 && PYTHONPATH=. python -B ../lg_pass.py CONVERSATIONS CKPT [TASK,TASK]

Conversations of `bool_var`, `every` and `either` only (the ones runs/diag/lg_probe.py scores). The model runs as at
inference: its own gates, its own thoughts read back, its own places (as runs/diag/said.py has it). Every chain is
followed pass by pass as far as the first pass that says something else than the data, or points somewhere else
(or points at all where the data points nowhere). A pass is counted under its kind:

    bool_var   start (says `true`, points at the first name's stretch) / hangs on (`rock`, `not rock`; points at the
               name's value) / value, and "value, not" after `not rock` (points at the next stretch or nowhere) / settled (the value again)
    either     name (points at the sentence that rules it out) / not name (points at the next name of the list) /
               answer (the last name: points nowhere); from code-lg5 on, thing (the first pass: points at its list)
    every      person (the first pass: points at the person's kind) / kind / no kind / nothing (the run ended)
               (the first layout, code-lg1 and code-lg2: its first pass, the person's own kind, is counted as "person")

For each kind: how many passes were reached with all before them right, how many of those were right, and of the
wrong ones how many said the wrong thing and how many pointed at the wrong place; then what was said or pointed at
instead, most often first (`(no pass)`: the model had stopped thinking before this pass). Last, the answers of the
turns whose whole chain was right."""
import random
import sys
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load


def kind_of(name, r, steps):
    step = steps[r]
    if name == "bool_var":
        if r == 0:
            return "start"
        if step not in ("true", "false"):
            return "hangs on"
        return ("value, not" if steps[r - 1].startswith("not ") else "value") if steps[r - 1] not in ("true", "false") else "settled"
    if name == "either":
        if r == 0 and len(steps) % 2 == 0:  # the layout of 18 November, evening (code-lg5): the first pass says the thing and points at its list
            return "thing"
        return "answer" if r == len(steps) - 1 else "not name" if step.startswith("not ") else "name"
    if step == "nothing":
        return "nothing"
    return "person" if r == 0 else "no kind" if step.startswith("no ") else "kind"


def main():
    n, ckpt = int(sys.argv[1]), sys.argv[2]
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else ["bool_var", "every", "either"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    model = load(ckpt, dev)
    tok, c = model.tok, model.c
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in only})
    convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
    conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
    word = lambda ids: " ".join(tok.dec([i]).strip() for i in ids if i >= 0)
    reached, right, wrong, instead, whole, answered = Counter(), Counter(), Counter(), {}, Counter(), Counter()
    with torch.no_grad():
        for s in range(0, len(conv), 16):
            part = conv[s:s + 16].to(dev).long()
            idx, mask, tid = part[:, 0], part[:, 1], part[:, 2]
            gold, spot = (t[..., 1:].permute(1, 0, 3, 2) for t in T.unpack(part))  # (pass, batch, position, slot or end), at the position that says it
            said, aimed = [], []
            logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 16].to(dev).long()), load_at=load_at[s:s + 16].to(dev).long(), said=said, aimed=aimed)
            said, aimed = torch.stack(said)[:, :, :-1], torch.stack(aimed)[:, :, :-1]
            deep = max(len(said), len(gold))
            even = lambda t: torch.cat((t, t.new_full((deep - len(t), *t.shape[1:]), -1)))
            said, aimed, gold, spot = even(said), even(aimed), even(gold), even(spot)
            ok = (logits[:, :-1].argmax(-1) == idx[:, 1:]) | (mask[:, 1:] == 0)
            for b, p in (gold[0, :, :, 0] >= 0).nonzero().tolist():  # every chain: the position before its token
                name = T.task_name(int(tid[b, p + 1]))
                if name not in only:
                    continue
                k = int((gold[:, b, p, 0] >= 0).sum())
                steps = [word(gold[r, b, p].tolist()) for r in range(k)]
                for r in range(k):
                    kind = kind_of(name, r, steps)
                    reached[name, kind] += 1
                    says = bool((said[r, b, p] == gold[r, b, p]).all())
                    (i, j), mine = spot[r, b, p].tolist(), aimed[r, b, p].tolist()
                    points = mine == [i, j] if i >= 0 else mine[0] < 0 if i == -2 else True
                    if says and points:
                        right[name, kind] += 1
                        continue
                    wrong[name, kind, "says" if not says else "points"] += 1
                    there = lambda a, z: f"{word(idx[b, max(a - 3, 0):a].tolist())} [{word(idx[b, a:z + 1].tolist())}]" if a >= 0 else "nowhere"
                    what = f"said {word(said[r, b, p].tolist()) or '(no pass)'!r} for {steps[r]!r}" if not says else f"pointed at {there(*mine)} for {there(i, j)}"
                    instead.setdefault((name, kind), Counter())[what] += 1
                    break
                else:
                    whole[name] += 1
                    turn = part[b, 3]
                    here = turn == turn[p + 1]
                    answered[name] += bool(ok[b][here[1:]].all())
    print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {n} conversations; chains followed to their first wrong pass")
    for name in only:
        total = sum(v for (t, kind), v in reached.items() if t == name and kind in ("start", "own kind")) or sum(v for (t, kind), v in reached.items() if t == name and kind in ("name", "answer") and False)
        chains = whole[name] + sum(v for (t, _, _), v in wrong.items() if t == name)
        print(f"  {name}: {chains} chains, whole {100 * whole[name] / max(chains, 1):.0f}%; of the turns with the whole chain right, answered right {100 * answered[name] / max(whole[name], 1):.0f}% of {whole[name]}")
        for (t, kind), v in sorted(reached.items()):
            if t == name:
                print(f"     {kind:9s} reached {v:5d}   right {100 * right[t, kind] / v:5.1f}%   wrong: says {wrong[t, kind, 'says']}, points {wrong[t, kind, 'points']}"
                      + "   | " + "; ".join(f"{k} x{c}" for k, c in instead.get((t, kind), Counter()).most_common(4)))


if __name__ == "__main__":
    main()
