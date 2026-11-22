"""The two tasks of D176 on a checkpoint (21 November): `word_math` (word problems of one to three steps, the work written
in the answer) and `mem_math` (a number from memory, compared with or added to one in the question). On the CPU:

    cd runs/diag/CODE && PYTHONPATH=. OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= python -B ../tier3_probe.py CONVERSATIONS CKPT [CKPT ...] [--len 1024] [--split train]

CODE: a copy of the code that has the two tasks (slm/tasks.py from D176 on) and loads the checkpoint. Conversations drawn
as training draws them (TRAIN's weights; facts are told and entries loaded as ever, so a fact can be out of view), with
the two tasks at 30 and 40 of the weights, fixed seeds ("tier3-0", "tier3-1", ...). Teacher-forced with the gates as
scored everywhere (`evaluate.spoken`), the model's own passes: a turn's answer is right when every token the model must
produce is (with mem_math's <load> call, where it loads). The chains of thought as the scorer lines them up
(`evaluate.teacher_forced`, `row_probe.py`): of the passes the data has a step for, the share whose thought the model says
as the data has it (both tokens), and of the passes that point, the share that point at the data's two ends. The chain is
the model's own all along, so a pass after a wrong one is mostly wrong too (`chain_steps.py` gives each pass the data's
chain before it, for a model whose passes it can read).

    word_math   by the steps of the problem; the last result alone (its digits, every one right)
    mem_math    by where the number is (a fact told out of view, an entry the turn loads) and by the question (if, yes / no,
                sum); the recalled expression and final answer; its passes by kind (start carry, column, yes / no)."""
import argparse
import random
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load
from slm.tok import LOAD

MIX = {"word_math": 30, "mem_math": 40}  # beside TRAIN's weights: about a tenth and an eighth of the draws


def kinds(t):
    """The kinds a turn of the two tasks is counted under."""
    if T.task_name(t.tid) == "word_math":
        steps = t.answer.count("=")
        return [f"{steps} step{'s' * (steps > 1)}"]
    form = "sum" if " = " in t.answer else "yes / no" if t.answer.endswith((", yes", ", no")) else "if"
    return ["loaded" if LOAD in t.toks else "far fact", form]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--split", default="train", choices=("train", "held"))
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    T.SPLIT = a.split
    cum = T.boosted({**T.TRAIN, **MIX})
    for ckpt in a.ckpts:
        model = load(ckpt, "cpu")
        tok, c = model.tok, model.c
        convs = [T.conversation(random.Random(f"tier3-{i}"), a.len, c.chunk, tok, cum) for i in range(a.n)]
        conv, sheets, load_at = E.as_tensor(convs, a.len, c.chunk)
        right, total, last_ok, passes, said_ok, pointed, aim_ok = (Counter() for _ in range(7))
        for s in range(0, len(conv), a.batch):
            part = conv[s:s + a.batch].long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            said, aimed = [], []
            with torch.no_grad():
                at, blocks, _ = E.spoken(model, idx, mask, sets=model.write_sets(sheets[s:s + a.batch].long(), 1),
                                         load_at=load_at[s:s + a.batch].long(), said=said, aimed=aimed)
                got = torch.cat([b.argmax(-1) for b in blocks]) if len(at) else at.new_zeros(0)
            wrong = torch.zeros_like(mask[:, 1:], dtype=torch.bool).index_put((at[:, 0], at[:, 1]), got != idx[at[:, 0], at[:, 1] + 1])
            gold, spot = (x[..., 1:].permute(1, 0, 3, 2) for x in T.unpack(part))  # (pass, row, position, slot or end), at the position that says it
            did = [torch.stack(said)[:, :, :-1], torch.stack(aimed)[:, :, :-1] if aimed else None]
            m = max(len(gold), len(did[0]))
            even = lambda x: None if x is None else torch.cat((x, x.new_full((m - len(x), *x.shape[1:]), -1)))
            gold, spot, did = even(gold), even(spot), [even(did[0]), even(did[1])]
            item = gold[..., 0] >= 0
            word = item & (did[0] == gold).all(-1)
            aim = spot[..., 0] >= 0
            hit = aim & (did[1] == spot).all(-1) if did[1] is not None else torch.zeros_like(aim)
            for b in range(len(idx)):
                start = 1  # where the turn starts in the row: after <bos>
                for t in convs[s + b].turns:
                    name = T.task_name(t.tid)
                    span = slice(start - 1, start - 1 + len(t.toks))  # its positions in the scorer's lines (the position that says a token)
                    start += len(t.toks)
                    if name not in MIX:
                        continue
                    mine = torch.zeros(wrong.shape[1], dtype=torch.bool)
                    mine[span] = mask[b, 1:][span] > 0
                    ok = not wrong[b][mine].any().item()
                    for key in [(name, "all")] + [(name, k) for k in kinds(t)]:
                        right[key] += ok
                        total[key] += 1
                    if name == "word_math":  # the last result: its digits, each right
                        tail = len(t.answer) - len(t.answer.rsplit("= ", 1)[1])
                        pos = [start - len(t.toks) - 1 + t.start + k for k in range(tail, len(t.answer))]
                        last_ok[name] += not wrong[b][pos].any().item()
                    else:  # mem_math: the final answer (after '= ' or ', ') and the recalled expression before it
                        sep = " = " if " = " in t.answer else ", "
                        left, right = t.answer.rsplit(sep, 1)
                        ans_ids, tail_ids = tok.enc(t.answer), tok.enc(right)
                        n_pre = len(tok.enc(left + sep))
                        pre_toks = next((j for j in (n_pre, n_pre - 1) if j >= 0 and ans_ids[j:j + len(tail_ids)] == tail_ids), n_pre)
                        ans_toks = len(t.toks) - t.start - 1
                        base_pos = start - len(t.toks) - 1 + t.start
                        last_ok["mem_math_expr"] += not wrong[b][base_pos : base_pos + pre_toks].any().item()
                        last_ok[name] += not wrong[b][base_pos + pre_toks : base_pos + ans_toks].any().item()
                    for r in range(m):  # pass by pass, by what the pass has to do
                        here = item[r, b] & mine
                        if not here.any():
                            continue
                        for p in here.nonzero()[:, 0].tolist():
                            text = tok.dec(gold[r, b, p][gold[r, b, p] >= 0].tolist()).strip()
                            if name == "mem_math":
                                k = "yes / no" if text in ("yes", "no") else "the carry it starts with" if r == 0 else "column"
                            else:
                                k = "the carry it starts with" if r == 0 else "column"
                            for key in ((name, "all"), (name, k)):
                                passes[key] += 1
                                said_ok[key] += word[r, b, p].item()
                                pointed[key] += aim[r, b, p].item()
                                aim_ok[key] += hit[r, b, p].item()
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {a.n} conversations of {a.len} tokens, split {a.split}")
        for name in MIX:
            n = total[name, "all"]
            if not n:
                print(f"  {name}: no turns")
                continue
            line = f"  {name:9s} answers right {100 * right[name, 'all'] / n:.1f}% of {n}"
            if name == "word_math":
                line += f", the last result {100 * last_ok[name] / n:.1f}%"
            else:
                line += f", recalled expr {100 * last_ok['mem_math_expr'] / n:.1f}%, final result {100 * last_ok[name] / n:.1f}%"
            print(line)
            cells = [f"{k[1]} {100 * right[k] / total[k]:.1f}% ({total[k]})" for k in sorted(total) if k[0] == name and k[1] != "all"]
            print("            " + "   ".join(cells))
            cells = [f"{k[1]}: said {100 * said_ok[k] / passes[k]:.1f}% of {passes[k]}" + (f", pointed {100 * aim_ok[k] / pointed[k]:.1f}% of {pointed[k]}" if pointed[k] else "")
                     for k in sorted(passes, key=lambda k: k[1] != "all") if k[0] == name]
            print("            passes " + "   ".join(cells))


if __name__ == "__main__":
    main()
