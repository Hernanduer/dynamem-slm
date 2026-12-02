"""Tier 4 reasoning probe (`rules_branch`, `world_track`, `grid_steps`, `rel_compose`) on one or more checkpoints.

Mirrors `runs/diag/tier3_probe.py`: teacher-forced with the model's own loop passes (`evaluate.spoken`), reporting
exact turn accuracy (overall + per sub-kind) and thought-pass / pointer accuracy.

Usage:
    PYTHONPATH=. .venv/bin/python runs/diag/tier4_probe.py 64 CKPT [CKPT ...] [--dev cuda] [--split train] [--json out.json]
"""
import argparse
import json
import random
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load

MIX = {"rules_branch": 40, "world_track": 45, "grid_steps": 40, "rel_compose": 40, "story_pick": 35}


def kinds(t):
    name = T.task_name(t.tid)
    if name == "rules_branch":
        if any(k in t.prompt for k in (" fit in ", " fits inside ", " goes inside ", " smaller than ", " larger than ", " bigger than ", " can hold ", " able to hold ", " fits within ")):
            return ["fit"]
        tags = [t.answer]
        if any(f" {v} " in t.prompt or f" {vb} " in t.prompt for v, vb in T.T4_VERBS):
            tags.append("verb")
        return tags
    if name == "world_track":
        all_c = set(T.T4_CONTAINERS) | set(T.T4_NUM_CONTAINERS)
        if any(k in t.prompt for k in (" contains ", " holds ", " keeps ", " has the ", " stores ", " carries ", " is empty", " has nothing in it", " stores nothing")):
            if t.answer in ("yes", "no"):
                return ["B:isin"]
            if t.answer == "none" or (not (" and " in t.answer) and "which " in t.prompt.lower().rsplit(".", 1)[-1]):
                return ["B:which"]
            return ["B:list"]
        if t.answer == "it does not say":
            return ["A:unsaid"]
        if t.answer == "maybe":
            return ["A:maybe"]
        if t.answer in ("yes", "no"):
            return ["A:yn"]
        deep = max((len(c) for c in t.trace.values()), default=0)
        return ["A:2hop" if deep >= 3 else "A:loc"]
    if name == "grid_steps":
        hops = (len(t.trace.get(0, ())) - 1) // 2
        if t.answer in ("yes", "no"):
            return [f"{hops}h", "yn"]
        fam = "card" if t.answer in T.T4_DIRS_CARD.values() and t.answer != "same spot" else "rel"
        return [f"{hops}h", fam]
    if name == "rel_compose":
        hops = len(t.trace.get(0, ())) // 2
        return [f"{hops}h", "in-law" if "-" in t.answer else "plain"]
    if name == "story_pick":
        if t.answer.startswith("Because "):
            return ["why"]
        if t.answer in T.COLORS:
            return ["color"]
        if t.answer in T.T4_ST_PLACES:
            return ["where"]
        if t.answer.startswith("a ") or t.answer in T.T4_ST_ITEMS:
            return ["what"]
        return ["who"]
    return []


def score_ckpt(ckpt, n, length, split, batch, dev):
    T.SPLIT = split
    cum = T.boosted({**{t[0]: 0 for t in T.TASKS}, **MIX})
    model = load(ckpt, dev)
    tok, c = model.tok, model.c
    convs = [T.conversation(random.Random(f"tier4-{split}-{i}"), length, c.chunk, tok, cum) for i in range(n)]
    conv, sheets, load_at = E.as_tensor(convs, length, c.chunk)
    right, total, passes, said_ok, pointed, aim_ok = (Counter() for _ in range(6))
    for s in range(0, len(conv), batch):
        part = conv[s:s + batch].long().to(dev)
        idx, mask, tid, turn = part[:, :4].unbind(1)
        said, aimed = [], []
        with torch.no_grad():
            at, blocks, _ = E.spoken(model, idx, mask, sets=model.write_sets(sheets[s:s + batch].long().to(dev), 1),
                                     load_at=load_at[s:s + batch].long().to(dev), said=said, aimed=aimed)
            got = torch.cat([b.argmax(-1) for b in blocks]) if len(at) else at.new_zeros(0)
        wrong = torch.zeros_like(mask[:, 1:], dtype=torch.bool).index_put((at[:, 0], at[:, 1]), got != idx[at[:, 0], at[:, 1] + 1]).cpu()
        gold, spot = (x[..., 1:].permute(1, 0, 3, 2).cpu() for x in T.unpack(part))
        did = [torch.stack(said)[:, :, :-1].cpu(), torch.stack(aimed)[:, :, :-1].cpu() if aimed else None]
        m = max(len(gold), len(did[0]))
        even = lambda x: None if x is None else torch.cat((x, x.new_full((m - len(x), *x.shape[1:]), -1)))
        gold, spot, did = even(gold), even(spot), [even(did[0]), even(did[1])]
        item = gold[..., 0] >= 0
        word = item & (did[0] == gold).all(-1)
        aim = spot[..., 0] >= 0
        hit = aim & (did[1] == spot).all(-1) if did[1] is not None else torch.zeros_like(aim)
        mask_cpu = mask.cpu()
        for b in range(len(idx)):
            start = 1
            for t in convs[s + b].turns:
                name = T.task_name(t.tid)
                span = slice(start - 1, start - 1 + len(t.toks))
                start += len(t.toks)
                if name not in MIX:
                    continue
                mine = torch.zeros(wrong.shape[1], dtype=torch.bool)
                mine[span] = mask_cpu[b, 1:][span] > 0
                ok = not wrong[b][mine].any().item()
                for key in [(name, "all")] + [(name, k) for k in kinds(t)]:
                    right[key] += ok
                    total[key] += 1
                for r in range(m):
                    here = item[r, b] & mine
                    if not here.any():
                        continue
                    for p in here.nonzero()[:, 0].tolist():
                        key = (name, "all")
                        passes[key] += 1
                        said_ok[key] += word[r, b, p].item()
                        pointed[key] += aim[r, b, p].item()
                        aim_ok[key] += hit[r, b, p].item()
    summary = {"ckpt": ckpt, "params": model.n_params(), "split": split, "tasks": {}}
    print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {n} convs of {length} tok, split {split}")
    tot_r = tot_n = 0
    for name in MIX:
        nt = total[name, "all"]
        tot_r += right[name, "all"]
        tot_n += nt
        if not nt:
            print(f"  {name:13s}: no turns")
            continue
        acc = 100 * right[name, "all"] / nt
        s_acc = 100 * said_ok[name, "all"] / max(1, passes[name, "all"])
        p_acc = 100 * aim_ok[name, "all"] / max(1, pointed[name, "all"])
        print(f"  {name:13s} ans {acc:5.1f}% ({right[name, 'all']}/{nt})  said {s_acc:5.1f}% ({passes[name, 'all']})  aim {p_acc:5.1f}% ({pointed[name, 'all']})")
        subs = {k[1]: {"acc": round(100 * right[k] / total[k], 2), "n": total[k]} for k in sorted(total) if k[0] == name and k[1] != "all"}
        print("                " + "   ".join(f"{k} {v['acc']:.1f}% ({v['n']})" for k, v in subs.items()))
        summary["tasks"][name] = {"acc": round(acc, 2), "n": nt, "said": round(s_acc, 2), "aim": round(p_acc, 2), "sub": subs}
    summary["overall"] = round(100 * tot_r / max(1, tot_n), 2)
    print(f"  OVERALL       {summary['overall']:5.1f}% ({tot_r}/{tot_n})\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--split", default="train", choices=("train", "held"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--json", help="write results JSON to this path")
    a = ap.parse_args()
    out = [score_ckpt(ckpt, a.n, a.len, a.split, a.batch, a.dev) for ckpt in a.ckpts]
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out if len(out) > 1 else out[0], f, indent=2)


if __name__ == "__main__":
    main()
