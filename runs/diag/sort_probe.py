"""Where does `sort` fail? (18 November, for the chain that spells letters: D087)

    cd runs/diag/CODE && PYTHONPATH=. python -B ../sort_probe.py CONVERSATIONS CKPT [CKPT ...]

Conversations of `sort` alone, as runs/diag/kind_probe.py makes them (the same ones). Teacher-forced, the gates as
scored: every word of the answer is judged with the right words before it. Turns by what is sorted (vocabulary words
only, strings spelled in bytes only, both), by the number of items, and by whether two items start with the same two
letters; then the words of the answer by their place in it (the first is the smallest of all the items, the last is
what is left), and of the wrong ones how many were another item of the question (a wrong choice) or no item at all.
On the GPU under a cap of 4 GB."""
import random
import sys
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load
from slm.tok import VOCAB


def main():
    n, ckpts = int(sys.argv[1]), sys.argv[2:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name != "sort"})
    for ckpt in ckpts:
        model = load(ckpt, dev)
        tok, c = model.tok, model.c
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
        conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
        right, total, place, bad = Counter(), Counter(), Counter(), Counter()
        for s in range(0, len(conv), 32):
            part = conv[s:s + 32].to(dev).long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            with torch.no_grad():
                logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 32].to(dev).long(), 1), load_at=load_at[s:s + 32].to(dev).long())
            guess = logits[:, :-1].argmax(-1)
            for b in range(len(idx)):
                for t in sorted(set(turn[b].tolist()) - {0}):
                    here = turn[b] == t
                    if T.task_name(tid[b][here][-1].item()) != "sort":
                        continue
                    out = (here & (mask[b] > 0)).nonzero()[:, 0].tolist()  # the positions of the answer's tokens
                    gold = tok.dec(idx[b][out].tolist()).replace("<eot>", "").split()
                    # the answer word by word: the tokens of each, and what the model says at them given the right ones before
                    words, cur = [], []  # a vocabulary word is one token; a string in bytes is a run of them, with a space token before it where one is needed
                    for p in out:
                        i = idx[b, p].item()
                        piece = tok.dec([i])
                        if piece == "<eot>":
                            break
                        if i >= VOCAB or piece == " ":
                            if cur and tok.dec(idx[b][cur].tolist()).strip():
                                words.append(cur)
                                cur = []
                            if i >= VOCAB:
                                words.append(cur + [p])
                                cur = []
                                continue
                        cur.append(p)
                    if cur:
                        words.append(cur)
                    if len(words) != len(gold):
                        bad["answers not split as their words"] += 1
                        continue
                    kinds = {"word" if w in tok else "bytes" for w in gold}
                    kind = "words only" if kinds == {"word"} else "bytes only" if kinds == {"bytes"} else "both"
                    tie = len({w[:2] for w in gold}) < len(gold)
                    ok = [all(guess[b, p - 1].item() == idx[b, p].item() for p in ps) for ps in words]
                    for key in (("what", kind), ("items", len(gold)), ("two start alike", "yes" if tie else "no"), ("items, words only", len(gold)) if kind == "words only" else None,
                                ("items, bytes only", len(gold)) if kind == "bytes only" else None):
                        if key:
                            right[key] += all(ok)
                            total[key] += 1
                    for k, (good, ps) in enumerate(zip(ok, words)):
                        where = "first" if k == 0 else "last" if k == len(gold) - 1 else "middle"
                        for key in ((where, "all"), (where, "a word" if gold[k] in tok else "bytes")):
                            place[key, 1] += 1
                            place[key, 0] += good
                        if not good and gold[k] in tok:  # a wrong word token: another item of the question, or none of them
                            said = tok.dec([guess[b, ps[0] - 1].item()]).strip()
                            bad["a word wrong: " + ("an item still to come" if said in gold[k + 1:] else "an item already said" if said in gold[:k] else "no item of the question")] += 1
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {n} conversations of sort; {sum(v for k, v in total.items() if k[0] == 'items')} turns")
        for group in ("what", "items", "items, words only", "items, bytes only", "two start alike"):
            print(f"  turns right by {group:18s}" + "   ".join(f"{k[1]}: {100 * right[k] / total[k]:.0f}% of {total[k]}" for k in sorted(total, key=str) if k[0] == group))
        for where in ("first", "middle", "last"):
            print(f"  the answer's {where:6s} word right: " + "   ".join(f"{kind}: {100 * place[(where, kind), 0] / max(place[(where, kind), 1], 1):.0f}% of {place[(where, kind), 1]}" for kind in ("all", "a word", "bytes")))
        print("  " + "   ".join(f"{k}: {v}" for k, v in sorted(bad.items())))


if __name__ == "__main__":
    main()
