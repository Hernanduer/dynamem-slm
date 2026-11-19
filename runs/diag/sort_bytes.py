"""`sort`: where a string spelled in bytes goes wrong in the answer, token by token (18 November, D090: the letter
chain from scratch has the answer's first word right 46% of the time where it is spelled in bytes, the same model
without a chain 77%).

    cd runs/diag/code-sp4 && SLM_SORT_CHAIN=1 PYTHONPATH=. python -B ../sort_bytes.py CONVERSATIONS CKPT [CKPT ...]

The conversations of runs/diag/sort_probe.py, teacher-forced with the gates as scored: every token is judged with the
right tokens before it. Of each word of an answer that is spelled in bytes: its tokens in turn (the space before it,
where there is one; its letters 1, 2, 3, 4+), by whether the word is the answer's first or a later one, and for each
how often it is right, how often the data has a chain of thought before it, and how many passes the model said a
thought before it. Then what was said in place of a wrong first letter (the first letter of another item of the
question, or of none) and of a wrong letter from the fourth on, and those letters by their number and the length of
their string. On the GPU under a cap of 4 GB."""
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
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name != "sort"})
    for ckpt in ckpts:
        model = load(ckpt, dev)
        tok, c = model.tok, model.c
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
        conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
        right, total, chained, passes, instead = Counter(), Counter(), Counter(), Counter(), Counter()
        late, thought, wrong4 = Counter(), Counter(), Counter()
        think = Counter()
        for s in range(0, len(conv), 32):
            part = conv[s:s + 32].to(dev).long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            gold = T.unpack(part)[0][..., 1:].permute(1, 0, 3, 2)  # (pass, batch, position, slot): the chain before the token after the position
            said = []
            with torch.no_grad():
                logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 32].to(dev).long(), 1), load_at=load_at[s:s + 32].to(dev).long(), said=said)
            said = torch.stack(said)[:, :, :-1]
            guess = logits[:, :-1].argmax(-1)
            for b in range(len(idx)):
                for t in sorted(set(turn[b].tolist()) - {0}):
                    here = turn[b] == t
                    if T.task_name(tid[b][here][-1].item()) != "sort":
                        continue
                    out = (here & (mask[b] > 0)).nonzero()[:, 0].tolist()
                    words, cur = [], []  # as sort_probe.py splits an answer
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
                    answer = tok.dec(idx[b][out].tolist()).replace("<eot>", "").split()
                    if len(words) != len(answer):
                        continue
                    for k, (w, ps) in enumerate(zip(answer, words)):
                        if w in tok:
                            continue
                        where, letter = "first word" if k == 0 else "later word", 0
                        for p in ps:
                            if tok.dec([idx[b, p].item()]) == " ":
                                what = "the space"
                            else:
                                letter += 1
                                what = f"letter {min(letter, 4)}{'+' * (letter >= 4)}"
                            key = where, what
                            good = guess[b, p - 1].item() == idx[b, p].item()
                            total[key] += 1
                            right[key] += good
                            chained[key] += bool((gold[0, b, p - 1] >= 0).any())
                            passes[key] += int((said[:, b, p - 1] >= 0).any(-1).sum())
                            if letter >= 4:  # by the letter's number and the length of its string, and what a wrong one was
                                size = len(w)
                                late[where, letter, size, 1] += 1
                                late[where, letter, size, 0] += good
                                thought[where, letter, size] += int((said[:, b, p - 1] >= 0).any(-1).sum())
                                if letter >= 5:  # what the model thinks there, where the data has no chain
                                    mine = [tok.dec([x for x in said[r, b, p - 1].tolist() if x >= 0]) for r in range(len(said)) if (said[r, b, p - 1] >= 0).any()]
                                    think[where, "right" if good else "wrong", " | ".join(mine[:3]) + (" | .." if len(mine) > 3 else "") if mine else "(no thought)", k + 1, w[:letter - 1] + "[" + w[letter - 1:] + "]"] += 1
                                if not good:
                                    g = guess[b, p - 1].item()
                                    ch = tok.dec([g])
                                    wrong4[where, "a space (the string is ended early)" if ch == " " else "a word token (the string is ended early)" if g >= VOCAB else
                                           "<eot>" if ch == "<eot>" else "the letter before it again" if ch == w[letter - 2] else
                                           "a letter of the string, not this one" if ch in w else "another letter"] += 1
                            if what == "letter 1" and not good:
                                ch = tok.dec([guess[b, p - 1].item()])
                                others = [x for x in answer if x != w]
                                instead[where, "the first letter of an item still to come" if any(x.startswith(ch) for x in answer[k + 1:]) else
                                        "the first letter of an item already said" if any(x.startswith(ch) for x in answer[:k]) else
                                        "a space" if ch == " " else "a word token" if guess[b, p - 1].item() >= VOCAB else "no item's first letter"] += 1
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {n} conversations of sort; the tokens of the answers' words that are spelled in bytes")
        for where in ("first word", "later word"):
            for what in ("the space", "letter 1", "letter 2", "letter 3", "letter 4+"):
                key = where, what
                if total[key]:
                    print(f"  {where:10s} {what:9s} right {100 * right[key] / total[key]:5.1f}% of {total[key]:5d}   the data has a chain before it {100 * chained[key] / total[key]:5.1f}%   passes with a thought {passes[key] / total[key]:.2f}")
            print(f"  {where:10s} a wrong letter 1 was: " + ", ".join(f"{k[1]} {v}" for k, v in instead.most_common() if k[0] == where))
            print(f"  {where:10s} a wrong letter 4+ was: " + ", ".join(f"{k[1]} {v}" for k, v in wrong4.most_common() if k[0] == where))
            for good in ("right", "wrong"):
                kinds = Counter()
                for (wh, g, mine, k, w), v in think.items():
                    if wh == where and g == good:
                        kinds["(no thought)" if mine == "(no thought)" else f"starts with the rank of the next word ({k + 1})" if mine.split(" | ")[0].strip() == str(k + 1) else
                              f"starts with its own rank ({k})" if mine.split(" | ")[0].strip() == str(k) else "starts with letters" if mine.split(" | ")[0].strip().isalpha() else "other"] += v
                print(f"  {where:10s} letters 5 and 6, {good}: the model's thoughts there: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))
                print("       e.g. " + "; ".join(f"word {k} {w}: {mine!r}" for (wh, g, mine, k, w), v in list(think.items())[:400] if wh == where and g == good and mine != "(no thought)")[:330])
            for (wh, letter, size, one), v in sorted(late.items()):
                if wh == where and one:
                    print(f"     letter {letter} of {size}: right {100 * late[wh, letter, size, 0] / v:5.1f}% of {v:4d}   passes with a thought {thought[wh, letter, size] / v:.2f}")


if __name__ == "__main__":
    main()
