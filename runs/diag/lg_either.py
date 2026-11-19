"""`either` (18 November, D090): what goes wrong where a second thing stands in the passage.

    cd runs/diag/code-lg4 && PYTHONPATH=. python -B ../lg_either.py CONVERSATIONS CKPT [CKPT ...]

The conversations of runs/diag/lg_probe.py, the model thinking its own way (as runs/diag/lg_pass.py runs it). Every
chain of an `either` turn is followed to its first wrong pass, apart for passages with one thing and with two, and
the wrong pass is told by what it did, read off the sentences of the passage:

    a pass that says a name:   another name of the asked thing's list / a name of the other thing's list only /
                               no pass (the model had stopped thinking) / something else
    a pass that points:        at a `not with` sentence of the OTHER thing (about this name, or another) / at a
                               sentence of the asked thing about another name / nowhere, where a sentence rules the
                               name out / at the list / somewhere else

Then the answers: right, the other thing's answer, another name of the asked thing's list, another name. GPU, 4 GB."""
import random
import re
import sys
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load


def main():
    n, ckpts = int(sys.argv[1]), sys.argv[2:]
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name != "either"})
    for ckpt in ckpts:
        model = load(ckpt, dev)
        tok, c = model.tok, model.c
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
        conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
        word = lambda ids: " ".join(tok.dec([i]).strip() for i in ids if i >= 0)
        res, first, ans, chains = Counter(), Counter(), Counter(), Counter()
        with torch.no_grad():
            for s in range(0, len(conv), 16):
                part = conv[s:s + 16].to(dev).long()
                idx, mask, tid, turn = part[:, :4].unbind(1)
                gold, spot = (t[..., 1:].permute(1, 0, 3, 2) for t in T.unpack(part))
                said, aimed = [], []
                logits, _ = model(idx, sets=model.write_sets(sheets[s:s + 16].to(dev).long()), load_at=load_at[s:s + 16].to(dev).long(), said=said, aimed=aimed)
                said, aimed = torch.stack(said)[:, :, :-1], torch.stack(aimed)[:, :, :-1]
                deep = max(len(said), len(gold))
                even = lambda t: torch.cat((t, t.new_full((deep - len(t), *t.shape[1:]), -1)))
                said, aimed, gold, spot = even(said), even(aimed), even(gold), even(spot)
                guess = logits[:, :-1].argmax(-1)
                for b, p in (gold[0, :, :, 0] >= 0).nonzero().tolist():
                    if T.task_name(int(tid[b, p + 1])) != "either":
                        continue
                    here = (turn[b] == turn[b, p + 1]).nonzero()[:, 0]
                    lo = int(here[0])
                    asked = (here[mask[b][here] == 0]).tolist()
                    body = tok.dec(idx[b][asked].tolist())
                    lists = {m.group(1): m.group(2).removeprefix("either ").replace(" or ", ", ").split(", ") for m in re.finditer(r"[Tt]he (\S+) is with ([^.]+)\.", body)}
                    q = body[max(body.rfind(". "), 0):]
                    thing = next((t for t in lists if re.search(rf"\b{t}\b", q)), None)
                    if thing is None:
                        continue
                    lists = {t: [x.strip().lower() for x in v] for t, v in lists.items()}
                    other = [x for t, v in lists.items() if t != thing for x in v]
                    two = "two things" if len(lists) > 1 else "one thing"

                    def sentence(i):  # the sentence of the passage a token stands in -> (thing, "with" / "not with", the token's word)
                        before = tok.dec(idx[b, lo:i].tolist())
                        k = before.count(". ") + before.count("? ")
                        sents = re.split(r"(?<=[.?]) ", tok.dec(idx[b, lo:lo + len(asked)].tolist()).replace("<user>", "").strip())
                        sent = sents[min(k, len(sents) - 1)]
                        m = re.match(r"\s*[Tt]he (\S+) is (not with|with)", sent)
                        return (m.group(1), m.group(2)) if m else (None, "the question")

                    k = int((gold[:, b, p, 0] >= 0).sum())
                    steps = [word(gold[r, b, p].tolist()) for r in range(k)]
                    chains[two] += 1
                    for r in range(k):
                        kind = "thing" if r == 0 and k % 2 == 0 else "answer" if r == k - 1 else "not name" if steps[r].startswith("not ") else "name"
                        res[two, kind, "reached"] += 1
                        mine_say = word(said[r, b, p].tolist())
                        (i, j), mine = spot[r, b, p].tolist(), aimed[r, b, p].tolist()
                        says = mine_say == steps[r]
                        points = mine == [i, j] if i >= 0 else mine[0] < 0 if i == -2 else True
                        if says and points:
                            res[two, kind, "right"] += 1
                            continue
                        if not says:
                            name = mine_say.replace("not ", "")
                            what = ("no pass" if not mine_say else "the other thing" if kind == "thing" and name in lists else "another name of the asked thing's list" if name in lists[thing] else
                                    "a name of the other thing's list only" if name in other else "something else")
                            first[two, kind, "says: " + what] += 1
                        else:
                            if mine[0] < 0:
                                what = "nowhere, where a sentence rules the name out" if kind == "name" else "nowhere"
                            else:
                                t_, how = sentence(mine[0])
                                at_word = word(idx[b, mine[0]:mine[1] + 1].tolist()).lower()
                                same_name = steps[r].replace("not ", "") in at_word
                                what = (f"a `{how}` sentence of the OTHER thing" + (", about this name" if same_name else ", about another name") if t_ not in (None, thing) else
                                        f"a `{how}` sentence of the asked thing" + (", about this name" if same_name else ", about another name") if t_ == thing else "the question")
                            first[two, kind, "points at: " + what] += 1
                        break
                    else:
                        chains[two, "whole"] += 1
                    # the answer: the name token after the chain
                    got, want = tok.dec([guess[b, p].item()]).strip().lower(), tok.dec([idx[b, p + 1].item()]).strip().lower()
                    rest = {t: [x for x in v if not re.search(rf"[Tt]he {t} is not with {x}\b", body, re.I)] for t, v in lists.items()}
                    ans[two, "right" if got == want else "the other thing's answer" if any(got in v for t, v in rest.items() if t != thing) else
                        "another name of the asked thing's list" if got in lists[thing] else "a name of the other thing's list only" if got in other else "another word"] += 1
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {n} conversations of either")
        for two in ("one thing", "two things"):
            m = chains[two]
            print(f"  {two}: {m} chains, whole {100 * chains[two, 'whole'] / max(m, 1):.0f}%; the answer's name: " + ", ".join(f"{k[1]} {100 * v / m:.0f}%" for k, v in ans.most_common() if k[0] == two))
            for kind in ("thing", "name", "not name", "answer"):
                v = res[two, kind, "reached"]
                if v:
                    print(f"     {kind:9s} reached {v:4d}   right {100 * res[two, kind, 'right'] / v:5.1f}%   | " + "; ".join(f"{k[2]} x{c}" for k, c in first.most_common() if k[:2] == (two, kind)))


if __name__ == "__main__":
    main()
