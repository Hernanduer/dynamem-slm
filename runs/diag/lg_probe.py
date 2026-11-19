"""The three logic tasks of 18 November (D090), scored by kind of question:

    cd runs/diag/code-lg1 && PYTHONPATH=. python -B ../lg_probe.py CONVERSATIONS CKPT [CKPT ...]

Conversations of `bool_var`, `every` and `either` only (as runs/diag/kind_probe.py makes them for its tasks).
Teacher-forced with the gates as scored everywhere; a turn is right when every token the model must produce is.
The kind is worked out again from the words of the question, as the test of the generators does:

    bool_var   by the number of names in the expression, and by whether the last name settles the answer alone
               (`... and x` with x false, `... or x` with x true): a model that read the last name only would be
               right in all of those and half the others
    every      yes by the number of links walked; no; "it does not say" asked backwards, and of a kind in another
               run (apart: whether a `No` stands before the asked kind or not)
    either     by how many names the thing could be with, by which of them is the answer (the passes of the chain),
               and by whether a second thing stands in the passage

and what the model said instead at the first wrong token, most often first."""
import random
import re
import sys
from collections import Counter

import torch

import evaluate as E
import slm.tasks as T
from slm.model import load

ONLY = ("bool_var", "every", "either")


def kinds(name, asked, answer):
    """-> the kinds a turn is counted under."""
    body = asked[asked.index("<user>") + 6:].replace("<asst>", "").strip()
    if name == "bool_var":
        val = {m.group(1): m.group(2) == "true" for m in re.finditer(r"(\S+) is (true|false)\.", body)}
        q = body[body.rindex(". ") + 2:] if ". " in body else body
        names = [x for x in re.findall(r"[a-z]+", q) if x in val]
        if not names:
            return ["?"]
        last = re.search(rf"(?:(and|or) )?(not )?(?<![a-z]){names[-1]}(?![a-z])", q)
        out = [f"{len(names)} names"]
        if len(names) > 1:
            out.append("the last name settles it" if (val[names[-1]] != bool(last.group(2))) == (last.group(1) == "or") else "the last name does not settle it")
        return out
    if name == "every":
        every, no = dict(re.findall(r"Every (\S+) is an? (\S+)\.", body)), dict(re.findall(r"No (\S+) is an? (\S+)\.", body))
        who = [(m.group(1), m.group(2)) for m in re.finditer(r"([A-Z]\w*) is an? (\S+)\.", body) if m.group(1) not in ("Every", "No")]
        q = body[max(body.rfind(". "), 0):]
        mine = [(p, k) for p, k in who if re.search(rf"\b{p}\b", q)]
        m = re.search(r"\ban? (\w+)", q)
        if not mine or not m:
            return ["?"]
        at, asked_kind = mine[0][1], m.group(1)
        seen = [at]
        while at in every:
            at = every[at]
            seen.append(at)
        if asked_kind in seen:
            return [f"yes, {min(seen.index(asked_kind), 3)}{'+' * (seen.index(asked_kind) >= 3)} links"]
        if no.get(at) == asked_kind:
            return [f"no, after {min(len(seen) - 1, 3)}{'+' * (len(seen) > 3)} links"]
        back = asked_kind in every and mine[0][1] in T.follow(every, asked_kind)
        return ["unsaid, asked backwards" if back else "unsaid, another run" + (", after a No" if asked_kind in no.values() else "")]
    lists = {m.group(1): m.group(2).removeprefix("either ").replace(" or ", ", ").split(", ") for m in re.finditer(r"The (\S+) is with ([^.]+)\.", body)}
    q = body[max(body.rfind(". "), 0):]
    thing = next((t for t in lists if re.search(rf"\b{t}\b", q)), None)
    if thing is None or answer.strip() not in lists[thing]:
        return ["?"]
    return [f"of {len(lists[thing])} names", f"the answer is name {lists[thing].index(answer.strip()) + 1}", "one thing" if len(lists) == 1 else "two things"]


def main():
    n, ckpts = int(sys.argv[1]), sys.argv[2:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name not in ONLY})
    for ckpt in ckpts:
        model = load(ckpt, dev)
        tok, c = model.tok, model.c
        convs = [T.conversation(random.Random(f"task-probe-{i}"), 512, c.chunk, tok, cum) for i in range(n)]
        conv, sheets, load_at = E.as_tensor(convs, 512, c.chunk)
        right, total, instead = Counter(), Counter(), {name: Counter() for name in ONLY}
        for s in range(0, len(conv), 32):
            part = conv[s:s + 32].to(dev).long()
            idx, mask, tid, turn = part[:, :4].unbind(1)
            sets = model.write_sets(sheets[s:s + 32].to(dev).long(), 1)
            with torch.no_grad():
                logits, _ = model(idx, sets=sets, load_at=load_at[s:s + 32].to(dev).long())
            said = logits[:, :-1].argmax(-1)
            wrong = (said != idx[:, 1:]) & (mask[:, 1:] > 0)
            for b in range(len(idx)):
                for t in sorted(set(turn[b].tolist()) - {0}):
                    here = turn[b] == t
                    name = T.task_name(tid[b][here][-1].item())
                    if name not in ONLY:
                        continue
                    asked = tok.dec(idx[b][here & (mask[b] == 0)].tolist())
                    answer = tok.dec(idx[b][here & (mask[b] > 0)].tolist()).replace("<eot>", "")
                    ok = not wrong[b][here[1:]].any().item()
                    for kind in ["all"] + kinds(name, asked, answer):
                        right[name, kind] += ok
                        total[name, kind] += 1
                    if not ok:
                        at = (wrong[b] & here[1:]).nonzero()[0].item()
                        instead[name][f"{tok.dec([said[b, at].item()]).strip()!r} for {tok.dec([idx[b, at + 1].item()]).strip()!r}"] += 1
        print(f"{'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}): {n} conversations of the three tasks, teacher-forced")
        for name in ONLY:
            keys = sorted((k for k in total if k[0] == name), key=lambda k: (k[1] != "all", k[1]))
            print(f"  {name:8s} " + "   ".join(f"{k[1]}: {100 * right[k] / total[k]:.0f}% of {total[k]}" for k in keys))
            print(f"           said instead at the first wrong token: " + ", ".join(f"{k} {v}" for k, v in instead[name].most_common(6)))


if __name__ == "__main__":
    main()
