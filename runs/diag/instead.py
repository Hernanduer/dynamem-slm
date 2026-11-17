"""What does a pass of a `chain_and` question say where it is wrong? CPU, the data's thoughts read back.

For the two lookups that read the word BEFORE the key (the second thing of `if p and x then y`,
named from x; what a second thing follows from, `if d then p`, named from p) and, to compare, the
same passes where the word stands after: what the first slot holds, as a word of the prompt's
own rules (the thing the rule gives, the key itself, ...). A model that only ever reads forward
says `y` at a pass that should name p in `if p and x then y`: two words after x stands y.

argv: checkpoint [conversations, default 20] [gate]. Run from the code folder the model was trained with.
gate: every other position obeys its stop gate, as when the model is used (what the rules' tokens
leave for a later pass is then the state they stopped in); without it every position runs every
pass, as in `steps_and.py` and in the half of training that forces the passes."""
import random
import re
import sys
from collections import Counter

import torch
import torch.nn.functional as F

from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import both, said, say, unpack

model = load(sys.argv[1], "cpu")
many = int(sys.argv[2]) if len(sys.argv) > 2 else 20
gate = "gate" in sys.argv[3:]
tok, scripts, asked = model.tok, [], []
for i in range(many):
    s, row = Script(random.Random(f"hops-chain_and-{i}"), model.c.chunk, tok), []
    while True:
        prompt, answer, kind, path, met = both(s.w)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn("chain_and", prompt, say(answer))
        if path:
            s.turns[-1].trace = {0: said(s.w, path)}
        row.append((prompt, path, met["steps"]))
    scripts.append(s.conv())
    asked.append(row)
conv, sheets, load_at = as_tensor(scripts, 1024, model.c.chunk)
word = lambda t: tok.dec([t]).strip()


def rules(prompt):
    """-> the plain rules (x, y), the rules with two things (first written, second written, y), every thing they name."""
    stmts = prompt.split(". ")
    plain = [m.groups() for st in stmts if (m := re.fullmatch(r"if (\S+) then (\S+)", st))]
    two = [m.groups() for st in stmts if (m := re.fullmatch(r"if (\S+) and (\S+) then (\S+)", st))]
    return plain, two, {a for t in plain + two for a in t}


seen, split, passes = Counter(), Counter(), 0.0
with torch.no_grad():
    for s in range(0, len(conv), 5):
        part = conv[s:s + 5].long()
        idx, mask, turn = part[:, 0], part[:, 1], part[:, 3]
        at, aim = (F.pad(t[..., 1:], (0, 1), value=-1) for t in unpack(part))
        forced = torch.zeros_like(idx, dtype=torch.bool)
        for b in range(len(part)):
            for j in range(1, len(asked[s + b]) + 1):
                forced[b, int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1] = True  # the positions that say an answer run every pass
        h, _, ran, table, *_ = model(idx, thr=0.5 if gate else 1.0, explore=forced if gate else None, deep=True,
                                     thoughts=at if model.c.feed else None, points=aim if model.c.point else None)
        passes += float(ran[:, ~forced & (idx != 0)].float().sum(0).mean()) * len(part)
        for b in range(len(part)):
            for j, (prompt, path, steps) in enumerate(asked[s + b], 1):
                if any(len(tok.enc(str(step))) > 2 for step in path):
                    continue  # a step spelled over several passes: the passes below would not line up
                p = int(((turn[b] == j) & (mask[b] > 0)).nonzero()[0]) - 1
                plain, two, atoms = rules(prompt)
                key = re.search(r"(\S+) is true\. is \S+ true\?$", prompt).group(1)  # what the chain stands at
                for r, what in enumerate(steps):
                    gold = word(int(at[b, r, 0, p]))
                    out = word(int(F.linear(model.slot(h[r][b, p], 0), table).argmax()))
                    pass_ = "first pass" if r == 0 else "later pass"
                    if what.startswith("the second thing of the next rule, named"):
                        x = key
                        rule = next(t for t in two if x in t[:2] and gold in t[:2])
                        y = rule[2]
                        d = next((a for a, c in plain if c == gold), None)
                        name = ("right" if out == gold else "y: what the rule gives (the word two after the key)" if out == y else "the key itself" if out == x
                                else "what gives the second thing" if d and out == d else "yes / no" if out in ("yes", "no") else "nothing" if out == "nothing"
                                else "another thing of the rules" if out in atoms else "a word not in the rules")
                        seen[what.replace("the second thing of the next rule, named: it stands", "name the second thing, written") + ", " + pass_, name] += 1
                        twice = any(t[-1] == x for t in plain + two)  # the key is also what another rule gives: it stands twice in the rules
                        split[what.rsplit(" ", 3)[-3] + " the first, " + pass_ + (", the key stands in a second rule too (`then x`)" if twice else ", the key stands in this rule alone"), out == gold] += 1
                    elif what.startswith("what the second thing follows from"):
                        pp = word(int(at[b, r, 1, p]))
                        rule = next(t for t in two if pp in t[:2])
                        x, y = next(a for a in rule[:2] if a != pp), rule[2]
                        name = ("right" if out == gold else "nothing" if out == "nothing" else "the second thing itself (the key)" if out == pp
                                else "y: what the rule with it gives" if out == y else "the first thing of that rule" if out == x
                                else "yes / no" if out in ("yes", "no") else "another thing of the rules" if out in atoms else "a word not in the rules")
                        seen["name what the second thing follows from (written before it), " + pass_, name] += 1
                    elif what.startswith("nothing gives the second thing"):
                        name = "right" if out == gold else "yes / no" if out in ("yes", "no") else "a thing of the rules" if out in atoms else "a word not in the rules"
                        seen["say that nothing gives the second thing, " + pass_, name] += 1
                    if what.startswith(("a plain rule", "a rule whose second thing")):
                        key = str(path[r])  # the chain has moved on
print(f"{sys.argv[1]}: what the first slot says, the data's thoughts read back ({many} conversations; "
      f"{'the other positions obey the gate' if gate else 'every position runs every pass'}: {passes / len(conv):.2f} passes a token)")
last = None
for (what, name), n in sorted(seen.items(), key=lambda kv: (kv[0][0], -kv[1])):
    if what != last:
        total = sum(m for (w, _), m in seen.items() if w == what)
        print(f"  {what}: {total} passes")
        last = what
    print(f"      {name:55s} {n:5d}  {100 * n / total:5.1f}%")
print("the second thing named, by whether the key is also what another rule gives:")
for what in sorted({w for w, _ in split}):
    n = split[what, True] + split[what, False]
    print(f"  written {what:95s} {n:5d}  {100 * split[what, True] / n:5.1f}% right")
