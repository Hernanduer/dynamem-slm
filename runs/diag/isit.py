"""Yes / no questions about a colour or a place ("is the ball red?", "is the cow in the barn?"): right by
the form of the sentence that answers them, by yes and no, and by what a "no" borrows.
Teacher-forced, the gate deciding. Needs a generator that asks them inside t_passage (any push).
argv: checkpoint [conversations]"""
import random, re, sys
from collections import Counter
import torch
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import t_passage, SPOTS

model = load(sys.argv[1], "cpu")
tok, n_convs = model.tok, int(sys.argv[2]) if len(sys.argv) > 2 else 40
st, shown = Counter(), Counter()
for c in range(n_convs):
    s, rows = Script(random.Random(f"kinds-{c}"), model.c.chunk, tok), []
    while True:
        s.w.trace = {}
        prompt, policy = t_passage(s.w)
        answer = policy(None)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn("passage", prompt, policy)
        rows.append((prompt, answer))
    conv = as_tensor([s.conv()], 1024, model.c.chunk)[0][:, :4].long()
    idx, mask, _, turn = conv.unbind(1)
    with torch.no_grad():
        logits, _ = model(idx)
    said = logits[0].argmax(-1)
    for j, (prompt, answer) in enumerate(rows, 1):
        passage, q = prompt[:prompt.rindex(". ") + 1], prompt[prompt.rindex(". ") + 2:].lower()
        m = re.match(r"is the (\w+) (.+)\?$", q)
        if not m or answer not in ("yes", "no"):
            continue
        x, asked = m.groups()
        place = asked in SPOTS
        if place:
            others = [p for a, p in re.findall(r"The (\w+) is ((?:on|in|by|under) the \w+)\.", passage) if a != x]
            truth = re.search(rf"The {x} is ((?:on|in|by|under) the \w+)\.", passage).group(1)
            form = "place"
            if answer == "no":
                form += ", no: " + ("the place of another animal" if asked in others else "a place not in the passage")
                form += ", same first word" if asked.split()[0] == truth.split()[0] else ", another first word"
                form += ", same last word" if asked.split()[-1] == truth.split()[-1] else ""
            else:
                form += ", yes" + (", another place starts alike" if any(o.split()[0] == truth.split()[0] for o in others) else "")
        else:
            has = bool(re.search(rf" has an? \w+ {x}\.", passage))
            colors = re.findall(r" has an? (\w+) \w+\.", passage) + re.findall(r"The \w+ is (\w+)\.", passage)
            form = "colour, " + ("after 'has a'" if has else "'The X is C'") + f", {answer}"
            if answer == "no":
                form += ": a colour of another thing" if asked in colors else ": a colour not in the passage"
            form += f", {min(len(colors), 3)}{'+' if len(colors) >= 3 else ''} colours"
        at = ((mask[0] > 0) & (turn[0] == j)).nonzero()[:, 0]
        right = bool((said[at - 1] == idx[0, at]).all())
        st[form, "n"] += 1
        st[form, "right"] += right
        if not right and shown[form] < 2:
            shown[form] += 1
            print(f"  wrong [{form}] {prompt} (want {answer})")
for form in sorted({k for k, _ in st}):
    print(f"{form:86s} n {st[form, 'n']:4d}  right {st[form, 'right'] / st[form, 'n']:6.1%}")
