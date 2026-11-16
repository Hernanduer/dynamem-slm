"""Passage questions by what the lookup needs: which way it goes from the word in the question to the answer, and
how many sentences of the same kind the passage holds. Teacher-forced, the gate deciding; a turn is right when
every answer token is. argv: checkpoint [conversations]"""
import random, re, sys
from collections import Counter
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import t_passage

model = load(sys.argv[1], "cpu")
tok, n_convs = model.tok, int(sys.argv[2]) if len(sys.argv) > 2 else 40
st = Counter()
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
        at = ((mask[0] > 0) & (turn[0] == j)).nonzero()[:, 0]
        right = bool((said[at - 1] == idx[0, at]).all())
        passage, q = prompt[:prompt.rindex(". ") + 1], prompt[prompt.rindex(". ") + 2:].lower()
        has, likes, col, where = (len(re.findall(p, passage)) for p in (r" has an? ", r" likes ", r"The \w+ is (?!on |in |by |under |at |near |behind |next )\w+\.", r"The \w+ is (?:on|in|by|under|at|near|behind|next) "))
        x = q.rstrip("?.").split()[-1]
        if q.startswith("what color"):
            form = "after 'has a', the word before it" if re.search(rf" has an? \w+ {x}\.", passage) else "'The X is C', two words on"
            kind, rivals = f"what color is the X ({form})", has + col
        elif q.startswith("who has"):
            kind, rivals = "who has the X (back to the start of its sentence)" + (", given away" if f" gave the {x} " in passage else ""), has
        elif q.startswith("who likes"):
            kind, rivals = "who likes F (two words back)", likes
        elif q.startswith("what does") and q.endswith("have?"):
            kind, rivals = "what does P have (four words on)" + (", given to P" if f" to {q.split()[2].capitalize()}." in passage else ""), has
        elif q.startswith("what does"):
            kind, rivals = "what does P like (two words on)", likes
        elif q.startswith("where"):
            kind, rivals = "where is the A (two words on)", where
        elif q.startswith("tell"):
            kind, rivals = "tell me about the X" + (" (a sentence that starts with a name)" if not answer.startswith("The ") else " (a sentence that starts with The)"), len(passage.split(". "))
        else:
            kind, rivals = "yes / no: " + ("does P have the X" if " have " in q else "does P like F" if " like " in q else "is the X ..."), 0
        for key in (kind, f"{kind} | {min(rivals, 3)}{'+' if rivals >= 3 else ''} such sentences" if rivals else None):
            if key:
                st[key, "n"] += 1
                st[key, "right"] += right
for kind in sorted({k for k, _ in st}):
    print(f"{'  ' if '|' in kind else ''}{kind:92s} n {st[kind, 'n']:4d}  right {st[kind, 'right'] / st[kind, 'n']:6.1%}")
