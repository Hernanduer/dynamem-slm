"""How "where is the A?" and "what color is the X?" (after 'has a') go wrong when the passage has several
such sentences: which answer token is wrong, and whether what is said instead stands in another sentence
of the passage. Teacher-forced, the gate deciding. argv: checkpoint [conversations]"""
import random, re, sys
from collections import Counter
import torch
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import t_passage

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
        x = q.rstrip("?.").split()[-1]
        if q.startswith("where"):
            kind, others = "where", [m for a, m in re.findall(r"The (\w+) is ((?:on|in|by|under|at|near|behind|next) [\w ]+)\.", passage) if a != x]
        elif q.startswith("what color") and re.search(rf" has an? \w+ {x}\.", passage):
            kind, others = "color after 'has a'", [m for m, t in re.findall(r" has an? (\w+) (\w+)\.", passage) if t != x] + re.findall(r"The \w+ is (\w+)\.", passage)
        else:
            continue
        if not others:
            continue
        at = ((mask[0] > 0) & (turn[0] == j)).nonzero()[:, 0]
        want, got = [tok.dec([t]).strip() for t in idx[0, at].tolist()], [tok.dec([t]).strip() for t in said[at - 1].tolist()]
        st[kind, "n"] += 1
        clash = kind == "where" and any(o.split()[0] == answer.split()[0] for o in others)
        if kind == "where":
            st[kind, f"n, {'another' if clash else 'no other'} place starts with the same word"] += 1
        else:  # where the right sentence stands among the 'has a' sentences
            has = re.findall(r" has an? \w+ (\w+)\.", passage)
            st[kind, f"n, the sentence is {'the last' if has[-1] == x else 'the first' if has[0] == x else 'a middle one'} of its kind"] += 1
        bad = [i for i, (a, b) in enumerate(zip(want, got)) if a != b]
        if not bad:
            continue
        st[kind, "wrong"] += 1
        i = bad[0]
        words = " ".join(others).split()
        st[kind, f"first wrong token is answer token {i + 1} of {len(want)}"] += 1
        st[kind, "said instead: a word of another such sentence" if got[i] in words else "said instead: something else"] += 1
        if kind == "where":
            same = sum(o.split()[0] == answer.split()[0] for o in others)
            st[kind, f"wrong, and {'another' if same else 'no other'} place starts with the same word"] += 1
        if kind != "where":
            st[kind, f"wrong, the sentence is {'the last' if has[-1] == x else 'the first' if has[0] == x else 'a middle one'} of its kind"] += 1
        if shown[kind] < 5:
            shown[kind] += 1
            print(f"  [{kind}] {prompt}  want {' '.join(want)!r}  got {' '.join(got)!r}")
for kind in sorted({k for k, _ in st}):
    print(kind, {k: v for (kk, k), v in sorted(st.items()) if kk == kind})
