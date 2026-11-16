"""Passage questions answered with a name: what each pass says at the first answer token, what is said for the
name, and what the wrong answers are. argv: checkpoint [conversations]"""
import random, re, sys
from collections import Counter
import torch, torch.nn.functional as F
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import t_passage

model = load(sys.argv[1], "cpu")
tok, R, n_convs = model.tok, model.c.max_loops, int(sys.argv[2]) if len(sys.argv) > 2 else 40
st, wrong, shown = Counter(), Counter(), 0
for c in range(n_convs):
    s, rows = Script(random.Random(f"who-{c}"), model.c.chunk, tok), []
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
        h, stop, ran, table = model(idx, thr=1.0, deep=True)     # every pass forced
        g, _, gran, _ = model(idx, thr=0.5, deep=True)           # the gate deciding
    for j, (prompt, answer) in enumerate(rows, 1):
        m = re.search(r"[Ww]ho (has the \w+|likes \w+)\?$", prompt)
        about = re.search(r"[Tt]ell me about the (\w+)\.$", prompt)
        if about and not answer.startswith("The "):
            kind = "about, likes" if " likes " in answer else "about, has"
            m = about
        elif not m:
            continue
        else:
            kind = "who has" if "has" in m.group(1) else "who likes"
        if " gave the " in prompt and kind == "who has" and m.group(1).split()[-1] in prompt.split(" gave the ")[1]:
            kind += ", after a gave"
        pos = ((mask[0] > 0) & (turn[0] == j)).nonzero()[0, 0].item() - 1   # predicts <cap>
        name = tok.enc(answer)[1]
        said = [F.linear(h[r, 0, pos], table).argmax().item() for r in range(R)]
        final = F.linear(g[-1, 0, pos + 1], table).argmax().item()          # the name, gate deciding
        people = {tok.enc(w.lower())[0] for w in re.findall(r"[A-Z][a-z]+", prompt) if w not in ("The", "Who", "Does", "Is", "What", "Where")}
        rivals = len(re.findall(r" likes " if "likes" in kind else r" has an? ", prompt)) + (1 if kind == "about, likes" else 0)
        first = prompt.index(answer) < 3  # the answer is the first word of the passage
        for key in (f"  {kind.split(',')[0]}: {min(rivals, 3)}{'+' if rivals >= 3 else ''} such sentences", f"  {kind.split(',')[0]}: answer in sentence {min(len(prompt[:prompt.index(answer)].split('. ')), 4)}"):
            st[key, "n"] += 1
            st[key, "name right"] += final == name
            st[key, "first thought is the name"] += said[0] == name
        st[kind, "n"] += 1
        st[kind, "thought names it"] += name in said[:3]
        st[kind, "first thought is the name"] += said[0] == name
        st[kind, "name right"] += final == name
        st[kind, "passes at <cap>"] += gran[:, 0, pos].sum().item()
        st[kind, "passes at name"] += gran[:, 0, pos + 1].sum().item()
        if final != name:
            # where the wrong name stands in the passage, relative to the right one
            sents = prompt.split(". ")
            idx_of = lambda t: next((i for i, sn in enumerate(sents[:-1]) if tok.dec([t]).strip() in sn.lower().split()), None)
            a, b = idx_of(name), idx_of(final)
            wrong[kind, "another person" if final in people else "not a person", "said in the thought too" if final in said[:3] else "thought was right" if name in said[:3] else "thought other"] += 1
            wrong[kind, "wrong one is: " + ("n/a" if a is None or b is None else "the sentence before" if b == a - 1 else "the sentence after" if b == a + 1 else "earlier" if b < a else "later" if b > a else "same sentence")] += 1
            if shown < 6:
                shown += 1
                print(f"[{kind}] {prompt}\n   want {answer}, said {tok.dec([final]).strip()!r}; passes say " + " ".join(repr(tok.dec([t], specials=False).strip()) for t in said[:4]))
for kind in sorted({k for k, _ in st}):
    n = st[kind, "n"]
    print(f"{kind:34s} n {n:4d} | name right {st[kind, 'name right'] / n:6.1%} | first thought is the name {st[kind, 'first thought is the name'] / n:6.1%} | a thought names it {st[kind, 'thought names it'] / n:6.1%} | passes at <cap> {st[kind, 'passes at <cap>'] / n:.2f}, at the name {st[kind, 'passes at name'] / n:.2f}")
for k, v in sorted(wrong.items()):
    print("  ", *k, v)
