"""`chain_and` questions, the model's own thoughts and places: right when the answer is read at each pass with every
position running every pass, and with the gate deciding. By the answer. CPU. argv: checkpoint [conversations]."""
import random, sys
import torch
from hops import score
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import both, say
model = load(sys.argv[1], "cpu")
many = int(sys.argv[2]) if len(sys.argv) > 2 else 20
tok, scripts, labels, asked = model.tok, [], [], []
for i in range(many):
    s, row = Script(random.Random(f"hops-chain_and-{i}"), model.c.chunk, tok), []
    while True:
        prompt, answer, kind, path, met = both(s.w)
        if s.n + len(tok.enc(prompt)) + len(tok.enc(answer)) + 3 > 1024:
            break
        s.turn("chain_and", prompt, say(answer))
        asked.append((answer, len(path)))
        row.append(len(asked) - 1)
    scripts.append(s.conv()); labels.append(row)
with torch.no_grad():
    sc = score(model, as_tensor(scripts, 1024, model.c.chunk), labels, batch=6)
R = model.c.max_loops
print(f"{sys.argv[1]}: {len(asked)} questions; right when read at each pass (every pass run), then with the gate")
print(f"  {'':28s}{'n':>5s}" + "".join(f"{'pass ' + str(r + 1):>8s}" for r in range(R)) + f"{'gate':>8s}{'passes':>8s}")
for title, which in (("yes", lambda a, n: a == "yes"), ("yes, a chain of 1-2 steps", lambda a, n: a == "yes" and n <= 2), ("yes, 3-4 steps", lambda a, n: a == "yes" and 3 <= n <= 4),
                     ("yes, 5-7 steps", lambda a, n: a == "yes" and n >= 5), ("no", lambda a, n: a == "no")):
    mine = [i for i, (a, n) in enumerate(asked) if which(a, n)]
    if mine:
        print(f"  {title:28s}{len(mine):5d}" + "".join(f"{sum(sc[i, r] for i in mine) / len(mine):8.1%}" for r in range(R))
              + f"{sum(sc[i, 'gate'] for i in mine) / len(mine):8.1%}{sum(sc[i, 'passes'] for i in mine) / len(mine):8.2f}")
