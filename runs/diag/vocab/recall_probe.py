"""Not in Gemini Neon's measurements, and not in mine of 11:50 (note N262): is an unseen word that the user asks the
model to remember given back exactly, at once (same window) and after more than 256 tokens of other turns (through
the overlay)? The unseen words get  |s| * (a * s^ + sqrt(1 - a^2) * u^)  as in alpha_probe.py. Nothing trained.

    cd runs/diag/code-nh && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=.:../bench \
        ../../../.venv/bin/python -B ../vocab/recall_probe.py ../../exp-mxh-dn-g0/model.pt
"""
import sys

import torch

from common import load_model
from slm.harness import MemFS, Stream, run
from slm.model import grow

PAIRS = [("exceptional", "amazing"), ("marvelous", "wonderful"), ("incorporate", "add"), ("sandra", "mary"),
         ("felicia", "lily"), ("gazebo", "shed"), ("vermilion", "red"), ("crimson", "pink"), ("journeyed", "went"),
         ("feline", "cat"), ("canine", "dog"), ("physician", "doctor"), ("vessel", "boat"), ("cottage", "house"),
         ("abysmal", "terrible"), ("discard", "throw")]
WHO = "lacey hal lulu fay kim mia sue bob wes cal tom max leo sally eric sid".split()
FILL = [f"say cup if {30 + 3 * i} > {4 + i} else juice" if i % 2 else f"bob > wes. wes > cal. who is the biggest of all?" for i in range(22)]

base = load_model(sys.argv[1])
model = grow(base, [n for n, _ in PAIRS]).eval()
ids = {w: model.tok.words.index(w) for pair in PAIRS for w in pair}
had, drawn = base.vocab.detach().clone(), model.vocab.detach().clone()
print("tokens of the turns between remembering and asking:", sum(len(model.tok.enc(f)) + 5 for f in FILL))


def setup(a):
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, s in PAIRS:
            v = had[ids[s]]
            u = torch.randn(v.shape, generator=g)
            u = u - (u @ v) / (v @ v) * v
            model.vocab[ids[n]] = v.norm() * (a * v / v.norm() + (1 - a * a) ** 0.5 * u / u.norm()) if a is not None else drawn[ids[n]]
    model._table.clear()


@torch.no_grad()
def ask(tag, swap=False):
    out = []
    for far in (False, True):
        words = [(s if swap else n) for n, s in PAIRS]
        streams = [Stream(MemFS(), {}, model.tok, max_gen=12) for _ in words]
        state = model.init_state(len(words), "cpu")
        turns = [[f"Remember that {p} color is {x}" for p, x in zip(WHO, words)]]
        turns += [[f] * len(words) for f in FILL] if far else []
        turns += [[f"so, what is {p} color again?" for p in WHO]]
        fill_ok = 0
        for k, turn in enumerate(turns):
            for st, t in zip(streams, turn):
                st.user(t)
            run(model, streams, state)
            if 0 < k < len(turns) - 1:
                fill_ok += sum(model.tok.dec(st.answer).strip() in ("cup", "bob") for st in streams)
        got = [model.tok.dec(st.answer).strip() for st in streams]
        hit = sum(g == x for g, x in zip(got, words))
        eg = [f"{x} -> {g}" for g, x in zip(got, words) if g != x][:4]
        out.append(f"{'past the window' if far else 'at once'} {hit:2}/{len(words)}" + (f" (the turns between: {fill_ok}/{len(FILL) * len(words)} right)" if far else "") + f" {eg}")
    print(f"{tag:>12}  " + "  |  ".join(out), flush=True)


setup(None)
ask("known words", swap=True)
ask("grow's draw")
for a in (0.0, 0.5, 0.85, 0.95):
    setup(a)
    ask(f"a = {a}")
