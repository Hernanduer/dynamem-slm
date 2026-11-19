"""Checks of runs/diag/code-n3 (18 November, evening: code-n2's switches for the ideas of a review, and two more:
`anchor` and `halt_delta`), on the CPU, small models, 64 bits. runs/diag/n2_checks.py with the two added to every list.

    cd runs/diag/code-lg6 && PYTHONPATH=. python -B ../n2_checks.py dump FILE     the base's outputs, from the code before
    cd runs/diag/code-n3  && PYTHONPATH=. python -B ../n3_checks.py FILE

6. `anchor` and `halt_delta` at their start leave the outputs as they were (d weights each); moved, a whole conversation
   = a token a call, also past `max_loops`; and each does what it says (the stop gate's logit moves by the pass's
   change of state times its weights; a later pass's input is the state, the pass vector and the prelude's state
   times the anchor).

1. With every switch off the model is the base's: the same parameters from the same seed and the same outputs as the
   code before the switches gives (FILE).
2. `key_bias`, `ortho_end`, `iso` and `wcost` at their start leave the outputs as they were; the weights each switch adds.
3. With each switch on and its weights moved: a whole conversation at once = a token a call (outputs, overlay,
   passes, thoughts, places), also with the read inside a chunk, and where tokens go past `max_loops` (`beyond`).
4. `dead_gate`: a write gate under the threshold is exactly 0, one above it is rescaled; `ortho_r`: the rows of a block
   are at right angles; `qk_norm`: a query and a key score by their directions (scaling the block's input changes nothing
   the norm before it does not already remove; the highest score two heads can start with is QK_TOP).
5. `iso`: the loss grows by `iso` times a term that is near 0 for queries spread evenly and large for queries that
   share a direction, and its gradient reaches the query's weights.
"""
import math
import sys

import torch
import torch.nn.functional as F

from slm.model import SLM, Config
from slm.tok import PAD, USER, VOCAB

torch.set_num_threads(2)
KW = dict(d=48, n_head=4, mlp=96, chunk=16, dk=32, dv=16, max_loops=3, expand=256, active=8, words=50, in_proj=True, slots=2, feed=True,
          point=16, ahead=True, nowhere=True, kv_heads=2, n_pre=2, no_m=True, small_emb=True, after_spot=True)


def model(seed=4, **kw):
    torch.manual_seed(seed)
    m = SLM(Config(**{**KW, **kw})).double().eval()
    with torch.no_grad():
        m.halt.weight.normal_(std=0.5)
        m.halt.bias.zero_()
        m.mem.o.weight.mul_(20)
        m.passes.normal_(std=0.03)
        m.says.weight.normal_(std=0.5)
        m.says.bias.fill_(-0.3)
        m.says.bias[-1] = 1.0
        m.fed.normal_(std=0.5)
        m.aimed.normal_(std=0.5)
        m.after.weight.normal_(std=0.3)
        m.none.normal_(std=0.3)
        m.mem.gate.bias.fill_(1.0)  # most tokens write
    return m


def moved(m):
    """The switches' own weights away from their start."""
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        if m.c.qk_norm:
            for blk in (*m.pre, *m.loop):
                blk.gq.copy_(0.6 + torch.rand(blk.hd, generator=g, dtype=torch.double))
                blk.gk.copy_(0.6 + torch.rand(blk.hd, generator=g, dtype=torch.double))
            m.aim_gain.copy_(0.6 + torch.rand(m.c.point, generator=g, dtype=torch.double))
            m.spot_gain.copy_(0.6 + torch.rand(m.c.point, generator=g, dtype=torch.double))
            m.aim_scale.fill_(math.log(3.0))
        if m.c.key_bias:
            m.mem.qb.copy_(torch.randn(m.c.dk, generator=g, dtype=torch.double) * 0.3)
        if m.c.anchor:
            m.anchor.copy_(torch.randn(m.c.d, generator=g, dtype=torch.double) * 0.3)
        if m.c.halt_delta:
            m.halt_d.copy_(torch.randn(m.c.d, generator=g, dtype=torch.double) * 0.5)
    return m


def talk(B=3, T=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.where(torch.rand(B, T, generator=g) < 0.3, VOCAB + torch.randint(0, 50, (B, T), generator=g), torch.randint(0, 256, (B, T), generator=g))
    idx[torch.rand(B, T, generator=g) < 0.12] = USER  # turns, some of them short
    idx[:, 0] = USER
    return idx


def both(m, idx):
    """-> the whole-conversation outputs and what a token a call gives, with their overlays, passes, thoughts and places."""
    said, heard, aimed, pointed = [], [], [], []
    with torch.no_grad():
        whole, info = m(idx, said=said, aimed=aimed)
        st = m.init_state(len(idx), "cpu")
        stepped = torch.stack([m.step(idx[:, t], st, said=heard, aimed=pointed) for t in range(idx.shape[1])], 1)
    aimed, said, T = torch.stack(aimed), torch.stack(said), idx.shape[1]
    same = (torch.allclose(whole, stepped, atol=1e-9) and torch.allclose(info["dM"], st["dM"], atol=1e-9) and info["passes"] == st["passes"]
            and torch.equal(aimed, torch.cat([torch.stack(pointed[t * len(aimed):(t + 1) * len(aimed)]) for t in range(T)], 2))
            and torch.equal(said, torch.cat([torch.stack(heard[t * len(said):(t + 1) * len(said)]) for t in range(T)], 2)))
    return same, whole, float((whole - stepped).abs().max()), int((aimed[..., 0] >= 0).sum()), int((said[..., 0] >= 0).sum())


ok = True


def check(name, cond, more=""):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name + (": " + more if more else ""), flush=True)


idx = talk()
base = model()
_, plain, _, _, _ = both(base, idx)
if sys.argv[1] == "dump":
    torch.save({"plain": plain, "keys": sorted(base.state_dict()), "n": base.n_params()}, sys.argv[2])
    print("the base's outputs written:", sys.argv[2], tuple(plain.shape), base.n_params(), "weights")
    sys.exit(0)
before = torch.load(sys.argv[1])

# 1: off
check("every switch off: the outputs of the code before the switches", torch.equal(plain, before["plain"]) and sorted(base.state_dict()) == before["keys"]
      and base.n_params() == before["n"], f"largest difference {float((plain - before['plain']).abs().max()):.1e}; {base.n_params()} weights")

# 2: at their start, and the weights
for kw, more in ((dict(key_bias=True), KW["dk"]), (dict(ortho_end=True), 0), (dict(iso=0.1, wcost=0.01), 0), (dict(anchor=True), KW["d"]), (dict(halt_delta=True), KW["d"]),
                 (dict(anchor=True, halt_delta=True), 2 * KW["d"])):
    m = model(**kw)
    with torch.no_grad():
        if kw.get("ortho_end"):
            m.aimed.zero_()
            ref = model()
            ref.aimed.zero_()
            want = ref(idx)[0]
        else:
            want = plain
        out = m(idx)[0]
    check(f"{sorted(kw)} at the start: the base's outputs, {more} weights more", torch.allclose(out, want, atol=1e-9) and m.n_params() - base.n_params() == more,
          f"largest difference {float((out - want).abs().max()):.1e}; {m.n_params() - base.n_params()} weights more")
m = model(qk_norm=True)
blocks = len(m.pre) + len(m.loop)
check("qk_norm: 2 * hd weights a block, 2 * point + 1 for the pointer", m.n_params() - base.n_params() == blocks * 2 * m.pre[0].hd + 2 * m.c.point + 1,
      f"{m.n_params() - base.n_params()} weights more for {blocks} blocks of heads {m.pre[0].hd} wide and a pointer {m.c.point} wide")
for kw in (dict(ortho_r=True), dict(dead_gate=0.1)):
    check(f"{sorted(kw)}: no weights", model(**kw).n_params() == base.n_params())

# 3: whole = a token a call
ALL = dict(qk_norm=True, ortho_end=True, key_bias=True, ortho_r=True, dead_gate=0.1, iso=0.1, wcost=0.01, anchor=True, halt_delta=True)
for kw in (dict(qk_norm=True), dict(ortho_end=True), dict(key_bias=True, ortho_r=True, dead_gate=0.1), dict(anchor=True), dict(halt_delta=True),
           dict(anchor=True, halt_delta=True, near=True), ALL, dict(**ALL, near=True)):
    m = moved(model(**kw))
    same, whole, gap, n_aim, n_say = both(m, idx)
    check(f"{sorted(kw)}: whole = a token a call", same and n_aim >= 3 and n_say > 5,
          f"largest difference {gap:.1e}; {n_aim} places, {n_say} thoughts; differs from the base by {float((whole - plain).abs().max()):.2f}")
for kw in (dict(qk_norm=True, ortho_end=True), dict(anchor=True), dict(halt_delta=True), dict(**ALL, near=True)):  # (the two together: in ALL; alone, no token of this seed goes on)
    few = moved(model(**kw, cap=7))
    ran, inner = [], few.beyond
    few.beyond = lambda x, rows, start, *args, **kws: (ran.append(len(rows)), inner(x, rows, start, *args, **kws))[1]
    with torch.no_grad():
        few.halt.bias.fill_(0.9)  # some tokens go on, few enough for `forward` to run them apart (64 at most here)
        a, ia = few(idx)
        st = few.init_state(len(idx), "cpu")
        c = torch.stack([few.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
    check(f"{sorted(kw)}: with passes after the first max_loops run apart, whole = a token a call",
          torch.allclose(a, c, atol=1e-9) and int(ia["passes"]) == int(st["passes"]) and ran and 2 <= ran[0] <= 64,
          f"largest difference {float((a - c).abs().max()):.1e}; {ran[0] if ran else 0} tokens went on after 3 passes; {int(ia['passes']) / idx.numel():.2f} passes a token")

# 4: each switch does what it says
m = model(dead_gate=0.1)
h = torch.randn(2, 40, KW["d"], dtype=torch.double) * 3
with torch.no_grad():
    m.mem.gate.bias.fill_(-2.0)
    raw = torch.sigmoid(m.mem.gate(h))[..., 0]
    g = m.mem.record(h, torch.ones(2, 40, dtype=torch.bool))[1][..., 0]
check("dead_gate: under the threshold exactly shut, above it rescaled", bool((g[raw < 0.1] == 0).all()) and torch.allclose(g[raw >= 0.1], (raw[raw >= 0.1] - 0.1) / 0.9)
      and 0 < int((raw < 0.1).sum()) < raw.numel(), f"{int((raw < 0.1).sum())} of {raw.numel()} gates shut")
m = model(ortho_r=True)
R, dk = m.mem.R, KW["dk"]
gram = R[:dk] @ R[:dk].T
other = model().mem.R
check("ortho_r: the rows of a block are at right angles, the rows are unit rows, and they are kept with the model",
      torch.allclose(gram, torch.eye(dk, dtype=gram.dtype), atol=1e-5) and torch.allclose(R.norm(dim=-1), torch.ones(len(R), dtype=R.dtype), atol=1e-6)
      and "mem.R" in m.state_dict() and "mem.R" not in base.state_dict() and R.shape == other.shape,
      f"largest off-diagonal in a block {float((gram - torch.eye(dk, dtype=gram.dtype)).abs().max()):.1e}; the independent rows': {float((other[:dk] @ other[:dk].T - torch.eye(dk, dtype=other.dtype)).abs().max()):.2f}")
m = moved(model(qk_norm=True))
blk = m.loop[0]
x = torch.randn(2, 16, KW["d"], dtype=torch.double)
from slm.model import QK_TOP, rope
cis = rope(0, 16, blk.hd, "cpu")
with torch.no_grad():
    q, kv = blk.keys(x, cis)
    k = kv[..., :blk.hd]
    raw = blk.qkv(blk.n1(x)).view(2, 16, blk.h + 2 * blk.g, blk.hd)
    q_hand = F.rms_norm(raw[:, :, :blk.h], (blk.hd,), eps=1e-6) * blk.gq   # before its turn by the position's angle, which keeps its length
    k_hand = F.rms_norm(raw[:, :, blk.h:blk.h + blk.g], (blk.hd,), eps=1e-6) * blk.gk
    fresh = model(qk_norm=True).loop[0]
    q0, kv0 = fresh.keys(x, cis)
    top = (q0.norm(dim=-1).max() * kv0[..., :blk.hd].norm(dim=-1).max() / math.sqrt(blk.hd)).item()
    plain_q = model().loop[0].keys(x, cis)[0]
check("qk_norm: a query and a key leave `keys` as long as the normed vector times its gains is; two fresh heads score QK_TOP at most",
      torch.allclose(q.norm(dim=-1).transpose(1, 2), q_hand.norm(dim=-1), atol=1e-9) and torch.allclose(k.norm(dim=-1).transpose(1, 2), k_hand.norm(dim=-1), atol=1e-9)
      and QK_TOP - 0.01 < top <= QK_TOP,  # (the norm's own small constant keeps it a hair under)
      f"the highest score of two fresh heads {top:.3f} (QK_TOP {QK_TOP}); a query's length without the norm {float(plain_q.norm(dim=-1).min()):.2f}-{float(plain_q.norm(dim=-1).max()):.2f}, "
      f"with it {float(q0.norm(dim=-1).min()):.2f}-{float(q0.norm(dim=-1).max()):.2f}")

# 5: iso
torch.manual_seed(0)
m = moved(model(iso=0.1)).train()
plainer = moved(model()).train()
weight, think = torch.ones(idx.shape, dtype=torch.double), torch.ones(idx.shape, dtype=torch.bool)
torch.manual_seed(1)
with_term = m.loss(idx, weight, think, p_seq=1.0)[0]
torch.manual_seed(1)
without = plainer.loss(idx, weight, think, p_seq=1.0)[0]
with_term.backward()
spread = float(with_term.detach() - without.detach()) / 0.1
dk = KW["dk"]
even = F.normalize(torch.randn(20000, dk, dtype=torch.double), dim=-1)
alike = F.normalize(even + 3 * torch.randn(1, dk, dtype=torch.double), dim=-1)
term = lambda q: float(dk * q.mean(0).pow(2).sum() + (dk * (q.T @ q) / len(q) - torch.eye(dk, dtype=q.dtype)).pow(2).sum() / dk)
check("iso: the loss is the plain loss + iso * the spread term; the term is near 0 for even queries and large for queries that share a direction; its gradient reaches the query",
      spread > 0 and term(even) < 0.02 and term(alike) > 5 and m.mem.q.weight.grad is not None and float(m.mem.q.weight.grad.abs().sum()) > 0,
      f"the term on this model's queries {spread:.2f}; on 20,000 even queries {term(even):.4f}; on queries sharing a direction {term(alike):.1f}")
# 6: the two holds on the loop do what they say
m = moved(model(anchor=True, halt_delta=True))
start = torch.randn(2, 5, KW["d"], dtype=torch.double)
h, before = torch.randn(2, 5, KW["d"], dtype=torch.double), torch.randn(2, 5, KW["d"], dtype=torch.double)
with torch.no_grad():
    lift0, lift2, lift9 = m.lifted(0, start), m.lifted(2, start), m.lifted(9, start)
    stop = m.stops(h, before)
check("anchor: the first pass is given its pass vector alone, a later one the prelude's state times the anchor as well (past max_loops: the last pass vector)",
      torch.equal(lift0, m.passes[0]) and torch.allclose(lift2, m.passes[2] + m.anchor * start) and torch.allclose(lift9, m.passes[-1] + m.anchor * start))
check("halt_delta: the stop gate's logit is the plain gate's and the pass's change of state times its weights; no change, the plain gate's",
      torch.allclose(stop, m.halt(h).squeeze(-1) + ((h - before) * m.halt_d).sum(-1)) and torch.equal(m.stops(h, h), m.halt(h).squeeze(-1)))
print("ALL OK" if ok else "SOME FAILED")
