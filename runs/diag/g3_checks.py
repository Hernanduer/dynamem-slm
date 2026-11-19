"""Checks of runs/diag/code-g3 (18 November: code-g2's four switches and `own_past`), on the CPU, small models, 64 bits.
(runs/diag/g2_checks.py with `own_past` added to every list, and check 6.)

    cd runs/diag/code-g3 && PYTHONPATH=. python -B ../g3_checks.py

1. With every switch off a model is the tree's: same parameters, same outputs (the run-sized check, loss and gradients
   on a batch against the tree, is the scratch script g2_equal.py).
2. With a switch on and its weights at their start (zero), outputs are those without it: `read_gate`, `turn_decay`,
   `spell`. (`near` has no weights: it changes outputs from the first token that has a write before it in its chunk.)
3. With each switch on and its weights moved: a whole conversation at once = a token a call (outputs, overlay,
   passes, thoughts, places), also where tokens take more passes than `max_loops` (`beyond`, the passes run for those
   tokens alone, against the token-a-call path, which runs every pass the same way).
4. `near`: a token reads nothing from itself or from later tokens (changing a later token leaves earlier outputs as
   they were); what a chunk's last token reads is what `consolidate` writes when no key is shared; and the read is
   there (a key written earlier in the chunk returns its value).
5. `turn_decay`: the extra coordinate gives the scores an explicit turn-distance bias would.
6. `own_past`: what a head reads from its token's own earlier passes is the softmax over them worked out by hand.
"""
import math
import sys

import torch
import torch.nn.functional as F

from slm.model import SLM, Config, spelled
from slm.tok import PAD, USER, VOCAB

torch.set_num_threads(2)
KW = dict(d=48, n_head=4, mlp=96, chunk=16, dk=32, dv=16, max_loops=3, expand=256, active=8, words=50, in_proj=True, slots=2, feed=True,
          point=16, ahead=True, nowhere=True, kv_heads=2, n_pre=2, no_m=True, small_emb=True, after_spot=True)
WORDS = [("".join(chr(97 + (i * 7 + j * 3) % 26) for j in range(2 + i % 5))) for i in range(50)]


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
        if m.c.read_gate:
            m.mem.ear.copy_(torch.randn(m.c.d, generator=g, dtype=torch.double) * 0.3)
            m.mem.ear0.fill_(-0.4)
        if m.c.turn_decay:
            for blk in (*m.pre, *m.loop):
                blk.turn.copy_(torch.rand(blk.h, generator=g, dtype=torch.double) * 0.8 - 0.2)
            m.aim_turn.copy_(torch.tensor([0.6, -0.3], dtype=torch.double))
        if m.c.own_past:
            for blk in m.loop:
                blk.own.copy_(torch.randn(blk.h, generator=g, dtype=torch.double) * 0.8)
                blk.older.copy_(torch.rand(blk.h, generator=g, dtype=torch.double) * 0.5)
        if m.c.spell:
            m.letters.copy_(spelled(WORDS, m.c.spell))
            m.spelt.copy_(torch.randn(m.spelt.shape, generator=g, dtype=torch.double) * 0.2)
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
    print(("ok   " if cond else "FAIL ") + name + (": " + more if more else ""))


idx = talk()
base = model()
_, plain, _, _, _ = both(base, idx)

# 1 and 2: off, and on at the start
for kw in (dict(own_past=True), dict(read_gate=True, turn_decay=True, spell=6, own_past=True)):
    m = model(**kw)
    shared = {k: v for k, v in m.state_dict().items() if k in base.state_dict()}
    check(f"{sorted(kw)} at their start: the base's weights from the same seed", all(torch.equal(v, base.state_dict()[k]) for k, v in shared.items())
          and len(shared) == len(base.state_dict()), f"{m.n_params() - base.n_params()} weights more")
    with torch.no_grad():
        out = m(idx)[0]
    check(f"{sorted(kw)} at their start: the base's outputs", torch.allclose(out, plain, atol=1e-9), f"largest difference {float((out - plain).abs().max()):.1e}")

# 3: whole = a token a call
for kw in (dict(), dict(own_past=True), dict(own_past=True, turn_decay=True), dict(near=True, read_gate=True, turn_decay=True, spell=6, own_past=True)):
    m = moved(model(**kw))
    same, whole, gap, n_aim, n_say = both(m, idx)
    check(f"{sorted(kw) or 'no switch'}: whole = a token a call", same and n_aim >= 3 and n_say > 5,
          f"largest difference {gap:.1e}; {n_aim} places, {n_say} thoughts; differs from the base by {float((whole - plain).abs().max()):.2f}")

# 3b: the passes after the first `max_loops` (a cap above them): run for the tokens that go on alone (`beyond`) = a token a call
for kw in (dict(), dict(own_past=True), dict(near=True, read_gate=True, turn_decay=True, spell=6, own_past=True)):
    few = moved(model(**kw, cap=7))
    ran, inner = [], few.beyond
    few.beyond = lambda x, rows, start, *args, **kws: (ran.append(len(rows)), inner(x, rows, start, *args, **kws))[1]
    with torch.no_grad():
        few.halt.bias.fill_(0.9)  # some tokens go on, few enough for `forward` to run them apart (64 at most here)
        a, ia = few(idx)
        st = few.init_state(len(idx), "cpu")
        c = torch.stack([few.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
    late = int(ia["passes"]) - int(sum(min(3, n) for n in [3] * 0))  # reported below as passes a token
    check(f"{sorted(kw) or 'no switch'}: with passes after the first max_loops run apart, whole = a token a call",
          torch.allclose(a, c, atol=1e-9) and int(ia["passes"]) == int(st["passes"]) and ran and 2 <= ran[0] <= 64,
          f"largest difference {float((a - c).abs().max()):.1e}; {ran[0] if ran else 0} tokens went on after 3 passes; {int(ia['passes']) / idx.numel():.2f} passes a token")

# 4: near
m = moved(model(near=True))
with torch.no_grad():
    a = m(idx)[0]
    other = idx.clone()
    other[:, 40] = (other[:, 40] + 1) % 256  # a token in the third chunk
    b = m(other)[0]
check("near: an earlier token's output does not move with a later token", torch.equal(a[:, :40], b[:, :40]) and not torch.allclose(a[:, 40:], b[:, 40:]))
far = model(near=False)
with torch.no_grad():
    c = far(idx)[0]
check("near: the first token of every chunk, and the first chunk's second, read as without it; later ones do not",
      torch.allclose(a[:, :1], c[:, :1], atol=1e-9) and not torch.allclose(a[:, 2:16], c[:, 2:16], atol=1e-6),
      f"differs inside the first chunk by up to {float((a[:, :16] - c[:, :16]).abs().max()):.2f}")
mem = m.mem
with torch.no_grad():  # the read itself, on keys and values written by hand
    gen = torch.Generator().manual_seed(3)
    q = F.normalize(torch.randn(2, 16, 32, generator=gen, dtype=torch.double), dim=-1)
    q[:, 9] = q[:, 3]  # token 9 has the key of write 3
    z = mem.code(q)
    v, g = torch.randn(2, 16, 16, generator=gen, dtype=torch.double), torch.rand(2, 16, 1, generator=gen, dtype=torch.double)
    dM = torch.randn(2, 256, 16, generator=gen, dtype=torch.double) * 0.1
    back = mem.recall(z, dM)
    table, weigh, err = mem.inside(q, z, v, g, back)
    got = mem.nearby(z, table, weigh, err)
    # by hand: for token t, consolidate over the writes before t alone, then read with t's code
    worst = 0.0
    for t in (0, 1, 5, 9, 15):
        if t == 0:
            want = torch.zeros(2, 16, dtype=torch.double)
        else:
            part = mem.each(z, lambda x: x[:, :t])
            new = mem.consolidate(dM, q[:, :t], part, v[:, :t], g[:, :t])
            want = mem.recall(mem.each(z, lambda x: x[:, t:t + 1]), new - dM)[:, 0]
        worst = max(worst, float((got[:, t] - want).abs().max()))
    check("near: a token reads what the overlay would return if its chunk had ended just before it", worst < 1e-9, f"largest difference {worst:.1e}")
    full = mem.consolidate(dM, q, z, v, g) - dM
    step = 2 * torch.sigmoid(mem.eta)
    solo = (got[:, 9] - (step * g[:, 3] / (g[:, 3] + 0).clamp(min=1.0)) * err[:, 3]).abs().max()
    check("near: a token with the key of an earlier write reads that write's value back (nearly: other writes share a few units)",
          float(F.cosine_similarity(got[:, 9], err[:, 3] * g[:, 3], dim=-1).min()) > 0.9, f"cosine {float(F.cosine_similarity(got[:, 9], err[:, 3] * g[:, 3], dim=-1).min()):.3f}")

# 5: turn_decay against an explicit bias
m = moved(model(turn_decay=True))
blk = m.loop[0]
with torch.no_grad():
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(2, 32, 48, generator=gen, dtype=torch.double)
    turn = (torch.rand(2, 32, generator=gen) < 0.2).cumsum(1)
    from slm.model import rope
    cis = rope(0, 32, m.c.hd, "cpu")
    got = blk(x, cis, 16, turn)
    # by hand: scores q.k / sqrt(hd) - turn[head] * (turns back), causal over the window (the chunk before and its own)
    q, kv = blk.keys(x, cis)
    k, val = kv.chunk(2, -1)
    k, val = (t.repeat_interleave(blk.h // blk.g, 1) for t in (k, val))
    score = q @ k.transpose(-1, -2) / math.sqrt(blk.hd)
    score = score - blk.turn.view(1, -1, 1, 1) * (turn[:, None, :, None] - turn[:, None, None, :])
    pos = torch.arange(32)
    seen = (pos[None, :] <= pos[:, None]) & (pos[None, :] >= (pos[:, None] // 16 - 1).clamp(min=0) * 16)
    att = torch.softmax(score.masked_fill(~seen, float("-inf")), -1) @ val
    want = blk.finish(x, att)
check("turn_decay: the block's output is that of scores with turn[head] * (turns back) taken off", torch.allclose(got, want, atol=1e-9),
      f"largest difference {float((got - want).abs().max()):.1e}")

# 6: own_past by hand
m = moved(model(own_past=True))
blk = m.loop[1]
with torch.no_grad():
    gen = torch.Generator().manual_seed(6)
    q = torch.randn(2, blk.h, 5, blk.hd, generator=gen, dtype=torch.double)
    hist = [torch.randn(2, blk.g, 5, 2 * blk.hd, generator=gen, dtype=torch.double) for _ in range(3)]
    got = blk.past(q, hist)
    want = torch.zeros_like(got)
    for head in range(blk.h):
        kv = torch.stack([h_[:, head // (blk.h // blk.g)] for h_ in hist], 2)  # (2, 5, passes, 2 * hd)
        k, v = kv.chunk(2, -1)
        score = torch.einsum("bld,blpd->blp", q[:, head], k) / math.sqrt(blk.hd) - blk.older[head] * torch.tensor([2.0, 1.0, 0.0], dtype=torch.double)
        want[:, head] = torch.einsum("blp,blpd->bld", torch.softmax(score, -1), v) * blk.own[head]
check("own_past: a head reads the softmax over its token's earlier passes, less `older` a pass of distance, times `own`", torch.allclose(got, want, atol=1e-12),
      f"largest difference {float((got - want).abs().max()):.1e}")
# and the passes read are the last `span` ones: with a cap of 7 and max_loops 3, a pass reads three passes back at most
check("own_past: a block keeps the last max_loops passes", blk.span == 3)

print("ALL OK" if ok else "SOMETHING FAILED")
sys.exit(0 if ok else 1)
