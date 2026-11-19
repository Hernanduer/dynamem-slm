"""Checks of runs/diag/code-o2 (18 November, evening), on the CPU, small models, 64 bits. code-o2 is code-o1 with one
switch kept with the model, from a review of the model's speed (docs/reviews/2026-11-18-model-performance-opus.md, A2):

    block_keys   a key code keeps the strongest unit of each of `active` blocks of key units, not the `active`
                 strongest of all (`Overlay.code`); no weights

    cd runs/diag/code-o2 && PYTHONPATH=. python -B ../o1_checks.py FILE     off: the code before (FILE from code-lg6, see o1_checks.py)
    cd runs/diag/code-o2 && PYTHONPATH=. python -B ../o2_checks.py

1. The switch adds no weights, and changes the outputs.
2. The code is what it says: one unit of each block, the block's strongest; its weight the height above the block's
   runner-up, the weights of a code of length one.
3. Its gradient (`_Top`, which reads the chosen rows alone) is the gradient of the same written out plainly.
4. A whole conversation at once = a token a call (outputs, overlay, passes, thoughts, places), also with the read
   inside a chunk and where tokens go on past `max_loops`.
5. A training step runs and reaches the memory's query weights."""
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
    return same, whole, float((whole - stepped).abs().max()), int((aimed[..., 0] >= 0).sum()), int((said[..., 0] >= 0).sum()), info["passes"]


ok = True


def check(name, cond, more=""):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name + (": " + more if more else ""), flush=True)


idx = talk()
base, m = model(), model(block_keys=True)
with torch.no_grad():
    plain, out = base(idx)[0], m(idx)[0]
check("block_keys: no weights, other outputs", m.n_params() == base.n_params() and float((out - plain).abs().max()) > 1e-3,
      f"{m.n_params()} weights; the outputs differ from the base's by {float((out - plain).abs().max()):.2f}")

# 2: the code
A, n = KW["active"], KW["expand"] // KW["active"]
q = F.normalize(torch.randn(5, 7, KW["dk"], dtype=torch.double, generator=torch.Generator().manual_seed(1)), dim=-1)
unit, weight = m.mem.code(q)
scores = (q @ m.mem.R.T).unflatten(-1, (A, n))
two = scores.topk(2, -1).values
check("a code has one unit of each block, the block's strongest", bool((unit // n == torch.arange(A)).all()) and bool((unit % n == scores.argmax(-1)).all()), f"{tuple(unit.shape)}")
want = F.normalize(two[..., 0] - two[..., 1], dim=-1)
check("its weight is the height above the block's runner-up, the code of length one", torch.allclose(weight, want, atol=1e-12) and bool((weight >= 0).all())
      and torch.allclose(weight.norm(dim=-1), torch.ones(5, 7, dtype=torch.double)), f"largest difference {float((weight - want).abs().max()):.1e}")
old_unit, old_weight = base.mem.code(q)
check("the base's code is the `active` strongest of all, as before", bool((old_unit == (q @ base.mem.R.T).topk(A, -1).indices).all()))

# 3: the gradient
q1 = q.clone().requires_grad_()
mix = torch.randn(5, 7, A, dtype=torch.double, generator=torch.Generator().manual_seed(2))
(m.mem.code(q1)[1] * mix).sum().backward()
q2 = q.clone().requires_grad_()
s2 = (q2 @ m.mem.R.T).unflatten(-1, (A, n)).topk(2, -1).values
(F.normalize(s2[..., 0] - s2[..., 1], dim=-1) * mix).sum().backward()
check("the code's gradient is the plain computation's", torch.allclose(q1.grad, q2.grad, atol=1e-12) and float(q2.grad.abs().max()) > 1e-3,
      f"largest difference {float((q1.grad - q2.grad).abs().max()):.1e} of {float(q2.grad.abs().max()):.2f}")

# 4: whole = a token a call
for kw in (dict(), dict(near=True), dict(cap=12), dict(near=True, cap=12)):
    mm = model(block_keys=True, **kw)
    if "cap" in kw:
        with torch.no_grad():
            mm.halt.bias.fill_(-1.5)  # few tokens stop early: some go on past `max_loops`
            mm.says.bias[-1] = -2.0
    same, whole, gap, n_aim, n_say, passes = both(mm, idx)
    check(f"block_keys {sorted(kw)}: whole = a token a call", same and n_aim >= 3 and n_say > 5 and ("cap" not in kw or passes > KW["max_loops"] * idx.numel()),
          f"largest difference {gap:.1e}; {n_aim} places, {n_say} thoughts; {passes} passes for {idx.numel()} tokens (at most {KW['max_loops'] * idx.numel()} without a cap)")

# 5: a training step
mm = model(block_keys=True, near=True, cap=12)
mm.mem.fast_crowd, mm.mem.fast_near = True, True
g = torch.Generator().manual_seed(7)
weight_, think = torch.rand(3, 64, generator=g).double() * (idx != PAD), torch.rand(3, 64, generator=g) < 0.3
thoughts = torch.where(torch.rand(3, 5, 2, 64, generator=g) < 0.15, torch.randint(0, 256, (3, 5, 2, 64), generator=g), -1)
thoughts[..., 1, :] = torch.where(thoughts[..., 0, :] >= 0, thoughts[..., 1, :], -1)
sheets, load_at = 1 + torch.randint(0, 255, (3, 2, 32), generator=g), torch.tensor([[5, 40], [20, -1], [-1, -1]])
sheets[1, 1], sheets[2] = PAD, PAD
mm.train()
torch.manual_seed(1)
loss, _ = mm.loss(idx, weight_, think, sheets, load_at, 1.0, thoughts=thoughts, slot_weight=3.0, write_cost=0.3, block=50, regret=4.0)
loss.backward()
gq = mm.mem.q.weight.grad
check("a training step with block_keys: a finite loss, a gradient on the memory's query", bool(torch.isfinite(loss)) and gq is not None and float(gq.abs().sum()) > 0,
      f"loss {loss.item():.4f}, the query's gradient {float(gq.norm()):.3f}")
print("ALL OK" if ok else "SOMETHING FAILED")
