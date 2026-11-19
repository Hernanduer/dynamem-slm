"""Checks of runs/diag/code-o5 (18 November, evening), on the CPU, small models, 64 bits. code-o5 is code-o4 with the
read inside a chunk of the token-a-call path (`SLM.step`) kept up token by token (`Overlay.near_add`, `near_now`,
`nearby_now`), where `inside_now` laid every write of the chunk out again as a (B, keys, n) table for each token
(docs/reviews/2026-11-18-model-performance-gemini-neon.md, C2). Exact.

    cd runs/diag/code-o5 && PYTHONPATH=. python -B ../o5_checks.py

1. What a token reads from its chunk's writes so far = what `inside_now` and `nearby` gave (kept in the copy for
   this), for 1, 2, 17 and 127 writes, with gates between 0 and 1, in several streams.
2. A whole conversation at once = a token a call (outputs, overlay, passes, thoughts, places) with the read inside a
   chunk: the base, where tokens go on past `max_loops`, and with the block key code."""
import torch
import torch.nn.functional as F

from slm.model import SLM, Config
from slm.tok import USER, VOCAB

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
        m.mem.eta.fill_(0.3)
    return m


def talk(B=3, T=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.where(torch.rand(B, T, generator=g) < 0.3, VOCAB + torch.randint(0, 50, (B, T), generator=g), torch.randint(0, 256, (B, T), generator=g))
    idx[torch.rand(B, T, generator=g) < 0.12] = USER  # turns, some of them short
    idx[:, 0] = USER
    return idx


def both(m, idx):
    said, heard, aimed, pointed = [], [], [], []
    with torch.no_grad():
        whole, info = m(idx, said=said, aimed=aimed)
        st = m.init_state(len(idx), "cpu")
        stepped = torch.stack([m.step(idx[:, t], st, said=heard, aimed=pointed) for t in range(idx.shape[1])], 1)
    aimed, said, T = torch.stack(aimed), torch.stack(said), idx.shape[1]
    same = (torch.allclose(whole, stepped, atol=1e-9) and torch.allclose(info["dM"], st["dM"], atol=1e-9) and info["passes"] == st["passes"]
            and torch.equal(aimed, torch.cat([torch.stack(pointed[t * len(aimed):(t + 1) * len(aimed)]) for t in range(T)], 2))
            and torch.equal(said, torch.cat([torch.stack(heard[t * len(said):(t + 1) * len(said)]) for t in range(T)], 2)))
    return same, float((whole - stepped).abs().max()), int((said[..., 0] >= 0).sum()), int(info["passes"])


ok = True


def check(name, cond, more=""):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name + (": " + more if more else ""), flush=True)


# 1: against the table
m = model(expand=4096, active=32, dk=64, chunk=128)
mem, g = m.mem, torch.Generator().manual_seed(2)
B, dv = 3, KW["dv"]
with torch.no_grad():
    for n in (1, 2, 17, 127):
        codes = [mem.code(F.normalize(torch.randn(B, 1, 64, dtype=torch.double, generator=g), dim=-1)) for _ in range(n)]
        gates = [torch.rand(B, 1, 1, dtype=torch.double, generator=g) for _ in range(n)]
        errs = [torch.randn(B, 1, dv, dtype=torch.double, generator=g) for _ in range(n)]
        ask = mem.code(F.normalize(torch.randn(B, 1, 64, dtype=torch.double, generator=g), dim=-1))
        ask = (codes[n // 2][0].clone(), ask[1]) if n > 1 else ask  # some of the query's units are a write's
        old = mem.nearby(ask, *mem.inside_now([(None, z, None, gt) for z, gt in zip(codes, gates)], errs))
        kept = None
        for z, gt, e in zip(codes, gates, errs):
            kept = mem.near_add(kept, z, gt, e, 128)
        new = mem.nearby_now(ask, *mem.near_now(kept))
        check(f"{n} writes: what the token reads = what the table gave", torch.allclose(new, old, atol=1e-12) and float(old.abs().max()) > 1e-6,
              f"largest difference {float((new - old).abs().max()):.1e} of {float(old.abs().max()):.3f}")

# 2: whole = a token a call
idx = talk()
CASES = (dict(near=True), dict(near=True, cap=12), dict(near=True, block_keys=True), dict(near=True, block_keys=True, cap=12))
for kw in (kw for kw in CASES if all(k in Config.__dataclass_fields__ for k in kw)):  # a copy without a switch skips its cases (the tree has no block_keys)
    mm = model(**kw)
    if "cap" in kw:
        with torch.no_grad():
            mm.halt.bias.fill_(-1.5)
            mm.says.bias[-1] = -2.0
    same, gap, n_say, passes = both(mm, idx)
    check(f"{sorted(kw)}: whole = a token a call", same and n_say > 5 and ("cap" not in kw or passes > KW["max_loops"] * idx.numel()),
          f"largest difference {gap:.1e}; {n_say} thoughts; {passes} passes for {idx.numel()} tokens")
print("ALL OK" if ok else "SOMETHING FAILED")
