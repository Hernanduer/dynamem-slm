"""The read inside a chunk (`Config.near`: `Overlay.inside`, `nearby`, `overlap`) made faster without changing what it
reads (21 November: a review's T4, docs/reviews/2026-11-19-speed-gemini-neon.md; build/speedv2/near-VERIFY.md). Each
rewrite is held against the code it replaces, kept behind its switch, in 64 bits on the CPU: the same numbers and the
same gradients, to the bit where the same sums are added in the same order, else to 1e-12."""
import pytest
import torch
import torch.nn.functional as F

import slm.memory as memory
from slm.model import SLM, Config

NEAR = dict(expand=256, active=8, words=50, in_proj=True, no_m=True, small_emb=True, near=True)


def small(**kw):
    return Config(d=48, n_head=4, mlp=96, chunk=16, dk=32, dv=16, max_loops=3, **kw)


def lively(cfg):
    """A small model in 64 bits in which the halt gate and the overlay matter (tests/test_core.py's)."""
    m = SLM(cfg).double().eval()
    with torch.no_grad():
        m.halt.weight.normal_(std=0.5)
        m.halt.bias.zero_()
        if m.mem.slow:
            m.mem.M.normal_(std=0.1)
        m.mem.o.weight.mul_(20)
        m.passes.normal_(std=0.03)
        m.mem.gate.bias.fill_(1.0)  # most tokens write
    return m


def coded(mem, B=3, C=16, seed=1):
    """Write keys (B, C, dk), their sparse codes and readers' codes close to them, in 64 bits, with keys shared: a key
    written again, three close to one another (most of their keys shared, in other orders), and the empty code (unit 0
    at weight 0) that `forward`'s `_shift` puts first in a conversation."""
    torch.manual_seed(seed)
    q = F.normalize(torch.randn(B, C, 32, dtype=torch.double), dim=-1)
    q[:, 9] = q[:, 3]
    q[:, 12], q[:, 13] = (F.normalize(q[:, 3] + e * torch.randn(B, 32, dtype=torch.double), dim=-1) for e in (0.05, 0.02))
    idx, val = (t.detach().clone() for t in mem.code(q))
    idx[0, 0], val[0, 0] = 0, 0.0
    ridx, rval = (t.detach() for t in mem.code(F.normalize(q + 0.1 * torch.randn_like(q), dim=-1)))
    return q, (idx, val), (ridx, rval)


def shared_keys(idx):
    """How many keys each pair of a chunk's codes shares, (B, C, C)."""
    return (idx[:, :, None, :, None] == idx[:, None, :, None, :]).sum((-1, -2))


def same(a, b, tol=1e-12):
    return all(torch.allclose(x, y, rtol=0, atol=tol) for x, y in zip(a, b))


def test_the_overlaps_of_a_chunks_writes_by_symmetry_are_the_same_numbers():
    """(A1) `Overlay.near_half`: `inside` finds each write's overlaps with the writes before it (half the pairs) and the
    rest by symmetry, the diagonal as a code's sum of squares. The lower half is the number found before to the bit (the
    same products added in the same order: `_Pairs` adds a cell's in the order of the token's keys); the upper half and
    the diagonal the same products in another order (cells of three or more shared keys are there). What `inside` gives
    and what `nearby` and `nearby_rows` read from it, and every gradient, as with every pair found."""
    mem = lively(small(**NEAR)).mem
    mem.fast_near = True
    q, (idx, val), (ridx, rval) = coded(mem)
    B, C, _ = idx.shape
    assert (shared_keys(idx).tril(-1) >= 3).any() and (val[0, 0] == 0).all()
    own, at = torch.arange(B).repeat_interleave(C), torch.arange(C).repeat(B)
    keyed = mem.keyed((idx, val))
    full = mem.overlap(idx.flatten(0, 1), val.flatten(0, 1), own, keyed).view(B, C, C)
    lower = mem.overlap(idx.flatten(0, 1), val.flatten(0, 1), own, keyed, at).view(B, C, C)
    assert torch.equal(lower, full.tril(-1)) and (lower > 0).sum() > 20
    assert torch.allclose(lower + lower.transpose(1, 2) + torch.diag_embed((val * val).sum(-1)), full, rtol=0, atol=1e-15)

    val, rval = val.clone().requires_grad_(), rval.clone().requires_grad_()
    torch.manual_seed(2)
    v = torch.randn(B, C, 16, dtype=torch.double, requires_grad=True)
    g = torch.rand(B, C, 1, dtype=torch.double)
    g[:, -3:] = 0  # padding writes nothing
    g.requires_grad_()
    back = (0.1 * torch.randn(B, C, 16, dtype=torch.double)).requires_grad_()
    rown, rat = torch.tensor([0, 2, 2, 1, 0]), torch.tensor([5, 15, 0, 9, 12])

    def read(half):
        mem.near_half = half
        near = mem.inside(q, (idx, val), v, g, back)
        whole = mem.nearby((ridx, rval), *near)
        rows = mem.nearby_rows((ridx[rown, rat], rval[rown, rat]), *near, rown, rat)
        loss = (whole * torch.arange(whole.numel(), dtype=torch.double).view_as(whole).cos()).sum() + rows.pow(2).sum() + near[1].sum()
        return (near[1], near[2], whole, rows, *torch.autograd.grad(loss, (val, rval, v, g, back)))

    try:
        before, after = read(False), read(True)
    finally:
        mem.near_half = memory.Overlay.near_half
    assert same(before, after)
    assert after[2].abs().max() > 1e-3 and all(x.abs().max() > 1e-6 for x in after[4:])  # something is read, and every gradient is there
