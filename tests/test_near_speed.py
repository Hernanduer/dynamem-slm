"""The read inside a chunk (`Config.near`: `Overlay.inside`, `nearby`, `overlap`) made faster without changing what it
reads (21 November: a review's T4, docs/reviews/2026-11-19-speed-gemini-neon.md; build/speedv2/near-VERIFY.md). Each
rewrite is held against the code it replaces, kept behind its switch, in 64 bits on the CPU: the same numbers and the
same gradients, to the bit where the same sums are added in the same order, else to 1e-12."""
import random

import pytest
import torch
import torch.nn.functional as F

import slm.memory as memory
from slm.model import SLM, Config, _shift
from slm.tok import PAD, VOCAB

NEAR = dict(expand=256, active=8, words=50, in_proj=True, no_m=True, small_emb=True, near=True)
FULL = dict(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, kv_heads=2,
            n_pre=2, no_m=True, small_emb=True, after_spot=True, qk_norm=True, cap=12, near=True)  # (tests/test_core.py's training model)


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


def thoughtful(cfg):
    """A lively model that says thoughts and reads them back (tests/test_core.py's)."""
    m = lively(cfg)
    with torch.no_grad():
        m.says.weight.normal_(std=0.5)
        m.says.bias.fill_(-0.3)
        m.fed.normal_(std=0.5)
        if cfg.point:
            m.aimed.normal_(std=0.5)
    return m


def places(B, R, T, C, share=0.15):
    """Random places for passes to point at, as the data packs them (tests/test_core.py's)."""
    out = torch.full((B, R, 2, T), -1)
    for b, r, p in (torch.rand(B, R, T) < share).nonzero().tolist():
        if p >= 2:
            lo = max((p - 1) // C - 1, 0) * C
            first = random.Random(b * 1000 + r * 100 + p).randint(lo, p - 1)
            out[b, r, :, p] = torch.tensor([first, random.Random(p).randint(first, p - 1)])
    return out


def training_batch(R=2):
    """A batch of four conversations of four chunks as training gives it, sets found from `loads` (`compact_sets`): two sets
    in different chunks of a row, one in the first chunk; one in the last chunk (which training does not write); none; two
    in one chunk of a row. Thoughts past `max_loops` and places pointed at."""
    from slm.data import loads
    torch.manual_seed(0)
    idx = torch.randint(0, 256 + 50, (4, 64))
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:] = PAD
    sheets, load_at = torch.randint(1, 256, (4, 2, 32)), torch.tensor([[5, 40], [20, 55], [-1, -1], [33, 38]])
    sheets[0, 1, 16:], sheets[1, 1, 10:], sheets[2], sheets[3, 0, 20:] = PAD, PAD, PAD, PAD
    weight, think = torch.rand(4, 64, dtype=torch.double) * (idx != PAD), torch.rand(4, 64) < 0.3
    thoughts = torch.where(torch.rand(4, R + 3, 2, 64) < 0.15, torch.randint(0, 256, (4, R + 3, 2, 64)), -1)
    thoughts[..., 1, :] = torch.where(thoughts[..., 0, :] >= 0, thoughts[..., 1, :], -1)
    points = torch.full((4, R + 3, 2, 64), -1)
    points[:, :R] = places(4, R, 64, 16)
    return dict(idx=idx, weight=weight, think=think, sheets=sheets, load_at=load_at, thoughts=thoughts, points=points, loads=loads(load_at))


def one_step(m, batch, counted=(), **switches):
    """`SLM.loss` as training calls it and its backward, with `switches` set on the model or its overlay for the call (and
    put back after). counted: names of the overlay's methods whose calls are counted. -> the loss, every gradient, the counts."""
    owners = {k: m.mem if hasattr(m.mem, k) else m for k in switches}
    before = {k: getattr(o, k) for k, o in owners.items()}
    calls = dict.fromkeys(counted, 0)

    def count(name):
        f = getattr(m.mem, name)
        def run(*a, **kw):
            calls[name] += 1
            return f(*a, **kw)
        return run

    try:
        for k, o in owners.items():
            setattr(o, k, switches[k])
        for name in counted:
            setattr(m.mem, name, count(name))
        m.train()
        m.zero_grad()
        torch.manual_seed(1)  # the same positions explore each time
        b = batch
        out = m.loss(b["idx"], b["weight"], b["think"], b["sheets"], b["load_at"], 0.5, thoughts=b["thoughts"], slot_weight=3.0, write_cost=0.3,
                     block=50, points=b["points"], point_weight=5.0, loads=b["loads"])[0]
        out.backward()
        return out.item(), {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}, calls
    finally:
        for k, o in owners.items():
            setattr(o, k, before[k])
        for name in counted:
            delattr(m.mem, name)


def same_step(a, b):
    """Two `one_step`s give the same loss and the same gradients, to rounding (64 bits)."""
    assert a[0] == pytest.approx(b[0], rel=1e-12, abs=1e-12) and a[1].keys() == b[1].keys()
    for name, grad in a[1].items():
        assert torch.allclose(grad, b[1][name], rtol=1e-10, atol=1e-12), name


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


def test_pass_0_reads_its_chunks_writes_from_the_overlaps_inside_found():
    """(A2) `Overlay.near_reuse`: a token's pass-0 code is the key of the write one place on (`forward`'s `_shift`), so its
    overlaps with the writes before it are a row of `inside`'s, and pass 0 reads with them (`nearby_first`): only a chunk's
    last token is looked up. The read is `nearby`'s to the bit (the same products added in the same order), with the overlaps
    found in full or by symmetry; the gradients come back through `inside`'s overlaps, the same to rounding."""
    mem = lively(small(**NEAR)).mem
    mem.fast_near = True
    B, n, C = 2, 3, 16
    torch.manual_seed(3)
    q = F.normalize(torch.randn(B, n * C, 32, dtype=torch.double), dim=-1)
    q[:, 20], q[:, 30], q[:, 33] = q[:, 17], q[:, 17], q[:, 47]  # keys written again, in one chunk and across chunks
    q[:, 21] = F.normalize(q[:, 17] + 0.03 * torch.randn(B, 32, dtype=torch.double), dim=-1)
    idx, val = (t.detach() for t in mem.code(q))
    val = val.clone().requires_grad_()
    fold, one = (lambda t: t.unflatten(1, (n, C))), (lambda t: t.flatten(0, 1))
    kz = (one(fold(_shift(idx))), one(fold(_shift(val))))  # the write keys: the token before, the empty code first
    z = (one(fold(idx)), one(fold(val)))                    # pass 0's codes
    v = torch.randn(B * n, C, 16, dtype=torch.double, requires_grad=True)
    g = torch.rand(B * n, C, 1, dtype=torch.double, requires_grad=True)
    back = (0.1 * torch.randn(B * n, C, 16, dtype=torch.double)).requires_grad_()
    kq = one(fold(_shift(q)))

    def read(reuse, half):
        mem.near_reuse, mem.near_half = reuse, half
        *near, both = mem.inside(kq, kz, v, g, back, keep=True)
        assert (both is not None) == reuse
        got = mem.nearby_first(z, *near, both) if reuse else mem.nearby(z, *near)
        loss = (got * torch.arange(got.numel(), dtype=torch.double).view_as(got).sin()).sum()
        return got, torch.autograd.grad(loss, (val, v, g, back))

    try:
        for half in (False, True):
            (a, da), (b, db) = read(False, half), read(True, half)
            assert torch.equal(a, b) and a.abs().max() > 1e-3
            assert same(da, db) and all(x.abs().max() > 1e-6 for x in db)
        mem.fast_near = False  # the table (scoring): nothing to reuse
        assert mem.inside(kq, kz, v, g, back, keep=True)[3] is None
    finally:
        mem.near_reuse, mem.near_half, mem.fast_near = memory.Overlay.near_reuse, memory.Overlay.near_half, False


def test_a_training_step_with_the_quicker_reads_inside_a_chunk_is_the_same():
    """A whole training step (`SLM.loss` and its backward, sets loaded as training finds them, chains past `max_loops`)
    with each rewrite of the read inside a chunk on and off: the same loss and gradients to rounding, and each rewrite's
    path is taken where it is on (A2: pass 0 by `nearby_first`; A3: the writes' reads, `written_back`)."""
    m = thoughtful(small(**FULL))
    m.mem.fast_crowd = m.mem.fast_near = True  # as train.py sets them
    batch = training_batch()
    paths = {"near_reuse": "nearby_first", "back_reuse": "written_back"}
    off = dict.fromkeys(("near_half", "near_reuse", "back_reuse"), False)
    plain = one_step(m, batch, tuple(paths.values()), **off)
    assert not any(plain[2].values())
    for switch in off:
        got = one_step(m, batch, tuple(paths.values()), **{**off, switch: True})
        same_step(plain, got)
        assert {k: bool(v) for k, v in got[2].items()} == {name: k == switch for k, name in paths.items()}
    same_step(plain, one_step(m, batch, **dict.fromkeys(off, True)))
    assert one_step(m, batch, ("written_back",), **dict.fromkeys(off, True))[2]["written_back"]  # (the switches as they stand)


def test_what_the_write_keys_read_is_taken_from_the_writes():
    """(A3) `SLM.back_reuse`: what each write key reads from the overlay as its chunk finds it (`inside`'s `back`, once read
    again for every token: `recall(kz, seen)`) is taken from what each chunk's write read (`write(keep=True)`), read again only
    where a set joined the overlay in that row and chunk (the write reads after the sets join, `inside` before) and for the
    last chunk, which training does not write (`Overlay.written_back`). Sets in the first chunk, in the last, two in one
    chunk of a row, none in a row. The same numbers to the bit with the write's embedding_bag (the same sum a token), to
    rounding with the compiled write's gather (`write_gathered`); the gradients to rounding. A write into zeros keeps zeros."""
    from slm.memory import Loaded
    mem = lively(small(**NEAR)).mem
    B, n, C, K, dv = 3, 4, 16, 256, 16
    torch.manual_seed(5)
    q = F.normalize(torch.randn(B, n * C, 32, dtype=torch.double), dim=-1)
    q[:, 40], q[:, 50] = q[:, 3], q[:, 20]  # keys written again in later chunks
    idx, val = (t.detach() for t in mem.code(q))
    val = val.clone().requires_grad_()
    fold = lambda t: t.unflatten(1, (n, C))
    kq, kz = fold(_shift(q)), (fold(_shift(idx)), fold(_shift(val)))
    v = torch.randn(B, n, C, dv, dtype=torch.double, requires_grad=True)
    g = torch.rand(B, n, C, 1, dtype=torch.double, requires_grad=True)
    loaded = [(0, 5), (1, 20), (0, 40), (2, 33), (2, 38), (1, 55)]  # (row, place), by chunk: 0, 1, 2, 2, 2, 3 (the last)
    lb, lat = (torch.tensor(col) for col in zip(*loaded))
    compact = (0.3 * torch.randn(len(loaded), K, dv, dtype=torch.double)).requires_grad_()
    sets = Loaded(compact, lb, lat, C, [p // C for _, p in loaded])
    pick = torch.randn(B, n, C, dv, dtype=torch.double)

    def run(reuse, write, with_sets=True):
        plan = mem.plan(kq, kz, v, g)
        dM, seen, backs = torch.zeros(B, K, dv, dtype=torch.double), [], []
        zero = dM
        for s in range(n):
            seen.append(dM)
            if s == n - 1:
                break
            if with_sets:
                dM = sets.add_to(dM, s)
            if reuse:
                dM, read = (mem.write_first if dM is zero else write)(dM, *plan[s], keep=True)
                backs.append(read)
            else:
                dM = (mem.write_first if dM is zero else write)(dM, *plan[s])
        last, seen = seen[-1], torch.stack(seen, 1)
        back = mem.written_back(backs, last, kz, seen, sets if with_sets else None) if reuse else mem.recall(kz, seen)
        loss = (back * pick).sum() + seen.pow(2).sum()
        return back, torch.autograd.grad(loss, (val, v, g, compact), allow_unused=True)

    for with_sets in (True, False):
        (a, da), (b, db) = run(False, mem.write, with_sets), run(True, mem.write, with_sets)
        assert torch.equal(a, b) and a[:, 1:].abs().max() > 1e-3
        assert all((x is None) == (y is None) for x, y in zip(da, db)) and same([x for x in da if x is not None], [y for y in db if y is not None])
        (c, dc) = run(True, mem.write_gathered, with_sets)
        assert torch.allclose(a, c, rtol=0, atol=1e-12) and same([x for x in da if x is not None], [y for y in dc if y is not None])
    assert da[3] is None and db[3] is None  # (no sets: nothing of them read)

    with torch.no_grad():  # keep changes nothing written; what a write keeps is `recall`'s read of its keys
        plan = mem.plan(kq, kz, v, g)
        zero = torch.zeros(B, K, dv, dtype=torch.double)
        first, read = mem.write_first(zero, *plan[0], keep=True)
        assert torch.equal(first, mem.write_first(zero, *plan[0])) and torch.equal(read, mem.recall((kz[0][:, 0], kz[1][:, 0]), zero))
        wanted = mem.recall((kz[0][:, 1], kz[1][:, 1]), first)
        for write in (mem.write, mem.write_gathered):
            new, read = write(first, *plan[1], keep=True)
            assert torch.equal(new, write(first, *plan[1])) and read.shape == wanted.shape
            assert torch.equal(read, wanted) if write == mem.write else torch.allclose(read, wanted, rtol=0, atol=1e-12)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernels run on the card")


def crowded_codes(N=3, C=64, A=8, units=20, seed=7):
    """Codes (N, C, A) in 64 bits from a few key units (a code's all different): each key shared by about 25 writes of a
    chunk, runs longer than the kernels' block; the empty code first in the first chunk, as `forward`'s `_shift` makes it."""
    gen = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(units, generator=gen)[:A] for _ in range(N * C)]).view(N, C, A)
    val = F.normalize(torch.rand(N, C, A, generator=gen, dtype=torch.double), dim=-1)
    idx[0, 0], val[0, 0] = 0, 0.0
    return idx, val


@cuda
@pytest.mark.parametrize("dtype, tol", [(torch.float64, 1e-12), (torch.float32, 1e-5)])
def test_the_triton_overlap_is_the_sum_of_the_pairs(dtype, tol):
    """(B) On the card `Overlay.overlap` sums the pairs by the Triton kernels of slm/overlap_kernel.py, which nothing waits
    for: the overlaps and their gradients (the tokens' code weights and the writes') are those of `_Pairs` on the CPU in 64
    bits, to 1e-12 in 64 bits and 1e-5 in 32 (the numbers are of order 1). Every write of a key and the writes before a
    place (`at`); runs longer than the kernels' block; the empty code. With `memory.TRITON` off the card sums by `_Pairs`."""
    pytest.importorskip("triton")
    from slm.overlap_kernel import BLOCK_J
    mem = lively(small(**NEAR)).mem  # (`keyed` and `overlap` read only how many key units there are of it)
    (idx, val), (ridx, rval) = crowded_codes(), crowded_codes(seed=8)
    N, C, A = idx.shape
    own = torch.arange(N).repeat_interleave(C)
    at = torch.randint(0, C, (N * C,), generator=torch.Generator().manual_seed(9))
    pick = torch.randn(N * C, C, dtype=torch.double)
    assert int(mem.keyed((idx, val))[2].max()) > 2 * BLOCK_J

    def summed(dev, dtype, triton, at):
        memory.TRITON = triton
        v, rv = (t.to(dev, dtype).requires_grad_() for t in (val, rval))
        out = mem.overlap(ridx.flatten(0, 1).to(dev), rv.flatten(0, 1), own.to(dev), mem.keyed((idx.to(dev), v)), None if at is None else at.to(dev))
        node = type(out.grad_fn.next_functions[0][0]).__name__  # (under the view)
        grads = torch.autograd.grad((out * pick.to(dev, dtype)).sum(), (v, rv))
        return [t.detach().double().cpu() for t in (out, *grads)], node

    before = memory.TRITON
    try:
        for a in (None, at):
            ref, node = summed("cpu", torch.double, True, a)
            assert node == "_PairsBackward" and ref[0].abs().max() > 0.1 and all(g.abs().max() > 0.1 for g in ref[1:])
            for triton in (True, False):
                got, node = summed("cuda", dtype, triton, a)
                assert (node == "_PairsBackward") != triton, node
                assert all(torch.allclose(x, y, rtol=tol, atol=tol) for x, y in zip(ref, got)), (a is None, triton)
    finally:
        memory.TRITON = before


@cuda
def test_a_training_step_on_the_card_with_the_triton_overlap_is_the_same():
    """(B) A whole training step on the card in 64 bits (as `test_a_training_step_with_the_quicker_reads_inside_a_chunk_is_the_same`)
    with the pairs summed by the Triton kernels and by `_Pairs`: the same loss and gradients to rounding."""
    pytest.importorskip("triton")
    m = thoughtful(small(**FULL)).cuda()
    m.mem.fast_crowd = m.mem.fast_near = True
    batch = {k: v if k == "loads" else v.cuda() for k, v in training_batch().items()}  # (`loads` is read on the CPU, as training reads it)
    before = memory.TRITON
    try:
        memory.TRITON = False
        plain = one_step(m, batch)
        memory.TRITON = True
        got = one_step(m, batch)
    finally:
        memory.TRITON = before
    same_step(plain, got)


def thin_model():
    """A model whose given positions stop after pass 0 (`fed_once`), so that a training batch's later passes run with
    `thin_fed` (more than 64 running tokens), reading inside a chunk by keys (tests/test_core.py's thin passes)."""
    torch.manual_seed(0)
    m = SLM(Config(d=32, n_head=4, mlp=64, n_pre=1, max_loops=4, chunk=16, dk=24, dv=16, expand=64, active=8, fed_once=True, near=True,
                   mem_gate=True)).double()
    m.mem.fast_near, m.alone_fed = True, 0.0
    with torch.no_grad():
        m.halt.weight.normal_(0, 0.5), m.halt.bias.fill_(-0.5)
        m.reads.weight.normal_(0, 0.5), m.reads.bias.fill_(0.2)
    return m


def thin_step(m, seed=0, dev="cpu"):
    """A training step of a batch of tasks (a prompt of two tokens, the rest the model's own; sets loaded) and its backward.
    -> the loss, the statistics, every gradient."""
    from slm.tok import ASST, USER
    B, T = 4, 64
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(10, 50, (B, T), generator=gen)
    idx[:, 0], idx[:, 1] = USER, ASST
    weight, think = torch.rand(B, T, dtype=torch.double, generator=gen), torch.ones(B, T, dtype=torch.bool)
    sheets, load_at = torch.randint(10, 50, (B, 2, 16), generator=gen), torch.tensor([[3, 18], [3, 40], [20, -1], [-1, -1]])
    m.zero_grad()
    torch.manual_seed(1)
    loss, stats = m.loss(*(t.to(dev) for t in (idx, weight, think, sheets, load_at)), 0.5, p_think=0.25, read_cost=1e-3)
    loss.backward()
    return loss.item(), {k: float(v) for k, v in stats.items()}, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}


def test_a_thin_pass_with_the_read_inside_a_chunk_in_one_function_is_the_same():
    """(B, `SLM.thin_near_step`) A pass after the first with `thin_fed` and the read inside a chunk as one function
    (`_thin_step_near`: `thin_pass`, `Overlay.nearby_at`, `_thin_read`), which training compiles as one graph where nothing
    in it waits for the card (`quick_thin_near`, `_near_in_graph`), taken here as written: the same numbers to the bit as
    `_thin_go`'s three steps (the same operations in their order)."""
    m = thin_model()
    split = thin_step(m)
    calls = []
    m.thin_near_step, m._near_in_graph = True, (lambda near, x: True)  # (on the CPU `_Pairs` waits for nothing either)
    m.quick_thin_near = lambda *a: calls.append(len(a[6])) or m._thin_step_near(*a)
    try:
        one = thin_step(m)
    finally:
        del m.quick_thin_near, m._near_in_graph
        m.thin_near_step = SLM.thin_near_step
    assert calls and min(calls) > 64  # (the running tokens of each thin pass)
    assert split[0] == one[0] and split[1] == one[1] and split[2].keys() == one[2].keys()
    assert all(torch.equal(g, one[2][k]) for k, g in split[2].items())


@cuda
def test_a_thin_pass_with_the_read_inside_a_chunk_is_one_graph_on_the_card():
    """(B, `SLM.thin_near_step`) On the card, with the pairs summed by the Triton kernels, the thin pass with the read inside a
    chunk traces as one graph with no break (fullgraph, open sizes; the graph run as traced, not compiled further), one for
    two batches of other running tokens, and gives the split pass's loss, statistics and gradients to rounding."""
    pytest.importorskip("triton")
    m = thin_model().cuda()
    graphs = []

    def backend(gm, example):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    before = memory.TRITON
    memory.TRITON = True
    try:
        split = [thin_step(m, seed, "cuda") for seed in (0, 2)]
        m.thin_near_step = True
        m.quick_thin_near = torch.compile(m._thin_step_near, backend=backend, dynamic=True, fullgraph=True)
        one = [thin_step(m, seed, "cuda") for seed in (0, 2)]
    finally:
        torch._dynamo.reset()
        memory.TRITON, m.thin_near_step = before, SLM.thin_near_step
        m.__dict__.pop("quick_thin_near", None)
    assert 1 <= len(graphs) <= 2  # (a graph with a loaded set read and one without, at most)
    for (x, s, g), (x1, s1, g1) in zip(split, one):
        assert x1 == pytest.approx(x, abs=1e-12) and s1.keys() == s.keys() and g1.keys() == g.keys()
        assert all(s1[k] == pytest.approx(v, abs=1e-12) for k, v in s.items())
        assert all(torch.allclose(g1[k], v, atol=1e-11 * max(1.0, v.abs().max().item())) for k, v in g.items())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton near_apply kernel")
def test_near_apply_packed_cuda_exact_and_memory():
    """S-1: packed chunk-tiled `slm::near_apply_fwd/bwd` parity (fp32 & bf16 autocast), edge cases, compile, and >3x memory drop."""
    import slm.overlap_kernel as ok

    dev = "cuda"
    torch.manual_seed(17)

    def ref(both, weigh, err, own, at):
        K, H, C = both.shape
        N = weigh.shape[0]
        full = both.new_zeros(N, H, C, C).index_put(
            (own[:, None], torch.arange(H, device=dev)[None, :], at[:, None]), both
        )
        return ((full * weigh[:, None]) @ err[:, None])[own, :, at]

    for H, C, DV, N in [(1, 256, 128, 6), (2, 256, 128, 6), (2, 256, 96, 5), (2, 32, 32, 4)]:
        # Empty chunk 1, at=[0]-only chunk 2, dense skewed chunk 0, non-multiple-of-32 positions
        pairs = [(0, t) for t in range(0, min(C, 180), 1 if C <= 32 else 2)] + [(2, 0)]
        pairs += [(3, 1), (3, min(C - 1, 17)), (3, min(C - 1, 31)), (3, min(C - 1, 45))]
        for ci in range(4, N):
            pairs += [(ci, int(t)) for t in torch.randperm(C)[:max(1, C // 5)].sort().values]
        pairs = sorted(set(pairs))
        own = torch.tensor([p[0] for p in pairs], device=dev, dtype=torch.long)
        at = torch.tensor([p[1] for p in pairs], device=dev, dtype=torch.long)
        K = len(own)
        b0 = torch.rand(K, H, C, device=dev) * 0.5 * (torch.arange(C, device=dev)[None, None, :] < at[:, None, None])
        w0 = (torch.rand(N, C, C, device=dev) * 0.2).tril(-1)
        e0 = torch.randn(N, C, DV, device=dev) * 0.3
        go = torch.randn(K, H, DV, device=dev) * 0.3

        ba, wa, ea = [t.clone().requires_grad_(True) for t in (b0, w0, e0)]
        bb, wb, eb = [t.clone().requires_grad_(True) for t in (b0, w0, e0)]
        oa = ref(ba, wa, ea, own, at); oa.backward(go)
        ob = ok.near_apply_packed(bb, wb, eb, own, at, causal=True); ob.backward(go)
        assert max((oa - ob).abs().max().item(), (ba.grad - bb.grad).abs().max().item(),
                   (wa.grad - wb.grad).abs().max().item(), (ea.grad - eb.grad).abs().max().item()) < 1e-5

        ba, wa, ea = [t.clone().requires_grad_(True) for t in (b0, w0, e0)]
        bb, wb, eb = [t.clone().requires_grad_(True) for t in (b0, w0, e0)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            oa = ref(ba, wa, ea, own, at)
            ob = ok.near_apply_packed(bb, wb, eb, own, at, causal=True)
        oa.backward(go.bfloat16()); ob.backward(go.bfloat16())
        assert oa.dtype == ob.dtype == torch.bfloat16
        assert (oa - ob).float().abs().max().item() < 1e-2
        assert (ba.grad - bb.grad).abs().max().item() < 1e-2
        assert (wa.grad - wb.grad).abs().max().item() < 1e-2
        assert (ea.grad - eb.grad).abs().max().item() < 2e-2

    # Reject fp16 autocast and fp64
    with torch.autocast("cuda", dtype=torch.float16):
        assert not ok.can_triton_near_apply(b0, w0, e0)
    assert not ok.can_triton_near_apply(b0.double(), w0.double(), e0.double())

    # K=0 edge case
    zb = torch.empty(0, 2, 256, device=dev, requires_grad=True)
    zw = torch.zeros(4, 256, 256, device=dev, requires_grad=True)
    ze = torch.zeros(4, 256, 128, device=dev, requires_grad=True)
    zi = torch.empty(0, device=dev, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        zo = ok.near_apply_packed(zb, zw, ze, zi, zi)
    zo.float().sum().backward()
    assert zo.shape == (0, 2, 128) and ze.grad.abs().sum().item() == 0

    # fullgraph=True, dynamic=True compile + >3x peak memory drop on 7 passes (N=32, K=1280)
    cfn = torch.compile(lambda b, w, e, o, a: ok.near_apply_packed(b, w, e, o, a, True), fullgraph=True, dynamic=True)
    mask = torch.zeros(32, 256, device=dev, dtype=torch.bool)
    mask.view(-1)[torch.randperm(32 * 256)[:1280]] = True
    own, at = mask.nonzero(as_tuple=True)
    bs = [torch.rand(1280, 2, 256, device=dev) * 0.5 for _ in range(7)]
    w_m = (torch.rand(32, 256, 256, device=dev) * 0.2).tril(-1)
    e_m = torch.randn(32, 256, 128, device=dev) * 0.3
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cfn(bs[0].detach().requires_grad_(True), w_m.detach().requires_grad_(True), e_m.detach().requires_grad_(True), own, at).float().sum().backward()
    peaks = {}
    for pk in (False, True):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        m0 = torch.cuda.memory_allocated()
        w_t, e_t = w_m.detach().requires_grad_(True), e_m.detach().requires_grad_(True)
        tot = 0.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for x in bs:
                xt = x.detach().requires_grad_(True)
                o = cfn(xt, w_t, e_t, own, at) if pk else ref(xt, w_t, e_t, own, at)
                tot = tot + o.float().sum()
        tot.backward()
        peaks[pk] = torch.cuda.max_memory_allocated() - m0
    assert peaks[True] * 3 < peaks[False], f"expected >3x peak drop: packed={peaks[True]} dense={peaks[False]}"

