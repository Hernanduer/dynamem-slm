"""The loss head of training (`SLM.loss`): every scored row against the word table, a block of rows at a time, with the
gradient formed on the way (`_Head`); a block's softmax chain as one function that `SLM.compile_conv` compiles (`_soft`,
kept in `SOFT`); the head's settings (`HEAD`, set by train.py). Moved out of `slm.model` on 20 November; every name is
still importable from there, and `SOFT` and `HEAD` are the same dicts there."""
import torch
import torch.nn.functional as F

from .layers import wide
from .memory import on_triton

_HEAD_KERNELS = None
_HAS_ADDMM_FP32 = None


def _can_addmm_fp32() -> bool:
    global _HAS_ADDMM_FP32
    if _HAS_ADDMM_FP32 is None:
        try:
            a = torch.empty((16, 16), device="cuda", dtype=torch.bfloat16)
            b = torch.empty((16, 16), device="cuda", dtype=torch.bfloat16)
            c = torch.zeros((16, 16), device="cuda", dtype=torch.float32)
            torch.mm(a, b, out=c, out_dtype=torch.float32)
            torch.addmm(c, a, b, out=c, out_dtype=torch.float32)
            _HAS_ADDMM_FP32 = True
        except Exception:
            _HAS_ADDMM_FP32 = False
    return _HAS_ADDMM_FP32


def _head_kernels():
    global _HEAD_KERNELS
    if _HEAD_KERNELS is None:
        try:
            from . import head_kernel
        except ImportError:
            head_kernel = False
        _HEAD_KERNELS = head_kernel
    return _HEAD_KERNELS or None


def _soft(logits, yb, tb, cb, fold=False, ls=0.0, zloss=0.0):
    """What `_Head` needs of a block of logits (rows, V): the cross-entropy against yb (rows, 1), the sum of cb times the
    (optionally label-smoothed and/or z-loss regularized) cross-entropy against tb, and its gradient in the logits' own dtype. One function so that it can be compiled
    into one kernel (`SLM.compile_conv`): written out step by step it was six passes over a (rows, V) tensor a block
    (a 32-bit copy, log-softmax, exp, a scatter, a 16-bit copy), two fifths of a first-stage training step. The softmax
    is still taken in 32 bits; the one-hot is a comparison inside the kernel. (code-o1, 18 November: a review's
    finding, docs/reviews/2026-11-18-model-performance-opus.md, C1.)"""
    l = wide(logits)
    lse = torch.logsumexp(l, -1, keepdim=True)
    ce = (lse - l.gather(1, yb))[:, 0]
    if ls > 0.0:
        V = l.shape[1]
        loss_row = lse - (1.0 - ls) * l.gather(1, tb) - ls * l.mean(-1, keepdim=True)
    else:
        loss_row = lse - l.gather(1, tb)
    if zloss > 0.0:
        loss_row = loss_row + zloss * (lse * lse)
    tot = (loss_row * cb).sum()
    g = (l - lse).exp_()  # in place: run uncompiled (the CPU, --compile off) it makes one copy of a block's logits more than the chain written out did
    if zloss > 0.0:
        g *= 1.0 + 2.0 * zloss * lse
    if ls > 0.0:
        g -= (1.0 - ls) * (torch.arange(V, device=l.device) == tb).to(g.dtype) + (ls / V)
    else:
        g -= (torch.arange(l.shape[1], device=l.device) == tb).to(g.dtype)
    if fold:  # (`HEAD["fold"]`) the rows' coefficients taken in here, in 32 bits, before the gradient is cast to the logits' type
        g *= cb
    return ce, tot, g.to(logits.dtype)


def _ce(logits, yb, tb, cb):
    """`_soft`'s two losses alone, for a call of `_Head` that wants no gradient (under no_grad: the halt's targets at the passes
    of a chain, `slm.objectives`, and scoring): the same expressions, without the softmax's gradient (rows, V) that `_Head`
    would then multiply out three times for nothing (20 November, a second review's part 2, item 5)."""
    l = wide(logits)
    lse = torch.logsumexp(l, -1, keepdim=True)
    return (lse - l.gather(1, yb))[:, 0], ((lse - l.gather(1, tb)) * cb).sum()


SOFT = {"fn": _soft, "ce": _ce}  # `compile_conv` puts the compiled functions here; the CPU keeps the plain ones
# The head's settings for training, both to be timed on the card (train.py --head-block, --head-fold; 19 November, build/es1: a
# review's T7). block: rows scored at a time (8192: a block's logits and their gradient are 145 MB at 4,432 words, more than the
# RTX 4080's 64 MB L2 cache). fold: each row's coefficient is taken into the gradient inside `_soft` (one multiply, in 32 bits,
# before the 16-bit cast) where it was taken three times after it on the products' sides: the same numbers to rounding.
HEAD = {"block": 1536, "fold": True}
_CAST_CACHE = [None]  # step-scoped `{}` set by `SLM.loss()` and cleared in `finally:` (0 MB persistent VRAM)


def head_cast_target(h: torch.Tensor, table: torch.Tensor) -> torch.dtype:
    if h.is_cuda and torch.is_autocast_enabled("cuda") and h.dtype != torch.float64 and table.dtype != torch.float64:
        return torch.get_autocast_dtype("cuda")
    return torch.promote_types(h.dtype, table.dtype)


def cast_table_cached(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.dtype == dt:
        return t
    c = _CAST_CACHE[0]
    if c is not None and t.is_cuda:
        key = (t.data_ptr(), t.shape, t.stride(), t.dtype, t._version, dt)
        hit = c.get(key)
        if hit is not None:
            return hit
        out = t.to(dt)
        if len(c) < 16:
            c[key] = out
        return out
    return t.to(dt)


class _Head(torch.autograd.Function):
    """The cross-entropy of rows h (N, d), scored by `table` (V, d), against y and against tgt, and
    S = sum_i coef_i * CE(tgt_i). -> (S, CE against y; no gradient, it only sets the halt targets).

    The gradient of S is formed here, `block` rows at a time, and kept; backward only scales it.
    So no (N, vocabulary) tensor outlives its block, and the head is run once: keeping the logits
    for backward took a third more memory, and computing them again there a second pass.

    proj (d, dw), with `table` then (V, dw): the scoring table is table @ proj.T, every token's own vector through the
    one projection (`SLM.vectors`, `small_emb`), and the rows are scored in those dw dimensions: h @ proj first, a small
    product, so that the two products with a (rows, V) side are dw wide, not d. The same numbers, associated the other
    way. (code-o1: a review's C4. Tried on 17 November as --fast-head, when the copies of the logits that `_soft` now
    saves hid the gain.)"""

    @staticmethod
    def forward(ctx, h, table, proj, y, tgt, coef, block, ls=0.0, zloss=0.0, bias=None):
        kw = {"dtype": torch.promote_types(h.dtype, torch.float32), "device": h.device}  # the softmax is not taken in 16 bits
        ce, total = torch.empty(len(h), **kw), torch.zeros((), **kw)
        use_triton = on_triton(h) and h.dtype in (torch.bfloat16, torch.float16, torch.float32) and _head_kernels() is not None
        dt = head_cast_target(h, table)
        low = cast_table_cached(table, dt)
        lowp = None if proj is None else cast_table_cached(proj, dt)
        lowb = None if bias is None else cast_table_cached(bias, dt)
        need_bias = bool(bias is not None and ctx.needs_input_grad[9])
        if not (any(ctx.needs_input_grad[:3]) or need_bias):  # no gradient wanted (no_grad): the two losses alone, the same numbers
            tri_ce = use_triton and dt != torch.float64
            only = _head_kernels().ce_only if tri_ce else (SOFT["ce"] if h.is_cuda else _ce)
            buf = None
            tot_all = torch.empty(len(h), dtype=torch.float32, device=h.device) if tri_ce else None
            for s in range(0, len(h), block):
                e = min(s + block, len(h))
                m = e - s
                hb = h[s:e]
                hbd = hb if hb.dtype == dt else hb.to(dt)
                z = hbd if lowp is None else F.linear(hbd, lowp.T)
                if buf is not None:
                    if lowb is not None:
                        logits = torch.addmm(lowb, z, low.T, out=buf[:m])
                    else:
                        logits = torch.mm(z, low.T, out=buf[:m])
                else:
                    logits = F.linear(z, low, lowb) if lowb is not None else torch.mm(z, low.T)
                    if tri_ce and len(h) > block and logits.is_contiguous():
                        buf = logits
                if tri_ce:
                    only(logits, y[s:e, None], tgt[s:e, None], wide(coef[s:e, None]),
                         ce_out=ce[s:e], tot_out=tot_all[s:e], return_sum=False)
                else:
                    ce[s:e], tot = only(logits, y[s:e, None], tgt[s:e, None], wide(coef[s:e, None]))
                    total += tot
            if tot_all is not None:
                total = tot_all.sum().to(kw["dtype"])
            ctx.mark_non_differentiable(total, ce)  # (both: nothing is saved for `backward`, which gives no gradient to the rest)
            return total, ce
        gh = torch.empty_like(h)
        gt = gp = gb = None
        tri_soft = use_triton and dt != torch.float64
        soft, fold = (_head_kernels().soft_inplace if tri_soft else (SOFT["fn"] if h.is_cuda else _soft)), HEAD["fold"]
        if dt == torch.float16:  # fp16 exponent range cannot hold folded ~1e-5 * 1e-3 gradients
            fold = False
        use_addmm = (h.is_cuda and dt == torch.bfloat16 and kw["dtype"] == torch.float32 and _can_addmm_fp32())
        buf = None
        tot_all = torch.empty(len(h), dtype=torch.float32, device=h.device) if tri_soft else None
        for s in range(0, len(h), block):
            e = min(s + block, len(h))
            m = e - s
            hb, yb, tb, cb = h[s:e], y[s:e, None], tgt[s:e, None], wide(coef[s:e, None])
            hbd = hb if hb.dtype == dt else hb.to(dt)
            z = hbd if lowp is None else F.linear(hbd, lowp.T)
            if buf is not None:
                if lowb is not None:
                    logits = torch.addmm(lowb, z, low.T, out=buf[:m])
                else:
                    logits = torch.mm(z, low.T, out=buf[:m])
            else:
                logits = F.linear(z, low, lowb) if lowb is not None else torch.mm(z, low.T)
                if tri_soft and not logits.is_contiguous():
                    tri_soft = False
                    soft = SOFT["fn"] if h.is_cuda else _soft
                    tot_all = None
                elif tri_soft and len(h) > block:
                    buf = logits
            if tri_soft:
                _, _, g = soft(logits, yb, tb, cb, fold, ce_out=ce[s:e], tot_out=tot_all[s:e], ls=ls, zloss=zloss, return_sum=False)
            else:
                ceb, tot, g = soft(logits, yb, tb, cb, fold, ls, zloss)  # g: softmax - target, d CE / d logits (with `fold`, times the rows' coefficients)
                ce[s:e] = ceb
                total += tot
            if fold:
                if need_bias:
                    gs = g.sum(dim=0, dtype=kw["dtype"])
                    gb = gs if gb is None else gb.add_(gs)
                if proj is None and gh.dtype == g.dtype and gh.is_contiguous():
                    torch.mm(g, low, out=gh[s:e])
                elif proj is None and use_addmm and gh.dtype == torch.float32 and gh.is_contiguous():
                    torch.mm(g, low, out=gh[s:e], out_dtype=torch.float32)
                else:
                    gz = g @ low
                    if proj is None:
                        gh[s:e] = gz
                    elif gh.dtype == gz.dtype and gh.is_contiguous():
                        torch.mm(gz, lowp.T, out=gh[s:e])
                    elif use_addmm and gh.dtype == torch.float32 and gh.is_contiguous():
                        torch.mm(gz, lowp.T, out=gh[s:e], out_dtype=torch.float32)
                    else:
                        gh[s:e] = gz @ lowp.T
                zg = z if z.dtype == g.dtype else z.to(g.dtype)
                if use_addmm:
                    if gt is None:
                        gt = torch.empty(table.shape, **kw)
                        torch.mm(g.T, zg, out=gt, out_dtype=torch.float32)
                    else:
                        torch.addmm(gt, g.T, zg, out=gt, out_dtype=torch.float32)
                    if proj is not None:
                        hbg = hb if hb.dtype == g.dtype else hb.to(g.dtype)
                        if gp is None:
                            gp = torch.empty(proj.shape, **kw)
                            torch.mm(hbg.T, gz, out=gp, out_dtype=torch.float32)
                        else:
                            torch.addmm(gp, hbg.T, gz, out=gp, out_dtype=torch.float32)
                else:
                    if gt is None:
                        gt = (g.T @ zg).to(kw["dtype"])
                    else:
                        gt.add_(g.T @ zg)
                    if proj is not None:
                        hbg = hb.to(g.dtype)
                        if gp is None:
                            gp = (hbg.T @ gz).to(kw["dtype"])
                        else:
                            gp.add_(hbg.T @ gz)
                continue
            if need_bias:
                gs = torch.matmul(cb.to(kw["dtype"]).T, g.to(kw["dtype"])).squeeze(0)
                gb = gs if gb is None else gb.add_(gs)
            gz = g @ low                            # d S / d z, less the rows' coefficients: those go on the small side
            gh[s:e] = cb * (gz if proj is None else gz @ lowp.T)
            zcb = (z * cb).to(g.dtype)
            if use_addmm:
                if gt is None:
                    gt = torch.empty(table.shape, **kw)
                    torch.mm(g.T, zcb, out=gt, out_dtype=torch.float32)
                else:
                    torch.addmm(gt, g.T, zcb, out=gt, out_dtype=torch.float32)
                if proj is not None:
                    hbc = (hb * cb).to(g.dtype)
                    if gp is None:
                        gp = torch.empty(proj.shape, **kw)
                        torch.mm(hbc.T, gz, out=gp, out_dtype=torch.float32)
                    else:
                        torch.addmm(gp, hbc.T, gz, out=gp, out_dtype=torch.float32)
            else:
                if gt is None:
                    gt = (g.T @ zcb).to(kw["dtype"])
                else:
                    gt.add_(g.T @ zcb)
                if proj is not None:
                    hbc = (hb * cb).to(g.dtype)
                    if gp is None:
                        gp = (hbc.T @ gz).to(kw["dtype"])
                    else:
                        gp.add_(hbc.T @ gz)
        if gt is None:
            gt = torch.zeros(table.shape, **kw)
            if proj is not None:
                gp = torch.zeros(proj.shape, **kw)
            if need_bias:
                gb = torch.zeros(bias.shape, **kw)
        if tot_all is not None:
            total = tot_all.sum().to(kw["dtype"])
        ctx.save_for_backward(
            gh,
            gt.to(table.dtype),
            None if proj is None else gp.to(proj.dtype),
            None if not need_bias else gb.to(bias.dtype),
        )
        ctx.mark_non_differentiable(ce)
        return total, ce

    @staticmethod
    def backward(ctx, g, _):
        gh, gt, gp, gb = ctx.saved_tensors
        return (
            gh * g,
            gt * g,
            None if gp is None else gp * g,
            None, None, None, None, None, None,
            None if gb is None else gb * g,
        )
