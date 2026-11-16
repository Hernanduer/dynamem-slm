"""Prototype rewrites of the training step that compute the same loss and gradients as slm/model.py.

  topk_sparse  Overlay.code: the key expansion's top-k picks its units without keeping the dense
               (N, 4096) product for backward; the gradient of the chosen values is read from just
               those `active + 1` rows of R (one embedding_bag), instead of being scattered into a
               dense (N, 4096) tensor and multiplied by all of R.
  nosync       rope tables cached on the device; write_sets groups its sheets from a list made
               on the CPU (chunks_used) instead of unique() and nonzero() on the GPU.
  head         SLM.loss: one cross-entropy head for every pass at once. The positions it scores are
               found with one nonzero (two host syncs a step instead of about 35), and the gradient
               of the logits is formed block by block in the forward pass, so no (N, vocab) tensor
               outlives its block: --lean's memory without --lean's second forward of the head.
               The loss returns its statistics as tensors (no .item() before backward).

    import fast; fast.apply(model, topk_sparse=True, head=True)
"""
import types

import torch
import torch.nn.functional as F

import slm.model as model_mod
from slm.model import PAD


class _Top(torch.autograd.Function):
    """(q @ R.T).topk(k) whose backward touches only the k chosen rows of R."""

    @staticmethod
    def forward(ctx, q, R, k):
        top, idx = (q @ R.T).topk(k, dim=-1)
        ctx.save_for_backward(idx, R)
        ctx.qdtype = q.dtype
        ctx.mark_non_differentiable(idx)
        return top, idx

    @staticmethod
    def backward(ctx, gtop, _):
        idx, R = ctx.saved_tensors
        k = idx.shape[-1]
        g = F.embedding_bag(idx.reshape(-1, k), R.to(gtop.dtype), per_sample_weights=gtop.reshape(-1, k).contiguous(), mode="sum")
        return g.view(*idx.shape[:-1], R.shape[1]).to(ctx.qdtype), None, None


def code(self, q):
    if not hasattr(self, "R"):
        return q
    top, idx = _Top.apply(q, self.R, self.active + 1)
    on = top[..., :-1] - top[..., -1:]
    return idx[..., :-1], F.normalize(on, dim=-1)


class _Head(torch.autograd.Function):
    """Cross-entropy of rows h (N, d) scored by `table` (V, d) against y (no gradient: the halt
    targets) and against tgt, and S = sum_i coef_i * CE(tgt_i). The gradient of S is computed here,
    `block` rows at a time, and kept: backward only scales it.
    -> (S, CE against y, CE against tgt), the last two detached, float32."""

    @staticmethod
    def forward(ctx, h, table, y, tgt, coef, block):
        N = len(h)
        ce, said = (torch.empty(N, dtype=torch.promote_types(h.dtype, torch.float32), device=h.device) for _ in range(2))
        gh, gt = torch.empty_like(h), torch.zeros(table.shape, dtype=torch.promote_types(table.dtype, torch.float32), device=h.device)
        total = torch.zeros((), dtype=torch.promote_types(h.dtype, torch.float32), device=h.device)
        for s in range(0, N, block):
            hb, yb, tb, cb = h[s:s + block], y[s:s + block, None], tgt[s:s + block, None], coef[s:s + block, None]
            logits = F.linear(hb, table)
            lf = logits.float() if logits.dtype in (torch.bfloat16, torch.float16) else logits
            lse, cb = torch.logsumexp(lf, -1, keepdim=True), cb.to(lf.dtype)
            ce[s:s + block] = (lse - lf.gather(1, yb))[:, 0]
            sb = (lse - lf.gather(1, tb))[:, 0]
            said[s:s + block] = sb
            total += (sb * cb[:, 0]).sum()
            g = torch.exp(lf - lse).mul_(cb).scatter_add_(1, tb, -cb).to(logits.dtype)  # d S / d logits
            gh[s:s + block] = g @ table.to(g.dtype)
            gt += (g.T @ hb.to(g.dtype)).to(gt.dtype)
        ctx.save_for_backward(gh, gt.to(table.dtype))
        return total, ce, said

    @staticmethod
    def backward(ctx, gtotal, _ce, _said):
        gh, gt = ctx.saved_tensors
        return gh * gtotal, gt * gtotal, None, None, None, None


def loss(self, idx, weight, think, sheets=None, load_at=None, p_seq=0.5, p_think=0.25, delta=0.1, halt_weight=0.5, write_cost=0.0,
         thoughts=None, p_chain=0.0, block=8192, sheets_used=None):
    """SLM.loss with the head above. Same arguments, same loss and gradients; statistics as tensors.
    sheets_used: with `nosync` applied, how many chunks each sheet fills, read from the batch while
    it is still on the CPU (see `chunks_used`), so that writing the sets does not wait for the GPU."""
    dev = idx.device
    explore = (torch.rand(len(idx), 1, device=dev) < p_seq) | (think & (torch.rand(idx.shape, device=dev) < p_think))
    if p_chain and thoughts is not None:
        explore = explore | (F.pad(thoughts[:, 0, 1:] >= 0, (0, 1)) & (torch.rand(idx.shape, device=dev) < p_chain))
    spent = []
    sets = None if sheets is None else self.write_sets(sheets, spent=spent, **({"used": sheets_used} if sheets_used is not None else {}))
    h, stop, ran, table = self(idx, explore=explore, deep=True, sets=sets, load_at=load_at, spent=spent)
    tokens = (idx != PAD).sum() + (0 if sheets is None else (sheets != PAD).sum())
    write = sum(spent) / tokens
    R, (B, T) = len(h), idx.shape
    y, w = F.pad(idx[:, 1:], (0, 1), value=PAD), F.pad(weight[:, 1:], (0, 1))  # position t predicts token t + 1
    real = y != PAD
    used = (ran & (w > 0)) | (explore & real)  # (R, B, T); the last position never is
    ranf = ran.to(torch.promote_types(h.dtype, torch.float32))
    coef = ranf / ranf.sum(0) * w / weight[:, 1:].sum()  # d tok / d (CE of pass r at a position); the sum as SLM.loss takes it
    tgt = y.expand(R, B, T).clone()
    if thoughts is not None:
        step = F.pad(thoughts[:, :, 1:], (0, 1), value=-1).transpose(0, 1)[:R - 1]  # (R - 1, B, T)
        tgt[:R - 1] = torch.where(step >= 0, step, y)
    at = used.flatten().nonzero()[:, 0]        # the one place the head waits for the GPU
    tok, ce_sel, _ = _Head.apply(h.flatten(0, 2)[at], table, y.expand(R, B, T).flatten()[at], tgt.flatten()[at], coef.flatten()[at], block)
    ce = ce_sel.new_zeros(R * B * T).index_put_((at,), ce_sel).view(R, B, T)[:, :, :-1]
    target = (ce[:-1] - ce[-1] <= delta).float()
    m = (explore[:, :-1] & real[:, :-1]).float().expand(R - 1, -1, -1)
    halt = (F.binary_cross_entropy_with_logits(stop[:-1, :, :-1].float(), target, reduction="none") * m).sum() / m.sum().clamp(min=1)
    return tok + halt_weight * halt + write_cost * write, {"tok": tok.detach(), "halt": halt.detach(), "write": write.detach()}


_rope, _ROPE = model_mod.rope, {}


def rope(start, n, hd, device):
    """slm.model.rope, kept on the device for start 0 (the training pass) instead of being built on
    the CPU and copied over on every call; a blocking copy makes the host wait for the GPU."""
    if start:
        return _rope(start, n, hd, device)
    key = (n, hd, str(device))
    if key not in _ROPE:
        _ROPE[key] = _rope(0, n, hd, device)
    return _ROPE[key]


def chunks_used(sheets, chunk):
    """On the CPU batch: how many chunks each sheet fills, flattened as write_sets flattens them."""
    return (((sheets != PAD).sum(-1) + chunk - 1) // chunk).flatten().tolist()


def write_sets(self, sheets, sweeps=1, spent=None, used=None):
    """SLM.write_sets with its grouping read from `used` (a list) instead of from the GPU with
    unique() and nonzero(). Same groups in the same order, so the same sets and the same `spent`."""
    flat, C = sheets.flatten(0, 1), self.c.chunk
    if used is None:
        used = (((flat != PAD).sum(1) + C - 1) // C).tolist()  # one wait instead of one per group
    out = self.mem.M.new_zeros(len(flat), self.c.expand or self.c.dk, self.c.dv)
    for n in sorted(set(used) - {0}):
        rows = [i for i, u in enumerate(used) if u == n]
        size = max(1, 32768 // (n * C))
        for k in range(0, len(rows), size):
            at = torch.tensor(rows[k:k + size]).to(flat.device, non_blocking=True)
            out[at] = self.write_set(flat[at, :n * C], sweeps, spent)
    return out.unflatten(0, sheets.shape[:2])


def apply(model, topk_sparse=True, head=True, nosync=False):
    if nosync:
        model_mod.rope = rope
        model.write_sets = types.MethodType(write_sets, model)
    if topk_sparse:
        model.mem.code = types.MethodType(code, model.mem)
    if head:
        model.loss = types.MethodType(loss, model)
    return model
