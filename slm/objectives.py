"""The training objective: what the loss holds each pass of the loop to, and how it is scored (`SLM.loss` is the entry point,
and its docstring says what each term asks).

`SLM.loss` takes a batch's targets and the tokens that explore from `targets`, runs the conversation pass (`SLM.forward`
with `deep`), reads its result by name (`Passes`) and hands it to `objective`: the tokens every pass says, the places it
points at, the stop gate, the `says` gate and the writes. Changing a term of the loss is a change here; what the model has
to run for it is what `Passes` names.
"""
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from .head import HEAD, _Head
from .layers import block_mask_2chunk, wide
from .tok import PAD


class Passes(NamedTuple):
    """What the training pass gives the objective (`SLM.forward` with `deep`), by name. None where the model has no such part.
    h      (R, B, T, d): each pass's states, normed: the loop's (what a token says goes through the coda: `objective`)
    stop   (R, B, T): the stop gate's logits after each pass
    ran    (R, B, T) bool: the tokens that ran each pass
    table  the token table (None where the objective scores with its two factors: `forward`'s `head`)
    keys   with `point`: each position's key for being pointed at (None where nothing is pointed at: `forward`'s `keyed`)
    late   with `far`: the passes after the first `max_loops` of the tokens in `far` (`SLM.beyond`): their rows and positions
           (K,), states (S, K, d), stop logits and which ran (S, K), and with a coda their states before the norm
    coda   with a coda: every pass's states before the norm (R, B, T, d) and the final states (B, T, d)"""
    h: torch.Tensor
    stop: torch.Tensor
    ran: torch.Tensor
    table: torch.Tensor = None
    keys: torch.Tensor = None
    late: tuple = None
    coda: tuple = None

    @classmethod
    def read(cls, out, c, far):
        """`forward`'s list with `deep` (h, stop, ran and the table, then the keys with `point`, the later passes with `far`,
        the coda's states with a coda: each there only where the model has it) -> its parts by name."""
        h, stop, ran, table, *more = out
        keys = more.pop(0) if c.point else None
        late = more.pop(0) if far is not None else None
        coda = more.pop(0) if c.coda else None
        return cls(h, stop, ran, table, keys, late, coda)


def targets(c, idx, think, thoughts, points, p_seq, p_think, p_chain, calm, once, far):
    """What the passes of a training batch are held to, and which tokens explore: run every pass, whatever the gate says, so
    that the gate is shown what more passes buy (`SLM.loss`: `p_seq`, `p_think`, `p_chain`, `calm`; `once`: the positions
    held to pass 0, which never explore). The random draws are made in this order: the sequences, the thinking positions,
    the positions with a chain of thought.
    Returns explore (B, T) bool; at, the data's thoughts each at the position that says it (None without thoughts); given,
    the same or -1 everywhere (what `forward` reads back); aim, the data's places so moved (with `point`); far, the rows and
    positions of the tokens whose chains go on past `max_loops` (None where there are none)."""
    dev = idx.device
    D, opened = c.max_loops, c.top > c.max_loops
    explore = (torch.rand(len(idx), 1, device=dev) < p_seq) | (think & (torch.rand(idx.shape, device=dev) < p_think))
    at = None if thoughts is None else F.pad(thoughts[..., 1:], (0, 1), value=-1)  # the thoughts for the token after position t sit at t + 1
    if p_chain and at is not None:
        explore = explore | ((at[:, 0, 0] >= 0) & (torch.rand(idx.shape, device=dev) < p_chain))
    if calm is not None:
        explore = explore & ~calm
    if once is not None:
        explore = explore & ~once
    given = at if at is not None else torch.full((len(idx), D - 1, c.slots, idx.shape[1]), -1, device=dev)
    aim = None  # where each pass points, at the position that says it, as the thoughts are
    if c.point:
        aim = F.pad(points[..., 1:], (0, 1), value=-1) if points is not None else torch.full((len(idx), D - 1, 2, idx.shape[1]), -1, device=dev)
    assert opened or given.shape[1] == D - 1, "chains of thought longer than the model has passes for: it needs a `cap`"
    if opened and given.shape[1] >= D:  # chains longer than the passes every token runs: their tokens run every pass of their chain
        far = ((given[:, D - 1, 0] >= 0).nonzero() if far is None else far).to(dev)
        explore.index_put_((far[:, 0], far[:, 1]), torch.ones((), dtype=torch.bool, device=dev))
    else:
        far = None
    far = far if far is not None and len(far) else None
    return explore, at, given, aim, far


def _gather_pass_entry(entry, b_idx, t_idx, detach=False):
    """Gather `(len(b_idx), d)` from a dense `(B, T, d)` tensor or compact `("sparse", base, val_k, b, t, slot_map)`."""
    if not isinstance(entry, tuple):
        return entry.detach()[b_idx, t_idx] if detach else entry[b_idx, t_idx]
    _, base, val_k, _, _, slot_map = entry
    idx = slot_map[b_idx, t_idx]
    if detach:
        return torch.where((idx >= 0)[:, None], val_k.detach()[idx.clamp(min=0).long()].to(base.dtype), base.detach()[b_idx, t_idx])
    from .sparse_gather import sparse_overlay_gather
    return sparse_overlay_gather(base[b_idx, t_idx], val_k, idx, idx >= 0, unique_idx=False)


def _gather_pass_seq(seq, r_idx, b_idx, t_idx, unique_rbt=False):
    """Gather `seq[r_idx, b_idx, t_idx]` from stacked `(R, B, T, d)` tensor or unstacked tuple of dense/sparse passes (`V-3`).
    When `r_idx` contains out-of-range late passes (`>= len(seq)`), dense tensors clamp to `len(seq) - 1`, whereas sparse
    entries skip them naturally (`r_idx == ri` is False), keeping `(ri, b, t)` unique when `unique_rbt=True`."""
    if isinstance(seq, torch.Tensor):
        return seq[r_idx.clamp(max=len(seq) - 1), b_idx, t_idx]
    if len(r_idx) == 0:
        ref = seq[0][1] if isinstance(seq[0], tuple) else seq[0]
        return ref.new_zeros(0, ref.shape[-1])
    out = _gather_pass_entry(seq[0], b_idx, t_idx)
    if len(seq) == 1:
        return out
    from .sparse_gather import sparse_multi_pass_gather, sparse_overlay_gather
    cached_sm = None
    cached_idx = None
    ri = 1
    n_seq = len(seq)
    while ri < n_seq:
        e = seq[ri]
        if isinstance(e, tuple):
            sm = e[5]
            rj = ri + 1
            while rj < n_seq and isinstance(seq[rj], tuple) and seq[rj][5] is sm:
                rj += 1
            if sm is not cached_sm:
                cached_sm = sm
                cached_idx = sm[b_idx, t_idx]
            if rj - ri >= 2:
                val_stack = torch.stack([seq[j][2].to(out.dtype) for j in range(ri, rj)], 0)
                out = sparse_multi_pass_gather(out, val_stack, cached_idx, r_idx, ri, unique_idx=unique_rbt)
            else:
                mask = (r_idx == ri) & (cached_idx >= 0)
                out = sparse_overlay_gather(out, e[2], cached_idx, mask, unique_idx=unique_rbt)
            ri = rj
        else:
            out = torch.where((r_idx == ri)[:, None], e[b_idx, t_idx].to(out.dtype), out)
            ri += 1
    return out


def _gather_all_passes(seq, ob, ot, detach=False):
    """Gather `seq[:, ob, ot]` -> `(R, K, d)` from stacked tensor or unstacked tuple of dense/sparse passes (`V-3`)."""
    if isinstance(seq, torch.Tensor):
        return seq.detach()[:, ob, ot] if detach else seq[:, ob, ot]
    return torch.stack([_gather_pass_entry(s, ob, ot, detach=detach) for s in seq], 0)


def said(model, coda, hs, rows, slot, step, stop, ran, cis, bare, late, lstep, l0_idx=None, precomp=None, sparse_coda=False):
    """What the rows the loss looks at say through the coda (`Config.coda`): each pass a token runs, as the token would say it
    had it stopped there, the tokens before it shown where each one's gate stops (`SLM._coda_held`).
    coda, late: `Passes`'; hs: the loop's states of the rows (`objective`'s `found`: rows (F,), flat places in (R, B, T), and
    their slots), then those of the passes after the first R of the tokens in `late` (either all S * K when `l0_idx` is None,
    or the compacted `len(l0_idx)` slot-0 rows indexed by `l0_idx` in [0, S * K); lstep (S, K, slots): what the data has for
    each), then the rest. `precomp`: optional `(held, at, n)` precomputed by `objective()` to avoid redundant `_coda_held` and
    GPU->CPU count syncs.
    -> hs, the first slot of a pass that says the token through the coda (with gradients), and for the halt's targets at a
    pass that says a step of a chain (not where the batch is `bare`): those rows' places in hs, ascending, and what they say
    through the coda (no gradient: with one, all they brought back was zeros; 20 November, a review's part 2, item 4), else
    None, None.
    The coda runs once over the held states (`_coda_kv`), the keys laid out as everywhere else: where a row's pass is the one
    whose state its token is held at (every row of most batches of stories, nearly every one of the others, most of pass 0 in a
    batch of tasks, and a stopped token's own stop pass), that is what the row says, the same numbers to rounding. The other
    rows go a few at a time (`_coda_rows`): the keys|values that run made of the held states, and the row's own query and key.
    Each with a gradient only where a row that says the token reads it. Until the evening of 20 November pass 0 of every token
    went through a second, masked attention over 3C keys, and (R, B, T, d) copies of what every pass said were made for the
    rows (the second review of that day, part 2, item 1); then, for a few hours, the keys|values were a second run (a review of
    that day's changes, finding 5)."""
    (R, B, T), (xs, fin) = step.shape[:3], coda
    quick = torch.is_grad_enabled()  # (training: the coda's functions compiled, where `compile_conv(coda=True)` compiled them)
    if precomp is not None:
        held, at, n = precomp
    else:
        n = None
        if isinstance(xs, torch.Tensor) and xs.stride(0) == 0:  # every pass's states are the final ones, one tensor (`forward`: no token ran a pass after the first)
            held, at = fin, None
        else:
            held, at = model._coda_held(xs, fin, stop, ran, late=None if late is None else (late[0], late[1], late[3], late[4], late[5]), where=True)
    r, bt = rows // (B * T), rows % (B * T)
    tok = step[..., 0].flatten().index_select(0, rows) < 0
    hit = torch.ones_like(tok) if at is None else at.flatten().index_select(0, bt) == r  # the row's pass is the one its token is held at
    kind = torch.where(slot == 0, torch.where(tok, 1, 2) + 2 * hit, 0)  # 1, 3: a pass that says the token; 2, 4: a step of a chain; 3, 4: held there
    ib, it = bt // T, bt % T
    if late is not None:  # (the passes after the first R: none counted as held; their rows go by themselves)
        lb, lt, lran, lx = late[0], late[1], late[4], late[5]
        S, K = lran.shape
        if l0_idx is None:
            kind = torch.cat((kind, torch.where(lran, torch.where(lstep[..., 0] < 0, 1, 2), 0).flatten()))
            r = torch.cat((r, (R + torch.arange(S, device=r.device))[:, None].expand(S, K).flatten()))
            ib, it = torch.cat((ib, lb.expand(S, K).flatten())), torch.cat((it, lt.expand(S, K).flatten()))
        else:
            lran_f = lran.flatten().index_select(0, l0_idx)
            lstep_f = lstep[..., 0].flatten().index_select(0, l0_idx)
            kind = torch.cat((kind, torch.where(lran_f, torch.where(lstep_f < 0, 1, 2), 0)))
            r = torch.cat((r, R + torch.div(l0_idx, K, rounding_mode="floor")))
            lk = l0_idx % K
            ib, it = torch.cat((ib, lb.index_select(0, lk))), torch.cat((it, lt.index_select(0, lk)))
    if bare:  # nothing for the halt's targets at a chain's steps
        kind = torch.where(kind % 2 == 0, 0, kind)
    if n is None:
        n = (kind[:, None] == torch.arange(1, 5, device=kind.device)).sum(0).tolist()  # the one wait (standalone caller)
    i1, i2, i3, i4 = kind.argsort(stable=True)[len(kind) - sum(n):].split(n)  # each kind's rows, in their order

    def own(i):  # what the rows i say through the coda run by themselves
        if not len(i):
            return hs.new_zeros(0, hs.shape[1])
        u = _gather_pass_seq(xs, r.index_select(0, i), ib.index_select(0, i), it.index_select(0, i), unique_rbt=True)
        if late is not None:  # (a row of a pass after the first R: its state there)
            if l0_idx is None:
                if S * K > 0:
                    u = torch.where((i < len(rows))[:, None], u, lx.flatten(0, 1).index_select(0, (i - len(rows)).clamp(0, S * K - 1)).to(u.dtype))
            elif len(l0_idx):
                li = l0_idx.index_select(0, (i - len(rows)).clamp(0, len(l0_idx) - 1))
                u = torch.where((i < len(rows))[:, None], u, lx.flatten(0, 1).index_select(0, li).to(u.dtype))
        if u.dtype != hs.dtype:
            u = u.to(hs.dtype)
        return model.norm(model._coda_rows(u, kvs, cis, ib.index_select(0, i), it.index_select(0, i), quick)).to(hs.dtype)

    out = kvs = keep_bt = None

    def kept(i):  # what the rows i say through the coda over the held states
        if not len(i):
            return hs.new_zeros(0, hs.shape[1])
        bti = bt.index_select(0, i)
        if keep_bt is not None:
            return out.index_select(0, torch.searchsorted(keep_bt, bti))
        return out.index_select(0, bti)

    if n[2] + n[3]:  # the coda over the held states and each block's keys|values of them, one run
        bm_doc = getattr(model, "_bm_doc", None)
        do_ck = quick and bool(n[0] + n[2]) and getattr(model, "coda_ckpt", False) and len(model.coda) >= 2 and not torch.compiler.is_compiling()
        use_sparse = False
        if sparse_coda and bm_doc is None and len(model.coda) >= 1 and not torch.compiler.is_compiling():
            bt_need = bt.index_select(0, i3) if (bare or not n[3]) else torch.cat((bt.index_select(0, i3), bt.index_select(0, i4)))
            cand_bt = torch.unique(bt_need, sorted=True)
            if len(cand_bt) > 0 and len(cand_bt) * 4 < B * T * 3:
                keep_bt = cand_bt
                use_sparse = True
        if use_sparse:
            kb, kt = torch.div(keep_bt, T, rounding_mode="floor"), keep_bt % T
            with torch.set_grad_enabled(quick and bool(n[0] + n[2])):
                out_k, kvs = model._coda_kv_sparse(held, cis, kb, kt, ckpt_prefix=do_ck, quick=quick)
            with torch.set_grad_enabled(quick and bool(n[2])):
                out = model.norm(out_k).to(hs.dtype)  # (K_c, d)
        else:
            with torch.set_grad_enabled(quick and bool(n[0] + n[2])):
                if bm_doc is not None:
                    if do_ck:
                        use_qck = model.quick_coda_kv_ckpt_doc is not None
                        out, kvs = model.quick_coda_kv_ckpt_doc(held, cis, bm_doc) if use_qck else model._coda_kv_ckpt(held, cis, bm=bm_doc)
                    else:
                        use_qck = quick and model.quick_coda_kv_doc is not None
                        out, kvs = model.quick_coda_kv_doc(held, cis, bm_doc) if use_qck else model._coda_kv(held, cis, bm=bm_doc)
                elif do_ck:
                    use_qck = model.quick_coda_kv_ckpt is not None
                    bm_c = block_mask_2chunk(held.shape[1], model.c.chunk, held.device) if use_qck else None
                    out, kvs = model.quick_coda_kv_ckpt(held, cis, bm_c) if use_qck else model._coda_kv_ckpt(held, cis)
                else:
                    use_qck = quick and model.quick_coda_kv is not None
                    bm_c = block_mask_2chunk(held.shape[1], model.c.chunk, held.device) if use_qck else None
                    out, kvs = model.quick_coda_kv(held, cis, bm_c) if use_qck else model._coda_kv(held, cis)
            with torch.set_grad_enabled(quick and bool(n[2])):
                out = model.norm(out).to(hs.dtype).flatten(0, 1)  # (B * T, d)
    elif n[0] + n[1]:  # (no row's pass is the one its token is held at, which is rare: the keys|values alone, the last block not run)
        with torch.set_grad_enabled(quick and bool(n[0])):
            kvs = model._coda_finals(held, cis)
    if n[2]:
        hs = hs.index_put((i3,), kept(i3))
    if n[0]:
        hs = hs.index_put((i1,), own(i1))
    if bare:
        return hs, None, None
    with torch.no_grad():
        fix, ahead = torch.cat((i2, i4)).sort()
        return hs, fix, torch.cat((own(i2), kept(i4))).index_select(0, ahead)


def _point_ce_smooth(sc, gl, point_ls: float):
    """Masked label-smoothed pointer CE strictly over finite (valid window + nowhere) positions."""
    valid = torch.isfinite(sc)
    lsm = F.log_softmax(sc, -1)
    nll = -lsm.gather(1, gl.clamp(min=0)[:, None])[:, 0]
    smooth = -(torch.where(valid, lsm, 0.0).sum(-1) / valid.sum(-1).clamp(min=1))
    return torch.where(gl >= 0, (1.0 - point_ls) * nll + point_ls * smooth, 0.0).view(-1, 2).sum(1)


POINT_CE = {"fn": _point_ce_smooth}


def _ponder(logits, cost, ran, weight):
    """PonderNet expected loss (Banino et al., 2021) over the passes each position ran (`ran`: (P, ...)).
    logits, cost: (P, ...), stop logits and per-pass total cost (ce + beta * r, detached); weight: (...).
    -> sum over positions of weight * (sum_r p_r * cost_r - min_{r ran} cost_r), >= 0."""
    last = (ran.sum(0) - 1).clamp(min=0)
    r = torch.arange(len(logits), device=logits.device).view(-1, *[1] * (logits.dim() - 1))
    went = r < last
    go = torch.where(went, F.logsigmoid(-logits), 0.0)
    p = torch.where(r <= last, (go.cumsum(0) - go + torch.where(went, F.logsigmoid(logits), 0.0)).exp(), 0.0)
    cost, counted = torch.where(ran, cost, 0.0), weight > 0
    least = torch.where(ran, cost, torch.inf).amin(0)
    return torch.where(counted, weight * ((p * cost).sum(0) - torch.where(counted, least, 0.0)), 0.0).sum()


def objective(model, run, idx, weight, cis, explore, at, given, aim, once, calm, sheets, spent, idle, points, point_rows, keyed, bare, rest,
              delta, regret, calm_cost, halt_weight, says_weight, slot_weight, point_weight, write_cost, block, drop=None, nf=0, u1_rand=None, u1_score=None, u1_gdrop=None,
              task_ls=0.0, point_ls=0.0, task_zloss=0.0, no_says=None, retro_spent=None, retro_write_cost=0.0, retro_write_target=0.08,
              aux_sample=1.0, sparse_coda=False):
    """The loss of a training batch and its statistics, from what the pass gave (`run`, a `Passes`), the batch's targets
    (`targets`; `cis`: the rotary table the pass had) and `SLM.loss`'s settings, each term as `SLM.loss` describes it.
    spent: every write gate's sum, of the sets and of the pass; idle: weights that only parts not run here use (a gradient
    of zero for each); bare: nothing in the batch is read back (`fed_rows` empty).
    drop (B, steps, T) bool or None: passes withheld by U2(a) step_drop / whole_drop (scored on nothing, says not asked).
    nf: number of chain rows at the front of `late` (rows from `nf` on are U2(c) silent passes)."""
    c, dev = model.c, idx.device
    opened = c.top > c.max_loops
    h, stop, ran, coda, late = run.h, run.stop, run.ran, run.coda, run.late
    tokens = (idx != PAD).sum() + (0 if sheets is None else (sheets != PAD).sum())
    write = sum(spent) / tokens
    R, (B, T) = len(h), idx.shape
    y, w = F.pad(idx[:, 1:], (0, 1), value=PAD), F.pad(weight[:, 1:], (0, 1))  # position t predicts token t + 1; the last predicts nothing
    real = y != PAD
    w_denom = w.sum()  # fixed denominator before aux subsampling so expected aux loss & answer weights stay exact
    first = lambda g: g[:, :R] if g.shape[1] >= R else F.pad(g, (0, 0, 0, 0, 0, R - g.shape[1]), value=-1)  # what the data has for the R passes
    step = first(given).permute(1, 0, 3, 2)    # (R, B, T, slots): what each pass should say, -1 = the token itself
    steps = (step[..., 0] >= 0) & ran          # (R, B, T): the passes that say a step of a chain
    if 0.0 < aux_sample < 1.0 and torch.is_grad_enabled():
        # Unbiased importance-sampled subsampling of pass-0 prompt-auxiliary tokens (`0 < w <= 0.15`):
        # retain 100% of answers, reasoning/chain tokens, multi-pass/explored tokens, and prose (`w >= 1.0`).
        aux_cand = (w > 0) & (w <= 0.15) & real & ~explore & ~steps.any(0) & (ran.sum(0) == 1)
        keep_aux = torch.rand(w.shape, device=dev) < aux_sample
        w = torch.where(aux_cand, torch.where(keep_aux, w * (1.0 / aux_sample), w.new_zeros(())), w)
    used = (ran & (w > 0)) | (explore & real)  # (R, B, T): where the loss looks
    token = ran.to(w.dtype) * ~steps           # ... and the passes that say the token itself, which share one weight
    count = token.sum(0)
    if late is not None and len(late[0]) > nf:  # U2(c): silent passes past R share the token's weight with the passes before
        count = count.index_put((late[0][nf:], late[1][nf:]), late[4][:, nf:].sum(0).to(count.dtype), accumulate=True)
    coef = torch.where(steps, 1.0, token / count.clamp(min=1)) * w / w_denom  # d tok / d (that pass's loss there)
    if c.pass0_full and calm is not None and (rest or c.pass0_full > 1):  # U1-H: pass 0 keeps full weight on calm tokens
        keep0 = calm & real & (w > 0) & ~steps.any(0) & ~explore
        if once is not None:
            keep0 = keep0 & ~once
        c0 = torch.where(keep0, w / w_denom, coef[0])[None]
        if c.calm_later > 0:  # U1-H2: give explored calm passes r>=1 direct weight instead of starving at 1/n
            if c.calm_focus:
                # Exclude u1_rand easy calibration tokens from pass r>=1 token loss (they still calibrate halt)
                # and focus pass r>=1 weight by observable pass-0 uncertainty (p_(2)/H(p0)), normalized to mean 1.
                keep_l = keep0 & ~u1_rand if u1_rand is not None else keep0
                base_l = keep_l[None] & (token[1:] > 0)
                if u1_score is not None:
                    sc = u1_score.to(w.dtype)
                    act = keep_l & token[1:].any(0) & (sc > 0)
                    mean_sc = (sc * act).sum() / act.sum().clamp(min=1)
                    fw = torch.where(act, (sc / mean_sc.clamp(min=1e-6)).clamp(0.25, 4.0), 1.0)
                else:
                    fw = 1.0
                cl = torch.where(keep0[None] & (token[1:] > 0), torch.where(base_l, c.calm_later * fw * w[None] / w_denom, 0.0), coef[1:])
            else:
                cl = torch.where(keep0[None] & (token[1:] > 0), c.calm_later * w[None] / w_denom, coef[1:])
        else:
            cl = coef[1:]
        coef = torch.cat((c0, cl))
    lost = None
    if drop is not None:  # U2(a) / whole_drop: withheld passes are scored on nothing and excluded from `says`
        lost = F.pad(drop.to(torch.uint8), (0, 0, 0, max(0, R - drop.shape[1])))[:, :R].transpose(0, 1).bool()
        coef = coef * ~lost
    tgt = torch.where(step[..., 0] >= 0, step[..., 0], y)
    N, BT = R * B * T, B * T
    n_sl = 1 if bare else c.slots
    later = [] if bare else [((step[..., k] >= 0) & used).flatten() for k in range(1, c.slots)]  # a later slot is scored only where it holds something
    llost = lstep = lw = lcoef = ltgt = l0_need = lk_need = None
    if late is not None:  # passes after the first R: compact to active slot-0 rows + nonzero-weight secondary slots (exact math)
        lb, lt, lh, lstop, lran, *lx = late
        S, K = lran.shape
        after = lambda g: F.pad(g[lb, R:, :, lt], (0, 0, 0, max(0, S - (g.shape[1] - R))), value=-1)[:, :S].transpose(0, 1)
        lstep, lw = after(given), w[lb, lt]
        lcoef = lran * lw / w_denom
        if K > nf:  # U2(c): silent rows share their token's one weight
            lcoef = torch.where(torch.arange(K, device=dev) >= nf, lcoef / count[lb, lt].clamp(min=1), lcoef)
        if drop is not None:
            llost = after(drop[:, :, None].to(torch.int8))[..., 0] == 1
            lcoef = lcoef * ~llost
        ltgt = torch.where(lstep[..., 0] >= 0, lstep[..., 0], y[lb, lt])
        l0_need = torch.cat(((lran[:1] | ~lran.any(0, keepdim=True)), lran[1:]), 0) if S > 0 else lran
        lk_need = [(lcoef > 0) & (lstep[..., k] >= 0) for k in range(1, c.slots)]
    coda_held = n_coda_t = None
    if coda is not None:  # precompute coda held states + kind counts on GPU before the single combined sync
        xs_c, fin_c = coda
        if isinstance(xs_c, torch.Tensor) and xs_c.stride(0) == 0:
            held_c, at_c = fin_c, None
        else:
            held_c, at_c = model._coda_held(xs_c, fin_c, stop, ran, late=None if late is None else (late[0], late[1], late[3], late[4], late[5]), where=True)
        coda_held = (held_c, at_c)
        hit_g = torch.ones((R, B, T), dtype=torch.bool, device=dev) if at_c is None else (at_c[None] == torch.arange(R, device=dev)[:, None, None])
        kind0 = torch.where(used, torch.where(step[..., 0] < 0, 1, 2) + 2 * hit_g, 0)
        if bare:
            kind0 = torch.where(kind0 % 2 == 0, 0, kind0)
        n_coda_t = torch.stack([(kind0 == k).sum() for k in (1, 2, 3, 4)])
        if late is not None:
            lkind0 = torch.where(lran, torch.where(lstep[..., 0] < 0, 1, 2), 0)
            if bare:
                lkind0 = torch.where(lkind0 % 2 == 0, 0, lkind0)
            n_coda_t = n_coda_t + torch.stack([(lkind0 == k).sum() for k in (1, 2, 3, 4)])
    own_mask = last_calm = base_own = None
    if c.ponder_calm and calm is not None and rest:
        own_mask = calm & real & (w > 0) & ~steps.any(0) & ~explore & (ran.sum(0) > 1)
        if once is not None:
            own_mask = own_mask & ~once
        if u1_gdrop is not None:  # gate-dropped tokens ran alpha=1.0; keep calm halt unbiased on true step_gate passes
            own_mask = own_mask & ~u1_gdrop
    elif calm_cost and calm is not None and not (c.ponder_calm and calm is not None and rest):
        last_calm = ran.sum(0) - 1
        base_own = calm & real & (w > 0) & ~steps.any(0)
        if once is not None:
            base_own = base_own & ~once
        own_mask = base_own & (last_calm > 0)

    # Combine row-boundary counts, coda kind counts, and all active-index extractions into one nonzero + one tolist.
    masks = [used.flatten()] + later
    meta_parts = [used.flatten(1).sum(1)] + [lm.view(R, BT).sum(1) for lm in later]
    if late is not None:
        masks.append(l0_need.flatten())
        meta_parts.append(l0_need.sum().view(1))
        for mk in lk_need:
            masks.append(mk.flatten())
            meta_parts.append(mk.sum().view(1))
    if own_mask is not None:
        masks.append(own_mask.flatten())
        meta_parts.append(own_mask.sum().view(1))
    if n_coda_t is not None:
        meta_parts.append(n_coda_t)

    meta_cat = torch.cat(meta_parts)
    all_nz = torch.cat(masks).nonzero()[:, 0]
    meta = meta_cat.tolist()

    mpos = n_sl * R
    pts = [0]
    acc = 0
    for cnt in meta[:mpos]:
        acc += cnt
        pts.append(acc)
    n_found, n0 = pts[-1], pts[R]
    found = all_nz[:n_found]
    nz_pos, off = n_found, n_sl * N
    l0_idx = lk_idxs = None
    if late is not None:
        SK = S * K
        n_l0 = meta[mpos]; mpos += 1
        l0_idx = all_nz[nz_pos:nz_pos + n_l0] - off
        nz_pos += n_l0; off += SK
        lk_idxs = []
        for _ in range(1, c.slots):
            n_lk = meta[mpos]; mpos += 1
            lk_idxs.append(all_nz[nz_pos:nz_pos + n_lk] - off)
            nz_pos += n_lk; off += SK
    ob = ot = None
    if own_mask is not None:
        n_own = meta[mpos]; mpos += 1
        own_flat = all_nz[nz_pos:nz_pos + n_own] - off
        nz_pos += n_own; off += BT
        ob, ot = torch.div(own_flat, T, rounding_mode="floor"), own_flat % T
    n_coda = meta[mpos:mpos + 4] if n_coda_t is not None else None

    rows, slot = found % N, found // N
    flat = lambda t: t.flatten().index_select(0, rows)
    ts, cs, ys = flat(tgt), flat(coef), flat(y.expand(R, B, T))
    if isinstance(h, (tuple, list)):
        chunks_h = []
        for sr in range(n_sl * R):
            a, b_ = pts[sr], pts[sr + 1]
            if a < b_:
                sl, ri = sr // R, sr % R
                flat_bt = rows[a:b_] - ri * BT
                hi = h[ri]
                if isinstance(hi, tuple):
                    _, base_h, val_k, _, _, slot_map = hi
                    idx_s = slot_map.flatten().index_select(0, flat_bt)
                    p = val_k.index_select(0, idx_s.long()).to(base_h.dtype)
                else:
                    p = hi.flatten(0, 1).index_select(0, flat_bt)
                if sl > 0:
                    p = p.index_select(1, model.order[sl]) * model.flip[sl]
                chunks_h.append(p)
        ref_h = h[0][1] if isinstance(h[0], tuple) else h[0]
        hs = torch.cat(chunks_h, 0) if chunks_h else ref_h.new_zeros(0, ref_h.shape[-1])
    else:
        hs = h.flatten(0, 2).index_select(0, rows)  # (with a coda: `said`, below)
        if c.slots > 1 and not bare:  # a later slot's rows stand last, slot by slot (`found`): those alone are reshuffled, by a gather (a review's C5)
            cut = [pts[k * R] for k in range(1, c.slots)]
            part = list(hs.tensor_split(cut))
            hs = torch.cat([part[0]] + [p.index_select(1, model.order[k]) * model.flip[k] for k, p in enumerate(part[1:], 1)])
    if hs.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16:
        hs = hs.to(torch.bfloat16)
    used0 = rows[:n0], hs[:n0]  # (`says`: hs is replaced below, never written into, and its first slot's part stays the loop's states of those rows)
    for k in range(1, c.slots):
        ts = torch.where(slot == k, step[..., k].flatten().index_select(0, rows), ts)
        cs = torch.where(slot == k, slot_weight * cs, cs)
    if late is not None:  # compact late-pass packing: active slot-0 rows + nonzero-weight secondary slot rows only
        lh_flat = lh.flatten(0, 1).to(hs.dtype)
        ly_flat = y[lb, lt].expand(S, K).flatten()
        hs_parts = [hs, lh_flat.index_select(0, l0_idx)]
        ts_parts = [ts, ltgt.flatten().index_select(0, l0_idx)]
        cs_parts = [cs, lcoef.flatten().index_select(0, l0_idx)]
        ys_parts = [ys, ly_flat.index_select(0, l0_idx)]
        for k, lki in enumerate(lk_idxs, 1):
            if len(lki):
                hs_parts.append(model.slot(lh_flat.index_select(0, lki), k))
                ts_parts.append(lstep[..., k].flatten().index_select(0, lki))
                cs_parts.append(slot_weight * lcoef.flatten().index_select(0, lki))
                ys_parts.append(ly_flat.index_select(0, lki))
        hs = torch.cat(hs_parts, 0)
        ts = torch.cat(ts_parts, 0)
        cs = torch.cat(cs_parts, 0)
        ys = torch.cat(ys_parts, 0)
    fix = None
    if coda is not None:  # a pass that says the token is scored through the coda (a later slot and a pass that says a step of a chain: the loop's own)
        hs, fix, got = said(model, coda, hs, rows, slot, step, stop, ran, cis, bare, late,
                            None if late is None else lstep, l0_idx=l0_idx, precomp=(*coda_held, n_coda), sparse_coda=sparse_coda)
    hs = model.project_out(hs)
    out_b = model._out_bias()
    two = (model._vectors(), model.word.weight) if c.words and c.small_emb else (run.table, None)  # the table as its two factors, where it has them
    if torch.is_grad_enabled():
        tok, ce = _Head.apply(hs, *two, ys, ts, cs, HEAD["block"] if block is None else block, task_ls, task_zloss, out_b)
    else:
        two_ng = (two[0].detach(), None if two[1] is None else two[1].detach())
        out_b_ng = None if out_b is None else out_b.detach()
        tok, ce = _Head.apply(hs.detach(), *two_ng, ys, ts, cs, HEAD["block"] if block is None else block, task_ls, task_zloss, out_b_ng)
    if fix is not None and len(fix):  # the halt's targets at the passes of a chain: what the token would be through the coda, had it stopped there
        with torch.no_grad():  # (the loss above scores those passes' own states on their steps)
            yy = ys.index_select(0, fix)
            two_ng = (two[0].detach(), None if two[1] is None else two[1].detach())
            out_b_ng = None if out_b is None else out_b.detach()
            got_o = model.project_out(got.detach())
            ce = ce.index_copy(0, fix, _Head.apply(got_o, *two_ng, yy, yy, cs.new_zeros(len(fix)), HEAD["block"] if block is None else block, 0.0, 0.0, out_b_ng)[1])
    lce = ce.new_zeros(S * K).index_copy_(0, l0_idx, ce[len(found):len(found) + len(l0_idx)]).view(S, K) if late is not None else None
    ce = ce.new_zeros(c.slots * N).index_copy_(0, found, ce[:len(found)])[:N].view(R, B, T)  # for the halt targets: the first slot's rows
    if c.point and points is not None and keyed:  # few rows: the passes that point, each scored on the two ends of its stretch
        b, r, t = (point_rows if point_rows is not None else (aim[:, :, 0] != -1).nonzero()).unbind(1)
        hp, cp = _gather_pass_seq(h, r, b, t, unique_rbt=True), coef[r.clamp(max=R - 1), b, t]
        if late is not None:  # ... those of the later passes among them
            k = torch.full((B, T), -1, device=dev).index_put((lb, lt), torch.arange(K, device=dev))[b, t].clamp(min=0)
            hp = torch.where((r >= R)[:, None], lh[(r - R).clamp(0, S - 1), k], hp)
            cp = torch.where(r >= R, lcoef[(r - R).clamp(0, S - 1), k], cp)
        where = aim[b, r, :, t]  # (K, 2); -2: a pass of a chain that points, which should point at nothing here
        fa_arg = where[:, 0] if c.point_span else None
        vis_p = None
        if c.point_vis:
            aim_src = aim if drop is None else torch.where(drop[:, :, None], -1, aim)
            base_p = (t // c.chunk - 1).clamp(min=0) * c.chunk
            vis_p = model.vis_from_points(aim_src, b, r, t, base_p)
        if c.nowhere:  # ... and is scored on it: "nowhere" is one more place, after the window's (shares query dropout mask)
            score, base, null = model.aims(hp, run.keys, b, t, with_null=True, first_at=fa_arg, vis=vis_p)
            score = torch.cat((wide(score), wide(null)[..., None]), -1)
            goal = torch.where(where == -2, score.shape[-1] - 1, where - base[:, None])
        else:
            score, base = model.aims(hp, run.keys, b, t, first_at=fa_arg, vis=vis_p)
            goal = torch.where(where == -2, -100, where - base[:, None])  # not scored
        sc, gl = wide(score).flatten(0, 1), goal.flatten()
        if point_ls > 0.0:
            # Masked label smoothing strictly over valid (finite) positions + nowhere (avoids NaN on -inf future mask!).
            use_pce = POINT_CE["fn"] is not _point_ce_smooth and sc.is_cuda and torch.is_grad_enabled() and len(sc) > 1
            if use_pce:
                torch._dynamo.maybe_mark_dynamic(sc, 0)
                torch._dynamo.maybe_mark_dynamic(gl, 0)
            miss = (POINT_CE["fn"] if use_pce else _point_ce_smooth)(sc, gl, float(point_ls))
        else:
            miss = F.cross_entropy(sc, gl, reduction="none").view(-1, 2).sum(1)
        tok = tok + point_weight * (cp * miss).sum()
    # The stop gate. A token's last pass is what the earlier ones are held against: the last of the R, or of its longer chain
    # (with `halt_best`, the best strictly later pass instead of ce[-1], so pass-1/2 wins aren't hidden by pass-7 drift).
    end = ce[-1]
    if late is not None:
        lend = lce.gather(0, (lran.sum(0) - 1).clamp(min=0)[None])[0]  # (K,): at the pass that says the token
        end = end.index_put((lb, lt), lend)
    if c.halt_best:
        fut = ce.clone()
        fut[-1] = torch.minimum(ce[-1], end)
        suf = fut.flip(0).cummin(0).values.flip(0)
        best_after = torch.cat((suf[1:], end[None]), 0) if opened else suf[1:]
        stop, gain = (wide(stop), ce - best_after) if opened else (wide(stop[:-1]), ce[:-1] - best_after)
    else:
        # With a cap above R the last of the R passes has a target as well: stop here (nothing is gained by a pass that is never
        # run), unless a chain goes on. That is what makes the cap a backstop: a token ends there only if its gate fails.
        stop, gain = (wide(stop), ce - end) if opened else (wide(stop[:-1]), ce[:-1] - end)  # what the passes after this one buy, in nats
    target = (gain <= delta).to(stop.dtype)  # 1 = stopping here costs nothing
    if rest:  # nothing explores (a batch of stories): this part is a sum of zeros, and the gate's weights get a gradient of zero from it
        num, den = stop.sum() * 0, stop.new_zeros((), dtype=torch.promote_types(stop.dtype, w.dtype))
    else:
        m = (explore & real).to(stop.dtype).expand(len(stop), -1, -1)
        each = F.binary_cross_entropy_with_logits(stop, target, reduction="none")
        if regret:
            each, m = each * (1 + regret * w * (gain - delta).clamp(0, 4)), m * w
        num, den = (each * m).sum(), m.sum()
    def _quiet_halt(ob, ot):
        q_chunk = getattr(model, "quiet_halt_chunk", 4096)
        xs_src = (coda[0] if coda is not None else model._xs_halt) if c.halt_delta else None
        x_pre = model._x_pre.detach() if c.halt_delta else None
        do_q_ckpt = torch.is_grad_enabled() and bool(getattr(model, "coda_ckpt", False)) and not torch.compiler.is_compiling()
        use_qh = model.training and model.quick_halt_only is not None and not torch.compiler.is_compiling()

        def _one(b_c, t_c):
            hk = _gather_all_passes(h, b_c, t_c, detach=True)
            if c.halt_delta:
                x_cur = _gather_all_passes(xs_src, b_c, t_c, detach=True)
                x_prev = torch.cat((x_pre[b_c, t_c][None], x_cur[:-1]), 0)
                if use_qh and hk.numel() > hk.shape[-1]:
                    d = hk.shape[-1]
                    return wide(model.quick_halt_only(hk.reshape(-1, d), x_cur.reshape(-1, d), x_prev.reshape(-1, d)).view(hk.shape[:-1]))
                return wide(model._halt(hk, x_cur, x_prev))
            return wide(model.halt(hk).squeeze(-1))

        K = len(ob)
        if q_chunk >= 2 and K > q_chunk:
            n_ch = (K + q_chunk - 1) // q_chunk
            base, rem = divmod(K, n_ch)
            parts, pos = [], 0
            for ci in range(n_ch):
                sz = base + (1 if ci < rem else 0)
                b_c, t_c = ob[pos:pos + sz], ot[pos:pos + sz]
                parts.append(_grad_ckpt(_one, b_c, t_c, use_reentrant=False) if do_q_ckpt else _one(b_c, t_c))
                pos += sz
            return torch.cat(parts, 1)
        return _grad_ckpt(_one, ob, ot, use_reentrant=False) if do_q_ckpt else _one(ob, ot)
    def _late_gain():
        if not c.halt_best:
            return lce - lend
        lfut = torch.where(lran, lce, torch.inf)
        lsuf = lfut.flip(0).cummin(0).values.flip(0)
        s_idx = torch.arange(S, device=dev)[:, None]
        l_last = (lran.sum(0) - 1).clamp(min=0)[None]
        lbest = torch.where(s_idx < l_last, torch.cat((lsuf[1:], lend[None]), 0), lend[None])
        return lce - lbest
    if c.ponder_calm and calm is not None and rest:  # U1-H: calm-only open-text halt (pure rest batches only; never spike mixed task batches)
        if len(ob) and R > 1:
            pw = w[ob, ot]
            if u1_rand is not None and c.explore_rand > 0:  # capped IS weight for random easy calibration tokens
                cap_is = c.rand_is if c.rand_is > 0 else (20.0 if c.halt_best else 2.0)
                pw = torch.where(u1_rand[ob, ot], pw * min(1.0 / c.explore_rand, cap_is), pw)
            rr = torch.arange(R, device=dev)[:, None]
            cost = ce[:, ob, ot].detach() + c.ponder_calm * rr.to(ce.dtype)
            quiet = _quiet_halt(ob, ot)
            if c.halt_best:  # unbiased 1-step cost-sensitive BCE: exact Bayes threshold E[ce_r - ce_{r+1}] > beta, zero winner's curse & zero vanishing grad
                ran_k = ran[:, ob, ot]
                dec = ran_k[:-1] & ran_k[1:]
                net_g = torch.where(dec, cost[:-1] - cost[1:], 0.0)
                tgt_k = (net_g <= 0.0).to(quiet.dtype)
                bce_k = F.binary_cross_entropy_with_logits(quiet[:-1], tgt_k, reduction="none")
                wk = pw[None] * dec.to(quiet.dtype) * net_g.abs().clamp(max=4.0)
                p_num, p_den = (bce_k * wk).sum(), wk.sum()
            else:
                p_num, p_den = _ponder(quiet, cost, ran[:, ob, ot], pw), pw.sum()
        else:
            p_num = sum(p.sum() for p in model._halt_params()) * 0
            p_den = w.new_zeros(())
        if late is not None:
            gain, m = _late_gain(), lran.to(stop.dtype)
            each = F.binary_cross_entropy_with_logits(wide(lstop), (gain <= delta).to(stop.dtype), reduction="none")
            if regret:
                each, m = each * (1 + regret * lw * (gain - delta).clamp(0, 4)), m * lw
            num, den = num + (each * m).sum(), den + m.sum()
        halt = (stop.sum() * 0 if rest else num / den.clamp(min=1e-6 if regret else 1)) + p_num / p_den.clamp(min=1e-6)
    else:
        if calm_cost and calm is not None:  # `calm_cost`: the positions that obey the gate teach it from the passes it let them run
            last = last_calm  # (B, T): the last pass a token ran (the passes a token runs are the first ones)
            own = ran[:len(stop)] & base_own  # every pass after which the gate decided for such a position
            took = own.to(stop.dtype)  # a pass the token stopped after says nothing and counts 0
            den = den + (took * w if regret else took).sum()
            # Evaluate `_halt` sparsely on `last > 0` tokens and per pass (no full `(R, B, T, d)` stack / fp32 temp spike).
            wb, wt = ob, ot
            if len(wb) and len(stop):
                last_k = last[wb, wt]
                ce_last_k = ce[last_k, wb, wt].detach()
                wk = w[wb, wt] if regret else None
                xs_src = (coda[0] if coda is not None else model._xs_halt) if c.halt_delta else None
                for r in range(len(stop)):
                    left_r = last_k - r
                    went_r = ((left_r > 0) & own[r, wb, wt]).to(stop.dtype)
                    net_r = ce[r, wb, wt].detach() - ce_last_k - calm_cost * left_r
                    if c.halt_delta:
                        x_prev_r = model._x_pre[wb, wt].detach() if r == 0 else _gather_pass_entry(xs_src[r - 1], wb, wt, detach=True)
                        quiet_r = wide(model._halt(_gather_pass_entry(h[r], wb, wt, detach=True), _gather_pass_entry(xs_src[r], wb, wt, detach=True), x_prev_r))
                    else:
                        quiet_r = wide(model.halt(_gather_pass_entry(h[r], wb, wt, detach=True)).squeeze(-1))  # the gate's logit there, with no gradient into the layers
                    each_r = F.binary_cross_entropy_with_logits(quiet_r, (net_r <= delta).to(stop.dtype), reduction="none")
                    if regret:
                        each_r, went_r = each_r * (1 + regret * wk * (net_r - delta).clamp(0, 4)), went_r * wk
                    num = num + (each_r * went_r).sum()
            else:
                num = num + sum(p.sum() for p in model._halt_params()) * 0
        if late is not None:
            gain, m = _late_gain(), lran.to(stop.dtype)
            each = F.binary_cross_entropy_with_logits(wide(lstop), (gain <= delta).to(stop.dtype), reduction="none")
            if regret:
                each, m = each * (1 + regret * lw * (gain - delta).clamp(0, 4)), m * lw
            num, den = num + (each * m).sum(), den + m.sum()
        halt = num / den.clamp(min=1e-6 if regret else 1)
    says = tok.new_zeros(())
    if c.feed and at is not None:  # which slots of which passes hold a thought, wherever the loss looks
        n = R if opened else R - 1  # a pass is asked where another can follow it and read the thought back
        # Asked where the loss looks (`used`) and nowhere else: the first slot's rows of `found`, those of the first n passes (all of
        # them with a cap above R). Until 20 November every row of the n passes was asked and most counted 0 (a third review's item B)
        at0, h0 = used0
        want = (step >= 0).flatten(0, 2).index_select(0, at0).to(stop.dtype)
        m = (at0 < n * B * T) if lost is None else (at0 < n * B * T) & ~lost.flatten().index_select(0, at0)
        if no_says is not None:
            m = m & ~no_says.flatten().index_select(0, at0 % (B * T))
        m = m.to(stop.dtype)
        if c.point:
            # With a place for "nowhere" a pass that should point at nothing still POINTS, as far as this gate goes: whether
            # there is a place is the pointer's to say (`nulls`). Left to the gate, which reads the pass's state alone, a listed
            # file was found 51% of the time although the pointer had its place above "nowhere" every time (17 November).
            points_at = lambda a: a != -1 if c.nowhere else a >= 0
            want = torch.cat((want, points_at(first(aim)[:, :, 0]).transpose(0, 1).flatten().index_select(0, at0)[:, None].to(stop.dtype)), -1)
        weigh = lambda each, want: torch.cat((each[..., :1], slot_weight * (each[..., 1:] * want[..., :1])[..., :c.slots - 1],
                                              point_weight * (each[..., 1:] * want[..., :1])[..., c.slots - 1:]), -1).sum(-1)
        each = F.binary_cross_entropy_with_logits(wide(model.says(h0)), want, reduction="none")
        num, den = (weigh(each, want) * m).sum(), m.sum()  # a later slot, and pointing, are asked about only where there is a thought
        if late is not None:
            want = (lstep >= 0).to(stop.dtype)
            if c.point:
                want = torch.cat((want, points_at(after(aim)[..., 0])[..., None].to(stop.dtype)), -1)
            each = F.binary_cross_entropy_with_logits(wide(model.says(lh)), want, reduction="none")
            lm = lran if llost is None else lran & ~llost
            if no_says is not None:
                lm = lm & ~no_says[lb, lt][None]
            num, den = num + (weigh(each, want) * lm).sum(), den + lm.sum()
        says = num / den.clamp(min=1)
    if idle:
        tok = tok + 0 * sum(p.sum() for p in idle)
    retro_write = None
    retro_pen = 0.0
    if retro_spent:
        retro_toks = (idx != PAD).sum().clamp(min=1) * max(1, model.mem.retro_h)
        retro_write = sum(retro_spent) / retro_toks
        if retro_write_cost > 0.0:
            retro_pen = retro_write_cost * (retro_write - retro_write_target).clamp(min=0.0)
    return (tok + halt_weight * halt + says_weight * says + write_cost * write + retro_pen,
            {"tok": tok.detach(), "halt": halt.detach(), "says": says.detach(), "write": write.detach(),
             **({"retro_write": retro_write.detach()} if retro_write is not None else {}),
             **({"silent": model.silent_seen[0], "silent_pushed": model.silent_seen[1], "silent_run": model.silent_seen[2]}
                if model.silent_seen is not None else {}),
             **({"u1_ent": model.u1_seen[0], "u1_rand": model.u1_seen[1], "u1_open": model.u1_seen[2]}
                if model.u1_seen is not None else {})})
