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

from .head import HEAD, _Head
from .layers import wide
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
        explore[far[:, 0], far[:, 1]] = True
    else:
        far = None
    far = far if far is not None and len(far) else None
    return explore, at, given, aim, far


def objective(model, run, idx, weight, cis, explore, at, given, aim, once, calm, sheets, spent, idle, points, point_rows, keyed, bare, rest,
              delta, regret, calm_cost, halt_weight, says_weight, slot_weight, point_weight, write_cost, block):
    """The loss of a training batch and its statistics, from what the pass gave (`run`, a `Passes`), the batch's targets
    (`targets`; `cis`: the rotary table the pass had) and `SLM.loss`'s settings, each term as `SLM.loss` describes it.
    spent: every write gate's sum, of the sets and of the pass; idle: weights that only parts not run here use (a gradient
    of zero for each); bare: nothing in the batch is read back (`fed_rows` empty)."""
    c, dev = model.c, idx.device
    opened = c.top > c.max_loops
    h, stop, ran, coda, late = run.h, run.stop, run.ran, run.coda, run.late
    tokens = (idx != PAD).sum() + (0 if sheets is None else (sheets != PAD).sum())
    write = sum(spent) / tokens
    R, (B, T) = len(h), idx.shape
    y, w = F.pad(idx[:, 1:], (0, 1), value=PAD), F.pad(weight[:, 1:], (0, 1))  # position t predicts token t + 1; the last predicts nothing
    real = y != PAD
    used = (ran & (w > 0)) | (explore & real)  # (R, B, T): where the loss looks
    first = lambda g: g[:, :R] if g.shape[1] >= R else F.pad(g, (0, 0, 0, 0, 0, R - g.shape[1]), value=-1)  # what the data has for the R passes
    step = first(given).permute(1, 0, 3, 2)    # (R, B, T, slots): what each pass should say, -1 = the token itself
    steps = (step[..., 0] >= 0) & ran          # (R, B, T): the passes that say a step of a chain
    token = ran.to(w.dtype) * ~steps           # ... and the passes that say the token itself, which share one weight
    coef = torch.where(steps, 1.0, token / token.sum(0).clamp(min=1)) * w / w.sum()  # d tok / d (that pass's loss there)
    tgt = torch.where(step[..., 0] >= 0, step[..., 0], y)
    said = None  # with a coda: what each pass would say through it, normed, (R, B, T, d), where the loss looks
    if coda is not None:
        quick = torch.is_grad_enabled()  # (training: the coda's functions compiled, where `compile_conv(coda=True)` compiled them)
        finals = model.quick_finals if quick and model.quick_finals else model._coda_finals
        # Pass 0 is run by every token: through the coda over everything. A later pass, for the rows the loss looks at that ran it
        # (`_coda_rows`): with the fed positions held to pass 0 (`Config.fed_once`) the tokens the model produces, in a batch of
        # stories the few that go on. The coda reads the tokens before a token where each one's gate stops (`_coda_held`).
        xs, fin = coda
        if xs.stride(0) == 0:  # every pass's states are the final ones, one tensor (`forward`: no token ran a pass after the first). The
            # state each token held is then its final state, and pass 0 said through the coda is the coda over everything: `_coda`, the
            # same numbers to rounding (the keys laid out as `_coda` lays them), with no keys|values of the finals made apart and no
            # attention over 3C keys under a mask (20 November, a review's part 2, item 2: most batches of stories)
            kvs, said = None, (model.quick_coda if quick and model.quick_coda else model._coda)(fin, cis)
        else:
            kvs = finals(model._coda_held(xs, fin, stop, ran, late=None if late is None else (late[0], late[1], late[3], late[4], late[5])), cis)
            said = (model.quick_mixed if quick and model.quick_mixed else model._coda_mixed)(xs[0], kvs, cis)
        said = torch.cat((model.norm(said)[None].to(h.dtype), h[1:]))
        # A pass that says a step of a chain is read through the coda only for the halt's targets, with no gradient (below): its rows
        # run without one (20 November, a review's part 2, item 4; with one, all they brought back was zeros)
        for chain in (False, True):
            cr, cb, ct = (used[1:] & ((step[1:, ..., 0] >= 0) == chain)).nonzero(as_tuple=True)
            if len(cr):
                kvs = finals(fin, cis) if kvs is None else kvs
                with torch.set_grad_enabled(quick and not chain):
                    got = model.norm(model._coda_rows(xs[cr + 1, cb, ct], kvs, cis, cb, ct, cr + 1)).to(said.dtype)
                said = said.index_put((cr + 1, cb, ct), got)
    # A pass that says the token itself is scored through the coda; a pass that says a step of a chain is the loop's own (it is read back by the next
    # pass, and the slots read the loop's state)
    h_tok = h if said is None else torch.where((step[..., 0] < 0)[..., None], said, h)
    N = R * B * T
    later = [] if bare else [((step[..., k] >= 0) & used).flatten() for k in range(1, c.slots)]  # a later slot is scored only where it holds something
    found = torch.cat([used.flatten()] + later).nonzero()[:, 0]  # the one wait: entry k * N + i is slot k of row i
    rows, slot = found % N, found // N
    flat = lambda t: t.flatten().index_select(0, rows)
    hs, ts, cs, ys = h_tok.flatten(0, 2).index_select(0, rows), flat(tgt), flat(coef), flat(y.expand(R, B, T))
    if said is not None and c.slots > 1:  # a later slot reads the loop's state, also where the first slot holds nothing
        hs = torch.where((slot == 0)[:, None], hs, h.flatten(0, 2).index_select(0, rows))
    if c.slots > 1 and not bare:  # a later slot's rows stand last, slot by slot (`found`): those alone are reshuffled, by a gather (a review's C5)
        cut = torch.searchsorted(found, torch.arange(1, c.slots, device=dev) * N).tolist()
        part = list(hs.tensor_split(cut))
        hs = torch.cat([part[0]] + [p.index_select(1, model.order[k]) * model.flip[k] for k, p in enumerate(part[1:], 1)])
    for k in range(1, c.slots):
        ts = torch.where(slot == k, step[..., k].flatten().index_select(0, rows), ts)
        cs = torch.where(slot == k, slot_weight * cs, cs)
    if late is not None:  # the passes after the first R, of the few tokens with longer chains: every one of theirs is scored, with no wait
        lb, lt, lh, lstop, lran, *lx = late  # rows and positions (K,), states (S, K, d), stop logits and which ran (S, K); with a coda the states before the norm
        S, K = lran.shape
        after = lambda g: F.pad(g[lb, R:, :, lt], (0, 0, 0, max(0, S - (g.shape[1] - R))), value=-1)[:, :S].transpose(0, 1)  # the data's for passes R, R + 1, ...
        lstep, lw = after(given), w[lb, lt]  # (S, K, slots); a pass of these counts in full: a step, or the one that says the token
        lcoef = lran * lw / w.sum()
        ltgt = torch.where(lstep[..., 0] >= 0, lstep[..., 0], y[lb, lt])
        lh_tok = lh
        if said is not None:  # every pass these ran, through the coda: for the pass that says the token, and for the halt's targets (below)
            lsaid = lh
            for chain in (False, True):  # (a pass that says a step of a chain: for the halt's targets alone, with no gradient, as above)
                cs_, ck = (lran & ((lstep[..., 0] >= 0) == chain)).nonzero(as_tuple=True)
                if len(cs_):
                    kvs = finals(fin, cis) if kvs is None else kvs
                    with torch.set_grad_enabled(quick and not chain):
                        got = model.norm(model._coda_rows(lx[0][cs_, ck], kvs, cis, lb[ck], lt[ck], R + cs_)).to(lh.dtype)
                    lsaid = lsaid.index_put((cs_, ck), got)
            lh_tok = torch.where((lstep[..., 0] < 0)[..., None], lsaid, lh)
        hs = torch.cat([hs, lh_tok.flatten(0, 1)] + [model.slot(lh.flatten(0, 1), k) for k in range(1, c.slots)])
        ts = torch.cat([ts, ltgt.flatten()] + [lstep[..., k].flatten().clamp(min=0) for k in range(1, c.slots)])
        cs = torch.cat([cs, lcoef.flatten()] + [slot_weight * (lcoef * (lstep[..., k] >= 0)).flatten() for k in range(1, c.slots)])
        ys = torch.cat([ys] + [y[lb, lt].expand(S, K).flatten()] * c.slots)
    two = (model._vectors(), model.word.weight) if c.words and c.small_emb else (run.table, None)  # the table as its two factors, where it has them
    tok, ce = _Head.apply(hs, *two, ys, ts, cs, HEAD["block"] if block is None else block)
    if said is not None and not bare:  # the halt's targets at the passes of a chain: what the token would be through the coda, had it stopped there
        fix = ((slot == 0) & (flat(step[..., 0]) >= 0)).nonzero()[:, 0]  # (the loss above scores those passes' own states on their steps)
        got = [said.flatten(0, 2).index_select(0, rows.index_select(0, fix))]
        if late is not None:
            lfix = ((lstep[..., 0] >= 0) & lran).flatten().nonzero()[:, 0]
            got.append(lsaid.flatten(0, 1).index_select(0, lfix))
            fix = torch.cat((fix, len(found) + lfix))
        if len(fix):
            with torch.no_grad():
                yy = ys.index_select(0, fix)
                ce = ce.index_copy(0, fix, _Head.apply(torch.cat(got), *two, yy, yy, cs.new_zeros(len(fix)), HEAD["block"] if block is None else block)[1])
    lce = ce[len(found):len(found) + S * K].view(S, K) if late is not None else None
    ce = ce.new_zeros(c.slots * N).index_copy_(0, found, ce[:len(found)])[:N].view(R, B, T)  # for the halt targets: the first slot's rows
    if c.point and points is not None and keyed:  # few rows: the passes that point, each scored on the two ends of its stretch
        b, r, t = (point_rows if point_rows is not None else (aim[:, :, 0] != -1).nonzero()).unbind(1)
        hp, cp = h[r.clamp(max=R - 1), b, t], coef[r.clamp(max=R - 1), b, t]
        if late is not None:  # ... those of the later passes among them
            k = torch.full((B, T), -1, device=dev).index_put((lb, lt), torch.arange(K, device=dev))[b, t].clamp(min=0)
            hp = torch.where((r >= R)[:, None], lh[(r - R).clamp(0, S - 1), k], hp)
            cp = torch.where(r >= R, lcoef[(r - R).clamp(0, S - 1), k], cp)
        score, base = model.aims(hp, run.keys, b, t)
        where = aim[b, r, :, t]  # (K, 2); -2: a pass of a chain that points, which should point at nothing here
        if c.nowhere:  # ... and is scored on it: "nowhere" is one more place, after the window's
            score = torch.cat((wide(score), wide(model.nulls(hp))[..., None]), -1)
            goal = torch.where(where == -2, score.shape[-1] - 1, where - base[:, None])
        else:
            goal = torch.where(where == -2, -100, where - base[:, None])  # not scored
        miss = F.cross_entropy(wide(score).flatten(0, 1), goal.flatten(), reduction="none").view(-1, 2).sum(1)
        tok = tok + point_weight * (cp * miss).sum()
    # The stop gate. A token's last pass is what the earlier ones are held against: the last of the R, or of its longer chain.
    end = ce[-1]
    if late is not None:
        lend = lce.gather(0, (lran.sum(0) - 1).clamp(min=0)[None])[0]  # (K,): at the pass that says the token
        end = end.index_put((lb, lt), lend)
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
    if calm_cost and calm is not None:  # `calm_cost`: the positions that obey the gate teach it from the passes it let them run
        last = ran.sum(0) - 1  # (B, T): the last pass a token ran (the passes a token runs are the first ones)
        left = (last - torch.arange(R, device=dev)[:, None, None])[:len(stop)]  # the passes it ran after pass r
        own = ran[:len(stop)] & (calm & real & (w > 0) & ~steps.any(0))  # every pass after which the gate decided for such a position
        if once is not None:  # (not at a fed position: nothing is decided there, it stops after pass 0)
            own = own & ~once
        went = ((left > 0) & own).to(stop.dtype)  # it went on after pass r, by its own gate
        net = (ce - ce.gather(0, last.clamp(min=0)[None]))[:len(stop)].detach() - calm_cost * left  # what going on bought, less the passes' cost
        quiet = wide(model.halt(h[:len(stop)].detach()).squeeze(-1))  # the gate's logit there, with no gradient into the layers
        each = F.binary_cross_entropy_with_logits(quiet, (net <= delta).to(stop.dtype), reduction="none")
        took = own.to(stop.dtype)  # a pass the token stopped after says nothing and counts 0
        if regret:
            each, went, took = each * (1 + regret * w * (net - delta).clamp(0, 4)), went * w, took * w
        num, den = num + (each * went).sum(), den + took.sum()
    if late is not None:
        gain, m = lce - lend, lran.to(stop.dtype)
        each = F.binary_cross_entropy_with_logits(wide(lstop), (gain <= delta).to(stop.dtype), reduction="none")
        if regret:
            each, m = each * (1 + regret * lw * (gain - delta).clamp(0, 4)), m * lw
        num, den = num + (each * m).sum(), den + m.sum()
    halt = num / den.clamp(min=1e-6 if regret else 1)
    says = tok.new_zeros(())
    if c.feed and at is not None:  # which slots of which passes hold a thought, wherever the loss looks
        n = R if opened else R - 1  # a pass is asked where another can follow it and read the thought back
        want, m = (step[:n] >= 0).to(stop.dtype), used[:n].to(stop.dtype)
        if c.point:
            # With a place for "nowhere" a pass that should point at nothing still POINTS, as far as this gate goes: whether
            # there is a place is the pointer's to say (`nulls`). Left to the gate, which reads the pass's state alone, a listed
            # file was found 51% of the time although the pointer had its place above "nowhere" every time (17 November).
            points_at = lambda a: a != -1 if c.nowhere else a >= 0
            want = torch.cat((want, points_at(first(aim)[:, :n, 0]).transpose(0, 1)[..., None].to(stop.dtype)), -1)
        weigh = lambda each, want: torch.cat((each[..., :1], slot_weight * (each[..., 1:] * want[..., :1])[..., :c.slots - 1],
                                              point_weight * (each[..., 1:] * want[..., :1])[..., c.slots - 1:]), -1).sum(-1)
        each = F.binary_cross_entropy_with_logits(wide(model.says(h[:n])), want, reduction="none")
        num, den = (weigh(each, want) * m).sum(), m.sum()  # a later slot, and pointing, are asked about only where there is a thought
        if late is not None:
            want = (lstep >= 0).to(stop.dtype)
            if c.point:
                want = torch.cat((want, points_at(after(aim)[..., 0])[..., None].to(stop.dtype)), -1)
            each = F.binary_cross_entropy_with_logits(wide(model.says(lh)), want, reduction="none")
            num, den = num + (weigh(each, want) * lran).sum(), den + lran.sum()
        says = num / den.clamp(min=1)
    if idle:
        tok = tok + 0 * sum(p.sum() for p in idle)
    return (tok + halt_weight * halt + says_weight * says + write_cost * write,
            {"tok": tok.detach(), "halt": halt.detach(), "says": says.detach(), "write": write.detach()})
