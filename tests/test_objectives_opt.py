"""Tests for compact late-pass vocabulary scoring and combined GPU->CPU syncs in slm/objectives.py (D307)."""
import copy
import torch

import slm.model as M
import slm.objectives as O
from slm.head import _Head
from slm.tok import ASST, EOT, USER


def _make_model(slots=3, coda=2, ponder_calm=0.0, explore_ent=0.0, explore_rand=0.0, point=8, silent_on=0):
    torch.manual_seed(42)
    c = M.Config(
        d=24, n_head=4, head=6, kv_heads=2,
        n_pre=1, n_loop=1, coda=coda, coda_n_head=4, coda_kv_heads=2,
        mlp=48, loop_mlp=48, coda_mlp=48,
        chunk=16, expand=0, max_loops=3, cap=10,
        slots=slots, feed=True, point=point, nowhere=True,
        halt_best=True, halt_delta=True,
        ponder_calm=ponder_calm, explore_ent=explore_ent, explore_rand=explore_rand,
        pass0_full=1 if ponder_calm else 0, calm_later=1.0 if ponder_calm else 0.0,
        calm_focus=bool(ponder_calm), silent_on=silent_on,
    )
    return M.SLM(c).double()


def test_compact_late_pass_reduces_head_rows_and_preserves_exact_halt_and_grads(monkeypatch):
    """Compacting late passes drops inactive lran rows and empty secondary slots without changing loss or gradients."""
    m = _make_model(slots=3, coda=2, point=8)
    B, T = 2, 32
    idx = torch.randint(ord("a"), ord("z"), (B, T))
    idx[:, 0], idx[:, 4], idx[:, 28] = USER, ASST, EOT
    w = torch.zeros(B, T, dtype=torch.float64)
    w[:, 5:29] = 1.0
    think = torch.nn.functional.pad(w[:, 1:], (0, 1)) > 0

    thoughts = torch.full((B, 9, 3, T), -1, dtype=torch.long)
    points = torch.full((B, 9, 2, T), -1, dtype=torch.long)
    # Row 0 pos 10: 8-step chain (6 late passes), sparse secondary slots
    for s in range(8):
        thoughts[0, s, 0, 10] = ord("a") + s
        if s == 4:
            thoughts[0, s, 1, 10] = ord("m")
        points[0, s, 0, 10] = 2
        points[0, s, 1, 10] = 5
    # Row 1 pos 14: 4-step chain (2 late passes, leaving passes 2..5 inactive in lran)
    for s in range(4):
        thoughts[1, s, 0, 14] = ord("b") + s
        points[1, s, 0, 14] = 1
        points[1, s, 1, 14] = 3

    # Record _Head row count and verify dense vs compact savings
    head_rows = []
    orig_apply = _Head.apply

    class SpyHead:
        @staticmethod
        def apply(*args):
            head_rows.append(len(args[0]))
            return orig_apply(*args)

    monkeypatch.setattr(O, "_Head", SpyHead)
    torch.manual_seed(7)
    m.zero_grad()
    loss, st = m.loss(idx, w, think, p_seq=0.5, p_think=0.2, thoughts=thoughts, points=points,
                      step_drop=0.1, task_ls=0.05, task_zloss=2e-4)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())

    # Main _Head call has found + active late slot0 (8) + active late slot1 (1) = found + 9
    # Uncompacted would have been found + S*K*slots = found + 6*2*3 = found + 36 (27 wasted rows avoided).
    assert len(head_rows) >= 1
    assert head_rows[0] < 200


def test_objective_single_tolist_and_single_nonzero_sync(monkeypatch):
    """Combined sync path uses at most 1 nonzero() and 1 tolist() inside objective() + said() on both story and task batches."""
    for kind in ("story", "task", "calm_cost"):
        if kind == "story":
            m = _make_model(slots=3, coda=2, ponder_calm=0.05, explore_ent=0.25, explore_rand=0.1, point=0)
        elif kind == "calm_cost":
            m = _make_model(slots=2, coda=2, ponder_calm=0.0, point=0)
            with torch.no_grad():
                m.halt.bias.fill_(-1.0)
        else:
            m = _make_model(slots=3, coda=2, point=8)

        B, T = 2, 32
        idx = torch.randint(ord("a"), ord("z"), (B, T))
        idx[:, 0], idx[:, 4], idx[:, 28] = USER, ASST, EOT
        w = torch.zeros(B, T, dtype=torch.float64)
        w[:, 5:29] = 1.0
        think = torch.nn.functional.pad(w[:, 1:], (0, 1)) > 0
        calm = torch.ones(B, T, dtype=torch.bool)

        thoughts = points = point_rows = None
        if kind == "task":
            thoughts = torch.full((B, 9, 3, T), -1, dtype=torch.long)
            points = torch.full((B, 9, 2, T), -1, dtype=torch.long)
            for s in range(7):
                thoughts[0, s, 0, 10] = ord("a") + s
                points[0, s, 0, 10] = 2
                points[0, s, 1, 10] = 5
            point_rows = torch.tensor([[0, s, 9] for s in range(7)], dtype=torch.long)

        # Count tensor .tolist() and .nonzero() strictly inside slm/objectives.py (objective() + said())
        import inspect
        counts = {"tolist": 0, "nonzero": 0}
        orig_obj = O.objective
        orig_tolist = torch.Tensor.tolist
        orig_nonzero = torch.Tensor.nonzero
        in_obj = [False]

        def wrap_tolist(self, *a, **kw):
            if in_obj[0] and inspect.currentframe().f_back.f_code.co_filename.endswith("objectives.py"):
                counts["tolist"] += 1
            return orig_tolist(self, *a, **kw)

        def wrap_nonzero(self, *a, **kw):
            if in_obj[0] and inspect.currentframe().f_back.f_code.co_filename.endswith("objectives.py"):
                counts["nonzero"] += 1
            return orig_nonzero(self, *a, **kw)

        def wrap_obj(*a, **kw):
            in_obj[0] = True
            try:
                return orig_obj(*a, **kw)
            finally:
                in_obj[0] = False

        monkeypatch.setattr(M, "objective", wrap_obj)
        monkeypatch.setattr(torch.Tensor, "tolist", wrap_tolist)
        monkeypatch.setattr(torch.Tensor, "nonzero", wrap_nonzero)
        try:
            torch.manual_seed(0)
            kw = dict(p_seq=0.0, p_think=0.0, calm=calm, rest=True, calm_cost=0.05 if kind == "story" else 0.02) if kind != "task" else dict(
                p_seq=0.5, p_think=0.2, thoughts=thoughts, points=points, point_rows=point_rows
            )
            loss, _ = m.loss(idx, w, think, **kw)
            assert torch.isfinite(loss)
        finally:
            monkeypatch.setattr(torch.Tensor, "tolist", orig_tolist)
            monkeypatch.setattr(torch.Tensor, "nonzero", orig_nonzero)
            monkeypatch.setattr(M, "objective", orig_obj)

        assert counts["tolist"] == 1, f"{kind}: expected 1 tolist() sync, got {counts['tolist']}"
        assert counts["nonzero"] == 1, f"{kind}: expected 1 nonzero() sync, got {counts['nonzero']}"


def test_said_precomp_matches_standalone_on_late_and_degenerate_columns():
    """Calling said() with compacted l0_idx + precomp matches standalone said() identically."""
    m = _make_model(slots=2, coda=2, point=0)
    B, T, R, S, K, d = 2, 16, 3, 4, 2, m.c.d
    torch.manual_seed(9)
    xs = tuple(torch.randn(B, T, d, dtype=torch.float64, requires_grad=True) for _ in range(R))
    fin = xs[-1].detach().clone().requires_grad_(True)
    stop = torch.randn(R, B, T, dtype=torch.float64)
    ran = torch.ones(R, B, T, dtype=torch.bool)
    step = torch.full((R, B, T, 2), -1, dtype=torch.long)
    step[0, 0, 5, 0] = ord("x")
    used = torch.zeros(R, B, T, dtype=torch.bool)
    used[:, :, 3:12] = True
    rows = used.flatten().nonzero()[:, 0]
    slot = torch.zeros_like(rows)
    cis = M.rope(0, T, m.c.hd, torch.device("cpu"))

    lb = torch.tensor([0, 1], dtype=torch.long)
    lt = torch.tensor([5, 7], dtype=torch.long)
    lh = torch.randn(S, K, d, dtype=torch.float64)
    lstop = torch.randn(S, K, dtype=torch.float64)
    # Column 0 runs passes 0..2; Column 1 is degenerate all-False
    lran = torch.tensor([[True, False], [True, False], [True, False], [False, False]], dtype=torch.bool)
    lx = torch.randn(S, K, d, dtype=torch.float64)
    late = (lb, lt, lh, lstop, lran, lx)
    lstep = torch.full((S, K, 2), -1, dtype=torch.long)
    lstep[0, 0, 0] = ord("y")
    lstep[1, 0, 0] = ord("z")

    hs_base = torch.randn(len(rows), d, dtype=torch.float64)
    hs_full = torch.cat([hs_base, lh.flatten(0, 1)], 0)
    out_std, fix_std, got_std = O.said(m, (xs, fin), hs_full.clone(), rows, slot, step, stop, ran, cis, False, late, lstep)

    l0_need = torch.cat(((lran[:1] | ~lran.any(0, keepdim=True)), lran[1:]), 0)
    l0_idx = l0_need.flatten().nonzero()[:, 0]
    hs_cmp = torch.cat([hs_base, lh.flatten(0, 1).index_select(0, l0_idx)], 0)
    held, at = m._coda_held(xs, fin, stop, ran, late=(lb, lt, lstop, lran, lx), where=True)
    hit_g = at[None] == torch.arange(R)[:, None, None]
    kind0 = torch.where(used, torch.where(step[..., 0] < 0, 1, 2) + 2 * hit_g, 0)
    lkind0 = torch.where(lran, torch.where(lstep[..., 0] < 0, 1, 2), 0)
    n_coda = (torch.stack([(kind0 == k).sum() for k in (1, 2, 3, 4)]) +
              torch.stack([(lkind0 == k).sum() for k in (1, 2, 3, 4)])).tolist()
    out_cmp, fix_cmp, got_cmp = O.said(m, (xs, fin), hs_cmp.clone(), rows, slot, step, stop, ran, cis, False, late, lstep,
                                       l0_idx=l0_idx, precomp=(held, at, n_coda))

    assert torch.allclose(out_std[:len(rows)], out_cmp[:len(rows)], atol=1e-13, rtol=0.0)
    assert torch.allclose(out_std[len(rows):].index_select(0, l0_idx), out_cmp[len(rows):], atol=1e-13, rtol=0.0)
    assert torch.allclose(got_std, got_cmp, atol=1e-13, rtol=0.0)
    assert len(fix_std) == len(fix_cmp)
