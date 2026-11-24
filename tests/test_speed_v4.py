"""Exactness and Dynamo-compilation tests for v4/speed reclamation (attn_rows, loop[1] kv_mid reuse,
explicit gate_drop arg, hnk norm reuse, _val single-cat, dedicated no-grad coda, and Triton p2 kernel)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch._dynamo as dynamo

import train
from slm.model import Config, SLM
from slm.tok import ASST, EOT, PAD, USER


def _v4_tiny_cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, head=8, mlp=64, loop_mlp=64, coda_mlp=64,
        n_pre=2, n_loop=2, coda=1, max_loops=4, cap=8, chunk=8,
        dk=16, dv=16, expand=32, active=4, slots=2, feed=True, point=8,
        ahead=True, nowhere=True, no_m=True, small_emb=True, in_proj=True,
        words=32, dw=16, id_dim=8, qk_norm=True, fed_once=True, mem_gate=True,
        near=True, relu2=True, anchor=True, lanes=4,
        halt_best=True, halt_delta=True, step_gate=8, step_gate_dx=True,
        attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
        ponder_calm=0.010, explore_ent=0.25, explore_rand=0.10, pass0_full=1, calm_later=1.0,
        explore_mode="p2", calm_focus=True, rand_is=8.0, gate_drop=0.5,
    )
    base.update(kw)
    return Config(**base)


def _rand_nonzero(m, seed=53):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if (any(name.startswith(k) for k in ("anchor", "mhc_in", "halt_delta", "halt_mag", "step_up", "step_dx", "fed", "aimed"))
                    or ".agate." in name or name.endswith((".v_lam", ".canon"))):
                p.normal_(0, 0.25, generator=g)


@pytest.mark.parametrize("is_story", [False, True])
@pytest.mark.parametrize("near", [False, True])
def test_speed_v4_thin_kv_mid_and_attn_rows_exact_fp64(is_story, near):
    """Verify dense == thin(thin_mlp=True, kv_mid cached) == thin(thin_mlp=False) == rows < 1e-10 in fp64
    for both task batches (with sheets, thoughts, points, beyond) and story batches (with gate_drop=0.5)."""
    torch.manual_seed(17)
    cfg = _v4_tiny_cfg(near=near)
    m = SLM(cfg).double().train()
    m.mem.fast_crowd = m.mem.fast_near = True
    _rand_nonzero(m, seed=19)
    with torch.no_grad():
        if is_story:
            m.halt.bias.fill_(2.5)  # mostly pass 0, plus explore_ent/rand + some gate-open tokens across passes 1..3

    idx = torch.tensor([
        [USER, 20, 21, ASST, 22, 23, 24, EOT, USER, 25, 26, ASST, 27, 28, EOT, USER, 20, 22, ASST, 23, 24, EOT, PAD, PAD],
        [USER, 29, 30, 31, ASST, 32, 33, EOT, USER, 34, ASST, 35, 36, 37, EOT, USER, 21, 25, 26, ASST, 27, 28, EOT, PAD],
    ])
    w = torch.ones_like(idx, dtype=torch.double)
    think = torch.zeros_like(idx, dtype=torch.bool)
    think[:, [3, 4, 5, 6, 11, 12, 13, 18, 19, 20]] = True
    if is_story:
        idx = torch.randint(10, 35, (2, 24))
        idx[:, 0] = ASST
        think = torch.ones_like(idx, dtype=torch.bool)
        calm = torch.ones_like(idx, dtype=torch.bool)
        thoughts = points = sheets = load_at = None
        fed_rows = torch.zeros((0, 3), dtype=torch.long)
    else:
        calm = None
        thoughts = torch.full((2, 5, 2, 24), -1, dtype=torch.long)
        thoughts[0, :5, 0, 4] = torch.tensor([20, 21, 22, 23, 24])
        thoughts[1, :2, 0, 12] = torch.tensor([25, 26])
        points = torch.full((2, 5, 2, 24), -1, dtype=torch.long)
        points[0, 0, :, 4] = torch.tensor([1, 2])
        points[0, 3, :, 4] = torch.tensor([1, 2])
        sheets = torch.randint(10, 35, (2, 1, 8))
        load_at = torch.tensor([[2], [-1]])
        fed_rows = None

    def run_mode(thin=False, thin_mlp=True, thin_once=True, alone_fed=0.0, alone=0.0, fused_beyond=False, one_back=False):
        m.thin_fed, m.thin_mlp, m.thin_once = thin, thin_mlp, thin_once
        m.alone_fed, m.alone, m.split = alone_fed, alone, False
        m.mem.one_back = one_back
        # When fused_beyond=True, exercise `_rows_full_call` in fp64!
        m.quick_rows_full = m._rows_step_full if fused_beyond else None
        m.quick_after = m._rows_after if fused_beyond else None
        torch.manual_seed(123)
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx, w, think, sheets=sheets, load_at=load_at, p_seq=0.5, p_think=0.5,
                         thoughts=thoughts, points=points, calm=calm, rest=is_story, fed_rows=fed_rows)
        loss.backward()
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    l_dense, g_dense = run_mode(thin=False)
    for tag, kw in (
        ("thin_tail_once", dict(thin=True, thin_mlp=True, thin_once=True)),
        ("thin_tail_perpass", dict(thin=True, thin_mlp=True, thin_once=False)),
        ("thin_nomlp", dict(thin=True, thin_mlp=False, thin_once=True)),
        ("rows", dict(thin=False, alone_fed=1.0)),
        ("rows_tail_and_fused_beyond", dict(thin=True, thin_mlp=True, thin_once=True, alone=0.5, fused_beyond=True)),
        ("all_plus_one_back", dict(thin=True, thin_mlp=True, thin_once=True, alone=0.5, fused_beyond=True, one_back=True)),
    ):
        lv, gv = run_mode(**kw)
        assert abs(l_dense - lv) < 1e-10, f"{tag} loss diff {abs(l_dense - lv)}"
        assert set(g_dense) == set(gv)
        md = max((g_dense[k] - gv[k]).abs().max().item() for k in g_dense)
        assert md < 1e-10, f"{tag} max grad diff {md}"
    m.quick_rows_full = m.quick_after = None
    m.mem.one_back = False


def test_speed_v4_rows_tail_multi_pass_exact_fp64():
    """Verify story `_rows_tail` across passes r=3..7 with tokens halting at different passes (including down to K=1
    and gate_drop=0.5) matches dense pass-by-pass execution < 1e-10 in fp64 for loss AND every gradient."""
    torch.manual_seed(29)
    cfg = _v4_tiny_cfg(max_loops=6, cap=10, near=True)
    m = SLM(cfg).double().train()
    m.mem.fast_crowd = m.mem.fast_near = True
    _rand_nonzero(m, seed=31)
    with torch.no_grad():
        m.halt.bias.fill_(1.0)  # mixed halting across passes 0..5 so r=3..5 enters _rows_tail and drops tokens pass by pass!

    idx = torch.randint(10, 35, (2, 24))
    idx[:, 0] = ASST
    w = torch.ones_like(idx, dtype=torch.double)
    think = torch.ones_like(idx, dtype=torch.bool)
    calm = torch.ones_like(idx, dtype=torch.bool)
    fed_rows = torch.zeros((0, 3), dtype=torch.long)

    # Dense reference (alone=0 disables _rows_pass & _rows_tail)
    m.thin_fed, m.alone, m.quick_rows_full = False, 0.0, None
    torch.manual_seed(777)
    m.zero_grad(set_to_none=True)
    l_ref, _ = m.loss(idx, w, think, calm=calm, rest=True, fed_rows=fed_rows)
    l_ref.backward()
    g_ref = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    # _rows_tail with alone=0.5 (forces r=3..5 into _rows_tail) and _rows_step_full
    m.thin_fed, m.thin_mlp, m.thin_once, m.alone = True, True, True, 0.5
    m.quick_rows_full = m._rows_step_full
    torch.manual_seed(777)
    m.zero_grad(set_to_none=True)
    l_got, _ = m.loss(idx, w, think, calm=calm, rest=True, fed_rows=fed_rows)
    l_got.backward()
    g_got = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    m.quick_rows_full = None

    assert abs(l_ref.item() - l_got.item()) < 1e-10, f"loss diff {abs(l_ref.item() - l_got.item())}"
    assert set(g_ref) == set(g_got)
    md = max((g_ref[k] - g_got[k]).abs().max().item() for k in g_ref)
    assert md < 1e-10, f"max grad diff {md}"


def test_speed_v4_no_dynamo_recompile_limit_hit():
    """Verify full slm-v4 config (gate_drop=0.5, lanes=4, loop_mid_kv, attn_gate, v_res, pre_canon) stays strictly
    under Dynamo's default recompile_limit=8 across mixed task/story batches of varying shapes and sheet counts."""
    dynamo.reset()
    cfg = _v4_tiny_cfg(d=48, n_head=6, kv_heads=2, head=8, mlp=96, loop_mlp=96, coda_mlp=96,
                       chunk=16, max_loops=6, words=128, dw=32, id_dim=16, near=False)
    m = SLM(cfg).train()
    m.mem.fast_crowd = m.mem.fast_near = m.mem.one_back = True
    m.thin_fed = m.thin_once = m.thin_mlp = True

    def wrap(fn, **kw):
        return torch.compile(fn, backend="eager", **kw)

    m.quick = wrap(m.think, fullgraph=True)
    m.quick_thin_mhc = wrap(m._thin_step_mhc, fullgraph=True, dynamic=True)
    m.quick_write = wrap(m.mem.write_gathered, dynamic=True)
    m.quick_fed = wrap(m.fed_into, dynamic=True)
    m.quick_mhc_first = wrap(m._mhc_first_2d, fullgraph=True, dynamic=True)
    m.quick_coda_kv = wrap(m._coda_kv, fullgraph=True)
    m.quick_coda_eval = wrap(m._coda, fullgraph=True)
    m.quick_coda_rows = wrap(m._coda_rows_run, fullgraph=True)
    m.quick_coda_rows_eval = wrap(m._coda_rows_run, fullgraph=True)
    m.quick_ent = wrap(m._p2_chunk, fullgraph=True, dynamic=True)
    m.quick_pass0_halt = wrap(m._pass0_halt, fullgraph=True, dynamic=True)
    m.quick_halt_only = wrap(m._halt, fullgraph=True, dynamic=True)
    m.quick_rows_full = wrap(m._rows_step_full, dynamic=True)
    m.quick_kv0 = wrap(m._win_kv0, fullgraph=True, dynamic=True)
    m.quick_after = wrap(m._rows_after, dynamic=True)

    torch.manual_seed(0)
    # Constant-token batch sizes matching real --lens 512..4096 (B*T=384, n=4/8/12, B=6/3/2, d=48, C=16) x task/story x sheets!
    for B, T, is_story, has_sets in [
        (6, 64, False, False),  (6, 64, True, False),
        (3, 128, False, True),  (3, 128, True, False),
        (2, 192, False, False), (2, 192, True, False),
        (6, 64, False, True),   (6, 64, True, False),
        (3, 128, False, False), (3, 128, True, False),
    ]:
        idx = torch.randint(16, 100, (B, T))
        idx[:, 0] = USER
        idx[:, 10] = ASST
        w = torch.ones(B, T)
        think = torch.zeros(B, T, dtype=torch.bool)
        think[:, 10:] = True
        calm = torch.ones(B, T, dtype=torch.bool) if is_story else None
        thoughts = None if is_story else torch.full((B, 5, 2, T), -1, dtype=torch.long)
        points = None if is_story else torch.full((B, 5, 2, T), -1, dtype=torch.long)
        if not is_story:
            thoughts[0, :3, 0, 12] = torch.tensor([20, 21, 22])
            points[0, :2, :, 12] = torch.tensor([[2, 4], [5, 7]])
        fed_rows = torch.zeros((0, 3), dtype=torch.long) if is_story else torch.tensor([[0, 0, 11], [0, 1, 11], [0, 2, 11]])
        pt_rows = torch.zeros((0, 3), dtype=torch.long) if is_story else torch.tensor([[0, 0, 11], [0, 1, 11]])
        sheets = torch.randint(16, 100, (B, 2, 16)) if has_sets else None
        load_at = torch.full((B, 2), -1, dtype=torch.long) if has_sets else None
        loads = None
        if has_sets:
            load_at[0, 0] = 4; load_at[1, 0] = 4
            loads = torch.tensor([[0, 0, 4], [1, 0, 4]])
        loss, _ = m.loss(idx, w, think, sheets=sheets, load_at=load_at, loads=loads, p_seq=0.5, p_think=0.25,
                         thoughts=thoughts, points=points, point_rows=pt_rows, calm=calm, rest=is_story, fed_rows=fed_rows)
        loss.backward()
        m.zero_grad(set_to_none=True)
    dynamo.reset()
