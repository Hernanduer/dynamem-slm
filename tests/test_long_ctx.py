"""Exact fp64 parity & unit tests for set_decay, mem_decay, lex_decay, and lifted long-context data caps."""
import random
import pytest
import torch

import slm.data as sdata
import slm.tasks as tasks
from slm.harness import Stream, run as run_streams
from slm.memory import compact_sets
from slm.model import Config, SLM
from slm.tok import ASST, BOS, BYTES, EOT, PAD, USER


def _make_model(seed=0, set_decay=0.0, mem_decay=0.0, lex_decay=0.0, read_h=2, near=True, retro_bind=0, lex_ent=32, thin_fed=False, back_reuse=False):
    torch.manual_seed(seed)
    c = Config(
        d=32, n_head=4, head=8, kv_heads=2, mlp=64, n_pre=1, n_loop=2, max_loops=3,
        chunk=8, dk=16, dv=12, expand=64, active=4, no_m=True, near=near, qk_norm=True,
        relu2=True, coda=1, coda_mlp=48, coda_n_head=2, coda_kv_heads=1,
        fed_once=True, mem_gate=True, mem_read_heads=read_h,
        lex_ent=lex_ent, retro_bind=retro_bind, retro_heads=1 if retro_bind else 1,
        set_decay=set_decay, mem_decay=mem_decay, lex_decay=lex_decay,
    )
    m = SLM(c).double().eval()
    m.mem.fast_crowd = True
    m.mem.fast_near = True
    m.thin_fed = thin_fed
    m.thin_once = thin_fed
    m.back_reuse = back_reuse
    if m.c.lex_ent:
        # Give non-zero o_ent so lex_decay actually changes logits!
        with torch.no_grad():
            m.lex_ent.o_ent.weight.normal_(0.0, 0.25)
    return m


def _step_with_sets(m, idx, sets_dense, load_at, overlay=True, thr=0.5):
    """Reference token-by-token `SLM.step` applying sequential `dM = (1 - set_decay)*dM + set` at exact `load_at`."""
    B, T = idx.shape
    st = m.init_state(B, idx.device)
    st["dM"] = st["dM"].double()
    if "lex_dM" in st:
        st["lex_dM"] = st["lex_dM"].double()
    g_s = 1.0 - float(m.c.set_decay)
    outs = []
    # Pre-index sets by (t, b) in ascending slot order
    by_t = {}
    if sets_dense is not None:
        S = load_at.shape[1]
        for b in range(B):
            for s in range(S):
                la = int(load_at[b, s].item())
                if la >= 0:
                    by_t.setdefault(la, []).append((b, sets_dense[b, s]))
    for t in range(T):
        if overlay and t in by_t:
            for b, dm_s in by_t[t]:
                if g_s != 1.0:
                    st["dM"][b] = st["dM"][b] * g_s
                st["dM"][b] = st["dM"][b] + dm_s.to(st["dM"].dtype)
        tok = idx[:, t]
        lg = m.step(tok, st, thr=thr, overlay=overlay)
        outs.append(lg.unsqueeze(1))
    return torch.cat(outs, dim=1), st


def test_zero_decay_matches_default_bit_exact():
    m0 = _make_model(seed=1, set_decay=0.0, mem_decay=0.0, lex_decay=0.0)
    m1 = _make_model(seed=1)
    idx = torch.randint(4, 120, (2, 32))
    idx[:, 0] = BOS
    sheets = torch.randint(4, 120, (2, 3, 16))
    load_at = torch.tensor([[2, 10, 14], [0, -1, 25]], dtype=torch.long)
    sets = m0.write_sets(sheets)
    with torch.no_grad():
        o0, _ = m0(idx, sets=sets, load_at=load_at, thr=0.5)
        o1, _ = m1(idx, sets=sets, load_at=load_at, thr=0.5)
    assert torch.equal(o0, o1)


@pytest.mark.parametrize("read_h", [1, 2])
@pytest.mark.parametrize("retro_bind", [0, 8])
def test_decay_forward_loaded_dense_step_fp64_parity(read_h, retro_bind):
    """Exact fp64 parity across dense sets, Loaded, back_reuse, thin_fed, and token-by-token step
    including TWO sets loaded inside the same chunk (chunks 0 and 1) and a set in the final chunk."""
    m = _make_model(
        seed=7 + read_h + retro_bind,
        set_decay=0.12, mem_decay=0.02, lex_decay=0.03,
        read_h=read_h, near=True, retro_bind=retro_bind, lex_ent=32,
        thin_fed=False, back_reuse=False,
    )
    # Build realistic token sequence with fed & non-fed positions spanning 4 chunks (32 tok)
    idx = torch.randint(32, 120, (2, 32))
    idx[:, 0] = BOS
    idx[:, 1] = USER
    idx[:, 6] = ASST
    idx[:, 11] = EOT
    idx[:, 12] = USER
    idx[:, 20] = ASST
    idx[:, 28] = EOT
    sheets = torch.randint(32, 120, (2, 4, 8))
    # Row 0: TWO sets inside chunk 0 (pos 2, 5), ONE in chunk 1 (pos 10), ONE in final chunk 3 (pos 26)
    # Row 1: ONE set in chunk 0 (pos 3), TWO sets in chunk 1 (pos 9, 13; intentionally unsorted slot order!), ONE unused (-1)
    load_at = torch.tensor([[2, 5, 10, 26], [3, 13, 9, -1]], dtype=torch.long)

    with torch.no_grad():
        dense_sets = m.write_sets(sheets)
        loaded_sets = compact_sets(m, sheets, load_at, None, None)

        out_dense, _ = m(idx, sets=dense_sets, load_at=load_at, thr=0.5)
        out_loaded, _ = m(idx, sets=loaded_sets, load_at=load_at, thr=0.5)
        out_step, st = _step_with_sets(m, idx, dense_sets, load_at, thr=0.5)

        # Also check `thin_fed=True` + `back_reuse=True` in deep=True mode against reference
        m.thin_fed = m.thin_once = m.back_reuse = True
        explore = torch.zeros_like(idx, dtype=torch.bool)
        explore[:, 7:11] = True
        explore[:, 21:27] = True
        r_fast = m(idx, explore=explore, deep=True, sets=loaded_sets, load_at=load_at, thr=0.5)
        m.thin_fed = m.thin_once = m.back_reuse = False
        r_ref = m(idx, explore=explore, deep=True, sets=dense_sets, load_at=load_at, thr=0.5)

        # Verify decay actually changed logits vs zero-decay model (non-vacuous test!)
        m_nd = _make_model(seed=7 + read_h + retro_bind, set_decay=0.0, mem_decay=0.0, lex_decay=0.0,
                           read_h=read_h, near=True, retro_bind=retro_bind, lex_ent=32)
        out_nd, _ = m_nd(idx, sets=m_nd.write_sets(sheets), load_at=load_at, thr=0.5)

    assert (out_dense - out_nd).abs().max().item() > 1e-4, "decay must visibly affect outputs"
    assert (out_dense - out_loaded).abs().max().item() < 1e-12
    assert (out_dense - out_step).abs().max().item() < 1e-12
    assert (r_fast[0] - r_ref[0]).abs().max().item() < 1e-12


def test_write_set_unaffected_by_mem_decay():
    """Static single-document `write_set` must stay undecayed even when conversation `mem_decay > 0`."""
    m0 = _make_model(seed=3, mem_decay=0.0, set_decay=0.0)
    m1 = _make_model(seed=3, mem_decay=0.05, set_decay=0.15)
    sh = torch.randint(32, 120, (2, 24))
    with torch.no_grad():
        assert torch.equal(m0.write_set(sh, sweeps=1), m1.write_set(sh, sweeps=1))
        assert torch.equal(m0.write_set(sh, sweeps=3), m1.write_set(sh, sweeps=3))


def test_decay_backward_back_reuse_fp64_parity():
    """Training gradients with `set_decay + mem_decay + lex_decay` match between `Loaded+back_reuse` and `dense`."""
    idx = torch.randint(32, 120, (2, 32))
    idx[:, 0] = BOS; idx[:, 1] = USER; idx[:, 6] = ASST; idx[:, 14] = USER; idx[:, 21] = ASST
    sheets = torch.randint(32, 120, (2, 3, 8))
    load_at = torch.tensor([[2, 10, 26], [4, 10, 13]], dtype=torch.long)
    w = torch.ones_like(idx, dtype=torch.float64)
    think = torch.zeros_like(idx, dtype=torch.bool)
    think[:, 6:14] = True; think[:, 21:] = True

    def _run(back_reuse, use_loaded):
        m = _make_model(seed=19, set_decay=0.10, mem_decay=0.02, lex_decay=0.02,
                        read_h=2, near=True, lex_ent=32, thin_fed=use_loaded, back_reuse=back_reuse)
        m.train()
        sets = compact_sets(m, sheets, load_at, None, None) if use_loaded else m.write_sets(sheets)
        r = m(idx, explore=think, deep=True, sets=sets, load_at=load_at)
        loss = r[0].pow(2).mean()
        loss.backward()
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    l_ref, g_ref = _run(back_reuse=False, use_loaded=False)
    l_fast, g_fast = _run(back_reuse=True, use_loaded=True)
    assert abs(l_ref - l_fast) < 1e-13
    assert set(g_ref) == set(g_fast)
    for k in g_ref:
        diff = (g_ref[k] - g_fast[k]).abs().max().item()
        assert diff < 1e-11, f"grad mismatch on {k}: {diff}"


def test_harness_live_applies_set_decay_fifo():
    """`harness.run_streams` decays `state['dM']` by `1 - set_decay` before adding queued sets in FIFO order."""
    m = _make_model(seed=5, set_decay=0.20, mem_decay=0.0, lex_decay=0.0, lex_ent=0)
    st = m.init_state(1, torch.device("cpu"))
    st["dM"] = st["dM"].double()
    s0 = torch.ones_like(st["dM"][0]) * 1.0
    s1 = torch.ones_like(st["dM"][0]) * 2.0
    stream = Stream({}, {}, BYTES)
    stream.forced.extend([BOS, ord("a")])
    stream.pending.extend([s0, s1])
    run_streams(m, [stream], st, max_steps=1, overlay=True)
    # After FIFO decay: (0*0.8 + 1.0)*0.8 + 2.0 = 2.8 (before chunk end; chunk=8 > 1 step)
    assert torch.allclose(st["dM"][0], torch.full_like(s0, 2.8), atol=1e-12)


def test_lifted_oow_pad_budget_and_story_max():
    """`_oow_pad_budget` reaches >2k on L=4096 and >4k on L=8192 while keeping allow_oow=False strictly in-window."""
    class _DummyW:
        def __init__(self, r, pos, chunk, left):
            self.r, self.at, self.left = r, (pos, chunk), left

    # allow_oow=False must NEVER overflow inwin_max
    for pos in (0, 50, 200, 255, 400):
        w = _DummyW(random.Random(pos), pos, 256, 4096 - pos)
        want, post, max_p = tasks._oow_pad_budget(w, 40, allow_oow=False, oow_prob=1.0)
        assert not want
        inwin = min(((pos + 1) // 256 + 2) * 256 - pos - 36, w.left - 36)
        assert max_p <= max(tasks.ROOM, inwin)
        assert 40 + post <= max(40, inwin)

    # allow_oow=True samples standard, medium (>1500), and ultra-long (>3500 on 8k)
    r4 = random.Random(42)
    t4 = [40 + tasks._oow_pad_budget(_DummyW(r4, 0, 256, 4096), 40, True, 1.0)[1] for _ in range(300)]
    assert sum(x <= 1040 for x in t4) >= 150
    assert max(t4) > 2500

    r8 = random.Random(43)
    t8 = [40 + tasks._oow_pad_budget(_DummyW(r8, 0, 256, 8192), 40, True, 1.0)[1] for _ in range(300)]
    assert max(t8) > 4500

    # L=1024 remains compact <= 780
    r1 = random.Random(44)
    t1 = [40 + tasks._oow_pad_budget(_DummyW(r1, 0, 256, 1024), 40, True, 1.0)[1] for _ in range(100)]
    assert max(t1) <= 780

    # Batches default story_max lifted from 1024 -> 4096
    b = sdata.Batches(0, 4096, [512, 4096], 256, BYTES)
    assert b.story_max == 4096


def test_two_up_single_pair_slices_only_referenced_sheet_fp64():
    """`_two_up` with len(pk)==1 & L>1 keeps only (2, K, dv) while matching exact output and gradients."""
    torch.manual_seed(0)
    c_ref = torch.randn(12, 16, 8, dtype=torch.float64, requires_grad=True)
    c_opt = c_ref.detach().clone().requires_grad_(True)
    pk = torch.tensor([3], dtype=torch.long)
    pl = torch.tensor([7], dtype=torch.long)
    idx = torch.tensor([[1, 4, 9]], dtype=torch.long)
    val = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float64)

    co, pko, plo = SLM._two_up(c_opt, pk, pl)
    assert co.shape == (2, 16, 8)
    assert pko.stride() == (1,) and plo.stride() == (1,)
    out_opt = torch.nn.functional.embedding_bag(idx.expand(2, -1) + plo[:, None] * 16, co.reshape(-1, 8),
                                                per_sample_weights=val.expand(2, -1), mode="sum").sum(0)
    out_ref = torch.nn.functional.embedding_bag(idx + pl[:, None] * 16, c_ref.reshape(-1, 8),
                                                per_sample_weights=val, mode="sum").sum(0)
    assert (out_opt - out_ref).abs().max().item() < 1e-15
    w = torch.randn(8, dtype=torch.float64)
    (out_opt * w).sum().backward()
    (out_ref * w).sum().backward()
    assert (c_opt.grad - c_ref.grad).abs().max().item() < 1e-15


@pytest.mark.parametrize("is_zero", [False, True])
@pytest.mark.parametrize("dm_grad", [False, True])
@pytest.mark.parametrize("prepack", [False, True])
@pytest.mark.parametrize("need_dM", [True, False])
@pytest.mark.parametrize("pattern", [
    [0, 1, 2, 3],                           # unique rows (1 wave)
    [0, 1, 0, 2, 1, 3, 4],                  # max_k=2 mixed single + dup
    [2, 0, 2, 2, 1, 0, 2, 3, 1, 2, 0, 4],   # max_k=5 heavy duplicates
])
def test_add_to_decayed_wave_fp64_parity(is_zero, dm_grad, prepack, need_dM, pattern):
    """Exact fp64 forward & backward parity between wave-grouped `Loaded.add_to_decayed` and sequential loop."""
    from slm.memory import Loaded, _dup_waves_spec, _pack_dup_waves

    torch.manual_seed(123 + len(pattern) + int(is_zero) * 10 + int(dm_grad))
    B, K, dv, decay = 6, 16, 8, 0.11
    m = len(pattern)
    dM_base = torch.zeros(B, K, dv, dtype=torch.float64) if is_zero else torch.randn(B, K, dv, dtype=torch.float64)
    c_base = torch.randn(m, K, dv, dtype=torch.float64)
    lb = torch.tensor(pattern, dtype=torch.long)
    lat = torch.arange(m, dtype=torch.long)

    # Sequential reference
    dM_ref = dM_base.clone().requires_grad_(dm_grad)
    c_ref = c_base.clone().requires_grad_(True)
    cur, ref_deltas = dM_ref, []
    for j in range(m):
        dj = c_ref[j] - decay * cur[lb[j]]
        ref_deltas.append(dj)
        cur = cur.index_add(0, lb[j:j + 1], dj.unsqueeze(0))
    ref_d = torch.stack(ref_deltas, 0)

    # Wave-grouped Loaded implementation
    dM_w = dM_base.clone().requires_grad_(dm_grad)
    c_w = c_base.clone().requires_grad_(True)
    if prepack:
        spec = _dup_waves_spec(pattern)
        dw = {} if spec is None else _pack_dup_waves({0: spec}, torch.device("cpu"))
    else:
        dw = None
    ld = Loaded(c_w, lb, lat, 256, [0] * m, dup_waves=dw)
    out_w, del_w = ld.add_to_decayed(dM_w, 0, decay, is_zero=is_zero, need_dM=need_dM)

    assert (del_w - ref_d).abs().max().item() < 1e-14
    gd = torch.randn_like(ref_d)
    loss_ref = (ref_d * gd).sum()
    loss_w = (del_w * gd).sum()
    if need_dM:
        assert (out_w - cur).abs().max().item() < 1e-14
        go = torch.randn_like(cur)
        loss_ref = loss_ref + (cur * go).sum()
        loss_w = loss_w + (out_w * go).sum()
    loss_ref.backward()
    loss_w.backward()
    assert (c_w.grad - c_ref.grad).abs().max().item() < 1e-14
    if dm_grad:
        assert (dM_w.grad - dM_ref.grad).abs().max().item() < 1e-14


