"""Exact fp64, CUDA, compile, and step/prefill parity tests for pre-loop Overlay `dM`
(read & pass-0 write at the entrance of `loop[0]`) and legacy-checkpoint load guards."""
import copy
from dataclasses import replace
import pytest
import torch

from slm.model import ASST, Config, SLM, load, save


def _cfg(**over):
    kw = dict(
        vocab=272, d=64, n_head=4, head=16, kv_heads=4, mlp=128, loop_mlp=128, coda_mlp=128,
        n_pre=2, n_loop=3, chunk=8, max_loops=4, cap=10, dk=32, dv=32, expand=128, active=8,
        coda=1, coda_n_head=4, coda_kv_heads=4,
        feed=True, slots=2, point=16, ahead=True, nowhere=True,
        point_mid=True, point_ctx=True, point_pos=True, point_pos_cap=1.5, point_span=True,
        point_span_mono=True, point_vis=True, aim_mlp=32,
        qk_norm=True, v_res=True, pre_canon=True, anchor=True,
        lanes=4, lane_k=2, pass_attn=16, pass_attn_heads=2, loopback=True,
        step_gate=16, step_gate_dx=True, halt_delta=True, mem_gate=True,
        loop_mid_kv=True, attn_gate=True, mem_read_heads=2, retro_bind=16, retro_heads=1,
        lex_ent=64, set_decay=0.08, fed_once=True,
    )
    kw.update(over)
    return Config(**kw)


def _init_nontrivial(m):
    with torch.no_grad():
        for name in ("mhc_in", "mhc_out", "ares_out", "aimed", "aimed_mid", "aimed_ctx", "anchor"):
            if hasattr(m, name):
                getattr(m, name).normal_(0, 0.25)
        for name in ("aim_pos", "aim_span", "aim_vis", "aim_down", "step_down", "step_up"):
            if hasattr(m, name):
                getattr(m, name).weight.normal_(0, 0.2)
        if hasattr(m, "mem") and hasattr(m.mem, "o"):
            m.mem.o.weight.normal_(0, 0.25)
            if hasattr(m.mem, "o_extra"):
                m.mem.o_extra.weight.normal_(0, 0.25)
        if hasattr(m, "lex_ent"):
            m.lex_ent.o_ent.weight.normal_(0, 0.25)


def test_mem_pre_loop_save_load_and_legacy_gone_guards(tmp_path):
    """Active checkpoints (including E333-era cfg keys, save_swa, and single-lane simple_hc=False) load
    with exact logits & dM parity; unmarked pre-D293 and retired legacy flags raise ValueError (even under -O)."""
    import subprocess
    import sys
    from train import save_swa

    torch.manual_seed(17)
    m_pre = SLM(_cfg()).eval()
    _init_nontrivial(m_pre)
    idx = torch.randint(10, 50, (2, 16))
    with torch.no_grad():
        ref_lg, ref_info = m_pre(idx, overlay=True, thr=0.5)

    save(m_pre, str(tmp_path))
    m_loaded = load(str(tmp_path / "model.pt"))
    assert m_loaded.n_params() == m_pre.n_params()
    with torch.no_grad():
        got_lg, got_info = m_loaded(idx, overlay=True, thr=0.5)
    assert torch.equal(got_lg, ref_lg)
    assert torch.equal(got_info["dM"], ref_info["dM"])

    # Verify save_swa also preserves explicit format markers and exact parity
    swa_dir = tmp_path / "swa"
    sd_cpu = {k: v.detach().cpu().clone() for k, v in m_pre.state_dict().items()}
    save_swa(m_pre, sd_cpu, 1, swa_dir)
    m_swa = load(str(swa_dir / "model.pt"))
    with torch.no_grad():
        swa_lg, swa_info = m_swa(idx, overlay=True, thr=0.5)
    assert torch.equal(swa_lg, ref_lg)
    assert torch.equal(swa_info["dM"], ref_info["dM"])

    # Simulate an E333-era checkpoint carrying retired-but-active default keys
    ck = torch.load(str(tmp_path / "model.pt"), map_location="cpu")
    ck["cfg"].update(mem_pre_loop=True, no_m=True, pass_emb=True, simple_hc=True, near=False,
                     infiloop=False, loop_deep_experts=0, loop_deep_from=8,
                     loop0_frozen_kv=False, loop_mid_mlp_only=False, point_rope=0, silent_on=0, silent_explore=0.0)
    torch.save(ck, str(tmp_path / "e333_like.pt"))
    m_e333 = load(str(tmp_path / "e333_like.pt"))
    with torch.no_grad():
        e_lg, e_info = m_e333(idx, overlay=True, thr=0.5)
    assert torch.equal(e_lg, ref_lg)
    assert torch.equal(e_info["dM"], ref_info["dM"])

    # Single-lane checkpoint with simple_hc=False must load with exact logits & dM parity
    m_l1 = SLM(_cfg(lanes=1, lane_k=0)).eval()
    _init_nontrivial(m_l1)
    with torch.no_grad():
        l1_lg, l1_info = m_l1(idx, overlay=True, thr=0.5)
    l1_dir = tmp_path / "l1"
    l1_dir.mkdir()
    save(m_l1, str(l1_dir))
    ck_l1 = torch.load(str(l1_dir / "model.pt"), map_location="cpu")
    ck_l1["cfg"]["simple_hc"] = False
    torch.save(ck_l1, str(l1_dir / "l1_simple_false.pt"))
    m_l1_loaded = load(str(l1_dir / "l1_simple_false.pt"))
    with torch.no_grad():
        l1_lg2, l1_info2 = m_l1_loaded(idx, overlay=True, thr=0.5)
    assert torch.equal(l1_lg2, l1_lg)
    assert torch.equal(l1_info2["dM"], l1_info["dM"])

    # Unmarked historical checkpoints (missing mem_pre_loop, no_m, or simple_hc with lanes > 1) must raise ValueError
    unmarked_paths = []
    for drop_key in ("mem_pre_loop", "no_m", "simple_hc"):
        ck_old = copy.deepcopy(ck)
        del ck_old["cfg"][drop_key]
        p_old = tmp_path / f"unmarked_{drop_key}.pt"
        torch.save(ck_old, str(p_old))
        unmarked_paths.append(str(p_old))
        with pytest.raises(ValueError, match=drop_key):
            load(str(p_old))

    # Retired non-default values must raise ValueError on load (full coverage of all retired flags)
    bad_paths = []
    for bad_key, bad_val in (
        ("mem_pre_loop", False), ("no_m", False), ("pass_emb", False), ("simple_hc", False),
        ("near", True), ("infiloop", True), ("loop_deep_experts", 2),
        ("loop0_frozen_kv", True), ("loop_mid_mlp_only", True),
        ("point_rope", 4), ("silent_on", 2), ("silent_explore", 0.1),
    ):
        ck_bad = copy.deepcopy(ck)
        ck_bad["cfg"][bad_key] = bad_val
        p_bad = tmp_path / f"bad_{bad_key}.pt"
        torch.save(ck_bad, str(p_bad))
        bad_paths.append(str(p_bad))
        with pytest.raises(ValueError):
            load(str(p_bad))

    # Optimized Python (`python -O`) must NOT disable checkpoint rejection
    check_code = (
        "import sys; from slm.model import load\n"
        "for p in sys.argv[1:]:\n"
        "    try:\n"
        "        load(p)\n"
        "    except ValueError:\n"
        "        continue\n"
        "    raise RuntimeError(f'accepted {p} under -O')\n"
    )
    probe_paths = [unmarked_paths[0], bad_paths[0], bad_paths[4], bad_paths[7]]
    res = subprocess.run([sys.executable, "-O", "-c", check_code, *probe_paths], capture_output=True, text=True)
    assert res.returncode == 0, f"python -O failed: {res.stderr}"


def test_pre_loop_beyond_cg_part_a_and_part_b_cpu_signature():
    """CPU signature & autograd regression test for `PreLoopBeyondCGPool._part_a` and `_part_b` (guards CUDA-only pool calls)."""
    from slm.beyond_cg import PreLoopBeyondCGPool

    torch.manual_seed(31)
    m = SLM(_cfg(chunk=8, max_loops=4, cap=6, mem_read_heads=2, loop_split_gates=True)).train()
    _init_nontrivial(m)
    pool = PreLoopBeyondCGPool(m)
    K, U, C = 3, 8, m.c.chunk
    C2 = 2 * C
    d = m.c.d
    S_l = m.c.lanes - 1
    P_h, P_d = m.PASS_HIST, d + m.c.pass_attn
    n_loop = len(m.loop)
    g, hd = m.loop[0].g, m.loop[0].hd

    xk = torch.randn(K, d, requires_grad=True)
    sk = torch.randn(K, S_l, d, requires_grad=True)
    phk = torch.randn(K, P_h, P_d, requires_grad=True)
    on = torch.tensor([True, True, False])
    lift = torch.randn(d, requires_grad=True)
    xak = torch.randn(K, d, requires_grad=True)
    hm = torch.ones(P_h, dtype=torch.bool)

    y_in, h_m, z_idx, z_val, hnk, xk_in = pool._part_a(xk, sk, phk, on, lift, xak, hm)
    assert y_in.shape == (K, d) and z_idx.shape == (K, m.mem.read_h, m.c.active)

    back = torch.randn(K, d, requires_grad=True)
    got_mem = torch.randn(K, m.mem.read_h, m.c.dv, requires_grad=True)
    gd = torch.ones(K, 1, dtype=torch.bool)
    from slm.layers import rope
    ck = rope(0, K, m.c.hd, xk.device)
    sees = torch.zeros(K, 1, 1, C2, dtype=torch.bool)
    sees[:, :, :, 0] = True
    wi = torch.zeros(1, dtype=torch.long)
    wj = torch.zeros(1, dtype=torch.long)
    ww = torch.zeros(1, dtype=torch.long)
    tlim = torch.zeros(K, dtype=torch.int32)
    bounds = torch.zeros(K + 1, dtype=torch.int32)
    wj32 = torch.zeros(1, dtype=torch.int32)
    ww32 = torch.zeros(1, dtype=torch.int32)
    back_2d = torch.zeros(K, C2, dtype=torch.int32)
    v0k = torch.randn(1, g, K, hd, requires_grad=True)
    kv_u = [torch.randn(U, g, 2 * hd) for _ in range(n_loop)]
    kv_toks = [torch.zeros((), requires_grad=True) for _ in range(n_loop)]
    kv_bids = [torch.zeros((), dtype=torch.int64) for _ in range(n_loop)]
    midk = [torch.randn(K, d, requires_grad=True) for _ in range(n_loop - 1)]
    mem_ok = torch.ones(K, dtype=torch.bool)
    sg_midk = [torch.randn(K, d, requires_grad=True)] if (m.c.loop_split_gates and m.c.loop_mid_kv and n_loop > 1) else []

    # Call _part_b directly with gradients enabled (same contract as PreLoopBeyondCGPool.get_bucket parameter discovery)
    ob = pool._part_b(
        xk, sk, phk, on, back, got_mem, gd, y_in, h_m, hnk, xk_in,
        lift, ck, sees, wi, wj, ww, tlim, bounds, wj32, ww32, back_2d, v0k, on, mem_ok,
        *kv_u, *kv_toks, *kv_bids, *midk, *sg_midk,
    )
    assert len(ob) == 7 + (n_loop - 1) + len(sg_midk)
    assert ob[4].shape == (K, S_l, d)
    loss = sum(t.float().pow(2).mean() for t in ob)
    loss.backward()
    assert m.mhc_gate.weight.grad is not None and torch.isfinite(m.mhc_gate.weight.grad).all()
    assert m.loop[0].qkv.weight.grad is not None and torch.isfinite(m.loop[0].qkv.weight.grad).all()


@pytest.mark.parametrize("thin_once", [True, False])
@pytest.mark.parametrize("lanes,pass_attn", [(4, 0), (1, 16), (4, 16)])
@pytest.mark.parametrize("thin_ckpt", [False, True])
def test_single_loop_block_compact_thin_parity(thin_once, lanes, pass_attn, thin_ckpt):
    """Regression test for H2: `n_loop=1` with compact thin training (`thin_mlp=True`, factored `use_fkv0`)
    must match dense forward and backward gradients exactly in fp64 across `thin_once`, `lanes`, `pass_attn`, `thin_ckpt`."""
    torch.manual_seed(101 + int(thin_once) + lanes + pass_attn + int(thin_ckpt))
    cfg = _cfg(
        n_loop=1, chunk=8, max_loops=4, cap=6,
        lanes=lanes, lane_k=2 if lanes > 1 else 0,
        pass_attn=pass_attn, pass_attn_heads=2 if pass_attn else 1,
        loopback=bool(pass_attn), loop_mid_kv=False, pre_canon=False,
    )
    m_dense = SLM(cfg).double().train()
    _init_nontrivial(m_dense)
    with torch.no_grad():
        m_dense.halt.bias.fill_(0.5)
    m_dense.alone = m_dense.alone_fed = 0.0
    m_dense.thin_fed = m_dense.thin_mlp = m_dense.split = False

    m_thin = copy.deepcopy(m_dense)
    m_thin.thin_fed = True
    m_thin.thin_mlp = True
    m_thin.thin_once = thin_once
    m_thin.thin_ckpt = thin_ckpt

    B, T = 2, 16
    idx = torch.randint(10, 50, (B, T))
    idx[:, 4] = ASST
    w = torch.ones(B, T, dtype=torch.float64)
    think = torch.zeros(B, T, dtype=torch.bool)
    think[:, 4:14] = True

    torch.manual_seed(777)
    l_d, _ = m_dense.loss(idx, w, think, p_seq=0.5, p_think=0.5)
    l_d.backward()
    torch.manual_seed(777)
    l_t, _ = m_thin.loss(idx, w, think, p_seq=0.5, p_think=0.5)
    l_t.backward()

    assert abs(l_t.item() - l_d.item()) < 1e-10, f"loss diff {abs(l_t.item() - l_d.item())}"
    for (n, pd), (_, pt) in zip(m_dense.named_parameters(), m_thin.named_parameters()):
        if pd.grad is None:
            assert pt.grad is None, f"unexpected grad on {n}"
        else:
            assert pt.grad is not None, f"missing grad on {n}"
            assert (pt.grad - pd.grad).abs().max().item() < 1e-9, f"grad diff on {n}"


def test_decode_bare_expand0_b1_cg_key_and_parity(monkeypatch):
    """Regression test for M3: `expand=0`, `overlay=False`, `B=1` must match forward==step exactly and
    build a CUDA-Graph cache key in `_get_step_cg` without indexing dense `st['key'][1]` as a tuple."""
    from slm.cache import Window
    from slm.memory import Pending

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    torch.manual_seed(53)
    m = SLM(_cfg(expand=0, active=0, retro_bind=0, lex_ent=0, chunk=4, max_loops=3, cap=4)).double().eval()
    _init_nontrivial(m)
    idx = torch.randint(10, 50, (1, 12))
    idx[:, 3] = ASST
    with torch.no_grad():
        fwd_l, _ = m.forward(idx, overlay=False, thr=0.5)
        st = m.init_state(1, idx.device)
        step_l = torch.stack([m.step(idx[:, p], st, overlay=False, thr=0.5) for p in range(12)], 1)
    assert (step_l - fwd_l).abs().max().item() < 1e-10

    # Exercise `_get_step_cg` eligibility + cache-key construction directly on CPU with a capturing cache sentinel
    assert not isinstance(st["key"][1], tuple) and st["key"][1].shape[0] == 1
    captured = {}

    class _CaptureCache(dict):
        def __contains__(self, k):
            captured["key"] = k
            return True

        def __getitem__(self, k):
            return {"sentinel": True}

    st["_cg_cache"] = _CaptureCache()
    win = Window(st, 1, m.c.chunk, m.c.max_loops, m.c.top, len(m.pre), len(m.loop), idx.device, sparse_mid=False, kv_half=False)
    pend = Pending(m.mem, st, m.c.chunk, overlay=False)
    got = m._get_step_cg(idx[:, 0], st, win, pend, overlay=False, bare=True, table=m.table(), sk_step=None, has_pick=False)
    assert got == {"sentinel": True}
    assert "key" in captured


def test_mem_pre_loop_causal_loop0_sees_dm_on_pass0():
    """Verify `dM` read enters `loop[0]` on pass 0."""
    torch.manual_seed(7)
    m = SLM(_cfg(lex_ent=0, mem_read_heads=2)).double().eval()
    _init_nontrivial(m)
    B, T = 1, 16
    idx = torch.randint(10, 50, (B, T))
    seen_in = []
    hook = m.loop[0].register_forward_pre_hook(lambda mod, args: seen_in.append(args[0].detach().clone()))
    try:
        sheet = torch.randint(10, 50, (B, 1, 8))
        sets = m.write_sets(sheet)
        load_at = torch.tensor([[0]])
        m.forward(idx, overlay=True, sets=sets, load_at=load_at, thr=0.9999)
        in_with = seen_in.pop()
        m.forward(idx, overlay=True, sets=None, load_at=None, thr=0.9999)
        in_without = seen_in.pop()
    finally:
        hook.remove()
    diff = (in_with - in_without).abs().max().item()
    assert diff > 1e-4, f"loop[0] input did not see dM read on pass 0 (diff={diff})"


def test_mem_pre_loop_write_set_matches_forward_dm_fp64():
    """Verify `write_set` and `_sheet_encode` produce the exact same `dM` as `forward()` pass 0."""
    torch.manual_seed(11)
    m = SLM(_cfg(lex_ent=0, chunk=8)).double().eval()
    _init_nontrivial(m)
    idx = torch.randint(10, 50, (2, 16))
    dm_ws = m.write_set(idx, sweeps=1, allow_compile=False)
    # _write_set_pair (non-compiled) & forward overlay
    _, info = m.forward(idx, overlay=True, thr=0.9999)
    dm_fwd = info["dM"]
    assert (dm_ws - dm_fwd).abs().max().item() < 1e-12, f"write_set vs forward dM diff {(dm_ws - dm_fwd).abs().max().item()}"
    # _sheet_encode matches write_set plan directly
    x_emb = torch.nn.functional.embedding(idx, m.table(read=True))
    from slm.model import rope
    cis = rope(0, idx.shape[1], m.c.hd, idx.device).double()
    cis_r = rope(0, idx.shape[1], m.mem.retro_d, idx.device).double()
    rows, val_z, v, scale, sp = m._sheet_encode(x_emb, idx != 0, cis, cis_r)
    dM = val_z.new_zeros(len(idx), m.c.expand, m.c.dv)
    for s in range(rows.shape[1]):
        dM = (m.mem.write_first_gathered if s == 0 else m.mem.write_gathered)(
            dM, rows[:, s], val_z[:, s], None, v[:, s], scale[:, s],
        )
    assert (dM - dm_ws).abs().max().item() < 1e-12


@pytest.mark.parametrize("mem_read_heads", [1, 2])
def test_mem_pre_loop_all_training_paths_exact_fp64(mem_read_heads):
    """Exact fp64 fwd + bwd parity (`< 1e-10`) across dense == thin (thin_mlp False & True) == split == rows_pass
    == story `_rows_tail` == `beyond()`, WITH loaded fact sheets (`sheets`, `load_at`) and `set_decay`."""
    torch.manual_seed(29 + mem_read_heads)
    m_base = SLM(_cfg(mem_read_heads=mem_read_heads, chunk=8, max_loops=4, cap=8)).double().train()
    _init_nontrivial(m_base)
    with torch.no_grad():
        m_base.halt.bias.fill_(0.6)  # mixed halting across passes 0..3

    B, T = 2, 24
    idx = torch.randint(10, 50, (B, T))
    idx[:, 0] = ASST
    w = torch.ones(B, T, dtype=torch.float64)
    think = torch.zeros(B, T, dtype=torch.bool)
    think[:, 4:18] = True
    calm = torch.ones(B, T, dtype=torch.bool)
    sheets = torch.randint(10, 50, (B, 2, 8))
    load_at = torch.tensor([[0, 10], [2, 17]])
    thoughts = torch.full((B, 7, m_base.c.slots, T), -1, dtype=torch.long)
    thoughts[0, :6, 0, 10] = 15; thoughts[0, :6, 1, 10] = 20
    thoughts[1, :5, 0, 14] = 18; thoughts[1, :5, 1, 14] = 22

    def run_variant(alone, alone_fed, thin_fed, thin_mlp, split, rest, use_thoughts):
        m = copy.deepcopy(m_base)
        m.alone, m.alone_fed, m.thin_fed, m.thin_mlp, m.split = alone, alone_fed, thin_fed, thin_mlp, split
        torch.manual_seed(2026)
        loss, _ = m.loss(
            idx, w, think, sheets=sheets, load_at=load_at,
            p_seq=0.5 if not rest else 0.0, p_think=0.25 if not rest else 0.0,
            calm=calm, rest=rest,
            thoughts=thoughts if use_thoughts else None,
            p_chain=1.0 if use_thoughts else 0.0,
        )
        loss.backward()
        grads = {n: (torch.zeros_like(p) if p.grad is None else p.grad.clone()) for n, p in m.named_parameters()}
        return loss.item(), grads

    # 1. Task batch with beyond() chains: dense vs thin(False) vs thin(True) vs split vs rows_pass
    l_ref, g_ref = run_variant(0.0, 0.0, False, False, False, False, True)
    for label, kw in (
        ("thin_no_mlp", dict(alone=0.0, alone_fed=0.0, thin_fed=True, thin_mlp=False, split=False)),
        ("thin_mlp", dict(alone=0.0, alone_fed=0.0, thin_fed=True, thin_mlp=True, split=False)),
        ("split", dict(alone=1.0, alone_fed=0.0, thin_fed=False, thin_mlp=False, split=True)),
        ("rows_pass", dict(alone=1.0, alone_fed=1.0, thin_fed=False, thin_mlp=False, split=False)),
    ):
        lv, gv = run_variant(**kw, rest=False, use_thoughts=True)
        assert abs(lv - l_ref) < 1e-10, f"task {label} (H={mem_read_heads}) loss diff {abs(lv - l_ref)}"
        for n in g_ref:
            diff = (gv[n] - g_ref[n]).abs().max().item()
            assert diff < 1e-9, f"task {label} (H={mem_read_heads}) grad diff {diff:.3e} on {n}"

    # 2. Story batch (`rest=True`): dense vs `_rows_tail`
    ls_ref, gs_ref = run_variant(0.0, 0.0, False, False, False, True, False)
    ls_rt, gs_rt = run_variant(1.0, 1.0, False, False, False, True, False)
    assert abs(ls_rt - ls_ref) < 1e-10, f"story _rows_tail (H={mem_read_heads}) loss diff {abs(ls_rt - ls_ref)}"
    for n in gs_ref:
        diff = (gs_rt[n] - gs_ref[n]).abs().max().item()
        assert diff < 1e-9, f"story _rows_tail (H={mem_read_heads}) grad diff {diff:.3e} on {n}"


@pytest.mark.parametrize("mode", ["1p", "4p", "gated", "deep", "bare"])
def test_mem_pre_loop_forward_step_prefill_parity_fp64(mode):
    """Exact fp64 parity (`< 1e-10`) of `forward()` == `step()` == `prefill() + step()` across 3 chunks."""
    torch.manual_seed(43)
    m = SLM(_cfg(chunk=4, max_loops=4, cap=8, mem_read_heads=2)).double().eval()
    _init_nontrivial(m)
    overlay = (mode != "bare")
    with torch.no_grad():
        if mode == "1p":
            m.halt.bias.fill_(10.0)
            thr = 0.5
        elif mode == "4p":
            m.halt.bias.fill_(-10.0)
            m.says.bias.fill_(-5.0)
            thr = 0.9999
        elif mode == "gated":
            m.halt.bias.fill_(0.0)
            m.says.bias.fill_(0.2)
            thr = 0.5
        elif mode == "deep":
            m.halt.bias.fill_(-10.0)
            m.says.bias.fill_(5.0)
            thr = 0.5
        else:  # bare (overlay=False)
            m.halt.bias.fill_(0.0)
            m.says.bias.fill_(0.1)
            thr = 0.5

    B, T = 3, 12  # 3 full chunks -> exercises chunk folding, dM read across chunks, window slide
    idx = torch.randint(10, 50, (B, T))
    # First 5 tokens are prompt (fed_once=True), then ASST at pos 5 -> tests prefill() + step()!
    idx[:, 5] = ASST

    fwd_logits, fwd_info = m.forward(idx, overlay=overlay, thr=thr)

    # 1. Pure token-by-token step()
    st = m.init_state(B, idx.device)
    step_logits = torch.stack([m.step(idx[:, p], st, overlay=overlay, thr=thr) for p in range(T)], 1)
    assert int(st["passes"]) == int(fwd_info["passes"])
    assert (step_logits - fwd_logits).abs().max().item() < 1e-10

    # 2. Chunked prefill() for prompt tokens followed by step()
    st_pf = m.init_state(B, idx.device)
    n_pf = m.prefill(idx, st_pf, overlay=overlay)
    assert n_pf == 5
    tail_logits = torch.stack([m.step(idx[:, p], st_pf, overlay=overlay, thr=thr) for p in range(n_pf, T)], 1)
    assert (tail_logits - fwd_logits[:, n_pf:]).abs().max().item() < 1e-10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mem_pre_loop_cuda_compiled_and_step_cg_target_arch():
    """Verify compiled fullgraph training (`8Q/8KV@64`, `dw=192`, `id_dim=64`, `mem_pre_loop=True`, `near=False`)
    and CUDA-Graph `step()` parity against eager `forward()`."""
    dev = torch.device("cuda")
    torch.manual_seed(293)
    cfg = _cfg(
        d=256, n_head=8, head=64, kv_heads=8, coda_n_head=8, coda_kv_heads=8,
        mlp=512, loop_mlp=512, coda_mlp=512, chunk=64, words=64, dw=192, id_dim=64,
        small_emb=True, in_proj=True, dk=160, dv=128, expand=512, active=16,
        lanes=8, lane_k=4, pass_attn=32, pass_attn_heads=4, lex_ent=256, retro_bind=64,
    )
    m_c = SLM(cfg).to(dev).train()
    _init_nontrivial(m_c)
    with torch.no_grad():
        m_c.halt.bias.fill_(0.8)
    m_e = copy.deepcopy(m_c)
    m_c.thin_mlp = m_e.thin_mlp = True
    m_c.compile_conv(workers=1, rows=True, prelude=True, coda=True)

    B, T = 2, 128
    idx = torch.randint(10, 50, (B, T), device=dev)
    idx[:, 0] = ASST
    w = torch.ones(B, T, device=dev)
    think = torch.zeros(B, T, dtype=torch.bool, device=dev)
    think[:, 64:96] = True
    calm = torch.ones(B, T, dtype=torch.bool, device=dev)
    sheets = torch.randint(10, 50, (B, 1, 64), device=dev)
    load_at = torch.tensor([[0], [32]], device=dev)
    thoughts = torch.full((B, 7, cfg.slots, T), -1, dtype=torch.long, device=dev)
    thoughts[0, :6, 0, 72:80] = 15; thoughts[0, :6, 1, 72:80] = 20
    thoughts[1, :5, 0, 72:80] = 18; thoughts[1, :5, 1, 72:80] = 22

    # 1. Compiled task + sheets + beyond() + thin_mlp vs eager in bf16
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(55)
        lc, _ = m_c.loss(idx, w, think, sheets=sheets, load_at=load_at, p_seq=0.5, p_think=0.25, calm=calm, rest=False, thoughts=thoughts, p_chain=1.0)
        torch.manual_seed(55)
        le, _ = m_e.loss(idx, w, think, sheets=sheets, load_at=load_at, p_seq=0.5, p_think=0.25, calm=calm, rest=False, thoughts=thoughts, p_chain=1.0)
    assert abs(lc.item() - le.item()) < 1e-2, f"compiled task diff {abs(lc.item() - le.item())}"
    lc.backward()
    # Verify key parameters received finite non-None gradients
    for name in ("word.weight", "word_in.weight", "mem.q.weight", "mem.q_extra.weight", "mem.o.weight", "mem.o_extra.weight", "mem.eta", "reads.weight", "loop.0.qkv.weight"):
        p = dict(m_c.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"

    # 2. Compiled story `_rows_tail`
    m_c.zero_grad(set_to_none=True)
    m_e.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(56)
        lcs, _ = m_c.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
        torch.manual_seed(56)
        les, _ = m_e.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
    assert abs(lcs.item() - les.item()) < 1e-2, f"compiled story diff {abs(lcs.item() - les.item())}"
    lcs.backward()

    # 3. CUDA Graph `step()` vs `forward()` in fp32 across 2 chunks (128 tokens)
    m_eval = copy.deepcopy(m_e).eval()
    m_eval.kv_half = False
    with torch.no_grad():
        m_eval.halt.bias.fill_(0.0)
        fwd_l, fwd_i = m_eval.forward(idx, overlay=True, thr=0.5)
        st = m_eval.init_state(B, dev)
        st_l = torch.stack([m_eval.step(idx[:, p], st, overlay=True, thr=0.5) for p in range(T)], 1)
        assert "_cg" in st, "CUDA graph step path did not activate"
        assert int(st["passes"]) == int(fwd_i["passes"])
        assert (st_l - fwd_l).abs().max().item() < 2e-4, f"CUDA-Graph step vs forward diff {(st_l - fwd_l).abs().max().item()}"


def test_mem_pre_loop_harness_ragged_matches_single_fp64():
    """Verify batched ragged `harness.run` (`_prefill_aligned` + `step(rag=True)` + `pend.end_rows`)
    matches single-stream `harness.run` under `mem_pre_loop=True` across chunk boundaries."""
    from slm.harness import MemFS, Stream, run

    torch.manual_seed(77)
    m = SLM(_cfg(chunk=4, max_loops=4, cap=6, mem_read_heads=2)).double().eval()
    _init_nontrivial(m)
    with torch.no_grad():
        m.halt.bias.fill_(0.0)
    prompts = ["Hello world!", "A slightly longer prompt crossing chunks."]
    # Single-stream reference
    ref_outs = []
    for p in prompts:
        st1 = m.init_state(1, torch.device("cpu"))
        s1 = Stream(MemFS(), max_gen=12)
        s1.user(p)
        run(m, [s1], st1, overlay=True, thr=0.5, max_steps=64)
        ref_outs.append(list(s1.answer))
    # Batched ragged
    st2 = m.init_state(2, torch.device("cpu"))
    streams = []
    for p in prompts:
        s = Stream(MemFS(), max_gen=12)
        s.user(p)
        streams.append(s)
    run(m, streams, st2, overlay=True, thr=0.5, max_steps=64)
    assert [list(s.answer) for s in streams] == ref_outs


def test_mem_pre_loop_train_cli_smoke(tmp_path, monkeypatch):
    """Verify `train.py` runs cleanly end-to-end with pre-loop Overlay and SimpleHC."""
    import train as train_mod
    Vocab = train_mod.Vocab

    monkeypatch.setattr(train_mod, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train_mod.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train_mod.torch.cuda, "is_available", lambda: False)

    out_dir = tmp_path / "run"
    common = [
        "--out", str(out_dir),
        "--stories", "", "--held", "", "--words", "",
        "--no-compile", "--no-bf16", "--workers", "1",
        "--d", "64", "--n-head", "4", "--head", "16", "--kv-heads", "4",
        "--coda-n-head", "4", "--coda-kv-heads", "4",
        "--mlp", "128", "--loop-mlp", "128", "--coda-mlp", "128",
        "--n-loop", "3", "--chunk", "16", "--lens", "32", "--story-max", "32",
        "--batch-tokens", "64", "--grad-accum", "1",
        "--expand", "128", "--dv", "32", "--mem-read-heads", "2",
        "--retro-bind", "16", "--lex-ent", "64", "--lanes", "4", "--lane-k", "2",
        "--pass-attn", "16", "--pass-attn-heads", "2", "--loopback",
        "--second-at", "0", "--steps", "2", "--stop-at", "1", "--eval-every", "4",
    ]
    prev_prec = torch.get_float32_matmul_precision()
    try:
        train_mod.main(common)
    finally:
        torch.set_float32_matmul_precision(prev_prec)
    m = load(str(out_dir / "model.pt"))
    assert m.c.lanes == 4 and m.c.loopback is True


@pytest.mark.parametrize("thin_once", [True, False])
def test_thin_ckpt_compact_kv_mid_parity(thin_once):
    """D299: activation-checkpointed `_thin_blocks_ckpt` + compact `kv_mid` must match uncheckpointed
    dense-`kv_mid` thin passes in loss, `reads` count, and every parameter gradient across both `thin_once=True/False`."""
    from slm.tok import ASST, BOS, END, EOT, LOAD, PAD, RES, USER

    torch.manual_seed(299)
    cfg = _cfg(chunk=8, max_loops=4, cap=6,
               mem_read_heads=2, mem_gate=True, step_gate=16, step_gate_dx=True,
               loop_mid_kv=True, fed_once=True, halt_best=True)
    m = SLM(cfg).train()
    m.mem.fast_crowd = True
    m.mem.one_back = True
    m.split = False
    m.thin_fed = True
    m.thin_mlp = True
    m.thin_once = thin_once
    m.alone_fed = 0.0  # force `_thin_go` even on tiny batch
    _init_nontrivial(m)
    with torch.no_grad():
        m.reads.bias.fill_(1.0)
        m.halt.bias.fill_(-0.5)

    B, T = 2, 24
    idx = torch.randint(40, 80, (B, T))
    idx[:, 0] = BOS
    idx[:, 1] = USER
    idx[:, 6] = ASST
    idx[:, 7] = LOAD
    idx[:, 9] = END
    idx[:, 10] = RES
    idx[:, 12] = END
    idx[:, 17] = EOT
    idx[:, 18] = USER
    idx[:, 21] = ASST
    idx[:, 23] = EOT
    weight = torch.zeros(B, T)
    weight[:, 13:18] = 2.0
    weight[:, 22:24] = 2.0
    think = torch.zeros(B, T, dtype=torch.bool)
    think[:, 12:17] = True
    think[:, 21:23] = True
    sheets = torch.randint(40, 80, (B, 1, 8))
    load_at = torch.full((B, 1), 9, dtype=torch.long)

    outs = {}
    for ck in (False, True):
        m.thin_ckpt = ck
        m.zero_grad(set_to_none=True)
        torch.manual_seed(42)
        loss, st = m.loss(idx, weight, think, sheets=sheets, load_at=load_at,
                          p_seq=0.5, p_think=1.0, regret=4.0, read_cost=1e-3)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        outs[ck] = (loss.item(), float(st["reads"]), grads)

    l0, r0, g0 = outs[False]
    l1, r1, g1 = outs[True]
    assert abs(l0 - l1) < 1e-5, f"loss mismatch ({thin_once}): {l0} vs {l1}"
    assert abs(r0 - r1) < 1e-6, f"reads mismatch: {r0} vs {r1}"
    assert set(g0.keys()) == set(g1.keys())
    for n in g0:
        if g0[n].norm() > 1e-6:
            cos = torch.nn.functional.cosine_similarity(g0[n].flatten(), g1[n].flatten(), dim=0).item()
            assert cos > 0.99999, f"grad cos mismatch on {n}: {cos}"


def test_n_pre_and_coda_cli_and_8layer_parity(tmp_path, monkeypatch):
    """Verify `--n-pre 3 --n-loop 3 --coda 2` (8-layer A4) CLI flags, resume mismatch guards, exact fp64
    forward/step/prefill parity, and full loss/backward across all 3 prelude + 3 loop + 2 coda blocks."""
    import train as T
    Vocab = T.Vocab

    monkeypatch.setattr(T, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=T.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(T.torch.cuda, "is_available", lambda: False)

    out = tmp_path / "a4_cli"
    common = [
        "--out", str(out), "--words", "", "--d", "64", "--n-head", "4", "--head", "16", "--kv-heads", "4",
        "--coda-n-head", "4", "--coda-kv-heads", "4", "--n-pre", "3", "--n-loop", "3", "--coda", "2",
        "--mlp", "128", "--loop-mlp", "128", "--coda-mlp", "128",
        "--chunk", "16", "--lens", "32", "--batch-tokens", "64", "--grad-accum", "1",
        "--expand", "128", "--dv", "32", "--stories", "", "--held", "",
        "--second-at", "0", "--steps", "2", "--stop-at", "1", "--eval-every", "4",
        "--workers", "1", "--compile", "off", "--no-bf16", "--seed", "19",
    ]
    prev_prec = torch.get_float32_matmul_precision()
    try:
        T.main(common)
        m_cli = load(str(out / "model.pt"))
        assert (m_cli.c.n_pre, m_cli.c.n_loop, m_cli.c.coda) == (3, 3, 2)
        with pytest.raises(AssertionError, match="n-pre"):
            T.main(common + ["--resume", str(out / "model.pt"), "--start-step", "1", "--stop-at", "2", "--n-pre", "2"])
        with pytest.raises(AssertionError, match="coda"):
            T.main(common + ["--resume", str(out / "model.pt"), "--start-step", "1", "--stop-at", "2", "--coda", "1"])
    finally:
        torch.set_float32_matmul_precision(prev_prec)

    torch.manual_seed(404)
    m = SLM(_cfg(n_pre=3, n_loop=3, coda=2, chunk=4, max_loops=4, cap=7, mem_read_heads=2)).double().eval()
    _init_nontrivial(m)
    with torch.no_grad():
        m.halt.bias.fill_(-0.1)
        m.says.bias.fill_(2.0)
    idx = torch.randint(10, 60, (2, 12))
    idx[:, 5] = ASST
    fwd_l, fwd_i = m.forward(idx, overlay=True, thr=0.5)
    st = m.init_state(2, idx.device)
    step_l = torch.stack([m.step(idx[:, p], st, overlay=True, thr=0.5) for p in range(12)], 1)
    st2 = m.init_state(2, idx.device)
    took = m.prefill(idx[:, :5], st2, overlay=True)
    pre_l = torch.stack([m.step(idx[:, p], st2, overlay=True, thr=0.5) for p in range(took, 12)], 1)
    assert int(st["passes"]) == int(fwd_i["passes"])
    assert (step_l - fwd_l).abs().max().item() < 1e-10
    assert (pre_l - fwd_l[:, took:]).abs().max().item() < 1e-10


def test_coda_ckpt_and_quiet_halt_chunk_exact_fp64_grad_parity():
    """Verify per-block `_coda_kv_ckpt`, chunked `_coda_rows`, and chunked/checkpointed `_quiet_halt`
    produce exact fp64 forward & backward gradient parity across all parameters on 8-layer A4 (`coda=2`),
    including task batches, `rest=True` `ponder_calm` (`halt_best=True/False`), `len(b)=1/3` edge cases,
    and frozen-input `_coda_kv_ckpt`."""
    torch.manual_seed(909)
    cfg = _cfg(n_pre=3, n_loop=3, coda=2, chunk=4, max_loops=4, cap=6, mem_read_heads=2,
               ponder_calm=0.005, halt_best=True, halt_delta=True)
    m_ref = SLM(cfg).double().train()
    _init_nontrivial(m_ref)
    with torch.no_grad():
        m_ref.halt.bias.fill_(-1.5)  # force multi-pass execution across all tokens (fresh-init burst)
        m_ref.says.bias.fill_(0.2)
    m_ref.coda_ckpt = False
    m_ref.coda_row_chunk = 0
    m_ref.quiet_halt_chunk = 0

    m_opt = copy.deepcopy(m_ref)
    m_opt.coda_ckpt = True
    m_opt.coda_row_chunk = 5
    m_opt.quiet_halt_chunk = 3

    B, T = 2, 16
    idx = torch.randint(10, 60, (B, T))
    idx[:, 6] = ASST
    w = torch.ones(B, T, dtype=torch.float64)
    think = torch.zeros(B, T, dtype=torch.bool)
    think[:, 6:14] = True
    calm = torch.ones(B, T, dtype=torch.bool)
    thoughts = torch.full((B, 5, cfg.slots, T), -1, dtype=torch.long)
    thoughts[0, :2, 0, 8:11] = 15
    thoughts[1, :3, 0, 8:10] = 19

    # 1. Task batch (full `said()` with i1/i2/i3/i4, `_coda_kv_ckpt`, chunked `_coda_rows`)
    torch.manual_seed(11)
    l_ref, _ = m_ref.loss(idx, w, think, p_seq=0.5, p_think=0.5, calm=calm, rest=False, thoughts=thoughts, p_chain=1.0)
    l_ref.backward()
    torch.manual_seed(11)
    l_opt, _ = m_opt.loss(idx, w, think, p_seq=0.5, p_think=0.5, calm=calm, rest=False, thoughts=thoughts, p_chain=1.0)
    l_opt.backward()
    assert abs(l_opt.item() - l_ref.item()) < 1e-12, f"task loss diff {abs(l_opt.item() - l_ref.item())}"
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None, f"unexpected grad on {n1}"
        else:
            assert p2.grad is not None, f"missing grad on {n1}"
            d = (p1.grad - p2.grad).abs().max().item()
            assert d < 1e-11, f"task grad diff on {n1}: {d}"

    # 2. Open-text `rest=True` `ponder_calm` batch (`halt_best=True` AND `halt_best=False`)
    for halt_best in (True, False):
        m_ref.c = replace(m_ref.c, halt_best=halt_best)
        m_opt.c = replace(m_opt.c, halt_best=halt_best)
        m_ref.zero_grad(set_to_none=True)
        m_opt.zero_grad(set_to_none=True)
        torch.manual_seed(22)
        lr_s, _ = m_ref.loss(idx, w, torch.zeros_like(think), p_seq=0.0, p_think=0.0, calm=calm, rest=True)
        lr_s.backward()
        torch.manual_seed(22)
        lo_s, _ = m_opt.loss(idx, w, torch.zeros_like(think), p_seq=0.0, p_think=0.0, calm=calm, rest=True)
        lo_s.backward()
        assert abs(lo_s.item() - lr_s.item()) < 1e-12, f"rest(halt_best={halt_best}) loss diff {abs(lo_s.item() - lr_s.item())}"
        for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
            if p1.grad is None:
                assert p2.grad is None, f"unexpected grad on {n1}"
            else:
                assert p2.grad is not None, f"missing grad on {n1}"
                assert (p1.grad - p2.grad).abs().max().item() < 1e-11, f"rest(halt_best={halt_best}) grad diff on {n1}"
        for hname in ("halt.weight", "halt.bias", "halt_delta.weight", "halt_mag.weight", "coda.0.qkv.weight", "coda.1.fc.weight"):
            g2 = dict(m_opt.named_parameters())[hname].grad
            assert g2 is not None and g2.abs().max().item() > 0.0, f"missing/zero grad on {hname}"

    # 3. Chunk edge cases (`len(b) == 1, 3` with `coda_row_chunk = 2`) & frozen-input `_coda_kv_ckpt`
    from slm.layers import rope
    cis = rope(0, T, cfg.hd, idx.device)
    held = torch.randn(B, T, cfg.d, dtype=torch.float64)  # requires_grad=False
    m_ref.zero_grad(set_to_none=True)
    m_opt.zero_grad(set_to_none=True)
    out_r, kvs_r = m_ref._coda_kv(held, cis)
    out_r.pow(2).mean().backward()
    out_o, kvs_o = m_opt._coda_kv_ckpt(held, cis)
    out_o.pow(2).mean().backward()
    assert (out_o - out_r).abs().max().item() < 1e-12
    for kr, ko in zip(kvs_r, kvs_o):
        assert (ko - kr).abs().max().item() < 1e-12
    for cname in ("coda.0.qkv.weight", "coda.0.fc.weight", "coda.1.qkv.weight", "coda.1.fc.weight"):
        g1 = dict(m_ref.named_parameters())[cname].grad
        g2 = dict(m_opt.named_parameters())[cname].grad
        assert g1 is not None and g2 is not None and g2.abs().max().item() > 0.0
        assert (g1 - g2).abs().max().item() < 1e-12

    m_opt.coda_row_chunk = 2
    with torch.no_grad():
        for k_len in (1, 3, 7):
            u = torch.randn(k_len, cfg.d, dtype=torch.float64)
            bb = torch.arange(k_len) % B
            tt = torch.arange(k_len) % T
            got_r = m_ref._coda_rows(u, kvs_r, cis, bb, tt)
            got_o = m_opt._coda_rows(u, kvs_r, cis, bb, tt)
            assert (got_o - got_r).abs().max().item() < 1e-12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for compiled packed coda ckpt test")
def test_coda_ckpt_cuda_compiled_parity_and_vram():
    """Verify compiled `quick_coda_kv_ckpt` + `quick_coda_packed_ckpt` + chunked `_coda_rows` + `_quiet_halt`
    match uncheckpointed `coda=2` on CUDA in bf16 and reduce peak VRAM on unhalted 8-pass bursts."""
    dev = torch.device("cuda")
    torch.manual_seed(910)
    cfg = _cfg(d=128, n_head=4, head=32, kv_heads=4, coda_n_head=4, coda_kv_heads=4,
               mlp=256, loop_mlp=256, coda_mlp=256, n_pre=3, n_loop=3, coda=2,
               chunk=32, max_loops=8, cap=8, mem_read_heads=2, ponder_calm=0.005, halt_best=True)
    m_plain = SLM(cfg).to(dev).train()
    _init_nontrivial(m_plain)
    with torch.no_grad():
        m_plain.halt.bias.fill_(-4.0)  # all 8 passes run (fresh-init burst)
    m_plain.thin_mlp = True
    m_plain.coda_ckpt = False
    m_plain.coda_row_chunk = 0
    m_plain.quiet_halt_chunk = 0
    m_ckpt = copy.deepcopy(m_plain)
    m_ckpt.coda_ckpt = True
    m_ckpt.coda_row_chunk = 512
    m_ckpt.quiet_halt_chunk = 256
    m_plain.compile_conv(workers=1, rows=True, prelude=True, coda=True)
    m_ckpt.compile_conv(workers=1, rows=True, prelude=True, coda=True)

    B, T = 4, 256
    idx = torch.randint(10, 60, (B, T), device=dev)
    w = torch.ones(B, T, device=dev)
    think = torch.zeros(B, T, dtype=torch.bool, device=dev)
    calm = torch.ones(B, T, dtype=torch.bool, device=dev)

    # Warmup compile on both
    for m in (m_plain, m_ckpt):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(42)
            l, _ = m.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
        l.backward()

    # Measured parity + peak VRAM
    peaks, losses = {}, {}
    for name, m in (("plain", m_plain), ("ckpt", m_ckpt)):
        m.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(43)
            l, _ = m.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
        l.backward()
        torch.cuda.synchronize()
        losses[name] = l.item()
        peaks[name] = torch.cuda.max_memory_allocated()

    assert abs(losses["ckpt"] - losses["plain"]) < 1e-2, f"CUDA compiled loss diff {losses}"
    assert peaks["ckpt"] < peaks["plain"], f"expected ckpt peak < plain peak, got {peaks}"
    for pname in ("coda.0.qkv.weight", "coda.1.fc.weight", "halt.weight", "halt_delta.weight"):
        g1 = dict(m_plain.named_parameters())[pname].grad
        g2 = dict(m_ckpt.named_parameters())[pname].grad
        assert g1 is not None and g2 is not None and torch.isfinite(g2).all()
        rel = (g1 - g2).abs().max().item() / max(g1.abs().max().item(), 1e-6)
        assert rel < 5e-2, f"CUDA compiled grad diff on {pname}: rel={rel}"
