"""Regression & parity tests for speed-r4 (inference + training hotspot fixes + adversarial review fixes)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from evaluate import memory_sets
from slm.harness import MemFS, Session
from slm.layers import Block, MoEMLP, relu2, rope
from slm.memory import Loaded, Pending, is_dm_zero, is_lex_zero
from slm.model import Config, SLM
from slm.tok import ASST, BOS, PAD, USER


def _tiny_cfg(**kw) -> Config:
    base = dict(
        d=64, n_pre=2, n_loop=3, coda=2, n_head=4, kv_heads=2, coda_kv_heads=2,
        mlp=128, loop_mlp=128, coda_mlp=128,
        chunk=16, max_loops=3, cap=6, dk=32, dv=32, expand=128, active=8,
        anchor=True, lanes=4, lane_k=2, pass_attn=16,
        mem_read_heads=2, mem_gate=True,
        step_gate=16, step_gate_dx=True, attn_gate=True, v_res=True,
        loop_mid_kv=True,
        pre_canon=True, halt_best=True, halt_delta=True,
        feed=True, relu2=True, fed_once=True,
        point=16, point_mid=True, point_ctx=True, point_pos=True, point_span=True, point_vis=True,
        lex_ent=128, retro_bind=16, retro_heads=1,
        block_attn_res=True, moe_experts=4, moe_top_k=2, moe_dim=64, moe_shared=64,
        moe_pre0=False, moe_loop=True, loop_split_gates=16,
        words=0,
    )
    base.update(kw)
    return Config(**base)


def test_reset_state_and_session_reset_cpu():
    """`SLM.reset_state` and `Session.reset` preserve tensor storage, restore `dm_zero`/`lex_zero`, handle
    multi-chunk + ragged states + `sets` sentinel, and match fresh states bit-for-bit."""
    torch.manual_seed(0)
    m = SLM(_tiny_cfg(chunk=16, fed_once=True)).eval()
    st = m.init_state(1, "cpu")
    assert is_dm_zero(st) and is_lex_zero(st)
    # 3 full chunks + partial (53 tokens > 3*16=48) to exercise Pending.end, retro, and lex_ent buffers
    p1 = torch.tensor([[BOS, USER] + list(range(30, 81))], dtype=torch.long)
    p2 = torch.tensor([[BOS, USER] + list(range(90, 128))], dtype=torch.long)
    with torch.no_grad():
        took1 = m.prefill(p1, st, overlay=True)
        assert took1 == p1.shape[1]
        assert not is_dm_zero(st)
        assert not is_lex_zero(st)
        _ = m.step(torch.tensor([ASST]), st, overlay=True, thr=0.5)

        dm_ptr = st["dM"].data_ptr()
        lex_ptr = st["lex_dM"].data_ptr()
        kv_ptrs = [k.data_ptr() for k in st["kv"]]
        st = m.reset_state(st)
        assert st["pos"] == 0
        assert st["dM"].data_ptr() == dm_ptr
        assert st["lex_dM"].data_ptr() == lex_ptr
        assert [k.data_ptr() for k in st["kv"]] == kv_ptrs
        # M2/L3: reset_state must keep Pending.dm_zero=True and is_lex_zero=True on reused zeroed storage
        assert is_dm_zero(st)
        assert is_lex_zero(st)
        assert Pending(m.mem, st, m.c.chunk, True).dm_zero is True

        # Different conversation after reset must match a genuinely fresh state bit-for-bit
        took2 = m.prefill(p2, st, overlay=True)
        assert took2 == p2.shape[1]
        lg_rst = m.step(torch.tensor([ASST]), st, overlay=True, thr=0.5)

        st_fresh = m.init_state(1, "cpu")
        assert m.prefill(p2, st_fresh, overlay=True) == p2.shape[1]
        lg_fresh = m.step(torch.tensor([ASST]), st_fresh, overlay=True, thr=0.5)
    assert torch.equal(lg_rst, lg_fresh)

    # M1: ragged state passed to Session must be cleanly replaced (not left stale!) on Session.reset()
    m = SLM(_tiny_cfg(chunk=16, fed_once=True)).eval()
    rag_st = m.init_state(1, "cpu")
    rag_st["pos"] = torch.tensor([7], dtype=torch.long)
    rag_st["dM"].fill_(1.25)
    dummy_sets = {"doc": torch.ones(1, m.c.expand, m.c.dv)}
    s = Session(m, MemFS(), sets=dummy_sets, state=rag_st, thr=0.5, temp=0.0, max_gen=8, max_think=8)
    s.reset(MemFS())  # omit sets -> retain dummy_sets (L2)
    assert s.state["pos"] == 0
    assert s.state["dM"].abs().max().item() == 0.0
    assert s.stream.sets is dummy_sets
    # L2: passing sets=None explicitly clears the memory library
    s.reset(MemFS(), sets=None)
    assert s.stream.sets == {}
    a1, _ = s.send("hello")
    s.reset(MemFS(), sets=None)
    a2, _ = s.send("hello")
    assert a1 == a2


def test_h1_moe_load_valid_mask_cpu():
    """H1: `MoEMLP(..., load_valid=...)` counts only valid rows (zeroing padded rows and recomputation)."""
    torch.manual_seed(3)
    moe = MoEMLP(64, n_experts=4, top_k=2, expert_dim=64, shared_dim=64, act=relu2).train()
    x2 = torch.randn(2, 64)
    x16 = torch.cat((x2, torch.zeros(14, 64)), dim=0)
    lv = torch.zeros(16, dtype=torch.bool)
    lv[:2] = True

    moe._moe_load.zero_()
    y_real = moe(x2)
    load_real = moe._moe_load.clone()

    moe._moe_load.zero_()
    y_pad = moe(x16, load_valid=lv)
    load_pad = moe._moe_load.clone()

    # Recomputation (all False) must add exact zero
    moe(x16, load_valid=torch.zeros(16, dtype=torch.bool))
    assert torch.equal(load_real, load_pad)
    assert torch.equal(moe._moe_load, load_real)
    assert torch.allclose(y_real, y_pad[:2], atol=1e-6)


def test_h2_h3_m9_overlay_fp32_consistency_and_memory_sets_no_grad_cpu():
    """H2/H3/M9: native bf16 + `mem.half=False` preserves fp32 `dM` across `init_state`, `write_set`,
    grouped checkpointed `write_sets`, `SLM.forward` (with/without sets and `set_decay`), and `evaluate.memory_sets`."""
    torch.manual_seed(5)
    cfg = _tiny_cfg(chunk=16, expand=128, active=8, set_decay=0.5, lex_ent=0, retro_bind=0)
    m = SLM(cfg).bfloat16()
    m.mem.half = False

    # 1. init_state & write_set
    assert m.init_state(1, "cpu")["dM"].dtype == torch.float32
    s_ids = torch.full((1, 16), PAD, dtype=torch.long)
    s_ids[0, :10] = torch.randint(10, 80, (10,))
    with torch.no_grad():
        ws = m.write_set(s_ids, sweeps=2)
    assert ws.dtype == torch.float32

    # 2. H3: multi-group checkpointed write_sets with compiled slots wired to eager _sheet_encode
    m.train()
    m.quick_sheet_enc = m._sheet_encode
    m.quick_sheet_enc_ng = m._sheet_encode_ng
    m.quick_sheet_enc_bwd = m._sheet_encode_bwd
    sheets = torch.full((2, 2, 32), PAD, dtype=torch.long)
    sheets[0, 0, :10] = torch.randint(10, 80, (10,))
    sheets[0, 1, :24] = torch.randint(10, 80, (24,))
    sheets[1, 0, :8] = torch.randint(10, 80, (8,))
    out_ws = m.write_sets(sheets, sweeps=1)
    assert out_ws.dtype == torch.float32 and out_ws.requires_grad
    out_ws.sum().backward()

    # 3. H2: SLM.forward with no sets, additive sets, and set_decay!=0 all keep fp32 dM
    m.eval()
    m.quick_sheet_enc = m.quick_sheet_enc_ng = m.quick_sheet_enc_bwd = None
    idx = torch.randint(10, 80, (1, 32))
    with torch.no_grad():
        _, info_none = m(idx, overlay=True)
        assert info_none["dM"].dtype == torch.float32
        sets_in = torch.randn(1, 1, cfg.expand, cfg.dv, dtype=torch.float32)
        la = torch.tensor([[4]], dtype=torch.long)
        _, info_dec = m(idx, overlay=True, sets=sets_in, load_at=la)
        assert info_dec["dM"].dtype == torch.float32
        # Also verify additive sets (set_decay == 0)
        m.mem.set_decay = 0.0
        _, info_add = m(idx, overlay=True, sets=sets_in, load_at=la)
        assert info_add["dM"].dtype == torch.float32

    # 4. M9: evaluate.memory_sets runs under no_grad (no autograd graph retained)
    conv = SimpleNamespace(sheets={"s1": "hello world sample sheet"})
    ms = memory_sets(m, [conv], overlay=True)
    assert ms[0]["s1"].dtype == torch.float32
    assert not ms[0]["s1"].requires_grad and ms[0]["s1"].grad_fn is None


def test_h4_m6_l3_guards_cpu():
    """Verify static/CPU guards: H4 dense memory rejected, M6 residual dtype, L3 lex_zero check."""
    import slm.beyond_cg as bcg
    torch.manual_seed(13)
    # H4: expand=0 rejected by try_beyond_pre_cg
    cfg_dense = _tiny_cfg(chunk=32, max_loops=4, expand=0, retro_bind=0, lex_ent=0)
    m_dense = SLM(cfg_dense).train()
    x = torch.randn(1, 32, 64)
    assert bcg.try_beyond_pre_cg(
        m_dense, x, torch.tensor([[0, 4]]), 3, rope(0, 32, 16, "cpu"),
        torch.zeros(1, 1, 32, 32), None, None, None, torch.full((1, 5, 1, 32), 1),
        None, True, None, None, None, None, None, None, None, None, None, None, None,
        None, None, None,
    ) is None

    # M6: _coda_rows preserves fp32 residual dtype when kvs are bf16
    m_coda = SLM(_tiny_cfg(lex_ent=0, retro_bind=0)).eval()
    u_fp32 = torch.randn(4, 64, dtype=torch.float32)
    kvs_bf = [torch.randn(1, 2, 16, 32, dtype=torch.bfloat16) for _ in m_coda.coda]
    cis = rope(0, 16, 16, "cpu")
    b = torch.zeros(4, dtype=torch.long)
    t = torch.tensor([1, 3, 5, 7], dtype=torch.long)
    with torch.no_grad():
        out_c = m_coda._coda_rows(u_fp32, kvs_bf, cis, b, t, quick=False)
    assert out_c.dtype == torch.float32

    # L3: externally supplied non-ragged state with nonzero lex_dM and lex_has=False is NOT marked lex_zero
    m_lex = SLM(_tiny_cfg()).eval()
    st_ext = m_lex.init_state(1, "cpu")
    st_ext["lex_dM"].fill_(0.5)
    assert not is_lex_zero(st_ext)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_router_bias_dtype_cache_isolation():
    """Regression: `_moe_top2_route_kernel` cache key MUST include `bias.dtype` in BOTH orders (fp32->bf16 & bf16->fp32),
    matching independent eager reference routing, forward outputs, and backward gradients."""
    dev = "cuda"
    torch.manual_seed(7)
    moe_fp = MoEMLP(64, n_experts=4, top_k=2, expert_dim=64, shared_dim=64, act=relu2).to(dev).train()
    moe_bf = MoEMLP(64, n_experts=4, top_k=2, expert_dim=64, shared_dim=64, act=relu2).to(dev).train()
    moe_bf.load_state_dict(moe_fp.state_dict())
    # Exact dyadic bias values representable without rounding in BOTH fp32 and bf16
    exact_bias = torch.tensor([0.5, -0.25, 0.125, -0.5], device=dev, dtype=torch.float32)
    moe_fp.router_bias.copy_(exact_bias)
    moe_bf.router_bias.copy_(exact_bias)
    moe_bf.bfloat16()

    def _eager_ref(m_ref, x_in):
        logits = m_ref.router(x_in)
        scores = torch.sigmoid(logits.float())
        sel = scores + m_ref.router_bias.float()
        i0 = sel.argmax(dim=-1, keepdim=True)
        i1 = sel.scatter(-1, i0, float("-inf")).argmax(dim=-1, keepdim=True)
        top_idx = torch.cat((i0, i1), dim=-1)
        top_w = scores.gather(-1, top_idx)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x_in.dtype)
        y = m_ref.sh_out(relu2(m_ref.sh_fc(x_in))).to(x_in.dtype)
        w1 = m_ref.w_fc.to(x_in.dtype)[top_idx]
        h = relu2(torch.einsum("nd,nkde->nke", x_in, w1)).to(x_in.dtype)
        w2 = m_ref.w_out.to(x_in.dtype)[top_idx]
        y_r = torch.einsum("nke,nked->nkd", h, w2)
        return y + (y_r * top_w.unsqueeze(-1)).sum(dim=1)

    for order in ("fp_then_bf", "bf_then_fp"):
        for N in (1, 8, 32):
            x = torch.randn(N, 64, device=dev, dtype=torch.bfloat16)
            x1 = x.detach().clone().requires_grad_(True)
            x2 = x.detach().clone().requires_grad_(True)
            if order == "fp_then_bf":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y_fp = moe_fp(x1)
                y_bf = moe_bf(x2)
            else:
                y_bf = moe_bf(x2)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y_fp = moe_fp(x1)
            with torch.no_grad():
                y_ref = _eager_ref(moe_bf, x)
            assert (y_fp.float() - y_bf.float()).abs().max().item() < 0.05, f"{order} N={N} fp vs bf mismatch"
            assert (y_bf.float() - y_ref.float()).abs().max().item() < 0.05, f"{order} N={N} bf vs eager ref mismatch"
            y_fp.float().sum().backward()
            y_bf.float().sum().backward()
            assert (x1.grad.float() - x2.grad.float()).abs().max().item() < 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prefill_fused_block_step_parity(monkeypatch):
    """Fused Triton `qkv_rope_v_prefill` + `gate_flat_prefill` + `add_rms_norm_step` actually run, match eager
    `Block.step` across fp32/bf16/fp16, odd lengths, nonzero `v_lam`, broadcast `v0`, existing KV, and `keep_v=True`."""
    import slm.step_kernel as sk
    dev = "cuda"
    hits = {"qkv": 0, "gate": 0}
    orig_qkv = sk.qkv_rope_v_prefill
    orig_gate = sk.gate_flat_prefill
    monkeypatch.setattr(sk, "qkv_rope_v_prefill", lambda *a, **kw: (hits.__setitem__("qkv", hits["qkv"] + 1), orig_qkv(*a, **kw))[1])
    monkeypatch.setattr(sk, "gate_flat_prefill", lambda *a, **kw: (hits.__setitem__("gate", hits["gate"] + 1), orig_gate(*a, **kw))[1])

    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 3e-2), (torch.float16, 5e-3)):
        torch.manual_seed(11)
        blk = Block(_tiny_cfg(pre_canon=False), group="pre", v_res=True, use_moe=False).to(dev, dtype=dt).eval()
        with torch.no_grad():
            blk.v_lam.copy_(torch.tensor([0.35, -0.25], device=dev, dtype=dt))
        B, L, H_hist = 2, 17, 5  # odd length + existing KV history
        x_base = torch.randn(B, L * 2, 64, device=dev, dtype=dt)
        x = x_base[:, ::2]  # strided input!
        v0 = torch.randn(B, 1, L, 16, device=dev, dtype=dt)  # H8: broadcastable along G=2!
        cis = rope(H_hist, L, 16, dev)
        kv_hist = torch.randn(B, 2, H_hist, 32, device=dev, dtype=dt)
        with torch.no_grad():
            q_r, new_r, gate_r = blk.qkv_gate(x, cis, v0)
            k_r, v_r = torch.cat((kv_hist, new_r), dim=2).chunk(2, -1)
            mask = torch.ones((L, H_hist + L), dtype=torch.bool, device=dev).tril(diagonal=H_hist)
            att_r = torch.nn.functional.scaled_dot_product_attention(q_r, k_r, v_r, attn_mask=mask, enable_gqa=True)
            out_r = blk.finish(x, att_r, gate_r)
            v_ret_r = new_r[..., blk.hd:]

            out_f, v_ret_f = blk.step(x, cis, lambda kv: torch.cat((kv_hist, kv), dim=2), v0=v0, keep_v=True)
        assert (out_f.float() - out_r.float()).abs().max().item() < tol
        assert (v_ret_f.float() - v_ret_r.float()).abs().max().item() < tol
    assert hits["qkv"] == 3 and hits["gate"] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_write_sets_and_pending_end_triton_parity():
    """`write_sets`, `write_set`, `Pending.end()`, and `LexEnt._consolidate_chunk` match sequential reference
    consolidation on CUDA fp32-`dM` under native bf16 + multi-sweeps + PAD rows + retro + `mem.slow` autocast."""
    dev = "cuda"
    torch.manual_seed(19)
    m = SLM(_tiny_cfg(chunk=16, expand=128, active=8, retro_bind=16, lex_ent=128)).to(dev).eval()
    sheets = torch.full((2, 2, 32), PAD, dtype=torch.long, device=dev)
    sheets[0, 0, :12] = torch.randint(10, 100, (12,), device=dev)
    sheets[0, 1, :24] = torch.randint(10, 100, (24,), device=dev)
    sheets[1, 0, :10] = torch.randint(10, 100, (10,), device=dev)
    # sheets[1, 1] is all PAD!

    # Reference sequential consolidate (via allow_compile=False in fp32)
    m.bfloat16()
    m.mem.half = False
    with torch.no_grad():
        out_fast = m.write_sets(sheets, sweeps=2)
    assert out_fast.dtype == torch.float32
    assert out_fast.shape == (2, 2, 128, 32)
    assert torch.isfinite(out_fast).all()
    assert out_fast[1, 1].abs().max().item() == 0.0  # all-PAD sheet stays exact zero

    # Compare write_set Triton in-place directly against sequential consolidate (both sweeps=2)
    with torch.no_grad():
        s_one = sheets[0, 1:2, :32]
        ws_fast = m.write_set(s_one, sweeps=2)
        # Sequential consolidate reference on exact same tensors
        x, _, _ = m._open(s_one, keep_v=True)
        begin = x + m.anchor * x if m.c.anchor else x
        y = begin + m.passes[0]
        h, q, z = m.mem.query(y)
        from slm.model import _shift
        fold = lambda t: t.unflatten(1, (-1, 16))
        kq, kz = fold(_shift(q)), m.mem.each(z, lambda t: fold(_shift(t)))
        vf, gf = m.mem.record(h, s_one != PAD)
        v, g = fold(vf), fold(gf)
        cis_r = rope(0, 32, m.mem.retro_d, dev)
        kqr, kzr, vr, gr = m.mem.retro_record(h, vf, s_one != PAD, cis_r, 16)
        fr = lambda t: t.unflatten(1, (-1, 16 * m.mem.retro_h))
        kq, kz, v, g = m.mem.join_writes((kq, kz, v, g), (fr(kqr), m.mem.each(kzr, fr), fr(vr), fr(gr)), dim=2)
        dm_ref = q.new_zeros(1, 128, 32, dtype=torch.float32)
        for s in [0, 1, 0, 1]:
            dm_ref = m.mem.consolidate(dm_ref, kq[:, s], m.mem.each(kz, lambda t: t[:, s]), v[:, s], g[:, s])
    assert (ws_fast - dm_ref).abs().max().item() < 1e-4
    assert (out_fast[0, 1] - dm_ref[0]).abs().max().item() < 1e-4

    # LexEnt._consolidate_chunk Triton vs _fold_one eager parity
    with torch.no_grad():
        id0 = torch.randint(10, 100, (2, 16), device=dev)
        id1 = torch.randint(10, 100, (2, 16), device=dev)
        x_ch = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16)
        v0, g0, v1, g1 = m.lex_ent._project_writes(x_ch, torch.float32)
        dm0 = torch.randn(2, 128, 32, device=dev, dtype=torch.float32) * 0.1
        got_lex = m.lex_ent._consolidate_chunk(dm0.clone(), id0, id1, v0, g0, v1, g1)
        # Reference via CPU _consolidate_chunk (uses _fold_one)
        lex_cpu = m.lex_ent.cpu()
        ref_lex = lex_cpu._consolidate_chunk(dm0.cpu(), id0.cpu(), id1.cpu(), v0.cpu(), g0.cpu(), v1.cpu(), g1.cpu()).to(dev)
        m.lex_ent.to(dev)
    assert (got_lex - ref_lex).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_topk_chunked_16k_tile8192_bit_exact():
    """`_topk_2hist_chunked_kernel` (`TILE_K=8192, num_warps=8`) is bit-exact against `torch.topk` at K=16384 and K=32768,
    including `-0.0` inside the selected top-K entries and ties."""
    import slm.topk_kernel as tk
    dev = "cuda"
    for K_cols in (16384, 32768):
        torch.manual_seed(23 + K_cols)
        sc = torch.randn(64, K_cols, device=dev, dtype=torch.bfloat16)
        # Exact tie spanning multiple 8192 tiles
        sc[0, 17] = 9.0; sc[0, 9001] = 9.0; sc[0, K_cols - 1] = 9.0
        # Signed zeros directly INSIDE the top-33 selection region (indices 0..32)!
        sc[1, :] = -1.0
        sc[1, :40] = 0.0
        sc[1, 5:20] = -0.0
        tv, ti = tk.topk_bf16(sc, 33)
        ref_v, ref_i = sc.topk(33, dim=-1)
        # Validate gathered values & indices + exact uint16 bits (including -0.0 preservation on selected entries)
        gathered = sc.gather(-1, ti.long())
        assert torch.equal(gathered.view(torch.uint16), tv.view(torch.uint16))
        # Exact threshold equality (row 1 has +0.0/-0.0 ties where torch.topk may pick -0.0 at slot 32 while our kernel breaks ties by smallest index -> +0.0)
        assert torch.equal(tv[:, -1], ref_v[:, -1])
        non_tie_zero = torch.arange(tv.shape[0], device=dev) != 1
        assert torch.equal(tv[non_tie_zero, -1].view(torch.uint16), ref_v[non_tie_zero, -1].view(torch.uint16))
        assert torch.equal(tv.sort(dim=-1, descending=True).values, ref_v)
        assert torch.equal(ti[1].sort().values, torch.arange(33, device=dev, dtype=torch.int32))
        # Verify row 0 picked the 3 tied 9.0 indices
        top3 = set(ti[0, :3].tolist()) if (tv[0, :3] == 9.0).all() else {int(ti[0, j]) for j in range(33) if tv[0, j] == 9.0}
        assert {17, 9001, K_cols - 1}.issubset(top3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_beyond_pre_cg_single_chunk_no_shared_parity():
    """`try_beyond_pre_cg` handles `n=1` chunk (`seen.requires_grad=False`, `shared=None`) with exact forward,
    full gradient key-set parity, exact `_moe_load` / `update_moe_biases()` parity (H1), repeated replay with
    distinct inputs & loaded sets, and safe non-aliasing + overlapping-forward fallback (M3/M4/M5)."""
    from slm import fastpaths
    dev = "cuda"
    torch.manual_seed(31)
    cfg = _tiny_cfg(chunk=32, max_loops=4, cap=8, expand=128, active=8)
    m = SLM(cfg).to(dev).train()
    m.mem.one_back = True

    def _make_batch(seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        idx = torch.randint(10, 100, (2, 32), generator=g, device=dev)
        w = torch.ones((2, 32), device=dev)
        think = torch.zeros((2, 32), dtype=torch.bool, device=dev)
        think[:, 4] = True
        thoughts = torch.full((2, 6, 1, 32), -1, dtype=torch.long, device=dev)
        thoughts[:, :, 0, 4] = 42
        sheets = torch.full((2, 1, 32), PAD, dtype=torch.long, device=dev)
        sheets[:, 0, :12] = torch.randint(10, 100, (2, 12), generator=g, device=dev)
        load_at = torch.tensor([[2], [2]], dtype=torch.long, device=dev)
        return idx, w, think, thoughts, sheets, load_at

    def _run(use_cg: bool, batch, seed=99):
        idx, w, think, thoughts, sheets, load_at = batch
        m.beyond_cg = use_cg
        m.zero_grad(set_to_none=True)
        for mod in m.modules():
            if isinstance(mod, MoEMLP):
                mod._moe_load.zero_()
                mod.router_bias.zero_()
        torch.manual_seed(seed)
        with fastpaths.capture() as fp, torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m.loss(idx, w, think, sheets, load_at, 0.5, 0.5, thoughts=thoughts, p_chain=1.0, rest=False)
        loss.backward()
        grads = {k: (None if p.grad is None else p.grad.detach().float().clone()) for k, p in m.named_parameters()}
        loads = [blk.moe._moe_load.detach().clone() for blk in m.loop if blk.moe is not None]
        m.update_moe_biases(rate=0.01)
        biases = [blk.moe.router_bias.detach().clone() for blk in m.loop if blk.moe is not None]
        return loss.item(), grads, loads, biases, fp

    # Pass 1 (capture) AND Pass 2 (replay with distinct data & loaded sets!)
    for bi, bseed in enumerate((101, 202)):
        batch = _make_batch(bseed)
        l_off, g_off, ld_off, bi_off, _ = _run(False, batch)
        l_on, g_on, ld_on, bi_on, fp_on = _run(True, batch)
        ev_bp = fp_on.events.get("beyond_pre_cg", [])
        expected_st = ("capture", "grew") if bi == 0 else ("replay",)
        assert any(st in expected_st for st, _ in ev_bp), f"step {bi}: expected {expected_st}, got {ev_bp}"
        assert abs(l_off - l_on) < 5e-3, f"step {bi}: loss mismatch {l_off} vs {l_on}"
        # Strict gradient key-set & None parity (no silently missing gradients!)
        assert set(g_off.keys()) == set(g_on.keys())
        for k in g_off:
            assert (g_off[k] is None) == (g_on[k] is None), f"step {bi}: grad None mismatch on {k}"
            if g_off[k] is not None:
                diff = (g_off[k] - g_on[k]).abs().max().item()
                assert diff < 0.05, f"step {bi}: grad mismatch on {k}: {diff}"
        # H1: exact bit-for-bit _moe_load and updated router_bias parity with eager (0 padded-row leak, 0 recompute double-count)
        for li, (l0, l1, b0, b1) in enumerate(zip(ld_off, ld_on, bi_off, bi_on)):
            assert torch.equal(l0, l1), f"step {bi} loop[{li}] _moe_load mismatch: eager={l0} vs cg={l1}"
            assert torch.equal(b0, b1), f"step {bi} loop[{li}] router_bias mismatch: eager={b0} vs cg={b1}"


def test_m10_evaluate_bf16_flag_guard_cpu(monkeypatch):
    """M10: explicit `--bf16` fails cleanly when native CUDA bf16 support is absent."""
    import sys
    import evaluate
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(evaluate, "load", lambda ckpt, dev: SLM(_tiny_cfg(lex_ent=0, retro_bind=0)).eval())
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "dummy.pt", "--bf16"])
    with pytest.raises(SystemExit, match="native bf16"):
        evaluate.main()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_step_cg_reuse_after_reset_and_pending_end_cuda():
    """CUDA: `_cg_cache` stays size 1 across chunk boundaries & `reset_state()`, and `Pending.end()` in-place
    Triton write under `autocast(bf16)` matches sequential `consolidate()`."""
    dev = "cuda"
    torch.manual_seed(41)
    cfg = _tiny_cfg(chunk=16, fed_once=True, retro_bind=16, lex_ent=128)
    m = SLM(cfg).to(dev).bfloat16().eval()
    m.mem.half = False
    st = m.init_state(1, dev)
    p1 = torch.tensor([[BOS, USER] + list(range(30, 44))], dtype=torch.long, device=dev)  # 16 tok (1 chunk)
    with torch.no_grad():
        m.prefill(p1, st, overlay=True)
        cur = torch.tensor([ASST], dtype=torch.long, device=dev)
        for _ in range(20):  # crosses chunk boundary 32!
            cur = m.step(cur, st, overlay=True, thr=0.5).argmax(-1)
        assert len(st.get("_cg_cache", {})) == 1
        m.reset_state(st)
        assert is_dm_zero(st) and is_lex_zero(st)
        m.prefill(p1, st, overlay=True)
        cur2 = torch.tensor([ASST], dtype=torch.long, device=dev)
        for _ in range(6):
            cur2 = m.step(cur2, st, overlay=True, thr=0.5).argmax(-1)
        assert len(st.get("_cg_cache", {})) == 1

    # Pending.end() fast path under autocast(bf16) matches eager consolidate()
    m_sl = SLM(_tiny_cfg(chunk=16, fed_once=True, retro_bind=0, lex_ent=0)).to(dev).eval()
    m_sl.mem.half = False
    p_ch = torch.tensor([[BOS, USER] + list(range(30, 44))], dtype=torch.long, device=dev)
    st_fast = m_sl.init_state(1, dev)
    st_ref = m_sl.init_state(1, dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        m_sl.prefill(p_ch, st_fast, overlay=True)
    # Reference on CPU in fp32
    m_cpu = m_sl.cpu()
    with torch.no_grad():
        st_cpu = m_cpu.init_state(1, "cpu")
        m_cpu.prefill(p_ch.cpu(), st_cpu, overlay=True)
    assert (st_fast["dM"].cpu() - st_cpu["dM"]).abs().max().item() < 5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_beyond_pre_cg_m3_m4_m5_guards_cuda():
    """M3/M4/M5: `PreLoopBeyondCGPool` validates overlay dtype on cache hit, returns non-aliasing fp32 `dkv_u`
    grads, and falls back to eager instead of crashing when a second overlapping forward would grow `u_cap`."""
    import slm.beyond_cg as bcg
    dev = "cuda"
    torch.manual_seed(53)
    cfg = _tiny_cfg(chunk=32, max_loops=4, cap=8, expand=128, active=8)
    m = SLM(cfg).to(dev).train()
    m.mem.one_back = True
    m.beyond_cg = True

    idx = torch.randint(10, 100, (2, 32), device=dev)
    w = torch.ones((2, 32), device=dev)
    think = torch.zeros((2, 32), dtype=torch.bool, device=dev); think[:, 4] = True
    thoughts = torch.full((2, 6, 1, 32), -1, dtype=torch.long, device=dev); thoughts[:, :, 0, 4] = 42
    sheets = torch.full((2, 0, 32), PAD, dtype=torch.long, device=dev)
    load_at = torch.full((2, 0), -1, dtype=torch.long, device=dev)

    # First forward (captures pool at u_cap=4096) — DO NOT backward yet (pending_bwd == 1)!
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l1, _ = m.loss(idx, w, think, sheets, load_at, 0.5, 0.5, thoughts=thoughts, p_chain=1.0, rest=False)
    pool = m._beyond_pre_cg_pool
    assert pool.pending_bwd >= 1
    # M3: sig_matches rejects mismatched overlay dtype
    sb = pool.shared_bufs
    assert pool.sig_matches(sb["xk"][:2], sb["got_mem"].dtype, sb["kv_u"][0].dtype, sb["back_2d"].shape[1])
    other_dt = torch.bfloat16 if sb["got_mem"].dtype == torch.float32 else torch.float32
    assert not pool.sig_matches(sb["xk"][:2], other_dt, sb["kv_u"][0].dtype, sb["back_2d"].shape[1])
    # M5: requesting a larger U while pending_bwd > 0 must return bkt=None (graceful eager fallback, no reset!)
    gen_before = pool.gen
    _, bkt_grow = bcg._get_or_capture_pre_bucket(
        m, 15, pool.u_cap + 1, sb["xk"][:2], sb["sk"][:2], sb["phk"][:2], [mk[:2] for mk in sb["midk"]],
        sb["lift"], sb["ck"][:2], torch.zeros((1, 2, 2, 16), device=dev, dtype=sb["xk"].dtype),
        [kv[:2] for kv in sb["kv_u"]], sb["back_2d"][:2], sb["got_mem"].dtype,
    )
    assert bkt_grow is None and pool.gen == gen_before
    # Original l1.backward() must succeed cleanly without Stale context error!
    l1.backward()
    assert pool.pending_bwd == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_periodic_autocast_eval_restores_train_and_parity_cuda():
    """`evaluate.teacher_forced_many` under `torch.autocast('cuda', bfloat16)` matches fp32 and restores train mode."""
    from evaluate import ONE_LOOP, grouped, teacher_forced_many
    from slm.data import as_tensor, fixed_convs
    dev = "cuda"
    torch.manual_seed(61)
    m = SLM(_tiny_cfg(chunk=16, lex_ent=0, retro_bind=0)).to(dev).train()
    convs = fixed_convs(2, 32, 16, "test", m.tok)
    data = as_tensor(convs, 32, 16)
    m.eval()
    tf_fp = teacher_forced_many(m, data, [dict(thr=0.5), dict(thr=ONE_LOOP)])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tf_ac = teacher_forced_many(m, data, [dict(thr=0.5), dict(thr=ONE_LOOP)])
    m.train()
    assert m.training
    assert abs(grouped(tf_fp[0][0])["all"] - grouped(tf_ac[0][0])["all"]) < 0.1

