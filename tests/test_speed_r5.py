"""Parity and regression tests for speed-r5 optimizations (H1-H8)."""
import copy
import math
import pytest
import torch
import torch.nn.functional as F

from slm.layers import Block, block_mask_2chunk, rope, varlen_mask_2chunk
from slm.memory import compact_sets
from slm.model import Config, SLM
from slm.tok import ASST, BOS, END, EOT, PAD, RES, THINK, USER, WRITE
import evaluate as ev


def _tiny_cfg(**over):
    base = dict(
        d=128, n_head=4, kv_heads=2, n_pre=2, n_loop=2, coda=2,
        coda_n_head=4, coda_kv_heads=2, mlp=256, loop_mlp=256, coda_mlp=256,
        chunk=32, max_loops=3, cap=4, dk=32, dv=32, expand=256, active=8,
        mem_read_heads=2, retro_bind=32, retro_heads=2, lex_ent=128,
        feed=True, point=32, point_mid=True, point_span=True, point_vis=True,
        anchor=True, lanes=4, lane_k=2, pass_attn=32, pass_attn_heads=2, loopback=True,
        halt_delta=True, step_gate=32, attn_gate=True, v_res=True, loop_mid_kv=True,
        pre_canon=True, block_attn_res=True, fed_once=True,
        moe_experts=4, moe_top_k=2, moe_dim=128, moe_shared=128, moe_loop=True,
        loop_split_gates=32,
    )
    base.update(over)
    return Config(**base)


# ---------------------------------------------------------------------------
# H1: Dynamo recompilation storm fixes (rope view isolation, fed 1D split)
# ---------------------------------------------------------------------------
def test_h1_rope_returns_fresh_views():
    """Calling rope() twice returns distinct wrapper tensors with identical values so Dynamo dim markings never taint cache."""
    r1 = rope(0, 64, 32, torch.device("cpu"))
    r2 = rope(0, 64, 32, torch.device("cpu"))
    assert r1 is not r2
    assert torch.equal(r1, r2)
    r3 = rope(16, 32, 32, torch.device("cpu"), grown=True)
    r4 = rope(16, 32, 32, torch.device("cpu"), grown=True)
    assert r3 is not r4
    assert torch.equal(r3, r4)


def test_h1_fed_1d_tuple_len1_stride_and_parity():
    """fed_rows with len==1 per pass produces 1D contiguous (stride=1) tensors and matches 2D fed[r] output."""
    torch.manual_seed(0)
    cfg = _tiny_cfg(moe_experts=0, lex_ent=0, retro_bind=0)
    m = SLM(cfg).eval()
    B, T = 2, 64
    idx = torch.randint(10, 120, (B, T))
    w = torch.ones((B, T))
    think = torch.ones((B, T), dtype=torch.bool)
    thoughts = torch.full((B, 2, cfg.slots, T), -1, dtype=torch.long)
    thoughts[0, 0, 0, 10] = 20
    points = torch.full((B, 2, 2, T), -1, dtype=torch.long)
    points[0, 0, :, 10] = torch.tensor([5, 7])
    fed_rows = torch.tensor([[0, 0, 10]], dtype=torch.long)

    # Verify tuple split yields stride==(1,) for len==1
    order = fed_rows[torch.argsort(fed_rows[:, 1], stable=True)]
    counts = torch.bincount(order[:, 1], minlength=1).tolist()
    fb = order[:, 0].clone(memory_format=torch.contiguous_format).split(counts)
    ft = order[:, 2].clone(memory_format=torch.contiguous_format).split(counts)
    assert fb[0].shape == (1,) and fb[0].stride() == (1,)
    assert ft[0].shape == (1,) and ft[0].stride() == (1,)

    # Loss parity with fed_rows provided vs None
    m.train()
    torch.manual_seed(123)
    l1, _ = m.loss(idx, w, think, thoughts=thoughts, points=points, fed_rows=fed_rows)
    torch.manual_seed(123)
    l2, _ = m.loss(idx, w, think, thoughts=thoughts, points=points, fed_rows=None)
    assert torch.isfinite(l1) and torch.isfinite(l2)
    assert (l1 - l2).abs().item() < 1e-4


# ---------------------------------------------------------------------------
# H2: varlen_mask_2chunk parity (forward + backward)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("B,T,C", [(1, 128, 64), (2, 128, 64), (2, 256, 64), (1, 256, 64), (4, 512, 128)])
def test_h2_varlen_mask_2chunk_fwd_bwd_parity(B, T, C):
    dev = torch.device("cuda")
    torch.manual_seed(42)
    cfg = _tiny_cfg(chunk=C, moe_experts=0, pre_canon=False)
    blk = Block(cfg).to(dev, torch.bfloat16)
    cis = rope(0, T, 32, dev)
    x_ref = torch.randn(B, T, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_vl = x_ref.detach().clone().requires_grad_(True)

    # Reference: eager 2-chunk SDPA (bm=None)
    y_ref = blk(x_ref, cis, C, bm=None)
    g_out = torch.randn_like(y_ref)
    y_ref.backward(g_out)
    gx_ref = x_ref.grad.detach().clone()
    gw_ref = [p.grad.detach().clone() for p in blk.parameters() if p.grad is not None]
    blk.zero_grad(set_to_none=True)

    # Candidate: varlen_mask_2chunk
    bm_vl = varlen_mask_2chunk(B, T, C, dev)
    if T <= 2 * C:
        assert bm_vl is None
    else:
        assert isinstance(bm_vl, tuple) and len(bm_vl) == 7 and bm_vl[3] is None
    y_vl = blk(x_vl, cis, C, bm=bm_vl)
    y_vl.backward(g_out)
    gx_vl = x_vl.grad.detach().clone()
    gw_vl = [p.grad.detach().clone() for p in blk.parameters() if p.grad is not None]

    assert (y_ref.float() - y_vl.float()).abs().max().item() < 2e-2
    assert (gx_ref.float() - gx_vl.float()).abs().max().item() < 3e-2
    for gr, gv in zip(gw_ref, gw_vl):
        assert (gr.float() - gv.float()).abs().max().item() < 5e-2


# ---------------------------------------------------------------------------
# H3: TopK K=16384 single-load bit-exact parity
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_h3_topk_16384_single_load_bit_exact():
    from slm.topk_kernel import topk_bf16, top_tiled_bf16
    dev = torch.device("cuda")
    torch.manual_seed(7)
    N, D, K, k = 128, 64, 16384, 33
    q = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    R = torch.randn(K, D, device=dev, dtype=torch.bfloat16)
    sc = (q @ R.T).contiguous()
    v_ref, i_ref = sc.topk(k, dim=-1)
    v_tk, i_tk = topk_bf16(sc, k)
    v_tt, i_tt = top_tiled_bf16(q, R, k, block=64)
    # Exact multiset of top-k values and exact k-th threshold at [:, -1]
    assert torch.equal(v_tk[:, -1], v_ref[:, -1])
    assert torch.equal(v_tt[:, -1], v_ref[:, -1])
    assert torch.equal(v_tk.sort(dim=-1).values, v_ref.sort(dim=-1).values)
    assert torch.equal(v_tt.sort(dim=-1).values, v_ref.sort(dim=-1).values)
    assert torch.equal(v_tk, v_tt) and torch.equal(i_tk, i_tt)


# ---------------------------------------------------------------------------
# H5: evaluate.teacher_forced_many compact_sets + CPU masks exact parity
# ---------------------------------------------------------------------------
def test_h5_teacher_forced_many_compact_sets_parity():
    torch.manual_seed(11)
    cfg = _tiny_cfg(moe_experts=0, retro_bind=0, lex_ent=0)
    m = SLM(cfg).eval()
    B, T, S, Ls = 4, 64, 2, 32
    conv = torch.zeros((B, 4, T), dtype=torch.int32)
    conv[:, 0] = torch.randint(10, 120, (B, T), dtype=torch.int32)
    conv[0, 0, 10:15] = torch.tensor([THINK, 42, 43, END, 44], dtype=torch.int32)
    conv[:, 1, 8:] = 1
    conv[:, 2] = 1
    conv[:, 3] = 1
    sheets = torch.randint(10, 120, (B, S, Ls), dtype=torch.int32)
    load_at = torch.full((B, S), -1, dtype=torch.int32)
    load_at[0, 0] = 0
    load_at[1, 0] = 4
    load_at[1, 1] = 16
    load_at[2, 1] = 32
    # row 3 loads no sheets
    data = (conv, sheets, load_at)

    cols = [
        dict(overlay=True, thr=0.5, chains=False, after_think=False),
        dict(overlay=False, thr=0.5, chains=False, after_think=False),
        dict(overlay=True, thr=0.0, chains=False, after_think=True),
    ]
    for sw in (1, 2):
        got = ev.teacher_forced_many(m, data, cols, sweeps=sw)
        # Reference using dense write_sets directly via spoken()
        sets_dense = m.write_sets(sheets.long(), sweeps=sw)
        at_ref, blocks_ref, info_ref = ev.spoken(m, conv[:, 0].long(), conv[:, 1].long(), overlay=True, thr=0.5, sets=sets_dense, load_at=load_at.long())
        got_ids_ref = torch.cat([b.argmax(-1) for b in blocks_ref])
        # Compare compact_sets forward logits directly
        from slm.data import chunks_used, loads as data_loads
        used = chunks_used(sheets, cfg.chunk)
        ld = data_loads(load_at)
        sets_cmp = compact_sets(m, sheets.long(), load_at.long(), None, used, ld, sweeps=sw)
        at_cmp, blocks_cmp, info_cmp = ev.spoken(m, conv[:, 0].long(), conv[:, 1].long(), overlay=True, thr=0.5, sets=sets_cmp, load_at=load_at.long())
        got_ids_cmp = torch.cat([b.argmax(-1) for b in blocks_cmp])
        assert torch.equal(at_ref, at_cmp)
        assert torch.equal(got_ids_ref, got_ids_cmp)
        assert info_ref["passes"].item() == info_cmp["passes"].item()
        assert got[0][1] == pytest.approx(info_ref["passes"].item() / info_ref["tokens"].item())

    # Empty load_at (no sheets loaded at all)
    la_empty = torch.full((B, S), -1, dtype=torch.int32)
    res_empty = ev.teacher_forced_many(m, (conv, sheets, la_empty), cols[:2], sweeps=1)
    assert len(res_empty) == 2 and res_empty[0][0] == res_empty[1][0]


# ---------------------------------------------------------------------------
# H6: Prefill B=1 full-chunk CUDA Graph parity (incl. reset_state)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_h6_prefill_chunk_cg_parity_and_reset():
    dev = torch.device("cuda")
    torch.manual_seed(17)
    cfg = _tiny_cfg(chunk=64, d=128, n_head=4, kv_heads=2, coda_n_head=4, coda_kv_heads=2, expand=1024, active=16, lex_ent=128)
    m = SLM(cfg).to(dev).bfloat16().eval()
    m.mem.half = False

    L = 4 * cfg.chunk  # 4 chunks: 0,1 eager; 2,3 CG
    seq1 = [BOS, USER] + torch.randint(10, 120, (L - 2,)).tolist()
    seq2 = [BOS, USER] + torch.randint(10, 120, (L - 2,)).tolist()
    t1 = torch.tensor([seq1], dtype=torch.long, device=dev)
    t2 = torch.tensor([seq2], dtype=torch.long, device=dev)
    asst_t = torch.tensor([ASST], dtype=torch.long, device=dev)

    with torch.no_grad():
        # Reference eager
        m._prefill_cg_enabled = False
        st_ref = m.init_state(1, dev)
        n_ref = m.prefill(t1, st_ref, overlay=True)
        log_ref = m.step(asst_t, st_ref, overlay=True, thr=0.5)

        # CG enabled
        m._prefill_cg_enabled = True
        st_cg = m.init_state(1, dev)
        n_cg = m.prefill(t1, st_cg, overlay=True)
        log_cg = m.step(asst_t, st_cg, overlay=True, thr=0.5)

        assert n_ref == n_cg == L
        assert len(st_cg.get("_pf_cg_cache", {})) >= 1
        assert st_ref["tokens"].item() == st_cg["tokens"].item()
        assert st_ref["passes"].item() == st_cg["passes"].item()
        assert (st_ref["dM"] - st_cg["dM"]).abs().max().item() < 1e-4
        assert (st_ref["lex_dM"] - st_cg["lex_dM"]).abs().max().item() < 1e-4
        assert (log_ref.float() - log_cg.float()).abs().max().item() < 2e-2

        # Reset & second prefill (verifies preserved _pf_cg_cache + lex_pend_tuple sync!)
        m._prefill_cg_enabled = False
        m.reset_state(st_ref)
        m.prefill(t2, st_ref, overlay=True)
        log_ref2 = m.step(asst_t, st_ref, overlay=True, thr=0.5)

        m._prefill_cg_enabled = True
        m.reset_state(st_cg)
        m.prefill(t2, st_cg, overlay=True)
        log_cg2 = m.step(asst_t, st_cg, overlay=True, thr=0.5)

        assert (st_ref["dM"] - st_cg["dM"]).abs().max().item() < 1e-4
        assert (st_ref["lex_dM"] - st_cg["lex_dM"]).abs().max().item() < 1e-4
        assert (log_ref2.float() - log_cg2.float()).abs().max().item() < 2e-2


# ---------------------------------------------------------------------------
# H7: thr=0.5 early-event speculative p0 + overlapped fin parity (incl. multi-pass fallback)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("B", [1, 4])
def test_h7_step_p0_overlap_parity_and_multipass_fallback(B):
    dev = torch.device("cuda")
    torch.manual_seed(23)
    cfg = _tiny_cfg(chunk=64, d=128, n_head=4, kv_heads=2, coda_n_head=4, coda_kv_heads=2, expand=1024, active=16, lex_ent=128)
    m = SLM(cfg).to(dev).bfloat16().eval()
    m.mem.half = False

    prompt = torch.tensor([[BOS, USER] + torch.randint(10, 120, (30,)).tolist()] * B, dtype=torch.long, device=dev)
    toks = [torch.full((B,), ASST, dtype=torch.long, device=dev)] + [torch.randint(10, 120, (B,), dtype=torch.long, device=dev) for _ in range(10)]

    # Test both 1-pass (thr=0.01 -> mostly halt) and forced multi-pass (thr=0.80 -> triggers n_go > 0 fallback!)
    for thr_val in (0.05, 0.5, 0.80):
        st_cg = m.init_state(B, dev)
        st_eag = m.init_state(B, dev)
        with torch.no_grad():
            m.prefill(prompt, st_cg, overlay=True)
            m.prefill(prompt, st_eag, overlay=True)
            for ti, t in enumerate(toks):
                l_cg = m.step(t, st_cg, overlay=True, thr=thr_val, head=True, reuse_logits=False)
                # Eager reference via tensor thr (bypasses use_p0_overlap / use_p0_fin)
                thr_vec = torch.full((B,), thr_val, device=dev)
                l_eag = m.step(t, st_eag, overlay=True, thr=thr_vec, head=True, reuse_logits=False)
                assert (l_cg.float() - l_eag.float()).abs().max().item() < 5e-2, f"B={B} thr={thr_val} step={ti}"
            assert st_cg["passes"].item() == st_eag["passes"].item()
            assert st_cg["tokens"].item() == st_eag["tokens"].item()


# ---------------------------------------------------------------------------
# H8: GQA2 decode_sdpa_gate_step & small MoE GEMM parity
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("K,H,G,S_kv,with_gate,with_row", [
    (1, 8, 4, 256, True, False),
    (8, 8, 4, 256, True, True),
    (32, 8, 4, 256, True, False),
    (32, 8, 4, 256, False, True),
    (128, 8, 4, 192, True, False),
    (16, 4, 4, 128, True, False),
])
def test_h8_decode_sdpa_gate_step_parity(K, H, G, S_kv, with_gate, with_row):
    from slm.step_kernel import decode_sdpa_gate_step
    dev = torch.device("cuda")
    torch.manual_seed(31)
    HD = 128
    B_buf = K + 4 if with_row else K
    q = torch.randn(K, H, 1, HD, device=dev, dtype=torch.bfloat16)
    kv = torch.randn(B_buf, G, 512, 2 * HD, device=dev, dtype=torch.bfloat16)
    row_idx = torch.randperm(B_buf, device=dev)[:K] if with_row else None
    n_bound = torch.randint(16, S_kv, (K,), device=dev) if with_row else (S_kv - 1)
    g_raw = torch.randn(K, 1, H, device=dev, dtype=torch.bfloat16) if with_gate else None
    g_bias = torch.randn(H, device=dev, dtype=torch.bfloat16) if with_gate else None

    out = decode_sdpa_gate_step(q, kv, n_bound, g_raw, g_bias, row_idx, 512)

    # PyTorch reference
    kv_sel = kv[row_idx] if with_row else kv
    k_all, v_all = kv_sel.chunk(2, dim=-1)
    refs = []
    for i in range(K):
        nl = int(n_bound[i].item()) + 1 if torch.is_tensor(n_bound) else (int(n_bound) + 1)
        qi = q[i:i + 1].float()
        ki = k_all[i:i + 1, :, :nl].float()
        vi = v_all[i:i + 1, :, :nl].float()
        ai = F.scaled_dot_product_attention(qi, ki, vi, enable_gqa=(H != G))
        if with_gate:
            gi = torch.sigmoid(g_raw[i, 0].float() + g_bias.float()).view(1, H, 1, 1)
            ai = ai * gi
        refs.append(ai.transpose(1, 2).reshape(1, 1, H * HD))
    ref = torch.cat(refs, dim=0)
    assert (out.float() - ref).abs().max().item() < 2e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("B", [1, 8, 32, 64, 128])
def test_h8_moe_small_fwd_parity(B):
    from slm.layers import MoEMLP
    dev = torch.device("cuda")
    torch.manual_seed(37)
    moe = MoEMLP(d=512, n_experts=8, top_k=2, expert_dim=384, shared_dim=512).to(dev, torch.bfloat16).eval()
    x = torch.randn(B, 1, 512, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        y_tri = moe(x)
        # CPU fp32 reference
        y_ref = moe.cpu().float()(x.cpu().float())
    assert (y_tri.cpu().float() - y_ref).abs().max().item() < 5e-2


# ---------------------------------------------------------------------------
# speed-r5b: coda_row_chunk=65536, imbalanced SPLIT_M MoE dW, HD=128 SDPA tiles
# ---------------------------------------------------------------------------
def test_r5b_coda_row_chunk_parity():
    """SLM._coda_rows with coda_row_chunk=65536 matches coda_row_chunk=64 on forward and backward gradients."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    torch.manual_seed(41)
    cfg = _tiny_cfg(moe_experts=0, lex_ent=0, retro_bind=0, chunk=32)
    m = SLM(cfg).to(dev, dt).train()
    B, T, K = 2, 64, 160
    cis = rope(0, T, cfg.d // cfg.n_head, dev)
    x = torch.randn(B, T, cfg.d, device=dev, dtype=dt)
    with torch.no_grad():
        _, kvs_base = m._coda_kv(x, cis)
    u_base = torch.randn(K, cfg.d, device=dev, dtype=dt)
    b = torch.randint(0, B, (K,), device=dev)
    t = torch.randint(0, T, (K,), device=dev)
    g_out = torch.randn(K, cfg.d, device=dev, dtype=dt)

    def _run(crc):
        m.zero_grad(set_to_none=True)
        m.coda_row_chunk = crc
        u = u_base.detach().clone().requires_grad_(True)
        kvs = [kv.detach().clone().requires_grad_(True) for kv in kvs_base]
        y = m._coda_rows(u, kvs, cis, b, t)
        y.backward(g_out)
        p_grads = [p.grad.detach().clone() for p in m.coda.parameters() if p.grad is not None]
        return y.detach(), u.grad.detach(), [kv.grad.detach() for kv in kvs], p_grads

    y1, gu1, gk1, gp1 = _run(65536)
    y2, gu2, gk2, gp2 = _run(64)
    tol = 2e-2 if dt == torch.bfloat16 else 1e-4
    assert (y1.float() - y2.float()).abs().max().item() < tol
    assert (gu1.float() - gu2.float()).abs().max().item() < tol
    for a, b_g in zip(gk1, gk2):
        assert (a.float() - b_g.float()).abs().max().item() < tol
    for a, b_g in zip(gp1, gp2):
        assert (a.float() - b_g.float()).abs().max().item() < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M_tok", [512, 4171, 7686, 16384])
@pytest.mark.parametrize("accum", [False, True])
def test_r5b_moe_dw_imbalanced_split_m_parity(M_tok, accum):
    """Imbalanced 4x hot-expert MoE dW with BLOCK_M-aligned SPLIT_M matches exact fp32 mm (incl. empty expert)."""
    from slm import moe_kernel as mk
    dev = torch.device("cuda")
    torch.manual_seed(43 + M_tok)
    E, K_fc, N_fc = 8, 512, 384
    M = M_tok * 2
    # 4.0x imbalance on expert 0, random in 1..6 for slot 1, expert 7 strictly empty!
    e0 = torch.zeros((M_tok,), device=dev, dtype=torch.int32)
    e1 = torch.randint(1, E - 1, (M_tok,), device=dev, dtype=torch.int32)
    top_idx = torch.stack([e0, e1], dim=1)
    top_w = torch.rand((M_tok, 2), device=dev, dtype=torch.bfloat16)
    _, offs, order, _ = mk._run_route_sort(top_idx.reshape(-1), E)

    # 1) dw_fc (GATHER_A=True): A=(M_tok, 512), B=(M, 384)
    x2 = (torch.randn((M_tok, K_fc), device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    dz = (torch.randn((M, N_fc), device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    init_fc = torch.randn((E, K_fc, N_fc), device=dev, dtype=torch.float32) if accum else None
    buf_fc = init_fc.clone() if accum else None
    got_fc = mk._launch_dw(x2, dz, offs, torch.float32, order=order, k_top=2, accum_out=buf_fc)

    ref_fc = init_fc.clone() if accum else torch.zeros((E, K_fc, N_fc), device=dev, dtype=torch.float32)
    offs_cpu = [0] + offs.cpu().tolist()
    for e in range(E):
        s, en = offs_cpu[e], offs_cpu[e + 1]
        if en > s:
            rows = (order[s:en] >> 1).long()
            ref_fc[e] += x2[rows].float().T @ dz[s:en].float()
    assert (got_fc[E - 1] - ref_fc[E - 1]).abs().max().item() == 0.0
    rel_fc = (got_fc - ref_fc).norm() / ref_fc.norm().clamp(min=1e-6)
    assert rel_fc.item() < 5e-3, f"dw_fc M={M} accum={accum} rel={rel_fc.item()}"
    assert (got_fc - ref_fc).abs().max().item() < 5e-2

    # 2) dw_out (GATHER_B_W=True): A=(M, 384), B=(M_tok, 512)
    h = (torch.randn((M, N_fc), device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    dy = (torch.randn((M_tok, K_fc), device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    init_out = torch.randn((E, N_fc, K_fc), device=dev, dtype=torch.float32) if accum else None
    buf_out = init_out.clone() if accum else None
    got_out = mk._launch_dw(h, dy, offs, torch.float32, order=order, k_top=2, accum_out=buf_out, top_w=top_w)

    ref_out = init_out.clone() if accum else torch.zeros((E, N_fc, K_fc), device=dev, dtype=torch.float32)
    w_flat = top_w.reshape(-1).float()
    for e in range(E):
        s, en = offs_cpu[e], offs_cpu[e + 1]
        if en > s:
            fp = order[s:en].long()
            rows = fp >> 1
            aw = (h[s:en].float() * w_flat[fp, None]).to(torch.bfloat16).float()
            ref_out[e] += aw.T @ dy[rows].float()
    assert (got_out[E - 1] - ref_out[E - 1]).abs().max().item() == 0.0
    rel_out = (got_out - ref_out).norm() / ref_out.norm().clamp(min=1e-6)
    assert rel_out.item() < 5e-3, f"dw_out M={M} accum={accum} rel={rel_out.item()}"
    assert (got_out - ref_out).abs().max().item() < 5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_r5b_sdpa_hd128_tiles_fwd_bwd_parity():
    """HD=128 C=1024 Blackwell tiles for thin_sdpa, thin_sdpa_frozen_shared, and coda_sdpa (K>=16384) match reference."""
    import triton
    from slm import thin_sdpa_kernel as tsk
    dev = torch.device("cuda")
    torch.manual_seed(47)
    C, H, G, HD = 1024, 8, 4, 128
    sm_scale = 1.0 / math.sqrt(HD)
    sm_scale_log2 = sm_scale * tsk._LOG2E

    # 1) thin_sdpa_packed (B=2, T=2048, K=1024): new (128,32) fwd + (32,32,s=1) dkv vs baseline (32,32) / (16,32,s=2)
    B, T, K = 2, 2048, 1024
    flat = torch.randperm(B * T, device=dev)[:K].sort().values
    b, t = flat // T, flat % T
    at, bounds = tsk.prepare_thin_sdpa_index(b, t, B, T, C)
    q = (torch.randn((K, H, HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    kv = (torch.randn((B, G, T, 2 * HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    go = torch.randn((K, H, HD), device=dev, dtype=torch.bfloat16) * 0.25
    out = tsk.thin_sdpa_packed(q, kv, C, at, bounds)
    out.backward(go)

    # Compare against PyTorch fp32 reference on chunked causal 2-chunk window
    q_ref = q.detach().float().requires_grad_(True)
    kv_ref = kv.detach().float().requires_grad_(True)
    k_all, v_all = kv_ref.chunk(2, dim=-1)
    k_rep = k_all.repeat_interleave(H // G, dim=1)
    v_rep = v_all.repeat_interleave(H // G, dim=1)
    outs = []
    n = T // C
    b_cpu, t_cpu = b.cpu().tolist(), t.cpu().tolist()
    for c_idx in range(B * n):
        cs, ce = int(bounds[c_idx].item()), int(bounds[c_idx + 1].item())
        if cs == ce:
            continue
        bi, ci = divmod(c_idx, n)
        ks = (ci - 1) * C if ci > 0 else 0
        ke = (ci + 1) * C
        qc = q_ref[cs:ce].transpose(0, 1).unsqueeze(0)  # (1, H, m, HD)
        kc = k_rep[bi:bi + 1, :, ks:ke]
        vc = v_rep[bi:bi + 1, :, ks:ke]
        t_q = t[cs:ce]
        k_pos = torch.arange(ks, ke, device=dev)
        mask = k_pos[None, :] <= t_q[:, None]
        oc = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=mask[None, None])
        outs.append(oc[0].transpose(0, 1))
    out_ref = torch.cat(outs, dim=0)
    out_ref.backward(go.float())
    assert (out.float() - out_ref).abs().max().item() < 2e-2
    assert (q.grad.float() - q_ref.grad).abs().max().item() < 3e-2
    assert (kv.grad.float() - kv_ref.grad).abs().max().item() < 3e-2

    # 2) thin_sdpa_frozen_shared (2 passes with slot_map, ACCUM=False then ACCUM=True)
    kv_base = (torch.randn((B, G, T, 2 * HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    kv_k1 = (torch.randn((K, G, 2 * HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    kv_k2 = (torch.randn((K, G, 2 * HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    q1 = (torch.randn((K, H, HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    q2 = (torch.randn((K, H, HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    sm_t = torch.full((B, T), -1, dtype=torch.int32, device=dev)
    sm_t[b, t] = torch.arange(K, dtype=torch.int32, device=dev)
    sh = tsk.thin_sdpa_shared(kv_base)
    o1 = tsk.thin_sdpa_frozen_shared(q1, kv_base, kv_k1, b, t, C, at, bounds, sh, slot_map=sm_t)
    o2 = tsk.thin_sdpa_frozen_shared(q2, kv_base, kv_k2, b, t, C, at, bounds, sh, slot_map=sm_t)
    go1 = torch.randn_like(o1) * 0.25
    go2 = torch.randn_like(o2) * 0.25
    (o1 * go1).sum().add((o2 * go2).sum()).backward()

    # Reference: eager scatter overlay + thin_sdpa_packed
    kv_b_ref = kv_base.detach().clone().requires_grad_(True)
    kv_k1_ref = kv_k1.detach().clone().requires_grad_(True)
    kv_k2_ref = kv_k2.detach().clone().requires_grad_(True)
    q1_ref = q1.detach().clone().requires_grad_(True)
    q2_ref = q2.detach().clone().requires_grad_(True)
    kv_f1 = kv_b_ref.transpose(1, 2).index_put((b, t), kv_k1_ref).transpose(1, 2)
    kv_f2 = kv_b_ref.transpose(1, 2).index_put((b, t), kv_k2_ref).transpose(1, 2)
    o1_r = tsk.thin_sdpa_packed(q1_ref, kv_f1, C, at, bounds)
    o2_r = tsk.thin_sdpa_packed(q2_ref, kv_f2, C, at, bounds)
    (o1_r * go1).sum().add((o2_r * go2).sum()).backward()
    assert (o1.float() - o1_r.float()).abs().max().item() < 1e-2
    assert (o2.float() - o2_r.float()).abs().max().item() < 1e-2
    assert (kv_k1.grad.float() - kv_k1_ref.grad.float()).abs().max().item() < 2e-2
    assert (kv_k2.grad.float() - kv_k2_ref.grad.float()).abs().max().item() < 2e-2
    assert (kv_base.grad.float() - kv_b_ref.grad.float()).abs().max().item() < 3e-2

    # 3) coda_sdpa_packed at K=18000 (>=16384 exercises CFWD (128,64,8,2), CDQ (32,64,4,1), CDKV (32,32,4,1))
    Bc, Tc, Kc = 4, 1024, 18000
    nc = Tc // C
    Nc = Bc * nc
    bc = torch.randint(0, Bc, (Kc,), device=dev)
    tc = torch.randint(0, Tc, (Kc,), device=dev)
    ord_c = (bc * Tc + tc).argsort()
    bc, tc = bc[ord_c], tc[ord_c]
    atc, bndc = tsk.prepare_thin_sdpa_index(bc, tc, Bc, Tc, C)
    qc = (torch.randn((Kc, H, HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    kv_own = (torch.randn((Kc, G, 2 * HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    kvc = (torch.randn((Bc, G, Tc, 2 * HD), device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    goc = torch.randn((Kc, H, HD), device=dev, dtype=torch.bfloat16) * 0.25
    oc = tsk.coda_sdpa_packed(qc, kv_own, kvc, C, atc, bndc)
    oc.backward(goc)

    # Compare against baseline (32,32,4,2) / (16,32,4,2) kernels at the exact same K=18000 tensors
    out_b = torch.empty_like(oc)
    lse_b = torch.empty((Kc, H), device=dev, dtype=torch.float32)
    dq_b = torch.empty_like(qc)
    dkvo_b = torch.empty_like(kv_own)
    delta_b = torch.empty((Kc, H), device=dev, dtype=torch.float32)
    dkv_b = torch.empty_like(kvc)
    ntm_b = max(triton.cdiv(C, 32), min(64, triton.cdiv(Kc, max(1, Nc) * 32) * 2))
    tsk._coda_sdpa_fwd_kernel[(H, ntm_b, Nc)](
        qc.detach(), kv_own.detach(), kvc.detach(), atc, bndc, out_b, lse_b,
        nc, ntm_b, qc.stride(0), qc.stride(1), kv_own.stride(0), kv_own.stride(1),
        kvc.stride(0), kvc.stride(1), kvc.stride(2), out_b.stride(0), out_b.stride(1), lse_b.stride(0), lse_b.stride(1),
        sm_scale_log2, C=C, HD=HD, G_MUL=H // G, BLOCK_M=32, BLOCK_N=32, BLOCK_D=128, USE_BF16=True, num_warps=4, num_stages=2,
    )
    tsk._coda_sdpa_bwd_dq_kernel[(G, ntm_b, Nc)](
        qc.detach(), kv_own.detach(), kvc.detach(), out_b, goc, lse_b, atc, bndc, dq_b, dkvo_b, delta_b,
        nc, ntm_b, qc.stride(0), qc.stride(1), kv_own.stride(0), kv_own.stride(1),
        kvc.stride(0), kvc.stride(1), kvc.stride(2), out_b.stride(0), out_b.stride(1),
        goc.stride(0), goc.stride(1), lse_b.stride(0), lse_b.stride(1),
        dq_b.stride(0), dq_b.stride(1), dkvo_b.stride(0), dkvo_b.stride(1),
        sm_scale, sm_scale_log2, C=C, HD=HD, G_MUL=H // G, BLOCK_M=32, BLOCK_N=32, BLOCK_D=128,
        USE_BF16=True, WRITE_DQ=True, WRITE_OWN=True, WRITE_DELTA=True, num_warps=4, num_stages=2,
    )
    tsk._coda_sdpa_bwd_dkv_kernel[(G, triton.cdiv(C, 32), Nc)](
        qc.detach(), kvc.detach(), goc, lse_b, delta_b, atc, bndc, dkv_b,
        nc, qc.stride(0), qc.stride(1), kvc.stride(0), kvc.stride(1), kvc.stride(2),
        goc.stride(0), goc.stride(1), lse_b.stride(0), lse_b.stride(1),
        dkv_b.stride(0), dkv_b.stride(1), dkv_b.stride(2),
        sm_scale, sm_scale_log2, C=C, HD=HD, G_MUL=H // G, BLOCK_M=16, BLOCK_N=32, BLOCK_D=128,
        USE_BF16=True, num_warps=4, num_stages=2,
    )
    assert (oc.float() - out_b.float()).abs().max().item() < 2e-2
    assert (qc.grad.float() - dq_b.float()).abs().max().item() < 2e-2
    assert (kv_own.grad.float() - dkvo_b.float()).abs().max().item() < 2e-2
    assert (kvc.grad.float() - dkv_b.float()).abs().max().item() < 3e-2


def test_r5b_saturation_probe_moe_imbalance_check(tmp_path, capsys):
    """saturation_probe.py tracks MoE routing split-imbalance (max_imb, peak_call_imb, eff_experts, dead_experts) and prints [2c] + --compare."""
    import importlib.util
    import json
    from pathlib import Path

    probe_path = Path(__file__).resolve().parents[1] / "runs/diag/saturation_probe.py"
    spec = importlib.util.spec_from_file_location("saturation_probe_mod", probe_path)
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)

    torch.manual_seed(53)
    cfg = _tiny_cfg(moe_experts=4, moe_top_k=2, moe_dim=64, moe_shared=64, moe_loop=True, lex_ent=0, retro_bind=0)
    m = SLM(cfg).eval()
    with torch.no_grad():
        # Force complete routing collapse on loop.0: e0 picked by 100% of tokens (imb = E/K = 2.00x), e3 dead (0%)
        m.loop[0].moe.router_bias.copy_(torch.tensor([10.0, 0.0, 0.0, -10.0]))
    idx = torch.randint(10, 120, (2, 64), dtype=torch.long)

    w_rep = sp.analyze_weights(m)
    act_rep = sp.analyze_activations(m, "cpu", idx, idx)
    r_info = act_rep["prose_moe"]["loop.0"]["routing"]
    assert r_info["max_possible_imb"] == 2.0
    assert r_info["max_imb"] == pytest.approx(2.0, abs=0.05)
    assert r_info["peak_call_imb"] == pytest.approx(2.0, abs=0.05)
    assert r_info["hot_expert"] == 0
    assert r_info["dead_experts"] >= 1
    assert r_info["eff_experts"] < 3.1
    assert "dead_tw_pct" in r_info and r_info["xn_norm_mean"] > 0.0

    # Verify saturated router detection on a synthetic negative-shift module (exact sum(top_w) < 1e-6)
    with torch.no_grad():
        m.loop[0].moe.router.weight.zero_()
        # Make a router with large negative bias-equivalent via an explicit constant negative logit on all experts:
        # Force x_0 positive? Even simpler: check router saturation with a negative-mean input via a second hook test
        orig_router = m.loop[0].moe.router
        class _NegRouter(torch.nn.Module):
            def forward(self, x):
                return torch.full((x.shape[0], orig_router.out_features), -20.0, device=x.device, dtype=x.dtype)
        m.loop[0].moe.router = _NegRouter()
    act_sat = sp.analyze_activations(m, "cpu", idx, idx)
    r_sat = act_sat["prose_moe"]["loop.0"]["routing"]
    assert r_sat["dead_tw_pct"] == pytest.approx(100.0, abs=0.1)
    assert r_sat["peak_dead_tw_pct"] == pytest.approx(100.0, abs=0.1)
    assert r_sat["logit_max_mean"] == pytest.approx(-20.0, abs=0.1)
    assert r_sat["worst_logit_max"] == pytest.approx(-20.0, abs=0.1)
    assert r_sat["min_logit_max"] == pytest.approx(-20.0, abs=0.1)
    assert r_sat["max_xn_norm"] >= r_sat["xn_norm_mean"] > 0.0
    act_rep = act_sat

    rep = {
        "meta": {
            "ckpt": "dummy", "d": cfg.d, "n_pre": cfg.n_pre, "n_loop": cfg.n_loop,
            "max_loops": cfg.max_loops, "coda": cfg.coda, "mlp": cfg.mlp,
            "loop_mlp": cfg.loop_mlp, "coda_mlp": cfg.coda_mlp, "expand": cfg.expand,
            "lex_ent": cfg.lex_ent, "base_params": w_rep["base_params"],
            "total_params": w_rep["total_params"], "vocab_size": len(m.tok),
        },
        "weights": w_rep,
        "activations": act_rep,
        "gradients": {"prose": {}, "reasoning": {}, "prose_qkv": {}, "reasoning_qkv": {}, "prose_moe": {}, "reasoning_moe": {}},
        "ablations": {
            "valid_512": {"bpc_on": 1.0, "bpc_off": 1.0, "overlay_nll_gain": 0.0, "mean_passes": 1.0},
            "prose_2048": {"nll_on": 1.0, "nll_off": 1.0, "overlay_nll_gain": 0.0},
            "reasoning_overlay_nll_gain": 0.0,
            "loop_cap_prose": {"1": {"nll": 1.0, "mean_passes": 1.0}},
            "loop_cap_reasoning_adaptive": {"1": {"nll": 1.0, "mean_passes": 1.0}, str(cfg.max_loops): {"nll": 1.0, "mean_passes": 1.0}},
            "loop_cap_reasoning_forced": {"1": {"nll": 1.0, "mean_passes": 1.0}},
        },
    }
    sp.print_report(rep)
    out_txt = capsys.readouterr().out
    assert "[2c] MoE Routing Split-Imbalance" in out_txt
    assert "[2d] MoE Router Saturation & Input Norm" in out_txt
    assert "SEVERE IMB" in out_txt
    assert "SATURATED" in out_txt

    p1 = tmp_path / "sat1.json"
    p1.write_text(json.dumps(rep))
    # Also test backward-compatible fallback on older JSON without "routing"
    rep_old = copy.deepcopy(rep)
    for dom in ("prose_moe", "reasoning_moe"):
        for b in rep_old["activations"][dom].values():
            b.pop("routing", None)
    p2 = tmp_path / "sat_old.json"
    p2.write_text(json.dumps(rep_old))
    sp.print_compare([str(p1), str(p2)])
    cmp_txt = capsys.readouterr().out
    assert "moe[loop.0] imb (P/R)" in cmp_txt
    assert "moe[loop.0] dTW% |xn|" in cmp_txt
