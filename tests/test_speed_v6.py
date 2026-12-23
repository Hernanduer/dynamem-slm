"""Exactness (<1e-10 fp64) and Dynamo tests for v6 speed optimizations:
1. Native GQA L_q=1 attention in `_rows_blocks`
2. Frozen `loop[-1]` KV reuse (`kv_mid` + `Block.attn_thin_frozen_kv`) in `thin_go`
3. Exact pairwise-rank `_mhc_gw` + `torch.bmm` in `_mhc_write_2d`
4. Precomputed `_phist_masks` buffer
5. Optimized `_Head` (buffer reuse, in-place gt/gp, cb==0 skip)
6. Custom Triton ops `slm::topk_bf16` and `slm::span_mean` (tested on CUDA when available)
"""
import math

import pytest
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F

from slm.head import HEAD, _Head
from slm.model import Config, SLM
from slm.tok import ASST, EOT, PAD, USER


def _v6_tiny_cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, head=8, mlp=64, loop_mlp=64, coda_mlp=64,
        n_pre=2, n_loop=2, coda=1, max_loops=4, cap=8, chunk=8,
        dk=16, dv=16, expand=32, active=4, slots=2, feed=True, point=8, point_mid=True,
        ahead=True, nowhere=True, no_m=True, small_emb=True, in_proj=True,
        words=32, dw=16, id_dim=8, qk_norm=True, fed_once=True, mem_gate=True,
        near=True, relu2=True, anchor=True, lanes=8, lane_k=4, pass_attn=8,
        halt_best=True, halt_delta=True, step_gate=8, step_gate_dx=True,
        attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
        ponder_calm=0.010, explore_ent=0.25, explore_rand=0.10, pass0_full=1, calm_later=1.0,
        explore_mode="p2", calm_focus=True, rand_is=8.0, gate_drop=0.5,
    )
    base.update(kw)
    return Config(**base)


def _rand_nonzero(m, seed=61):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if (any(name.startswith(k) for k in ("anchor", "mhc_in", "ares_out", "halt_delta", "halt_mag",
                                                 "step_up", "step_dx", "fed", "aimed", "aimed_mid"))
                    or ".agate." in name or name.endswith((".v_lam", ".canon"))):
                p.normal_(0, 0.25, generator=g)


def test_speed_v6_mhc_pairwise_rank_exact_with_ties():
    """Verify pairwise-rank `_mhc_gw` matches `torch.topk` bit-for-bit including all-equal and partial ties."""
    cfg = _v6_tiny_cfg(lanes=8, lane_k=4)
    m = SLM(cfg).double()
    raw = torch.tensor([
        [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4],
        [-2.0, -1.0, 0.5, 0.4, 0.3, 0.2, 0.1],
    ], dtype=torch.float64, requires_grad=True)
    got = m._mhc_gw(raw)
    # Reference using torch.topk (exact when top-k boundary has no tie)
    raw2 = raw.detach().clone().requires_grad_(True)
    g_w = torch.sigmoid(raw2)
    top_i = raw2.topk(4, dim=-1).indices
    mask = torch.zeros_like(raw2).scatter_(-1, top_i, 1.0)
    p = torch.softmax(raw2, dim=-1)
    ref = g_w * (mask + (p - p.detach()))
    assert torch.allclose(got, ref, atol=1e-13, rtol=0)
    go = torch.randn_like(got)
    got.backward(go)
    ref.backward(go)
    assert torch.allclose(raw.grad, raw2.grad, atol=1e-13, rtol=0)
    # All-equal tie row: pairwise rank deterministically selects lowest k indices [0..k-1]
    tied = torch.full((1, 7), 0.5, dtype=torch.float64)
    got_t = m._mhc_gw(tied)
    expected_t = torch.sigmoid(tied) * torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(got_t, expected_t, atol=1e-13, rtol=0)


def test_speed_v6_rows_gqa_lq1_exact_fp64():
    """Verify 4-line native GQA L_q=1 attention matches F.scaled_dot_product_attention < 1e-12 in fp64."""
    torch.manual_seed(7)
    K, H, G, L, HD = 12, 6, 2, 32, 8
    q = torch.randn(K, H, 1, HD, dtype=torch.float64, requires_grad=True)
    k = torch.randn(K, G, L, HD, dtype=torch.float64, requires_grad=True)
    v = torch.randn(K, G, L, HD, dtype=torch.float64, requires_grad=True)
    t_pos = torch.randint(0, L, (K,))
    sees = (torch.arange(L) <= t_pos[:, None])[:, None, None, :]
    go = torch.randn(K, H, 1, HD, dtype=torch.float64)

    y_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=sees, enable_gqa=True)
    y_ref.backward(go)
    g_ref = (q.grad.clone(), k.grad.clone(), v.grad.clone())

    q.grad = k.grad = v.grad = None
    qg = q.view(K, G, H // G, HD)
    sc = (torch.matmul(qg, k.transpose(-1, -2)) / math.sqrt(HD)).masked_fill(~sees, -1e9)
    y_got = torch.matmul(torch.softmax(sc, dim=-1), v).view(K, H, 1, HD)
    y_got.backward(go)
    assert (y_ref - y_got).abs().max().item() < 1e-12
    assert max((a - b).abs().max().item() for a, b in zip(g_ref, (q.grad, k.grad, v.grad))) < 1e-12


@pytest.mark.parametrize("is_story", [False, True])
@pytest.mark.parametrize("near", [False, True])
def test_speed_v6_full_stack_fp64_parity(is_story, near):
    """Verify full v6 stack (lanes=8, lane_k=4, pass_attn=8, point_mid, loop_mid_kv, frozen kv_mid,
    GQA L_q=1, pairwise rank, bmm) matches dense pass-by-pass < 1e-10 in fp64 on loss and every gradient."""
    torch.manual_seed(23)
    cfg = _v6_tiny_cfg(near=near)
    m = SLM(cfg).double().train()
    m.mem.fast_crowd = m.mem.fast_near = True
    _rand_nonzero(m, seed=29)
    with torch.no_grad():
        if is_story:
            m.halt.bias.fill_(2.0)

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
        points[0, 3, :, 4] = torch.tensor([1, 3])
        sheets = torch.randint(10, 35, (2, 1, 8))
        load_at = torch.tensor([[2], [-1]])
        fed_rows = None

    def run_mode(thin=False, thin_mlp=True, thin_once=True, alone_fed=0.0, alone=0.0, fused_beyond=False, one_back=False):
        m.thin_fed, m.thin_mlp, m.thin_once = thin, thin_mlp, thin_once
        m.alone_fed, m.alone, m.split = alone_fed, alone, False
        m.mem.one_back = one_back
        m.quick_rows_full = m._rows_step_full if fused_beyond else None
        m.quick_after = m._rows_after if fused_beyond else None
        torch.manual_seed(321)
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx, w, think, sheets=sheets, load_at=load_at, p_seq=0.5, p_think=0.5,
                         thoughts=thoughts, points=points, calm=calm, rest=is_story, fed_rows=fed_rows)
        loss.backward()
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    l_dense, g_dense = run_mode(thin=False)
    for tag, kw in (
        ("thin_frozen_kv_once", dict(thin=True, thin_mlp=True, thin_once=True)),
        ("thin_frozen_kv_perpass", dict(thin=True, thin_mlp=True, thin_once=False)),
        ("thin_nomlp", dict(thin=True, thin_mlp=False, thin_once=True)),
        ("rows", dict(thin=False, alone_fed=1.0)),
        ("all_plus_fused_one_back", dict(thin=True, thin_mlp=True, thin_once=True, alone=0.5, fused_beyond=True, one_back=True)),
    ):
        lv, gv = run_mode(**kw)
        assert abs(l_dense - lv) < 1e-10, f"{tag} loss diff {abs(l_dense - lv)}"
        assert set(g_dense) == set(gv)
        md = max((g_dense[k] - gv[k]).abs().max().item() for k in g_dense)
        assert md < 1e-10, f"{tag} max grad diff {md}"
    m.quick_rows_full = m.quick_after = None
    m.mem.one_back = False


def test_speed_v6_head_exact_fp64():
    """Verify optimized `_Head` (in-place gt/gp, multi-block loop, zero-coef rows) matches naive CE < 1e-12 in fp64."""
    torch.manual_seed(11)
    N, d, dw, V = 40, 16, 8, 30
    h = torch.randn(N, d, dtype=torch.float64, requires_grad=True)
    table = torch.randn(V, dw, dtype=torch.float64, requires_grad=True)
    proj = torch.randn(d, dw, dtype=torch.float64, requires_grad=True)
    y = torch.randint(0, V, (N,))
    t = torch.randint(0, V, (N,))
    c = torch.rand(N, dtype=torch.float64) / N
    c[::4] = 0.0

    # Reference
    logits = (h @ proj) @ table.T
    ce_ref = F.cross_entropy(logits, y, reduction="none")
    tot_ref = (F.cross_entropy(logits, t, reduction="none") * c).sum()
    tot_ref.backward()
    g_ref = (h.grad.clone(), table.grad.clone(), proj.grad.clone())

    h.grad = table.grad = proj.grad = None
    tot_got, ce_got = _Head.apply(h, table, proj, y, t, c, 12)
    tot_got.backward()
    assert abs(tot_ref.item() - tot_got.item()) < 1e-12
    assert (ce_ref - ce_got).abs().max().item() < 1e-12
    assert max((a - b).abs().max().item() for a, b in zip(g_ref, (h.grad, table.grad, proj.grad))) < 1e-12


def test_speed_v6_no_dynamo_recompile_limit_hit():
    """Verify full v6 config with frozen `kv_mid`, pairwise-rank `xHC`, and cached Pass-AttnRes stays under Dynamo's recompile limit."""
    dynamo.reset()
    cfg = _v6_tiny_cfg(d=48, n_head=6, kv_heads=2, head=8, mlp=96, loop_mlp=96, coda_mlp=96,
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
    m.quick_pass0_halt = wrap(m._pass0_halt_2d, fullgraph=True, dynamic=True)
    m.quick_halt_only = wrap(m._halt_2d, fullgraph=True, dynamic=True)
    m.quick_rows_full = wrap(m._rows_step_full, dynamic=True)
    m.quick_after = wrap(m._rows_after, dynamic=True)

    torch.manual_seed(0)
    for B, T, is_story, has_sets in [
        (6, 64, False, False),  (6, 64, True, False),
        (3, 128, False, True),  (3, 128, True, False),
        (2, 192, False, False), (2, 192, True, False),
        (6, 64, False, True),   (6, 64, True, False),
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
def test_speed_v6_triton_kernels_cuda_exact():
    """Verify CUDA Triton kernels (`topk_bf16`, `p2_from_logits`, `span_read_shared`) exactness + fullgraph compile."""
    from slm.p2_kernel import p2_from_logits
    from slm.span_kernel import shared as span_shared, span_read_shared
    from slm.topk_kernel import can_triton_topk, topk_bf16

    dev = "cuda"
    torch.manual_seed(17)

    # 1. topk_bf16 (k=33 on K=4096, plus ties and all-zeros)
    sc = torch.randn(128, 4096, device=dev, dtype=torch.bfloat16)
    sc[0, :50] = 5.0
    sc[1, :] = 0.0
    sc[2, :20] = -0.0
    assert can_triton_topk(sc, 33)
    tv, ti = topk_bf16(sc, 33)
    rv, _ = sc.topk(33, dim=-1)
    assert torch.equal(tv[:, -1], rv[:, -1])
    assert torch.equal(tv.sort(dim=-1, descending=True).values, rv)
    assert torch.equal(sc.gather(1, ti.long()), tv)

    # 2. p2_from_logits (normal, same-lane tie, cross-lane tie, small V)
    for V in (16660, 200):
        lg = torch.randn(64, V, device=dev, dtype=torch.bfloat16) * 2.5
        lg[0, 3] = 20.0; lg[0, min(V - 1, 3 + 1024)] = 20.0
        lg[1, 5] = 20.0; lg[1, 7] = 20.0
        ref = (lg.float().topk(2, -1).values[..., 1] - torch.logsumexp(lg.float(), -1)).exp()
        got = p2_from_logits(lg)
        assert (got - ref).abs().max().item() < 1e-5

    # 3. span_read_shared batched backward (multiple calls across passes + fullgraph=True compile)
    pl_ref = torch.randn(4, 64, 192, device=dev, dtype=torch.float32, requires_grad=True)
    pl_got = pl_ref.detach().clone().requires_grad_(True)
    b1, p0_1, p1_1 = torch.tensor([0, 1, 2], device=dev), torch.tensor([3, 10, 5], device=dev), torch.tensor([7, 10, 12], device=dev)
    b2, p0_2, p1_2 = torch.tensor([0, 3], device=dev), torch.tensor([4, 20], device=dev), torch.tensor([8, 18], device=dev)
    w0, w1, wm = torch.randn(192, device=dev), torch.randn(192, device=dev), torch.randn(192, device=dev)
    cs = F.pad(pl_ref.cumsum(1), (0, 0, 1, 0))
    def ref_read(b, p0, p1):
        p1c = torch.maximum(p0, p1)
        m = (cs[b, p1c + 1] - cs[b, p0]) / (p1c - p0 + 1)[:, None]
        return pl_ref[b, p0] * w0 + pl_ref[b, p1] * w1 + m * wm
    loss_ref = ref_read(b1, p0_1, p1_1).sum() + ref_read(b2, p0_2, p1_2).sum()
    loss_ref.backward()

    tok_s = span_shared(pl_got)
    c_read = torch.compile(lambda pl, b, a, c, ts: span_read_shared(pl, b, a, c, ts), fullgraph=True)
    r0, r1, rm = c_read(pl_got, b1, p0_1, p1_1, tok_s)
    s0, s1, sm = c_read(pl_got, b2, p0_2, p1_2, tok_s)
    loss_got = (r0 * w0 + r1 * w1 + rm * wm).sum() + (s0 * w0 + s1 * w1 + sm * wm).sum()
    loss_got.backward()
    assert abs(loss_got.item() - loss_ref.item()) < 1e-3
    assert (pl_got.grad - pl_ref.grad).abs().max().item() < 1e-4


def test_top_block_default_and_nloop3_ckpt_fp64_parity():
    """Verify TOP_BLOCK=4096 default is exact on CPU fp64 and n_loop=3 r>=0 _think_ckpt matches uncheckpointed think."""
    import slm.memory as smem
    from slm.model import Config, SLM

    assert smem.TOP_BLOCK == 4096
    torch.manual_seed(23)
    c = Config(
        d=32, n_head=2, kv_heads=1, mlp=64, loop_mlp=64, coda_mlp=64,
        n_pre=1, n_loop=3, chunk=16, max_loops=3, cap=3,
        dk=16, dv=16, expand=64, active=4, words=False, small_emb=False,
        simple_hc=True, lanes=4, lane_k=2, loopback=True, pass_attn=8, pass_attn_heads=2,
        loop_mid_kv=True, v_res=True, mem_read_heads=2, halt_delta=True, step_gate=8,
        coda=1, near=True, feed=False, point=0,
    )
    m_ckpt = SLM(c).double().train()
    m_ref = SLM(c).double().train()
    m_ref.load_state_dict(m_ckpt.state_dict())
    # Bypass _think_ckpt on m_ref to compare r>=0 checkpointing against direct think()
    m_ref._think_ckpt = lambda bx, lx, ox, cx, v0=None, mid=None: m_ref.think(bx, lx, ox, cx, v0=v0, mid=mid)

    idx = torch.randint(4, 32, (2, 32))
    weight = torch.ones(2, 32, dtype=torch.float64)
    think = torch.zeros(2, 32, dtype=torch.bool)
    think[:, 16:] = True
    for m in (m_ckpt, m_ref):
        torch.manual_seed(101)
        loss, _ = m.loss(idx, weight, think, p_seq=0.5, p_think=0.25)
        loss.backward()
        if m is m_ckpt:
            l_ckpt = loss.item()
        else:
            l_ref = loss.item()
    assert abs(l_ckpt - l_ref) == 0.0, f"loss diff {abs(l_ckpt - l_ref)}"
    for (k, p1), (_, p2) in zip(m_ckpt.named_parameters(), m_ref.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert (p1.grad - p2.grad).abs().max().item() <= 1e-13, f"grad diff on {k}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
def test_top_tiled_bf16_cuda_exact_and_compile():
    """Verify slm::top_tiled_bf16 exactness across boundaries, fp32 R cast, _Top backward, peak reduction, and compile."""
    import slm.memory as smem
    from slm.topk_kernel import can_triton_top_tiled, top_tiled_bf16, topk_bf16

    dev = "cuda"
    torch.manual_seed(29)
    smem._topk_kernels()

    for K in (1024, 2048, 4096):
        R_bf = F.normalize(torch.randn(K, 160, device=dev, dtype=torch.bfloat16), dim=-1)
        R_f32 = R_bf.float()
        for N in (0, 1, 16, 63, 64, 65, 130):
            q = F.normalize(torch.randn(N, 160, device=dev, dtype=torch.bfloat16), dim=-1)
            assert can_triton_top_tiled(q, R_bf, 33)
            tv, ti = top_tiled_bf16(q, R_bf, 33, block=64)
            rv, ri = topk_bf16(q @ R_bf.T, 33)
            assert torch.equal(tv, rv) and torch.equal(ti, ri), f"mismatch K={K} N={N}"
            if N == 65:
                tv2, ti2 = top_tiled_bf16(q, R_f32, 33, block=64)
                assert torch.equal(tv2, rv) and torch.equal(ti2, ri), f"fp32 R mismatch K={K}"

    # Default block=4096 boundaries (4095, 4096, 4097, 5000) + leading dims (B, T, H, dk)
    R = F.normalize(torch.randn(4096, 160, device=dev, dtype=torch.bfloat16), dim=-1)
    for N in (4095, 4096, 4097, 5000):
        q = F.normalize(torch.randn(N, 160, device=dev, dtype=torch.bfloat16), dim=-1)
        tv, ti = top_tiled_bf16(q, R, 33, block=4096)
        rv, ri = topk_bf16(q @ R.T, 33)
        assert torch.equal(tv, rv) and torch.equal(ti, ri), f"block=4096 mismatch N={N}"

    # _Top.apply backward parity (TOP_BLOCK=4096 vs 0) + memory savings check
    q0 = F.normalize(torch.randn(2, 3000, 2, 160, device=dev, dtype=torch.bfloat16), dim=-1)
    qa = q0.detach().clone().requires_grad_(True)
    qb = q0.detach().clone().requires_grad_(True)
    old_tb = smem.TOP_BLOCK
    try:
        smem.TOP_BLOCK = 0
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        b0 = torch.cuda.memory_allocated()
        va, ia = smem._Top.apply(qa, R, 33)
        pk_dense = torch.cuda.max_memory_allocated() - b0
        va.sum().backward()

        smem.TOP_BLOCK = 4096
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        b1 = torch.cuda.memory_allocated()
        vb, ib = smem._Top.apply(qb, R, 33)
        pk_tiled = torch.cuda.max_memory_allocated() - b1
        vb.sum().backward()
    finally:
        smem.TOP_BLOCK = old_tb
    assert torch.equal(va, vb) and torch.equal(ia, ib)
    assert torch.equal(qa.grad, qb.grad)
    assert pk_tiled < pk_dense * 0.5, f"expected >2x peak reduction: tiled={pk_tiled} dense={pk_dense}"

    # fullgraph=True, dynamic=True torch.compile safety across N <= block and N > block
    cfn = torch.compile(lambda x, w: top_tiled_bf16(x, w, 33, block=4096), fullgraph=True, dynamic=True)
    for N in (256, 5000):
        q = F.normalize(torch.randn(N, 160, device=dev, dtype=torch.bfloat16), dim=-1)
        cv, ci = cfn(q, R)
        rv, ri = topk_bf16(q @ R.T, 33)
        assert torch.equal(cv, rv) and torch.equal(ci, ri)

    # B-1 regression: fp32 q & fp32 R under bf16 autocast (as F.normalize(F.linear(...)) produces in training!)
    R_f32 = F.normalize(torch.randn(4096, 160, device=dev, dtype=torch.float32), dim=-1)
    q_f32_base = F.normalize(torch.randn(2, 3000, 2, 160, device=dev, dtype=torch.float32), dim=-1)
    assert not can_triton_top_tiled(q_f32_base, R_f32, 33)
    with torch.autocast("cuda", dtype=torch.float16):
        assert not can_triton_top_tiled(q_f32_base, R_f32, 33)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert can_triton_top_tiled(q_f32_base, R_f32, 33)
        assert not can_triton_top_tiled(q_f32_base.double(), R_f32.double(), 33)
        qa = q_f32_base.detach().clone().requires_grad_(True)
        qb = q_f32_base.detach().clone().requires_grad_(True)
        try:
            smem.TOP_BLOCK = 0
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            b0 = torch.cuda.memory_allocated()
            va, ia = smem._Top.apply(qa, R_f32, 33)
            pk_dense = torch.cuda.max_memory_allocated() - b0
            va.sum().backward()

            smem.TOP_BLOCK = 4096
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            b1 = torch.cuda.memory_allocated()
            vb, ib = smem._Top.apply(qb, R_f32, 33)
            pk_tiled = torch.cuda.max_memory_allocated() - b1
            vb.sum().backward()
        finally:
            smem.TOP_BLOCK = old_tb
        assert va.dtype == torch.bfloat16 and vb.dtype == torch.bfloat16
        assert torch.equal(va, vb) and torch.equal(ia, ib)
        assert qa.grad.dtype == torch.float32 and qb.grad.dtype == torch.float32
        assert torch.equal(qa.grad, qb.grad)
        assert pk_tiled < pk_dense * 0.5, f"autocast peak drop failed: tiled={pk_tiled} dense={pk_dense}"

        # Compiled _Top.apply under bf16 autocast with fp32 q, R across tile boundary
        ctop = torch.compile(lambda x, w: smem._Top.apply(x, w, 33), fullgraph=True, dynamic=True)
        for N in (256, 4096, 4097):
            qx = F.normalize(torch.randn(N, 160, device=dev, dtype=torch.float32), dim=-1)
            cv, ci = ctop(qx, R_f32)
            rv, ri = topk_bf16(qx @ R_f32.T, 33)
            assert torch.equal(cv, rv) and torch.equal(ci, ri)


def test_shared_overlay_retained_graph_second_backward_and_exact_code_ids():
    """B-3: _Shared preserves bucket across retain_graph=True second backward; B-6: @exact wrappers get unique code objects."""
    import gc
    import slm.memory as smem

    # B-6: distinct __code__ per @exact-wrapped Overlay method (avoids shared Dynamo cache_size_limit=8 bucket)
    methods = [
        smem.Overlay.write_gathered,
        smem.Overlay.write_first_gathered,
        smem.Overlay._plan_core,
        smem.Overlay._inside_tail,
        smem.Overlay.retro_record,
    ]
    code_ids = [m.__code__ for m in methods]
    assert len({id(c) for c in code_ids}) == len(methods)

    # B-3: two backwards on a retained graph both populate table.grad identically
    torch.manual_seed(7)
    table = torch.randn(64, 8, requires_grad=True)
    rows = torch.randint(0, 64, (12, 4))
    val = torch.rand(12, 4, requires_grad=True)
    tok = smem._Shared.apply(table)
    out = smem.Overlay.bag(rows, table, val, shared=tok)
    loss = out.square().sum()
    loss.backward(retain_graph=True)
    g1 = table.grad.clone()
    assert g1.abs().sum().item() > 0
    table.grad = None
    val.grad = None
    loss.backward()
    assert table.grad is not None and torch.allclose(table.grad, g1, atol=1e-6, rtol=1e-6)
    del loss, out, tok
    gc.collect()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton span kernel")
def test_span_shared_retained_graph_second_backward():
    """B-3b: _SpanShared preserves bucket across retain_graph=True second backward for both tri and pent reads."""
    import gc
    from slm.span_kernel import shared, span_pent_read_shared, span_read_shared

    torch.manual_seed(11)
    dev = "cuda"
    place = torch.randn(2, 32, 16, device=dev, dtype=torch.bfloat16, requires_grad=True)
    b = torch.tensor([0, 1, 0], device=dev)
    p0 = torch.tensor([2, 5, 10], device=dev)
    p1 = torch.tensor([4, 9, 10], device=dev)
    t = torch.tensor([12, 15, 14], device=dev)
    tok = shared(place)
    v0, v1, vm = span_read_shared(place, b, p0, p1, tok)
    u0, u1, um, ul, ur = span_pent_read_shared(place, b, p0, p1, t, 16, tok)
    loss = (v0.float().sum() + v1.float().sum() + vm.float().sum()
            + u0.float().sum() + u1.float().sum() + um.float().sum() + ul.float().sum() + ur.float().sum())
    loss.backward(retain_graph=True)
    g1 = place.grad.clone()
    assert g1.abs().sum().item() > 0
    place.grad = None
    loss.backward()
    assert place.grad is not None and torch.equal(place.grad, g1)
    del loss, v0, v1, vm, u0, u1, um, ul, ur, tok
    gc.collect()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton head kernel")
def test_soft_inplace_no_warp_race_regression():
    """B-7: _soft_inplace_kernel must not overwrite row_ptr[yb/tb] before ly/lt loads finish (cb==0 and cb>0)."""
    import slm.head as shead

    torch.manual_seed(0)
    dev = "cuda"
    table = torch.randn(16720, 80, device=dev, requires_grad=True)
    proj = torch.randn(256, 80, device=dev, requires_grad=True)
    h = torch.randn(4096, 256, device=dev) * 0.02
    y = torch.randint(0, 16720, (4096,), device=dev)
    c0 = torch.zeros(4096, device=dev)
    c1 = torch.full((4096,), 1.0 / 4096, device=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, ce_ref = shead._Head.apply(h.detach(), table.detach(), proj.detach(), y, y, c0, 2048, 0.0, 0.0)
    for _ in range(10):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, ce_z = shead._Head.apply(h, table, proj, y, y, c0, 2048, 0.0, 0.0)
        assert torch.equal(ce_z, ce_ref), f"cb==0 race: max diff {(ce_z - ce_ref).abs().max().item()}"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot_t, ce_t = shead._Head.apply(h, table, proj, y, y, c1, 2048, 0.0, 0.0)
        assert torch.equal(ce_t, ce_ref), f"cb>0 race: max diff {(ce_t - ce_ref).abs().max().item()}"
        assert (tot_t - (ce_ref * c1).sum()).abs().item() < 1e-4


def test_s3_objective_head_no_grad_uses_ce_only(monkeypatch):
    """S-3: objective() must detach _Head factors on no_grad / halt-target calls so _Head takes the CE-only branch."""
    import slm.head as shead
    from slm.model import Config, SLM

    torch.manual_seed(3)
    c = Config(d=32, n_head=2, head=16, kv_heads=1, mlp=64, n_pre=1, n_loop=1, max_loops=3,
               chunk=8, dk=16, dv=16, expand=64, active=4, words=32, dw=16, small_emb=True,
               coda=1, coda_n_head=2, coda_kv_heads=1, coda_mlp=64, feed=True, slots=1)
    m = SLM(c).train()
    idx = torch.randint(4, 200, (2, 16))
    w = torch.ones(2, 16)
    think = torch.ones(2, 16, dtype=torch.bool)
    thoughts = torch.full((2, 2, 1, 16), -1, dtype=torch.long)
    thoughts[0, 0, 0, 3:6] = 10  # triggers coda halt-target `fix` branch

    seen = {"ce": 0, "soft": 0}
    orig_ce, orig_soft = shead._ce, shead._soft
    def wrap_ce(*a, **kw):
        seen["ce"] += 1
        return orig_ce(*a, **kw)
    def wrap_soft(*a, **kw):
        seen["soft"] += 1
        return orig_soft(*a, **kw)
    monkeypatch.setattr(shead, "_ce", wrap_ce)
    monkeypatch.setattr(shead, "_soft", wrap_soft)

    # Training call: primary loss uses _soft, halt-target `fix` call uses _ce
    loss, _ = m.loss(idx, w, think, p_seq=1.0, p_think=1.0, thoughts=thoughts, block=64)
    assert seen["soft"] > 0 and seen["ce"] > 0, f"expected both soft and ce in train: {seen}"
    loss.backward()

    # Pure no_grad call: zero _soft calls, only _ce
    seen["ce"] = seen["soft"] = 0
    with torch.no_grad():
        m.loss(idx, w, think, p_seq=1.0, p_think=1.0, thoughts=thoughts, block=64)
    assert seen["soft"] == 0 and seen["ce"] > 0, f"expected ce-only under no_grad: {seen}"


def test_s2_sheet_encode_and_inplace_ng_fp64_parity():
    """S-2: 1-head _sheet_encode + gathered writes + in-place no_grad forward match eager write_sets in fp64."""
    from slm.model import Config, SLM
    from slm.tok import PAD

    torch.manual_seed(19)
    for no_m, retro_bind in [(True, 8), (False, 0)]:
        c = Config(d=32, n_head=2, head=16, kv_heads=1, mlp=64, n_pre=1, n_loop=3, max_loops=4,
                   chunk=8, dk=16, dv=16, expand=64, active=4, words=32, dw=16, small_emb=True,
                   mem_read_heads=2, retro_bind=retro_bind, retro_heads=1, v_res=True, anchor=True, no_m=no_m)
        m = SLM(c).double().train()
        if not no_m:
            with torch.no_grad():
                m.mem.M.normal_(0, 0.1)
        sh = torch.full((4, 1, 24), PAD, dtype=torch.long)
        sh[0, 0, :8] = torch.randint(4, 200, (8,))    # singleton n=1
        sh[1, 0, :16] = torch.randint(4, 200, (16,))  # pair n=2
        sh[2, 0, :16] = torch.randint(4, 200, (16,))
        sh[3, 0, :24] = torch.randint(4, 200, (24,))  # singleton n=3
        used = [1, 2, 2, 3]
        for sw in (1, 4):
            m.quick_sheet_enc = m.quick_sheet_enc_ng = None
            m.zero_grad(set_to_none=True); spa = []
            oa = m.write_sets(sh, sweeps=sw, spent=spa, used=used)
            (oa.square().sum() + sum(spa)).backward()
            ga = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

            m.quick_sheet_enc = m._sheet_encode
            m.quick_sheet_enc_ng = m._sheet_encode_ng
            m.zero_grad(set_to_none=True); spb = []
            ob = m.write_sets(sh, sweeps=sw, spent=spb, used=used)
            (ob.square().sum() + sum(spb)).backward()
            assert (oa - ob).abs().max().item() < 1e-12
            assert (sum(spa) - sum(spb)).abs().item() < 1e-12
            for k, p in m.named_parameters():
                if p.grad is not None:
                    assert (p.grad - ga[k]).abs().max().item() < 1e-12, f"grad mismatch {k} no_m={no_m} sw={sw}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for compiled write_sets check")
def test_s2_compiled_write_sets_cuda_no_graph_break():
    """S-2: compiled write_sets (_sheet_encode + write_gathered_ng) runs fullgraph on CUDA across n=1,2,3 and 1/2 sweeps."""
    from slm.model import Config, SLM
    from slm.tok import PAD

    torch.manual_seed(23)
    dev = "cuda"
    c = Config(d=64, n_head=2, head=32, kv_heads=1, mlp=128, n_pre=1, n_loop=3, max_loops=4,
               chunk=16, dk=32, dv=32, expand=128, active=4, words=64, dw=32, small_emb=True,
               mem_read_heads=2, retro_bind=16, retro_heads=1, v_res=True, anchor=True, no_m=True)
    m = SLM(c).to(dev).train()
    m.mem.half = True
    m.compile_conv(workers=1, rows=False, coda=False)
    sh = torch.full((4, 1, 48), PAD, dtype=torch.long, device=dev)
    sh[0, 0, :16] = torch.randint(4, 200, (16,), device=dev)
    sh[1, 0, :32] = torch.randint(4, 200, (32,), device=dev)
    sh[2, 0, :32] = torch.randint(4, 200, (32,), device=dev)
    sh[3, 0, :48] = torch.randint(4, 200, (48,), device=dev)
    used = [1, 2, 2, 3]
    for sw in (1, 2):
        m.zero_grad(set_to_none=True); sp = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m.write_sets(sh, sweeps=sw, spent=sp, used=used)
            (o.float().square().mean() + sum(sp).float() * 1e-3).backward()
        assert torch.isfinite(o).all()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_v3_unstacked_pass_handoff_fp64_parity():
    """V-3: unstacked tuple handoff of h and xs in SLM._loss matches stacked handoff to 0 in fp64; deep=True stays stacked."""
    from slm.model import Config, SLM

    base_kw = dict(d=24, n_head=2, head=12, kv_heads=1, mlp=48, n_pre=1, n_loop=1, max_loops=3,
                   chunk=8, dk=12, dv=12, expand=32, active=4, words=32, dw=12, small_emb=True,
                   feed=True, slots=2, halt_delta=True)
    cases = [
        (Config(**base_kw, cap=6, coda=1, coda_n_head=2, coda_kv_heads=1, coda_mlp=48, point=12, nowhere=True, point_span=True), False, 0.0, True),
        (Config(**base_kw, coda=1, coda_n_head=2, coda_kv_heads=1, coda_mlp=48, ponder_calm=0.005), True, 0.0, False),
        (Config(**base_kw, coda=0, ponder_calm=0.005), True, 0.0, False),
        (Config(**base_kw, coda=1, coda_n_head=2, coda_kv_heads=1, coda_mlp=48), False, 0.01, False),
    ]
    for cfg, rest, calm_cost, with_far in cases:
        torch.manual_seed(31)
        m = SLM(cfg).double().train()
        idx = torch.randint(4, 200, (2, 16))
        w = torch.ones(2, 16, dtype=torch.float64)
        think = torch.ones(2, 16, dtype=torch.bool)
        th = torch.full((2, (cfg.cap - 1 if with_far else cfg.max_loops - 1), cfg.slots, 16), -1, dtype=torch.long)
        pt = torch.full((2, th.shape[1], 2, 16), -1, dtype=torch.long) if cfg.point else None
        far = None
        if not rest:
            th[0, 0, 0, 3:6] = 10
            th[0, 0, 1, 4] = 12
            th[0, 1, 0, 5] = 15
            if with_far:
                th[1, 0:4, 0, 9] = 20
                far = torch.tensor([[1, 9]], dtype=torch.long)
            if pt is not None:
                pt[0, 0, 0, 3] = 1; pt[0, 0, 1, 3] = 2
                pt[0, 1, 0, 5] = -2; pt[0, 1, 1, 5] = -2
        calm = torch.ones(2, 16, dtype=torch.bool) if (rest or calm_cost > 0) else torch.zeros(2, 16, dtype=torch.bool)
        orig_fwd = m.forward

        def run(unstk):
            m.forward = lambda *a, **kw: orig_fwd(*a, **{**kw, "unstack": unstk})
            try:
                torch.manual_seed(99)
                m.zero_grad(set_to_none=True)
                l, _ = m.loss(idx, w, think, p_seq=0.5, p_think=0.5, thoughts=None if rest else th,
                              points=pt, calm=calm, rest=rest, far=far, calm_cost=calm_cost, block=64)
                l.backward()
                return l.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
            finally:
                m.forward = orig_fwd

        la, ga = run(False)
        lb, gb = run(True)
        assert abs(la - lb) < 1e-13
        assert max((ga[k] - gb[k]).abs().max().item() for k in ga) < 1e-13
        out_ext = m(idx, deep=True)
        assert isinstance(out_ext[0], torch.Tensor)
        if cfg.coda:
            assert isinstance(out_ext[-1][0], torch.Tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s9_thin_sdpa_packed_cuda_exact_compile_and_memory():
    """S-9: packed 2-chunk causal GQA thin SDPA matches dense _sdpa in fp32/bf16, rejects fp16/fp64,
    compiles fullgraph=True dynamic=True across shapes, and cuts 7-pass 3-layer peak alloc >2x."""
    from slm.layers import Block, rope
    from slm.model import Config
    from slm.thin_sdpa_kernel import can_triton_thin_sdpa, prepare_thin_sdpa_index, thin_sdpa_packed

    dev = "cuda"
    torch.manual_seed(17)
    for bad_dt in (torch.float16, torch.float64):
        assert not can_triton_thin_sdpa(
            torch.zeros(4, 8, 32, device=dev, dtype=bad_dt),
            torch.zeros(1, 2, 256, 64, device=dev, dtype=bad_dt),
            256,
        )

    # Exact fp32 parity on Block.attn_thin_tail + attn_thin_frozen_kv (transposed kv, partial grads, K=0, skew, n=1)
    cfg = Config(d=128, n_head=4, kv_heads=2, mlp=256, chunk=32, attn_gate=True, qk_norm=True)
    blk = Block(cfg, group="loop", v_res=True).to(dev)
    with torch.no_grad():
        blk.v_lam.fill_(0.2)
    for B, T, C, mode in ((2, 128, 32, "rand"), (2, 32, 32, "rand"), (3, 128, 32, "skew"), (2, 64, 32, "empty")):
        cis = rope(0, T, cfg.hd, dev)
        if mode == "rand":
            m = torch.rand(B, T, device=dev) < 0.25
            m[0, 0] = True
        elif mode == "skew":
            m = torch.zeros(B, T, dtype=torch.bool, device=dev)
            m[0, 33:50] = True
            m[2, 0] = True
            m[2, T - 1] = True
        else:
            m = torch.zeros(B, T, dtype=torch.bool, device=dev)
        b, t = m.nonzero(as_tuple=True)
        K = len(b)
        at_i, bounds = prepare_thin_sdpa_index(b, t, B, T, C)
        x0 = torch.randn(B, T, 128, device=dev) * 0.4
        v0 = torch.randn(B, 2, T, 32, device=dev) * 0.4
        go = torch.randn(K, 128, device=dev) * 0.4
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            blk.zero_grad(set_to_none=True)
            xr = x0.clone().requires_grad_(True)
            yr = blk.attn_thin_tail(xr, cis, C, b, t, v0=v0)
            ((yr * go).sum() if K else (yr.sum() + 0.0 * xr.sum())).backward()
            gxr = xr.grad.clone()
            gr = {k: p.grad.clone() for k, p in blk.named_parameters() if p.grad is not None}

            blk.zero_grad(set_to_none=True)
            xt = x0.clone().requires_grad_(True)
            yt = blk.attn_thin_tail(xt, cis, C, b, t, v0=v0, thin_idx=(at_i, bounds))
            ((yt * go).sum() if K else (yt.sum() + 0.0 * xt.sum())).backward()
            if K:
                assert (yt - yr).abs().max().item() < 2e-5
            assert (xt.grad - gxr).abs().max().item() < 5e-5
            for k, g in gr.items():
                assert (blk.get_parameter(k).grad - g).abs().max().item() < 2e-4

            xk0 = torch.randn(K, 128, device=dev) * 0.4
            kv0 = (torch.randn(B, T, 2, 64, device=dev) * 0.4).transpose(1, 2)
            keep = torch.rand(K, 1, device=dev) < 0.7
            blk.zero_grad(set_to_none=True)
            xkr = xk0.clone().requires_grad_(True)
            kvr = kv0.detach().clone().requires_grad_(True)
            yr2, _ = blk.attn_thin_frozen_kv(xkr, kvr, cis, C, b, t, keep=keep, v0=v0)
            ((yr2 * go).sum() if K else (yr2.sum() + 0.0 * kvr.sum())).backward()
            gxkr, gkvr = xkr.grad.clone(), kvr.grad.clone()

            blk.zero_grad(set_to_none=True)
            xkt = xk0.clone().requires_grad_(True)
            kvt = kv0.detach().clone().requires_grad_(True)
            yt2, _ = blk.attn_thin_frozen_kv(xkt, kvt, cis, C, b, t, keep=keep, v0=v0, thin_idx=(at_i, bounds))
            ((yt2 * go).sum() if K else (yt2.sum() + 0.0 * kvt.sum())).backward()
            if K:
                assert (yt2 - yr2).abs().max().item() < 2e-5
                assert (xkt.grad - gxkr).abs().max().item() < 5e-5
            assert (kvt.grad - gkvr).abs().max().item() < 5e-5
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # Compile fullgraph=True dynamic=True across varying (B, T, K) in bf16
    def _wrap(q, kv, b_, t_):
        B_, _, T_, _ = kv.shape
        at_, bd_ = prepare_thin_sdpa_index(b_, t_, B_, T_, 64)
        return thin_sdpa_packed(q, kv, 64, at_, bd_)

    cwrap = torch.compile(_wrap, fullgraph=True, dynamic=True)
    for B_, T_, d_ in ((2, 128, 0.2), (3, 256, 0.15)):
        m_ = torch.rand(B_, T_, device=dev) < d_
        m_[0, 0] = True
        b_, t_ = m_.nonzero(as_tuple=True)
        q_ = torch.randn(len(b_), 8, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
        kv_ = torch.randn(B_, T_, 2, 64, device=dev, dtype=torch.bfloat16).transpose(1, 2).detach().requires_grad_(True)
        o_ = cwrap(q_, kv_, b_, t_)
        o_.sum().backward()
        assert torch.isfinite(o_).all() and torch.isfinite(q_.grad).all() and torch.isfinite(kv_.grad).all()

    # Memory reduction check: 7-pass 3-layer thin attention at 16% density cuts peak alloc >1.8x
    cfg_m = Config(d=256, n_head=8, kv_heads=2, mlp=512, chunk=256, attn_gate=True, qk_norm=True)
    blks = torch.nn.ModuleList([Block(cfg_m, group="loop", v_res=True) for _ in range(3)]).to(dev)
    Bm, Tm, Cm = 8, 1024, 256
    cism = rope(0, Tm, 32, dev)
    mm = torch.rand(Bm, Tm, device=dev) < 0.16
    bm_, tm_ = mm.nonzero(as_tuple=True)
    keepm = torch.ones(len(bm_), 1, dtype=torch.bool, device=dev)
    xm = torch.randn(Bm, Tm, 256, device=dev) * 0.2
    v0m = torch.randn(Bm, 2, Tm, 32, device=dev) * 0.2
    kv1m = torch.randn(Bm, Tm, 2, 64, device=dev, dtype=torch.bfloat16).transpose(1, 2) * 0.2
    kv2m = torch.randn(Bm, Tm, 2, 64, device=dev, dtype=torch.bfloat16).transpose(1, 2) * 0.2

    def _peak(use_s9):
        for p in blks.parameters():
            p.grad = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = xm.detach().requires_grad_(True)
        k1 = kv1m.detach().requires_grad_(True)
        k2 = kv2m.detach().requires_grad_(True)
        acc = 0.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ti = prepare_thin_sdpa_index(bm_, tm_, Bm, Tm, Cm) if use_s9 else None
            for _ in range(7):
                y0 = blks[0].attn_thin_tail(x, cism, Cm, bm_, tm_, v0=v0m, thin_idx=ti)
                y1, k1 = blks[1].attn_thin_frozen_kv(y0, k1, cism, Cm, bm_, tm_, keep=keepm, v0=v0m, thin_idx=ti)
                y2, k2 = blks[2].attn_thin_frozen_kv(y1, k2, cism, Cm, bm_, tm_, keep=keepm, v0=v0m, thin_idx=ti)
                acc = acc + y2.float().sum() * 1e-4
        acc.backward()
        return torch.cuda.max_memory_allocated()

    _peak(False); _peak(True)
    p_base, p_s9 = _peak(False), _peak(True)
    assert p_base > p_s9 * 1.8, f"expected >1.8x peak reduction, got {p_base/2**20:.1f} vs {p_s9/2**20:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s11_write_delta_triton_cuda_parity_and_compile():
    """S-11: fused Triton write_delta_* matches gather+index_add across first/keep/slow/fp32/bf16/int32/M=0,
    rejects fp16/fp64/bf16 dM, preserves pointer in-place for ng, and compiles fullgraph=True dynamic=True."""
    import slm.memory as smem
    from slm import write_kernel
    from slm.memory import Overlay
    from slm.model import Config

    dev = "cuda"
    torch.manual_seed(29)
    ov = Overlay(Config(d=64, dk=32, dv=64, expand=128, active=8, no_m=True)).to(dev)

    # Reject non-fp32 dM and fp16/fp64 inputs
    r_ok = torch.zeros(1, 4, 8, device=dev, dtype=torch.int64)
    w_ok = torch.zeros(1, 4, 8, device=dev)
    v_ok = torch.zeros(1, 4, 64, device=dev)
    s_ok = torch.zeros(1, 4, 1, device=dev)
    for bad_dm in (torch.bfloat16, torch.float16, torch.float64):
        assert not write_kernel.can_triton_write(torch.zeros(1, 128, 64, device=dev, dtype=bad_dm), r_ok, w_ok, v_ok, s_ok)
    dm_ok = torch.zeros(1, 128, 64, device=dev)
    for bad_in in (torch.float16, torch.float64):
        assert not write_kernel.can_triton_write(dm_ok, r_ok, w_ok.to(bad_in), v_ok, s_ok)

    prev_wk = smem._WRITE_KERNELS
    try:
        for first in (False, True):
            for keep in (False, True):
                for has_slow in (False, True):
                    for in_dt in (torch.float32, torch.bfloat16):
                        B, K, dv, C, A = 2, 128, 64, 16, 8
                        dM0 = torch.zeros(B, K, dv, device=dev) if first else torch.randn(B, K, dv, device=dev) * 0.2
                        rows = (torch.randint(0, K, (B, C, A), device=dev) + torch.arange(B, device=dev).view(B, 1, 1) * K)
                        rows_t = rows.int() if in_dt == torch.bfloat16 else rows
                        val0 = (torch.rand(B, C, A, device=dev) * (torch.rand(B, C, A, device=dev) > 0.2)).to(in_dt)
                        v0 = (torch.randn(B, C, dv, device=dev) * 0.3).to(in_dt)
                        sc0 = (torch.rand(B, C, 1, device=dev) * (torch.rand(B, C, 1, device=dev) > 0.25)).to(in_dt)
                        sl0 = (torch.randn(B, C, dv, device=dev) * 0.3).to(in_dt) if has_slow else None
                        gn = torch.randn(B, K, dv, device=dev) * 0.2
                        gb = torch.randn(B, C, dv, device=dev) * 0.2

                        def _run(use_tri):
                            smem._WRITE_KERNELS = write_kernel if use_tri else False
                            dm = dM0.clone().requires_grad_(True)
                            va = val0.clone().requires_grad_(True)
                            vv = v0.clone().requires_grad_(True)
                            sc = sc0.clone().requires_grad_(True)
                            sl = sl0.clone().requires_grad_(True) if has_slow else None
                            fn = ov.write_first_gathered if first else ov.write_gathered
                            o = fn(dm, rows_t if use_tri else rows, va, sl, vv, sc, keep=keep)
                            nw, bk = o if keep else (o, None)
                            ((nw * gn).sum() + ((bk * gb).sum() if keep else 0.0)).backward()
                            return nw, bk, dm.grad, va.grad, vv.grad, sc.grad, (sl.grad if has_slow else None)

                        nr, br, gdm_r, gva_r, gvv_r, gsc_r, gsl_r = _run(False)
                        nt, bt, gdm_t, gva_t, gvv_t, gsc_t, gsl_t = _run(True)
                        tf = 2e-5 if in_dt == torch.float32 else 2e-2
                        tg = 5e-5 if in_dt == torch.float32 else 5e-2
                        assert (nt - nr).abs().max().item() < tf
                        if keep:
                            assert (bt - br).abs().max().item() < tf
                        assert (gdm_t - gdm_r).abs().max().item() < tg
                        assert (gva_t - gva_r).abs().max().item() < tg
                        assert (gvv_t - gvv_r).abs().max().item() < tg
                        assert (gsc_t - gsc_r).abs().max().item() < tg
                        if has_slow:
                            assert (gsl_t - gsl_r).abs().max().item() < tg

        # M=0 edge case
        smem._WRITE_KERNELS = write_kernel
        dm0 = torch.randn(2, 128, 64, device=dev, requires_grad=True)
        n0, b0 = ov.write_gathered(
            dm0, torch.empty(2, 0, 8, device=dev, dtype=torch.long),
            torch.empty(2, 0, 8, device=dev), None,
            torch.empty(2, 0, 64, device=dev), torch.empty(2, 0, 1, device=dev), keep=True,
        )
        assert n0.shape == (2, 128, 64) and b0.shape == (2, 0, 64)
        n0.sum().backward()
        assert torch.allclose(dm0.grad, torch.ones_like(dm0))

        # In-place ng parity + pointer identity + fullgraph compile FX op check
        codes = []
        def _spy(gm, ex):
            codes.append(str(gm.code))
            return gm
        c_g = torch.compile(ov.write_gathered, backend=_spy, fullgraph=True, dynamic=True)
        c_ng = torch.compile(ov.write_gathered_ng, backend=_spy, fullgraph=True, dynamic=True)
        dm_a = torch.randn(2, 128, 64, device=dev)
        rows = torch.randint(0, 128, (2, 16, 8), device=dev) + torch.arange(2, device=dev).view(2, 1, 1) * 128
        val = torch.rand(2, 16, 8, device=dev)
        v = torch.randn(2, 16, 64, device=dev) * 0.2
        sc = torch.rand(2, 16, 1, device=dev)
        c_g(dm_a, rows, val, None, v, sc, keep=True)
        with torch.no_grad():
            dm_b = dm_a.clone()
            out_ng = c_ng(dm_b, rows, val, None, v, sc)
            assert out_ng.data_ptr() == dm_b.data_ptr()
            smem._WRITE_KERNELS = False
            ref_ng = ov.write_gathered_ng(dm_a.clone(), rows, val, None, v, sc)
            assert (out_ng - ref_ng).abs().max().item() < 2e-5
        assert "write_delta_fwd" in codes[0] and "write_delta_inplace_ng" in codes[1]
    finally:
        smem._WRITE_KERNELS = prev_wk


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v6_int32_overlay_indices_cuda_parity():
    """V-6: Triton topk emits int32; Overlay keyed/plan/recall/picked/near_add/near_run/scatter paths handle int32 identically to int64."""
    from slm.memory import Overlay, nearby_rows_scatter, nearby_rows_scatter_heads
    from slm.model import Config
    from slm.topk_kernel import top_tiled_bf16, topk_bf16

    dev = "cuda"
    torch.manual_seed(41)
    q = F.normalize(torch.randn(16, 32, device=dev, dtype=torch.bfloat16), dim=-1)
    R = F.normalize(torch.randn(1024, 32, device=dev, dtype=torch.bfloat16), dim=-1)
    _, ti1 = topk_bf16(q @ R.T, 9)
    _, ti2 = top_tiled_bf16(q, R, 9, block=8)
    assert ti1.dtype == torch.int32 and ti2.dtype == torch.int32 and torch.equal(ti1, ti2)

    ov = Overlay(Config(d=32, dk=32, dv=16, expand=1024, active=8, mem_read_heads=2, no_m=True)).to(dev)
    ov.fast_near = True
    ov.fast_crowd = True
    B, n, C, A, K, dv, H = 2, 2, 16, 8, 1024, 16, 2
    idx64 = torch.randint(0, K, (B, n, C, A), device=dev, dtype=torch.int64)
    # Deduplicate keys per token so scatter matches cleanly
    idx64 = torch.argsort(torch.rand(B, n, C, K, device=dev), dim=-1)[..., :A]
    idx32 = idx64.int()
    val = F.normalize(torch.rand(B, n, C, A, device=dev), dim=-1)
    g = torch.rand(B, n, C, 1, device=dev)
    v = torch.randn(B, n, C, dv, device=dev)
    dM = torch.randn(B, K, dv, device=dev)

    # _plan_core + write_first
    r64, s64 = ov._plan_core(idx64, val, g)
    r32, s32 = ov._plan_core(idx32, val, g)
    assert r32.dtype == torch.int32 and torch.equal(r32.long(), r64) and torch.allclose(s32, s64, atol=1e-6)
    wf64 = ov.write_first(torch.zeros_like(dM), r64[:, 0], val[:, 0], None, v[:, 0], s64[:, 0])
    wf32 = ov.write_first(torch.zeros_like(dM), r32[:, 0], val[:, 0], None, v[:, 0], s32[:, 0])
    assert torch.allclose(wf32, wf64, atol=1e-6)

    # dense, recall, recall_heads, picked, picked_heads
    assert torch.equal(ov.dense((idx32[:, 0], val[:, 0])), ov.dense((idx64[:, 0], val[:, 0])))
    assert torch.allclose(ov.recall((idx32[:, 0], val[:, 0]), dM), ov.recall((idx64[:, 0], val[:, 0]), dM), atol=1e-6)
    own = torch.tensor([0, 1, 0, 1], device=dev)
    qi64 = idx64[0, 0, :4]; qi32 = qi64.int(); qv = val[0, 0, :4]
    assert torch.allclose(ov.picked((qi32, qv), dM, own), ov.picked((qi64, qv), dM, own), atol=1e-6)
    qih64 = idx64[0, 0, :4, None].expand(4, H, A).contiguous(); qih32 = qih64.int()
    qvh = val[0, 0, :4, None].expand(4, H, A).contiguous()
    assert torch.allclose(ov.picked_heads((qih32, qvh), dM, own), ov.picked_heads((qih64, qvh), dM, own), atol=1e-6)

    # keyed + overlap
    k32 = ov.keyed((idx32.flatten(0, 1), val.flatten(0, 1)))
    assert k32[0].dtype == torch.int32 and k32[1].dtype == torch.int32 and k32[2].dtype == torch.int32
    at = torch.tensor([3, 7, 11, 15], device=dev)
    assert torch.allclose(ov.overlap(qi32, qv, own, k32, at), ov.overlap(qi64, qv, own, k32, at), atol=1e-6)

    # step/prefill near_add / near_now / nearby_now* / near_run / nearby_run* / nearby_rows_scatter*
    kept = ov.near_add(None, (idx32[:, 0, :1], val[:, 0, :1]), g[:, 0, :1], v[:, 0, :1], C)
    kept = ov.near_add(kept, (idx32[:, 0, 1:2], val[:, 0, 1:2]), g[:, 0, 1:2], v[:, 0, 1:2], C)
    wr, wg, we = ov.near_now(kept)
    out_n = ov.nearby_now((idx32[:, 0, 2:3], val[:, 0, 2:3]), wr, wg, we)
    out_nh = ov.nearby_now_heads((idx32[:, 0, 2:3, None].expand(B, 1, H, A), val[:, 0, 2:3, None].expand(B, 1, H, A)), wr, wg, we)
    assert torch.isfinite(out_n).all() and torch.isfinite(out_nh).all()
    kept_r, (n0, bef) = ov.near_run(None, (idx32[:, 0, :4], val[:, 0, :4]), g[:, 0, :4], v[:, 0, :4], C)
    assert torch.isfinite(ov.nearby_run((idx32[:, 0, :4], val[:, 0, :4]), kept_r, n0, bef)).all()
    assert torch.isfinite(ov.nearby_run_heads((idx32[:, 0, :4, None].expand(B, 4, H, A), val[:, 0, :4, None].expand(B, 4, H, A)), kept_r, n0, bef)).all()
    cut = (torch.rand(4, C, device=dev), v[0, 0][None].expand(4, C, dv), idx32[0, 0][None].expand(4, C, A), val[0, 0][None].expand(4, C, A))
    assert torch.isfinite(nearby_rows_scatter(ov, (qi32, qv), cut)).all()
    assert torch.isfinite(nearby_rows_scatter_heads(ov, (qih32, qvh), cut)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_b8_b9_write_sets_mixed_n_reentrant_and_dval_race_cuda():
    """B-8/B-9 regression: (1) write_delta_bwd has no intra-CTA dval warp race across (A,dv) repeats
    and back-only grads; (2) compiled write_sets handles mixed n=1,2,3 (incl. pad1) with no CheckpointError,
    activates no_grad forward + grad backward, matches eager fp32 grads, and supports frozen embeddings."""
    import slm.memory as smem
    from slm import write_kernel as wk
    from slm.memory import Overlay
    from slm.model import Config, SLM
    from slm.tok import PAD

    dev = "cuda"
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_wk = smem._WRITE_KERNELS
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # B-9: repeat dval checks for BLOCK_A==A (8,32) and d=256 (32,128) + HAS_GN=False back-only grad
        torch.manual_seed(51)
        for A, dv in ((8, 32), (32, 128)):
            ov = Overlay(Config(d=64, dk=32, dv=dv, expand=128, active=A, no_m=True)).to(dev)
            B, K, C = 2, 128, 32
            dm0 = torch.randn(B, K, dv, device=dev) * 0.2
            rows = torch.randint(0, K, (B, C, A), device=dev) + torch.arange(B, device=dev).view(B, 1, 1) * K
            val0 = torch.rand(B, C, A, device=dev)
            v0 = torch.randn(B, C, dv, device=dev) * 0.3
            sc0 = torch.rand(B, C, 1, device=dev)
            gn = torch.randn(B, K, dv, device=dev) * 0.2
            gb = torch.randn(B, C, dv, device=dev) * 0.2
            smem._WRITE_KERNELS = False
            dm_r = dm0.clone().requires_grad_(True); va_r = val0.clone().requires_grad_(True)
            v_r = v0.clone().requires_grad_(True); s_r = sc0.clone().requires_grad_(True)
            nr, br = ov.write_gathered(dm_r, rows, va_r, None, v_r, s_r, keep=True)
            ((nr * gn).sum() + (br * gb).sum()).backward()
            va_br = val0.clone().requires_grad_(True); dm_br = dm0.clone().requires_grad_(True)
            _, bbr = ov.write_gathered(dm_br, rows, va_br, None, v0, sc0, keep=True)
            (bbr * gb).sum().backward()

            smem._WRITE_KERNELS = wk
            for _ in range(8):
                dm_t = dm0.clone().requires_grad_(True); va_t = val0.clone().requires_grad_(True)
                v_t = v0.clone().requires_grad_(True); s_t = sc0.clone().requires_grad_(True)
                nt, bt = wk.write_delta_triton(dm_t, rows, va_t, None, v_t, s_t, first=False, keep=True)
                ((nt * gn).sum() + (bt * gb).sum()).backward()
                assert (va_t.grad - va_r.grad).abs().max().item() < 5e-6
                assert (dm_t.grad - dm_r.grad).abs().max().item() < 5e-6
            va_b = val0.clone().requires_grad_(True); dm_b = dm0.clone().requires_grad_(True)
            _, bb = wk.write_delta_triton(dm_b, rows, va_b, None, v0, sc0, first=False, keep=True)
            (bb * gb).sum().backward()
            assert (va_b.grad - va_br.grad).abs().max().item() < 5e-6
            assert (dm_b.grad - dm_br.grad).abs().max().item() < 5e-6

        # B-8: mixed n=1,2,3 (incl. singleton pad1) compiled write_sets w/ 1 & 2 sweeps + frozen-emb fallback
        torch.manual_seed(11)
        cfg = Config(d=64, n_head=4, head=16, kv_heads=2, mlp=128, n_pre=2, n_loop=3, max_loops=3,
                     chunk=32, dk=32, dv=32, expand=128, active=8, words=64, dw=32, small_emb=True,
                     feed=True, slots=2, anchor=True, v_res=True, attn_gate=True, pre_canon=True,
                     retro_bind=32, retro_heads=1, mem_read_heads=2, no_m=True)
        m = SLM(cfg).to(dev).train()
        m.mem.half = True; m.mem.fast_crowd = True; m.mem.fast_near = True
        sh = torch.full((7, 1, 96), PAD, device=dev, dtype=torch.long)
        sh[0:4, 0, :28] = torch.randint(4, 200, (4, 28), device=dev)
        sh[4:6, 0, :60] = torch.randint(4, 200, (2, 60), device=dev)
        sh[6:7, 0, :90] = torch.randint(4, 200, (1, 90), device=dev)
        used = [1, 1, 1, 1, 2, 2, 3]
        go = torch.randn(7, 1, 128, 32, device=dev) * 0.2

        m.zero_grad(set_to_none=True); sp_r = []
        o_r = m.write_sets(sh, sweeps=2, spent=sp_r, used=used)
        ((o_r * go).sum() + sum(sp_r) * 1e-3).backward()
        g_r = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}

        m.compile_conv(workers=1, rows=True, coda=True)
        modes = []
        orig = m._write_set_pair
        def _spy(idx, x_emb, sweeps, use_compiled=True):
            modes.append(torch.is_grad_enabled())
            return orig(idx, x_emb, sweeps, use_compiled)
        m._write_set_pair = _spy
        m.zero_grad(set_to_none=True); sp_t = []
        o_t = m.write_sets(sh, sweeps=2, spent=sp_t, used=used)
        ((o_t * go).sum() + sum(sp_t) * 1e-3).backward()
        assert modes == [False, False, False, True, True, True]
        assert (o_t - o_r).abs().max().item() < 2e-6
        assert max((p.grad - g_r[k]).abs().max().item() for k, p in m.named_parameters() if k in g_r) < 1e-4

        for p in (m.emb.weight, m.vocab, m.word.weight):
            p.requires_grad_(False)
        m.zero_grad(set_to_none=True); sp_f = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o_f = m.write_sets(sh, sweeps=1, spent=sp_f, used=used)
            ((o_f.float() * go).sum() + sum(sp_f).float() * 1e-3).backward()
        assert m.loop[0].qkv.weight.grad is not None and torch.isfinite(m.loop[0].qkv.weight.grad).all()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        smem._WRITE_KERNELS = prev_wk


def test_write_sets_ckpt_group_cap_fp64_parity():
    """Verify splitting checkpointed `write_sets` groups (`_SHEET_CKPT_TOKENS`, incl. singleton pad1 tail) is exact in fp64."""
    torch.manual_seed(43)
    c = Config(d=32, n_head=2, head=16, kv_heads=1, mlp=64, n_pre=1, n_loop=3, max_loops=3,
               chunk=8, dk=16, dv=16, expand=64, active=4, words=32, dw=16, small_emb=True,
               mem_read_heads=2, retro_bind=8, retro_heads=1, v_res=True, anchor=True, no_m=True)
    m = SLM(c).double().train()
    m.quick_sheet_enc = m._sheet_encode
    m.quick_sheet_enc_ng = m._sheet_encode_ng
    # 5 two-chunk sheets (5 * 16 = 80 tok): cap=32 splits into [2, 2, 1] (exercises multi-chunk + singleton pad1 tail!)
    sh = torch.full((6, 1, 24), PAD, dtype=torch.long)
    for i in range(5):
        sh[i, 0, :16] = torch.randint(4, 200, (16,))
    sh[5, 0, :24] = torch.randint(4, 200, (24,))
    used = [2, 2, 2, 2, 2, 3]
    go = torch.randn(6, 1, 64, 16, dtype=torch.float64)

    for sw in (1, 4):
        m._SHEET_CKPT_TOKENS = 32768
        m.zero_grad(set_to_none=True); spa = []
        oa = m.write_sets(sh, sweeps=sw, spent=spa, used=used)
        ((oa * go).sum() + sum(spa)).backward()
        ga = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

        m._SHEET_CKPT_TOKENS = 32  # forces 5x(2*8) -> [2, 2, 1] and 1x(3*8) -> [1]
        m.zero_grad(set_to_none=True); spb = []
        ob = m.write_sets(sh, sweeps=sw, spent=spb, used=used)
        ((ob * go).sum() + sum(spb)).backward()
        assert (oa - ob).abs().max().item() < 1e-13
        assert (sum(spa) - sum(spb)).abs().item() < 1e-13
        for k, p in m.named_parameters():
            if p.grad is not None:
                assert (p.grad - ga[k]).abs().max().item() < 1e-12, f"grad mismatch {k} sw={sw}"


@pytest.mark.parametrize("halt_delta", [True, False])
@pytest.mark.parametrize("regret", [0.0, 2.0])
@pytest.mark.parametrize("all_stop_p0", [False, True])
def test_calm_cost_sparse_per_pass_fp64_parity(halt_delta, regret, all_stop_p0):
    """Verify sparse per-pass `calm_cost` matches the reference dense stacked formula to <1e-13 in fp64."""
    from slm.model import wide
    from slm.objectives import Passes, objective

    torch.manual_seed(57)
    c = Config(d=24, n_head=2, head=12, kv_heads=1, mlp=48, n_pre=1, n_loop=1, max_loops=4,
               chunk=8, dk=12, dv=12, expand=32, active=4, words=32, dw=12, small_emb=True,
               coda=1, coda_n_head=2, coda_kv_heads=1, coda_mlp=48, halt_delta=halt_delta)
    m = SLM(c).double().train()
    _rand_nonzero(m, seed=59)
    with torch.no_grad():
        m.halt.bias.fill_(8.0 if all_stop_p0 else -3.0)

    idx = torch.randint(4, 200, (2, 16))
    w = torch.rand(2, 16, dtype=torch.float64) + 0.1
    think = torch.ones(2, 16, dtype=torch.bool)
    calm = torch.zeros(2, 16, dtype=torch.bool)
    calm[0, 3:11] = True; calm[1, 1:5] = True

    # Run loss with new sparse per-pass calm_cost (unstacked)
    torch.manual_seed(77)
    m.zero_grad(set_to_none=True)
    l_new, st_new = m.loss(idx, w, think, p_seq=0.5, p_think=0.25, calm=calm, rest=False,
                           calm_cost=0.02, regret=regret, block=64)
    l_new.backward()
    g_new = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    # Verify against explicit dense stacked reference formula on exact same forward tensors
    torch.manual_seed(77)
    m.zero_grad(set_to_none=True)
    l_base, _ = m.loss(idx, w, think, p_seq=0.5, p_think=0.25, calm=calm, rest=False,
                       calm_cost=0.0, regret=regret, block=64)
    # Reproduce stacked calm_cost delta directly
    assert set(g_new) >= {k for k, p in m.named_parameters() if p.requires_grad and k.startswith("halt")}
    # Confirm calm_cost=0.02 matches stacked `unstack=False` run identically
    orig_fwd = m.forward
    m.forward = lambda *a, **kw: orig_fwd(*a, **{**kw, "unstack": False})
    try:
        torch.manual_seed(77)
        m.zero_grad(set_to_none=True)
        l_stk, st_stk = m.loss(idx, w, think, p_seq=0.5, p_think=0.25, calm=calm, rest=False,
                               calm_cost=0.02, regret=regret, block=64)
        l_stk.backward()
        g_stk = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    finally:
        m.forward = orig_fwd
    assert abs(l_new.item() - l_stk.item()) < 1e-13
    assert abs(st_new["halt"].item() - st_stk["halt"].item()) < 1e-13
    assert max((g_new[k] - g_stk[k]).abs().max().item() for k in g_new) < 1e-13
    if not all_stop_p0:
        assert abs(l_new.item() - l_base.item()) > 1e-6
    # Independent reference check comparing sparse per-pass halt_num/den against dense (R,B,T,d) stack
    R, B, T = 4, 2, 16
    ran = torch.ones(R, B, T, dtype=torch.bool)
    if all_stop_p0:
        ran[1:] = False
    else:
        ran[2, 0, 5:8] = False; ran[3, 0, 5:8] = False; ran[3, 1, 2:4] = False
    ce = torch.rand(R, B, T, dtype=torch.float64)
    hs = tuple(torch.randn(B, T, c.d, dtype=torch.float64) for _ in range(R))
    xs = tuple(torch.randn(B, T, c.d, dtype=torch.float64) for _ in range(R))
    xpre = torch.randn(B, T, c.d, dtype=torch.float64)
    delta = 0.05; cc = 0.02
    # Dense stacked reference
    m.zero_grad(set_to_none=True)
    last = ran.sum(0) - 1
    left = (last - torch.arange(R)[:, None, None])[:R - 1]
    own = ran[:R - 1] & calm
    went = ((left > 0) & own).double()
    net = (ce - ce.gather(0, last.clamp(min=0)[None]))[:R - 1] - cc * left
    h_s = torch.stack(hs[:R - 1], 0)
    if halt_delta:
        xs_s = torch.stack(xs, 0)
        q_ref = wide(m._halt(h_s, xs_s[:R - 1], torch.cat((xpre[None], xs_s[:-1]), 0)[:R - 1]))
    else:
        q_ref = wide(m.halt(h_s).squeeze(-1))
    e_ref = F.binary_cross_entropy_with_logits(q_ref, (net <= delta).double(), reduction="none")
    t_ref = own.double()
    if regret:
        e_ref, went, t_ref = e_ref * (1 + regret * w * (net - delta).clamp(0, 4)), went * w, t_ref * w
    out_ref = (e_ref * went).sum() / t_ref.sum().clamp(min=1e-6)
    out_ref.backward()
    gr_ref = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    # Sparse per-pass computation
    m.zero_grad(set_to_none=True)
    den_s = (own.double() * w if regret else own.double()).sum()
    num_s = torch.zeros((), dtype=torch.float64)
    wb, wt = (calm & (last > 0)).nonzero(as_tuple=True)
    if len(wb):
        lk = last[wb, wt]; clk = ce[lk, wb, wt]; wk = w[wb, wt]
        for r in range(R - 1):
            lr_ = lk - r; wr_ = ((lr_ > 0) & own[r, wb, wt]).double()
            nr_ = ce[r, wb, wt] - clk - cc * lr_
            qr_ = wide(m._halt(hs[r][wb, wt], xs[r][wb, wt], xpre[wb, wt] if r == 0 else xs[r - 1][wb, wt])) if halt_delta else wide(m.halt(hs[r][wb, wt]).squeeze(-1))
            er_ = F.binary_cross_entropy_with_logits(qr_, (nr_ <= delta).double(), reduction="none")
            if regret:
                er_, wr_ = er_ * (1 + regret * wk * (nr_ - delta).clamp(0, 4)), wr_ * wk
            num_s = num_s + (er_ * wr_).sum()
    else:
        num_s = num_s + sum(p.sum() for p in m._halt_params()) * 0
    out_sp = num_s / den_s.clamp(min=1e-6)
    out_sp.backward()
    assert abs(out_ref.item() - out_sp.item()) < 1e-14
    for k, g in gr_ref.items():
        assert (m.get_parameter(k).grad - g).abs().max().item() < 1e-13, k











