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
    m.quick_pass0_halt = wrap(m._pass0_halt, fullgraph=True, dynamic=True)
    m.quick_halt_only = wrap(m._halt, fullgraph=True, dynamic=True)
    m.quick_rows_full = wrap(m._rows_step_full, dynamic=True)
    m.quick_kv0 = wrap(m._win_kv0, fullgraph=True, dynamic=True)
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
    assert torch.equal(sc.gather(1, ti), tv)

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

