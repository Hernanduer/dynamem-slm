"""Parity, lifecycle, and execution-coverage tests for the unfused-op & CG speedups (`68f5836` + Astra review fixes):
  1. `top_tiled_fp32` (`slm::top_tiled_fp32_i32`) across `N` below AND above `block=2048` (`64, 512, 2049, 4097`).
  2. `one_back` (`Loaded.with_shared` / `shared_sets`) + `shared_feeds` with TRUE `(K, 3)` `fed_rows` / shifted `far`
     metadata AND instrumentation asserting `_thin_go`, `_two_up` (1-pair), and `_fed_rows` actually execute.
  3. `rows_sdpa_shared` multi-pass FP32 `dkv` accumulator for `rows_sdpa_indexed`.
  4. `BucketRegistry` partial-`autograd.grad` isolation (zero double-counting across `_Shared`, `_SharedRowsKV`,
     `_SharedThinKV`, `_SpanShared`) + abandoned-multipass GC leak test for `thin_sdpa_frozen_shared`.
  5. `PreLoopBeyondCGPool` strict FP32 IEEE parity (exact loss + grads) with ONE model reused across batches AND
     growing `u_cap` (`4096 -> 24576`), plus stale-generation rejection & parameter-replacement invalidation.
  6. `thin_sdpa_frozen_shared` bit-exact FP32 parity across `use_ckpt × same_bt/shrink_bt`.
  7. `SLM.forward` bounds safety for `points=None` with long thoughts + `fed_rows`, and `SLM.is_compiled()` D293 guard.
"""
import copy
import gc
import pytest
import torch

from slm import memory as smem
from slm.model import ASST, Config, SLM, USER


def _pre_cfg(**over):
    kw = dict(
        vocab=272, d=64, n_head=4, head=16, kv_heads=4, mlp=128, loop_mlp=128, coda_mlp=128,
        n_pre=2, n_loop=3, chunk=16, max_loops=4, cap=10, dk=32, dv=32, expand=128, active=8,
        near=False, mem_pre_loop=True, coda=1, coda_n_head=4, coda_kv_heads=4,
        feed=True, slots=2, point=16, ahead=True, nowhere=True,
        point_mid=True, point_ctx=True, point_pos=True, point_pos_cap=1.5, point_span=True,
        point_span_mono=True, point_vis=True, aim_mlp=32,
        qk_norm=True, v_res=True, pre_canon=True, anchor=True,
        lanes=4, lane_k=2, simple_hc=True, pass_attn=16, pass_attn_heads=2, loopback=True,
        step_gate=16, step_gate_dx=True, halt_delta=True, mem_gate=True,
        loop_mid_kv=True, attn_gate=True, mem_read_heads=2, retro_bind=16, retro_heads=1,
        lex_ent=64, set_decay=0.08, fed_once=True, no_m=True,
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
        m.halt.bias.fill_(0.4)


def _make_sparse_task_batch(B, T, slots, n_sheets, dev, dtype=torch.float32, chunk=8, max_loops=4,
                            active_positions=None, include_points=True, load_at_override=None):
    """Build a realistic sparse task batch matching `slm.data.fed` / `slm.data.afar` contracts:
    - Starts in `USER` turn (`fed_next(idx) == True` everywhere except the sparse `ASST` target positions),
      so `thin_fed` density guard actually fires (`_thin_go` runs instead of dense fallback).
    - `fed_rows` is `(K, 3)` on CPU (`(b, pass, t_says)` with `t_says = t_target - 1`).
    - `far` is `(K, 2)` (`(b, t_says)`) for chains with `>= max_loops` steps.
    """
    idx = torch.randint(10, 80, (B, T), device=dev)
    idx[:, 0] = USER
    w = torch.ones(B, T, device=dev, dtype=dtype)
    think = torch.zeros(B, T, device=dev, dtype=torch.bool)
    thoughts = torch.full((B, 7, slots, T), -1, dtype=torch.long, device=dev)
    points = torch.full((B, 7, 2, T), -1, dtype=torch.long, device=dev) if include_points else None

    if active_positions is None:
        active_positions = []
        for bi in range(B):
            t0 = min(T - 2, max(2, chunk + 2))
            active_positions.append((bi, t0, 6))
            if T >= 3 * chunk:
                t1 = min(T - 2, 2 * chunk + 2)
                active_positions.append((bi, t1, 7))

    for bi, t_tgt, n_steps in active_positions:
        # Mark single ASST token at t_tgt - 1 so `fed_next` is False at t_tgt - 1 and True elsewhere
        idx[bi, t_tgt - 1] = ASST
        if t_tgt < T:
            idx[bi, t_tgt] = USER
        think[bi, t_tgt - 1] = True
        thoughts[bi, :n_steps, 0, t_tgt] = 15 + bi
        if slots > 1:
            thoughts[bi, :n_steps, 1, t_tgt] = 25 + bi
        if points is not None:
            p0 = max(0, t_tgt - 4)
            p1 = max(p0, t_tgt - 2)
            points[bi, :n_steps, 0, t_tgt] = p0
            points[bi, :n_steps, 1, t_tgt] = p1

    sheets = torch.randint(10, 80, (B, n_sheets, chunk), device=dev) if n_sheets > 0 else None
    load_at = load_at_override
    if n_sheets > 0 and load_at is None:
        # Place sheets at the start of the chunks containing `active_positions` so `Loaded.pairs` is non-empty!
        la = torch.full((B, n_sheets), -1, dtype=torch.long, device=dev)
        per_b = [[] for _ in range(B)]
        for bi, t_tgt, _ in active_positions:
            c0 = ((t_tgt - 1) // chunk) * chunk
            if c0 not in per_b[bi]:
                per_b[bi].append(c0)
        for bi in range(B):
            cands = per_b[bi] or [0]
            for s in range(n_sheets):
                la[bi, s] = cands[s % len(cands)]
        load_at = la

    t_cpu = thoughts.cpu()
    if points is not None:
        p_cpu = points.cpu()
        fed_rows = ((t_cpu[..., 1:] >= 0).any(2) | (p_cpu[:, :, 0, 1:] >= 0)).nonzero()
        point_rows = (p_cpu[:, :, 0, 1:] != -1).nonzero().to(dev)
    else:
        fed_rows = (t_cpu[..., 1:] >= 0).any(2).nonzero()
        point_rows = None
    far_rows = (t_cpu[:, max_loops - 1, 0, 1:] >= 0).nonzero()
    far = far_rows.to(dev) if len(far_rows) else None

    return dict(
        idx=idx, weight=w, think=think, sheets=sheets, load_at=load_at,
        thoughts=thoughts, points=points, point_rows=point_rows,
        far=far, fed_rows=fed_rows, p_seq=1.0, p_think=1.0, p_chain=1.0,
    )


# ---------------------------------------------------------------------------
# Fix 1: Row-tiled FP32 Triton Top-K (`top_tiled_fp32`) across <= and > block=2048
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("N", [64, 512, 2049, 4097])
def test_top_tiled_fp32_fwd_bwd_parity(N):
    from slm.topk_kernel import can_triton_top_tiled_fp32, can_triton_topk_fp32, top_tiled_fp32

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(101 + N)
        D, K, A = 160, 8192, 32
        q0 = torch.nn.functional.normalize(torch.randn(N, D, device="cuda", dtype=torch.float32), dim=-1)
        R0 = torch.nn.functional.normalize(torch.randn(K, D, device="cuda", dtype=torch.float32), dim=-1)

        assert can_triton_top_tiled_fp32(q0, R0, A)
        assert can_triton_topk_fp32(torch.empty((N, K), device="cuda", dtype=torch.float32), A)

        q_ref = q0.detach().clone().requires_grad_(True)
        R_ref = R0.detach().clone().requires_grad_(True)
        val_r, idx_r = (q_ref @ R_ref.T).topk(A, dim=-1)
        wt_r = torch.softmax(val_r, dim=-1)
        g_w = torch.randn_like(wt_r)
        (wt_r * g_w).sum().backward()

        # 1. Direct `top_tiled_fp32` op with explicit `block=2048` (N=2049, 4097 exercise multi-tile loop)
        val_f, idx_f = top_tiled_fp32(q0, R0, A, block=2048)
        assert idx_f.dtype == torch.int32
        dense_r = torch.zeros(N, K, device="cuda", dtype=torch.float32).scatter(1, idx_r, val_r)
        dense_f = torch.zeros(N, K, device="cuda", dtype=torch.float32).scatter(1, idx_f.long(), val_f)
        assert (dense_r - dense_f).abs().max().item() < 2e-6

        # 2. Full autograd through `smem._Top` (dispatches to `top_tiled_fp32` on FP32 CUDA)
        assert smem._topk_kernels() is not None
        q_k = q0.detach().clone().requires_grad_(True)
        R_k = R0.detach().clone().requires_grad_(True)
        val_k, idx_k = smem._Top.apply(q_k, R_k, A)
        assert idx_k.dtype == torch.int32
        dense_k = torch.zeros(N, K, device="cuda", dtype=torch.float32).scatter(1, idx_k.long(), val_k)
        assert (dense_r - dense_k).abs().max().item() < 2e-6

        gw_dense = torch.zeros(N, K, device="cuda", dtype=torch.float32).scatter(1, idx_r, g_w)
        g_wk = gw_dense.gather(1, idx_k.long())
        wt_k = torch.softmax(val_k, dim=-1)
        (wt_k * g_wk).sum().backward()

        assert (q_ref.grad - q_k.grad).abs().max().item() < 5e-6
        assert R_k.grad is None
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# Fix 2 & Fix 4: `Loaded.compact` `one_back` (`shared_sets`) + `shared_feeds`
# WITH branch-execution assertions proving `_thin_go`, `_two_up`, `_fed_rows` fire!
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_sheets", [1, 2])
@pytest.mark.parametrize("read_h", [1, 2])
def test_loaded_compact_and_shared_feeds_one_back_parity_cpu(n_sheets, read_h):
    """Exact fp64 parity of `one_back=True` vs `one_back=False` with verified `_thin_go` & `_fed_rows` execution."""
    torch.manual_seed(303 + n_sheets * 7 + read_h)
    m_base = SLM(_pre_cfg(mem_read_heads=read_h, chunk=8)).double().train()
    _init_nontrivial(m_base)
    # 2 sparse active positions across 2x32=64 tokens (~3% active -> guaranteed `_thin_go`!)
    batch = _make_sparse_task_batch(
        B=2, T=32, slots=m_base.c.slots, n_sheets=n_sheets, dev=torch.device("cpu"),
        dtype=torch.float64, chunk=8, max_loops=m_base.c.max_loops,
        active_positions=[(0, 10, 6), (1, 18, 6)],
    )

    outs = {}
    for one_back in (False, True):
        m = copy.deepcopy(m_base)
        m.mem.one_back = one_back
        m.alone = 0.0
        m.alone_fed = 0.0
        m.thin_fed = True
        m.thin_once = True
        m.thin_mlp = True
        counts = {"thin_go": 0, "fed_rows": 0}
        orig_thin_go = m._thin_go
        orig_thin_compact = m._thin_go_compact
        orig_fed_rows = m._fed_rows
        orig_fed_k = m._fed_into_k
        def _wrap_thin(*a, _orig=orig_thin_go, _c=counts, **kw):
            _c["thin_go"] += 1
            return _orig(*a, **kw)
        def _wrap_thin_c(*a, _orig=orig_thin_compact, _c=counts, **kw):
            _c["thin_go"] += 1
            return _orig(*a, **kw)
        def _wrap_fed(*a, _orig=orig_fed_rows, _c=counts, **kw):
            _c["fed_rows"] += 1
            return _orig(*a, **kw)
        def _wrap_fed_k(*a, _orig=orig_fed_k, _c=counts, **kw):
            _c["fed_rows"] += 1
            return _orig(*a, **kw)
        m._thin_go = _wrap_thin
        m._thin_go_compact = _wrap_thin_c
        m._fed_rows = _wrap_fed
        m._fed_into_k = _wrap_fed_k
        m.zero_grad(set_to_none=True)
        torch.manual_seed(999)
        loss, _ = m.loss(**batch)
        loss.backward()
        assert counts["thin_go"] >= 3, f"expected _thin_go to fire >= 3 times, got {counts}"
        assert counts["fed_rows"] >= 3, f"expected _fed_rows to fire >= 3 times, got {counts}"
        outs[one_back] = (loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
        del loss, m
    gc.collect()
    assert len(smem._SHARED_BUCKETS) == 0

    l0, g0 = outs[False]
    l1, g1 = outs[True]
    assert abs(l0 - l1) < 1e-12
    assert set(g0.keys()) == set(g1.keys())
    for k in g0:
        assert (g0[k] - g1[k]).abs().max().item() < 1e-11, f"grad mismatch at {k}"


def test_loaded_single_pair_two_up_guard_cpu():
    """Verify `len(pk) == 1` in `_thin_go` ACTUALLY fires `_two_up` and cleanly disables `shared_sets`."""
    torch.manual_seed(404)
    m_base = SLM(_pre_cfg(mem_read_heads=2, chunk=8)).double().train()
    _init_nontrivial(m_base)
    # Exactly ONE active token at (b=0, t_says=9, chunk 1) with ONE sheet loaded at pos 8 (same chunk!) -> len(pk) == 1!
    batch = _make_sparse_task_batch(
        B=2, T=32, slots=m_base.c.slots, n_sheets=1, dev=torch.device("cpu"),
        dtype=torch.float64, chunk=8, max_loops=m_base.c.max_loops,
        active_positions=[(0, 10, 5)],
        load_at_override=torch.tensor([[8], [-1]]),
    )

    res = {}
    for one_back in (False, True):
        m = copy.deepcopy(m_base)
        m.mem.one_back = one_back
        m.alone = 0.0
        m.alone_fed = 0.0
        m.thin_fed = True
        m.thin_once = True
        m.thin_mlp = True
        counts = {"thin_go": 0, "two_up_1": 0}
        orig_thin_go = m._thin_go
        orig_thin_compact = m._thin_go_compact
        orig_two_up = m._two_up
        def _wrap_thin(*a, _orig=orig_thin_go, _c=counts, **kw):
            _c["thin_go"] += 1
            return _orig(*a, **kw)
        def _wrap_thin_c(*a, _orig=orig_thin_compact, _c=counts, **kw):
            _c["thin_go"] += 1
            return _orig(*a, **kw)
        def _wrap_two(compact, pk, pl, _orig=orig_two_up, _c=counts):
            if len(pk) == 1:
                _c["two_up_1"] += 1
            return _orig(compact, pk, pl)
        m._thin_go = _wrap_thin
        m._thin_go_compact = _wrap_thin_c
        m._two_up = _wrap_two
        torch.manual_seed(77)
        loss, _ = m.loss(**batch)
        loss.backward()
        assert counts["thin_go"] >= 3, f"expected _thin_go >= 3, got {counts}"
        assert counts["two_up_1"] >= 3, f"expected _two_up(len(pk)==1) >= 3, got {counts}"
        res[one_back] = (loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
        del loss, m
    gc.collect()
    assert len(smem._SHARED_BUCKETS) == 0
    assert abs(res[False][0] - res[True][0]) < 1e-12
    for k in res[False][1]:
        assert (res[False][1][k] - res[True][1][k]).abs().max().item() < 1e-11, f"mismatch @ {k}"


def test_fed_rows_points_none_long_thoughts_no_index_error_cpu():
    """Regression for `model.py:2905` IndexError when `fed_rows` has pass `r >= D-1` with `points=None`."""
    torch.manual_seed(405)
    m = SLM(_pre_cfg(mem_read_heads=2, chunk=8, max_loops=4, cap=8)).double().train()
    _init_nontrivial(m)
    m.mem.one_back = True
    batch = _make_sparse_task_batch(
        B=2, T=32, slots=m.c.slots, n_sheets=1, dev=torch.device("cpu"),
        dtype=torch.float64, chunk=8, max_loops=4,
        active_positions=[(0, 10, 6), (1, 18, 7)],
        include_points=False,
    )
    loss, _ = m.loss(**batch)
    loss.backward()
    assert torch.isfinite(loss)
    del loss, m
    gc.collect()
    assert len(smem._SHARED_BUCKETS) == 0


def test_is_compiled_d293_guard_cpu():
    """Verify `SLM.is_compiled(sig)` sees `quick_loop` under `mem_pre_loop=True` and invalidates on sig change."""
    m = SLM(_pre_cfg(mem_pre_loop=True, near=False))
    sig_a = (False, True, None, True, False, True)
    sig_b = (False, True, True, True, False, True)
    assert not m.is_compiled()
    assert not m.is_compiled(sig_a)
    m.quick_loop = object()
    m._compile_sig = sig_a
    assert m.quick is None and m.conv is None
    assert m.is_compiled()
    assert m.is_compiled(sig_a)
    assert not m.is_compiled(sig_b)


# ---------------------------------------------------------------------------
# Finding 1: Partial `autograd.grad(..., retain_graph=True)` zero contamination
# ---------------------------------------------------------------------------
def test_partial_autograd_shared_bag_no_contamination_cpu():
    """Repro of Astra Finding 1: partial `grad(out, val, retain_graph=True)` must NOT double-count into
    a subsequent `grad(out, table, retain_graph=True)`."""
    table = torch.tensor([[3.0], [5.0]], requires_grad=True)
    rows = torch.tensor([[0]])
    val = torch.tensor([[2.0]], requires_grad=True)
    tok = smem._Shared.apply(table)
    out = smem.Overlay.bag(rows, table, val, shared=tok).sum()

    g_val = torch.autograd.grad(out, val, retain_graph=True)[0]
    assert torch.allclose(g_val, torch.tensor([[3.0]]))
    g_tbl1 = torch.autograd.grad(out, table, retain_graph=True)[0]
    assert torch.allclose(g_tbl1, torch.tensor([[2.0], [0.0]])), f"contaminated table grad: {g_tbl1}"
    g_tbl2 = torch.autograd.grad(out, table)[0]
    assert torch.allclose(g_tbl2, torch.tensor([[2.0], [0.0]])), f"second table grad mismatch: {g_tbl2}"
    del out, tok
    gc.collect()
    assert len(smem._SHARED_BUCKETS) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_partial_autograd_cuda_buckets_no_contamination():
    """Verify partial `autograd.grad(..., retain_graph=True)` does NOT contaminate `_SharedRowsKV`,
    `_SharedThinKV`, or `_SpanShared`."""
    from slm import rows_sdpa_kernel as rsk, span_kernel as sk, thin_sdpa_kernel as tsk

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        dev = torch.device("cuda")
        torch.manual_seed(808)

        # 1. `_SharedRowsKV`
        K, U, C2, H, G, HD = 16, 128, 64, 4, 4, 32
        kv_u = torch.randn(U, G, 2 * HD, device=dev, dtype=torch.float32, requires_grad=True)
        q = torch.randn(K, H, HD, device=dev, dtype=torch.float32, requires_grad=True)
        nk = torch.randn(K, G, 2 * HD, device=dev, dtype=torch.float32, requires_grad=True)
        back = (torch.randint(0, U - C2 + 1, (K,), device=dev, dtype=torch.int32)[:, None]
                + torch.arange(C2, device=dev, dtype=torch.int32)[None, :]) % U
        tlim = torch.full((K,), C2 - 1, device=dev, dtype=torch.int32)
        bounds = torch.arange(K + 1, device=dev, dtype=torch.int32)
        wj = torch.arange(K, device=dev, dtype=torch.int32)
        ww = tlim.clone()
        sh_r = rsk.rows_sdpa_shared(kv_u)
        out_r = rsk.rows_sdpa_indexed(q, kv_u, back, nk, tlim, bounds, wj, ww, shared_kv=sh_r).square().sum()
        torch.autograd.grad(out_r, q, retain_graph=True)
        g_kv1 = torch.autograd.grad(out_r, kv_u, retain_graph=True)[0]
        g_kv2 = torch.autograd.grad(out_r, kv_u)[0]
        assert (g_kv1 - g_kv2).abs().max().item() < 1e-5
        del out_r, sh_r

        # 2. `_SharedThinKV`
        B, T, C = 2, 128, 64
        kv_base = torch.randn(B, G, T, 2 * HD, device=dev, dtype=torch.float32, requires_grad=True)
        b, t = (torch.rand(B, T, device=dev) < 0.2).nonzero(as_tuple=True)
        qt = torch.randn(len(b), H, HD, device=dev, dtype=torch.float32, requires_grad=True)
        kk = torch.randn(len(b), G, 2 * HD, device=dev, dtype=torch.float32, requires_grad=True)
        at, bnd = tsk.prepare_thin_sdpa_index(b, t, B, T, C)
        sh_t = tsk.thin_sdpa_shared(kv_base)
        out_t = tsk.thin_sdpa_frozen_shared(qt, kv_base, kk, b, t, C, at, bnd, sh_t).square().sum()
        torch.autograd.grad(out_t, qt, retain_graph=True)
        g_tb1 = torch.autograd.grad(out_t, kv_base, retain_graph=True)[0]
        g_tb2 = torch.autograd.grad(out_t, kv_base)[0]
        assert (g_tb1 - g_tb2).abs().max().item() == 0.0
        del out_t, sh_t

        # 3. `_SpanShared`
        place = torch.randn(2, 32, 32, device=dev, dtype=torch.float32, requires_grad=True)
        bs = torch.tensor([0, 1], device=dev)
        p0 = torch.tensor([2, 4], device=dev)
        p1 = torch.tensor([6, 9], device=dev)
        scale = torch.tensor(2.0, device=dev, requires_grad=True)
        sh_s = sk.shared(place)
        o0, o1, om = sk.span_read_shared(place, bs, p0, p1, sh_s)
        out_s = ((o0 + o1 + om) * scale).sum()
        torch.autograd.grad(out_s, scale, retain_graph=True)
        g_pl1 = torch.autograd.grad(out_s, place, retain_graph=True)[0]
        g_pl2 = torch.autograd.grad(out_s, place)[0]
        assert (g_pl1 - g_pl2).abs().max().item() < 1e-6
        del out_s, o0, o1, om, sh_s

        gc.collect()
        assert len(rsk._ROWS_KV_BUCKETS) == 0
        assert len(tsk._THIN_KV_BUCKETS) == 0
        assert len(sk._SPAN_BUCKETS) == 0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# Finding 2: Abandoned multipass thin-KV forward must NEVER leak buckets on GC
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_ckpt", [False, True])
def test_thin_sdpa_abandoned_multipass_no_leak(use_ckpt):
    """Repro of Astra Finding 2: dependent multipass forwards where pass 2's `kv_k` depends on pass 1's output
    must release `_THIN_KV_BUCKETS` on GC even when `.backward()` is never called."""
    from torch.utils.checkpoint import checkpoint as grad_ckpt
    from slm import thin_sdpa_kernel as tsk

    dev = torch.device("cuda")
    B, g, h, T, hd, C = 2, 2, 4, 128, 32, 64
    b, t = (torch.rand(B, T, device=dev) < 0.25).nonzero(as_tuple=True)
    at, bounds = tsk.prepare_thin_sdpa_index(b, t, B, T, C)
    K = len(b)
    proj = torch.randn(h * hd, g * 2 * hd, device=dev)

    def _abandoned_run(n_passes):
        kv_base = torch.randn(B, g, T, 2 * hd, device=dev, requires_grad=True)
        sh = tsk.thin_sdpa_shared(kv_base)
        kk = kv_base.transpose(1, 2)[b, t]
        for _ in range(n_passes):
            q = torch.randn(K, h, hd, device=dev, requires_grad=True)
            if use_ckpt:
                def _fn(q_, kb_, kk_, b_, t_, at_, bnd_, tok_, bid_):
                    return tsk.thin_sdpa_frozen_shared(q_, kb_, kk_, b_, t_, C, at_, bnd_, (tok_, bid_))
                out = grad_ckpt(_fn, q, kv_base, kk, b, t, at, bounds, sh[0], sh[1], use_reentrant=False)
            else:
                out = tsk.thin_sdpa_frozen_shared(q, kv_base, kk, b, t, C, at, bounds, sh)
            # Dependent pass-2 kv_k carrying autograd dependency on pass-1 output -> shared token!
            kk = (out.flatten(1) @ proj).view(K, g, 2 * hd)
        return None

    _abandoned_run(1)
    _abandoned_run(2)
    _abandoned_run(3)
    gc.collect()
    assert len(tsk._THIN_KV_BUCKETS) == 0, f"leaked thin KV buckets: {tsk._THIN_KV_BUCKETS}"


# ---------------------------------------------------------------------------
# Fix 3: `rows_sdpa_shared` multi-pass FP32 `dkv` accumulator
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("H,G,HD", [(8, 8, 64), (8, 4, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("head_major", [False, True])
def test_rows_sdpa_shared_multipass_parity(H, G, HD, dtype, head_major):
    from slm import rows_sdpa_kernel as rsk

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(505 + H + G + HD)
        dev = torch.device("cuda")
        K, U, C2, S = 48, 256, 128, 4
        if head_major:
            kv0 = torch.randn(G, U, 2 * HD, device=dev, dtype=dtype).transpose(0, 1)
        else:
            kv0 = torch.randn(U, G, 2 * HD, device=dev, dtype=dtype)
        base_u = torch.randint(0, U - C2 + 1, (K,), device=dev, dtype=torch.int32)
        back = (base_u[:, None] + torch.arange(C2, device=dev, dtype=torch.int32)[None, :]) % U
        tlim = torch.randint(0, C2, (K,), device=dev, dtype=torch.int32)
        tlim[0], tlim[1] = 0, C2 - 1
        wi = torch.arange(K, device=dev, dtype=torch.int32)
        wj = wi.clone()
        ww = tlim.clone()
        bounds = torch.arange(K + 1, device=dev, dtype=torch.int32)

        qs = [torch.randn(K, H, HD, device=dev, dtype=dtype) for _ in range(S)]
        nks = [torch.randn(K, G, 2 * HD, device=dev, dtype=dtype) for _ in range(S)]
        gos = [torch.randn(K, H, HD, device=dev, dtype=dtype) for _ in range(S)]

        kv_r = kv0.detach().clone().requires_grad_(True)
        qr = [q.detach().clone().requires_grad_(True) for q in qs]
        nkr = [nk.detach().clone().requires_grad_(True) for nk in nks]
        outs_r = [rsk.rows_sdpa_indexed(q, kv_r, back, nk, tlim, bounds, wj, ww) for q, nk in zip(qr, nkr)]
        sum((o.float() * go.float()).sum() for o, go in zip(outs_r, gos)).backward()

        kv_s = kv0.detach().clone().requires_grad_(True)
        qs_s = [q.detach().clone().requires_grad_(True) for q in qs]
        nks_s = [nk.detach().clone().requires_grad_(True) for nk in nks]
        sh = rsk.rows_sdpa_shared(kv_s)
        outs_s = [rsk.rows_sdpa_indexed(q, kv_s, back, nk, tlim, bounds, wj, ww, shared_kv=sh) for q, nk in zip(qs_s, nks_s)]
        out_diff = max((a - b).abs().max().item() for a, b in zip(outs_r, outs_s))
        sum((o.float() * go.float()).sum() for o, go in zip(outs_s, gos)).backward()
        del sh, outs_s
        gc.collect()
        assert len(rsk._ROWS_KV_BUCKETS) == 0

        fwd_tol = 1e-6 if dtype == torch.float32 else 1e-5
        bwd_tol = 5e-5 if dtype == torch.float32 else 5e-2
        assert out_diff <= fwd_tol
        dq_diff = max((a.grad - b.grad).abs().max().item() for a, b in zip(qr, qs_s))
        dnk_diff = max((a.grad - b.grad).abs().max().item() for a, b in zip(nkr, nks_s))
        dkv_diff = (kv_r.grad.float() - kv_s.grad.float()).abs().max().item()
        assert dq_diff <= fwd_tol
        assert dnk_diff <= bwd_tol
        assert dkv_diff <= bwd_tol
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# Fix 5 + Finding 4: `PreLoopBeyondCGPool` FP32 parity (loss + grads),
# pool reuse, `U` tier growth (4096 -> 24576), stale-gen & param-replace guards
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pre_loop_beyond_cg_fp32_parity_reuse_growth_and_guards():
    """Strict FP32 IEEE (`allow_tf32=False`) full-step parity of `PreLoopBeyondCGPool` vs eager `beyond()`
    reusing ONE model across 3 batches: initial capture (U<=4096), pool reuse (same tier), and tier growth
    (U>4096 -> u_cap=24576), plus stale-generation rejection and parameter-replacement invalidation."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(606)
        dev = torch.device("cuda")
        cfg = _pre_cfg(chunk=64, max_loops=4, cap=10, d=64, n_head=4, head=16, kv_heads=4,
                       coda_n_head=4, coda_kv_heads=4, mem_read_heads=2, gate_drop=0.0)
        m_eager = SLM(cfg).to(dev).float().train()
        _init_nontrivial(m_eager)
        m_cg = copy.deepcopy(m_eager)
        for m, use_cg in ((m_eager, False), (m_cg, True)):
            m.mem.one_back = True
            m.thin_fed = True
            m.thin_once = True
            m.thin_mlp = True
            m.beyond_cg = use_cg
            m._beyond_cg_dynamic = True

        # Batch 1: U <= 4096 (initial capture)
        b1 = _make_sparse_task_batch(B=4, T=128, slots=cfg.slots, n_sheets=2, dev=dev, chunk=64, max_loops=4)
        # Batch 2: U <= 4096 (pool reuse on same model, different sheet count)
        b2 = _make_sparse_task_batch(B=6, T=192, slots=cfg.slots, n_sheets=1, dev=dev, chunk=64, max_loops=4)
        # Batch 3: U > 4096 -> triggers tier growth 4096 -> 24576 (40 rows x 128 window spots = 5120 unique spots)
        pos3 = [(bi, 66, 6) for bi in range(40)]
        b3 = _make_sparse_task_batch(B=40, T=128, slots=cfg.slots, n_sheets=1, dev=dev, chunk=64, max_loops=4,
                                     active_positions=pos3)

        for bi, (batch, exp_ucap) in enumerate(((b1, 4096), (b2, 4096), (b3, 24576))):
            m_eager.zero_grad(set_to_none=True)
            torch.manual_seed(1234 + bi)
            le, _ = m_eager.loss(**batch)
            le_val = float(le.item())
            le.backward()
            del le

            m_cg.zero_grad(set_to_none=True)
            torch.manual_seed(1234 + bi)
            lc, _ = m_cg.loss(**batch)
            lc_val = float(lc.item())
            lc.backward()
            del lc

            pool = m_cg._beyond_pre_cg_pool
            assert pool.u_cap == exp_ucap, f"batch {bi}: expected u_cap={exp_ucap}, got {pool.u_cap}"
            assert not hasattr(m_eager, "_beyond_pre_cg_pool")
            assert abs(le_val - lc_val) < 1e-6, f"batch {bi}: loss mismatch {le_val} vs {lc_val}"

            g_e = {k: p.grad.double() for k, p in m_eager.named_parameters() if p.grad is not None}
            g_c = {k: p.grad.double() for k, p in m_cg.named_parameters() if p.grad is not None}
            assert set(g_e.keys()) == set(g_c.keys())
            max_abs = max((g_e[k] - g_c[k]).abs().max().item() for k in g_e)
            v_e = torch.cat([g_e[k].flatten() for k in sorted(g_e)])
            v_c = torch.cat([g_c[k].flatten() for k in sorted(g_c)])
            cos = torch.nn.functional.cosine_similarity(v_e[None], v_c[None]).item()
            assert max_abs < 2e-5, f"batch {bi}: PreLoopBeyondCGPool grad max_abs={max_abs:.3e}"
            assert cos > 0.999999, f"batch {bi}: PreLoopBeyondCGPool grad_cos={cos:.8f}"

        # Stale generation check: forward -> pool.reset() -> backward MUST raise RuntimeError
        pool = m_cg._beyond_pre_cg_pool
        gen_before = pool.gen
        m_cg.zero_grad(set_to_none=True)
        torch.manual_seed(9999)
        l_stale, _ = m_cg.loss(**b1)
        pool.reset()
        assert pool.gen == gen_before + 1
        with pytest.raises(RuntimeError, match="Stale PreLoopBeyondCGPool"):
            l_stale.backward()
        del l_stale

        # Parameter replacement invalidation check (`_check_params_valid` detects replaced nn.Parameter!)
        m_cg.zero_grad(set_to_none=True)
        torch.manual_seed(9998)
        l_ok, _ = m_cg.loss(**b1)
        l_ok.backward()
        del l_ok
        gen_cap = pool.gen
        m_cg.anchor = torch.nn.Parameter(m_cg.anchor.detach().clone())
        pool._check_params_valid()
        assert pool.gen == gen_cap + 1 and pool.shared_bufs is None

        del m_eager, m_cg, pool
        gc.collect()
        assert len(smem._SHARED_BUCKETS) == 0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn


# ---------------------------------------------------------------------------
# Fix 6: `thin_sdpa_frozen_shared` single-`kv_work` atomic-free `dkv_base`
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_ckpt", [False, True])
@pytest.mark.parametrize("mode", ["same_bt", "shrink_bt"])
def test_thin_sdpa_frozen_shared_bit_exact_fp32(use_ckpt, mode):
    from torch.utils.checkpoint import checkpoint as grad_ckpt
    from slm import thin_sdpa_kernel as tsk

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(707 + int(use_ckpt) * 10 + (0 if mode == "same_bt" else 1))
        B, g, h, T, hd, C = 4, 2, 4, 256, 32, 64
        dev = torch.device("cuda")
        kv_base_ref = torch.randn(B, g, T, 2 * hd, device=dev, dtype=torch.float32, requires_grad=True)
        kv_base_sh = kv_base_ref.detach().clone().requires_grad_(True)

        mask0 = torch.rand(B, T, device=dev) < 0.25
        b0, t0 = mask0.nonzero(as_tuple=True)
        if mode == "same_bt":
            passes = [(b0, t0), (b0, t0), (b0, t0)]
        else:
            mask1 = mask0 & (torch.rand(B, T, device=dev) < 0.7)
            b1, t1 = mask1.nonzero(as_tuple=True)
            mask2 = mask1 & (torch.rand(B, T, device=dev) < 0.6)
            b2, t2 = mask2.nonzero(as_tuple=True)
            passes = [(b0, t0), (b1, t1), (b2, t2)]

        qs_ref, qs_sh, kks_ref, kks_sh, gos = [], [], [], [], []
        for b, t in passes:
            K = len(b)
            q = torch.randn(K, h, hd, device=dev, dtype=torch.float32)
            kk = torch.randn(K, g, 2 * hd, device=dev, dtype=torch.float32)
            go = torch.randn(K, h, hd, device=dev, dtype=torch.float32)
            qs_ref.append(q.clone().requires_grad_(True))
            qs_sh.append(q.clone().requires_grad_(True))
            kks_ref.append(kk.clone().requires_grad_(True))
            kks_sh.append(kk.clone().requires_grad_(True))
            gos.append(go)

        outs_ref = []
        for (b, t), q, kk in zip(passes, qs_ref, kks_ref):
            at, bounds = tsk.prepare_thin_sdpa_index(b, t, B, T, C)
            kv_full = kv_base_ref.transpose(1, 2).index_put((b, t), kk).transpose(1, 2)
            outs_ref.append(tsk.thin_sdpa_packed(q, kv_full, C, at, bounds))
        sum((o * go).sum() for o, go in zip(outs_ref, gos)).backward()

        sh = tsk.thin_sdpa_shared(kv_base_sh)
        outs_sh = []
        for (b, t), q, kk in zip(passes, qs_sh, kks_sh):
            at, bounds = tsk.prepare_thin_sdpa_index(b, t, B, T, C)
            if use_ckpt:
                def _fn(q_, kb_, kk_, b_, t_, at_, bounds_, tok_, bid_):
                    return tsk.thin_sdpa_frozen_shared(q_, kb_, kk_, b_, t_, C, at_, bounds_, (tok_, bid_))
                outs_sh.append(grad_ckpt(_fn, q, kv_base_sh, kk, b, t, at, bounds, sh[0], sh[1], use_reentrant=False))
            else:
                outs_sh.append(tsk.thin_sdpa_frozen_shared(q, kv_base_sh, kk, b, t, C, at, bounds, sh))
        for o_r, o_s in zip(outs_ref, outs_sh):
            assert (o_r - o_s).abs().max().item() == 0.0
        del o_r, o_s
        sum((o * go).sum() for o, go in zip(outs_sh, gos)).backward()
        del sh, outs_sh
        gc.collect()

        assert len(tsk._THIN_KV_BUCKETS) == 0
        for a, b in zip(qs_ref, qs_sh):
            assert (a.grad - b.grad).abs().max().item() == 0.0
        for a, b in zip(kks_ref, kks_sh):
            assert (a.grad - b.grad).abs().max().item() == 0.0
        assert (kv_base_ref.grad - kv_base_sh.grad).abs().max().item() == 0.0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn


# ---------------------------------------------------------------------------
# Fast-path dispatch telemetry & silent-fallback regression test (`slm.fastpaths`)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fastpaths_cuda_dispatch_and_no_fallback_warnings():
    """Verify `fastpaths.capture()` observes every expected fast path firing on a `mem_pre_loop=True,
    expand=4096, n_loop=3` CUDA TASK step (capture -> replay) with zero fallback warnings."""
    from slm import fastpaths

    dev = torch.device("cuda")
    torch.manual_seed(909)
    cfg = _pre_cfg(
        chunk=64, max_loops=4, cap=10, d=64, n_head=4, head=16, kv_heads=4,
        coda_n_head=4, coda_kv_heads=4, mem_read_heads=2, expand=8192, active=32, gate_drop=0.0,
    )
    m = SLM(cfg).to(dev).train()
    _init_nontrivial(m)
    m.mem.one_back = True
    m.alone = 0.0
    m.alone_fed = 0.0
    m.thin_fed = True
    m.thin_once = True
    m.thin_mlp = True
    m.beyond_cg = True
    m._beyond_cg_dynamic = True
    assert "PreLoopBeyondCGPool" in fastpaths.describe_config(m)
    assert "frozen_shared" in fastpaths.describe_config(m)

    batch = _make_sparse_task_batch(B=4, T=128, slots=cfg.slots, n_sheets=2, dev=dev, chunk=64, max_loops=4)

    for step_idx, exp_cg in ((0, "capture"), (1, "replay")):
        m.zero_grad(set_to_none=True)
        torch.manual_seed(100 + step_idx)
        with fastpaths.capture() as rep, torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m.loss(**batch)
        loss.backward()
        del loss
        assert rep.last("beyond_pre_cg")[0] == exp_cg, rep.format()
        assert rep.last("thin_frozen")[0] == "active", rep.format()
        assert rep.last("rows_shared")[0] == "captured", rep.format()
        assert "tiled" in rep.statuses("top_fp32"), rep.format()
        ob_st, ob_info = rep.last("one_back")
        assert ob_st == "active" and ob_info["seen"] and ob_info["sets"] and ob_info["feeds"] == 1
        assert rep.warnings(m) == [], f"unexpected warnings: {rep.warnings(m)}"
        assert "beyond_pre_cg" in rep.format(f"step={step_idx}")

    del m
    gc.collect()
    assert len(smem._SHARED_BUCKETS) == 0


# ---------------------------------------------------------------------------
# Post-unlock speed pass tests: sparse_gather, _vis_from_spans, compact thin_once,
# PreLoopRowsTailCG (shared pool + hm + gate_drop + unstack), tile-0 mm, thin_sdpa
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("unique_idx", [False, True])
@pytest.mark.parametrize("dev_name", ["cpu", "cuda"])
def test_sparse_overlay_and_multi_pass_gather_parity(unique_idx, dev_name):
    """Exact forward & backward parity of `sparse_overlay_gather` and `sparse_multi_pass_gather`."""
    if dev_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from slm.sparse_gather import sparse_multi_pass_gather, sparse_overlay_gather

    dev = torch.device(dev_name)
    torch.manual_seed(1111 + int(unique_idx))
    M, K, P, D = 96, 24, 5, 64
    base0 = torch.randn(M, D, device=dev, dtype=torch.float32)
    val0 = torch.randn(K, D, device=dev, dtype=torch.float32)
    vals0 = torch.randn(P, K, D, device=dev, dtype=torch.float32)
    go = torch.randn(M, D, device=dev, dtype=torch.float32)

    if unique_idx:
        # Strictly unique (r, si) pairs among hit rows
        r_idx = torch.randint(0, P + 3, (M,), device=dev, dtype=torch.long)
        idx = torch.full((M,), -1, device=dev, dtype=torch.int32)
        used = set()
        for i in range(M):
            r_i = int(r_idx[i].item())
            if i % 3 != 0:
                for cand in range(K):
                    if (r_i, cand) not in used:
                        used.add((r_i, cand))
                        idx[i] = cand
                        break
        mask = (r_idx == 2) & (idx >= 0)
    else:
        r_idx = torch.randint(0, P + 3, (M,), device=dev, dtype=torch.long)
        idx = torch.randint(-8, K, (M,), device=dev, dtype=torch.int32)
        mask = (r_idx == 2) & (idx >= 0)

    # 1. Single-pass `sparse_overlay_gather`
    b_ref = base0.clone().requires_grad_(True)
    v_ref = val0.clone().requires_grad_(True)
    o_ref = torch.where(mask[:, None], v_ref[idx.clamp(min=0).long()], b_ref)
    (o_ref * go).sum().backward()

    b_tri = base0.clone().requires_grad_(True)
    v_tri = val0.clone().requires_grad_(True)
    o_tri = sparse_overlay_gather(b_tri, v_tri, idx, mask, unique_idx=unique_idx)
    (o_tri * go).sum().backward()
    assert (o_ref - o_tri).abs().max().item() < 1e-6
    assert (b_ref.grad - b_tri.grad).abs().max().item() < 1e-6
    assert (v_ref.grad - v_tri.grad).abs().max().item() < 1e-5

    # 2. Multi-pass `sparse_multi_pass_gather` (r_start = 1, covers r in [1, 1+P), leaves r=0 and r>=1+P at base)
    r_start = 1
    b_mref = base0.clone().requires_grad_(True)
    vs_mref = vals0.clone().requires_grad_(True)
    o_mref = b_mref
    for p in range(P):
        mp = (r_idx == (r_start + p)) & (idx >= 0)
        o_mref = torch.where(mp[:, None], vs_mref[p, idx.clamp(min=0).long()], o_mref)
    (o_mref * go).sum().backward()

    b_mtri = base0.clone().requires_grad_(True)
    vs_mtri = vals0.clone().requires_grad_(True)
    o_mtri = sparse_multi_pass_gather(b_mtri, vs_mtri, idx, r_idx, r_start, unique_idx=unique_idx)
    (o_mtri * go).sum().backward()
    assert (o_mref - o_mtri).abs().max().item() < 1e-6
    assert (b_mref.grad - b_mtri.grad).abs().max().item() < 1e-6
    assert (vs_mref.grad - vs_mtri.grad).abs().max().item() < 1e-5

    # 3. Empty & 0-hit edge cases
    o_empty = sparse_multi_pass_gather(base0[:0], vals0, idx[:0], r_idx[:0], 1, unique_idx=unique_idx)
    assert o_empty.shape == (0, D)
    o_nohit = sparse_multi_pass_gather(base0, vals0, torch.full_like(idx, -1), r_idx, 1, unique_idx=unique_idx)
    assert torch.equal(o_nohit, base0)


def test_vis_from_spans_prefix_sum_exact_parity_cpu():
    """Bit-exact parity of O(K*(R+W)) prefix-sum `_vis_from_spans` vs brute-force 3D reference."""
    m = SLM(_pre_cfg(chunk=16))
    W = 2 * m.c.chunk
    torch.manual_seed(2222)
    K, R_use = 37, 9
    base = torch.randint(0, 64, (K,))
    # Mix valid, reversed (p1 < p0), left-of-window, right-of-window, spanning-full-window, and -1/-2 spans
    p0 = torch.randint(-2, 96, (K, R_use))
    p1 = torch.randint(-2, 96, (K, R_use))
    spans = torch.stack((p0, p1), -1)

    def _ref(sp, r, b):
        if len(sp) == 0 or sp.shape[1] == 0:
            return torch.zeros((len(sp), 2, W), dtype=torch.float32)
        s0 = sp[:, :, 0]
        s1 = torch.maximum(s0, sp[:, :, 1])
        ki = torch.arange(sp.shape[1])[None, :]
        rc = r[:, None] if isinstance(r, torch.Tensor) else r
        ok_h = (ki < rc) & (s0 >= 0)
        ok_p = (ki == rc - 1) & (s0 >= 0)
        at = b[:, None, None] + torch.arange(W)[None, None, :]
        in_sp = (at >= s0[:, :, None]) & (at <= s1[:, :, None])
        vp = (in_sp & ok_p[:, :, None]).any(1).float()
        vh = (0.5 * (in_sp & ok_h[:, :, None]).sum(1).float()).clamp_(max=1.0)
        return torch.stack((vp, vh), 1)

    for r_case in (0, 1, 4, R_use, R_use + 3, torch.randint(0, R_use + 4, (K,))):
        got = m._vis_from_spans(spans, r_case, base)
        ref = _ref(spans, r_case, base)
        assert torch.equal(got, ref), f"mismatch for r={r_case}"
    assert torch.equal(m._vis_from_spans(spans[:0], 2, base[:0]), torch.zeros((0, 2, W)))
    assert torch.equal(m._vis_from_spans(spans[:, :0], 2, base), torch.zeros((K, 2, W)))


def test_compact_thin_once_fp64_parity_cpu():
    """Strict FP64 parity of compact `thin_once` (`_thin_go_compact`, `_fed_into_k`, grouped `_coda_held`,
    `_kv_mid_gather_spots`) vs dense `unstack=False` on CPU."""
    torch.manual_seed(3333)
    m_base = SLM(_pre_cfg(mem_read_heads=2, chunk=8)).double().train()
    _init_nontrivial(m_base)
    batch = _make_sparse_task_batch(
        B=2, T=32, slots=m_base.c.slots, n_sheets=2, dev=torch.device("cpu"),
        dtype=torch.float64, chunk=8, max_loops=m_base.c.max_loops,
        active_positions=[(0, 10, 6), (1, 18, 6)],
    )
    outs = {}
    for compact_mode in (False, True):
        m = copy.deepcopy(m_base)
        m.mem.one_back = True
        m.alone = 0.0
        m.alone_fed = 0.0
        m.thin_fed = True
        m.thin_once = True
        m.thin_mlp = True
        hits = {"compact": 0}
        orig_c = m._thin_go_compact
        def _wc(*a, _orig=orig_c, _h=hits, **kw):
            _h["compact"] += 1
            return _orig(*a, **kw)
        m._thin_go_compact = _wc
        if not compact_mode:
            # Force dense path by calling `forward(..., unstack=False)` via a thin wrapper on `forward`
            orig_fwd = m.forward
            m.forward = lambda *a, _o=orig_fwd, **kw: _o(*a, **{**kw, "unstack": False})
        m.zero_grad(set_to_none=True)
        torch.manual_seed(4242)
        loss, _ = m.loss(**batch)
        loss.backward()
        if compact_mode:
            assert hits["compact"] >= 3, f"expected _thin_go_compact to fire, got {hits}"
        else:
            assert hits["compact"] == 0
        outs[compact_mode] = (loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
        del loss, m
    gc.collect()
    assert len(smem._SHARED_BUCKETS) == 0
    assert abs(outs[False][0] - outs[True][0]) < 1e-12
    assert set(outs[False][1].keys()) == set(outs[True][1].keys())
    for k in outs[False][1]:
        assert (outs[False][1][k] - outs[True][1][k]).abs().max().item() < 1e-11, f"compact thin_once grad mismatch @ {k}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pre_loop_rows_tail_cg_fp32_parity_and_shared_pool_reuse():
    """Strict IEEE FP32 parity of `PreLoopRowsTailCG` vs eager `_rows_tail` for `start_r < PASS_HIST - 1`
    (exercises dynamic `hm` mask + `unstack=True/False` + shared `PreLoopBeyondCGPool` reuse after `beyond_pre_cg`)."""
    from slm import fastpaths

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(4444)
        dev = torch.device("cuda")
        cfg = _pre_cfg(
            chunk=32, max_loops=6, cap=10, d=64, n_head=4, head=16, kv_heads=4,
            coda_n_head=4, coda_kv_heads=4, mem_read_heads=2, gate_drop=0.0,
            ponder_calm=0.02, explore_ent=0.0, halt_best=True,
        )
        m_eager = SLM(cfg).to(dev).float().train()
        _init_nontrivial(m_eager)
        # Set nontrivial halt weights (unit-RMSNormed input -> std ~ sqrt(d)=8) + bias=13.0 so ~10-20 tokens (E <= 512) stay active at r=1 and enter `_rows_tail`
        with torch.no_grad():
            m_eager.halt.weight.normal_(0, 1.0)
            m_eager.halt.bias.fill_(13.0)
        m_cg = copy.deepcopy(m_eager)
        for m, use_cg in ((m_eager, False), (m_cg, True)):
            m.mem.one_back = True
            m.thin_fed = True
            m.thin_once = True
            m.thin_mlp = True
            m.beyond_cg = use_cg
            m.rows_tail_cg = use_cg
            m._beyond_cg_dynamic = True
            m.alone = 0.5  # ensure small active subset (<= 127) enters `_rows_tail` at start_r=1 (< PASS_HIST-1=3)

        # 1. Warm the shared `PreLoopBeyondCGPool` with a TASK batch (hits `beyond_pre_cg` with non-zero `back_all`)
        t_batch = _make_sparse_task_batch(B=4, T=64, slots=cfg.slots, n_sheets=1, dev=dev, chunk=32, max_loops=6)
        m_cg.zero_grad(set_to_none=True)
        torch.manual_seed(555)
        with fastpaths.capture() as rep_t:
            lt, _ = m_cg.loss(**t_batch)
        lt.backward()
        del lt
        assert rep_t.last("beyond_pre_cg") is not None

        # 2. Now run STORY batch on the SAME `m_cg` (reuses the SAME `_beyond_pre_cg_pool`, testing `sb["back"]` zeroing + `hm` mask!)
        B, T = 4, 64
        idx = torch.randint(10, 80, (B, T), device=dev)
        idx[:, 0] = ASST
        w = torch.ones(B, T, device=dev)
        think = torch.zeros(B, T, device=dev, dtype=torch.bool)
        calm = torch.ones(B, T, device=dev, dtype=torch.bool)
        s_batch = dict(
            idx=idx, weight=w, think=think, sheets=None, load_at=None,
            thoughts=None, points=None, point_rows=None, calm=calm, rest=True,
            far=None, no_says=calm, p_seq=0.0, p_think=0.0, p_chain=0.0,
        )

        m_eager.zero_grad(set_to_none=True)
        torch.manual_seed(666)
        le, _ = m_eager.loss(**s_batch)
        le_val = float(le.item())
        le.backward()
        del le

        m_cg.zero_grad(set_to_none=True)
        torch.manual_seed(666)
        with fastpaths.capture() as rep_s:
            lc, _ = m_cg.loss(**s_batch)
        lc_val = float(lc.item())
        lc.backward()
        del lc

        assert rep_s.last("rows_tail_cg") is not None and rep_s.last("rows_tail_cg")[0] in ("capture", "replay"), rep_s.format()
        assert abs(le_val - lc_val) < 1e-6, f"PreLoopRowsTailCG loss mismatch: {le_val} vs {lc_val}"
        g_e = {k: p.grad.double() for k, p in m_eager.named_parameters() if p.grad is not None}
        g_c = {k: p.grad.double() for k, p in m_cg.named_parameters() if p.grad is not None}
        assert set(g_e.keys()) == set(g_c.keys())
        max_abs = max((g_e[k] - g_c[k]).abs().max().item() for k in g_e)
        v_e = torch.cat([g_e[k].flatten() for k in sorted(g_e)])
        v_c = torch.cat([g_c[k].flatten() for k in sorted(g_c)])
        cos = torch.nn.functional.cosine_similarity(v_e[None], v_c[None]).item()
        assert max_abs < 2e-5, f"PreLoopRowsTailCG grad max_abs={max_abs:.3e}"
        assert cos > 0.999999, f"PreLoopRowsTailCG grad_cos={cos:.8f}"

        del m_eager, m_cg
        gc.collect()
        assert len(smem._SHARED_BUCKETS) == 0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_head_mlp_tile0_mm_and_thin_sdpa_unsorted_skip_cuda():
    """Verify tile-0 FP32 `torch.mm` (incl. N=0) in `_Head` & `relu2_mlp_chunked`, `K=8192` Top-K bit-exactness,
    and unsorted-`at` `_thin_sdpa_bwd_dkv_kernel` early-skip + `_scatter_kv_into`/`_extract_and_zero_kv` parity."""
    from slm.head import _Head
    from slm.mlp_kernel import relu2_mlp_chunked
    from slm import thin_sdpa_kernel as tsk
    from slm import topk_kernel as tk

    dev = torch.device("cuda")
    torch.manual_seed(5555)

    # 1. `_Head` with empty N=0 and multi-tile BF16 (`block=64`, N=150)
    V, D = 256, 64
    tbl = torch.randn(V, D, device=dev, dtype=torch.float32, requires_grad=True)
    h0 = torch.empty(0, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y0 = torch.empty(0, device=dev, dtype=torch.long)
    c0 = torch.empty(0, device=dev, dtype=torch.float32)
    tot0, ce0 = _Head.apply(h0, tbl, None, y0, y0, c0, 64, 0.0, 0.0)
    tot0.backward()
    assert tot0.item() == 0.0 and ce0.shape == (0,) and tbl.grad.abs().max().item() == 0.0

    tbl.grad = None
    h1 = torch.randn(150, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y1 = torch.randint(0, V, (150,), device=dev)
    c1 = torch.rand(150, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tot1, ce1 = _Head.apply(h1, tbl, None, y1, y1, c1, 64, 0.0, 0.0)
    tot1.backward()
    tbl_r = tbl.detach().clone().requires_grad_(True)
    h1_r = h1.detach().clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tot_r, ce_r = _Head.apply(h1_r, tbl_r, None, y1, y1, c1, 512, 0.0, 0.0)
    tot_r.backward()
    assert abs(tot1.item() - tot_r.item()) < 1e-4
    assert (ce1 - ce_r).abs().max().item() < 1e-4
    assert (tbl.grad - tbl_r.grad).abs().max().item() < 5e-4
    assert (h1.grad - h1_r.grad).abs().max().item() < 1e-3

    # 2. `relu2_mlp_chunked` empty N=0 and multi-tile BF16
    wfc = torch.randn(1024, D, device=dev, dtype=torch.float32, requires_grad=True)
    wout = torch.randn(D, 1024, device=dev, dtype=torch.float32, requires_grad=True)
    x0 = torch.empty(0, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    o0 = relu2_mlp_chunked(x0, wfc, wout, chunk=64)
    o0.sum().backward()
    assert o0.shape == (0, D) and wfc.grad.abs().max().item() == 0.0 and wout.grad.abs().max().item() == 0.0

    # 3. `K=8192` Top-K bf16 & fp32 exactness
    sc_bf = torch.randn(64, 8192, device=dev, dtype=torch.bfloat16)
    v_tri, i_tri = tk._topk_bf16_op(sc_bf, 33)
    v_ref, _ = sc_bf.topk(33, dim=-1)
    assert torch.equal(v_tri.sort(dim=-1).values, v_ref.sort(dim=-1).values)
    sc_fp = torch.randn(64, 8192, device=dev, dtype=torch.float32)
    vf_tri, _ = tk._topk_fp32_op(sc_fp, 33)
    vf_ref, _ = sc_fp.topk(33, dim=-1)
    assert torch.equal(vf_tri.sort(dim=-1).values, vf_ref.sort(dim=-1).values)

    # 4. Unsorted-`at` `_thin_sdpa_bwd_dkv_kernel` early-skip exact parity
    B, g, h, T, hd, C = 2, 2, 4, 128, 32, 64
    b_t = torch.tensor([0, 0, 1, 1], device=dev)
    # Deliberately unsorted within chunk (t=40 before t=10 in chunk 1 of row 0, leaving s0>=64 untouched in last chunk)
    t_t = torch.tensor([100, 70, 80, 65], device=dev)
    own = b_t * (T // C) + (t_t // C)
    at = (t_t % C).to(torch.int32)
    bounds = torch.searchsorted(own, torch.arange(B * (T // C) + 1, device=dev)).to(torch.int32)
    q = torch.randn(4, h, hd, device=dev, dtype=torch.float32, requires_grad=True)
    kv = torch.randn(B, g, T, 2 * hd, device=dev, dtype=torch.float32, requires_grad=True)
    go = torch.randn(4, h, hd, device=dev, dtype=torch.float32)
    out_t = tsk.thin_sdpa_packed(q, kv, C, at, bounds)
    (out_t * go).sum().backward()
    # Check against naive reference
    q_r = q.detach().clone().requires_grad_(True)
    kv_r = kv.detach().clone().requires_grad_(True)
    outs = []
    for i in range(4):
        bi, ti = int(b_t[i]), int(t_t[i])
        lo = max(0, (ti // C - 1) * C)
        k_i, v_i = kv_r[bi, :, lo:ti + 1].chunk(2, -1)
        k_i = k_i.repeat_interleave(h // g, dim=0)
        v_i = v_i.repeat_interleave(h // g, dim=0)
        att = torch.softmax((q_r[i, :, None] @ k_i.transpose(-1, -2)) / (hd ** 0.5), dim=-1)
        outs.append((att @ v_i).squeeze(1))
    out_r = torch.stack(outs, 0)
    (out_r * go).sum().backward()
    assert (out_t - out_r).abs().max().item() < 1e-5
    assert (q.grad - q_r.grad).abs().max().item() < 1e-5
    assert (kv.grad - kv_r.grad).abs().max().item() < 1e-5


def test_beyond_cg_pool_reset_recapture():
    """Regression: resetting `PreLoopBeyondCGPool` (e.g. on `u_cap` growth) must refresh `self.pool` so
    re-capturing after `buckets.clear()` never hits PyTorch `CUDACachingAllocator` `use_count > 0` assert."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda")
    torch.manual_seed(911)
    cfg = _pre_cfg(
        chunk=64, max_loops=4, cap=10, d=64, n_head=4, head=16, kv_heads=4,
        coda_n_head=4, coda_kv_heads=4, mem_read_heads=2, expand=256, active=16, gate_drop=0.0,
    )
    m = SLM(cfg).to(dev).train()
    _init_nontrivial(m)
    m.mem.one_back = True
    m.alone = 0.0
    m.alone_fed = 0.0
    m.thin_fed = True
    m.thin_once = True
    m.thin_mlp = True
    m.beyond_cg = True
    m._beyond_cg_dynamic = True

    batch = _make_sparse_task_batch(B=4, T=128, slots=cfg.slots, n_sheets=2, dev=dev, chunk=64, max_loops=4)
    for step_idx in range(2):
        m.zero_grad(set_to_none=True)
        torch.manual_seed(200 + step_idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m.loss(**batch)
        loss.backward()
        del loss
        if step_idx == 0:
            pool_before = m._beyond_pre_cg_pool.pool
            m._beyond_pre_cg_pool.reset()
            assert m._beyond_pre_cg_pool.pool != pool_before


def test_vram_cleanup_lazy_feeds_and_dense_ckpt_cpu():
    """Exact FP64 CPU parity for lazy `_feed_lookup` (plus `_load_from_state_dict` refreshing `_inv_order`/`_inv_flip`)
    and `_dense_pass_pre_loop_ckpt` full-dense-pass checkpointing."""
    import slm.model as M

    torch.manual_seed(7771)
    cfg = _pre_cfg(mem_read_heads=2, chunk=8, max_loops=4, cap=8, slots=3, gate_drop=0.0)
    m = SLM(cfg).double().train()
    _init_nontrivial(m)
    with torch.no_grad():
        m.fed.normal_(0.0, 0.25)

    # 1. Exact FP64 `_feed_lookup` (lazy table tensor vs materialized `feeds()` list) + `one_back` shared
    given = torch.randint(-1, cfg.vocab, (29, cfg.slots))
    has = (given >= 0) & (torch.rand(29, 1) > 0.2)
    g_out = torch.randn(29, cfg.d, dtype=torch.float64)
    m.mem.one_back = True

    m.zero_grad(set_to_none=True)
    fl = m.feeds()
    sh_l = tuple(m.mem.shared(f) for f in fl)
    y_list = m._feed_lookup(given, has, fl, torch.float64, shared_feeds=sh_l)
    (y_list * g_out).sum().backward()
    g_fed_l = m.fed.grad.clone()
    g_emb_l = m.emb.weight.grad.clone()

    m.zero_grad(set_to_none=True)
    read_t = m.table(read=True)
    sh_t = m.mem.shared(read_t)
    y_lazy = m._feed_lookup(given, has, read_t, torch.float64, shared_feeds=sh_t)
    (y_lazy * g_out).sum().backward()
    g_fed_t = m.fed.grad.clone()
    g_emb_t = m.emb.weight.grad.clone()

    assert (y_list - y_lazy).abs().max().item() < 1e-13
    assert (g_fed_l - g_fed_t).abs().max().item() < 1e-12
    assert (g_emb_l - g_emb_t).abs().max().item() < 1e-12
    del fl, sh_l, y_list, read_t, sh_t, y_lazy

    # `_load_from_state_dict` refreshes `_inv_order` / `_inv_flip`
    sd = copy.deepcopy(m.state_dict())
    sd["order"] = sd["order"].clone()
    sd["order"][1] = torch.flip(sd["order"][1], [0])
    m_re = SLM(cfg).double()
    m_re.load_state_dict(sd)
    assert torch.equal(m_re._inv_order[1], sd["order"][1].argsort())

    # 2. Exact FP64 `_dense_pass_pre_loop_ckpt` parity vs uncheckpointed reference (all passes forced dense)
    m_ck = copy.deepcopy(m)
    m_ck.thin_fed = False
    m_ck.alone = 0.0
    m_ck.alone_fed = 0.0
    with torch.no_grad():
        m_ck.halt.bias.fill_(-5.0)
    batch = _make_sparse_task_batch(
        B=2, T=24, slots=cfg.slots, n_sheets=1, dev=torch.device("cpu"),
        dtype=torch.float64, chunk=8, max_loops=cfg.max_loops,
        active_positions=[(0, 9, 4), (1, 17, 4)],
    )
    batch["p_seq"] = 1.0
    batch["p_think"] = 1.0

    def _run(disable_ckpt):
        m_ck.zero_grad(set_to_none=True)
        torch.manual_seed(888)
        orig_gc = M._grad_ckpt
        if disable_ckpt:
            M._grad_ckpt = lambda fn, *a, **kw: fn(*a)
        try:
            loss, _ = m_ck.loss(**batch)
            loss.backward()
        finally:
            M._grad_ckpt = orig_gc
        return loss.item(), {k: p.grad.clone() for k, p in m_ck.named_parameters() if p.grad is not None}

    l_ref, g_ref = _run(True)
    l_new, g_new = _run(False)
    gc.collect()
    assert len(smem._SHARED_BUCKETS) == 0
    assert abs(l_ref - l_new) < 1e-12
    assert set(g_ref.keys()) == set(g_new.keys())
    for k in g_ref:
        assert (g_ref[k] - g_new[k]).abs().max().item() < 1e-11, f"dense_pass_ckpt grad mismatch @ {k}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vram_cleanup_bf16_lanes_phist_and_chunked_coda_cuda():
    """CUDA check: mHC `lanes` & `phist` store bf16 under CUDA bf16 autocast (fp32 outside),
    and `coda=2`/`coda=3` whole-chunk `_coda_rows_packed_ckpt` + `Block.mlp` chunk_mlp match unchunked BF16."""
    import slm.layers as L

    dev = torch.device("cuda")
    torch.manual_seed(7772)
    for coda_n in (2, 3):
        cfg = _pre_cfg(
            chunk=64, max_loops=4, cap=8, d=128, n_head=4, head=32, kv_heads=4,
            coda=coda_n, coda_n_head=4, coda_kv_heads=4,
            mlp=1024, loop_mlp=1024, coda_mlp=1024,
            mem_read_heads=2, expand=256, active=16, gate_drop=0.0,
        )
        m = SLM(cfg).to(dev).train()
        _init_nontrivial(m)
        m.mem.one_back = True
        m.thin_fed = True
        m.thin_once = True
        m.thin_mlp = True
        m.alone = 0.0
        m.alone_fed = 0.0

        # Check storage dtype of `_mhc_first_2d` and `_phist_entry` under fp32 vs bf16 autocast
        h_fp32 = torch.randn(8, cfg.d, device=dev, dtype=torch.float32)
        d_fp32 = torch.randn(8, cfg.d, device=dev, dtype=torch.float32)
        assert m._mhc_first_2d(h_fp32, d_fp32).dtype == torch.float32
        assert m._phist_entry(h_fp32).dtype == torch.float32
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert m._mhc_first_2d(h_fp32, d_fp32).dtype == torch.bfloat16
            assert m._phist_entry(h_fp32).dtype == torch.bfloat16

        batch = _make_sparse_task_batch(B=2, T=128, slots=cfg.slots, n_sheets=1, dev=dev, chunk=64, max_loops=4)

        def _run_bf(chunk_on, coda_ch):
            L.CHUNK_MLP = chunk_on
            m.coda_row_chunk = coda_ch
            m.zero_grad(set_to_none=True)
            torch.manual_seed(321)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = m.loss(**batch)
            loss.backward()
            return loss.item(), {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}

        try:
            l0, g0 = _run_bf(False, 24576)
            l1, g1 = _run_bf(True, 32)
        finally:
            L.CHUNK_MLP = True
        assert abs(l0 - l1) < 2e-2, f"coda={coda_n} bf16 loss diff {abs(l0 - l1)}"
        max_d = max((g0[k] - g1[k]).abs().max().item() for k in g0)
        assert max_d < 5e-2, f"coda={coda_n} bf16 grad max diff {max_d}"



