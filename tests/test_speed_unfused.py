"""Parity and regression tests for the 6 unfused-op & CG speedups (`wt-speed`):
  1. `top_tiled_fp32` (`slm::top_tiled_fp32_i32`) & lifted `N <= 512` cap at `K >= 8192`.
  2. `one_back` (`Loaded.with_shared` / `shared_sets`) for `Loaded.compact` (including `len(pk) == 1` guard).
  3. `rows_sdpa_shared` multi-pass FP32 `dkv` accumulator for `rows_sdpa_indexed`.
  4. `shared_feeds` (`Overlay.shared` on `feeds[k]` in `fed_into` and `beyond`).
  5. `PreLoopBeyondCGPool` indexed unique-spot split CUDA graphs for `mem_pre_loop=True, near=False`.
  6. `thin_sdpa_frozen_shared` single-`kv_work` atomic-free `dkv_base` accumulator across thin passes.
"""
import copy
import gc
import math
import pytest
import torch

from slm import memory as smem
from slm.model import ASST, Config, SLM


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


def _make_task_batch(B, T, slots, n_sheets, dev, dtype=torch.float32, chunk=8):
    idx = torch.randint(10, 80, (B, T), device=dev)
    idx[:, 0] = ASST
    w = torch.ones(B, T, device=dev, dtype=dtype)
    think = torch.zeros(B, T, device=dev, dtype=torch.bool)
    think[:, 4:T - 2] = True
    sheets = torch.randint(10, 80, (B, n_sheets, chunk), device=dev) if n_sheets > 0 else None
    load_at = None
    if n_sheets > 0:
        load_at = torch.stack([torch.linspace(0, T // 2, n_sheets, device=dev).long() for _ in range(B)])
    thoughts = torch.full((B, 7, slots, T), -1, dtype=torch.long, device=dev)
    for bi in range(B):
        t0 = min(T - 2, 10 + bi * 2)
        thoughts[bi, :6, 0, t0] = 15 + bi
        thoughts[bi, :6, 1, t0] = 25 + bi
        t1 = min(T - 2, T // 2 + bi)
        thoughts[bi, :7, 0, t1] = 35 + bi
        thoughts[bi, :7, 1, t1] = 45 + bi
    far = (thoughts[:, 4:, 0] >= 0).any(1).nonzero()
    fed_rows = (thoughts[:, :, 0] >= 0).any(1).nonzero()
    return dict(
        idx=idx, weight=w, think=think, sheets=sheets, load_at=load_at,
        thoughts=thoughts, far=far, fed_rows=fed_rows, p_seq=1.0, p_think=1.0, p_chain=1.0,
    )


# ---------------------------------------------------------------------------
# Fix 1: Row-tiled FP32 Triton Top-K (`top_tiled_fp32`) & lifted N cap at K>=8192
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("N", [64, 512, 1536])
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

        # 1. Forward-only `top_tiled_fp32` op matches `(q @ R.T).topk` directly
        val_f, idx_f = top_tiled_fp32(q0, R0, A)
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

        # Match g_w per index so gradient check is order-invariant
        gw_dense = torch.zeros(N, K, device="cuda", dtype=torch.float32).scatter(1, idx_r, g_w)
        g_wk = gw_dense.gather(1, idx_k.long())
        wt_k = torch.softmax(val_k, dim=-1)
        (wt_k * g_wk).sum().backward()

        assert (q_ref.grad - q_k.grad).abs().max().item() < 5e-6
        assert R_k.grad is None  # `R` is a frozen random projection buffer in `Overlay`
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# Fix 2 & Fix 4: `Loaded.compact` `one_back` (`shared_sets`) + `shared_feeds`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_sheets", [1, 2])
@pytest.mark.parametrize("read_h", [1, 2])
def test_loaded_compact_and_shared_feeds_one_back_parity_cpu(n_sheets, read_h):
    """Exact fp64 parity of `one_back=True` (shared `seen`, `sets.compact`, and `feeds`) vs `one_back=False`,
    including the `n_sheets == 1` (`len(compact) == 1`) and `len(pk) == 1` `_two_up` guard."""
    torch.manual_seed(303 + n_sheets * 7 + read_h)
    m_base = SLM(_pre_cfg(mem_read_heads=read_h, chunk=8)).double().train()
    _init_nontrivial(m_base)
    batch = _make_task_batch(B=2, T=24, slots=m_base.c.slots, n_sheets=n_sheets, dev=torch.device("cpu"), dtype=torch.float64)

    outs = {}
    for one_back in (False, True):
        m = copy.deepcopy(m_base)
        m.mem.one_back = one_back
        m.thin_fed = True
        m.thin_once = True
        m.thin_mlp = True
        m.zero_grad(set_to_none=True)
        torch.manual_seed(999)
        loss, _ = m.loss(**batch)
        loss.backward()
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
    """Verify `len(pk) == 1` in `_thin_go` cleanly disables `shared_sets` for `_two_up` without leaking grads."""
    torch.manual_seed(404)
    m_base = SLM(_pre_cfg(mem_read_heads=2, chunk=8)).double().train()
    _init_nontrivial(m_base)
    B, T = 2, 16
    idx = torch.randint(10, 60, (B, T))
    idx[:, 0] = ASST
    w = torch.ones(B, T, dtype=torch.float64)
    think = torch.zeros(B, T, dtype=torch.bool)
    # Exactly ONE token active after pass 0 with ONE sheet loaded at position 0 of row 0
    sheets = torch.randint(10, 60, (B, 1, 8))
    load_at = torch.tensor([[0], [-1]])
    thoughts = torch.full((B, 5, m_base.c.slots, T), -1, dtype=torch.long)
    thoughts[0, :4, 0, 8] = 15
    thoughts[0, :4, 1, 8] = 20

    res = {}
    for one_back in (False, True):
        m = copy.deepcopy(m_base)
        m.mem.one_back = one_back
        m.alone = 0.0
        m.alone_fed = 0.0
        m.thin_fed = True
        m.thin_mlp = True
        torch.manual_seed(77)
        loss, _ = m.loss(idx, w, think, sheets=sheets, load_at=load_at, thoughts=thoughts, p_seq=1.0, p_think=1.0, p_chain=1.0)
        loss.backward()
        res[one_back] = (loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
        del loss, m
    gc.collect()
    assert len(smem._SHARED_BUCKETS) == 0
    assert abs(res[False][0] - res[True][0]) < 1e-12
    for k in res[False][1]:
        assert (res[False][1][k] - res[True][1][k]).abs().max().item() < 1e-11, f"mismatch @ {k}"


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

        # Unshared reference
        kv_r = kv0.detach().clone().requires_grad_(True)
        qr = [q.detach().clone().requires_grad_(True) for q in qs]
        nkr = [nk.detach().clone().requires_grad_(True) for nk in nks]
        outs_r = [rsk.rows_sdpa_indexed(q, kv_r, back, nk, tlim, bounds, wj, ww) for q, nk in zip(qr, nkr)]
        sum((o.float() * go.float()).sum() for o, go in zip(outs_r, gos)).backward()

        # Shared accumulator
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
# Fix 5: `PreLoopBeyondCGPool` strict FP32 IEEE parity vs eager `beyond()`
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pre_loop_beyond_cg_fp32_parity():
    """Strict FP32 IEEE (`allow_tf32=False`) full-step parity of `PreLoopBeyondCGPool` vs eager `beyond()`
    with `mem_pre_loop=True, near=False`, loaded sheets, `far` chains, and `u_cap` reuse/growth."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(606)
        dev = torch.device("cuda")
        cfg = _pre_cfg(chunk=32, max_loops=4, cap=10, d=64, n_head=4, head=16, kv_heads=4,
                       coda_n_head=4, coda_kv_heads=4, mem_read_heads=2, gate_drop=0.0)
        m_base = SLM(cfg).to(dev).float().train()
        _init_nontrivial(m_base)

        batch1 = _make_task_batch(B=4, T=64, slots=cfg.slots, n_sheets=2, dev=dev, dtype=torch.float32, chunk=cfg.chunk)
        batch2 = _make_task_batch(B=6, T=96, slots=cfg.slots, n_sheets=1, dev=dev, dtype=torch.float32, chunk=cfg.chunk)

        for bi, batch in enumerate((batch1, batch2)):
            m_eager = copy.deepcopy(m_base)
            m_cg = copy.deepcopy(m_base)
            for m, use_cg in ((m_eager, False), (m_cg, True)):
                m.mem.one_back = True
                m.thin_fed = True
                m.thin_once = True
                m.thin_mlp = True
                m.beyond_cg = use_cg
                m._beyond_cg_dynamic = True
                m.zero_grad(set_to_none=True)
                torch.manual_seed(1234 + bi)
                loss, _ = m.loss(**batch)
                loss.backward()
                del loss, m

            assert hasattr(m_cg, "_beyond_pre_cg_pool") and len(m_cg._beyond_pre_cg_pool.buckets) >= 1
            assert not hasattr(m_eager, "_beyond_pre_cg_pool")

            # Re-run forward to compare exact losses cleanly + check all grads
            g_e = {k: p.grad.double() for k, p in m_eager.named_parameters() if p.grad is not None}
            g_c = {k: p.grad.double() for k, p in m_cg.named_parameters() if p.grad is not None}
            assert set(g_e.keys()) == set(g_c.keys())
            max_abs = max((g_e[k] - g_c[k]).abs().max().item() for k in g_e)
            v_e = torch.cat([g_e[k].flatten() for k in sorted(g_e)])
            v_c = torch.cat([g_c[k].flatten() for k in sorted(g_c)])
            cos = torch.nn.functional.cosine_similarity(v_e[None], v_c[None]).item()
            assert max_abs < 2e-5, f"batch {bi}: PreLoopBeyondCGPool grad max_abs={max_abs:.3e}"
            assert cos > 0.999999, f"batch {bi}: PreLoopBeyondCGPool grad_cos={cos:.8f}"
            del m_eager, m_cg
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
