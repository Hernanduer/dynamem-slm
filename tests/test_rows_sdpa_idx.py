"""CUDA/CPU parity and compile tests for zero-copy indexed `rows_sdpa_indexed` and `G_MUL == 1` support
in `slm.rows_sdpa_kernel` and `SLM` (`_rows_tail`, `_rows_pass`, `beyond`)."""
import copy
import math
import pytest
import torch

from slm.model import Config, SLM


def _ref_rows_sdpa_fp64(q, kv_u, back, new_kv, tlim, bounds, wj, ww):
    """Exact fp64 reference over unique-spot `kv_u (U, G, 2*HD)` + `back (K, C2)` + sparse overlay."""
    K, H, HD = q.shape
    _, G, _ = kv_u.shape
    _, C2 = back.shape
    g_mul = H // G
    win = kv_u[back.long()]  # (K, C2, G, 2*HD)
    if len(wj):
        # Reconstruct wi from CSR bounds
        wi = torch.repeat_interleave(
            torch.arange(K, device=q.device, dtype=torch.long),
            (bounds[1:] - bounds[:-1]).long(),
        )
        win = win.index_put((wi, ww.long()), new_kv[wj.long()])
    k, v = win.transpose(1, 2).chunk(2, -1)  # (K, G, C2, HD)
    qg = q.view(K, G, g_mul, HD)
    sc = torch.matmul(qg, k.transpose(-1, -2)) / math.sqrt(HD)
    pos = torch.arange(C2, device=q.device)[None, None, None, :]
    sc = sc.masked_fill(pos > tlim[:, None, None, None], -1e30)
    p = torch.softmax(sc, dim=-1)
    return torch.matmul(p, v).view(K, H, HD)


def _make_sparse_case(K, U, C2, H, G, HD, dtype, dev, head_major=False):
    torch.manual_seed(100 + K + H * 13 + G * 7 + HD)
    q = torch.randn(K, H, HD, device=dev, dtype=dtype)
    if head_major:
        kv_u = torch.randn(G, U, 2 * HD, device=dev, dtype=dtype).transpose(0, 1)
    else:
        kv_u = torch.randn(U, G, 2 * HD, device=dev, dtype=dtype)
    new_kv = torch.randn(K, G, 2 * HD, device=dev, dtype=dtype)
    # Build overlapping windows: groups of rows share contiguous blocks of unique spots
    base_u = torch.randint(0, max(1, U - C2 + 1), (K,), device=dev, dtype=torch.int32)
    offs = torch.arange(C2, device=dev, dtype=torch.int32)[None, :]
    back = (base_u[:, None] + offs) % U
    tlim = torch.randint(0, C2, (K,), device=dev, dtype=torch.int32)
    tlim[0] = 0
    if K >= 2:
        tlim[1] = C2 - 1
    # Sparse distinct overlay positions per row (1..4 entries each, some <= tlim, some > tlim)
    wi_l, wj_l, ww_l = [], [], []
    for i in range(K):
        n_ov = 1 if K == 1 else (1 + (i % 4))
        used = set()
        for m in range(n_ov):
            pos = int((i * 17 + m * 29) % C2)
            if pos in used:
                continue
            used.add(pos)
            wi_l.append(i)
            wj_l.append((i + m) % K)
            ww_l.append(pos)
    wi = torch.tensor(wi_l, device=dev, dtype=torch.int32)
    wj = torch.tensor(wj_l, device=dev, dtype=torch.int32)
    ww = torch.tensor(ww_l, device=dev, dtype=torch.int32)
    bounds = torch.searchsorted(wi, torch.arange(K + 1, device=dev, dtype=torch.int32)).to(torch.int32)
    return q, kv_u, back, new_kv, tlim, bounds, wj, ww


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("H,G,HD", [(8, 8, 32), (4, 4, 64), (8, 8, 64), (8, 4, 32), (8, 4, 64), (8, 2, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("K,U,C2,head_major", [(1, 128, 128, False), (37, 256, 128, True), (64, 512, 256, False)])
def test_rows_sdpa_indexed_and_overlay_fwd_bwd_parity(H, G, HD, dtype, K, U, C2, head_major):
    from slm.rows_sdpa_kernel import can_rows_sdpa, can_rows_sdpa_idx, rows_sdpa_indexed, rows_sdpa_overlay

    dev = torch.device("cuda")
    q0, kv0, back, nk0, tlim, bounds, wj, ww = _make_sparse_case(K, U, C2, H, G, HD, dtype, dev, head_major=head_major)
    go = torch.randn(K, H, HD, device=dev, dtype=dtype)
    # Zero out half the rows of go (when K > 1) to test the exact zero-grad fast-exit in backward
    if K > 1:
        go[1::2] = 0

    # 1. FP64 exact reference
    q_r = q0.double().detach().requires_grad_(True)
    kv_r = kv0.double().detach().requires_grad_(True)
    nk_r = nk0.double().detach().requires_grad_(True)
    out_r = _ref_rows_sdpa_fp64(q_r, kv_r, back, nk_r, tlim, bounds, wj, ww)
    (out_r * go.double()).sum().backward()

    # 2. Zero-copy indexed kernel
    q_i = q0.detach().clone().requires_grad_(True)
    kv_i = kv0.detach().clone().requires_grad_(True)
    nk_i = nk0.detach().clone().requires_grad_(True)
    assert can_rows_sdpa_idx(q_i, kv_i, back, nk_i)
    out_i = rows_sdpa_indexed(q_i, kv_i, back, nk_i, tlim, bounds, wj, ww)
    (out_i * go).sum().backward()

    # 3. Dense overlay kernel (verifying G_MUL == 1 fix in rows_sdpa_overlay too)
    q_o = q0.detach().clone().requires_grad_(True)
    kv_o = kv0.detach().clone().requires_grad_(True)
    nk_o = nk0.detach().clone().requires_grad_(True)
    win_o = kv_o[back.long()]
    assert can_rows_sdpa(q_o, win_o, nk_o)
    out_o = rows_sdpa_overlay(q_o, win_o, nk_o, tlim, bounds, wj, ww)
    (out_o * go).sum().backward()

    fwd_tol = 2e-4 if dtype == torch.float32 else 2.5e-2
    bwd_tol = 5e-4 if dtype == torch.float32 else 6e-2
    for label, out_t, q_t, kv_t, nk_t in (
        ("indexed", out_i, q_i, kv_i, nk_i),
        ("overlay", out_o, q_o, kv_o, nk_o),
    ):
        assert (out_t.double() - out_r).abs().max().item() < fwd_tol, f"{label} fwd mismatch ({H}/{G}@{HD} {dtype})"
        assert (q_t.grad.double() - q_r.grad).abs().max().item() < bwd_tol, f"{label} dq mismatch ({H}/{G}@{HD} {dtype})"
        assert (kv_t.grad.double() - kv_r.grad).abs().max().item() < bwd_tol, f"{label} dkv mismatch ({H}/{G}@{HD} {dtype})"
        assert (nk_t.grad.double() - nk_r.grad).abs().max().item() < bwd_tol, f"{label} dnew mismatch ({H}/{G}@{HD} {dtype})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rows_sdpa_indexed_nan_not_masked():
    """Ensure a NaN in `go` is never misclassified as zero by the fast-exit check."""
    from slm.rows_sdpa_kernel import rows_sdpa_indexed

    dev = torch.device("cuda")
    for H, G, HD in ((4, 4, 32), (8, 4, 32)):
        q, kv_u, back, new_kv, tlim, bounds, wj, ww = _make_sparse_case(4, 128, 128, H, G, HD, torch.float32, dev)
        q.requires_grad_(True)
        kv_u.requires_grad_(True)
        new_kv.requires_grad_(True)
        out = rows_sdpa_indexed(q, kv_u, back, new_kv, tlim, bounds, wj, ww)
        go = torch.zeros_like(out)
        go[2, 0, 0] = float("nan")
        out.backward(go)
        assert torch.isnan(q.grad[2, 0]).any(), f"NaN in go was masked for {H}/{G}"
        assert torch.isfinite(q.grad[0]).all() and (q.grad[0] == 0).all()


def _small_cuda_cfg(n_head=8, kv_heads=8, head=32, **over):
    kw = dict(
        vocab=64, d=128, n_head=n_head, head=head, kv_heads=kv_heads,
        mlp=256, loop_mlp=256, coda_mlp=256, n_pre=1, n_loop=3, chunk=64,
        max_loops=4, cap=10, dk=32, dv=32, expand=256, active=8,
        near=False, coda=1, coda_n_head=n_head, coda_kv_heads=kv_heads,
        feed=True, slots=2, point=16, ahead=True, nowhere=True,
        point_mid=True, point_ctx=True, point_pos=True, point_pos_cap=1.5, point_span=True,
        aim_mlp=32, qk_norm=True, v_res=True, pre_canon=True, anchor=True,
        lanes=4, lane_k=2, pass_attn=16, pass_attn_heads=2, loopback=True,
        step_gate=16, step_gate_dx=True, halt_delta=True, mem_gate=True,
        loop_mid_kv=True, attn_gate=True, mem_read_heads=2,
    )
    kw.update(over)
    return Config(**kw)


def test_use_rows_idx_false_on_cpu():
    m = SLM(_small_cuda_cfg())
    assert not m._use_rows_idx(torch.randn(2, 128, 128))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_head,kv_heads,head", [(8, 8, 32), (4, 4, 64), (8, 4, 32)])
@pytest.mark.parametrize("mode", ["rows_tail", "rows_tail_k1", "rows_pass", "beyond_compact"])
def test_slm_indexed_vs_dense_windows_parity_cuda(n_head, kv_heads, head, mode):
    """End-to-end `SLM.loss()` parity between `rows_sdpa_indexed=True` and `False` in fp32 on CUDA,
    covering `_rows_tail` (including `K==1` `pad1`), `_rows_pass`, and `beyond()` with dynamic compaction."""
    dev = torch.device("cuda")
    torch.manual_seed(314)
    m_idx = SLM(_small_cuda_cfg(n_head=n_head, kv_heads=kv_heads, head=head)).to(dev).train()
    with torch.no_grad():
        m_idx.mhc_in.normal_(0, 0.15)
        m_idx.mhc_out.normal_(0, 0.15)
        m_idx.ares_out.normal_(0, 0.15)
        if mode == "rows_tail_k1":
            m_idx.halt.bias.fill_(2.5)
        elif mode == "rows_tail":
            m_idx.halt.bias.fill_(0.8)
        else:
            m_idx.halt.bias.fill_(0.6)
    m_ref = copy.deepcopy(m_idx)
    m_idx.rows_sdpa_indexed = True
    m_ref.rows_sdpa_indexed = False
    m_idx.alone = m_ref.alone = 1.0
    m_idx.alone_fed = m_ref.alone_fed = 1.0
    m_idx.beyond_cg = m_ref.beyond_cg = False

    B, T = 2, 128
    idx = torch.randint(4, m_idx.c.vocab, (B, T), device=dev)
    w = torch.ones(B, T, device=dev)
    think = torch.zeros(B, T, dtype=torch.bool, device=dev)
    calm = torch.ones(B, T, dtype=torch.bool, device=dev)
    thoughts = None

    if mode == "rows_tail_k1":
        think[0, 95] = True  # single running token -> exercises K == 1!
        rest = True
    elif mode == "rows_tail":
        think[:, 64:] = True
        rest = True
    elif mode == "rows_pass":
        think[:, 70:90] = True
        rest = False
    else:  # beyond_compact: chains of varying lengths (4..9) to trigger compaction in beyond()!
        m_idx.COMPACT_MIN_K = m_ref.COMPACT_MIN_K = 4
        think[:, 70:86] = True
        rest = False
        thoughts = torch.full((B, 9, m_idx.c.slots, T), -1, dtype=torch.long, device=dev)
        for bi in range(B):
            for k_i, pos in enumerate(range(70, 86)):
                steps = 4 + (k_i % 6)  # 4..9 steps -> some finish early, triggering compaction!
                thoughts[bi, :steps, 0, pos] = 5 + (k_i % 10)
                thoughts[bi, :steps, 1, pos] = 15 + (k_i % 10)

    assert m_idx._use_rows_idx(torch.empty(1, device=dev))
    torch.manual_seed(777)
    l_idx, _ = m_idx.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=rest, thoughts=thoughts, p_chain=1.0 if thoughts is not None else 0.0)
    torch.manual_seed(777)
    l_ref, _ = m_ref.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=rest, thoughts=thoughts, p_chain=1.0 if thoughts is not None else 0.0)

    assert abs(l_idx.item() - l_ref.item()) < 1e-4, f"{mode} ({n_head}/{kv_heads}@{head}) loss diff {abs(l_idx.item() - l_ref.item())}"
    l_idx.backward()
    l_ref.backward()
    max_gdiff = 0.0
    worst = ""
    for (n, p1), (_, p2) in zip(m_idx.named_parameters(), m_ref.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        g1 = torch.zeros_like(p1) if p1.grad is None else p1.grad
        g2 = torch.zeros_like(p2) if p2.grad is None else p2.grad
        d = (g1 - g2).abs().max().item()
        if d > max_gdiff:
            max_gdiff, worst = d, n
    assert max_gdiff < 2e-3, f"{mode} ({n_head}/{kv_heads}@{head}) grad diff {max_gdiff:.3e} on {worst}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_slm_indexed_compiled_fullgraph_bf16():
    """Verify `compile_conv(rows=True, coda=True)` traces `rows_sdpa_indexed` cleanly with `fullgraph=True`
    across `_rows_tail` (varying K including K==1 `pad1`) and `beyond()` with compaction in bf16 autocast."""
    dev = torch.device("cuda")
    torch.manual_seed(909)
    m_idx = SLM(_small_cuda_cfg(n_head=8, kv_heads=8, head=32)).to(dev).train()
    m_idx.COMPACT_MIN_K = 4
    m_ref = copy.deepcopy(m_idx)
    m_idx.rows_sdpa_indexed = True
    m_ref.rows_sdpa_indexed = False
    m_idx.alone = m_ref.alone = 1.0
    m_idx.alone_fed = m_ref.alone_fed = 1.0
    m_idx.compile_conv(workers=1, rows=True, coda=True)
    m_idx.beyond_cg = False  # force compiled quick_rows_tail / quick_rows_full indexed path

    B, T = 2, 128
    idx = torch.randint(4, m_idx.c.vocab, (B, T), device=dev)
    w = torch.ones(B, T, device=dev)
    calm = torch.ones(B, T, dtype=torch.bool, device=dev)

    # 1. Story _rows_tail with K == 1 (pad1) then K == 24 (verifies zero recompiles & exact parity)
    for think_slice in ([(0, 100)], [(0, p) for p in range(70, 82)] + [(1, p) for p in range(70, 82)]):
        think = torch.zeros(B, T, dtype=torch.bool, device=dev)
        for bi, pi in think_slice:
            think[bi, pi] = True
        m_idx.zero_grad(set_to_none=True)
        m_ref.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(42)
            li, _ = m_idx.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
            torch.manual_seed(42)
            lr, _ = m_ref.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
        assert abs(li.item() - lr.item()) < 5e-3, f"compiled _rows_tail K={len(think_slice)} diff {abs(li.item() - lr.item())}"
        li.backward()
        lr.backward()
        assert torch.isfinite(m_idx.loop[0].qkv.weight.grad).all()

    # 2. beyond() with compaction (fused quick_rows_full)
    think = torch.zeros(B, T, dtype=torch.bool, device=dev)
    think[:, 70:86] = True
    thoughts = torch.full((B, 9, m_idx.c.slots, T), -1, dtype=torch.long, device=dev)
    for bi in range(B):
        for k_i, pos in enumerate(range(70, 86)):
            steps = 4 + (k_i % 6)
            thoughts[bi, :steps, 0, pos] = 5 + (k_i % 10)
            thoughts[bi, :steps, 1, pos] = 15 + (k_i % 10)
    m_idx.zero_grad(set_to_none=True)
    m_ref.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(43)
        li, _ = m_idx.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=False, thoughts=thoughts, p_chain=1.0)
        torch.manual_seed(43)
        lr, _ = m_ref.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=False, thoughts=thoughts, p_chain=1.0)
    assert abs(li.item() - lr.item()) < 5e-3, f"compiled beyond diff {abs(li.item() - lr.item())}"
    li.backward()
    lr.backward()
    assert torch.isfinite(m_idx.loop[0].qkv.weight.grad).all()
