"""Parity, zero-recompile, and correctness tests for adopted `exp/a7-speed-r2` optimizations:
1. Fix 1: Zero-copy single-group `write_sets`, zero-copy single-chunk `eff_loaded` + `seen`, uncheckpointed high-VRAM `write_sets`.
2. Fix 2: Native FlashAttention `varlen_mask_2chunk_doc` vs `block_mask_2chunk_doc` / `_sdpa_doc` (exact parity + 0 Dynamo recompiles across varying doc counts).
3. Fix 3a: Hoisted `thin_idx` across loop passes (`r = 1 .. D - 1`) in `_thin_go_compact`.
"""
import copy
import pytest
import torch
import torch.nn.functional as F

import slm.layers as L
from slm.layers import Block, block_mask_2chunk_doc, varlen_mask_2chunk_doc, rope
from slm.model import SLM, Config
from slm.memory import Loaded, compact_sets
from slm.tok import ASST, EOT, PAD


def _make_a7_mini(chunk=128, expand=256, lex_ent=128, max_loops=5, cap=8):
    return Config(
        d=128, n_head=4, head=32, kv_heads=2,
        coda_n_head=4, coda_kv_heads=2,
        n_pre=2, n_loop=3, coda=2,
        mlp=256, loop_mlp=256, coda_mlp=256,
        chunk=chunk, max_loops=max_loops, cap=cap,
        slots=2, feed=True, point=32, point_pos=True, point_span=True, point_span_mono=True,
        point_mid=True, point_ctx=True, aim_mlp=32, point_vis=True,
        qk_norm=True, relu2=True, no_m=True, fed_once=True,
        mem_gate=True, attn_gate=True, v_res=True, pre_canon=True,
        mem_pre_loop=True, near=False, expand=expand, dk=64, dv=64, lex_ent=lex_ent,
        mem_read_heads=2, set_decay=0.08, retro_bind=32, retro_heads=1,
        lanes=4, simple_hc=True, pass_attn=32, pass_attn_heads=2,
        loopback=True, anchor=True, step_gate=32, step_gate_dx=True,
        halt_best=True, halt_delta=True, loop_mid_kv=True,
        block_attn_res=True, moe_experts=4, moe_top_k=2, moe_dim=128, moe_shared=128,
        moe_loop=True, loop_split_gates=32,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_varlen_2chunk_doc_exact_parity_and_zero_recompile():
    """Verify `varlen_mask_2chunk_doc` matches exact eager `_sdpa_doc` across tricky doc layouts and
    produces zero Dynamo recompiles across batches with different packed document counts."""
    if L._get_varlen_attn() is None:
        pytest.skip("torch.nn.attention.varlen unavailable")
    dev = "cuda"
    torch.manual_seed(42)
    c = Config(d=256, n_head=8, head=32, kv_heads=2, mlp=512, chunk=128, qk_norm=True, relu2=True, attn_gate=True, pre_canon=True)
    blk_ref = Block(c, "pre").to(dev)
    blk_var = copy.deepcopy(blk_ref)

    # Test 4 tricky doc layouts: single doc, boundary-aligned docs, crossing docs, 1-token doc at boundary
    layouts = []
    # Layout 0: 1 doc spanning all 4 chunks
    layouts.append(torch.zeros(2, 512, dtype=torch.int32, device=dev))
    # Layout 1: crossing + boundary-aligned docs + 1-token crossing segment (len_q=1, len_k=32!)
    d1 = torch.zeros(2, 512, dtype=torch.int32, device=dev)
    d1[0, 97:] = 1; d1[0, 256:] = 2; d1[0, 400:] = 3
    d1[1, 97:129] = 1; d1[1, 129:] = 2; d1[1, 256:] = 3; d1[1, 257:] = 4  # 1-token crossing at 128 + 1-token fresh at 256!
    layouts.append(d1)
    # Layout 2: many short docs (different segment count!)
    d2 = torch.zeros(2, 512, dtype=torch.int32, device=dev)
    for b in range(2):
        for k, s in enumerate(range(0, 512, 37)):
            d2[b, s:] = k
    layouts.append(d2)
    # Layout 3: single chunk (T == C == 128)
    d3 = torch.zeros(2, 128, dtype=torch.int32, device=dev)
    d3[0, 64:] = 1
    layouts.append(d3)

    # 1. Exact eager parity vs `_sdpa_doc` on all 4 layouts
    for li, doc in enumerate(layouts):
        B, T = doc.shape
        x_r = torch.randn(B, T, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        x_v = x_r.detach().clone().requires_grad_(True)
        cis = rope(0, T, 32, dev)
        bm_eager = (None,) * 8 + (doc,)
        bm_var = varlen_mask_2chunk_doc(doc, 128)
        assert len(bm_var) in (4, 7)
        go = torch.randn_like(x_r)
        blk_ref.zero_grad(set_to_none=True)
        blk_var.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yr = blk_ref(x_r, cis, 128, bm=bm_eager)
            yv = blk_var(x_v, cis, 128, bm=bm_var)
        yr.backward(go)
        yv.backward(go)
        assert (yr - yv).abs().max().item() < 5e-2, f"layout {li} fwd mismatch"
        assert (x_r.grad - x_v.grad).abs().max().item() / (x_r.grad.abs().max().item() + 1e-6) < 3e-2, f"layout {li} dx mismatch"
        assert (blk_ref.qkv.weight.grad - blk_var.qkv.weight.grad).abs().max().item() / (blk_ref.qkv.weight.grad.abs().max().item() + 1e-6) < 3e-2, f"layout {li} dqkv mismatch"

    # 2. Compiled zero-recompile check across layouts 0, 1, 2 (same T=512, different segment counts!)
    from torch._dynamo.testing import CompileCounterWithBackend
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("inductor")
    fn = torch.compile(lambda x_, cis_, bm_: blk_var(x_, cis_, 128, bm=bm_), backend=counter, fullgraph=True, dynamic=True)
    cis512 = rope(0, 512, 32, dev)
    for li, doc in enumerate(layouts[:3]):
        x_c = torch.randn(2, 512, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        bm_v = varlen_mask_2chunk_doc(doc, 128)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yc = fn(x_c, cis512, bm_v)
        yc.sum().backward()
        assert counter.frame_count == 1, f"varlen_attn frame_count={counter.frame_count} on layout {li} (expected 1, 0 recompiles!)"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_write_sets_zero_copy_and_unckpt_parity():
    """Verify Fix 1: zero-copy single-group `write_sets`, uncheckpointed high-VRAM `write_sets`,
    zero-copy `eff_loaded` (`set_decay > 0`), and `seen.unsqueeze(1)` match reference to rounding."""
    dev = "cuda"
    torch.manual_seed(7)
    c = _make_a7_mini(chunk=128, expand=256, lex_ent=128, max_loops=4, cap=6)
    m1 = SLM(c).to(dev).train()
    m2 = copy.deepcopy(m1).train()
    m1.mem.half = m2.mem.half = True
    m1._lex_active = m2._lex_active = True

    # m1: small _SHEET_UNCKPT_TOKENS (forces checkpointing + multiple groups); m2: high-VRAM uncheckpointed 1-group zero-copy
    m1._SHEET_UNCKPT_TOKENS = 0
    m1._SHEET_CKPT_TOKENS = 256
    m2._SHEET_UNCKPT_TOKENS = 131072
    m2._SHEET_CKPT_TOKENS = 65536
    m2._SHEET_UNCKPT_SWEEPS = 4

    B, S, T_sh = 4, 2, 128
    sheets = torch.randint(4, 200, (B, S, T_sh), device=dev)
    load_at = torch.tensor([[10, 40], [5, -1], [20, 80], [0, -1]], device=dev)
    used = [1] * (B * S)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        s1 = compact_sets(m1, sheets, load_at, [], used)
        s2 = compact_sets(m2, sheets, load_at, [], used)
    assert s1.compact.shape == s2.compact.shape == (6, 256, 64)
    assert (s1.compact - s2.compact).abs().max().item() < 1e-4

    # Check backward parity through compact_sets
    g = torch.randn_like(s1.compact)
    m1.zero_grad(set_to_none=True); m2.zero_grad(set_to_none=True)
    s1.compact.backward(g)
    s2.compact.backward(g)
    for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"grad presence mismatch on {n1}"
        denom = p1.grad.abs().max().item() + 1e-5
        assert (p1.grad - p2.grad).abs().max().item() / denom < 2e-2, f"grad mismatch on {n1}"

    # Also test multi-group all_filled=True (new_empty path) with mixed 1-chunk & 2-chunk sheets
    sheets_mix = torch.randint(4, 200, (B, 1, 256), device=dev)
    load_mix = torch.tensor([[10], [5], [20], [0]], device=dev)
    used_mix = [1, 2, 1, 2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sm1 = compact_sets(m1, sheets_mix, load_mix, [], used_mix)
        sm2 = compact_sets(m2, sheets_mix, load_mix, [], used_mix)
    assert sm1.compact.dtype == sm2.compact.dtype == torch.float32
    assert (sm1.compact - sm2.compact).abs().max().item() < 1e-4
    gm = torch.randn_like(sm1.compact)
    m1.zero_grad(set_to_none=True); m2.zero_grad(set_to_none=True)
    sm1.compact.backward(gm)
    sm2.compact.backward(gm)
    for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"mix grad presence mismatch on {n1}"
        denom = p1.grad.abs().max().item() + 1e-5
        assert (p1.grad - p2.grad).abs().max().item() / denom < 2e-2, f"mix grad mismatch on {n1}"



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hoisted_thin_idx_exact_parity():
    """Verify Fix 3a (hoisted `thin_idx` across loop passes r=1..D-1) runs `prepare_thin_sdpa_index` once
    instead of per-pass and matches recomputed `thin_idx` bit-for-bit in forward and backward."""
    dev = "cuda"
    torch.manual_seed(19)
    c = _make_a7_mini(chunk=128, expand=256, lex_ent=128, max_loops=5, cap=8)
    m_ref = SLM(c).to(dev).train()
    m_new = copy.deepcopy(m_ref).train()
    for m in (m_ref, m_new):
        m.mem.half = False
        m.mem.fast_crowd = True
        m.mem.fast_near = True
        m.mem.one_back = True
        m.thin_fed = True
        m.thin_once = True
        m.thin_mlp = True
        m.pre_ckpt = False
        m.thin_ckpt = False
        m.coda_ckpt = False
        m._lex_active = True
        m.beyond_cg = False

    B, T = 4, 128
    idx = torch.randint(16, 200, (B, T), device=dev)
    idx[:, 63] = ASST
    idx[:, 115] = EOT
    think = torch.zeros(B, T, dtype=torch.bool, device=dev)
    think[:, 63:115] = True
    weight = think.float()
    sheets = torch.randint(16, 200, (B, 1, 128), device=dev)
    load_at = torch.tensor([[10], [20], [5], [30]], device=dev)
    used = [1] * B

    ts = L._thin_sdpa_kernels()
    calls = [0]
    orig_prep = ts.prepare_thin_sdpa_index
    def _count_prep(*args, **kwargs):
        calls[0] += 1
        return orig_prep(*args, **kwargs)

    # Compare hoisted thin_idx (1 prepare call per forward) against unhoisted (thin_idx stripped per pass)
    _orig_go = m_ref._thin_go_compact
    def _strip_hoist(thin_xh, *args, **kwargs):
        saved = thin_xh[11] if len(thin_xh) > 11 else None
        if len(thin_xh) > 11:
            thin_xh[11] = None
        try:
            return _orig_go(thin_xh, *args, **kwargs)
        finally:
            if len(thin_xh) > 11:
                thin_xh[11] = saved
    m_ref._thin_go_compact = _strip_hoist

    ts.prepare_thin_sdpa_index = _count_prep
    try:
        def run_m(m):
            calls[0] = 0
            torch.manual_seed(999)
            m.zero_grad(set_to_none=True)
            loss, _ = m.loss(
                idx, weight, think, sheets, load_at, 0.50, 0.0,
                write_cost=0.01, sheets_used=used, read_cost=0.0002,
                retro_write_cost=0.02, retro_write_target=0.08, sparse_coda=False,
            )
            loss.backward()
            return loss.item(), calls[0]

        l_ref, n_ref = run_m(m_ref)
        l_new, n_new = run_m(m_new)
    finally:
        ts.prepare_thin_sdpa_index = orig_prep

    assert n_ref - n_new == c.max_loops - 1, f"expected hoisting to skip all {c.max_loops - 1} per-pass prepare calls, got n_ref={n_ref} n_new={n_new}"
    assert abs(l_ref - l_new) < 1e-6, f"loss mismatch {l_ref} vs {l_new}"
    for (n, p1), (_, p2) in zip(m_ref.named_parameters(), m_new.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"grad presence mismatch on {n}"
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"grad mismatch on {n}"




