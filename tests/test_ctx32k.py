"""Unit & CUDA parity tests for the 32k-context + doubled-KV-window + expanded-dM stack (`exp/ctx32k`)."""
import random
from itertools import accumulate
from pathlib import Path

import pytest
import torch

import slm.data as D
import slm.layers as L
import slm.memory as M
import slm.model as Mod
import slm.tasks as T
from slm.stories import Corpus, story_conv
from slm.tok import BYTES, EOT, PAD, Vocab

REPO = Path(__file__).resolve().parents[1]
UNIGRAM = REPO / "runs/diag/words/unigram24k-mix18.json"
MIX22_TRAIN = REPO / "data/mix/mix22-train.json"


def _tok():
    return Vocab.load_file(str(UNIGRAM)) if UNIGRAM.exists() else BYTES


def _ref_doc_block_mask(doc_id: torch.Tensor, C: int):
    B, T_len = doc_id.shape
    doc_i32 = doc_id.to(torch.int32).contiguous()
    BS = 128
    NB = T_len // BS
    cb = C // BS
    d_blk = doc_i32.view(B, NB, BS)
    d_lo = d_blk.amin(dim=-1)
    d_hi = d_blk.amax(dim=-1)
    idx = torch.arange(NB, device=doc_i32.device)
    qb, kb = idx[:, None], idx[None, :]
    win = (kb <= qb) & ((kb // cb) >= (qb // cb) - 1)
    same_single = (
        (d_lo[:, :, None] == d_hi[:, :, None])
        & (d_lo[:, None, :] == d_hi[:, None, :])
        & (d_lo[:, :, None] == d_lo[:, None, :])
    )
    full_m = (kb < qb)[None] & win[None] & same_single
    overlap = (d_hi[:, None, :] >= d_lo[:, :, None]) & (d_lo[:, None, :] <= d_hi[:, :, None])
    partial_m = win[None] & overlap & ~full_m

    def _pack(mask):
        num = mask.sum(dim=-1, dtype=torch.int32).unsqueeze(1).contiguous()
        order = mask.to(torch.int8).argsort(dim=-1, descending=True, stable=True).to(torch.int32).unsqueeze(1).contiguous()
        return num, order

    kv_num, kv_idx = _pack(partial_m)
    fkv_num, fkv_idx = _pack(full_m)
    q_num, q_idx = _pack(partial_m.transpose(1, 2))
    fq_num, fq_idx = _pack(full_m.transpose(1, 2))
    return kv_num, kv_idx, fkv_num, fkv_idx, q_num, q_idx, fq_num, fq_idx


def test_batches_and_oow_chunk1024_32k_cpu():
    tok = _tok()
    assert D.most_sheets(32768) == 32
    assert D.most_sheets(4096) == 16
    assert D.most_sheets(512) == 2

    # Assert batch_tokens < max(lens) raises cleanly
    with pytest.raises(AssertionError):
        D.Batches(seed=1, tokens=24576, lens=[4096, 32768], chunk=1024, tok=tok)

    # Verify sheet_conv and oov_task_conv stay divisible by chunk=1024
    c_sh = T.sheet_conv(random.Random(7), 1024, 1024, tok)
    conv_t, _, _ = D.as_tensor([c_sh], 1024, 1024, D.most_sheets(1024))
    assert conv_t.shape[-1] == 1024

    # Verify TASK OOW reaches >16k at C=1024, L=32768 and >4k at C=1024, L=8192
    old_reach = T.REACH
    T.REACH = 36
    try:
        cum = list(accumulate([T.TRAIN.get(nm, w) for nm, _, w in T.TASKS]))
        max_8k = 0
        for i in range(20):
            c = T.conversation(random.Random(f"t8k-{i}"), 8192, 1024, tok, cum,
                               narrow=T.NARROW, near=T.NEAR, long_oow=1.0)
            max_8k = max(max_8k, max((len(t.toks) for t in c.turns), default=0))
        assert max_8k > 4000, f"expected >4k OOW turn at C=1024 L=8192, got max={max_8k}"

        max_32k = 0
        for i in range(16):
            c = T.conversation(random.Random(f"t32k-{i}"), 32768, 1024, tok, cum,
                               narrow=T.NARROW, near=T.NEAR, long_oow=1.0)
            max_32k = max(max_32k, max((len(t.toks) for t in c.turns), default=0))
        assert max_32k > 14000, f"expected >14k OOW turn at C=1024 L=32768, got max={max_32k}"
    finally:
        T.REACH = old_reach


def test_story_conv_whole_docs_no_midrow_clip(tmp_path):
    tok = _tok()
    # Create synthetic corpus with alternating 200-tok and 3000-tok prose docs
    short_doc = "The small boat drifted down the calm river past green trees. " * 15
    long_doc = "Science experiments show that careful measurement matters over many trials. " * 220
    p = tmp_path / "syn.txt"
    p.write_text("\n<|endoftext|>\n".join([short_doc, long_doc] * 20) + "\n<|endoftext|>\n", encoding="utf-8")
    c = Corpus(str(p), how="page", raw_utf8=True)
    clipped = 0
    total = 0
    long_seen = 0
    for i in range(40):
        conv = story_conv(random.Random(f"wd-{i}"), c, 4096, tok, whole_docs=True)
        assert conv.turns
        for t in conv.turns:
            total += 1
            if t.toks[-1] != EOT:
                clipped += 1
            if len(t.toks) > 2000:
                long_seen += 1
    assert clipped == 0, f"whole_docs=True clipped {clipped}/{total} turns that fit in max_len"
    assert long_seen >= 5, f"whole_docs=True starved long docs (only {long_seen} seen in 40 rows)"


def test_story_conv_whole_docs_preserves_dm_load_offsets(tmp_path):
    tok = _tok()
    dm_doc = (
        "Who discovered penicillin?\n<|reply|>\n"
        "<|think|>Need to check penicillin discovery.<|/think|>"
        "<|load|>penicillin<|res|>ok: Penicillin was discovered in 1928.<|/res|>"
        "<|sheet|>Penicillin was discovered by Alexander Fleming in 1928.<|/sheet|>"
        "Alexander Fleming discovered penicillin in 1928."
    )
    filler = "A short everyday story about a baker making bread in the morning. " * 40
    p = tmp_path / "dm.txt"
    p.write_text("\n<|endoftext|>\n".join([dm_doc, filler] * 10) + "\n<|endoftext|>\n", encoding="utf-8")
    c = Corpus(str(p), how="qa", raw_utf8=True)
    checked = 0
    for i in range(25):
        conv = story_conv(random.Random(f"dm-{i}"), c, 1024, tok, think_story=1.0, whole_docs=True)
        flat = [0] + [tid for t in conv.turns for tid in t.toks]
        for slug, abs_pos in conv.loads.items():
            assert slug in conv.sheets
            assert 0 < abs_pos < len(flat)
            checked += 1
    assert checked > 0


def test_oow_probe_ctx32k_case_builder():
    import sys
    sys.path.insert(0, str(REPO / "runs/diag"))
    import oow_probe as OP
    tok = _tok()
    data, _ = OP.build_cases(tok, n_per=1, long_ctx=True, ctx32k=True)
    for bk, lo in (("oow_16384", 15000), ("oow_32768", 30000)):
        assert bk in data
        toks = tok.enc(data[bk]["passage_fact"][0]["prompt"])
        assert len(toks) >= lo, f"{bk} prompt too short: {len(toks)}"


def test_model_chunk1024_expand16k_forward_step_parity_cpu():
    from slm.tok import ASST, BOS, USER
    cfg = Mod.Config(
        d=64, n_head=4, head=16, kv_heads=2, n_pre=1, n_loop=1, coda=1,
        coda_n_head=4, coda_kv_heads=2, mlp=128, loop_mlp=128, coda_mlp=128,
        chunk=1024, dk=32, dv=32, expand=16384, active=16, lex_ent=8192,
        mem_pre_loop=True, near=False, mem_read_heads=2, fed_once=True,
        point=16, feed=True, point_pos=True, point_span=True, point_span_mono=True,
        max_loops=2, cap=2,
    )
    torch.manual_seed(0)
    m = Mod.SLM(cfg).eval()
    # Non-zero lex_ent readout so strict 0..c-2 OOW parity at chunk=2 (pos >= 2048) is actively tested
    with torch.no_grad():
        m.lex_ent.o_ent.weight.normal_(0, 0.05)
    # 3 full chunks of 1024 = 3072 tokens: [BOS, USER, prompt..., ASST]
    idx = torch.randint(48, 58, (1, 3072))  # ASCII digits are valid lex_ent keys
    idx[0, 0] = BOS
    idx[0, 1] = USER
    idx[0, -1] = ASST
    with torch.no_grad():
        logits_f, *_ = m(idx, thr=0.5)
        st = m.init_state(1, idx.device)
        n_pre = m.prefill(idx[:, :3071], st)
        assert n_pre == 3071, f"prefill took {n_pre} != 3071"
        logits_last = m.step(idx[:, 3071], st)
    assert torch.allclose(logits_f[:, -1], logits_last, atol=1e-4, rtol=1e-3), (
        f"max diff={(logits_f[:, -1] - logits_last).abs().max().item()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("K", [16384, 32768])
def test_cuda_topk_large_K_exact_parity(K):
    from slm import topk_kernel as tk
    torch.manual_seed(123 + K)
    N, k = 128, 33
    # Include ties, negative zeros, and extremes
    sc_bf16 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    sc_bf16[:, :10] = -0.0
    sc_bf16[0, 100:140] = sc_bf16[0].max()
    assert tk.can_triton_topk(sc_bf16, k)
    tv, ti = tk.topk_bf16(sc_bf16, k)
    rv, ri = sc_bf16.float().topk(k, dim=-1, largest=True, sorted=True)
    # Values as sorted descending multisets + exact k-th element at [-1]
    assert torch.equal(tv.float().sort(dim=-1, descending=True).values, rv)
    assert torch.equal(tv[:, -1].float(), rv[:, -1])
    # Ascending key index invariant in [:, :-1]
    assert (ti[:, :-2] < ti[:, 1:-1]).all()
    # Verify gathered values match indices
    assert torch.equal(sc_bf16.gather(1, ti.long()), tv)

    # Tiled BF16 matmul+topk (including multi-tile N > block)
    q_bf16 = torch.randn(600, 64, device="cuda", dtype=torch.bfloat16)
    R_bf16 = torch.nn.functional.normalize(torch.randn(K, 64, device="cuda", dtype=torch.bfloat16), dim=-1)
    assert tk.can_triton_top_tiled(q_bf16, R_bf16, k)
    tv2, ti2 = tk.top_tiled_bf16(q_bf16, R_bf16, k, block=256)
    ref_sc = torch.mm(q_bf16, R_bf16.t())
    rv2, _ = ref_sc.float().topk(k, dim=-1)
    assert torch.equal(tv2.float().sort(dim=-1, descending=True).values, rv2)
    assert torch.equal(ref_sc.gather(1, ti2.long()), tv2)

    # FP32 untiled + tiled
    sc_f32 = torch.randn(N, K, device="cuda", dtype=torch.float32)
    sc_f32[1, 50:90] = sc_f32[1].max()
    assert tk.can_triton_topk_fp32(sc_f32, k)
    tv3, ti3 = tk.topk_fp32(sc_f32, k)
    rv3, _ = sc_f32.topk(k, dim=-1)
    assert torch.equal(tv3.sort(dim=-1, descending=True).values, rv3)
    assert torch.equal(sc_f32.gather(1, ti3.long()), tv3)

    q_f32 = torch.randn(600, 64, device="cuda", dtype=torch.float32)
    R_f32 = torch.nn.functional.normalize(torch.randn(K, 64, device="cuda", dtype=torch.float32), dim=-1)
    assert tk.can_triton_top_tiled_fp32(q_f32, R_f32, k)
    tv4, ti4 = tk.top_tiled_fp32(q_f32, R_f32, k, block=256)
    ref_sc4 = torch.mm(q_f32, R_f32.t())
    rv4, _ = ref_sc4.topk(k, dim=-1)
    assert torch.equal(tv4.sort(dim=-1, descending=True).values, rv4)
    assert torch.equal(ref_sc4.gather(1, ti4.long()), tv4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("T_len,C", [(16384, 512), (16384, 1024), (32768, 512), (32768, 1024)])
def test_cuda_doc_block_mask_tiled_exact_parity(T_len, C):
    torch.manual_seed(42 + T_len + C)
    B = 2
    doc_id = torch.zeros((B, T_len), dtype=torch.int16, device="cuda")
    for b in range(B):
        cur, d = 0, 0
        while cur < T_len:
            step = int(torch.randint(100, 6000, (1,)).item())
            nxt = min(T_len, cur + step)
            doc_id[b, cur:nxt] = d
            cur, d = nxt, d + 1
    got = L.block_mask_2chunk_doc(doc_id, C)[:8]
    ref = _ref_doc_block_mask(doc_id, C)
    for i, (g, r) in enumerate(zip(got, ref)):
        assert torch.equal(g, r), f"mismatch at tuple index {i} for T={T_len}, C={C}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_aim_post_pick_2048_parity():
    from slm import aim_kernel as ak
    torch.manual_seed(9)
    K, W = 16, 2048
    score = torch.randn(K, 2, W, device="cuda", dtype=torch.bfloat16)
    t = torch.randint(1024, 4096, (K,), device="cuda", dtype=torch.long)
    base = (t // 1024 - 1).clamp(min=0) * 1024
    assert ak.can_triton_aim_post_pick(score)
    f_t, l_t, m_t = ak.aim_post_pick_fused(score, t, base, span_lim=32)
    # Eager reference
    w = torch.arange(W, device="cuda")[None, :]
    valid = (base[:, None] + w) <= t[:, None]
    s0 = score[:, 0].float().masked_fill(~valid, float("-inf"))
    m_r, f_r = s0.max(dim=-1)
    s1_valid = valid & (w >= f_r[:, None]) & (w < f_r[:, None] + 32)
    l_r = score[:, 1].float().masked_fill(~s1_valid, float("-inf")).argmax(dim=-1)
    assert torch.equal(f_t, f_r)
    assert torch.equal(l_t, l_r)
    assert torch.allclose(m_t, m_r, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_end_to_end_32k_chunk1024_expand16k_fwd_bwd():
    """End-to-end 32,768-token forward + backward with chunk=1024, expand=16384, lex_ent=8192, dv=256, doc_mask."""
    cfg = Mod.Config(
        d=128, n_head=4, head=32, kv_heads=2, n_pre=1, n_loop=1, coda=1,
        coda_n_head=4, coda_kv_heads=2, mlp=256, loop_mlp=256, coda_mlp=256,
        chunk=1024, dk=64, dv=256, expand=16384, active=32, lex_ent=8192,
        mem_pre_loop=True, near=False, mem_read_heads=2, retro_bind=64, retro_heads=1,
        point=32, feed=True, point_pos=True, point_span=True, point_span_mono=True,
        max_loops=2, cap=2,
    )
    torch.manual_seed(7)
    m = Mod.SLM(cfg).cuda().train()
    m.mem.half = True
    idx = torch.randint(10, 200, (1, 32768), device="cuda")
    doc_id = torch.zeros((1, 32768), dtype=torch.int16, device="cuda")
    doc_id[0, 12000:26000] = 1
    doc_id[0, 26000:] = 2
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, *_ = m(idx, doc_id=doc_id)
        loss = logits[:, ::64].float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert m.mem.v.weight.grad is not None and torch.isfinite(m.mem.v.weight.grad).all()
    assert m.lex_ent.v_self.weight.grad is not None and torch.isfinite(m.lex_ent.v_self.weight.grad).all()
    assert m.lex_ent.o_ent.weight.grad is not None and torch.isfinite(m.lex_ent.o_ent.weight.grad).all()


def test_resume_grow_chunk_expand_lex_ent_cpu():
    """Verify a chunk=512 / expand=8192 / lex_ent=4096 checkpoint resumes cleanly into chunk=1024 / expand=16384 / lex_ent=8192."""
    base_kw = dict(
        d=64, n_head=4, head=16, kv_heads=2, n_pre=1, n_loop=1, coda=1,
        coda_n_head=4, coda_kv_heads=2, mlp=128, loop_mlp=128, coda_mlp=128,
        dk=32, dv=32, active=16, mem_pre_loop=True, near=False, mem_read_heads=2,
        point=16, feed=True, point_pos=True, point_span=True, point_span_mono=True,
        max_loops=2, cap=2,
    )
    m_old = Mod.SLM(Mod.Config(chunk=512, expand=8192, lex_ent=4096, **base_kw))
    m_new = Mod.SLM(Mod.Config(chunk=1024, expand=16384, lex_ent=8192, **base_kw))
    # Persistent state_dict keys must match 100% cleanly (R, lex hashes, point bases are non-persistent)
    m_new.load_state_dict(m_old.state_dict(), strict=True)
    assert torch.equal(m_new.mem.R[:8192], m_old.mem.R)
    assert m_new._pt_pos_basis.shape == (2048, 8)
    assert m_new._pt_span_basis.shape == (2048, 8)


def test_text_loss_chunk1024_on_512_len_cpu():
    """Verify apples-to-apples 512-token valid-adult text_loss works on chunk=1024 models via causal PAD padding."""
    from evaluate import text_loss
    cfg = Mod.Config(
        d=64, n_head=4, head=16, kv_heads=2, n_pre=1, n_loop=1, coda=1,
        coda_n_head=4, coda_kv_heads=2, mlp=128, loop_mlp=128, coda_mlp=128,
        chunk=1024, dk=32, dv=32, expand=4096, active=16, lex_ent=1024,
        mem_pre_loop=True, near=False, mem_read_heads=2, fed_once=True,
        max_loops=2, cap=2,
    )
    torch.manual_seed(0)
    m = Mod.SLM(cfg).eval()
    conv = torch.zeros((2, 4, 512), dtype=torch.int16)
    conv[:, 0] = torch.randint(48, 90, (2, 512), dtype=torch.int16)
    conv[:, 1, 10:] = 1
    sheets = torch.full((2, 1, 1024), PAD, dtype=torch.int16)
    load_at = torch.full((2, 1), -1, dtype=torch.int32)
    nats, n = text_loss(m, (conv, sheets, load_at))
    assert n == 2 * 502 and nats > 0 and torch.isfinite(torch.tensor(nats))


def test_preloop_beyond_cg_u_min_and_reset_sync_cpu(monkeypatch):
    """Verify `beyond_cg_u_min` picks the target U_TIERS floor and `reset()` syncs CUDA before tearing down pools."""
    from slm import beyond_cg as bcg

    cfg = Mod.Config(
        d=64, n_head=4, head=16, kv_heads=2, n_pre=1, n_loop=1, coda=1,
        coda_n_head=4, coda_kv_heads=2, mlp=128, loop_mlp=128, coda_mlp=128,
        chunk=1024, dk=32, dv=32, expand=4096, active=16, mem_pre_loop=True,
        near=False, mem_read_heads=2, max_loops=2, cap=2,
    )
    m = Mod.SLM(cfg)
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: ("pool", len(calls)))
    p1 = bcg.PreLoopBeyondCGPool(m)
    p2 = bcg.BeyondCGPool(m)
    p1.reset()
    p2.reset()
    assert calls == ["sync", "sync"], f"expected CUDA sync on both CG pool resets, got {calls}"
    # Check U_TIERS floor lookup
    m.beyond_cg_u_min = 32768
    u_min = int(getattr(m, "beyond_cg_u_min", 0) or 0)
    assert next((u for u in bcg.U_TIERS if max(8192, u_min) <= u), bcg.U_MAX) == 32768


def test_halt_2d_and_pass0_halt_2d_exact_fp64_parity_cpu():
    """Verify flat-2D `_halt_2d` and `_pass0_halt_2d` match 3D `(R, K, d)` / `(B, T, d)` outputs & grads to machine precision."""
    cfg = Mod.Config(
        d=64, n_head=4, head=16, kv_heads=2, n_pre=1, n_loop=1, coda=1,
        coda_n_head=4, coda_kv_heads=2, mlp=128, loop_mlp=128, coda_mlp=128,
        halt_delta=True, halt_best=True,
    )
    torch.manual_seed(0)
    m_ref = Mod.SLM(cfg).double().train()
    m_2d = Mod.SLM(cfg).double().train()
    m_2d.load_state_dict(m_ref.state_dict())

    h = torch.randn(4, 17, 64, dtype=torch.float64)
    xc = torch.randn(4, 17, 64, dtype=torch.float64)
    xp = torch.randn(4, 17, 64, dtype=torch.float64)

    s_ref = m_ref._halt(h, xc, xp)
    s_ref.sum().backward()
    s_2d = m_2d._halt_2d(h.reshape(-1, 64), xc.reshape(-1, 64), xp.reshape(-1, 64)).view(4, 17)
    s_2d.sum().backward()
    assert torch.allclose(s_ref, s_2d, atol=1e-13, rtol=1e-13)
    for p_r, p_2 in zip(m_ref._halt_params(), m_2d._halt_params()):
        assert torch.allclose(p_r.grad, p_2.grad, atol=1e-12, rtol=1e-12)

    # Also verify _pass0_halt dispatch with a mock compiled quick_pass0_halt
    m_ref.zero_grad(set_to_none=True)
    m_2d.zero_grad(set_to_none=True)
    m_2d.quick_pass0_halt = m_2d._pass0_halt_2d
    x_r = xc.clone().requires_grad_(True)
    x_2 = xc.clone().requires_grad_(True)
    hr, sr = m_ref._pass0_halt(x_r, xp)
    (hr.sum() + sr.sum()).backward()
    h2, s2 = m_2d._pass0_halt(x_2, xp)
    (h2.sum() + s2.sum()).backward()
    assert torch.allclose(hr, h2, atol=1e-13, rtol=1e-13)
    assert torch.allclose(sr, s2, atol=1e-13, rtol=1e-13)
    assert torch.allclose(x_r.grad, x_2.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_halt_2d_fx_graph_cache_cross_process_reload(tmp_path):
    """Regression test for PyTorch 2.14 FxGraphCache `KeyError: 'h'` on `_halt` / `_pass0_halt` reload."""
    import os, re, subprocess, sys
    from pathlib import Path

    cache_dir = tmp_path / "inductor_cache"
    cache_dir.mkdir()
    wt = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": wt,
        "TORCHINDUCTOR_CACHE_DIR": str(cache_dir),
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    })
    worker = (
        "import sys, torch\n"
        "import torch.fx.experimental._config as _fxc\n"
        "if hasattr(_fxc, 'use_duck_shape'): _fxc.use_duck_shape = False\n"
        "import torch._functorch.config as _fc\n"
        "if hasattr(_fc, 'autograd_cache_allow_custom_autograd_functions'): _fc.autograd_cache_allow_custom_autograd_functions = True\n"
        "from slm.model import Config, SLM\n"
        "phase = sys.argv[1]\n"
        "torch.manual_seed(0)\n"
        "cfg = Config(d=128, n_head=4, head=32, kv_heads=2, n_pre=1, n_loop=1, coda=1,"
        " coda_n_head=4, coda_kv_heads=2, mlp=256, loop_mlp=256, coda_mlp=256, halt_delta=True, halt_best=True)\n"
        "m = SLM(cfg).cuda().train()\n"
        "m.quick_halt_only = torch.compile(m._halt_2d, fullgraph=True, dynamic=True)\n"
        "m.quick_pass0_halt = torch.compile(m._pass0_halt_2d, fullgraph=True, dynamic=True)\n"
        "shapes = [(4, 64), (6, 96)] if phase == 'p1' else [(5, 80), (7, 112)]\n"
        "for R, K in shapes:\n"
        "    h = torch.randn(R, K, 128, device='cuda', dtype=torch.bfloat16)\n"
        "    xc = torch.randn(R, K, 128, device='cuda', dtype=torch.bfloat16)\n"
        "    xp = torch.randn(R, K, 128, device='cuda', dtype=torch.bfloat16)\n"
        "    with torch.amp.autocast('cuda', dtype=torch.bfloat16):\n"
        "        s = m.quick_halt_only(h.reshape(-1, 128), xc.reshape(-1, 128), xp.reshape(-1, 128)).view(R, K)\n"
        "        ho, so = m._pass0_halt(xc.clone().requires_grad_(True), xp)\n"
        "    (s.float().sum() + ho.float().sum() + so.float().sum()).backward()\n"
        "torch.cuda.synchronize()\n"
    )
    for phase in ("p1", "p2"):
        r = subprocess.run([sys.executable, "-c", worker, phase], cwd=wt, env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"{phase} failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        if phase == "p1":
            for sub in ("fxgraph", "aotautograd"):
                d = cache_dir / sub
                if not d.exists():
                    continue
                for p in d.rglob("*"):
                    if not p.is_file():
                        continue
                    data = p.read_bytes()
                    non_t = {
                        m.decode()
                        for m in re.findall(rb"L\['([a-zA-Z_][a-zA-Z0-9_]*)'\]", data)
                        if not re.fullmatch(r"t\d+", m.decode())
                    }
                    assert not non_t, f"Leaked non-tN guard symbol(s) {non_t} in {p}"




