"""Regression tests for aligned ragged decoding (`align=True`), stream compaction (`compact=True`),
`_dM_zero_ref` invalidation, and fused Triton decode kernels (`aim_post_pick_fused`, per-stream RoPE)."""
import pytest
import torch

from slm.harness import MemFS, Stream, _prefill_aligned, run
from slm.model import Config, SLM
from slm.tok import ASST, BOS, END, EOT, PAD, USER


def _full_cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, mlp=64,
        n_pre=2, n_loop=2, coda=1, chunk=8, max_loops=3, cap=6,
        dk=16, dv=16, expand=32, active=4, near=True,
        feed=True, slots=2, point=8, ahead=True, nowhere=True,
        point_mid=True, point_ctx=True, point_pos=True, point_pos_cap=3.0,
        point_span=True, point_vis=True, point_vis_cap=1.5,
        v_res=True, pre_canon=True, loop_mid_kv=True,
        lanes=3, pass_attn=8, mem_gate=True, step_gate=8, halt_delta=True, qk_norm=True,
        lex_ent=32, retro_bind=8, retro_heads=1, fed_once=True,
    )
    base.update(kw)
    return Config(**base)


@torch.no_grad()
def test_aligned_and_compact_fp64_parity():
    """Variable-length prompts crossing chunk 0/1/2/3 boundaries + chunk-crossing generation must match
    independent B=1 decoding to fp64 precision (logits, tokens, thoughts, passes, tokens count)."""
    torch.manual_seed(17)
    m = SLM(_full_cfg()).double().eval()
    # Prompts of lengths 4, 7, 8, 9, 15, 16, 17, 25 (with BOS+USER+ASST -> spans chunks 0, 1, 2, 3!)
    prompts = [
        "abcd",
        "hello w",
        "12345678",
        "nine char",
        "fifteen chars!!",
        "sixteen chars!!!",
        "seventeen chars!!",
        "twenty five characters ok",
    ]
    # 1. Exact sequential B=1 reference
    ref_ans, ref_th, ref_thoughts, ref_each = [], [], [], []
    for p in prompts:
        s = Stream(MemFS(), {}, m.tok, max_gen=14, max_think=6)
        s.user(p)
        st = m.init_state(1, torch.device("cpu"))
        st["each"] = torch.zeros(1, 2, dtype=torch.long)
        th = [[]]
        run(m, [s], st, thr=0.5, thoughts=th)
        ref_ans.append(list(s.answer))
        ref_th.append([list(tb) for tb in s.think_blocks])
        ref_thoughts.append(th[0])
        ref_each.append(st["each"][0].tolist())

    # 2. Batched align=True, compact=True
    streams = [Stream(MemFS(), {}, m.tok, max_gen=14, max_think=6) for _ in prompts]
    for s, p in zip(streams, prompts):
        s.user(p)
    st_b = m.init_state(len(prompts), torch.device("cpu"))
    st_b["each"] = torch.zeros(len(prompts), 2, dtype=torch.long)
    th_b = [[] for _ in prompts]
    run(m, streams, st_b, thr=0.5, thoughts=th_b, compact=True, align=True)

    for i, s in enumerate(streams):
        assert list(s.answer) == ref_ans[i], f"stream {i} answer mismatch"
        assert [list(tb) for tb in s.think_blocks] == ref_th[i], f"stream {i} think mismatch"
        assert th_b[i] == ref_thoughts[i], f"stream {i} thoughts mismatch"
        assert st_b["each"][i].tolist() == ref_each[i], f"stream {i} each mismatch"

    # 3. Direct step() logit parity right after `_prefill_aligned` across chunk boundaries
    streams2 = [Stream(MemFS(), {}, m.tok) for _ in prompts]
    for s, p in zip(streams2, prompts):
        s.user(p)
    st_a = m.init_state(len(prompts), torch.device("cpu"))
    ord_p = _prefill_aligned(m, streams2, st_a, overlay=True, dev=torch.device("cpu"))
    logits_a = m.step(torch.full((len(prompts),), ASST, dtype=torch.long), st_a, overlay=True, thr=0.5, head=True)

    for rank, oi in enumerate(ord_p):
        toks = [BOS, USER] + m.tok.enc(prompts[oi])
        st1 = m.init_state(1, torch.device("cpu"))
        for t in toks:
            m.step(torch.tensor([t]), st1, overlay=True, thr=0.5, head=False)
        logits_1 = m.step(torch.tensor([ASST]), st1, overlay=True, thr=0.5, head=True)[0]
        assert torch.allclose(logits_a[rank], logits_1, atol=1e-11, rtol=1e-11), (
            f"stream {oi} max diff {(logits_a[rank] - logits_1).abs().max().item()}"
        )


    # 4. Stress `deep` (r >= max_loops) + `slide_rows` + `_compact_state` together at low halt bias!
    m.halt.bias.data.fill_(-8.0)
    m.says.bias.data.fill_(5.0)
    ref_deep, ref_each_d = [], []
    for p in prompts[:4]:
        s = Stream(MemFS(), {}, m.tok, max_gen=10, max_think=4)
        s.user(p)
        st = m.init_state(1, torch.device("cpu"))
        st["each"] = torch.zeros(1, 2, dtype=torch.long)
        run(m, [s], st, thr=0.5)
        ref_deep.append(list(s.answer))
        ref_each_d.append(st["each"][0].tolist())
    streams_d = [Stream(MemFS(), {}, m.tok, max_gen=10, max_think=4) for _ in prompts[:4]]
    for s, p in zip(streams_d, prompts[:4]):
        s.user(p)
    st_d = m.init_state(4, torch.device("cpu"))
    st_d["each"] = torch.zeros(4, 2, dtype=torch.long)
    run(m, streams_d, st_d, thr=0.5, compact=True, align=True)
    for i, s in enumerate(streams_d):
        assert list(s.answer) == ref_deep[i], f"deep stream {i} answer mismatch"
        assert st_d["each"][i].tolist() == ref_each_d[i], f"deep stream {i} each mismatch"


@torch.no_grad()
def test_dm_zero_ref_invalidation():
    """`_dM_zero_ref` must invalidate on chunk-end consolidation AND in-place `<load>` writes."""
    torch.manual_seed(23)
    m = SLM(_full_cfg(chunk=4, lex_ent=0, retro_bind=0)).double().eval()
    st = m.init_state(2, torch.device("cpu"))
    assert st["_dM_zero_ref"] is st["dM"] and st["dM"]._version == 0
    # In-place mutation (e.g. <load> set add) bumps `_version` immediately
    st["dM"][0] += 1.0
    assert st["dM"]._version > 0

    # Chunk-end consolidation removes `_dM_zero_ref` even if memory address is reused
    st2 = m.init_state(2, torch.device("cpu"))
    for t in [BOS, USER, 65, 66]:
        m.step(torch.tensor([t, t]), st2, overlay=True, thr=0.5, head=False)
    assert "_dM_zero_ref" not in st2
    assert st2["dM"].abs().sum().item() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_aim_post_pick_triton_parity():
    """Single-launch Triton `aim_post_pick_fused` must match eager `_aim_post` + argmax."""
    from slm.aim_kernel import aim_post_pick_fused

    torch.manual_seed(31)
    m = SLM(_full_cfg(d=64, n_head=4, kv_heads=2, chunk=32, point=16)).cuda().eval()
    B, W = 6, 2 * m.c.chunk
    h = torch.randn(B, m.c.d, device="cuda")
    keys = torch.randn(B, W, 3 * m.c.point, device="cuda")
    b = torch.arange(B, device="cuda")
    t = torch.tensor([3, 12, 31, 32, 48, 63], device="cuda")
    vis = torch.rand(B, 2, W, device="cuda")

    score, hq, ask_n, base = m._aim_dots(h, keys, b, t)
    masked_ref, null_ref = m._aim_post(score, hq, ask_n, t, base, with_null=True, vis=vis)
    w = torch.arange(W, device="cuda")
    first_ref = masked_ref[:, 0].argmax(-1)
    last_ref = masked_ref[:, 1].masked_fill(
        (w < first_ref[:, None]) | (w >= first_ref[:, None] + W), float("-inf")
    ).argmax(-1)
    max0_ref = masked_ref[:, 0].max(-1).values.float()

    first_t, last_t, max0_t = aim_post_pick_fused(
        score, t, base, W,
        pw=m.aim_pos(hq), pbasis=m._pt_pos_basis, pos_cap=m.c.point_pos_cap,
        vw=m.aim_vis(hq), vis=vis, vis_cap=m.c.point_vis_cap,
        sw=m.aim_span(hq), sbasis=m._pt_pos_basis,
    )
    assert torch.equal(first_t, first_ref)
    assert torch.equal(last_t, last_ref)
    assert torch.allclose(max0_t, max0_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_step_kernel_batched_cis_parity():
    """Fused Triton `qkv_rope_v_step` & `kv_rope_v_step` must match PyTorch with per-stream `cis`."""
    from slm.layers import Block, rope
    from slm.step_kernel import kv_rope_v_step, qkv_rope_v_step

    torch.manual_seed(41)
    c = _full_cfg(d=64, n_head=4, kv_heads=2)
    blk = Block(c, group="loop", v_res=True).cuda().eval()
    B = 5
    x = torch.randn(B, 1, c.d, device="cuda")
    v0 = torch.randn(B, blk.g, 1, blk.hd, device="cuda")
    pos = torch.tensor([0, 7, 19, 64, 127], device="cuda")
    cis = rope(0, 128, c.hd, x.device, grown=True)[pos][:, None]  # (B, 1, 1, 1, hd/2, 2)

    xn = blk.n1(x)
    qkv = blk.qkv(xn)
    q_t, kv_t = qkv_rope_v_step(qkv, cis, blk.gq, blk.gk, v0, blk.v_lam, blk.h, blk.g, blk.hd)
    q_r, kv_r = blk.keys(x, cis, v0)
    assert torch.allclose(q_t, q_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kv_t, kv_r, atol=1e-5, rtol=1e-5)

    kv_in = torch.nn.functional.linear(xn, blk.qkv.weight[blk.h * blk.hd:])
    kvo_t = kv_rope_v_step(kv_in, cis, blk.gk, v0, blk.v_lam, blk.g, blk.hd)
    assert torch.allclose(kvo_t, kv_r, atol=1e-5, rtol=1e-5)
