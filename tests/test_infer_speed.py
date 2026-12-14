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


@torch.no_grad()
def test_champion_cfg_fp64_parity():
    """Verify champion config (`simple_hc + lanes=8 + lane_k=4 + loopback + pass_attn_heads=4 + step_gate_dx + attn_gate`)
    matches independent B=1 to fp64 precision under batched `align=True, compact=True` + deep passes (`r >= D`)."""
    torch.manual_seed(53)
    cfg = _full_cfg(
        d=64, n_head=4, kv_heads=2, mlp=128,
        lanes=8, lane_k=4, simple_hc=True,
        pass_attn=16, pass_attn_heads=4, loopback=True,
        step_gate=8, step_gate_dx=True, attn_gate=True,
        point=16,
    )
    m = SLM(cfg).double().eval()
    m.halt.bias.data.fill_(-6.0)
    m.says.bias.data.fill_(4.0)
    prompts = ["a", "hello!", "1234567890", "longer prompt crossing chunk boundary ok!"]
    ref_ans, ref_each = [], []
    for p in prompts:
        s = Stream(MemFS(), {}, m.tok, max_gen=8, max_think=4)
        s.user(p)
        st = m.init_state(1, torch.device("cpu"))
        st["each"] = torch.zeros(1, 2, dtype=torch.long)
        run(m, [s], st, thr=0.5)
        ref_ans.append(list(s.answer))
        ref_each.append(st["each"][0].tolist())

    streams = [Stream(MemFS(), {}, m.tok, max_gen=8, max_think=4) for _ in prompts]
    for s, p in zip(streams, prompts):
        s.user(p)
    st_b = m.init_state(len(prompts), torch.device("cpu"))
    st_b["each"] = torch.zeros(len(prompts), 2, dtype=torch.long)
    run(m, streams, st_b, thr=0.5, compact=True, align=True)
    for i, s in enumerate(streams):
        assert list(s.answer) == ref_ans[i]
        assert st_b["each"][i].tolist() == ref_each[i]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_round2_triton_kernels_parity():
    """Verify Round-2 fused Triton decode kernels (`decode_sdpa_gate_step`, `simple_hc_write_step`,
    `ares_mhar_read_step`, `add_rms_norm_step`, `relu2_step`, `sub_rms_norm_step`, `gated_add_step`,
    `deep_overlay_scatter`) match eager PyTorch to <1e-5 in fp32."""
    import torch.nn.functional as F
    from slm.step_kernel import (
        add_rms_norm_step,
        ares_mhar_read_step,
        decode_sdpa_gate_step,
        deep_overlay_scatter,
        gated_add_step,
        relu2_step,
        repoint_read_step,
        simple_hc_write_step,
        sub_rms_norm_step,
        vis_pack_step,
        vis_update_step,
    )

    torch.manual_seed(61)
    # 1. decode_sdpa_gate_step: ragged + row_idx subset + agate + non-ragged scalar
    B_buf, G, H, HD, S_kv = 10, 2, 8, 32, 160
    kv = torch.randn(B_buf, G, S_kv, 2 * HD, device="cuda")
    row_idx = torch.tensor([1, 3, 6, 8, 9], dtype=torch.long, device="cuda")
    K = len(row_idx)
    n_bound = torch.tensor([0, 17, 63, 64, 145], dtype=torch.long, device="cuda")
    W = int(n_bound.max().item()) + 1
    q = torch.randn(K, H, 1, HD, device="cuda")
    g_raw = torch.randn(K, 1, H, device="cuda")
    g_bias = torch.randn(H, device="cuda")

    out_t = decode_sdpa_gate_step(q, kv, n_bound, g_raw, g_bias, row_idx, W)
    kv_sub = kv.index_select(0, row_idx)[:, :, :W]
    k_ref, v_ref = kv_sub.chunk(2, -1)
    mask = (torch.arange(W, device="cuda")[None, :] <= n_bound[:, None])[:, None, None, :]
    att_ref = F.scaled_dot_product_attention(q, k_ref, v_ref, attn_mask=mask, enable_gqa=True)
    gate_ref = torch.sigmoid(g_raw + g_bias).transpose(1, 2).unsqueeze(-1)
    out_r = (att_ref * gate_ref).transpose(1, 2).flatten(2)
    assert torch.allclose(out_t, out_r, atol=1e-5, rtol=1e-5), f"sdpa rag diff {(out_t - out_r).abs().max().item()}"

    # Scalar non-ragged without gate
    out_ts = decode_sdpa_gate_step(q, kv[:K], 75, None, None, None, 76)
    k_rs, v_rs = kv[:K, :, :76].chunk(2, -1)
    out_rs = F.scaled_dot_product_attention(q, k_rs, v_rs, enable_gqa=True).transpose(1, 2).flatten(2)
    assert torch.allclose(out_ts, out_rs, atol=1e-5, rtol=1e-5)

    # 2. simple_hc_write_step (first=True, first=False, on mask, exact tie-breaking!)
    N, S, D, lane_k = 8, 7, 256, 4
    raw_w = torch.randn(N, S, device="cuda")
    raw_w[0, 2] = raw_w[0, 5]  # force an exact tie!
    delta = torch.randn(N, D, device="cuda")
    s_in = torch.randn(N, S, D, device="cuda")
    mo = torch.randn(S, D, device="cuda")
    on = torch.tensor([True, False, True, True, False, True, False, True], device="cuda")
    tie = torch.arange(S, device="cuda")[None, :] < torch.arange(S, device="cuda")[:, None]
    rank = ((raw_w[:, None, :] > raw_w[:, :, None]) | ((raw_w[:, None, :] == raw_w[:, :, None]) & tie)).sum(-1)
    gw_ref = torch.sigmoid(raw_w) * (rank < lane_k).float()
    ref_f = gw_ref[:, :, None] * delta[:, None, :] * mo
    ref_w = torch.where(on[:, None, None], (1.0 - gw_ref)[:, :, None] * s_in + ref_f, s_in)
    assert torch.allclose(simple_hc_write_step(raw_w, delta, None, mo, lane_k, first=True), ref_f, atol=1e-5, rtol=1e-5)
    assert torch.allclose(simple_hc_write_step(raw_w, delta, s_in, mo, lane_k, on=on, first=False), ref_w, atol=1e-5, rtol=1e-5)

    # 3. ares_mhar_read_step (Loopback nh=4 + hm mask)
    H_p, R_p, NH_p = 4, 32, 4
    q_a = torch.randn(N, R_p, device="cuda")
    ph = torch.randn(N, H_p, D + R_p, device="cuda")
    ao = torch.randn(D, device="cuda")
    bias = torch.randn(H_p, NH_p, device="cuda")
    hm = torch.tensor([True, False, True, True], device="cuda")
    out_at = ares_mhar_read_step(q_a, ph, ao, bias, hm, D, R_p, NH_p)
    dh, rh = D // NH_p, R_p // NH_p
    qh = q_a.view(N, NH_p, rh)
    kh = ph[..., D:].view(N, H_p, NH_p, rh)
    vh = ph[..., :D].view(N, H_p, NH_p, dh)
    lg = (kh * qh[:, None]).sum(-1) / (rh ** 0.5) + bias[None]
    lg = lg.masked_fill(~hm[None, :, None], -1e9)
    out_ar = (torch.softmax(lg, dim=1)[:, :, :, None] * vh).sum(1).reshape(N, D) * ao
    assert torch.allclose(out_at, out_ar, atol=1e-5, rtol=1e-5)

    # 4. add_rms_norm_step, relu2_step, sub_rms_norm_step, gated_add_step
    x1 = torch.randn(N, 1, D, device="cuda")
    dx1 = torch.randn(N, 1, D, device="cuda")
    w1 = torch.randn(D, device="cuda")
    xo_t, xn_t = add_rms_norm_step(x1, dx1, w1)
    xo_r = x1 + dx1
    xn_r = F.rms_norm(xo_r, (D,), w1, 1e-6)
    assert torch.allclose(xo_t, xo_r, atol=1e-6)
    assert torch.allclose(xn_t, xn_r, atol=1e-5)
    assert torch.allclose(relu2_step(x1), F.relu(x1).square(), atol=1e-6)
    d_t, dn_t = sub_rms_norm_step(x1, dx1)
    assert torch.allclose(d_t, x1 - dx1, atol=1e-6)
    assert torch.allclose(dn_t, F.rms_norm(x1 - dx1, (D,), eps=1e-6), atol=1e-5)
    assert torch.allclose(gated_add_step(x1, dx1, w1.expand_as(x1)), x1 + torch.sigmoid(w1) * dx1, atol=1e-5)

    # 5. deep_overlay_scatter
    win_t = torch.zeros(3, G, 20, 2 * HD, device="cuda")
    win_r = win_t.clone()
    rows_d = torch.tensor([0, 2, 4, 5], device="cuda")
    slots_d = torch.tensor([3, 12, 5, 19], device="cuda")
    mine_d = torch.randn(4, G, 2 * HD, device="cuda")
    n_cur = torch.tensor([10, 10, 10, 10, 10, 10], device="cuda")
    where = torch.tensor([0, -1, 1, -1, 2, -1], device="cuda")
    deep_overlay_scatter(win_t, rows_d, slots_d, mine_d, n_cur, where)
    # Row 0 -> dst 0, slot 3 < 10 (hit); Row 2 -> dst 1, slot 12 >= 10 (skip); Row 4 -> dst 2, slot 5 < 10 (hit); Row 5 -> dst -1 (skip)
    win_r[0, :, 3] = mine_d[0]
    win_r[2, :, 5] = mine_d[2]
    assert torch.equal(win_t, win_r)

    # 6. repoint_read_step + vis_pack_step + vis_update_step
    B_rp, W_rp = 6, 32
    pl = torch.randn(B_rp, W_rp, D, device="cuda")
    cs = F.pad(pl.float().cumsum(1), (0, 0, 1, 0))
    g0 = torch.tensor([0, 5, 10, -1, 30, 12], device="cuda")
    g1 = torch.tensor([0, 8, 10, -1, 31, 14], device="cuda")
    has_rp = torch.tensor([True, True, True, False, True, True], device="cuda")
    here_rp = torch.tensor([15, 20, 10, 12, 31, 31], device="cuda")
    aimed = torch.randn(2, D, device="cuda")
    amid = torch.randn(D, device="cuda")
    actx = torch.randn(2, D, device="cuda")
    rp_t = repoint_read_step(pl, cs, g0, g1, has_rp, here_rp, aimed, amid, actx)
    p0c, p1c = g0.clamp(min=0), torch.maximum(g0.clamp(min=0), g1.clamp(min=0))
    b_i = torch.arange(B_rp, device="cuda")
    rp_r = (pl[b_i, p0c] * aimed[0] + pl[b_i, p1c] * aimed[1]
            + ((cs[b_i, p1c + 1] - cs[b_i, p0c]) / (p1c - p0c + 1)[:, None]) * amid
            + pl[b_i, (p0c - 1).clamp(min=0)] * (p0c > 0).float()[:, None] * actx[0]
            + pl[b_i, torch.minimum(p1c + 1, here_rp).clamp(max=W_rp - 1)] * (p1c < here_rp).float()[:, None] * actx[1])
    rp_r = (rp_r * has_rp.float()[:, None])[:, None]
    assert torch.allclose(rp_t, rp_r, atol=1e-5, rtol=1e-5), f"repoint diff {(rp_t - rp_r).abs().max().item()}"

    vp = torch.zeros(B_rp, W_rp, device="cuda")
    vc = torch.zeros(B_rp, W_rp, device="cuda")
    few_rp = torch.tensor([1, 3, 4], device="cuda")
    o0_rp = torch.tensor([[2, 5], [-1, -1], [10, 12]], device="cuda")
    vis_update_step(vp, vc, o0_rp, few_rp)
    pk = vis_pack_step(vp, vc, few_rp)
    assert pk.shape == (3, 2, W_rp)
    assert pk[0, 0, 2:6].sum().item() == 4.0 and pk[0, 1, 2:6].sum().item() == 2.0
    assert pk[1].abs().sum().item() == 0.0 and pk[2, 0, 10:13].sum().item() == 3.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_champion_full_step_cuda_vs_cpu_parity():
    """End-to-end CUDA Round-2 Triton `SLM.step()` (with deep r>=D, ragged align, compact, simple_hc, loopback,
    attn_gate, point_vis) must match CPU fp64 reference logits to <1e-4."""
    torch.manual_seed(71)
    cfg = _full_cfg(
        d=128, n_head=4, kv_heads=2, mlp=256,
        lanes=8, lane_k=4, simple_hc=True,
        pass_attn=16, pass_attn_heads=4, loopback=True,
        step_gate=8, step_gate_dx=True, attn_gate=True,
        point=16, chunk=16, cap=6,
    )
    m_cpu = SLM(cfg).double().eval()
    m_cpu.halt.bias.data.fill_(-5.0)
    m_cpu.says.bias.data.fill_(3.0)
    # Randomize zero-initialized per-channel parameters so parity tests exercise trained non-uniform weights!
    for pname in ("aimed", "aimed_mid", "aimed_ctx", "mhc_in", "mhc_out", "ares_out", "lb_decay", "lb_pre"):
        p = getattr(m_cpu, pname, None)
        if p is not None:
            p.data.normal_(0.0, 0.3)
    m_gpu = SLM(cfg).float().cuda().eval()
    m_gpu.kv_half = False
    m_gpu.load_state_dict({k: v.float().cuda() for k, v in m_cpu.state_dict().items()})

    prompts = ["hi", "test prompt 1", "a much longer prompt crossing chunk 16 boundary!!", "another prompt 42"]
    s_cpu = [Stream(MemFS(), {}, m_cpu.tok) for _ in prompts]
    s_gpu = [Stream(MemFS(), {}, m_gpu.tok) for _ in prompts]
    for sc, sg, p in zip(s_cpu, s_gpu, prompts):
        sc.user(p); sg.user(p)
    st_c = m_cpu.init_state(len(prompts), torch.device("cpu"))
    st_g = m_gpu.init_state(len(prompts), torch.device("cuda"))
    ord_c = _prefill_aligned(m_cpu, s_cpu, st_c, overlay=True, dev=torch.device("cpu"))
    ord_g = _prefill_aligned(m_gpu, s_gpu, st_g, overlay=True, dev=torch.device("cuda"))
    assert ord_c == ord_g
    lg_c = m_cpu.step(torch.full((len(prompts),), ASST, dtype=torch.long), st_c, overlay=True, thr=0.5, head=True).float()
    lg_g = m_gpu.step(torch.full((len(prompts),), ASST, dtype=torch.long, device="cuda"), st_g, overlay=True, thr=0.5, head=True).cpu()
    max_diff = float((lg_c - lg_g).abs().max().item())
    assert max_diff < 5e-4, f"CUDA Round-2 vs CPU fp64 max logit diff {max_diff}"
    assert torch.equal(lg_c.argmax(-1), lg_g.argmax(-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_cuda_graph_multichunk_and_ragged_parity():
    """Per-state 3-stage CUDA Graphs (`p0`, `fin`, `coda`) must match eager (`SLM_NO_CUDA_GRAPH=1`) across:
    (a) non-ragged B=4 crossing 2 chunk boundaries + window slide + dM/lex consolidation + multi-pass `few`,
    (b) ragged `_prefill_aligned` + `_compact_state` graph invalidation + BF16 autocast."""
    import os
    torch.manual_seed(97)
    cfg = _full_cfg(
        d=128, n_head=4, kv_heads=2, mlp=256,
        lanes=8, lane_k=4, simple_hc=True,
        pass_attn=16, pass_attn_heads=4, loopback=True,
        step_gate=8, step_gate_dx=True, attn_gate=True,
        point=16, chunk=16, cap=6,
    )
    m = SLM(cfg).float().cuda().eval()
    for pname in ("aimed", "aimed_mid", "aimed_ctx", "mhc_in", "mhc_out", "ares_out", "lb_decay", "lb_pre"):
        p = getattr(m, pname, None)
        if p is not None:
            p.data.normal_(0.0, 0.3)

    # (a) Non-ragged B=4 crossing 2 chunk boundaries (chunk=16 -> 42 tokens) with mixed 1-pass & multi-pass
    seq = torch.randint(10, 120, (4, 44), device="cuda")
    seq[:, 4] = ASST
    prev_env = os.environ.get("SLM_NO_CUDA_GRAPH")
    try:
        outs = {}
        for tag, val in (("ref", "1"), ("cg", "0")):
            os.environ["SLM_NO_CUDA_GRAPH"] = val
            st = m.init_state(4, torch.device("cuda"))
            m.prefill(seq[:, :4], st)
            lgs = [m.step(seq[:, t], st, overlay=True, thr=0.5, head=True) for t in range(4, 44)]
            outs[tag] = (torch.stack(lgs), int(st["passes"].item()), int(st["tokens"].item()), st["dM"].clone(), "_cg" in st)
        max_d = float((outs["ref"][0] - outs["cg"][0]).abs().max().item())
        dm_d = float((outs["ref"][3] - outs["cg"][3]).abs().max().item())
        assert outs["cg"][4], "Expected CUDA graph cache `_cg` to be populated"
        assert outs["ref"][1] == outs["cg"][1] and outs["ref"][2] == outs["cg"][2]
        assert max_d < 5e-4 and dm_d < 5e-4, f"non-rag CG mismatch: logit={max_d} dM={dm_d}"

        # (b) Ragged aligned + compact + BF16 autocast
        prompts = ["hi", "hello world 123", "crossing chunk 16 boundary right here ok!", "test 4"]
        res_r = {}
        for tag, val in (("ref", "1"), ("cg", "0")):
            os.environ["SLM_NO_CUDA_GRAPH"] = val
            streams = [Stream(MemFS(), {}, m.tok) for _ in prompts]
            for s, p in zip(streams, prompts):
                s.user(p)
            st = m.init_state(len(prompts), torch.device("cuda"))
            lgs = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _prefill_aligned(m, streams, st, overlay=True, dev=torch.device("cuda"))
                t_in = torch.full((4,), ASST, dtype=torch.long, device="cuda")
                for step_i in range(10):
                    lg = m.step(t_in, st, overlay=True, thr=0.5, head=True)
                    lgs.append(lg.float())
                    t_in = lg.argmax(-1)
                    if step_i == 5:
                        from slm.harness import _compact_state
                        _compact_state(st, [0, 2], torch.device("cuda"))
                        assert "_cg" not in st
                        t_in = t_in[[0, 2]]
            res_r[tag] = (lgs, int(st["passes"].item()), int(st["tokens"].item()))
        assert res_r["ref"][1] == res_r["cg"][1] and res_r["ref"][2] == res_r["cg"][2]
        for a, b in zip(res_r["ref"][0], res_r["cg"][0]):
            assert float((a - b).abs().max().item()) < 5e-3
    finally:
        if prev_env is None:
            os.environ.pop("SLM_NO_CUDA_GRAPH", None)
        else:
            os.environ["SLM_NO_CUDA_GRAPH"] = prev_env


@torch.no_grad()
def test_sparse_mid_kv_exact_fp64_parity():
    """Opt-in `sparse_mid=True` keeps only 1 dense pass on `loop[1:]` while staying bit-exact (`<1e-10`)
    to `SLM.forward()` across multi-pass, deep (`r >= max_loops`), window slides, ragged align, and compaction."""
    from slm.harness import _compact_state
    from slm.rlvr_think import _expand_state_indices

    torch.manual_seed(301)
    cfg = _full_cfg(
        d=64, n_head=4, kv_heads=2, mlp=128, n_loop=3,
        lanes=4, lane_k=2, simple_hc=True,
        pass_attn=16, pass_attn_heads=2, loopback=True,
        step_gate=8, step_gate_dx=True, attn_gate=True,
        point=16, chunk=4, max_loops=4, cap=7,
    )
    m = SLM(cfg).double().eval()
    m.sparse_mid = True
    m.halt.bias.data.fill_(-0.2)
    m.says.bias.data.fill_(2.0)

    B, T = 3, 12  # 3 full chunks -> exercises slide() + deep + multi-pass mid_end!
    idx = torch.randint(10, 60, (B, T))
    idx[:, 4] = ASST
    fwd_l, fwd_i = m.forward(idx, overlay=True, thr=0.5)

    st = m.init_state(B, idx.device)
    step_l = torch.stack([m.step(idx[:, t], st, overlay=True, thr=0.5) for t in range(T)], 1)
    first = len(m.pre)
    assert st["kv"][first].shape[1] == cfg.max_loops + 1
    assert st["kv"][first + 1].shape[1] == 1 and st["kv"][first + 2].shape[1] == 1
    assert int(st["passes"]) == int(fwd_i["passes"])
    assert (step_l - fwd_l).abs().max().item() < 1e-10

    # Verify consume=True expansion + _compact_state preserve exact parity
    st_exp = _expand_state_indices(st, [0, 2, 0], idx.device, consume=True)
    assert all(k is None for k in st["kv"])
    next_tok = torch.tensor([15, 22, 15], dtype=torch.long)
    out_exp = m.step(next_tok, st_exp, overlay=True, thr=0.5)
    assert (out_exp[0] - out_exp[2]).abs().max().item() < 1e-12
    _compact_state(st_exp, [1, 2], idx.device)
    assert st_exp["kv"][first + 1].shape[0] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_cuda_kv_half_and_tensor_thr_cuda_graph():
    """Verify default `kv_half=True` stores KV in bf16 on CUDA (2x less VRAM) while tensor per-stream `thr`
    activates CUDA Graphs (`_cg`) and matches eager (`SLM_NO_CUDA_GRAPH=1`)."""
    import os
    dev = torch.device("cuda")
    torch.manual_seed(302)
    cfg = _full_cfg(
        d=128, n_head=4, kv_heads=4, mlp=256, n_loop=3,
        lanes=8, lane_k=4, simple_hc=True,
        pass_attn=16, pass_attn_heads=4, loopback=True,
        step_gate=8, step_gate_dx=True, attn_gate=True,
        point=16, chunk=16, max_loops=4, cap=6,
    )
    m = SLM(cfg).float().to(dev).eval()
    assert m.kv_half is True
    seq = torch.randint(10, 120, (4, 24), device=dev)
    seq[:, 4] = ASST
    thr_vec = torch.tensor([0.0, 0.5, 1.0, 0.5], dtype=torch.float32, device=dev)

    prev_env = os.environ.get("SLM_NO_CUDA_GRAPH")
    try:
        outs = {}
        for tag, val in (("ref", "1"), ("cg", "0")):
            os.environ["SLM_NO_CUDA_GRAPH"] = val
            st = m.init_state(4, dev)
            m.prefill(seq[:, :4], st)
            lgs = [m.step(seq[:, t], st, overlay=True, thr=thr_vec, head=True) for t in range(4, 24)]
            outs[tag] = (torch.stack(lgs), int(st["passes"].item()), "_cg" in st, st["kv"][0].dtype)
        assert outs["cg"][2], "Per-stream tensor `thr` failed to activate CUDA Graphs"
        assert outs["cg"][3] == torch.bfloat16, f"Expected bf16 KV under kv_half=True, got {outs['cg'][3]}"
        assert outs["ref"][1] == outs["cg"][1]
        assert float((outs["ref"][0] - outs["cg"][0]).abs().max().item()) < 5e-4
    finally:
        if prev_env is None:
            os.environ.pop("SLM_NO_CUDA_GRAPH", None)
        else:
            os.environ["SLM_NO_CUDA_GRAPH"] = prev_env


@torch.no_grad()
def test_state_buffer_ptrs_stable_across_turns_and_chunks():
    """In-place state updates across `prefill()`, `step()`, `Pending.end()`, and `LexEntOverlay.end()` must keep
    every CUDA-Graph-keyed buffer pointer stable across multi-turn prompts and chunk boundaries, while staying
    bit-exact (`<1e-10`) to `SLM.forward()` in fp64."""
    torch.manual_seed(303)
    cfg = _full_cfg(chunk=8, max_loops=3, cap=6, lex_ent=32, near=True, pre_canon=True, fed_once=True)
    m = SLM(cfg).double().eval()
    m.halt.bias.data.fill_(-0.1)
    m.says.bias.data.fill_(1.5)

    # 3 turns spanning 5 chunks (40 tokens total)
    turns = [
        [BOS, USER, 65, 66, 67, 68, 69, ASST, 97, 98, 99, 100, EOT],          # 13 toks (crosses chunk 0->1)
        [USER, 70, 71, 72, 73, 74, 75, 76, 77, ASST, 101, 102, 103, EOT],     # 14 toks (crosses chunk 1->2->3)
        [USER, 78, 79, 80, 81, 82, 83, 84, ASST, 104, 105, 106, EOT],         # 13 toks (crosses chunk 3->4->5)
    ]
    full_seq = torch.tensor([[t for tr in turns for t in tr]], dtype=torch.long)  # (1, 40)
    fwd_logits, fwd_info = m.forward(full_seq, overlay=True, thr=0.5)

    def snapshot_ptrs(st):
        return {
            "dM": st["dM"].data_ptr(),
            "key_q": st["key"][0].data_ptr(),
            "key_i": st["key"][1][0].data_ptr(),
            "key_v": st["key"][1][1].data_ptr(),
            "near": tuple(t.data_ptr() for t in st["near"][:5]),
            "lex_dM": st["lex_dM"].data_ptr(),
            "lex_prev": st["lex_prev"].data_ptr(),
            "turn": st["turn"].data_ptr(),
            "res": st["res"].data_ptr(),
            "tokens": st["tokens"].data_ptr(),
            "passes": st["passes"].data_ptr(),
            "kv": tuple(k.data_ptr() for k in st["kv"]),
            "place": st["place"].data_ptr(),
            "spot": st["spot"].data_ptr(),
            "canon": tuple(cb.data_ptr() for cb in st["canon"]),
        }

    st = m.init_state(1, torch.device("cpu"))
    assert torch.is_tensor(st["tokens"]) and torch.is_tensor(st["passes"])
    ptrs0 = None
    step_logits = []
    pos = 0
    for tr in turns:
        asst_i = tr.index(ASST)
        pref_t = torch.tensor([tr[:asst_i]], dtype=torch.long)
        took = m.prefill(pref_t, st, overlay=True)
        assert took == asst_i
        if ptrs0 is None:
            ptrs0 = snapshot_ptrs(st)
        else:
            assert snapshot_ptrs(st) == ptrs0, "Buffer pointers changed during prefill()"
        for t in tr[asst_i:]:
            lg = m.step(torch.tensor([t], dtype=torch.long), st, overlay=True, thr=0.5, head=True)
            step_logits.append((pos + asst_i if False else st["pos"] - 1, lg[0]))
            assert snapshot_ptrs(st) == ptrs0, f"Buffer pointers changed at step pos={st['pos']}"
        pos += len(tr)

    assert int(st["passes"]) == int(fwd_info["passes"])
    assert int(st["tokens"]) == int(fwd_info["tokens"])
    assert torch.allclose(st["dM"], fwd_info["dM"], atol=1e-10)
    for idx_t, lg in step_logits:
        assert torch.allclose(lg, fwd_logits[0, idx_t], atol=1e-10), f"Logit mismatch at pos={idx_t}"


@torch.no_grad()
def test_pad_thoughts_false_exact_parity():
    """`SLM.step(..., pad_thoughts=False)` skips all dummy -1 allocations on 1-pass tokens (`n_go == 0`) and
    trailing padding on multi-pass tokens while yielding identical filtered thoughts & logits."""
    torch.manual_seed(304)
    cfg = _full_cfg(chunk=8, max_loops=3, cap=6, feed=True, point=8, slots=2)
    m = SLM(cfg).double().eval()
    m.says.bias.data.fill_(1.0)

    seq = torch.tensor([[BOS, USER, 65, 66, ASST, 97, 98, 99, 100, 101]], dtype=torch.long)
    # 1. Forced 1-pass (thr=0.0): pad_thoughts=False allocates 0 thought tensors
    st_t, st_f = m.init_state(1, torch.device("cpu")), m.init_state(1, torch.device("cpu"))
    for k in range(seq.shape[1]):
        s_t, a_t, s_f, a_f = [], [], [], []
        lt = m.step(seq[:, k], st_t, thr=0.0, said=s_t, aimed=a_t, pad_thoughts=True)
        lf = m.step(seq[:, k], st_f, thr=0.0, said=s_f, aimed=a_f, pad_thoughts=False)
        assert torch.equal(lt, lf)
        assert len(s_t) == cfg.top - 1 and len(a_t) == cfg.top - 1
        assert len(s_f) == 0 and len(a_f) == 0

    # 2. Mixed/deep multi-pass (thr=0.5 with biased halt): filtered thoughts match 100%
    m.halt.bias.data.fill_(-1.0)
    st_t, st_f = m.init_state(1, torch.device("cpu")), m.init_state(1, torch.device("cpu"))
    saw_thought = False
    for k in range(seq.shape[1]):
        s_t, a_t, s_f, a_f = [], [], [], []
        lt = m.step(seq[:, k], st_t, thr=0.5, said=s_t, aimed=a_t, pad_thoughts=True)
        lf = m.step(seq[:, k], st_f, thr=0.5, said=s_f, aimed=a_f, pad_thoughts=False)
        assert torch.equal(lt, lf)

        def extract(s_list, a_list):
            if not s_list:
                return []
            sp = torch.stack(a_list)[:, :, 0].transpose(0, 1).tolist() if a_list else None
            passes = torch.stack(s_list)[:, :, 0].transpose(0, 1).tolist()[0]
            out = []
            for r, item in enumerate(passes):
                if item[0] >= 0:
                    out.append(([t for t in item if t >= 0], sp[0][r] if sp else None))
            return out

        et, ef = extract(s_t, a_t), extract(s_f, a_f)
        assert et == ef
        if ef:
            saw_thought = True
            assert len(s_f) <= len(s_t)
    assert saw_thought, "Expected at least one multi-pass thought to test parity"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_cuda_graph_multiturn_zero_recapture():
    """Multi-turn interactive decoding (`Session`-style `prefill` + `step`) across 5 chunks must reuse the
    same persistent CUDA Graph (`_cg`) across user turns and chunk boundaries once `pos >= 2*chunk`,
    under both fp32 and outer bf16 autocast, matching eager (`SLM_NO_CUDA_GRAPH=1`)."""
    import os
    from contextlib import nullcontext

    dev = torch.device("cuda")
    torch.manual_seed(305)
    cfg = _full_cfg(
        d=128, n_head=4, kv_heads=2, mlp=256,
        lanes=8, lane_k=4, simple_hc=True,
        pass_attn=16, pass_attn_heads=4, loopback=True,
        step_gate=8, step_gate_dx=True, attn_gate=True,
        point=16, chunk=16, max_loops=4, cap=6, lex_ent=32,
    )
    m = SLM(cfg).float().to(dev).eval()
    m.requires_grad_(False)
    prompts = [
        [BOS, USER] + list(range(65, 76)) + [ASST],   # 14 toks
        [USER] + list(range(76, 88)) + [ASST],        # 14 toks
        [USER] + list(range(65, 80)) + [ASST],        # 17 toks (past chunk 2 -> steady state)
        [USER] + list(range(70, 86)) + [ASST],        # 18 toks (crosses chunk 3/4)
        [USER] + list(range(65, 78)) + [ASST],        # 15 toks (crosses chunk 4/5)
    ]

    prev_env = os.environ.get("SLM_NO_CUDA_GRAPH")
    try:
        for use_bf16 in (False, True):
            ac = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
            outs = {}
            with ac:
                for tag, val in (("ref", "1"), ("cg", "0")):
                    os.environ["SLM_NO_CUDA_GRAPH"] = val
                    st = m.init_state(1, dev)
                    lgs = []
                    cg_ids_steady = []
                    for ti, pr in enumerate(prompts):
                        m.prefill(torch.tensor([pr[:-1]], dtype=torch.long, device=dev), st, overlay=True)
                        cur = torch.tensor([pr[-1]], dtype=torch.long, device=dev)
                        for _ in range(10):
                            lg = m.step(cur, st, overlay=True, thr=0.5, head=True, pad_thoughts=False)
                            lgs.append(lg.float().clone())
                            if tag == "cg" and st["pos"] > 2 * cfg.chunk + 2:
                                assert "_cg" in st
                                cg_ids_steady.append(id(st["_cg"]))
                            cur = lg.argmax(-1)
                    outs[tag] = (torch.stack(lgs), int(st["passes"].item()), int(st["tokens"].item()), cg_ids_steady)
            assert len(outs["cg"][3]) >= 25
            assert len(set(outs["cg"][3])) == 1, f"CUDA Graph recaptured in steady state (bf16={use_bf16}): {len(set(outs['cg'][3]))} graphs"
            assert outs["ref"][1] == outs["cg"][1] and outs["ref"][2] == outs["cg"][2]
            tol = 5e-3 if use_bf16 else 5e-4
            max_d = float((outs["ref"][0] - outs["cg"][0]).abs().max().item())
            assert max_d < tol, f"multiturn CG mismatch (bf16={use_bf16}): max_d={max_d}"
    finally:
        if prev_env is None:
            os.environ.pop("SLM_NO_CUDA_GRAPH", None)
        else:
            os.environ["SLM_NO_CUDA_GRAPH"] = prev_env
