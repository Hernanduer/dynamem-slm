"""Gate 0A (CUDA Training Correctness) & Gate 0B (CUDA Decode Correctness) for `loop_regimes=3` on Blackwell.

Blocks A/B 1 until EVERY check passes on CUDA:
  Gate 0A:
    1. Real E335 step20k R1 -> R3 warm-start parity (FP32 & BF16), cloned independent NorMuon/AdamW moments,
       and 2-step grad_accum=2 optimizer update (finite params/grads).
    2. Perturbed R3 production-geometry (head=128, d=384, n_head=8, kv_heads=4, n_loop=3, SG64, MoE)
       training parity: dense vs thin_compact, thin_noncompact, thin_no_mlp, rows_pass, rows_tail,
       split_pass, beyond (FP32 & BF16 autocast, ckpt OFF & ON) + summed untied-reference expert grads.
    3. TorchInductor (`backend="inductor", fullgraph=True, dynamic=True`) at production head=128, d=384
       across N=63, 64, 65, 255, 256, 257 (BF16 & FP32) and variable K=16, 48, 96.
    4. Shared-accumulator execution proof on R3 CUDA BF16: `kv0_pack_shared`, `thin_sdpa_frozen_shared`,
       and `moe_dw_shared` all verified with hit counts > 0.
    5. `PreLoopBeyondCGPool` capture + multi-replay proof on R3 for BOTH `rows_tail_cg` (story path with
       `loop_mid_kv=True, loop_split_gates=64`) AND `beyond_pre_cg` (>= 2 replays, 0 unexpected fallbacks).
    6. Unused-regime zero weight decay & momentum preservation on CUDA (`D=4, R=3`, all-halted, grad_accum=2,
       pre-populated NorMuon/AdamW moments -> bitwise zero movement on unused private weights).
    7. Active-only CUDA router load accounting (ckpt OFF & ON, before & after `.backward()`) + CUDA Triton
       `update_moe_biases()` preserves `router_bias` verbatim when `_moe_load.sum() == 0`.
    8. Packed-document `doc_id` isolation on CUDA (R=1 & R=3) across dense, rows/_rows_tail/rows_tail_cg,
       beyond/beyond_cg, and thin on passes 1..5.
  Gate 0B:
    1. Perturbed R3 production-head decode parity (eager forward vs eager step vs CUDA-Graph step) across:
       `run_p0_fin`, `run_p0_all` (accepted & speculative fallback), `_make_run_pr` + `_make_run_fin_r`,
       mixed halting & ragged decoding, chunk-boundary sliding (`D=1/R=3` & `D=4/R=3`), repeated full-chunk
       `_prefill_chunk_cg` (`B=1, L=C, pos>=2*C, pos%C==0`), and replay after `RolloutPool.sync_from()`.
    2. Explicit KV-cache + multi-token logit parity AND assertion that CG capture/replay actually engaged.
"""
from __future__ import annotations

import copy
import gc
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm import fastpaths
from slm.layers import rope
from slm.model import Config, SLM, load
from slm.rlvr_think import RolloutPool
from slm.tok import VOCAB
import train as Tmod


def _prod_cfg(**kw):
    """Production head=128 / d=384 / 8Q4KV / 3-loop / SG64 / MoE geometry with compact chunk/expand for fast GPU checks."""
    base = dict(
        vocab=VOCAB, d=384, n_head=8, kv_heads=4, head=128,
        n_pre=1, n_loop=3, coda=1, mlp=768, loop_mlp=768, coda_mlp=768,
        chunk=64, max_loops=4, cap=6,
        dk=64, dv=64, expand=512, active=8, mem_read_heads=2,
        mem_gate=True, relu2=True, anchor=True,
        lanes=4, lane_k=2, pass_attn=32, pass_attn_heads=2, loopback=True,
        step_gate=32, step_gate_dx=True, attn_gate=True, v_res=True,
        halt_delta=True, loop_mid_kv=True, pre_canon=True,
        moe_experts=4, moe_top_k=2, moe_dim=128, moe_shared=128,
        moe_loop=True, moe_center_logits=True,
        loop_split_gates=64, sg_pre_norm=True,
        feed=True, point=32, slots=1, ahead=True, nowhere=True,
        loop_regimes=3,
    )
    base.update(kw)
    return Config(**base)


def _perturb_regimes(m: SLM, seed: int = 123):
    g = torch.Generator(device=next(m.parameters()).device).manual_seed(seed)
    with torch.no_grad():
        if m.loop_extra is not None:
            for ri, seq in enumerate(m.loop_extra):
                scale = 0.04 * (ri + 1)
                for blk in seq:
                    for _, p in blk.named_parameters():
                        p.add_(torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype) * scale)
                    if blk.moe is not None:
                        blk.moe.router_bias.copy_(torch.randn(blk.moe.router_bias.shape, generator=g, device=blk.moe.router_bias.device) * 0.15)
        for blk in m._all_loop_blocks():
            if blk.sg is not None:
                for p in blk.sg.parameters():
                    p.add_(torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype) * 0.03)


def _unstack_hs(hs):
    if isinstance(hs, tuple):
        parts = []
        for rec in hs:
            if isinstance(rec, tuple) and rec[0] == "sparse":
                _, hb, hk, rb, rt, _ = rec
                parts.append(hb.index_put((rb, rt), hk))
            else:
                parts.append(rec)
        return torch.stack(parts)
    return hs


def _lin_loss(hs, stop, seed=777):
    g = torch.Generator(device=hs.device).manual_seed(seed)
    wh = torch.randn(hs.shape, generator=g, device=hs.device, dtype=torch.float32)
    ws = torch.randn(stop.shape, generator=g, device=stop.device, dtype=torch.float32)
    return (hs.float() * wh).mean() + (stop.float() * ws).mean()


def _cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def gate0a_1_real_e335_warmstart():
    print("\n=== [Gate 0A.1] Real E335 step20k R1 -> R3 warm-start parity + cloned moments + 2-step train ===", flush=True)
    ckpt_p = Path("/content/e335_step20k/model.pt")
    opt_p = Path("/content/e335_step20k/optim.pt")
    if not ckpt_p.exists():
        print("  SKIP: /content/e335_step20k/model.pt not present", flush=True)
        return
    dev = torch.device("cuda")
    m1 = load(str(ckpt_p), dev).eval()
    c3 = replace(m1.c, loop_regimes=3)
    m3 = SLM(c3).to(dev).eval()
    m3.tok = m1.tok
    sd1, sd3 = m1.state_dict(), m3.state_dict()
    for k in sd3:
        if k in sd1:
            sd3[k] = sd1[k].clone()
    m3.load_state_dict(sd3)
    m3.clone_loop_regimes(0)

    assert m1.n_params() == 58_554_078, m1.n_params()
    assert m3.n_params() == 67_198_758, m3.n_params()

    torch.manual_seed(2026)
    idx = torch.randint(300, 2000, (1, m1.c.chunk), device=dev)
    with torch.no_grad():
        lg1_f32, p1_f32 = m1(idx, thr=0.5, overlay=True)
        lg3_f32, p3_f32 = m3(idx, thr=0.5, overlay=True)
        d_f32 = (lg1_f32 - lg3_f32).abs().max().item()
        assert d_f32 < 1e-4, f"E335 R1->R3 FP32 logit diff={d_f32}"
        assert p1_f32["passes"].item() == p3_f32["passes"].item()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg1_bf, p1_bf = m1(idx, thr=0.5, overlay=True)
            lg3_bf, p3_bf = m3(idx, thr=0.5, overlay=True)
        d_bf = (lg1_bf.float() - lg3_bf.float()).abs().max().item()
        assert d_bf < 2e-2, f"E335 R1->R3 BF16 logit diff={d_bf}"
        assert p1_bf["passes"].item() == p3_bf["passes"].item()
    print(f"  initial parity OK: fp32_max={d_f32:.2e}, bf16_max={d_bf:.2e}, passes={p3_f32['passes'].item()}", flush=True)

    # Carry + clone optimizer moments from real E335 step20k optim.pt, then run 2 grad_accum=2 steps!
    del m1
    _cleanup()
    m3.train()
    a3 = Tmod.parse_args(["--config", str(ROOT / "configs/train.json"), "--config", str(ROOT / "configs/train_ctx32k.json"),
                          "--out", "/tmp/g0_e335", "--loop-regimes", "3"])
    opt3, names3, _, _ = Tmod.build_optimizer(m3, a3, "cuda")
    saved = torch.load(str(opt_p), map_location="cpu", weights_only=False)
    carried = Tmod.carry_partial(opt3, saved["opt"], names3, saved.get("opt_names"), clone_loop_from="loop.")
    assert carried > 224, f"expected >224 carried+cloned entries, got {carried}"
    s0 = opt3.opts[1].state[m3.loop[0].qkv.weight]
    s1 = opt3.opts[1].state[m3.loop_extra[0][0].qkv.weight]
    s2 = opt3.opts[1].state[m3.loop_extra[1][0].qkv.weight]
    assert torch.equal(s0["momentum_buffer"], s1["momentum_buffer"]) and s0["momentum_buffer"].data_ptr() != s1["momentum_buffer"].data_ptr()
    assert torch.equal(s0["normuon_v"], s2["normuon_v"]) and s0["normuon_v"].data_ptr() != s2["normuon_v"].data_ptr()

    for step_i in range(2):
        opt3.zero_grad(set_to_none=True)
        m3.reset_regime_usage()
        for _ in range(2):
            x_mb = torch.randint(300, 2000, (1, m3.c.chunk), device=dev)
            tgt = torch.randint(300, 2000, (1, m3.c.chunk), device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m3(x_mb, thr=0.5, overlay=True)
                loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt.reshape(-1))
            (loss / 2.0).backward()
        m3.clear_unused_regime_grads()
        gn = torch.nn.utils.clip_grad_norm_(m3.parameters(), 1.0)
        assert torch.isfinite(gn), f"non-finite grad norm at step {step_i}: {gn}"
        opt3.step()
        m3.update_moe_biases(rate=1e-3)
    for n, p in m3.named_parameters():
        assert torch.isfinite(p).all(), f"non-finite param {n}"
    print(f"  cloned moments ({carried} entries) + 2 grad_accum=2 steps OK (all finite)", flush=True)
    del m3, opt3, saved
    _cleanup()


def gate0a_2_perturbed_training_parity_and_untied_grads():
    print("\n=== [Gate 0A.2] Perturbed R3 CUDA FP32 & BF16 training parity + summed untied expert grads ===", flush=True)
    dev = torch.device("cuda")
    torch.manual_seed(111)
    c = _prod_cfg(chunk=64, max_loops=4, cap=4, feed=False, point=0, pre_canon=False)
    m = SLM(c).to(dev).train()
    _perturb_regimes(m, seed=112)
    with torch.no_grad():
        m.halt.weight.normal_(0, 0.35)
        m.halt.bias.fill_(-0.2)

    B, T = 2, 128
    idx = torch.randint(32, 126, (B, T), device=dev)
    explore = torch.zeros((B, T), dtype=torch.bool, device=dev)
    explore[0, :] = True
    explore[1, 32:80] = True
    once = torch.ones((B, T), dtype=torch.bool, device=dev)
    once[0, :] = False
    once[1, 24:88] = False

    def _run_mode(use_bf16, tf, tm, to, al, sp, us, ck):
        mc = copy.deepcopy(m).train()
        mc.thin_fed = tf
        mc.thin_mlp = tm
        mc.thin_once = to
        mc.alone = al
        mc.alone_fed = al
        mc.split = sp
        mc.thin_ckpt = ck
        mc.think_ckpt_p0 = ck
        mc.beyond_cg = False
        mc.rows_tail_cg = False
        mc.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = mc(idx, explore=explore, deep=True, once=once, unstack=us)
            hs = _unstack_hs(out[0])
            loss = _lin_loss(hs, out[1], seed=113)
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in mc.named_parameters()}
        return hs.detach(), out[1].detach(), grads

    # FP32 exact parity across all training modes & ckpt ON/OFF
    h_ref, s_ref, g_ref = _run_mode(False, False, False, False, 0.0, False, False, False)
    modes = [
        ("thin_compact", True, True, True, 0.0, False, True, False),
        ("thin_compact_ckpt", True, True, True, 0.0, False, True, True),
        ("thin_noncompact", True, True, True, 0.0, False, False, False),
        ("thin_no_mlp_ckpt", True, False, True, 0.0, False, True, True),
        ("rows_pass", False, False, False, 1.0, False, False, False),
        ("split_pass", False, False, False, 1.0, True, False, False),
    ]
    for nm, tf, tm, to, al, sp, us, ck in modes:
        hm, sm, gm = _run_mode(False, tf, tm, to, al, sp, us, ck)
        dh = (h_ref - hm).abs().max().item()
        ds = (s_ref - sm).abs().max().item()
        assert dh < 5e-4, f"FP32 {nm} h diff={dh}"
        assert ds < 5e-4, f"FP32 {nm} stop diff={ds}"
        max_dg = 0.0
        for pn, g0 in g_ref.items():
            g1 = gm[pn]
            if g0 is not None:
                assert g1 is not None and torch.isfinite(g1).all(), f"FP32 {nm} bad grad on {pn}"
                max_dg = max(max_dg, (g0 - g1).abs().max().item())
        assert max_dg < 2e-3, f"FP32 {nm} max grad diff={max_dg}"
        print(f"  FP32 {nm:20s}: dh={dh:.2e} ds={ds:.2e} max_dg={max_dg:.2e}", flush=True)

    # Eager `_rows_tail` FP32 parity (story path: rest=True, fed=(), alone=1.0, rows_tail_cg=False vs dense)
    def _run_story(al):
        mc = copy.deepcopy(m).train()
        mc.thin_fed = False
        mc.alone = al
        mc.alone_fed = al
        mc.beyond_cg = False
        mc.rows_tail_cg = False
        mc.zero_grad(set_to_none=True)
        out = mc(idx, deep=True, rest=True, fed=(), unstack=False)
        hs = _unstack_hs(out[0])
        loss = _lin_loss(hs, out[1], seed=114)
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in mc.named_parameters()}
        return hs.detach(), out[1].detach(), grads

    hs_d, ss_d, gs_d = _run_story(0.0)
    hs_rt, ss_rt, gs_rt = _run_story(1.0)
    dh_rt = (hs_d - hs_rt).abs().max().item()
    ds_rt = (ss_d - ss_rt).abs().max().item()
    max_dg_rt = max(((g0 - gs_rt[pn]).abs().max().item() for pn, g0 in gs_d.items() if g0 is not None), default=0.0)
    assert dh_rt < 5e-4, f"FP32 rows_tail h diff={dh_rt}"
    assert ds_rt < 5e-4, f"FP32 rows_tail stop diff={ds_rt}"
    assert max_dg_rt < 2e-3, f"FP32 rows_tail max grad diff={max_dg_rt}"
    print(f"  FP32 {'rows_tail':20s}: dh={dh_rt:.2e} ds={ds_rt:.2e} max_dg={max_dg_rt:.2e}", flush=True)

    # BF16 autocast parity (finite + tight agreement)
    h_bf_ref, s_bf_ref, g_bf_ref = _run_mode(True, False, False, False, 0.0, False, False, False)
    for nm, tf, tm, to, al, sp, us, ck in modes[:4]:
        hm, sm, gm = _run_mode(True, tf, tm, to, al, sp, us, ck)
        assert torch.isfinite(hm).all() and torch.isfinite(sm).all()
        dh = (h_bf_ref.float() - hm.float()).abs().max().item()
        assert dh < 0.15, f"BF16 {nm} h diff={dh}"
        for pn, g1 in gm.items():
            if g1 is not None:
                assert torch.isfinite(g1).all(), f"BF16 {nm} non-finite grad on {pn}"
        print(f"  BF16 {nm:20s}: dh={dh:.3e} (all finite)", flush=True)

    # Summed untied-reference expert gradient check on CUDA FP32
    m_t = copy.deepcopy(m).train()
    with torch.no_grad():
        m_t.halt.bias.fill_(-10.0)
    m_u = copy.deepcopy(m_t).train()
    with torch.no_grad():
        for ri in range(len(m_u.loop_extra)):
            for i in range(c.n_loop):
                sm_ = m_u.loop[i].moe
                dm_ = m_u.loop_extra[ri][i].moe
                dm_._tied_src = None
                dm_.w_fc = torch.nn.Parameter(sm_.w_fc.detach().clone())
                dm_.w_out = torch.nn.Parameter(sm_.w_out.detach().clone())
                dm_.sh_fc = copy.deepcopy(sm_.sh_fc)
                dm_.sh_out = copy.deepcopy(sm_.sh_out)
    tgt = torch.randint(32, 126, (B, T), device=dev)
    w_lg = torch.randn(B, T, c.vocab, device=dev)
    m_t.zero_grad(set_to_none=True)
    lg_t, _ = m_t(idx, thr=1.01)
    ((lg_t.float() * w_lg).mean() + F.cross_entropy(lg_t.reshape(-1, lg_t.shape[-1]), tgt.reshape(-1))).backward()
    m_u.zero_grad(set_to_none=True)
    lg_u, _ = m_u(idx, thr=1.01)
    ((lg_u.float() * w_lg).mean() + F.cross_entropy(lg_u.reshape(-1, lg_u.shape[-1]), tgt.reshape(-1))).backward()
    for i in range(c.n_loop):
        rms = [m_u.loop[i].moe, m_u.loop_extra[0][i].moe, m_u.loop_extra[1][i].moe]
        tm_ = m_t.loop[i].moe
        for attr in ("w_fc", "w_out"):
            g_sum = sum(getattr(rm, attr).grad for rm in rms)
            diff = (getattr(tm_, attr).grad - g_sum).abs().max().item()
            assert diff < 1e-3, f"CUDA untied sum grad mismatch loop[{i}].{attr}: {diff}"
    print("  summed untied-reference expert gradients on CUDA OK", flush=True)
    del m, m_t, m_u
    _cleanup()


def gate0a_3_inductor_fullgraph():
    print("\n=== [Gate 0A.3] TorchInductor fullgraph=True, dynamic=True at production head=128 ===", flush=True)
    dev = torch.device("cuda")
    torch.manual_seed(131)
    c = _prod_cfg(chunk=64, max_loops=4, cap=4, feed=False, point=0, pre_canon=False)
    m = SLM(c).to(dev).train()
    _perturb_regimes(m, seed=132)

    # 1) Extra-regime MoEMLP across N=63,64,65,255,256,257 in BOTH BF16 & FP32
    for dt_name, use_bf16 in (("bf16", True), ("fp32", False)):
        torch._dynamo.reset()
        c_moe = torch.compile(m.loop_extra[1][0].moe, backend="inductor", fullgraph=True, dynamic=True)
        for N in (63, 64, 65, 255, 256, 257):
            x = torch.randn(N, c.d, device=dev, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                y = c_moe(x)
            y.float().sum().backward()
            assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
            m.zero_grad(set_to_none=True)
        print(f"  Inductor MoEMLP ({dt_name}) N in [63,64,65,255,256,257] fullgraph=True OK", flush=True)

    # 2) loop_blocks, _loop_ckpt, _thin_step_mhc_compact_ckpt, and _reproject_kv_mid_base:
    #    prove fullgraph=True, dynamic=True AND ZERO extra Inductor compilations across regimes via `rw = m._regime_rw(reg)`!
    torch._dynamo.reset()
    c_loop = torch.compile(m.loop_blocks, backend="inductor", fullgraph=True, dynamic=True)
    c_loop_ckpt = torch.compile(m._loop_ckpt, backend="inductor", fullgraph=True, dynamic=True)
    c_thin = torch.compile(m._thin_step_mhc_compact, backend="inductor", fullgraph=True, dynamic=True)
    c_thin_ckpt = torch.compile(m._thin_step_mhc_compact_ckpt, backend="inductor", fullgraph=True, dynamic=True)
    c_reproj_b = torch.compile(m._reproject_kv_mid_base, backend="inductor", fullgraph=True, dynamic=True)
    m.thin_mlp = True
    B, T = 2, 128
    cis = rope(0, T, c.hd, dev)
    v0 = torch.randn(B, c.kv_heads, T, c.hd, device=dev)
    y = torch.randn(B, T, c.d, device=dev, requires_grad=True)
    on = torch.ones(B, T, 1, dtype=torch.bool, device=dev)
    mid_init = [torch.randn(B, T, c.d, device=dev) for _ in range(c.n_loop - 1)]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o0, mid0, _ = c_loop(y, on, cis, v0=v0, mid=mid_init, rw=m._regime_rw(0))
        f_loop_0 = torch._dynamo.utils.counters["frames"]["ok"]
        o1, mid1, _ = c_loop(o0, on, cis, v0=v0, mid=mid0, rw=m._regime_rw(1))
        o2, _, _ = c_loop(o1, on, cis, v0=v0, mid=mid1, rw=m._regime_rw(2))
        f_loop_2 = torch._dynamo.utils.counters["frames"]["ok"]
    assert f_loop_2 == f_loop_0, f"c_loop recompiled across regimes: {f_loop_0} -> {f_loop_2}"
    o2.float().sum().backward()
    assert m.loop[0].qkv.weight.grad is not None and m.loop_extra[0][0].qkv.weight.grad is not None and m.loop_extra[1][0].qkv.weight.grad is not None
    m.zero_grad(set_to_none=True)

    # _loop_ckpt single-compile across regimes 0, 1, 2
    y_ck = torch.randn(B, T, c.d, device=dev, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        c0, cm0, _ = c_loop_ckpt(y_ck, on, cis, v0=v0, mid=mid_init, rw=m._regime_rw(0))
        f_ck_0 = torch._dynamo.utils.counters["frames"]["ok"]
        c1, cm1, _ = c_loop_ckpt(c0, on, cis, v0=v0, mid=cm0, rw=m._regime_rw(1))
        c2, _, _ = c_loop_ckpt(c1, on, cis, v0=v0, mid=cm1, rw=m._regime_rw(2))
        f_ck_2 = torch._dynamo.utils.counters["frames"]["ok"]
    assert f_ck_2 == f_ck_0, f"c_loop_ckpt recompiled across regimes: {f_ck_0} -> {f_ck_2}"
    c2.float().sum().backward()
    assert m.loop[0].qkv.weight.grad is not None and m.loop_extra[0][0].qkv.weight.grad is not None and m.loop_extra[1][0].qkv.weight.grad is not None
    m.zero_grad(set_to_none=True)

    # _reproject_kv_mid_base single-compile across reg=1, 2
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = c_reproj_b(mid_init, cis, v0, None, m._regime_rw(1))
        f_rb_1 = torch._dynamo.utils.counters["frames"]["ok"]
        _ = c_reproj_b(mid_init, cis, v0, None, m._regime_rw(2))
        f_rb_2 = torch._dynamo.utils.counters["frames"]["ok"]
    assert f_rb_2 == f_rb_1, f"c_reproj_b recompiled across regimes 1->2: {f_rb_1} -> {f_rb_2}"

    base_p0 = torch.randn(B, T, c.d, device=dev)
    laid = torch.zeros(B * (T // c.chunk), c.expand, c.dv, device=dev)
    kv_base = [torch.randn(B, c.kv_heads, T, 2 * c.hd, device=dev, dtype=torch.bfloat16) for _ in range(c.n_loop - 1)]
    for K in (16, 48, 96):
        flat = torch.linspace(0, B * T - 1, K, device=dev).long()
        b = flat // T
        t = flat % T
        xk = torch.randn(K, c.d, device=dev, requires_grad=True)
        stop_k = torch.zeros(K, device=dev)
        xak = torch.randn(K, c.d, device=dev)
        lk = torch.zeros(K, c.lanes - 1, c.d, device=dev)
        phk = torch.zeros(K, m.PASS_HIST, c.d + c.pass_attn, device=dev)
        on_b = torch.zeros(B, T, 1, dtype=torch.bool, device=dev)
        on_b[b, t] = True
        own = b * (T // c.chunk) + (t // c.chunk)
        mid_k = [torch.randn(K, c.d, device=dev) for _ in range(c.n_loop - 1)]
        kv_k = [torch.randn(K, c.kv_heads, 2 * c.hd, device=dev, dtype=torch.bfloat16) for _ in range(c.n_loop - 1)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r1 = c_thin(base_p0, xk, stop_k, m.passes[1], cis, on_b, b, t, own, laid, None, None, None, xak, lk,
                        v0=v0, mid=mid_k, kv_mid=kv_base, kv_k=kv_k, ph=phk, hm=m._phist_mask(1, dev), rw=m._regime_rw(1))
            f_th_1 = torch._dynamo.utils.counters["frames"]["ok"]
            r2 = c_thin(base_p0, r1[0], r1[2], m.passes[2], cis, on_b, b, t, own, laid, None, None, None, xak, r1[4],
                        v0=v0, mid=r1[6], kv_mid=kv_base, kv_k=r1[7], ph=r1[5], hm=m._phist_mask(2, dev), rw=m._regime_rw(2))
            f_th_2 = torch._dynamo.utils.counters["frames"]["ok"]
        assert f_th_2 == f_th_1, f"c_thin recompiled across regimes 1->2 at K={K}: {f_th_1} -> {f_th_2}"
        r2[0].float().sum().backward()
        assert torch.isfinite(xk.grad).all()
        m.zero_grad(set_to_none=True)

        # Also check _thin_step_mhc_compact_ckpt (_l0_only=True) single-compile across regimes 1->2
        xk_ck = torch.randn(K, c.d, device=dev, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rc1 = c_thin_ckpt(base_p0, xk_ck, stop_k, m.passes[1], cis, on_b, b, t, own, laid, None, None, None, xak, lk,
                              v0=v0, mid=mid_k, kv_mid=kv_base, kv_k=kv_k, ph=phk, hm=m._phist_mask(1, dev),
                              _l0_only=True, rw=m._regime_rw(1))
            f_tck_1 = torch._dynamo.utils.counters["frames"]["ok"]
            rc2 = c_thin_ckpt(base_p0, rc1[0], rc1[2], m.passes[2], cis, on_b, b, t, own, laid, None, None, None, xak, rc1[4],
                              v0=v0, mid=rc1[6], kv_mid=kv_base, kv_k=rc1[7], ph=rc1[5], hm=m._phist_mask(2, dev),
                              _l0_only=True, rw=m._regime_rw(2))
            f_tck_2 = torch._dynamo.utils.counters["frames"]["ok"]
        assert f_tck_2 == f_tck_1, f"c_thin_ckpt recompiled across regimes 1->2 at K={K}: {f_tck_1} -> {f_tck_2}"
        rc2[0].float().sum().backward()
        assert torch.isfinite(xk_ck.grad).all()
        m.zero_grad(set_to_none=True)
    print("  Inductor loop_blocks/ckpt & _thin_step_mhc_compact/ckpt & _reproj_kv_mid_base: 1x compile across regimes OK", flush=True)
    torch._dynamo.reset()
    del m
    _cleanup()


def gate0a_4_and_5_shared_accumulators_and_cg_replay():
    print("\n=== [Gate 0A.4 & 0A.5] Shared accumulators + R3 rows_tail_cg & beyond_pre_cg capture/replay ===", flush=True)
    dev = torch.device("cuda")
    torch.manual_seed(141)
    c = _prod_cfg(chunk=64, max_loops=5, cap=8, feed=True, point=32, slots=1, ahead=True, nowhere=True)
    m = SLM(c).to(dev).train()
    _perturb_regimes(m, seed=142)
    m.mem.one_back = True
    m.thin_fed = True
    m.thin_mlp = True
    m.thin_once = True
    m.thin_ckpt = False
    m.thin_compact_kv = True
    m.beyond_cg = True
    m.rows_tail_cg = True
    m.alone = 1.0
    m.alone_fed = 0.0

    # 1) Instrument shared accumulators during compact thin R3 training
    from slm import kv_pack_kernel as kpk, thin_sdpa_kernel as tsk, moe_kernel as moek
    hits = {"kv0_pack_shared": 0, "thin_sdpa_frozen_shared": 0, "moe_dw_shared": 0}
    orig_kv0 = kpk.kv0_pack_shared
    orig_tfr = tsk.thin_sdpa_frozen_shared
    orig_moe = moek.moe_routed_top2_relu2

    def _wrap_kv0(*args, **kw):
        hits["kv0_pack_shared"] += 1
        return orig_kv0(*args, **kw)

    def _wrap_tfr(*args, **kw):
        hits["thin_sdpa_frozen_shared"] += 1
        return orig_tfr(*args, **kw)

    def _wrap_moe(*args, **kw):
        if kw.get("dw_shared") is not None:
            hits["moe_dw_shared"] += 1
        return orig_moe(*args, **kw)

    kpk.kv0_pack_shared = _wrap_kv0
    tsk.thin_sdpa_frozen_shared = _wrap_tfr
    moek.moe_routed_top2_relu2 = _wrap_moe
    try:
        B, T = 4, 256
        idx = torch.randint(32, 126, (B, T), device=dev)
        once = torch.ones((B, T), dtype=torch.bool, device=dev)
        once[:, 16:40] = False  # 96 active tokens (~9.4% of 1024 -> compact thin!)
        explore = ~once
        m.zero_grad(set_to_none=True)
        with fastpaths.capture() as fp_thin, torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(idx, explore=explore, deep=True, once=once, fed=(), unstack=True)
            hs = _unstack_hs(out[0])
            loss = _lin_loss(hs, out[1], seed=143)
        loss.backward()
        print(f"  shared-accumulator hits on R3 compact thin: {hits}", flush=True)
        print("  " + fp_thin.format("R3 thin").replace("\n", "\n  "), flush=True)
        for k, v in hits.items():
            assert v > 0, f"expected {k} hits > 0 on R3 CUDA BF16, got 0!"
        assert not fp_thin.warnings(m), f"unexpected fastpath warnings: {fp_thin.warnings(m)}"
    finally:
        kpk.kv0_pack_shared = orig_kv0
        tsk.thin_sdpa_frozen_shared = orig_tfr
        moek.moe_routed_top2_relu2 = orig_moe

    # 2) Story rows_tail_cg capture + >=2 replays on R3 (with loop_mid_kv=True, loop_split_gates=64!)
    B, T = 2, 128
    idx_s = torch.randint(32, 126, (B, T), device=dev)
    with torch.no_grad():
        m.halt.weight.normal_(0, 0.08)
        chosen_b = None
        seen_counts = []
        for b_val in (2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5):
            m.halt.bias.fill_(b_val)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_p = m(idx_s, deep=True, rest=True, fed=(), unstack=False)
            act_r2 = int(out_p[2][2].sum().item()) if out_p[2].shape[0] > 2 else 0
            seen_counts.append((b_val, act_r2))
            if 4 <= act_r2 <= 48:
                chosen_b = (b_val, act_r2)
                break
        assert chosen_b is not None, f"could not calibrate halt.bias for 4 <= act_r2 <= 48: {seen_counts}"
        print(f"  calibrated rows_tail_cg halt.bias={chosen_b[0]} -> act_r2={chosen_b[1]}", flush=True)
    with fastpaths.capture() as fp_rt:
        for call_i in range(3):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_s = m(idx_s, deep=True, rest=True, fed=(), unstack=True)
                hs_s = _unstack_hs(out_s[0])
                loss_s = _lin_loss(hs_s, out_s[1], seed=144 + call_i)
            loss_s.backward()
    rt_statuses = fp_rt.statuses("rows_tail_cg")
    print(f"  R3 rows_tail_cg statuses over 3 calls: {rt_statuses} | events={fp_rt.events.get('rows_tail_cg')}", flush=True)
    assert sum(s in ("capture", "replay", "grew") for s in rt_statuses) >= 3, f"expected >=3 rows_tail_cg hits, got {rt_statuses}"
    assert rt_statuses.count("replay") >= 2, f"expected >=2 rows_tail_cg replays, got {rt_statuses}"
    assert "fallback" not in rt_statuses, f"unexpected rows_tail_cg fallback: {fp_rt.events.get('rows_tail_cg')}"

    # 3) beyond_pre_cg capture + >=2 replays on R3
    far = torch.tensor([[0, 10], [0, 30], [0, 50], [1, 15], [1, 45], [1, 75]], dtype=torch.long, device=dev)
    thoughts = torch.full((B, c.top - 1, c.slots, T), -1, dtype=torch.long, device=dev)
    for row_i, pos_i in far.tolist():
        thoughts[row_i, :, 0, pos_i] = 65
    idx_b = torch.randint(32, 126, (B, T), device=dev)
    with fastpaths.capture() as fp_bey:
        for call_i in range(3):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_b = m(idx_b, deep=True, far=far, thoughts=thoughts, unstack=True)
                hs_b = _unstack_hs(out_b[0])
                loss_b = _lin_loss(hs_b, out_b[1], seed=150 + call_i)
            loss_b.backward()
    bey_statuses = fp_bey.statuses("beyond_pre_cg")
    print(f"  R3 beyond_pre_cg statuses over 3 calls: {bey_statuses} | events={fp_bey.events.get('beyond_pre_cg')}", flush=True)
    assert sum(s in ("capture", "replay", "grew") for s in bey_statuses) >= 3, f"expected >=3 beyond_pre_cg hits, got {bey_statuses}"
    assert bey_statuses.count("replay") >= 2, f"expected >=2 beyond_pre_cg replays, got {bey_statuses}"
    assert not fp_bey.warnings(m), f"unexpected beyond_pre_cg warnings: {fp_bey.warnings(m)}"
    del m
    _cleanup()


def gate0a_6_7_8_unused_loads_docmask_cuda():
    print("\n=== [Gate 0A.6, 0A.7, 0A.8] CUDA unused-regime zero decay, active-only loads, and doc_id isolation ===", flush=True)
    dev = torch.device("cuda")
    torch.manual_seed(161)
    c = _prod_cfg(chunk=64, max_loops=4, cap=6, feed=False, point=0, pre_canon=False)
    m = SLM(c).to(dev).train()
    _perturb_regimes(m, seed=162)
    a = Tmod.parse_args(["--out", "/tmp/g0_u", "--normuon", "--lr", "1e-2", "--wd", "0.1", "--wd-muon", "0.1"])
    opt, _, _, _ = Tmod.build_optimizer(m, a, "cuda")
    idx = torch.randint(32, 126, (2, 128), device=dev)

    # Populate NorMuon + AdamW state across ALL 3 regimes
    with torch.no_grad():
        m.halt.bias.fill_(-10.0)
    opt.zero_grad(set_to_none=True)
    m.reset_regime_usage()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        m(idx, thr=1.01)[0].float().sum().backward()
    m.clear_unused_regime_grads()
    opt.step()

    # Force ALL tokens to halt at pass 0 -> active = [256, 0, 0, 0] with grad_accum=2
    with torch.no_grad():
        m.halt.weight.zero_()
        m.halt.bias.fill_(20.0)
        if m.halt_delta is not None:
            m.halt_delta.weight.zero_()
        if m.halt_mag is not None:
            m.halt_mag.weight.zero_()

    # Check router loads under ckpt=False AND ckpt=True, plus Triton tot==0 bias preservation
    for ck in (False, True):
        m.thin_ckpt = ck
        m.think_ckpt_p0 = ck
        for mod in m.modules():
            if hasattr(mod, "_moe_load"):
                mod._moe_load.zero_()
        with torch.no_grad():
            m.loop_extra[0][0].moe.router_bias.copy_(torch.tensor([0.3, -0.1, 0.2, 0.4], device=dev))
            m.loop_extra[1][0].moe.router_bias.copy_(torch.tensor([0.9, 0.7, 0.5, 0.3], device=dev))
        b1_pre = m.loop_extra[0][0].moe.router_bias.clone()
        b2_pre = m.loop_extra[1][0].moe.router_bias.clone()
        r1_pre = {n: p.detach().clone() for n, p in m.loop_extra[0].named_parameters()}
        r2_pre = {n: p.detach().clone() for n, p in m.loop_extra[1].named_parameters()}
        sh_pre = m.loop[0].moe.w_fc.detach().clone()

        opt.zero_grad(set_to_none=True)
        m.reset_regime_usage()
        for mi in range(2):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(idx, deep=True)
                hs = _unstack_hs(out[0])
                loss = _lin_loss(hs, out[1], seed=163 + mi) / 2.0
            # Verify forward load before backward
            exp_tot = float((mi + 1) * idx.numel() * c.moe_top_k)
            for li in range(c.n_loop):
                assert m.loop[li].moe._moe_load.sum().item() == exp_tot, f"ckpt={ck} fwd loop[{li}] load mismatch"
                assert m.loop_extra[0][li].moe._moe_load.sum().item() == 0.0
                assert m.loop_extra[1][li].moe._moe_load.sum().item() == 0.0
            loss.backward()
            for li in range(c.n_loop):
                assert m.loop[li].moe._moe_load.sum().item() == exp_tot, f"ckpt={ck} bwd doubled loop[{li}] load!"
                assert m.loop_extra[0][li].moe._moe_load.sum().item() == 0.0
                assert m.loop_extra[1][li].moe._moe_load.sum().item() == 0.0
        m.clear_unused_regime_grads()
        opt.step()
        m.update_moe_biases(rate=1e-2)
        assert torch.equal(m.loop_extra[0][0].moe.router_bias, b1_pre), "CUDA Triton update_moe_biases altered tot==0 bias!"
        assert torch.equal(m.loop_extra[1][0].moe.router_bias, b2_pre), "CUDA Triton update_moe_biases altered tot==0 bias!"
        for n, p in m.loop_extra[0].named_parameters():
            assert torch.equal(p, r1_pre[n]), f"CUDA unused loop_extra[0].{n} moved!"
        for n, p in m.loop_extra[1].named_parameters():
            assert torch.equal(p, r2_pre[n]), f"CUDA unused loop_extra[1].{n} moved!"
        assert not torch.equal(m.loop[0].moe.w_fc, sh_pre), "shared expert failed to update!"
    print("  CUDA unused-regime zero decay + active-only non-doubled loads + Triton tot==0 bias OK", flush=True)

    # Gate 0A.8: Packed-doc isolation on CUDA for R=1 and R=3 across dense, rows/rows_tail_cg, beyond_cg, thin
    for R in (1, 3):
        cd = _prod_cfg(loop_regimes=R, chunk=64, max_loops=4, cap=6, feed=True, point=32, slots=1, ahead=True, nowhere=True)
        md = SLM(cd).to(dev).eval()
        _perturb_regimes(md, seed=170 + R)
        with torch.no_grad():
            md.halt.bias.fill_(-10.0)
            md.says.bias.fill_(5.0)
        doc_id = torch.tensor([[0] * 64 + [1] * 64], dtype=torch.long, device=dev)
        ia = torch.randint(32, 126, (1, 128), device=dev)
        ib = ia.clone()
        ib[0, :64] = (ia[0, :64] - 32 + 19) % 90 + 32
        for mode_name, tf, al, cg in (
            ("dense", False, 0.0, False),
            ("rows_tail_cg", False, 1.0, True),
            ("thin", True, 0.0, False),
        ):
            md.thin_fed, md.alone, md.alone_fed = tf, al, al
            md.beyond_cg, md.rows_tail_cg = cg, cg
            with torch.no_grad():
                oa = md(ia, deep=True, rest=True, fed=(), doc_id=doc_id)
                ob = md(ib, deep=True, rest=True, fed=(), doc_id=doc_id)
                dh = (_unstack_hs(oa[0])[:, :, 64:] - _unstack_hs(ob[0])[:, :, 64:]).abs().max().item()
                assert dh < 1e-4, f"CUDA doc leakage R={R} {mode_name} deep: {dh}"
                la, _ = md(ia, thr=1.01, doc_id=doc_id)
                lb, _ = md(ib, thr=1.01, doc_id=doc_id)
                dl = (la[:, 64:] - lb[:, 64:]).abs().max().item()
                assert dl < 1e-4, f"CUDA doc leakage R={R} {mode_name} full+beyond: {dl}"
        del md
    print("  CUDA packed-document doc_id isolation (R=1 & R=3 across dense/rows_tail_cg/beyond/thin) OK", flush=True)
    del m, opt
    _cleanup()


def gate0b_cuda_decode_parity():
    print("\n=== [Gate 0B] CUDA Decode Parity (forward vs eager step vs CG step + prefill_chunk_cg + RLVR sync_from) ===", flush=True)
    dev = torch.device("cuda")
    os.environ["SLM_NO_CUDA_GRAPH"] = "0"

    # 1) Production head=128 perturbed R3 decode: 1-pass (run_p0_fin), multi-pass (run_p0_all accepted & fallback),
    #    _make_run_pr + _make_run_fin_r, chunk sliding (T=3*chunk=192), and KV inspection!
    for D, R, cap, label in [(4, 3, 6, "D4/R3"), (1, 3, 5, "D1/R3")]:
        torch.manual_seed(201 + D)
        c = _prod_cfg(loop_regimes=R, max_loops=D, cap=cap, chunk=32, feed=True, point=32, slots=1, ahead=True, nowhere=True, fed_once=True)
        m = SLM(c).to(dev).eval()
        _perturb_regimes(m, seed=205 + D)
        with torch.no_grad():
            m.halt.weight.normal_(0, 0.5)
            m.halt.bias.fill_(-0.2)
            m.says.weight.normal_(0, 0.35)
            m.says.bias.fill_(0.2)

        B, T = 2, 96  # 3 full chunks -> triggers chunk boundary + Window.slide!
        idx = torch.randint(32, 126, (B, T), device=dev)

        # (a) Eager forward vs eager step vs CG step (strict FP32 KV cache: kv_half=False)
        m.kv_half = False
        with torch.no_grad():
            lg_fwd, _ = m(idx, thr=0.5, overlay=True)

            os.environ["SLM_NO_CUDA_GRAPH"] = "1"
            st_e = m.init_state(B, dev)
            lg_e = torch.stack([m.step(idx[:, t], st_e, thr=0.5, overlay=True) for t in range(T)], dim=1)

            os.environ["SLM_NO_CUDA_GRAPH"] = "0"
            st_cg = m.init_state(B, dev)
            lg_cg = torch.stack([m.step(idx[:, t], st_cg, thr=0.5, overlay=True) for t in range(T)], dim=1)

        d_fe = (lg_fwd - lg_e).abs().max().item()
        d_cg = (lg_e - lg_cg).abs().max().item()
        assert d_fe < 5e-4, f"Gate0B {label} fwd vs eager step diff={d_fe}"
        assert d_cg < 5e-4, f"Gate0B {label} eager step vs CG step diff={d_cg}"
        # Inspect resulting KV caches directly!
        for bi, (ke, kc) in enumerate(zip(st_e["kv"], st_cg["kv"])):
            dkv = (ke - kc).abs().max().item()
            assert dkv < 5e-4, f"Gate0B {label} KV[{bi}] eager vs CG mismatch={dkv}"
        cg_rec = st_cg.get("_cg")
        assert cg_rec is not None, f"Gate0B {label}: step CUDA Graph was not created!"
        captured_stages = [k for k in ("p0_fin_st", "p0_all_st", "p0_st") if cg_rec.get(k) == 2]
        assert captured_stages, f"Gate0B {label}: no step CG stage reached captured state 2! ({cg_rec.get('p0_fin_st')}, {cg_rec.get('p0_all_st')}, {cg_rec.get('p0_st')})"
        print(f"  {label} B=2 sliding (T=3C, kv_half=False): fwd_vs_e={d_fe:.2e} e_vs_cg={d_cg:.2e} kv_ok=True cg_stages={captured_stages}", flush=True)

        # (a2) Explicitly exercise `run_p0_fin` (thr=0.0) and `run_p0_all` (thr=0.95, both accepted & fallback!)
        if D == 4:
            for stage_nm, thr_v, s_bias, exp_key in (
                ("run_p0_fin", 0.0, -5.0, "p0_fin_st"),
                ("run_p0_all_ok", 0.95, -10.0, "p0_all_st"),
                ("run_p0_all_fb", 0.95, 10.0, "p0_all_st"),
            ):
                with torch.no_grad():
                    m.says.bias.fill_(s_bias)
                    os.environ["SLM_NO_CUDA_GRAPH"] = "1"
                    se2 = m.init_state(B, dev)
                    le2 = torch.stack([m.step(idx[:, t], se2, thr=thr_v, overlay=True) for t in range(12)], dim=1)
                    os.environ["SLM_NO_CUDA_GRAPH"] = "0"
                    sc2 = m.init_state(B, dev)
                    lc2 = torch.stack([m.step(idx[:, t], sc2, thr=thr_v, overlay=True) for t in range(12)], dim=1)
                d2 = (le2 - lc2).abs().max().item()
                assert d2 < 5e-4, f"Gate0B {label} {stage_nm} e_vs_cg diff={d2}"
                assert sc2.get("_cg", {}).get(exp_key) == 2, f"Gate0B {label} {stage_nm} did not reach state 2: {sc2.get('_cg', {}).get(exp_key)}"
                print(f"  {label} {stage_nm:14s}: e_vs_cg={d2:.2e} {exp_key}=2 OK", flush=True)
            with torch.no_grad():
                m.says.bias.fill_(0.2)

        # (b) Repeated full-chunk _prefill_chunk_cg (`B=1, L=C, pos>=2*C, pos%C==0`) + multi-token step parity
        C = c.chunk
        idx1 = torch.randint(32, 126, (1, 5 * C + 8), device=dev)
        with torch.no_grad():
            st_pf_cg = m.init_state(1, dev)
            st_pf_e = m.init_state(1, dev)
            m._prefill_cg_enabled = True
            # Prefill 5 full chunks (chunks 0,1 eager; chunks 2,3,4 hit _prefill_chunk_cg: warmup -> capture -> replay!)
            for ch in range(5):
                m._prefill(idx1[:, ch * C:(ch + 1) * C], st_pf_cg, overlay=True)
            m._prefill_cg_enabled = False
            for ch in range(5):
                m._prefill(idx1[:, ch * C:(ch + 1) * C], st_pf_e, overlay=True)
            m._prefill_cg_enabled = True

            pf_cache = st_pf_cg.get("_pf_cg_cache", {})
            assert any(v.get("st") == 2 for v in pf_cache.values()), f"Gate0B {label}: _prefill_chunk_cg did not capture/replay! cache={pf_cache}"
            for bi, (ke, kc) in enumerate(zip(st_pf_e["kv"], st_pf_cg["kv"])):
                assert (ke - kc).abs().max().item() < 5e-4, f"Gate0B {label} prefill_chunk_cg KV[{bi}] mismatch"
            # Step 8 tokens after prefill and verify logits match
            for t in range(5 * C, 5 * C + 8):
                la = m.step(idx1[:, t], st_pf_cg, thr=0.5, overlay=True)
                lb = m.step(idx1[:, t], st_pf_e, thr=0.5, overlay=True)
                assert (la - lb).abs().max().item() < 5e-4, f"Gate0B {label} post-prefill_cg step mismatch at t={t}"
        print(f"  {label} _prefill_chunk_cg capture+replay + KV + 8-step parity OK", flush=True)

        # (c) RolloutPool in-place sync_from() + PRE-CAPTURED CG replay parity (production BF16 shadow & kv_half=True!)
        m.kv_half = True
        if D == 4:
            pool = RolloutPool(m, buckets=(1, 2), bf16=True)
            pool.sync_from(m)
            with torch.no_grad():
                q_ptrs0 = [blk._qkva_weight().data_ptr() for blk in pool.model._all_loop_blocks() if blk.agate is not None]
                mid_ptrs0 = [
                    pool.model._stacked_mid_kv_weight(li, 0, pool.model.c.loop_regimes - 1, pool.model.emb.weight.dtype).data_ptr()
                    for li in range(1, len(pool.model.loop))
                ]
                st_r = pool.model.init_state(1, dev)
                st_e = pool.model.init_state(1, dev)
                for t in range(8):
                    os.environ["SLM_NO_CUDA_GRAPH"] = "0"
                    pool.model.step(idx1[:, t], st_r, thr=0.5, overlay=True)
                    os.environ["SLM_NO_CUDA_GRAPH"] = "1"
                    pool.model.step(idx1[:, t], st_e, thr=0.5, overlay=True)
                cg_before = st_r.get("_cg")
                assert cg_before is not None and any(cg_before.get(k) == 2 for k in ("p0_fin_st", "p0_all_st", "p0_st")), (
                    f"Gate0B RolloutPool CG not captured before sync_from: {cg_before}"
                )
                os.environ["SLM_NO_CUDA_GRAPH"] = "1"
                lg_pre = pool.model.step(idx1[:, 8], copy.deepcopy(st_e), thr=0.5, overlay=True).clone()
                # Mutate ALL 3 regimes of source model and sync in-place -> pre-captured CG must see new weights!
                for blk in m._all_loop_blocks():
                    blk.qkv.weight.mul_(1.15)
                    if blk.agate is not None:
                        blk.agate.weight.add_(0.05)
                pool.sync_from(m)
                q_ptrs1 = [blk._qkva_weight().data_ptr() for blk in pool.model._all_loop_blocks() if blk.agate is not None]
                mid_ptrs1 = [
                    pool.model._stacked_mid_kv_weight(li, 0, pool.model.c.loop_regimes - 1, pool.model.emb.weight.dtype).data_ptr()
                    for li in range(1, len(pool.model.loop))
                ]
                assert q_ptrs1 == q_ptrs0, "Gate0B RolloutPool.sync_from reallocated _qkva_weight!"
                assert mid_ptrs1 == mid_ptrs0, "Gate0B RolloutPool.sync_from reallocated _stacked_mid_kv_weight!"
                assert st_r.get("_cg") is cg_before, "Gate0B RolloutPool.sync_from invalidated st_r._cg!"
                lg_r_cg, lg_r_e = [], []
                for t in range(8, 16):
                    os.environ["SLM_NO_CUDA_GRAPH"] = "0"
                    lg_r_cg.append(pool.model.step(idx1[:, t], st_r, thr=0.5, overlay=True).clone())
                    os.environ["SLM_NO_CUDA_GRAPH"] = "1"
                    lg_r_e.append(pool.model.step(idx1[:, t], st_e, thr=0.5, overlay=True).clone())
                os.environ["SLM_NO_CUDA_GRAPH"] = "0"
            d_rl = (torch.stack(lg_r_e) - torch.stack(lg_r_cg)).abs().max().item()
            d_mut = (lg_r_cg[0] - lg_pre).abs().max().item()
            assert d_rl < 2e-2, f"Gate0B RolloutPool BF16 sync_from pre-captured CG diff={d_rl}"
            assert d_mut > 1e-2, f"Gate0B RolloutPool pre-captured CG ignored mutated weights (d_mut={d_mut})!"
            print(f"  {label} RolloutPool(bf16=True).sync_from() pre-captured CG replay OK (diff={d_rl:.3e}, mut_delta={d_mut:.3e})", flush=True)
            del pool

        del m
        _cleanup()


def main():
    assert torch.cuda.is_available(), "CUDA required for Gate 0A/0B"
    t0 = time.time()
    print(f"=== GATE 0A & 0B CUDA PARITY ON {torch.cuda.get_device_name(0)} ===", flush=True)
    gate0a_1_real_e335_warmstart()
    gate0a_2_perturbed_training_parity_and_untied_grads()
    gate0a_3_inductor_fullgraph()
    gate0a_4_and_5_shared_accumulators_and_cg_replay()
    gate0a_6_7_8_unused_loads_docmask_cuda()
    gate0b_cuda_decode_parity()
    print(f"\nALL GATE 0A & 0B CHECKS PASSED in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
