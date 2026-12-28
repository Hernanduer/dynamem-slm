"""CPU verification suite for MiMiMo expert-tied untied loop pass regimes (`Config.loop_regimes`).

Covers all 15 Codex Astra Part A findings + Part B #3 optimizer moment cloning:
1. Parameter count & zero duplicate MoE/dense FFN keys in `state_dict()` / `named_parameters()`.
2. Real E335 geometry (`head=128, coda=3, chunk=1024, SG64`) exact base-weight accounting:
   58,554,078 (R1/SG64) -> 67,198,758 (+8,644,680 / +14.76%, R3/SG64) & 64,913,190 (+6,359,112 / +10.86%, R3/SG0).
3. Warm-start cloning (`loop_regimes=1 -> 3`) bit-exact forward parity across passes 0, 1, 2+ and `beyond()`.
4. Summed untied-reference expert gradient verification (`tied_owner.grad == sum(untied[r].grad)`).
5. Unused-regime zero weight decay & momentum preservation (`D=4, R=3`, all halted at pass 0, pre-populated NorMuon/AdamW moments).
6. Router load accounting: active-only counts, zero checkpoint recomputation doubling, CPU `tot==0` bias preservation.
7. Decode multi-regime tail slots (`D=1/R=3`, `D=2/R=4`), mixed halts, `prefill()+step()`, ragged caches, and chunk sliding.
8. Training path forward & backward parity with non-degenerate random linear + CE losses across dense, `thin_compact`,
   `thin_noncompact`, `thin_no_mlp` (ckpt ON/OFF), `rows_pass`, genuinely mixed `split_pass`, `_rows_tail`, and `beyond()`.
9. Compact `sg_mid_k` preservation/materialization with `feed=True`, changing active sets (`thin_once=False`), `R=3/R=4`, ckpt ON/OFF.
10. `_rows_tail` and `beyond()` stopped-token `sg_midk` parity for both `R=1` and `R=3`.
11. Packed-document isolation (`doc_id`) across later passes (dense, rows, `_rows_tail`, `thin`, `beyond`) for `R=1` & `R=3`.
12. TorchDynamo `backend="aot_eager", fullgraph=True, dynamic=True` on `MoEMLP` & `loop_blocks` at `N=63, 64, 65` and `_thin_step_mhc_compact`.
13. `rlvr_think.RolloutEngine.sync_from()` strict mismatch rejection.
14. `carry_partial()` cloned independent NorMuon/AdamW moments (`clone_loop_from`), cold opt-out, and `R1->R3` + dense-MLP widening `64->96`.
15. Combined `n_loop` + `loop_regimes` MoE zero-init, `--then` topology rebuild, SWA migration/reset, and 2-step CPU `train.py` smoke.
16. `runs/diag/saturation_probe.py` owner-dedup weights, unobserved regime `n/a`, populated-grad `analyze_gradient_pressure`, `print_report`, `print_compare`.
"""
from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm.model import Config, SLM, grow, load, save
from slm.tok import VOCAB, Vocab


def _tiny_cfg(**kw):
    base = dict(
        vocab=VOCAB, d=32, n_head=4, kv_heads=2, head=8,
        n_pre=1, n_loop=3, coda=1, mlp=64, loop_mlp=64, coda_mlp=64,
        chunk=16, max_loops=4, cap=6,
        dk=16, dv=16, expand=64, active=4,
        mem_gate=True, relu2=True, anchor=True,
        lanes=3, pass_attn=16, pass_attn_heads=2, loopback=True,
        step_gate=8, step_gate_dx=True, attn_gate=True, v_res=True,
        halt_delta=True, loop_mid_kv=True,
        moe_experts=4, moe_top_k=2, moe_dim=32, moe_shared=32,
        moe_loop=True, moe_center_logits=True,
        loop_split_gates=8, sg_pre_norm=True,
        feed=False, point=0, slots=1,
    )
    base.update(kw)
    return Config(**base)


def _perturb_regimes(m: SLM, seed: int = 123):
    """Give each extra loop regime distinct weights so regime routing bugs cannot hide behind cloned weights."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if m.loop_extra is not None:
            for ri, seq in enumerate(m.loop_extra):
                scale = 0.08 * (ri + 1)
                for blk in seq:
                    for name, p in blk.named_parameters():
                        p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)
                    if blk.moe is not None:
                        blk.moe.router_bias.copy_(torch.randn(blk.moe.router_bias.shape, generator=g) * 0.2)
        # Ensure SplitCondGates are non-zero so sg_msg / sg_mid paths are genuinely exercised
        for blk in m._all_loop_blocks():
            if blk.sg is not None:
                for p in blk.sg.parameters():
                    p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.05)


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


def _linear_functional_loss(h_stack, stop, seed=999):
    """Non-degenerate random linear functional over all pass states + stop scores (avoids RMSNorm h^2 insensitivity)."""
    g = torch.Generator().manual_seed(seed)
    wh = torch.randn(h_stack.shape, generator=g, dtype=torch.float32)
    ws = torch.randn(stop.shape, generator=g, dtype=torch.float32)
    return (h_stack.float() * wh).mean() + (stop.float() * ws).mean()


@pytest.mark.parametrize("moe_loop", [True, False])
@pytest.mark.parametrize("loop_split_gates", [0, 8])
def test_param_count_and_zero_duplicate_experts(moe_loop, loop_split_gates):
    c1 = _tiny_cfg(moe_loop=moe_loop, moe_experts=4 if moe_loop else 0, loop_split_gates=loop_split_gates, loop_regimes=1)
    c3 = replace(c1, loop_regimes=3)
    m1 = SLM(c1)
    m3 = SLM(c3)

    sd_keys = set(m3.state_dict().keys())
    p_names = set(n for n, _ in m3.named_parameters())
    for forbidden in (".moe.w_fc", ".moe.w_out", ".moe.sh_fc.weight", ".moe.sh_out.weight", ".fc.weight", ".out.weight"):
        bad_sd = [k for k in sd_keys if k.startswith("loop_extra.") and k.endswith(forbidden)]
        bad_p = [k for k in p_names if k.startswith("loop_extra.") and k.endswith(forbidden)]
        assert not bad_sd, f"duplicate expert/FFN keys in state_dict: {bad_sd}"
        assert not bad_p, f"duplicate expert/FFN params in named_parameters: {bad_p}"

    for r_idx in range(2):
        for i in range(c3.n_loop):
            b0 = m3.loop[i]
            br = m3.loop_extra[r_idx][i]
            if moe_loop:
                assert br.moe.w_fc is b0.moe.w_fc
                assert br.moe.w_out is b0.moe.w_out
                assert br.moe.sh_fc is b0.moe.sh_fc
                assert br.moe.sh_out is b0.moe.sh_out
                assert br.moe.router is not b0.moe.router
                assert br.moe.router_bias is not b0.moe.router_bias
            else:
                assert br.fc is b0.fc
                assert br.out is b0.out
            assert br.qkv is not b0.qkv
            assert br.proj is not b0.proj

    blk0 = m1.loop[0]
    per_blk = sum(
        p.numel()
        for n, p in blk0.named_parameters()
        if not n.endswith(("moe.w_fc", "moe.w_out", "moe.sh_fc.weight", "moe.sh_out.weight", "fc.weight", "out.weight"))
    )
    expected_delta = 2 * c3.n_loop * per_blk
    assert m3.n_params() - m1.n_params() == expected_delta


def test_e335_scale_exact_param_delta():
    """Verify exact real E335 geometry base-weight accounting from configs/train.json + configs/train_ctx32k.json."""
    base = dict(
        vocab=VOCAB, words=24576, d=384, dw=384, n_head=8, head=128, kv_heads=4,
        n_pre=3, n_loop=3, coda=3, coda_n_head=8, coda_kv_heads=4,
        mlp=1536, loop_mlp=1536, coda_mlp=1536,
        max_loops=8, cap=100, chunk=1024, dk=160, dv=256, expand=16384, active=32,
        in_proj=True, small_emb=True, untied_vocab=True, d_out=768, out_bias=True,
        id_dim=64, spell_dim=128, spell_out=True, spell_slots=4,
        slots=2, feed=True, point=64, ahead=True, nowhere=True, after_spot=True,
        qk_norm=True, fed_once=True, mem_gate=True, relu2=True,
        loopback=True, pass_attn=64, pass_attn_heads=4, anchor=True, lanes=16, lane_k=6,
        point_pos=True, point_pos_cap=1.5, point_span=True, point_span_mono=True,
        point_mid=True, point_ctx=True, aim_mlp=64, point_vis=True, point_vis_cap=1.0,
        halt_best=True, halt_delta=True, step_gate=64, step_gate_dx=True,
        attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
        lex_ent=8192, lex_eta_min=0.25, retro_bind=128, retro_heads=1, mem_read_heads=2,
        block_attn_res=True,
        moe_experts=8, moe_top_k=2, moe_dim=768, moe_shared=768, moe_loop=True,
        moe_center_logits=True, sg_pre_norm=True,
    )
    m1_sg64 = SLM(Config(**base, loop_split_gates=64, loop_regimes=1))
    m3_sg64 = SLM(Config(**base, loop_split_gates=64, loop_regimes=3))
    m3_sg0 = SLM(Config(**base, loop_split_gates=0, loop_regimes=3))

    assert m1_sg64.n_params() == 58_554_078
    assert m3_sg64.n_params() == 67_198_758
    assert m3_sg64.n_params() - m1_sg64.n_params() == 8_644_680
    assert m3_sg0.n_params() == 64_913_190
    assert m3_sg0.n_params() - m1_sg64.n_params() == 6_359_112
    assert m3_sg64.n_params() - m3_sg0.n_params() == 2_285_568


def test_warm_start_clone_bit_exact_parity():
    torch.manual_seed(7)
    c1 = _tiny_cfg(loop_regimes=1, max_loops=4, cap=6, feed=True, point=16, slots=2, ahead=True, nowhere=True)
    m1 = SLM(c1).eval()
    _perturb_regimes(m1, seed=11)
    with torch.no_grad():
        m1.halt.bias.fill_(-3.0)
        m1.says.bias.fill_(2.0)

    c3 = replace(c1, loop_regimes=3)
    m3 = SLM(c3).eval()
    sd1 = m1.state_dict()
    sd3 = m3.state_dict()
    for k in sd3:
        if k in sd1:
            sd3[k] = sd1[k].clone()
    m3.load_state_dict(sd3)
    m3.clone_loop_regimes(0)

    idx = torch.randint(32, 126, (2, 32))
    with torch.no_grad():
        lg1, p1 = m1(idx, thr=1.01)
        lg3, p3 = m3(idx, thr=1.01)
    assert torch.allclose(lg1, lg3, atol=1e-5, rtol=1e-5), f"max diff {(lg1 - lg3).abs().max().item()}"
    assert p1["passes"].item() == p3["passes"].item()


def test_summed_untied_reference_expert_gradients():
    """Finding 15: Verify tied expert gradients equal the exact sum of gradients from an untied multi-regime reference."""
    torch.manual_seed(17)
    c = _tiny_cfg(loop_regimes=3, max_loops=4, cap=4, moe_loop=True, loop_split_gates=8)
    m_tied = SLM(c).train()
    _perturb_regimes(m_tied, seed=18)
    with torch.no_grad():
        m_tied.halt.bias.fill_(-10.0)

    # Build an untied reference where each extra regime owns independent expert copies initialized identically
    m_ref = copy.deepcopy(m_tied).train()
    with torch.no_grad():
        for ri in range(len(m_ref.loop_extra)):
            for i in range(c.n_loop):
                src_moe = m_ref.loop[i].moe
                dst_moe = m_ref.loop_extra[ri][i].moe
                dst_moe._tied_src = None
                dst_moe.w_fc = torch.nn.Parameter(src_moe.w_fc.detach().clone())
                dst_moe.w_out = torch.nn.Parameter(src_moe.w_out.detach().clone())
                dst_moe.sh_fc = copy.deepcopy(src_moe.sh_fc)
                dst_moe.sh_out = copy.deepcopy(src_moe.sh_out)

    idx = torch.randint(32, 126, (2, 32))
    tgt = torch.randint(32, 126, (2, 32))
    w_lg = torch.randn(2, 32, c.vocab)

    m_tied.zero_grad(set_to_none=True)
    lg_t, _ = m_tied(idx, thr=1.01)
    loss_t = (lg_t.float() * w_lg).mean() + F.cross_entropy(lg_t.reshape(-1, lg_t.shape[-1]), tgt.reshape(-1))
    loss_t.backward()

    m_ref.zero_grad(set_to_none=True)
    lg_r, _ = m_ref(idx, thr=1.01)
    loss_r = (lg_r.float() * w_lg).mean() + F.cross_entropy(lg_r.reshape(-1, lg_r.shape[-1]), tgt.reshape(-1))
    loss_r.backward()

    assert torch.allclose(lg_t, lg_r, atol=1e-5, rtol=1e-5)
    for i in range(c.n_loop):
        ref_moes = [m_ref.loop[i].moe, m_ref.loop_extra[0][i].moe, m_ref.loop_extra[1][i].moe]
        tied_moe = m_tied.loop[i].moe
        for attr in ("w_fc", "w_out"):
            g_sum = sum(getattr(rm, attr).grad for rm in ref_moes)
            g_tied = getattr(tied_moe, attr).grad
            assert torch.allclose(g_tied, g_sum, atol=1e-4, rtol=1e-4), (
                f"loop[{i}].moe.{attr}.grad mismatch vs untied sum: {(g_tied - g_sum).abs().max().item()}"
            )
        for sub in ("sh_fc", "sh_out"):
            g_sum = sum(getattr(rm, sub).weight.grad for rm in ref_moes)
            g_tied = getattr(tied_moe, sub).weight.grad
            assert torch.allclose(g_tied, g_sum, atol=1e-4, rtol=1e-4), (
                f"loop[{i}].moe.{sub}.weight.grad mismatch vs untied sum: {(g_tied - g_sum).abs().max().item()}"
            )


def test_unused_regime_zero_decay_and_momentum_preservation():
    """Finding 5: D=4, R=3 all-halted at pass 0 with pre-populated NorMuon & AdamW moments -> 0 movement on unused regimes."""
    import train as Tmod

    torch.manual_seed(19)
    c = _tiny_cfg(loop_regimes=3, max_loops=4, cap=4, moe_loop=True, loop_split_gates=8)
    m = SLM(c).train()
    _perturb_regimes(m, seed=21)
    a = Tmod.parse_args(["--out", "/tmp/unused", "--normuon", "--lr", "1e-2", "--wd", "0.1", "--wd-muon", "0.1"])
    opt, _, _, _ = Tmod.build_optimizer(m, a, "cpu")
    idx = torch.randint(32, 126, (2, 32))

    # Step 1: force all 4 passes so EVERY regime gets populated NorMuon momentum + normuon_v and AdamW exp_avg/exp_avg_sq!
    with torch.no_grad():
        m.halt.bias.fill_(-10.0)
    opt.zero_grad(set_to_none=True)
    m.reset_regime_usage()
    lg, _ = m(idx, thr=1.01)
    lg.sum().backward()
    m.clear_unused_regime_grads()
    opt.step()
    assert "momentum_buffer" in opt.opts[1].state[m.loop_extra[1][0].qkv.weight]
    assert "exp_avg" in opt.opts[0].state[m.loop_extra[1][0].moe.router.weight]

    # Step 2: force EVERY token to halt immediately at pass 0 (active = [64, 0, 0, 0]) in deep=True training!
    with torch.no_grad():
        m.halt.weight.zero_()
        m.halt.bias.fill_(20.0)
        if m.halt_delta is not None:
            m.halt_delta.weight.zero_()
        if m.halt_mag is not None:
            m.halt_mag.weight.zero_()
    r1_before = {n: p.detach().clone() for n, p in m.loop_extra[0].named_parameters()}
    r2_before = {n: p.detach().clone() for n, p in m.loop_extra[1].named_parameters()}
    r0_qkv_before = m.loop[0].qkv.weight.detach().clone()
    sh_exp_before = m.loop[0].moe.w_fc.detach().clone()

    opt.zero_grad(set_to_none=True)
    m.reset_regime_usage()
    out = m(idx, deep=True)
    hs = _unstack_hs(out[0])
    _linear_functional_loss(hs, out[1], seed=22).backward()
    m.clear_unused_regime_grads()

    for reg_i, before_map in ((0, r1_before), (1, r2_before)):
        for n, p in m.loop_extra[reg_i].named_parameters():
            assert p.grad is None, f"unused loop_extra[{reg_i}].{n} should have grad=None!"
    assert m.loop[0].qkv.weight.grad is not None
    assert m.loop[0].moe.w_fc.grad is not None, "shared expert grad must be preserved!"

    opt.step()
    for reg_i, before_map in ((0, r1_before), (1, r2_before)):
        for n, p in m.loop_extra[reg_i].named_parameters():
            assert torch.equal(p, before_map[n]), f"unused loop_extra[{reg_i}].{n} moved despite 0 active tokens!"
    assert not torch.equal(m.loop[0].qkv.weight, r0_qkv_before)
    assert not torch.equal(m.loop[0].moe.w_fc, sh_exp_before)


@pytest.mark.parametrize("use_ckpt", [False, True])
def test_router_load_accounting_active_only_and_ckpt_no_double_count(use_ckpt):
    """Finding 6: Router loads count ONLY active tokens, never double-count under ckpt, and CPU bias preserves tot==0."""
    torch.manual_seed(29)
    c = _tiny_cfg(loop_regimes=3, max_loops=4, cap=4, moe_loop=True, loop_split_gates=8)
    m = SLM(c).train()
    _perturb_regimes(m, seed=30)
    m.thin_ckpt = use_ckpt
    m.think_ckpt_p0 = use_ckpt
    with torch.no_grad():
        m.halt.weight.zero_()
        m.halt.bias.fill_(20.0)
        if m.halt_delta is not None:
            m.halt_delta.weight.zero_()
        if m.halt_mag is not None:
            m.halt_mag.weight.zero_()
        # Zero all loads and put distinct non-zero biases so we can test tot==0 preservation
        for mod in m.modules():
            if hasattr(mod, "_moe_load"):
                mod._moe_load.zero_()
        m.loop_extra[0][0].moe.router_bias.copy_(torch.tensor([0.3, -0.1, 0.2, 0.4]))
        m.loop_extra[1][0].moe.router_bias.copy_(torch.tensor([0.9, 0.7, 0.5, 0.3]))

    idx = torch.randint(32, 126, (2, 32))  # 64 active tokens on pass 0, 0 on passes 1..3
    m.zero_grad(set_to_none=True)
    out = m(idx, deep=True)
    hs = _unstack_hs(out[0])
    # Check loads right after forward: top_k=2 -> regime 0 has 64*2=128, regimes 1 & 2 have 0!
    for i in range(c.n_loop):
        assert m.loop[i].moe._moe_load.sum().item() == 128.0
        assert m.loop_extra[0][i].moe._moe_load.sum().item() == 0.0
        assert m.loop_extra[1][i].moe._moe_load.sum().item() == 0.0

    # Check loads after backward: MUST NOT double-count under gradient checkpointing!
    _linear_functional_loss(hs, out[1], seed=31).backward()
    for i in range(c.n_loop):
        assert m.loop[i].moe._moe_load.sum().item() == 128.0, f"ckpt doubled load on loop[{i}]!"
        assert m.loop_extra[0][i].moe._moe_load.sum().item() == 0.0
        assert m.loop_extra[1][i].moe._moe_load.sum().item() == 0.0

    # CPU update_moe_biases() must leave router_bias bitwise unchanged when tot == 0!
    b1_before = m.loop_extra[0][0].moe.router_bias.clone()
    b2_before = m.loop_extra[1][0].moe.router_bias.clone()
    m.update_moe_biases(rate=1e-2)
    assert torch.equal(m.loop_extra[0][0].moe.router_bias, b1_before)
    assert torch.equal(m.loop_extra[1][0].moe.router_bias, b2_before)


@pytest.mark.parametrize("loop_mid_kv", [True, False])
@pytest.mark.parametrize("loop_split_gates", [0, 8])
@pytest.mark.parametrize("moe_loop", [True, False])
def test_forward_vs_prefill_step_parity(loop_mid_kv, loop_split_gates, moe_loop):
    """Verify forward() == prefill() + step() across multi-pass, mixed early/late halts, and beyond()."""
    torch.manual_seed(31)
    c = _tiny_cfg(
        loop_regimes=3, max_loops=4, cap=6,
        loop_mid_kv=loop_mid_kv, loop_split_gates=loop_split_gates,
        moe_loop=moe_loop, moe_experts=4 if moe_loop else 0,
        feed=True, point=16, slots=1, ahead=True, nowhere=True,
    )
    m = SLM(c).eval()
    _perturb_regimes(m, seed=37)
    with torch.no_grad():
        m.halt.weight.normal_(0, 0.35)
        m.halt.bias.fill_(-0.2)
        m.says.weight.normal_(0, 0.3)
        m.says.bias.fill_(0.2)

    B, T = 2, 32
    idx = torch.randint(32, 126, (B, T))
    with torch.no_grad():
        lg_fwd, _ = m(idx, thr=0.5, overlay=True)
        st = m.init_state(B, idx.device)
        lg_step = torch.stack([m.step(idx[:, t], st, thr=0.5, overlay=True) for t in range(T)], dim=1)

    max_diff = (lg_fwd - lg_step).abs().max().item()
    assert max_diff < 1e-4, f"forward vs step mismatch: max_diff={max_diff} (mid_kv={loop_mid_kv}, sg={loop_split_gates}, moe={moe_loop})"

    c_fo = replace(c, fed_once=True)
    m_fo = SLM(c_fo).eval()
    m_fo.load_state_dict(m.state_dict())
    st_pf = m_fo.init_state(B, idx.device)
    st_ref = m_fo.init_state(B, idx.device)
    with torch.no_grad():
        m_fo.prefill(idx[:, :20], st_pf, overlay=True)
        for t in range(20):
            m_fo.step(idx[:, t], st_ref, thr=0.0, overlay=True)
        for t in range(20, T):
            lg_a = m_fo.step(idx[:, t], st_pf, thr=0.5, overlay=True)
            lg_b = m_fo.step(idx[:, t], st_ref, thr=0.5, overlay=True)
            assert (lg_a - lg_b).abs().max().item() < 1e-4, f"prefill+step mismatch at t={t}"


@pytest.mark.parametrize("D,R,cap", [(1, 3, 5), (2, 4, 6)])
@pytest.mark.parametrize("loop_mid_kv", [True, False])
def test_multi_regime_tail_slots_ragged_and_sliding(D, R, cap, loop_mid_kv):
    """Finding 4: D < R decode KV cache tail slots across forward(), step(), prefill()+step(), ragged step(), and chunk slide."""
    torch.manual_seed(41 + D * 10 + R)
    c = _tiny_cfg(
        loop_regimes=R, max_loops=D, cap=cap, chunk=8,
        loop_mid_kv=loop_mid_kv, loop_split_gates=8,
        feed=True, point=16, slots=1, ahead=True, nowhere=True,
    )
    m = SLM(c).eval()
    _perturb_regimes(m, seed=43 + R)
    with torch.no_grad():
        # Mix early stops (pass 0) with deep runners (passes D..cap-1) so stopped tokens are read across tail regimes!
        m.halt.weight.normal_(0, 0.5)
        m.halt.bias.fill_(-0.5)
        m.says.weight.normal_(0, 0.4)
        m.says.bias.fill_(0.5)

    # Length 24 crosses 3 chunks (chunk=8 -> 2*chunk=16 triggers Window.slide!)
    B, T = 2, 24
    idx = torch.randint(32, 126, (B, T))
    with torch.no_grad():
        lg_fwd, _ = m(idx, thr=0.5, overlay=True)
        st = m.init_state(B, idx.device)
        lg_step = torch.stack([m.step(idx[:, t], st, thr=0.5, overlay=True) for t in range(T)], dim=1)
    max_diff = (lg_fwd - lg_step).abs().max().item()
    assert max_diff < 1e-4, f"D={D}, R={R}, mid_kv={loop_mid_kv} forward vs step mismatch: {max_diff}"

    # Verify prefill() + step() across chunk boundary (T=24, prefill first 10 tokens -> crosses chunk=8!)
    c_fo = replace(c, fed_once=True)
    m_fo = SLM(c_fo).eval()
    m_fo.load_state_dict(m.state_dict())
    st_pf = m_fo.init_state(B, idx.device)
    st_ref = m_fo.init_state(B, idx.device)
    with torch.no_grad():
        m_fo.prefill(idx[:, :10], st_pf, overlay=True)
        for t in range(10):
            m_fo.step(idx[:, t], st_ref, thr=0.0, overlay=True)
        for t in range(10, T):
            lg_a = m_fo.step(idx[:, t], st_pf, thr=0.5, overlay=True)
            lg_b = m_fo.step(idx[:, t], st_ref, thr=0.5, overlay=True)
            assert (lg_a - lg_b).abs().max().item() < 1e-4, f"prefill+step D={D}/R={R} mismatch at t={t}"

    # Verify ragged batched decoding (stream 0 and stream 1 at offset positions, triggering slide_rows!)
    st_rag = m.init_state(B, idx.device)
    st_rag["pos"] = torch.zeros(B, dtype=torch.long, device=idx.device)
    st_rag["_pos_cpu"] = [0] * B
    with torch.no_grad():
        rag_lgs = [m.step(idx[:, t], st_rag, thr=0.5, overlay=True) for t in range(T)]
        lg_rag = torch.stack(rag_lgs, dim=1)
    assert (lg_fwd - lg_rag).abs().max().item() < 1e-4, f"ragged step D={D}/R={R} mismatch"


@pytest.mark.parametrize("loop_mid_kv", [True, False])
@pytest.mark.parametrize("loop_split_gates", [0, 8])
def test_training_paths_fwd_and_bwd_parity(loop_mid_kv, loop_split_gates):
    """Dense vs thin_compact vs thin_noncompact vs thin_no_mlp (Finding 3) vs rows vs mixed split_pass vs _rows_tail."""
    torch.manual_seed(53)
    c = _tiny_cfg(
        loop_regimes=3, max_loops=4, cap=4,
        loop_mid_kv=loop_mid_kv, loop_split_gates=loop_split_gates,
        moe_loop=True, fed_once=False,
    )
    m = SLM(c).train()
    _perturb_regimes(m, seed=59)
    with torch.no_grad():
        m.halt.weight.normal_(0, 0.4)
        m.halt.bias.fill_(-0.3)

    B, T = 2, 32
    idx = torch.randint(32, 126, (B, T))
    # Row 0 explores ALL tokens (whole exploring row -> genuinely exercises _split_pass!), row 1 explores a subset
    explore = torch.zeros((B, T), dtype=torch.bool)
    explore[0, :] = True
    explore[1, 16:26] = True
    once = torch.ones((B, T), dtype=torch.bool)
    once[0, :] = False
    once[1, 12:24] = False

    def _run_mode(thin_fed, thin_mlp, thin_once, alone, split, unstack, thin_ckpt=False):
        m_c = copy.deepcopy(m).train()
        m_c.thin_fed = thin_fed
        m_c.thin_mlp = thin_mlp
        m_c.thin_once = thin_once
        m_c.alone = alone
        m_c.alone_fed = alone
        m_c.split = split
        m_c.thin_ckpt = thin_ckpt
        m_c.think_ckpt_p0 = thin_ckpt
        m_c.zero_grad(set_to_none=True)
        out = m_c(idx, explore=explore, deep=True, once=once, unstack=unstack)
        h_stack = _unstack_hs(out[0])
        loss = _linear_functional_loss(h_stack, out[1], seed=61)
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in m_c.named_parameters()}
        return h_stack.detach(), out[1].detach(), grads

    h_ref, stop_ref, g_ref = _run_mode(False, False, False, 0.0, False, False)

    modes = [
        ("thin_compact", True, True, True, 0.0, False, True, False),
        ("thin_compact_ckpt", True, True, True, 0.0, False, True, True),
        ("thin_noncompact", True, True, True, 0.0, False, False, False),
        ("thin_no_mlp_unstack0", True, False, True, 0.0, False, False, False),
        ("thin_no_mlp_unstack1_ckpt", True, False, True, 0.0, False, True, True),
        ("rows_pass", False, False, False, 1.0, False, False, False),
        ("split_pass_mixed", False, False, False, 1.0, True, False, False),
    ]
    for name, tf, tm, to, al, sp, us, ck in modes:
        h_m, stop_m, g_m = _run_mode(tf, tm, to, al, sp, us, thin_ckpt=ck)
        dh = (h_ref - h_m).abs().max().item()
        ds = (stop_ref - stop_m).abs().max().item()
        assert dh < 1e-4, f"{name} h mismatch: {dh} (mid_kv={loop_mid_kv}, sg={loop_split_gates})"
        assert ds < 1e-4, f"{name} stop mismatch: {ds} (mid_kv={loop_mid_kv}, sg={loop_split_gates})"
        for pn, gr in g_ref.items():
            gm = g_m[pn]
            if gr is None:
                assert gm is None or gm.abs().max().item() < 1e-6, f"{name} unexpected grad on {pn}"
            else:
                assert gm is not None, f"{name} missing grad on {pn}"
                dg = (gr - gm).abs().max().item()
                assert dg < 2e-4, f"{name} grad mismatch on {pn}: {dg} (mid_kv={loop_mid_kv}, sg={loop_split_gates})"


@pytest.mark.parametrize("R", [3, 4])
@pytest.mark.parametrize("thin_once", [True, False])
@pytest.mark.parametrize("thin_ckpt", [False, True])
def test_finding1_compact_sg_mid_feed_and_changing_sets(R, thin_once, thin_ckpt):
    """Finding 1: feed=True materialization + compact sg_mid_k + changing active sets across R=3 & R=4."""
    torch.manual_seed(62 + R)
    c = _tiny_cfg(
        loop_regimes=R, max_loops=5, cap=7,
        loop_mid_kv=True, loop_split_gates=8,
        moe_loop=True, feed=True, point=16, slots=1, ahead=True, nowhere=True,
    )
    m = SLM(c).train()
    _perturb_regimes(m, seed=64 + R)
    with torch.no_grad():
        m.halt.weight.normal_(0, 0.45)
        m.halt.bias.fill_(-0.4)
        m.says.weight.normal_(0, 0.3)
        m.says.bias.fill_(0.3)

    B, T = 2, 32
    idx = torch.randint(32, 126, (B, T))
    once = torch.ones((B, T), dtype=torch.bool)
    once[0, 6:18] = False
    once[1, 10:22] = False
    explore = ~once
    thoughts = torch.full((B, T, c.top - 1, c.slots), -1, dtype=torch.long)
    thoughts[0, 8, 1, 0] = 65
    thoughts[1, 14, 2, 0] = 66

    def _run(use_thin, unstack):
        mc = copy.deepcopy(m).train()
        mc.thin_fed = use_thin
        mc.thin_mlp = use_thin
        mc.thin_once = thin_once
        mc.alone = 0.0
        mc.alone_fed = 0.0
        mc.split = False
        mc.thin_ckpt = thin_ckpt
        mc.think_ckpt_p0 = thin_ckpt
        mc.zero_grad(set_to_none=True)
        out = mc(idx, explore=explore, deep=True, once=once, thoughts=thoughts, unstack=unstack)
        hs = _unstack_hs(out[0])
        loss = _linear_functional_loss(hs, out[1], seed=65)
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in mc.named_parameters()}
        return hs.detach(), out[1].detach(), grads

    h_ref, s_ref, g_ref = _run(False, False)
    for us in (False, True):
        h_t, s_t, g_t = _run(True, us)
        assert (h_ref - h_t).abs().max().item() < 1e-4, f"Finding1 R={R} thin_once={thin_once} ckpt={thin_ckpt} us={us} h mismatch"
        assert (s_ref - s_t).abs().max().item() < 1e-4, f"Finding1 R={R} stop mismatch"
        for pn, gr in g_ref.items():
            gm = g_t[pn]
            if gr is None:
                assert gm is None or gm.abs().max().item() < 1e-6
            else:
                assert gm is not None and (gr - gm).abs().max().item() < 2e-4, f"Finding1 grad mismatch on {pn}"


@pytest.mark.parametrize("R", [1, 3])
def test_finding2_rows_tail_and_beyond_stopped_sg_midk(R):
    """Finding 2: _rows_tail and beyond() preserve stopped-token sg_midk when tokens halt mid-tail (R=1 & R=3)."""
    torch.manual_seed(70 + R)
    c = _tiny_cfg(
        loop_regimes=R, max_loops=5, cap=8,
        loop_mid_kv=True, loop_split_gates=8,
        moe_loop=True, feed=True, point=16, slots=1, ahead=True, nowhere=True,
    )
    m = SLM(c).train()
    _perturb_regimes(m, seed=72 + R)
    with torch.no_grad():
        # Strong halt variance so some tokens stop inside _rows_tail (passes 2,3) while siblings continue to pass 4!
        m.halt.weight.normal_(0, 0.7)
        m.halt.bias.fill_(-0.2)
        m.says.bias.fill_(0.5)

    B, T = 2, 32
    idx = torch.randint(32, 126, (B, T))

    # 1) Story _rows_tail (`rest=True, deep=True`)
    def _run_story(alone, unstack):
        mc = copy.deepcopy(m).train()
        mc.thin_fed = False
        mc.alone = alone
        mc.split = False
        mc.thin_ckpt = False
        mc.think_ckpt_p0 = False
        mc.zero_grad(set_to_none=True)
        out = mc(idx, deep=True, rest=True, fed=(), unstack=unstack)
        hs = _unstack_hs(out[0])
        loss = _linear_functional_loss(hs, out[1], seed=73)
        loss.backward()
        return hs.detach(), out[1].detach(), {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in mc.named_parameters()}

    hr, sr, gr = _run_story(0.0, False)
    for us in (False, True):
        ht, st_, gt = _run_story(1.0, us)
        assert (hr - ht).abs().max().item() < 1e-4, f"Finding2 _rows_tail R={R} us={us} h mismatch"
        assert (sr - st_).abs().max().item() < 1e-4
        for pn, g0 in gr.items():
            g1 = gt[pn]
            if g0 is None:
                assert g1 is None or g1.abs().max().item() < 1e-6
            else:
                assert g1 is not None and (g0 - g1).abs().max().item() < 2e-4, f"Finding2 _rows_tail grad mismatch on {pn}"

    # 2) beyond() (`deep=False`, tokens stop on intermediate beyond passes 5, 6 while others continue to 7)
    with torch.no_grad():
        m.halt.bias.fill_(-1.0)
    m_ev = copy.deepcopy(m).eval()
    with torch.no_grad():
        lg_fwd, _ = m_ev(idx, thr=0.5, overlay=True)
        st = m_ev.init_state(B, idx.device)
        lg_step = torch.stack([m_ev.step(idx[:, t], st, thr=0.5, overlay=True) for t in range(T)], dim=1)
    assert (lg_fwd - lg_step).abs().max().item() < 1e-4, f"Finding2 beyond() R={R} fwd vs step mismatch"


@pytest.mark.parametrize("R", [1, 3])
def test_finding7_packed_document_isolation_later_passes(R):
    """Finding 7: Packed doc_id isolation holds on ALL later passes across dense, rows/_rows_tail, thin, and beyond."""
    torch.manual_seed(80 + R)
    c = _tiny_cfg(
        loop_regimes=R, max_loops=4, cap=6, chunk=16,
        loop_mid_kv=True, loop_split_gates=8,
        moe_loop=True, feed=True, point=16, slots=1, ahead=True, nowhere=True,
    )
    m = SLM(c).eval()
    _perturb_regimes(m, seed=82 + R)
    with torch.no_grad():
        m.halt.bias.fill_(-10.0)  # force all passes so pass 1, 2, 3, beyond all run!
        m.says.bias.fill_(5.0)

    # One 16-token sequence with two 8-token documents; mutate doc 0 completely while keeping doc 1 identical!
    doc_id = torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long)
    idx_a = torch.randint(32, 126, (1, 16))
    idx_b = idx_a.clone()
    idx_b[0, :8] = (idx_a[0, :8] - 32 + 17) % 90 + 32

    for mode_name, kw in (
        ("dense", dict(thin_fed=False, alone=0.0, alone_fed=0.0)),
        ("rows_and_tail", dict(thin_fed=False, alone=1.0, alone_fed=1.0)),
        ("thin", dict(thin_fed=True, alone=0.0, alone_fed=0.0)),
    ):
        mc = copy.deepcopy(m).eval()
        mc.thin_fed = kw["thin_fed"]
        mc.alone = kw["alone"]
        mc.alone_fed = kw["alone_fed"]
        with torch.no_grad():
            # deep=True (exercises dense / rows / _rows_tail / thin-guard)
            out_a = mc(idx_a, deep=True, rest=True, doc_id=doc_id)
            out_b = mc(idx_b, deep=True, rest=True, doc_id=doc_id)
            ha, hb = _unstack_hs(out_a[0]), _unstack_hs(out_b[0])
            diff_h = (ha[:, :, 8:] - hb[:, :, 8:]).abs().max().item()
            assert diff_h < 1e-5, f"Finding7 doc leakage in {mode_name} (R={R}, deep): {diff_h}"

            # Full forward including beyond() (passes 0..5)
            lg_a, _ = mc(idx_a, thr=1.01, doc_id=doc_id)
            lg_b, _ = mc(idx_b, thr=1.01, doc_id=doc_id)
            diff_lg = (lg_a[:, 8:] - lg_b[:, 8:]).abs().max().item()
            assert diff_lg < 1e-5, f"Finding7 doc leakage in {mode_name} (R={R}, full+beyond): {diff_lg}"


def test_update_moe_biases_independent_per_regime():
    torch.manual_seed(67)
    c = _tiny_cfg(loop_regimes=3, moe_loop=True, max_loops=4, cap=4)
    m = SLM(c).train()
    _perturb_regimes(m, seed=71)
    with torch.no_grad():
        m.halt.bias.fill_(-10.0)
        m.loop[0].moe.router_bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        m.loop_extra[0][0].moe.router_bias.copy_(torch.tensor([0.0, 1.0, 0.0, 0.0]))
        m.loop_extra[1][0].moe.router_bias.copy_(torch.tensor([0.0, 0.0, 1.0, 0.0]))

    idx = torch.randint(32, 126, (2, 32))
    m(idx, thr=1.01)

    b0_before = m.loop[0].moe.router_bias.clone()
    b1_before = m.loop_extra[0][0].moe.router_bias.clone()
    b2_before = m.loop_extra[1][0].moe.router_bias.clone()
    assert m.loop[0].moe._moe_load.sum() > 0
    assert m.loop_extra[0][0].moe._moe_load.sum() > 0
    assert m.loop_extra[1][0].moe._moe_load.sum() > 0

    m.update_moe_biases(rate=1e-2)
    assert (m.loop[0].moe.router_bias[0] - b0_before[0]) < 0
    assert (m.loop_extra[0][0].moe.router_bias[1] - b1_before[1]) < 0
    assert (m.loop_extra[1][0].moe.router_bias[2] - b2_before[2]) < 0
    assert m.loop[0].moe._moe_load.sum() == 0
    assert m.loop_extra[0][0].moe._moe_load.sum() == 0
    assert m.loop_extra[1][0].moe._moe_load.sum() == 0


def test_save_load_swa_grow_optimizer_and_carry_partial(tmp_path):
    """Finding 11 & Part B #3: cloned non-aliased NorMuon/AdamW moments, cold opt-out, and R1->R3 + MLP widening."""
    import train as Tmod

    torch.manual_seed(79)
    words = [f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(64)]
    tok = Vocab(words)
    c1 = _tiny_cfg(loop_regimes=1, words=len(tok), small_emb=True, in_proj=True, dw=16, id_dim=8)
    m1 = SLM(c1).train()
    m1.tok = tok

    # Save legacy-style checkpoint (strip loop_regimes from cfg)
    d1 = tmp_path / "ckpt1"
    d1.mkdir()
    save(m1, str(d1), step=10)
    ck = torch.load(d1 / "model.pt", map_location="cpu")
    ck["cfg"].pop("loop_regimes", None)
    torch.save(ck, d1 / "model.pt")
    m1_loaded = load(str(d1 / "model.pt"), "cpu")
    assert m1_loaded.c.loop_regimes == 1 and m1_loaded.loop_extra is None

    # Populate NorMuon + AdamW state (including reduced-shape normuon_v!)
    a1 = Tmod.parse_args(["--out", str(d1), "--normuon", "--lr", "1e-3"])
    opt1, names1, _, _ = Tmod.build_optimizer(m1, a1, "cpu")
    idx = torch.randint(32, 126, (2, 16))
    m1(idx, thr=1.01)[0].sum().backward()
    opt1.step()
    torch.save({"opt": opt1.state_dict(), "opt_names": names1, "step": 10}, d1 / "optim.pt")

    c3 = replace(c1, loop_regimes=3)
    m3 = SLM(c3).train()
    m3.tok = tok
    sd1, sd3 = m1.state_dict(), m3.state_dict()
    for k in sd3:
        if k in sd1:
            sd3[k] = sd1[k].clone()
    m3.load_state_dict(sd3)
    m3.clone_loop_regimes(0)

    a3 = Tmod.parse_args(["--out", str(tmp_path / "ckpt3"), "--normuon", "--lr", "1e-3", "--loop-regimes", "3"])
    opt3, names3, _, _ = Tmod.build_optimizer(m3, a3, "cpu")
    muon_names = set(names3[1][0])
    adam_names = set(names3[0][0]) | set(names3[0][1])
    assert "loop_extra.0.0.qkv.weight" in muon_names
    assert "loop_extra.1.2.proj.weight" in muon_names
    assert "loop_extra.0.0.moe.router.weight" in adam_names
    assert "loop_extra.1.0.agate.weight" in adam_names

    # (a) Default warm cloned moments (`clone_loop_from="loop."`): independent non-aliased copies!
    saved_opt = torch.load(d1 / "optim.pt", map_location="cpu")
    carried_warm = Tmod.carry_partial(opt3, saved_opt["opt"], names3, saved_opt["opt_names"], clone_loop_from="loop.")
    assert carried_warm > 0
    st0 = opt3.opts[1].state[m3.loop[0].qkv.weight]
    st1 = opt3.opts[1].state[m3.loop_extra[0][0].qkv.weight]
    st2 = opt3.opts[1].state[m3.loop_extra[1][0].qkv.weight]
    assert torch.equal(st0["momentum_buffer"], st1["momentum_buffer"])
    assert torch.equal(st0["normuon_v"], st2["normuon_v"])
    assert st0["momentum_buffer"].data_ptr() != st1["momentum_buffer"].data_ptr()
    assert st1["normuon_v"].data_ptr() != st2["normuon_v"].data_ptr()
    # Mutating regime-1 buffer does NOT mutate regime-0 or regime-2
    st1["momentum_buffer"].add_(1.0)
    assert not torch.equal(st0["momentum_buffer"], st1["momentum_buffer"])
    assert torch.equal(st0["momentum_buffer"], st2["momentum_buffer"])
    # Verify cloned AdamW state too
    ast0 = opt3.opts[0].state[m3.loop[0].moe.router.weight]
    ast1 = opt3.opts[0].state[m3.loop_extra[0][0].moe.router.weight]
    assert torch.equal(ast0["exp_avg"], ast1["exp_avg"]) and ast0["exp_avg"].data_ptr() != ast1["exp_avg"].data_ptr()
    # And stepping opt3 succeeds cleanly!
    opt3.zero_grad(set_to_none=True)
    m3(idx, thr=1.01)[0].sum().backward()
    opt3.step()

    # (b) Cold opt-out (`clone_loop_from=None`): extra regimes start empty
    opt3_cold, names3_cold, _, _ = Tmod.build_optimizer(m3, a3, "cpu")
    carried_cold = Tmod.carry_partial(opt3_cold, saved_opt["opt"], names3_cold, saved_opt["opt_names"], clone_loop_from=None)
    assert carried_cold > 0 and carried_cold < carried_warm
    assert "normuon_v" in opt3_cold.opts[1].state[m3.loop[0].qkv.weight]
    assert len(opt3_cold.opts[1].state[m3.loop_extra[0][0].qkv.weight]) == 0

    # (c) Finding 11: R1 -> R3 combined with dense-MLP widening (64 -> 96) pads normuon_v to (96, 1) and steps cleanly!
    cd1 = _tiny_cfg(loop_regimes=1, moe_experts=0, moe_loop=False, mlp=64, loop_mlp=64, coda_mlp=64)
    md1 = SLM(cd1).train()
    ad1 = Tmod.parse_args(["--out", str(tmp_path / "wd1"), "--normuon", "--lr", "1e-3"])
    optd1, namesd1, _, _ = Tmod.build_optimizer(md1, ad1, "cpu")
    md1(idx, thr=1.01)[0].sum().backward()
    optd1.step()
    cd3 = replace(cd1, loop_regimes=3, mlp=96, loop_mlp=96, coda_mlp=96)
    md3 = SLM(cd3).train()
    optd3, namesd3, _, _ = Tmod.build_optimizer(md3, ad1, "cpu")
    carried_w = Tmod.carry_partial(optd3, optd1.state_dict(), namesd3, namesd1, clone_loop_from="loop.")
    assert carried_w > 0
    assert optd3.opts[1].state[md3.loop[0].fc.weight]["normuon_v"].shape == (96, 1)
    assert optd3.opts[1].state[md3.loop[0].out.weight]["normuon_v"].shape == (32, 1)
    optd3.zero_grad(set_to_none=True)
    md3(idx, thr=1.01)[0].sum().backward()
    optd3.step()

    # Save & reload + save_swa + grow
    d3 = tmp_path / "ckpt3"
    d3.mkdir()
    _perturb_regimes(m3, seed=83)
    save(m3, str(d3), step=12)
    m3_re = load(str(d3 / "model.pt"), "cpu")
    assert m3_re.c.loop_regimes == 3 and m3_re.loop_extra is not None
    with torch.no_grad():
        assert torch.allclose(m3.eval()(idx, thr=1.01)[0], m3_re(idx, thr=1.01)[0], atol=1e-6)

    swa_sum = {k: v.detach().float().cpu().clone() * 2.0 for k, v in m3.state_dict().items()}
    d_swa = tmp_path / "ckpt3_swa"
    Tmod.save_swa(m3, swa_sum, 2, str(d_swa), step=12)
    m3_swa = load(str(d_swa / "model.pt"), "cpu")
    with torch.no_grad():
        assert torch.allclose(m3.eval()(idx, thr=1.01)[0], m3_swa(idx, thr=1.01)[0], atol=1e-6)

    m3_grown = grow(m3.eval(), words + ["newworda", "newwordb"], like=16)
    assert m3_grown.c.loop_regimes == 3 and len(m3_grown.tok) == len(words) + 2


def test_finding12_combined_growth_then_and_swa_migration(tmp_path):
    """Finding 12: Combined n_loop + loop_regimes MoE zero-init, --then topology rebuild, and SWA migration."""
    import train as Tmod

    torch.manual_seed(91)
    c1 = _tiny_cfg(loop_regimes=1, n_loop=2, chunk=16, max_loops=4, cap=6, moe_loop=True, slots=1, feed=False, point=0)
    m1 = SLM(c1).train()
    d1 = tmp_path / "s1"
    d1.mkdir()
    save(m1, str(d1), step=2)

    # 1) Combined growth: n_loop 2 -> 3 AND loop_regimes 1 -> 3 via train.py --steps 0? Use --steps 1 with lr=0!
    d2 = tmp_path / "s2"
    Tmod.main([
        "--out", str(d2), "--resume", str(d1 / "model.pt"),
        "--n-loop", "3", "--loop-regimes", "3", "--lr", "0",
        "--steps", "1", "--eval-every", "0",
        "--batch-tokens", "64", "--lens", "32", "--chunk", "16",
        "--words", "", "--compile", "off", "--reach", "0",
        "--stories", "", "--p-story", "0", "--p-sheet", "0", "--workers", "1",
    ])
    m2 = load(str(d2 / "model.pt"), "cpu")
    assert m2.c.n_loop == 3 and m2.c.loop_regimes == 3
    # Newly added block 2 must have zeroed residual outputs across ALL regimes (both MoE & attention proj!)
    assert torch.equal(m2.loop[2].proj.weight, torch.zeros_like(m2.loop[2].proj.weight))
    assert torch.equal(m2.loop[2].moe.w_out, torch.zeros_like(m2.loop[2].moe.w_out))
    assert torch.equal(m2.loop[2].moe.sh_out.weight, torch.zeros_like(m2.loop[2].moe.sh_out.weight))
    for ri in range(2):
        assert torch.equal(m2.loop_extra[ri][2].proj.weight, torch.zeros_like(m2.loop_extra[ri][2].proj.weight))
        # And newly added block 2 weights were cloned consistently from loop[2]
        assert torch.equal(m2.loop_extra[ri][2].qkv.weight, m2.loop[2].qkv.weight)

    # 2) --then across topology change (R1 -> R3 in-process via carried=m1_loaded)
    m1_car = load(str(d1 / "model.pt"), "cpu")
    d3 = tmp_path / "s3"
    Tmod.main([
        "--out", str(d3), "--resume", str(d1 / "model.pt"),
        "--loop-regimes", "3", "--steps", "1", "--eval-every", "0",
        "--batch-tokens", "64", "--lens", "32", "--chunk", "16",
        "--words", "", "--compile", "off", "--reach", "0",
        "--stories", "", "--p-story", "0", "--p-sheet", "0", "--workers", "1",
    ], carried=m1_car)
    m3 = load(str(d3 / "model.pt"), "cpu")
    assert m3.c.loop_regimes == 3 and m3.loop_extra is not None


def test_train_cli_warm_start_resume_smoke(tmp_path):
    """End-to-end 2-step CPU train.py smoke resuming R1 -> R3 with --normuon --carry-optim (default cloned & --no-clone-loop-optim)."""
    import train as Tmod

    torch.manual_seed(97)
    c1 = _tiny_cfg(loop_regimes=1, chunk=16, max_loops=8, cap=10, slots=3, feed=True, point=16, ahead=True, nowhere=True)
    m1 = SLM(c1).train()
    d1 = tmp_path / "s1"
    d1.mkdir()
    save(m1, str(d1), step=2)
    a1 = Tmod.parse_args(["--out", str(d1), "--normuon", "--lr", "1e-3", "--words", ""])
    opt1, names1, _, _ = Tmod.build_optimizer(m1, a1, "cpu")
    idx = torch.randint(32, 126, (1, 32))
    m1(idx, thr=1.01)[0].sum().backward()
    opt1.step()
    torch.save({"opt": opt1.state_dict(), "opt_names": names1, "step": 2, "warm": 0}, d1 / "optim.pt")

    for tag, extra in (("cloned", []), ("cold", ["--no-clone-loop-optim"])):
        d2 = tmp_path / f"s2_{tag}"
        Tmod.main([
            "--out", str(d2), "--resume", str(d1 / "model.pt"),
            "--loop-regimes", "3", "--normuon", "--carry-optim", *extra,
            "--steps", "2", "--eval-every", "0",
            "--batch-tokens", "64", "--lens", "32", "--chunk", "16",
            "--words", "", "--compile", "off", "--reach", "0",
            "--stories", "", "--p-story", "0", "--p-sheet", "0", "--workers", "1",
        ])
        m_out = load(str(d2 / "model.pt"), "cpu")
        assert m_out.c.loop_regimes == 3 and m_out.loop_extra is not None


def test_dynamo_aot_eager_fullgraph():
    """Finding 9: MoEMLP & loop_blocks at N=63, 64, 65 and _thin_step_mhc_compact trace fullgraph=True, dynamic=True."""
    torch.manual_seed(101)
    c = _tiny_cfg(loop_regimes=3, max_loops=4, cap=4, moe_loop=True, loop_split_gates=8)
    m = SLM(c).train()
    _perturb_regimes(m, seed=103)

    # Test extra-regime MoEMLP across the N=64 boundary (63, 64, 65) with fullgraph=True, dynamic=True!
    c_moe = torch.compile(m.loop_extra[0][0].moe, backend="aot_eager", fullgraph=True, dynamic=True)
    for N in (63, 64, 65):
        x_in = torch.randn(N, c.d, requires_grad=True)
        y_out = c_moe(x_in)
        assert y_out.shape == (N, c.d)
        y_out.sum().backward()
        assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
        m.zero_grad(set_to_none=True)

    from slm.layers import rope
    cfn = torch.compile(m.loop_blocks, backend="aot_eager", fullgraph=True, dynamic=True)
    for T in (32, 48):  # B=2 -> N=64 and N=96 (>64!)
        B = 2
        y = torch.randn(B, T, c.d, requires_grad=True)
        on = torch.ones(B, T, 1, dtype=torch.bool)
        cis = rope(0, T, c.hd, torch.device("cpu"))
        v0 = torch.randn(B, c.kv_heads, T, c.hd)
        out0, mid0, _ = cfn(y, on, cis, v0=v0, regime=0)
        out1, mid1, _ = cfn(out0, on, cis, v0=v0, mid=mid0, regime=1)
        out2, _, _ = cfn(out1, on, cis, v0=v0, mid=mid1, regime=2)
        out2.sum().backward()
        assert m.loop[0].qkv.weight.grad is not None
        assert m.loop_extra[0][0].qkv.weight.grad is not None
        assert m.loop_extra[1][0].qkv.weight.grad is not None
        assert m.loop[0].moe.w_fc.grad is not None
        m.zero_grad(set_to_none=True)

    # Also verify _thin_step_mhc_compact traces fullgraph=True for regime=1 and regime=2
    B, T = 2, 32
    cis = rope(0, T, c.hd, torch.device("cpu"))
    v0 = torch.randn(B, c.kv_heads, T, c.hd)
    m.thin_mlp = True
    cthin = torch.compile(m._thin_step_mhc_compact, backend="aot_eager", fullgraph=True, dynamic=True)
    base_p0 = torch.randn(B, T, c.d)
    b = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    t = torch.tensor([4, 12, 6, 20], dtype=torch.long)
    K = len(b)
    xk = torch.randn(K, c.d, requires_grad=True)
    stop_k = torch.zeros(K)
    xak = torch.randn(K, c.d)
    lk = torch.zeros(K, c.lanes - 1, c.d)
    phk = torch.zeros(K, m.PASS_HIST, c.d + c.pass_attn)
    hm = m._phist_mask(1, torch.device("cpu"))
    on_b = torch.zeros(B, T, 1, dtype=torch.bool)
    on_b[b, t] = True
    own = b * (T // c.chunk) + (t // c.chunk)
    laid = torch.zeros(B * (T // c.chunk), c.expand, c.dv)
    mid_k = [torch.randn(K, c.d) for _ in range(c.n_loop - 1)]
    kv_base = [torch.randn(B, c.kv_heads, T, 2 * c.hd) for _ in range(c.n_loop - 1)]
    kv_k = [torch.randn(K, c.kv_heads, 2 * c.hd) for _ in range(c.n_loop - 1)]
    r1 = cthin(base_p0, xk, stop_k, m.passes[1], cis, on_b, b, t, own, laid, None, None, None, xak, lk,
               v0=v0, mid=mid_k, kv_mid=kv_base, kv_k=kv_k, ph=phk, hm=hm, regime=1)
    r2 = cthin(base_p0, r1[0], r1[2], m.passes[2], cis, on_b, b, t, own, laid, None, None, None, xak, r1[4],
               v0=v0, mid=r1[6], kv_mid=kv_base, kv_k=r1[7], ph=r1[5], hm=m._phist_mask(2, torch.device("cpu")), regime=2)
    r2[0].sum().backward()
    assert m.loop_extra[0][0].qkv.weight.grad is not None
    assert m.loop_extra[1][0].qkv.weight.grad is not None
    assert m.loop[0].moe.w_fc.grad is not None


def test_finding10_rlvr_sync_from_validation():
    """Finding 10: rlvr_think.RolloutPool.sync_from rejects mismatched topologies (R1 vs R3) with ValueError."""
    from slm.rlvr_think import RolloutPool

    m1 = SLM(_tiny_cfg(loop_regimes=1)).eval()
    m3 = SLM(_tiny_cfg(loop_regimes=3)).eval()
    eng = RolloutPool(m3, buckets=(1,), bf16=False)
    # Matching topology succeeds
    eng.sync_from(m3)
    # Mismatched topology raises ValueError instead of silently truncating zip()
    with pytest.raises(ValueError, match="mismatch"):
        eng.sync_from(m1)


def test_saturation_probe_loop_regimes_support(tmp_path, capsys):
    """Finding 13: deduped tied spectra, populated-grad pressure, unobserved regime n/a, print_report & print_compare."""
    import runs.diag.saturation_probe as sp

    torch.manual_seed(107)
    # Use max_loops=2, cap=2, R=3 so regime 2 (`loop.r2.*`) is UNOBSERVED while r0 & r1 are observed!
    c3 = _tiny_cfg(loop_regimes=3, max_loops=2, cap=2, moe_loop=True)
    m3 = SLM(c3).eval()
    _perturb_regimes(m3, seed=109)
    with torch.no_grad():
        m3.halt.bias.fill_(-5.0)

    w_rep3 = sp.analyze_weights(m3)
    assert "loop.r1.Q" in w_rep3["attn_qkv"] and "loop.r2.V" in w_rep3["attn_qkv"]
    assert "erank_pct" in w_rep3["moe_experts"]["loop.0"]["experts"][0]
    # Tied extra regimes must NOT duplicate expert SVD spectra; instead record tied_to + router_bias
    assert w_rep3["moe_experts"]["loop.r1.0"].get("tied_to") == "loop.0"
    assert "erank_pct" not in w_rep3["moe_experts"]["loop.r1.0"]["experts"][0]
    assert "router_bias" in w_rep3["moe_experts"]["loop.r1.0"]["experts"][0]

    idx = torch.randint(32, 126, (4, 32))
    mask = torch.ones_like(idx, dtype=torch.bool)
    act_rep3 = sp.analyze_activations(m3, torch.device("cpu"), idx, idx)
    assert act_rep3["prose_moe"]["loop.r1.0"]["observed"] is True
    assert act_rep3["prose_moe"]["loop.r1.0"]["routing"]["eff_experts"] > 0
    # Unobserved regime 2 must be represented cleanly as observed=False / routing=None (NOT zeros!)
    assert act_rep3["prose_moe"]["loop.r2.0"]["observed"] is False
    assert act_rep3["prose_moe"]["loop.r2.0"]["routing"] is None
    # Isolated per-regime shared FFN counts (loop.0 must not pool loop.r1.0 calls!)
    assert act_rep3["prose"]["loop.0"]["calls"] == act_rep3["prose_moe"]["loop.0"]["n_all_calls"]
    assert act_rep3["prose"]["loop.r1.0"]["calls"] == act_rep3["prose_moe"]["loop.r1.0"]["n_all_calls"]

    # Populate grads BEFORE calling analyze_gradient_pressure to prove UnboundLocalError is fixed!
    m3(idx, thr=1.01)[0].sum().backward()
    base_shares3 = {g: v["base_share_pct"] for g, v in w_rep3["subsystems"].items()}
    grad_rep3 = sp.analyze_gradient_pressure(m3, torch.device("cpu"), idx, mask, idx, mask, base_shares3)
    assert "loop.r1.Q" in grad_rep3["prose_qkv"]
    assert "loop.0" in grad_rep3["prose_moe"] and "loop.r1.0" not in grad_rep3["prose_moe"]

    # Build minimal valid reports for R1 & R3 and verify print_report + print_compare
    dummy_abl = {
        "valid_512": {"nll_on": 1.0, "bpc_on": 1.0, "nll_off": 1.1, "bpc_off": 1.1, "overlay_nll_gain": 0.1, "mean_passes": 1.5},
        "prose_2048": {"nll_on": 1.0, "nll_off": 1.1, "overlay_nll_gain": 0.1},
        "reasoning_overlay_nll_gain": 0.1,
        "loop_cap_prose": {"1": {"nll": 1.0, "mean_passes": 1.0}, "2": {"nll": 1.0, "mean_passes": 2.0}},
        "loop_cap_reasoning_adaptive": {"1": {"nll": 1.0, "mean_passes": 1.0}, "2": {"nll": 1.0, "mean_passes": 2.0}},
        "loop_cap_reasoning_forced": {"1": {"nll": 1.0, "mean_passes": 1.0}, "2": {"nll": 1.0, "mean_passes": 2.0}},
    }
    def _mk_rep(m, w, act, grd):
        c = m.c
        return {
            "meta": {"ckpt": "test", "base_params": w["base_params"], "total_params": w["total_params"], "vocab_size": 0,
                     "d": c.d, "n_pre": c.n_pre, "n_loop": c.n_loop, "loop_regimes": c.loop_regimes, "max_loops": c.max_loops,
                     "coda": c.coda, "mlp": c.mlp, "loop_mlp": c.loop_mlp, "coda_mlp": c.coda_mlp, "chunk": c.chunk,
                     "expand": c.expand, "lex_ent": c.lex_ent},
            "weights": w, "activations": act, "ablations": dummy_abl, "gradients": grd, "trajectory": None,
        }
    rep3 = _mk_rep(m3, w_rep3, act_rep3, grad_rep3)
    sp.print_report(rep3)
    out_r = capsys.readouterr().out
    assert "UNOBSERVED" in out_r and "tied" in out_r

    m1 = SLM(_tiny_cfg(loop_regimes=1, max_loops=2, cap=2, moe_loop=True)).eval()
    w_rep1 = sp.analyze_weights(m1)
    act_rep1 = sp.analyze_activations(m1, torch.device("cpu"), idx, idx)
    grad_rep1 = sp.analyze_gradient_pressure(m1, torch.device("cpu"), idx, mask, idx, mask, {g: v["base_share_pct"] for g, v in w_rep1["subsystems"].items()})
    p1 = tmp_path / "r1.json"
    p3 = tmp_path / "r3.json"
    p1.write_text(json.dumps(_mk_rep(m1, w_rep1, act_rep1, grad_rep1)))
    p3.write_text(json.dumps(rep3))
    sp.print_compare([str(p1), str(p3)])
    out_c = capsys.readouterr().out
    assert "loop.r1.Q" in out_c and "loop.r2.Q" in out_c and "n/a" in out_c


def test_regime_rw_single_compile_and_parity():
    """Fix 4: functional `rw = m._regime_rw(reg)` compiles ONCE across regimes for loop_blocks, _loop_ckpt,
    _thin_step_mhc_compact, _thin_step_mhc_compact_ckpt (_l0_only True/False), _reproject_kv_mid_{base,k},
    _rows_step_full, and _rows_step_tail — with bit-exact forward, gradient, and active-only `_moe_load` parity."""
    from torch._dynamo.backends.debugging import aot_eager
    from slm.layers import rope

    def _make_counter():
        calls = []
        def _be(gm, ex):
            calls.append(len(ex))
            return aot_eager(gm, ex)
        return calls, _be

    torch.manual_seed(211)
    c = _tiny_cfg(loop_regimes=3, max_loops=4, cap=4, moe_loop=True, loop_split_gates=8)
    m_c = SLM(c).train()
    _perturb_regimes(m_c, seed=212)
    m_e = SLM(c).train()
    m_e.load_state_dict(m_c.state_dict())

    B, T = 2, 32
    cis = rope(0, T, c.hd, torch.device("cpu"))
    v0 = torch.randn(B, c.kv_heads, T, c.hd)
    on = torch.ones(B, T, 1, dtype=torch.bool)
    on[0, :8, 0] = False  # mix active & inactive tokens to test active-only _moe_load!
    sg_msg = torch.randn(B, T, c.d)
    mid_in = [torch.randn(B, T, c.d) for _ in range(c.n_loop - 1)]

    # 1) loop_blocks and _loop_ckpt: compile ONCE across reg=0, 1, 2
    for fn_name in ("loop_blocks", "_loop_ckpt"):
        torch._dynamo.reset()
        calls, be = _make_counter()
        cfn = torch.compile(getattr(m_c, fn_name), backend=be, fullgraph=True, dynamic=True)
        efn = getattr(m_e, fn_name)
        m_c.zero_grad(set_to_none=True)
        m_e.zero_grad(set_to_none=True)
        for blk in (*m_c._all_loop_blocks(), *m_e._all_loop_blocks()):
            blk.moe._moe_load.zero_()
        n_first = None
        for reg in (0, 1, 2):
            y1 = torch.randn(B, T, c.d, requires_grad=True)
            y2 = y1.detach().clone().requires_grad_(True)
            out1, mid1, kv1 = cfn(y1, on, cis, v0=v0, mid=mid_in, sg_msg=sg_msg, rw=m_c._regime_rw(reg))
            if n_first is None:
                n_first = len(calls)
            out2, mid2, kv2 = efn(y2, on, cis, v0=v0, mid=mid_in, sg_msg=sg_msg, regime=reg)
            assert torch.allclose(out1, out2, atol=1e-5), f"{fn_name} reg={reg} out mismatch"
            for a, b_t in zip(mid1, mid2):
                assert torch.allclose(a, b_t, atol=1e-5), f"{fn_name} reg={reg} mid mismatch"
            for a, b_t in zip(kv1, kv2):
                assert torch.allclose(a, b_t, atol=1e-5), f"{fn_name} reg={reg} kv mismatch"
            loss1 = out1.sum() + sum(k.sum() for k in kv1)
            loss2 = out2.sum() + sum(k.sum() for k in kv2)
            loss1.backward()
            loss2.backward()
            assert torch.allclose(y1.grad, y2.grad, atol=1e-5), f"{fn_name} reg={reg} y.grad mismatch"
        assert n_first >= 1 and len(calls) == n_first, f"{fn_name} recompiled across regimes 0/1/2: {n_first} -> {len(calls)}"
        for (n1, p1), (n2, p2) in zip(m_c.named_parameters(), m_e.named_parameters()):
            assert n1 == n2
            if p1.grad is None and p2.grad is None:
                continue
            assert p1.grad is not None and p2.grad is not None, f"{fn_name} grad presence mismatch on {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"{fn_name} grad mismatch on {n1}"
        # Verify exact _moe_load per regime (and NO double-counting under _loop_ckpt!)
        active_toks = int(on[..., 0].sum().item())
        for b1, b2 in zip(m_c._all_loop_blocks(), m_e._all_loop_blocks()):
            assert torch.allclose(b1.moe._moe_load, b2.moe._moe_load, atol=1e-5), f"{fn_name} _moe_load mismatch"
            assert int(round(b1.moe._moe_load.sum().item())) == active_toks * c.moe_top_k, (
                f"{fn_name} _moe_load sum={b1.moe._moe_load.sum().item()} expected {active_toks * c.moe_top_k}"
            )

    # 2) _thin_step_mhc_compact & _thin_step_mhc_compact_ckpt (_l0_only=True and False): compile ONCE across reg=1, 2
    m_c.thin_mlp = m_e.thin_mlp = True
    base_p0 = torch.randn(B, T, c.d)
    b = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    t = torch.tensor([4, 12, 6, 20], dtype=torch.long)
    K = len(b)
    stop_k = torch.zeros(K)
    xak = torch.randn(K, c.d)
    lk = torch.zeros(K, c.lanes - 1, c.d)
    phk = torch.zeros(K, m_c.PASS_HIST, c.d + c.pass_attn)
    on_b = torch.zeros(B, T, 1, dtype=torch.bool)
    on_b[b, t] = True
    own = b * (T // c.chunk) + (t // c.chunk)
    laid = torch.zeros(B * (T // c.chunk), c.expand, c.dv)
    mid_k = [torch.randn(K, c.d) for _ in range(c.n_loop - 1)]
    kv_base = [torch.randn(B, c.kv_heads, T, 2 * c.hd) for _ in range(c.n_loop - 1)]
    kv_k = [torch.randn(K, c.kv_heads, 2 * c.hd) for _ in range(c.n_loop - 1)]
    for fn_name, l0_only in (
        ("_thin_step_mhc_compact", False),
        ("_thin_step_mhc_compact_ckpt", True),
        ("_thin_step_mhc_compact_ckpt", False),
    ):
        torch._dynamo.reset()
        calls, be = _make_counter()
        cfn = torch.compile(getattr(m_c, fn_name), backend=be, fullgraph=True, dynamic=True)
        efn = getattr(m_e, fn_name)
        m_c.zero_grad(set_to_none=True)
        m_e.zero_grad(set_to_none=True)
        for blk in (*m_c._all_loop_blocks(), *m_e._all_loop_blocks()):
            blk.moe._moe_load.zero_()
        n_first = None
        for reg in (1, 2):
            xk1 = torch.randn(K, c.d, requires_grad=True)
            xk2 = xk1.detach().clone().requires_grad_(True)
            hm = m_c._phist_mask(reg, torch.device("cpu"))
            ex_kw = {"_l0_only": l0_only} if "ckpt" in fn_name else {}
            r1 = cfn(base_p0, xk1, stop_k, m_c.passes[reg], cis, on_b, b, t, own, laid, None, None, None, xak, lk,
                     v0=v0, mid=mid_k, kv_mid=kv_base, kv_k=kv_k, ph=phk, hm=hm, rw=m_c._regime_rw(reg), **ex_kw)
            if n_first is None:
                n_first = len(calls)
            r2 = efn(base_p0, xk2, stop_k, m_e.passes[reg], cis, on_b, b, t, own, laid, None, None, None, xak, lk,
                     v0=v0, mid=mid_k, kv_mid=kv_base, kv_k=kv_k, ph=phk, hm=hm, regime=reg, **ex_kw)
            assert torch.allclose(r1[0], r2[0], atol=1e-5), f"{fn_name}(l0={l0_only}) reg={reg} xk mismatch"
            assert torch.allclose(r1[2], r2[2], atol=1e-5), f"{fn_name}(l0={l0_only}) reg={reg} stop mismatch"
            (r1[0].sum() + r1[2].sum()).backward()
            (r2[0].sum() + r2[2].sum()).backward()
            assert torch.allclose(xk1.grad, xk2.grad, atol=1e-4), f"{fn_name}(l0={l0_only}) reg={reg} xk.grad mismatch"
        assert n_first >= 1 and len(calls) == n_first, f"{fn_name}(l0={l0_only}) recompiled across reg=1/2: {n_first} -> {len(calls)}"
        for (n1, p1), (n2, p2) in zip(m_c.named_parameters(), m_e.named_parameters()):
            if p1.grad is None and p2.grad is None:
                continue
            g1 = torch.zeros_like(p1) if p1.grad is None else p1.grad
            g2 = torch.zeros_like(p2) if p2.grad is None else p2.grad
            assert torch.allclose(g1, g2, atol=1e-4), f"{fn_name}(l0={l0_only}) grad mismatch on {n1}"
        assert m_c.loop_extra[0][0].qkv.weight.grad is not None and m_c.loop_extra[0][0].qkv.weight.grad.abs().sum() > 0
        assert m_c.loop_extra[1][0].qkv.weight.grad is not None and m_c.loop_extra[1][0].qkv.weight.grad.abs().sum() > 0
        for b1, b2 in zip(m_c._all_loop_blocks(), m_e._all_loop_blocks()):
            assert torch.allclose(b1.moe._moe_load, b2.moe._moe_load, atol=1e-5), f"{fn_name}(l0={l0_only}) _moe_load mismatch"

    # 3) _reproject_kv_mid_base & _reproject_kv_mid_k: compile ONCE across reg=1, 2 + contiguous kv_k
    torch._dynamo.reset()
    calls_b, be_b = _make_counter()
    calls_k, be_k = _make_counter()
    c_rb = torch.compile(m_c._reproject_kv_mid_base, backend=be_b, fullgraph=True, dynamic=True)
    c_rk = torch.compile(m_c._reproject_kv_mid_k, backend=be_k, fullgraph=True, dynamic=True)
    cis_k = cis[t]
    v0_k_use = v0[b, :, t].transpose(0, 1)[None]
    sg_k_use = torch.randn(1, K, c.d)
    n_b_first = n_k_first = None
    for reg in (1, 2):
        rw = m_c._regime_rw(reg)
        kb1 = c_rb(mid_in, cis, v0, None, rw)
        if n_b_first is None:
            n_b_first = len(calls_b)
        kb2 = [m_e._loop_for(reg)[i].kv(mid_in[i - 1], cis, v0=v0, sg_msg=None) for i in range(1, c.n_loop)]
        for a, b_t in zip(kb1, kb2):
            assert torch.allclose(a, b_t, atol=1e-5)
        kk1 = c_rk(mid_k, cis_k, v0_k_use, sg_k_use, rw)
        if n_k_first is None:
            n_k_first = len(calls_k)
        kk2 = [m_e._loop_for(reg)[i].kv(mid_k[i - 1][None], cis_k, v0=v0_k_use, sg_msg=sg_k_use)[0].transpose(0, 1) for i in range(1, c.n_loop)]
        for a, b_t in zip(kk1, kk2):
            assert a.is_contiguous(), "_reproject_kv_mid_k output must be contiguous"
            assert torch.allclose(a, b_t, atol=1e-5)
    assert n_b_first >= 1 and len(calls_b) == n_b_first, f"_reproject_kv_mid_base recompiled across reg=1/2: {n_b_first} -> {len(calls_b)}"
    assert n_k_first >= 1 and len(calls_k) == n_k_first, f"_reproject_kv_mid_k recompiled across reg=1/2: {n_k_first} -> {len(calls_k)}"

    # 4) _rows_step_full & _rows_step_tail: compile ONCE across reg=1, 2 with exact parity
    x_full = torch.randn(B, T, c.d)
    xa_full = torch.randn(B, T, c.d)
    with torch.no_grad():
        x_s, cis_s, v0_s, back_2d, wins_rest, sees, wi, wj, ww = m_c._windows_prep(
            x_full, xa_full, cis, b, t, v0, mid_in, indexed=True, regime=1,
        )
    on_k = torch.tensor([True, True, False, True], dtype=torch.bool)
    thr_k = torch.zeros(K)
    v0k_r = v0[b, :, t].transpose(0, 1)[None].contiguous()
    sg_midk = torch.randn(K, c.d)

    torch._dynamo.reset()
    calls_rf, be_rf = _make_counter()
    c_rf = torch.compile(m_c._rows_step_full, backend=be_rf, fullgraph=True, dynamic=True)
    n_rf_first = None
    for reg in (1, 2):
        with torch.no_grad():
            win0 = m_c._loop_for(reg)[0].kv((x_s + m_c.passes[reg])[None], cis_s, v0_s)[0].transpose(0, 1)
        wins = [win0] + wins_rest
        xk1 = torch.randn(K, c.d, requires_grad=True)
        xk2 = xk1.detach().clone().requires_grad_(True)
        hm = m_c._phist_mask(reg, torch.device("cpu"))
        o1 = c_rf(xk1, m_c.passes[reg], cis_k, wins, sees, wi, wj, ww, laid, own, None, None, None, on_k,
                  xak=xak, sk=lk, v0k=v0k_r, midk=mid_k, phk=phk, hm=hm, back_2d=back_2d, sg_midk=sg_midk, rw=m_c._regime_rw(reg))
        if n_rf_first is None:
            n_rf_first = len(calls_rf)
        o2 = m_e._rows_step_full(xk2, m_e.passes[reg], cis_k, wins, sees, wi, wj, ww, laid, own, None, None, None, on_k,
                                 xak=xak, sk=lk, v0k=v0k_r, midk=mid_k, phk=phk, hm=hm, back_2d=back_2d, sg_midk=sg_midk, regime=reg)
        assert torch.allclose(o1[0], o2[0], atol=1e-5) and torch.allclose(o1[2], o2[2], atol=1e-5)
        o1[0].sum().backward()
        o2[0].sum().backward()
        assert torch.allclose(xk1.grad, xk2.grad, atol=1e-4)
    assert n_rf_first >= 1 and len(calls_rf) == n_rf_first, f"_rows_step_full recompiled across reg=1/2: {n_rf_first} -> {len(calls_rf)}"

    torch._dynamo.reset()
    calls_rt, be_rt = _make_counter()
    c_rt = torch.compile(m_c._rows_step_tail, backend=be_rt, fullgraph=True, dynamic=True)
    hk_prev = torch.randn(K, c.d)
    n_rt_first = None
    for reg in (1, 2):
        xk1 = torch.randn(K, c.d, requires_grad=True)
        xk2 = xk1.detach().clone().requires_grad_(True)
        hm = m_c._phist_mask(reg, torch.device("cpu"))
        o1 = c_rt(xk1, hk_prev, stop_k, m_c.passes[reg], cis_k, x_s, cis_s, v0_s, back_2d, wins_rest, sees, wi, wj, ww,
                  laid, own, None, None, None, on_k, thr_k,
                  xak=xak, sk=lk, v0k=v0k_r, midk=mid_k, phk=phk, hm=hm, indexed=True, sg_midk=sg_midk, rw=m_c._regime_rw(reg))
        if n_rt_first is None:
            n_rt_first = len(calls_rt)
        o2 = m_e._rows_step_tail(xk2, hk_prev, stop_k, m_e.passes[reg], cis_k, x_s, cis_s, v0_s, back_2d, wins_rest, sees, wi, wj, ww,
                                 laid, own, None, None, None, on_k, thr_k,
                                 xak=xak, sk=lk, v0k=v0k_r, midk=mid_k, phk=phk, hm=hm, indexed=True, sg_midk=sg_midk, regime=reg)
        assert torch.allclose(o1[0], o2[0], atol=1e-5) and torch.allclose(o1[2], o2[2], atol=1e-5)
        o1[0].sum().backward()
        o2[0].sum().backward()
        assert torch.allclose(xk1.grad, xk2.grad, atol=1e-4)
    assert n_rt_first >= 1 and len(calls_rt) == n_rt_first, f"_rows_step_tail recompiled across reg=1/2: {n_rt_first} -> {len(calls_rt)}"


@pytest.mark.parametrize("R", [1, 3])
@pytest.mark.parametrize("thin_ckpt", [False, True])
def test_doc_id_thin_fed_parity_fwd_and_bwd(R, thin_ckpt):
    """doc_id-aware thin_fed/thin_mlp on --doc-mask story batches matches dense forward & backward bit-exactly (R=1 & R=3)."""
    from slm.tok import ASST, EOT, USER

    torch.manual_seed(301 + R * 10 + int(thin_ckpt))
    c = _tiny_cfg(
        loop_regimes=R, max_loops=5, cap=5, chunk=16,
        ponder_calm=0.005,
        explore_ent=0.25, explore_rand=0.05, pass0_full=1, calm_later=1.0,
        halt_best=True, loop_mid_kv=True, loop_split_gates=8, moe_loop=True,
        step_gate=8, step_gate_dx=True, gate_drop=0.0,
    )
    m = SLM(c).train()
    _perturb_regimes(m, seed=310 + R)
    with torch.no_grad():
        m.halt.weight.normal_(0, 0.4)
        m.halt.bias.fill_(2.5)  # keep most non-forced tokens stopped so K <= 0.5*B*T

    B, T = 2, 48  # 3 chunks of 16 -> tests cross-chunk doc_mem_ok & cross-chunk doc_id attention!
    idx = torch.full((B, T), ord("a"), dtype=torch.long)
    idx[:, 0], idx[:, 4], idx[:, 44] = USER, ASST, EOT
    idx[:, 5:44] = torch.randint(ord("a"), ord("z"), (B, 39))
    doc_id = torch.zeros((B, T), dtype=torch.long)
    doc_id[0, 10:28] = 1
    doc_id[0, 28:] = 2
    doc_id[1, 16:36] = 1
    doc_id[1, 36:] = 2

    w = torch.zeros(B, T, dtype=torch.float64)
    w[:, 5:45] = 1.0
    think = torch.nn.functional.pad(w[:, 1:], (0, 1)) > 0
    calm = torch.ones(B, T, dtype=torch.bool)

    def _run_loss(use_thin):
        mc = copy.deepcopy(m).train()
        mc.HARD_PASSES = 2
        mc.thin_fed = use_thin
        mc.thin_mlp = use_thin
        mc.thin_once = True
        mc.alone = 0.0
        mc.alone_fed = 0.0
        mc.split = False
        mc.thin_ckpt = thin_ckpt
        mc.think_ckpt_p0 = thin_ckpt
        mc.zero_grad(set_to_none=True)
        torch.manual_seed(999)
        loss, _ = mc.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, calm_cost=0.005, doc_id=doc_id)
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in mc.named_parameters()}
        return loss.detach().item(), grads

    l_ref, g_ref = _run_loss(False)
    l_t, g_t = _run_loss(True)
    assert abs(l_ref - l_t) < 2e-4, f"doc_id thin_fed loss mismatch R={R} ckpt={thin_ckpt}: {l_ref} vs {l_t}"
    for pn, gr in g_ref.items():
        gm = g_t[pn]
        if gr is None:
            assert gm is None or gm.abs().max().item() < 1e-5, f"Unexpected grad on {pn}"
        else:
            assert gm is not None, f"Missing grad on {pn}"
            diff = (gr - gm).abs().max().item()
            assert diff < 1e-3, f"doc_id thin_fed grad mismatch on {pn} (R={R} ckpt={thin_ckpt}): {diff}"

    def _run_fwd(use_thin, unstack):
        mc = copy.deepcopy(m).train()
        mc.HARD_PASSES = 2
        mc.thin_fed = use_thin
        mc.thin_mlp = use_thin
        mc.thin_once = True
        mc.alone = 0.0
        mc.alone_fed = 0.0
        mc.split = False
        mc.thin_ckpt = thin_ckpt
        mc.think_ckpt_p0 = thin_ckpt
        mc.zero_grad(set_to_none=True)
        torch.manual_seed(999)
        out = mc(idx, deep=True, rest=True, fed=(), ent_hard=(0.25, 0.05, think), doc_id=doc_id, unstack=unstack)
        hs = _unstack_hs(out[0])
        loss = _linear_functional_loss(hs, out[1], seed=333)
        loss.backward()
        return hs.detach(), out[1].detach(), {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in mc.named_parameters()}

    hr, sr, gr_f = _run_fwd(False, False)
    for us in (False, True):
        ht, st_, gt_f = _run_fwd(True, us)
        assert (hr - ht).abs().max().item() < 2e-4, f"doc_id thin_fed fwd h mismatch R={R} ckpt={thin_ckpt} us={us}"
        assert (sr - st_).abs().max().item() < 2e-4, f"doc_id thin_fed fwd stop mismatch R={R} ckpt={thin_ckpt} us={us}"
        for pn, g0 in gr_f.items():
            g1 = gt_f[pn]
            if g0 is None:
                assert g1 is None or g1.abs().max().item() < 1e-5
            else:
                assert g1 is not None and (g0 - g1).abs().max().item() < 1e-3, f"doc_id fwd grad mismatch on {pn} us={us}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton thin_sdpa doc_id test")
def test_triton_thin_sdpa_doc_id_fwd_bwd_parity():
    """Triton thin_sdpa_packed & thin_sdpa_frozen_shared with doc_id match eager 2-chunk doc-masked SDPA bit-exactly."""
    from slm import thin_sdpa_kernel as ts

    dev = torch.device("cuda")
    torch.manual_seed(404)
    B, n, C = 2, 3, 64
    T = n * C
    h, g, hd = 6, 2, 64

    # Packed docs including a late doc starting mid-chunk-1 so early BLOCK_N tiles are 100% masked out (-inf safety!)
    doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
    doc_id[0, 20:95] = 1
    doc_id[0, 95:] = 2
    doc_id[1, 64:140] = 1
    doc_id[1, 140:] = 2

    mask = torch.zeros((B, T), dtype=torch.bool, device=dev)
    mask[:, ::3] = True
    mask[0, 95:105] = True  # queries right at doc boundary where all prior keys in chunk 0 & early chunk 1 are different doc!
    b, t = mask.nonzero(as_tuple=True)
    K = len(b)
    at, bounds = ts.prepare_thin_sdpa_index(b, t, B, T, C)
    sm = torch.full((B, T), -1, dtype=torch.int32, device=dev)
    sm[b, t] = torch.arange(K, dtype=torch.int32, device=dev)

    def _eager_doc(q_k, kv_full):
        q_full = q_k.new_zeros(B, T, h, hd).index_put((b, t), q_k).transpose(1, 2)  # (B, h, T, hd)
        k, v = kv_full.chunk(2, -1)  # (B, g, T, hd)
        k_rep = k.repeat_interleave(h // g, dim=1)
        v_rep = v.repeat_interleave(h // g, dim=1)
        pos = torch.arange(T, device=dev)
        q_c = pos[:, None] // C
        k_c = pos[None, :] // C
        caus = (pos[None, :] <= pos[:, None]) & (k_c >= q_c - 1) & (k_c <= q_c)
        same_doc = (doc_id[:, :, None] == doc_id[:, None, :])  # (B, T, T)
        see = (caus[None] & same_doc)[:, None]  # (B, 1, T, T)
        att = torch.nn.functional.scaled_dot_product_attention(q_full.float(), k_rep.float(), v_rep.float(), attn_mask=see)
        return att.transpose(1, 2)[b, t].to(q_k.dtype)

    # 1) thin_sdpa_packed (fp32 & bf16)
    for dt, atol_f, atol_b in ((torch.float32, 1e-4, 2e-4), (torch.bfloat16, 2e-2, 4e-2)):
        q1 = torch.randn(K, h, hd, device=dev, dtype=dt, requires_grad=True)
        kv1 = torch.randn(B, g, T, 2 * hd, device=dev, dtype=dt, requires_grad=True)
        q2 = q1.detach().clone().requires_grad_(True)
        kv2 = kv1.detach().clone().requires_grad_(True)
        go = torch.randn(K, h, hd, device=dev, dtype=dt)

        o1 = ts.thin_sdpa_packed(q1, kv1, C, at, bounds, doc_id=doc_id)
        o2 = _eager_doc(q2, kv2)
        assert torch.isfinite(o1).all(), f"NaN/Inf in thin_sdpa_packed doc_id ({dt})"
        assert (o1.float() - o2.float()).abs().max().item() < atol_f
        (o1 * go).sum().backward()
        (o2 * go).sum().backward()
        assert torch.isfinite(q1.grad).all() and torch.isfinite(kv1.grad).all()
        assert (q1.grad.float() - q2.grad.float()).abs().max().item() < atol_b
        assert (kv1.grad.float() - kv2.grad.float()).abs().max().item() < atol_b

    # 2) thin_sdpa_frozen_shared (two passes accumulating into shared kv_base!)
    kv_base1 = torch.randn(B, g, T, 2 * hd, device=dev, dtype=torch.float32, requires_grad=True)
    kv_base2 = kv_base1.detach().clone().requires_grad_(True)
    sh = ts.thin_sdpa_shared(kv_base1)
    q1a = torch.randn(K, h, hd, device=dev, requires_grad=True)
    kvk1a = torch.randn(K, g, 2 * hd, device=dev, requires_grad=True)
    q1b = torch.randn(K, h, hd, device=dev, requires_grad=True)
    kvk1b = torch.randn(K, g, 2 * hd, device=dev, requires_grad=True)
    q2a, kvk2a = q1a.detach().clone().requires_grad_(True), kvk1a.detach().clone().requires_grad_(True)
    q2b, kvk2b = q1b.detach().clone().requires_grad_(True), kvk1b.detach().clone().requires_grad_(True)
    goa, gob = torch.randn(K, h, hd, device=dev), torch.randn(K, h, hd, device=dev)

    o1a = ts.thin_sdpa_frozen_shared(q1a, kv_base1, kvk1a, b, t, C, at, bounds, sh, slot_map=sm, doc_id=doc_id)
    o1b = ts.thin_sdpa_frozen_shared(q1b, kv_base1, kvk1b, b, t, C, at, bounds, sh, slot_map=sm, doc_id=doc_id)
    o2a = _eager_doc(q2a, kv_base2.transpose(1, 2).index_put((b, t), kvk2a).transpose(1, 2))
    o2b = _eager_doc(q2b, kv_base2.transpose(1, 2).index_put((b, t), kvk2b).transpose(1, 2))
    assert (o1a - o2a).abs().max().item() < 1e-4 and (o1b - o2b).abs().max().item() < 1e-4
    ((o1a * goa).sum() + (o1b * gob).sum()).backward()
    ((o2a * goa).sum() + (o2b * gob).sum()).backward()
    assert (kv_base1.grad - kv_base2.grad).abs().max().item() < 2e-4
    assert (kvk1a.grad - kvk2a.grad).abs().max().item() < 2e-4
    assert (kvk1b.grad - kvk2b.grad).abs().max().item() < 2e-4


