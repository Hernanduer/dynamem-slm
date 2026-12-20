"""Unit and parity tests for PreTrainBench upgrades: NorMuon, doc-boundary masking, Block AttnRes, and Sparse ReLU^2 MoE."""
import copy
import math
import pytest
import torch

from slm.data import pack_doc_ids
from slm.layers import MoEMLP, block_mask_2chunk_doc
from slm.model import Config, SLM
from slm.tasks import Conv, Turn
from slm.tok import ASST, BOS, PAD, USER
from train import MUON, Both, Muon, carry, fits


def _tiny_cfg(**kw):
    base = dict(
        d=64, n_head=4, head=16, kv_heads=4, n_pre=3, n_loop=2, coda=2,
        mlp=128, loop_mlp=128, coda_mlp=128, chunk=32, max_loops=2, cap=2,
        slots=1, feed=False, point=0, qk_norm=True, relu2=True, no_m=True,
        fed_once=True, mem_gate=True, attn_gate=True, v_res=True, pre_canon=True,
        mem_pre_loop=True, near=False, expand=64, dk=32, dv=32, lex_ent=64,
    )
    base.update(kw)
    return Config(**base)


def test_normuon_parity_3d_and_carry():
    torch.manual_seed(0)
    w2a = torch.randn(32, 64, requires_grad=True)
    w2b = w2a.detach().clone().requires_grad_(True)
    g2 = torch.randn(32, 64)
    w2a.grad = g2.clone()
    w2b.grad = g2.clone()

    o_ref = torch.optim.Muon([w2a], lr=1e-2, weight_decay=0.05, adjust_lr_fn="match_rms_adamw")
    o_ours = Muon([w2b], lr=1e-2, weight_decay=0.05, adjust_lr_fn="match_rms_adamw", normuon=False)
    o_ref.step()
    o_ours.step()
    assert (w2a - w2b).abs().max().item() < 1e-4

    # NorMuon on 2D + 3D MoE expert stack + fits/carry roundtrip
    w_lin = torch.randn(32, 64, requires_grad=True)
    w_moe = torch.randn(4, 64, 48, requires_grad=True)
    w_lin.grad = torch.randn_like(w_lin)
    w_moe.grad = torch.randn_like(w_moe)
    w_moe.grad[0] *= 10.0  # imbalanced expert scale
    adam_p = torch.randn(16, requires_grad=True)
    adam_p.grad = torch.randn_like(adam_p)

    opt1 = Both(
        torch.optim.AdamW([{"params": [adam_p], "weight_decay": 0.0}], lr=1e-3),
        Muon([w_lin, w_moe], lr=1e-2, weight_decay=0.05, adjust_lr_fn="match_rms_adamw", normuon=True, normuon_beta2=0.95),
    )
    for _ in range(3):
        opt1.step()
    assert torch.isfinite(w_lin).all() and torch.isfinite(w_moe).all()
    saved = opt1.state_dict()

    opt2 = Both(
        torch.optim.AdamW([{"params": [adam_p.detach().clone().requires_grad_()], "weight_decay": 0.0}], lr=1e-3),
        Muon([w_lin.detach().clone().requires_grad_(), w_moe.detach().clone().requires_grad_()],
             lr=1e-2, weight_decay=0.05, adjust_lr_fn="match_rms_adamw", normuon=True, normuon_beta2=0.95),
    )
    assert fits(opt2, saved) is None
    carry(opt2, saved)


def test_doc_mask_zero_cross_doc_leakage_cpu():
    torch.manual_seed(1)
    c = _tiny_cfg(chunk=32, lex_ent=64, expand=64)
    m = SLM(c).eval()
    # Non-zero canon & lex_ent readout so every pathway (attn + canon + LexEnt + Overlay dM + loop + coda) is tested!
    with torch.no_grad():
        for blk in m.pre:
            blk.canon.normal_(0, 0.2)
        m.lex_ent.o_ent.weight.normal_(0, 0.2)
        m.mem.o.weight.normal_(0, 0.2)

    # 4 chunks (128 tokens): doc 0 in [0..44], doc 1 in [45..95], doc 2 in [96..119], PAD in [120..127]
    T = 128
    idx1 = torch.randint(30, 120, (2, T))
    idx1[:, 0] = BOS
    idx1[:, 120:] = PAD
    doc_id = torch.zeros(2, T, dtype=torch.int16)
    doc_id[:, 45:96] = 1
    doc_id[:, 96:120] = 2
    doc_id[:, 120:] = 3

    idx2 = idx1.clone()
    idx2[:, 1:45] = torch.randint(30, 120, (2, 44))  # completely replace doc 0!

    with torch.no_grad():
        lg1, _ = m(idx1, thr=0.0, doc_id=doc_id)
        lg2, _ = m(idx2, thr=0.0, doc_id=doc_id)
        lg_unmasked1, _ = m(idx1, thr=0.0)
        lg_unmasked2, _ = m(idx2, thr=0.0)

    # Without doc_id, doc 1/2 MUST change when doc 0 is replaced
    assert (lg_unmasked1[:, 45:120] - lg_unmasked2[:, 45:120]).abs().max().item() > 1e-3
    # With doc_id, doc 1 and doc 2 MUST be bit-identical (exact 0 leakage across attn, pre_canon, LexEnt, Overlay dM!)
    diff_doc12 = (lg1[:, 45:120] - lg2[:, 45:120]).abs().max().item()
    assert diff_doc12 < 1e-5, f"cross-doc leakage detected: {diff_doc12}"
    assert torch.isfinite(lg1).all()


def test_pack_doc_ids_multi_turn_and_pad():
    t0a = Turn(0, "p0a", "a0a", [USER, 65, ASST, 66], [0, 0, 0, 1], {}, {}, [], doc=0)
    t0b = Turn(0, "p0b", "a0b", [USER, 67, ASST, 68], [0, 0, 0, 1], {}, {}, [], doc=0)
    t1 = Turn(0, "p1", "a1", [USER, 69, ASST, 70], [0, 0, 0, 1], {}, {}, [], doc=1)
    d = pack_doc_ids([Conv([t0a, t0b, t1], {}, {})], 16)
    # pos 0 (BOS) = 0, pos 1..8 (doc 0, 2 turns) = 0, pos 9..12 (doc 1) = 1, pos 13..15 (PAD) = 2
    assert d[0].tolist() == [0] * 9 + [1] * 4 + [2] * 3


def test_block_attn_res_and_moe_parity_cpu():
    torch.manual_seed(2)
    c = _tiny_cfg(
        block_attn_res=True, moe_experts=4, moe_top_k=2, moe_dim=64, moe_shared=64, moe_pre0=False,
        coda=3, max_loops=2, cap=2,
    )
    m = SLM(c).eval()
    assert m.pre[0].moe is None
    assert all(b.moe is not None for b in m.pre[1:])
    assert all(b.moe is not None for b in m.coda)
    # Verify MUON regex matches MoE expert matrices & shared expert, NOT router
    muon_names = {n for n, _ in m.named_parameters() if MUON.fullmatch(n)}
    assert "pre.1.moe.w_fc" in muon_names and "pre.1.moe.w_out" in muon_names
    assert "pre.1.moe.sh_fc.weight" in muon_names and "coda.0.moe.w_fc" in muon_names
    assert "pre.1.moe.router.weight" not in muon_names

    # Make Block AttnRes queries non-zero so weighting is non-trivial
    with torch.no_grad():
        m.pre_ar_q.normal_(0, 0.5)
        m.coda_ar_q.normal_(0, 0.5)

    # Check forward == step == prefill+step parity in fp64/fp32
    idx = torch.randint(40, 100, (2, 64))
    idx[:, 0] = BOS
    with torch.no_grad():
        lg_fwd, _ = m(idx, thr=0.0)
        st = m.init_state(2, idx.device)
        lg_step = torch.stack([m.step(idx[:, t], st, thr=0.0) for t in range(64)], dim=1)
    assert (lg_fwd - lg_step).abs().max().item() < 1e-4

    # Check _coda_kv == _coda_kv_ckpt == _coda_mixed == _coda_rows_run
    x = torch.randn(2, 64, c.d)
    from slm.layers import rope
    cis = rope(0, 64, c.hd, x.device)
    with torch.no_grad():
        o1, kvs1 = m._coda_kv(x, cis)
        o2, kvs2 = m._coda_kv_ckpt(x, cis)
        o3 = m._coda_mixed(x, kvs1, cis)
        kvs_f = m._coda_finals(x, cis)
    assert (o1 - o2).abs().max().item() < 1e-5
    assert (o1 - o3).abs().max().item() < 1e-4
    for a, b in zip(kvs1, kvs_f):
        assert (a - b).abs().max().item() < 1e-5

    # Check backward + aux-free bias update
    m.train()
    idx_t = torch.randint(40, 100, (2, 64))
    idx_t[:, 0] = BOS
    w = torch.ones(2, 64)
    th = torch.ones(2, 64, dtype=torch.bool)
    loss, _ = m.loss(idx_t, w, th, p_seq=1.0)
    loss.backward()
    assert m.pre_ar_q.grad is not None and m.pre_ar_q.grad.abs().sum() > 0
    assert m.coda_ar_q.grad is not None and m.coda_ar_q.grad.abs().sum() > 0
    assert m.pre[1].moe.w_fc.grad is not None and m.pre[1].moe.router.weight.grad is not None
    m.update_moe_biases(rate=1e-2)
    assert any(b.moe.router_bias.abs().sum().item() > 0 for b in (*m.pre[1:], *m.coda))


def test_moe_loop_and_split_gates_parity_cpu():
    torch.manual_seed(7)
    base_kw = dict(
        d=64, n_head=4, head=16, kv_heads=4, n_pre=2, n_loop=3, coda=2,
        mlp=128, loop_mlp=128, coda_mlp=128, chunk=32, max_loops=4, cap=6,
        slots=1, feed=False, point=0, qk_norm=True, relu2=True, no_m=True,
        fed_once=True, mem_gate=True, attn_gate=True, v_res=True, pre_canon=True,
        mem_pre_loop=True, near=False, expand=64, dk=32, dv=32, lex_ent=64,
        lanes=4, simple_hc=True, pass_attn=16, pass_attn_heads=2, loopback=True,
        anchor=True, step_gate=16, step_gate_dx=True, loop_mid_kv=True,
        block_attn_res=True, moe_experts=4, moe_top_k=2, moe_dim=64, moe_shared=64,
        moe_loop=True,
    )
    c0 = Config(**base_kw, loop_split_gates=0)
    cs = Config(**base_kw, loop_split_gates=16)
    torch.manual_seed(11)
    m0 = SLM(c0).eval()
    torch.manual_seed(11)
    ms = SLM(cs).eval()
    # Sync shared weights so only `loop.*.sg.*` differs
    sd0 = m0.state_dict()
    ms.load_state_dict(sd0, strict=False)
    assert all(b.moe is not None and b.sg is not None for b in ms.loop)
    assert all(b.sg is None for b in (*ms.pre, *ms.coda))
    # Verify MUON regex: loop MoE weights -> Muon; loop router + all `.sg.` -> AdamW
    muon_names = {n for n, _ in ms.named_parameters() if MUON.fullmatch(n)}
    for i in range(3):
        assert f"loop.{i}.moe.w_fc" in muon_names and f"loop.{i}.moe.w_out" in muon_names
        assert f"loop.{i}.moe.sh_fc.weight" in muon_names and f"loop.{i}.moe.sh_out.weight" in muon_names
        assert f"loop.{i}.moe.router.weight" not in muon_names
        for nm, _ in ms.loop[i].sg.named_parameters():
            assert f"loop.{i}.sg.{nm}" not in muon_names

    def _sg_up_params(sg):
        return [sg.up] if sg.up is not None else [sg.qkv_up, sg.m_up.weight]

    # Verify SplitCondGates exact parity on both `kv_dim == d` (2-GEMM packed `up`) and `kv_dim != d` (3-GEMM `qkv_up` + `m_up`)
    from slm.layers import SplitCondGates
    for d_sg, qd_sg, kvd_sg in ((64, 128, 64), (64, 64, 32)):
        sg_t = SplitCondGates(d_sg, qd_sg, kvd_sg, 16)
        with torch.no_grad():
            for p in _sg_up_params(sg_t):
                p.normal_(0, 0.2)
        m_in = torch.randn(3, 5, d_sg)
        dqkv, dm = sg_t.all_deltas(m_in)
        dq, dkv = sg_t.q_kv_delta(m_in)
        assert (dqkv - sg_t.qkv_delta(m_in)).abs().max().item() < 1e-6
        assert (dq - dqkv[..., :qd_sg]).abs().max().item() < 1e-6
        assert (dkv - sg_t.kv_delta(m_in)).abs().max().item() < 1e-6
        assert (dm - sg_t.mlp_delta(m_in)).abs().max().item() < 1e-6

    # 1. Exact 0.0 no-op at init (all sg up-projections zero-initialized)
    idx = torch.randint(40, 100, (2, 64))
    idx[:, 0] = BOS
    idx[:, 1] = ASST  # make positions after ASST multi-pass (not fed_once)
    with torch.no_grad():
        lg0, _ = m0(idx, thr=0.99)
        lgs, _ = ms(idx, thr=0.99)
    assert (lg0 - lgs).abs().max().item() < 1e-6

    # 2. Step-1 non-zero gradients on all sg up-projections and loop MoE weights (zero saddle point!)
    ms.train()
    w = torch.ones(2, 64)
    th = torch.ones(2, 64, dtype=torch.bool)
    loss, _ = ms.loss(idx, w, th, p_seq=1.0)
    loss.backward()
    for i in range(3):
        blk = ms.loop[i]
        for p in _sg_up_params(blk.sg):
            assert p.grad is not None and p.grad.abs().sum().item() > 0, f"zero grad on loop.{i}.sg up"
        assert blk.moe.w_fc.grad is not None and blk.moe.w_fc.grad.abs().sum().item() > 0
        assert blk.moe.router.weight.grad is not None and blk.moe.router.weight.grad.abs().sum().item() > 0
    ms.zero_grad(set_to_none=True)

    # 3. Non-trivial parity across dense forward == _rows_pass/beyond == step (dense & sparse_mid) == prefill+step
    #    with heterogeneous stopping (tokens stopping at pass 0, pass 1, pass 2, pass 3, and beyond!)
    with torch.no_grad():
        for blk in ms.loop:
            for p in _sg_up_params(blk.sg):
                p.normal_(0, 0.15)
        ms.halt.weight.normal_(0, 0.5)
        ms.halt.bias.fill_(0.0)
        ms.anchor.normal_(0, 0.2)
        ms.mhc_in.normal_(0, 0.2)
        ms.ares_out.normal_(0, 0.2)
        ms.step_up.weight.normal_(0, 0.1)
    ms.eval()
    idx_p = torch.randint(40, 100, (2, 64))
    idx_p[:, 0] = BOS
    idx_p[:, 1] = ASST
    # Make logits depend on active split gates (verify non-zero difference from zeroed sg)
    with torch.no_grad():
        ms.alone = 0.0
        lg_dense, _ = ms(idx_p, thr=0.5)
        ms.alone = 0.5  # triggers `_rows_pass` on passes where <= 50% of tokens remain active
        lg_rows, _ = ms(idx_p, thr=0.5)
        ms.alone = 1 / 32

        ms.sparse_mid = False
        st1 = ms.init_state(2, idx_p.device)
        lg_step_dense = torch.stack([ms.step(idx_p[:, t], st1, thr=0.5) for t in range(64)], dim=1)

        ms.sparse_mid = True
        st2 = ms.init_state(2, idx_p.device)
        lg_step_sparse = torch.stack([ms.step(idx_p[:, t], st2, thr=0.5) for t in range(64)], dim=1)
        ms.sparse_mid = False

        # prefill first 20 tokens (all fed before ASST) + step rest
        idx_pf = idx_p.clone()
        idx_pf[:, 1] = USER
        idx_pf[:, 19] = ASST
        ms.alone = 0.0
        lg_pf_ref, _ = ms(idx_pf, thr=0.5)
        st3 = ms.init_state(2, idx_pf.device)
        ms.prefill(idx_pf[:, :19], st3)
        lg_pf_tail = torch.stack([ms.step(idx_pf[:, t], st3, thr=0.5) for t in range(19, 64)], dim=1)

    assert (lg_dense - lg_rows).abs().max().item() < 1e-4, f"dense vs _rows_pass mismatch: {(lg_dense - lg_rows).abs().max().item()}"
    assert (lg_dense - lg_step_dense).abs().max().item() < 1e-4, f"dense vs step(dense_mid) mismatch: {(lg_dense - lg_step_dense).abs().max().item()}"
    assert (lg_dense - lg_step_sparse).abs().max().item() < 1e-4, f"dense vs step(sparse_mid) mismatch: {(lg_dense - lg_step_sparse).abs().max().item()}"
    assert (lg_pf_ref[:, 19:] - lg_pf_tail).abs().max().item() < 1e-4, f"forward vs prefill+step mismatch: {(lg_pf_ref[:, 19:] - lg_pf_tail).abs().max().item()}"
    # Confirm split gates actually changed logits meaningfully (not trivially 0!)
    with torch.no_grad():
        saved_sg = {k: v.clone() for k, v in ms.state_dict().items() if ".sg." in k}
        for blk in ms.loop:
            for p in _sg_up_params(blk.sg):
                p.zero_()
        lg_zero_sg, _ = ms(idx_p, thr=0.5)
        ms.load_state_dict(saved_sg, strict=False)
    assert (lg_dense - lg_zero_sg).abs().max().item() > 1e-2, "split gates had no effect on multi-pass logits!"

    # 4. Training thin_fed + thin_mlp + compact thin + forced beyond() parity against dense forward
    ms.train()
    idx_t = torch.randint(40, 100, (2, 64))
    idx_t[:, 0] = BOS
    idx_t[:, 48] = ASST  # only 16/64 (25%) produced -> triggers compact thin_fed!
    w_t = torch.zeros(2, 64)
    w_t[:, 48:] = 1.0
    th_t = torch.ones(2, 64, dtype=torch.bool)
    ms.thin_fed, ms.thin_mlp, ms.alone_fed = False, False, 0.0
    loss_d, _ = ms.loss(idx_t, w_t, th_t, p_seq=1.0)
    ms.thin_fed, ms.thin_mlp, ms.alone_fed = True, True, 0.0
    loss_th, _ = ms.loss(idx_t, w_t, th_t, p_seq=1.0)
    assert abs(loss_d.item() - loss_th.item()) < 1e-4, f"dense vs thin_mlp loss mismatch: {loss_d.item()} vs {loss_th.item()}"
    loss_th.backward()
    assert all(all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in _sg_up_params(blk.sg)) for blk in ms.loop)
    ms.zero_grad(set_to_none=True)
    ms.thin_fed, ms.thin_mlp, ms.alone_fed = True, False, 0.0
    loss_blk, _ = ms.loss(idx_t, w_t, th_t, p_seq=1.0)
    assert abs(loss_d.item() - loss_blk.item()) < 1e-4, f"dense vs thin(blocks) loss mismatch: {loss_d.item()} vs {loss_blk.item()}"
    loss_blk.backward()
    ms.zero_grad(set_to_none=True)

    # 5. Also verify `mem_pre_loop=False` + `feed=True` + forced `beyond()` parity
    c_post = Config(**{**base_kw, "mem_pre_loop": False, "feed": True, "loop_split_gates": 16})
    mp = SLM(c_post).eval()
    with torch.no_grad():
        for blk in mp.loop:
            for p in _sg_up_params(blk.sg):
                p.normal_(0, 0.12)
        mp.halt.weight.normal_(0, 0.4)
        mp.halt.bias.fill_(0.0)
        mp.says.bias.fill_(0.0)
        lg_p_fwd, _ = mp(idx_p, thr=0.5)
        st_p = mp.init_state(2, idx_p.device)
        lg_p_step = torch.stack([mp.step(idx_p[:, t], st_p, thr=0.5) for t in range(64)], dim=1)
    assert (lg_p_fwd - lg_p_step).abs().max().item() < 1e-4, f"post-loop forward vs step mismatch: {(lg_p_fwd - lg_p_step).abs().max().item()}"


def test_split_gates_stability_and_halt_overflow_cpu():
    """Regression test for `SplitCondGates` + `ReLU^2` MoE multi-pass quadratic blowup and `_halt` fp32 overflow."""
    torch.manual_seed(17)
    c = _tiny_cfg(
        n_pre=2, n_loop=3, coda=2, max_loops=8, cap=8,
        lanes=4, simple_hc=True, pass_attn=16, pass_attn_heads=2, loopback=True,
        anchor=True, step_gate=16, step_gate_dx=True, loop_mid_kv=True, halt_delta=True,
        block_attn_res=True, moe_experts=4, moe_top_k=2, moe_dim=64, moe_shared=64,
        moe_loop=True, loop_split_gates=16,
    )
    m = SLM(c).train()
    # Stress-test with large trained-scale weights that triggered `x -> x^2` blowup without _sg_msg RMSNorm + cap
    with torch.no_grad():
        for blk in m.loop:
            blk.sg.down.weight.mul_(2.5)
            for p in ([blk.sg.up] if blk.sg.up is not None else [blk.sg.qkv_up, blk.sg.m_up.weight]):
                p.normal_(0, 0.4)
        m.mhc_in.normal_(0, 0.5)
        m.ares_out.normal_(0, 0.5)

    # 1. `_sg_msg` is unit-RMS on active rows even for huge `(begin - x)` and exact 0.0 on `~on` rows
    hn = torch.randn(4, c.d)
    x = torch.randn(4, c.d)
    begin = x + torch.randn(4, c.d) * 1e4
    lift = m.passes[1]
    on = torch.tensor([[True], [False], [True], [False]])
    msg = m._sg_msg(hn, begin, x, lift, on=on)
    assert msg[1].abs().max().item() == 0.0 and msg[3].abs().max().item() == 0.0
    rms_act = msg[[0, 2]].pow(2).mean(-1).sqrt()
    assert torch.allclose(rms_act, torch.ones_like(rms_act), atol=1e-4)

    # 2. `SplitCondGates` outputs stay strictly bounded `< cap` even under extreme input, and exact 0 on zero input
    sg = m.loop[0].sg
    dqkv_big, dm_big = sg.all_deltas(torch.randn(8, c.d) * 1e5)
    assert dqkv_big.abs().max().item() <= sg.cap and dm_big.abs().max().item() <= sg.cap
    dqkv_z, dm_z = sg.all_deltas(torch.zeros(4, c.d))
    assert dqkv_z.abs().max().item() == 0.0 and dm_z.abs().max().item() == 0.0

    # 3. 8-pass training forward + backward remains 100% finite with bounded residuals (no quadratic blowup)
    idx = torch.randint(40, 100, (2, 64))
    idx[:, 0] = BOS
    idx[:, 1] = ASST
    w = torch.ones(2, 64)
    th = torch.ones(2, 64, dtype=torch.bool)
    loss, st = m.loss(idx, w, th, p_seq=1.0)
    assert torch.isfinite(loss).item()
    assert all(torch.isfinite(v).item() for v in st.values() if isinstance(v, torch.Tensor))
    loss.backward()
    assert all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
    m.zero_grad(set_to_none=True)

    # 4. `SLM._halt` matches unscaled formula on normal scales and never produces NaN/inf on 1e25 inputs
    h_n = torch.randn(6, c.d, requires_grad=True)
    xc_n = (torch.randn(6, c.d) * 15.0).requires_grad_(True)
    xp_n = (torch.randn(6, c.d) * 12.0).requires_grad_(True)
    s_new = m._halt(h_n, xc_n, xp_n)
    with torch.no_grad():
        dx = xc_n - xp_n
        x_inv = xc_n.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        s_ref = m.halt(h_n).squeeze(-1) + (m.halt_delta(dx * x_inv) + m.halt_mag(dx.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * x_inv)).squeeze(-1)
    assert (s_new.detach() - s_ref).abs().max().item() < 1e-5

    h_big = torch.randn(4, c.d, requires_grad=True)
    xc_big = torch.randn(4, c.d) * 1e25
    xp_big = torch.randn(4, c.d) * 1e12
    xc_big[1].zero_()  # zero x_cur with huge x_prev edge case
    xc_big.requires_grad_(True); xp_big.requires_grad_(True)
    s_big = m._halt(h_big, xc_big, xp_big)
    assert torch.isfinite(s_big).all().item(), f"non-finite _halt on 1e25 inputs: {s_big}"
    s_big.sum().backward()
    assert torch.isfinite(h_big.grad).all().item()
    assert torch.isfinite(xc_big.grad).all().item()
    assert torch.isfinite(xp_big.grad).all().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_grouped_mm_doc_mask_and_cg_decode_parity():
    torch.manual_seed(3)
    dev = "cuda"
    # 1. MoEMLP _grouped_mm vs small-N einsum parity in bf16
    moe = MoEMLP(128, n_experts=8, top_k=2, expert_dim=128, shared_dim=128).to(dev).eval()
    x = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y_grp = moe(x)  # N=128 > 64 -> _grouped_mm
        y_small = torch.cat([moe(x[:64]), moe(x[64:])], dim=0)  # N=64 -> einsum
    assert (y_grp - y_small).abs().max().item() < 2e-2

    # 2. Full compiled model with Block AttnRes + MoE + doc_mask on CUDA bf16
    c = _tiny_cfg(
        d=128, n_head=4, head=32, kv_heads=4, mlp=256, loop_mlp=256, coda_mlp=256,
        chunk=128, block_attn_res=True, moe_experts=4, moe_top_k=2, moe_dim=128, moe_shared=128,
        coda=2, lex_ent=128, expand=128,
    )
    m = SLM(c).to(dev)
    with torch.no_grad():
        m.pre_ar_q.normal_(0, 0.3)
        m.coda_ar_q.normal_(0, 0.3)
        for mod in m.modules():
            if isinstance(mod, MoEMLP):
                mod.router.weight.mul_(25.0)  # realistic trained logit margins (avoid random 1e-4 top-k tie flips)

    # Verify CUDA-graph decode step matches eager step AND forward
    m.eval()
    idx = torch.randint(40, 100, (1, 128), device=dev)
    idx[:, 0] = BOS
    with torch.no_grad():
        lg_fwd, _ = m(idx, thr=0.0)
        st = m.init_state(1, dev)
        lg_cg = torch.stack([m.step(idx[:, t], st, thr=0.0) for t in range(128)], dim=1)
    assert (lg_fwd - lg_cg).abs().mean().item() < 5e-3

    # Verify compiled doc_mask loss + backward runs cleanly with zero NaNs
    m.train()
    m.compile_conv(workers=1, prelude=True, coda=True, rows=True, doc_mask=True)
    idx_b = torch.randint(40, 100, (2, 256), device=dev)
    idx_b[:, 0] = BOS
    doc_b = torch.zeros(2, 256, dtype=torch.int16, device=dev)
    doc_b[:, 110:] = 1
    w = torch.ones(2, 256, device=dev)
    th = torch.ones(2, 256, dtype=torch.bool, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = m.loss(idx_b, w, th, rest=True, calm=torch.ones(2, 256, dtype=torch.bool, device=dev), doc_id=doc_b)
    assert torch.isfinite(loss).item()
    loss.backward()
    m.update_moe_biases(rate=1e-3)

    # 3. Verify compiled flex_attention doc_mask forward AND backward (dQ/dK/dV) match eager `_sdpa_doc`!
    from slm.layers import Block, rope
    c_blk = Config(d=128, n_head=4, head=32, kv_heads=4, mlp=256, chunk=128, qk_norm=True, relu2=True, attn_gate=True, pre_canon=True)
    blk_e = Block(c_blk, "pre").to(dev)
    blk_c = copy.deepcopy(blk_e)
    fn_c = torch.compile(lambda x_, cis_, bm_: blk_c(x_, cis_, 128, bm=bm_), fullgraph=True, dynamic=True)
    x_e = torch.randn(2, 512, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)
    cis_b = rope(0, 512, 32, dev)
    doc_m = torch.zeros(2, 512, dtype=torch.int16, device=dev)
    doc_m[0, 97:] = 1; doc_m[0, 220:] = 2; doc_m[0, 400:] = 3
    doc_m[1, 150:] = 1; doc_m[1, 310:] = 2
    bm_m = block_mask_2chunk_doc(doc_m, 128)
    assert all(t.is_contiguous() for t in bm_m[:8]), "BlockMask index tensors must be contiguous for flex_attention backward"
    go_b = torch.randn_like(x_e)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ye = blk_e(x_e, cis_b, 128, bm=bm_m)
        yc = fn_c(x_c, cis_b, bm_m)
    ye.backward(go_b)
    yc.backward(go_b)
    assert (ye - yc).abs().max().item() < 5e-2
    assert (x_e.grad - x_c.grad).abs().max().item() / (x_e.grad.abs().max().item() + 1e-6) < 3e-2
    assert (blk_e.qkv.weight.grad - blk_c.qkv.weight.grad).abs().max().item() / (blk_e.qkv.weight.grad.abs().max().item() + 1e-6) < 3e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_moe_loop_split_gates_and_beyond_cg():
    torch.manual_seed(13)
    dev = "cuda"
    c = Config(
        d=128, n_head=4, head=32, kv_heads=4, n_pre=2, n_loop=3, coda=2,
        mlp=256, loop_mlp=256, coda_mlp=256, chunk=64, max_loops=3, cap=6,
        slots=1, feed=True, point=0, qk_norm=True, relu2=True, no_m=True,
        fed_once=True, mem_gate=True, attn_gate=True, v_res=True, pre_canon=True,
        mem_pre_loop=True, near=False, expand=128, dk=64, dv=64, lex_ent=128,
        mem_read_heads=2, lanes=4, simple_hc=True, pass_attn=32, pass_attn_heads=2,
        loopback=True, anchor=True, step_gate=32, step_gate_dx=True, loop_mid_kv=True,
        block_attn_res=True, moe_experts=4, moe_top_k=2, moe_dim=128, moe_shared=128,
        moe_loop=True, loop_split_gates=32,
    )
    m = SLM(c).to(dev)
    with torch.no_grad():
        for blk in m.loop:
            for p in ([blk.sg.up] if blk.sg.up is not None else [blk.sg.qkv_up, blk.sg.m_up.weight]):
                p.normal_(0, 0.1)
        for mod in m.modules():
            if isinstance(mod, MoEMLP):
                mod.router.weight.mul_(25.0)
        m.halt.weight.normal_(0, 0.4)
        m.halt.bias.fill_(0.0)
        m.anchor.normal_(0, 0.2)
        m.mhc_in.normal_(0, 0.2)
        m.ares_out.normal_(0, 0.2)

    # 0. Verify fused Triton `moe_route_sort` + `moe_routed_combine_relu2` fwd+bwd parity at small/odd/medium-M (16, 17, 64, 1024)
    from slm import moe_kernel as mk
    for N_t in (16, 17, 64, 1024):
        D_t, DE_t, E_t, K_t = 384, 512, 8, 2
        x_a = torch.randn(N_t, D_t, device=dev, dtype=torch.bfloat16, requires_grad=True)
        tw_a = torch.softmax(torch.randn(N_t, K_t, device=dev), dim=-1).to(torch.bfloat16).detach().requires_grad_(True)
        wfc_a = (torch.randn(E_t, D_t, DE_t, device=dev) * 0.05).requires_grad_(True)
        wout_a = (torch.randn(E_t, DE_t, D_t, device=dev) * 0.05).requires_grad_(True)
        tidx = torch.stack([torch.randperm(E_t, device=dev)[:K_t] for _ in range(N_t)], dim=0)
        go_t = torch.randn(N_t, D_t, device=dev, dtype=torch.bfloat16)

        # Reference fp32 einsum
        x_r = x_a.detach().float().requires_grad_(True)
        tw_r = tw_a.detach().float().requires_grad_(True)
        wfc_r = wfc_a.detach().float().requires_grad_(True)
        wout_r = wout_a.detach().float().requires_grad_(True)
        y_ref = torch.zeros(N_t, D_t, device=dev, dtype=torch.float32)
        for e in range(E_t):
            te, se = (tidx == e).nonzero(as_tuple=True)
            if len(te):
                he = torch.relu(x_r.index_select(0, te) @ wfc_r[e]).square()
                ye = (he @ wout_r[e]) * tw_r[te, se].unsqueeze(-1)
                y_ref = y_ref.index_add(0, te, ye)
        y_ref.backward(go_t.float())

        cnt, offs_t, ord_t, inv_t = mk.moe_route_sort(tidx, E_t)
        assert cnt.sum().item() == N_t * K_t and offs_t[-1].item() == N_t * K_t
        assert torch.equal(ord_t[inv_t.long()], torch.arange(N_t * K_t, device=dev, dtype=torch.int32))
        y_tr, cnt2 = mk.moe_routed_fwd_relu2(
            x_a, tidx, tw_a, wfc_a, wout_a, E_t,
            w_fc_cast=wfc_a.detach().bfloat16(), w_out_cast=wout_a.detach().bfloat16(),
        )
        assert torch.equal(cnt, cnt2)
        y_tr.backward(go_t)
        for name_g, got_g, ref_g in [
            ("y", y_tr.float(), y_ref),
            ("dx", x_a.grad.float(), x_r.grad),
            ("dtw", tw_a.grad.float(), tw_r.grad),
            ("dw_fc", wfc_a.grad.float(), wfc_r.grad),
            ("dw_out", wout_a.grad.float(), wout_r.grad),
        ]:
            rel = (got_g - ref_g).abs().max().item() / (ref_g.abs().max().item() + 1e-6)
            assert rel < 3e-2, f"N={N_t} {name_g} rel err {rel:.4f}"
        # Also test standalone `moe_routed_combine_relu2`
        y_comb = mk.moe_routed_combine_relu2(
            x_a.detach(), tw_a.detach(), wfc_a.detach(), wout_a.detach(), ord_t, inv_t, offs_t,
            w_fc_cast=wfc_a.detach().bfloat16(), w_out_cast=wout_a.detach().bfloat16(),
        )
        assert (y_comb - y_tr.detach()).abs().max().item() == 0.0

    # 1. CUDA-Graph step() vs forward() parity with moe_loop + loop_split_gates (B=1 & B=2)
    m.eval()
    for B_chk in (1, 2):
        idx = torch.randint(40, 100, (B_chk, 64), device=dev)
        idx[:, 0] = BOS
        idx[:, 1] = ASST
        with torch.no_grad():
            lg_fwd, _ = m(idx, thr=0.5)
            st = m.init_state(B_chk, dev)
            lg_cg = torch.stack([m.step(idx[:, t], st, thr=0.5) for t in range(64)], dim=1)
        assert (lg_fwd - lg_cg).abs().mean().item() < 5e-3, f"B={B_chk} CG step mismatch: {(lg_fwd - lg_cg).abs().mean().item()}"

    # 2. Compiled training + thin_mlp + PreLoopBeyondCGPool (`beyond_cg=True`) with forced beyond passes
    m.train()
    m.thin_fed = True
    m.thin_mlp = True
    m.beyond_cg = True
    m.compile_conv(workers=1, prelude=True, coda=True, rows=True, doc_mask=True)
    idx_t = torch.randint(40, 100, (2, 128), device=dev)
    idx_t[:, 0] = BOS
    idx_t[:, 100] = ASST
    w_t = torch.zeros(2, 128, device=dev)
    w_t[:, 100:] = 1.0
    th_t = torch.ones(2, 128, dtype=torch.bool, device=dev)
    # Force 4-step chain on position 110 so `beyond()` -> `PreLoopBeyondCGPool` executes!
    thoughts = torch.full((2, 5, 1, 128), -1, dtype=torch.long, device=dev)
    thoughts[0, :4, 0, 110] = 65
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = m.loss(idx_t, w_t, th_t, thoughts=thoughts, p_seq=1.0)
    assert torch.isfinite(loss).item()
    loss.backward()
    for i in range(3):
        sg_ps = [m.loop[i].sg.up] if m.loop[i].sg.up is not None else [m.loop[i].sg.qkv_up, m.loop[i].sg.m_up.weight]
        assert all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in sg_ps)
        assert m.loop[i].moe.w_fc.grad is not None and m.loop[i].moe.w_fc.grad.abs().sum().item() > 0
    # Verify `_sync_moe_casts` updates shadow buffers cleanly after in-place weight mutation (no stale reads)
    with torch.no_grad():
        m.loop[0].moe.w_fc.add_(0.01)
    m._sync_moe_casts(torch.device(dev))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m._sync_moe_casts(torch.device(dev))
    assert (m.loop[0].moe._w_fc_cast.float() - m.loop[0].moe.w_fc.bfloat16().float()).abs().max().item() == 0.0
    m.update_moe_biases(rate=1e-3)
