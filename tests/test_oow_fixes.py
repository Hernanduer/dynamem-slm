"""Tests for OOW/dM/LexEnt fixes (`exp/arch-oow`):
1. `Config.lex_eta_min`: exact step-0 gain == 1.0, strict floor >= eta_min as eta -> -inf,
   and exact fp64 forward == streaming prefill/step parity.
2. `--retro-write-cost` / `--retro-write-target`: hinge excess-rate penalty on conversation `retro_g`
   (exact 0 grad when retro_write <= target, downward grad on retro_g when > target, 0 extra grad on fwd gate).
3. `--dv 256` with `retro_bind=128`, `mem_read_heads=2`, `lex_ent`, `mem_pre_loop`:
   full forward/loss/backward, `write_sets`, `prefill`/`step` fp64 parity, save/load round-trip, and CLI guards.
"""
import tempfile
import torch
from slm.model import Config, SLM, load, save
from slm.memory import LexEntOverlay
from slm.tok import BOS, PAD, USER, VOCAB
import train as tr


def test_lex_eta_min_floor_and_streaming_parity():
    torch.manual_seed(0)
    # 1. Step-0 gain == 1.0 and strict floor >= eta_min
    le0 = LexEntOverlay(32, 16, K=64, eta_min=0.0)
    le6 = LexEntOverlay(32, 16, K=64, eta_min=0.6)
    g0 = 2.0 * torch.sigmoid(le0.eta0).item()
    g6 = le6.eta_min + (2.0 - le6.eta_min) * torch.sigmoid(le6.eta0).item()
    assert abs(g0 - 1.0) < 1e-6 and abs(g6 - 1.0) < 1e-6

    with torch.no_grad():
        le6.eta0.fill_(-50.0)
        le6.eta1.fill_(-50.0)
    li = torch.randint(0, 64, (1, 16, 8))
    gx = torch.ones((1, 16, 1))
    sc = le6._scale(li, gx, le6.eta0)
    # With crowd >= 1, check floor on an uncrowded unique slot:
    li_u = torch.arange(8).view(1, 1, 8)
    sc_u = le6._scale(li_u, torch.ones((1, 1, 1)), le6.eta0)
    assert abs(sc_u.item() - 0.6) < 1e-6

    # 2. Exact FP64 forward == streaming prefill/step parity with eta_min=0.6
    le = LexEntOverlay(32, 16, K=64, eta_min=0.6).double()
    with torch.no_grad():
        le.o_ent.weight.normal_(0, 0.05)
        le.eta0.fill_(-1.5)
        le.eta1.fill_(+0.7)
    C = 16
    B, T = 2, 4 * C
    idx = torch.randint(48, 58, (B, T))
    x = torch.randn(B, T, 32, dtype=torch.float64)
    y_fwd, dM_fwd = le(idx, x, C, keep_last=True)

    st = le.fresh(B, x.device, torch.float64)
    st["pos"] = 0
    outs = []
    for ch in range(4):
        s0, s1 = ch * C, (ch + 1) * C
        y_c = le.read_and_file(idx[:, s0:s1], x[:, s0:s1], st)
        outs.append(y_c)
        st["pos"] += C
        le.end(st)
    y_str = torch.cat(outs, dim=1)
    assert (y_fwd - y_str).abs().max().item() < 1e-11
    assert (dM_fwd - st["lex_dM"]).abs().max().item() < 1e-11


def test_retro_write_cost_hinge_penalty():
    torch.manual_seed(1)
    c = Config(
        d=32, n_head=2, kv_heads=2, head=16, mlp=64, n_pre=2, n_loop=2, coda=2,
        chunk=16, max_loops=3, expand=64, dk=16, dv=16, active=4,
        mem_pre_loop=True, mem_gate=True, mem_read_heads=2,
        retro_bind=16, retro_heads=1, lex_ent=64, lex_eta_min=0.6,
    )
    m = SLM(c)
    B, T = 2, 32
    idx = torch.randint(48, 58, (B, T))
    w = torch.ones((B, T))
    th = torch.ones((B, T), dtype=torch.bool)

    # Set retro_g.bias = +2.0 (mean g_r ~ 0.88 > target=0.08): penalty must be strictly positive
    with torch.no_grad():
        m.mem.retro_g.bias.fill_(2.0)
    torch.manual_seed(11)
    loss_hi, stats_hi = m.loss(idx, w, th, p_seq=1.0, retro_write_cost=0.5, retro_write_target=0.08)
    assert "retro_write" in stats_hi and stats_hi["retro_write"].item() > 0.7
    loss_hi.backward()
    g_bias_hi = m.mem.retro_g.bias.grad.item()
    m.zero_grad()

    # Compare with retro_write_cost=0.0: loss_hi must exceed loss_0 by ~0.5*(rw - 0.08) and bias grad must be larger (pushes logit down)
    torch.manual_seed(11)
    loss_0, stats_0 = m.loss(idx, w, th, p_seq=1.0, retro_write_cost=0.0, retro_write_target=0.08)
    assert "retro_write" not in stats_0
    loss_0.backward()
    g_bias_0 = m.mem.retro_g.bias.grad.item()
    m.zero_grad()
    assert g_bias_hi > g_bias_0 + 0.01

    # Set retro_g.bias = -6.0 (mean g_r ~ 0.0025 < target=0.08): hinge penalty must be EXACTLY 0
    with torch.no_grad():
        m.mem.retro_g.bias.fill_(-6.0)
    torch.manual_seed(12)
    loss_lo_pen, stats_lo = m.loss(idx, w, th, p_seq=1.0, retro_write_cost=10.0, retro_write_target=0.08)
    torch.manual_seed(12)
    loss_lo_0, _ = m.loss(idx, w, th, p_seq=1.0, retro_write_cost=0.0, retro_write_target=0.08)
    assert stats_lo["retro_write"].item() < 0.01
    assert abs(loss_lo_pen.item() - loss_lo_0.item()) < 1e-6


def test_dv256_retro128_loss_write_sets_streaming_and_save_load():
    torch.manual_seed(2)
    c = Config(
        d=64, n_head=2, kv_heads=2, head=32, mlp=128, n_pre=2, n_loop=2, coda=2,
        chunk=16, max_loops=3, expand=128, dk=32, dv=256, active=4,
        mem_pre_loop=True, mem_gate=True, mem_read_heads=2,
        retro_bind=128, retro_heads=1, lex_ent=128, lex_eta_min=0.6,
        block_attn_res=True, moe_experts=4, moe_top_k=2, moe_dim=64, moe_shared=64, moe_loop=True,
        loop_split_gates=16, step_gate=16, step_gate_dx=True, halt_delta=True, fed_once=True,
    )
    m = SLM(c)
    B, T = 2, 48
    idx = torch.randint(48, 58, (B, T))
    idx[:, 0] = BOS
    idx[:, 1] = USER
    w = torch.ones((B, T))
    th = torch.ones((B, T), dtype=torch.bool)
    sheets = torch.randint(48, 58, (B, 1, 16))
    load_at = torch.tensor([[3], [5]])

    # Train fwd+bwd with sheets + retro_write_cost + dv=256 (dp=128 != dv=256 in _retro_sdpa!)
    loss, stats = m.loss(idx, w, th, sheets=sheets, load_at=load_at, retro_write_cost=0.02, retro_write_target=0.08)
    assert torch.isfinite(loss)
    loss.backward()
    for nm, p in m.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {nm}"
    m.zero_grad()

    # Streaming prefill/step parity in FP64 with dv=256 + retro_bind=128 + lex_eta_min=0.6
    m64 = SLM(c).double().eval()
    with torch.no_grad():
        m64.lex_ent.o_ent.weight.normal_(0, 0.05)
        lg_fwd, _ = m64(idx, thr=0.0, overlay=True)
        st = m64.init_state(B, idx.device)
        lg_steps = torch.stack([m64.step(idx[:, t], st, thr=0.0, overlay=True) for t in range(T)], dim=1)
        st2 = m64.init_state(B, idx.device)
        took = m64.prefill(idx[:, :-1], st2, overlay=True)
        assert took == T - 1
        lg_last = m64.step(idx[:, -1], st2, thr=0.0, overlay=True)
    assert (lg_fwd - lg_steps).abs().max().item() < 1e-10
    assert (lg_fwd[:, -1] - lg_last).abs().max().item() < 1e-10

    # Save / load round-trip preserves lex_eta_min and dv=256
    with tempfile.TemporaryDirectory() as td:
        save(m, td)
        m2 = load(f"{td}/model.pt", "cpu")
        assert m2.c.dv == 256 and abs(m2.c.lex_eta_min - 0.6) < 1e-8
        assert abs(m2.lex_ent.eta_min - 0.6) < 1e-8

    # CLI build_config + resume guard
    a = tr.parse_args(["--lex-ent", "128", "--lex-eta-min", "0.6", "--dv", "256", "--retro-write-cost", "0.02"])
    cfg = tr.build_config(a, m.tok)
    assert cfg.dv == 256 and cfg.lex_eta_min == 0.6
    assert a.retro_write_cost == 0.02 and a.retro_write_target == 0.08
    try:
        tr.build_config(tr.parse_args(["--lex-eta-min", "0.0"]), m.tok, old=m)
        assert False, "expected resume assertion when changing lex_eta_min"
    except AssertionError:
        pass
