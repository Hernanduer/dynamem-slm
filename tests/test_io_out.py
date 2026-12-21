"""Unit tests for io.out upgrades: decoupled nonlinear output head (`d_out`) and per-token logit bias (`out_bias`)."""
from types import SimpleNamespace
import tempfile

import pytest
import torch
import torch.nn.functional as F

import evaluate
import train as TR
from slm.head import HEAD, _Head
from slm.model import Config, SLM, grow, load, save
from slm.swap import draw, standing
from slm.tok import ASST, BOS, EOT, PAD, USER, VOCAB, Vocab


def _tiny_cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, n_pre=1, n_loop=1, coda=1,
        coda_n_head=4, coda_kv_heads=2, mlp=64, loop_mlp=64, coda_mlp=64,
        max_loops=2, chunk=16, dk=16, dv=16, expand=64, active=8,
        words=40, dw=32, id_dim=8, small_emb=True, in_proj=True, untied_vocab=True,
        slots=2, feed=True, point=16, ahead=True, nowhere=True,
        qk_norm=True, fed_once=True, mem_gate=True, mem_pre_loop=True,
        moe_experts=4, moe_top_k=2, moe_dim=32, moe_shared=32, moe_loop=True,
    )
    base.update(kw)
    return Config(**base)


def _tiny_tok(n=40):
    return Vocab([f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(n)])


@pytest.mark.parametrize("fold", [True, False])
@pytest.mark.parametrize("factored", [True, False])
@pytest.mark.parametrize("ls,zloss", [(0.0, 0.0), (0.05, 1e-3)])
def test_head_bias_exact_gradients_fp64(fold, factored, ls, zloss):
    torch.manual_seed(17)
    N, D, DW, V = 19, 12, 16, 31
    h = torch.randn(N, D, dtype=torch.float64, requires_grad=True)
    table = torch.randn(V, DW if factored else D, dtype=torch.float64, requires_grad=True)
    proj = torch.randn(D, DW, dtype=torch.float64, requires_grad=True) if factored else None
    bias = torch.randn(V, dtype=torch.float64, requires_grad=True)
    y = torch.randint(0, V, (N,))
    tgt = torch.randint(0, V, (N,))
    coef = torch.rand(N, dtype=torch.float64)

    old_fold = HEAD["fold"]
    HEAD["fold"] = fold
    try:
        tot, ce = _Head.apply(h, table, proj, y, tgt, coef, 7, ls, zloss, bias)
        tot.backward()
    finally:
        HEAD["fold"] = old_fold

    gh, gt, gp, gb = h.grad.clone(), table.grad.clone(), (None if proj is None else proj.grad.clone()), bias.grad.clone()

    h2 = h.detach().clone().requires_grad_(True)
    t2 = table.detach().clone().requires_grad_(True)
    p2 = None if proj is None else proj.detach().clone().requires_grad_(True)
    b2 = bias.detach().clone().requires_grad_(True)
    z = h2 if p2 is None else F.linear(h2, p2.T)
    logits = F.linear(z, t2, b2)
    lse = torch.logsumexp(logits, -1)
    ce_ref = lse - logits.gather(1, y[:, None])[:, 0]
    if ls > 0.0:
        row_ref = lse - (1.0 - ls) * logits.gather(1, tgt[:, None])[:, 0] - ls * logits.mean(-1)
    else:
        row_ref = lse - logits.gather(1, tgt[:, None])[:, 0]
    if zloss > 0.0:
        row_ref = row_ref + zloss * (lse * lse)
    tot_ref = (row_ref * coef).sum()
    tot_ref.backward()

    assert torch.allclose(tot.detach(), tot_ref.detach(), atol=1e-11, rtol=1e-11)
    assert torch.allclose(ce, ce_ref.detach(), atol=1e-11, rtol=1e-11)
    assert torch.allclose(gh, h2.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(gt, t2.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(gb, b2.grad, atol=1e-11, rtol=1e-11)
    if factored:
        assert torch.allclose(gp, p2.grad, atol=1e-11, rtol=1e-11)


def test_head_bias_no_grad_and_empty():
    torch.manual_seed(3)
    h = torch.randn(10, 8, dtype=torch.float64)
    table = torch.randn(15, 8, dtype=torch.float64)
    bias = torch.randn(15, dtype=torch.float64)
    y = torch.randint(0, 15, (10,))
    coef = torch.rand(10, dtype=torch.float64)
    with torch.no_grad():
        tot, ce = _Head.apply(h, table, None, y, y, coef, 4, 0.0, 0.0, bias)
        logits = F.linear(h, table, bias)
        ce_ref = F.cross_entropy(logits, y, reduction="none")
        assert torch.allclose(ce, ce_ref, atol=1e-11)
        assert torch.allclose(tot, (ce_ref * coef).sum(), atol=1e-11)
    # Empty batch with grad enabled
    h0 = torch.randn(0, 8, dtype=torch.float64, requires_grad=True)
    t0 = table.clone().requires_grad_(True)
    b0 = bias.clone().requires_grad_(True)
    y0 = torch.empty(0, dtype=torch.long)
    c0 = torch.empty(0, dtype=torch.float64)
    tot0, ce0 = _Head.apply(h0, t0, None, y0, y0, c0, 4, 0.0, 0.0, b0)
    tot0.backward()
    assert tot0.item() == 0.0 and ce0.numel() == 0 and b0.grad.shape == b0.shape and b0.grad.abs().sum().item() == 0.0


@pytest.mark.parametrize("d_out,out_bias", [(0, True), (64, False), (64, True)])
def test_slm_io_out_end_to_end(d_out, out_bias):
    torch.manual_seed(42)
    base_m = SLM(_tiny_cfg(d_out=0, out_bias=False))
    m = SLM(_tiny_cfg(d_out=d_out, out_bias=out_bias))
    m.tok = _tiny_tok(40)
    base_m.tok = _tiny_tok(40)

    # Check exact base-weight accounting (`vocab`, `vocab_in`, `vocab_bias` are non-base memory)
    expected_delta = 0
    if out_bias:
        expected_delta += m.c.vocab  # emb_bias only; vocab_bias excluded
    if d_out:
        expected_delta += (
            m.c.vocab * d_out                 # emb_out
            + (2 * d_out) * m.c.d             # out_fc
            + d_out                           # out_norm
            + d_out * d_out - m.c.dw * m.c.d  # word growth
        )
    assert m.n_params() - base_m.n_params() == expected_delta
    if out_bias:
        assert m.vocab_bias.shape == (40,)
        assert m.emb_bias.shape == (m.c.vocab,)
    if d_out:
        assert m.vocab.shape == (40, d_out - m.c.id_dim)
        assert m.vocab_in.shape == (40, m.c.dw - m.c.id_dim)

    # Set non-zero biases so bias path is actually exercised
    if out_bias:
        with torch.no_grad():
            m.emb_bias.normal_(std=0.5)
            m.vocab_bias.normal_(std=0.5)

    # 1. forward(head=True) == forward(head=False) == evaluate.spoken == decode.step()
    m.eval()
    B, T = 2, 16
    idx = torch.randint(VOCAB, VOCAB + 40, (B, T))
    idx[:, 0] = BOS
    idx[:, 6] = USER
    idx[:, 10] = ASST
    idx[:, 15] = EOT
    with torch.no_grad():
        lg_full, _ = m(idx, thr=0.5, head=True)
        st_h, info = m(idx, thr=0.5, head=False)
        lg_from_h = F.linear(st_h, info["table"], info.get("out_bias"))
        assert torch.allclose(lg_full, lg_from_h, atol=1e-5, rtol=1e-5)

        mask = torch.zeros(B, T)
        mask[:, 11:15] = 1.0
        at, blocks, _ = evaluate.spoken(m, idx, mask, thr=0.5)
        lg_spoken = torch.cat(list(blocks), 0)
        assert torch.allclose(lg_spoken, lg_full[at[:, 0], at[:, 1]], atol=1e-5, rtol=1e-5)

        st = m.init_state(B, "cpu")
        step_logits = []
        for t in range(T):
            step_logits.append(m.step(idx[:, t], st, overlay=True, thr=0.5, head=True))
        lg_step = torch.stack(step_logits, 1)
        assert torch.allclose(lg_step, lg_full, atol=1e-4, rtol=1e-4)

    # 2. Training loss + backward + swap training (`standing`)
    m.train()
    weight = torch.ones(B, T)
    think = torch.ones(B, T, dtype=torch.bool)
    said = mask > 0
    gen = torch.Generator().manual_seed(7)
    for lo, hi in [(1.0, 1.0), (0.5, 0.9)]:
        m.zero_grad()
        plan = draw(idx, said, None, None, None, 40, 4, lo, hi, gen, m.c.dw - m.c.id_dim, asked_first=True, tag=m.c.id_dim)
        idx_s = plan.remap(idx)
        with standing(
            m,
            plan.rows(m.vocab, m.id_scale),
            plan.rows(m.vocab_in, m.id_scale),
            bias_rows=m.vocab_bias[plan.words] if out_bias else None,
        ):
            loss, _ = m.loss(idx_s, weight, think, None, None, p_seq=0.5, p_think=0.0, rest=True)
        loss.backward()
        assert torch.isfinite(loss)
        assert m.vocab.grad is not None and m.vocab.grad.abs().sum().item() > 0
        assert m.word.weight.grad is not None and m.word.weight.grad.abs().sum().item() > 0
        if d_out:
            assert m.out_fc.weight.grad is not None and m.out_fc.weight.grad.abs().sum().item() > 0
            assert m.out_norm.w.grad is not None and m.out_norm.w.grad.abs().sum().item() > 0
            assert m.emb_out.weight.grad is not None and m.emb_out.weight.grad.abs().sum().item() > 0
        if out_bias:
            assert m.emb_bias.grad is not None and m.emb_bias.grad.abs().sum().item() > 0
            assert m.vocab_bias.grad is not None and m.vocab_bias.grad.abs().sum().item() > 0
        # Ensure standing cleanly restored model.out_bias / model.vectors
        assert m.vectors(read=False).shape[0] == m.c.vocab + 40
        if out_bias:
            assert m.out_bias().shape[0] == m.c.vocab + 40

    # 3. Optimizer bucketing (out_fc in Muon; vocab_bias in AdamW rest with 0 wd)
    a = SimpleNamespace(lr=1e-3, lr_adam=1e-3, wd=0.01, wd_muon=0.08, muon_fused=False, normuon=True, normuon_beta2=0.95, compile_muon=False, compile="off")
    _, opt_names, _, _ = TR.build_optimizer(m, a, "cpu")
    decay_ns, rest_ns = opt_names[0]
    muon_ns = opt_names[1][0]
    if d_out:
        assert "out_fc.weight" in muon_ns
        assert "out_norm.w" in rest_ns
        assert "emb_out.weight" in decay_ns
    if out_bias:
        assert "emb_bias" in rest_ns and "vocab_bias" in rest_ns
        assert "vocab_bias" not in decay_ns

    # 4. save / load + SWA save / load + grow round-trip
    with tempfile.TemporaryDirectory() as td:
        save(m, td)
        ck = torch.load(f"{td}/model.pt", map_location="cpu")
        vc = torch.load(f"{td}/vocab.pt", map_location="cpu")
        assert "vocab" not in ck["model"] and "vocab_in" not in ck["model"] and "vocab_bias" not in ck["model"]
        assert ("bias" in vc) == out_bias
        m2 = load(f"{td}/model.pt", "cpu")
        with torch.no_grad():
            assert torch.allclose(m.eval()(idx)[0], m2.eval()(idx)[0], atol=1e-6)

        swa_sum = {k: v.detach().cpu().float() for k, v in m.state_dict().items() if v.is_floating_point()}
        TR.save_swa(m, swa_sum, 1, f"{td}/swa")
        m3 = load(f"{td}/swa/model.pt", "cpu")
        with torch.no_grad():
            assert torch.allclose(m.eval()(idx)[0], m3.eval()(idx)[0], atol=1e-6)

    mg = grow(m.eval(), ["fresha", "freshb"], like=10)
    assert len(mg.tok) == 42 and mg.vocab.shape[0] == 42
    if out_bias:
        assert mg.vocab_bias.shape == (42,)
        assert torch.allclose(mg.vocab_bias[-2:], m.vocab_bias[-10:].mean().expand(2))


def test_zbias_zero_mean_centering():
    m = SLM(_tiny_cfg())
    for mod in m.modules():
        if hasattr(mod, "router_bias"):
            mod._moe_load.copy_(torch.tensor([1.0, 1.0, 1.0, 100.0]))
    for _ in range(50):
        m.update_moe_biases(0.1)
        for mod in m.modules():
            if hasattr(mod, "router_bias"):
                mod._moe_load.copy_(torch.tensor([1.0, 1.0, 1.0, 100.0]))
    for mod in m.modules():
        if hasattr(mod, "router_bias"):
            assert abs(float(mod.router_bias.mean())) < 0.1
            assert float(mod.router_bias.max()) < 1.0
