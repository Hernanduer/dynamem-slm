"""Unit tests for next-pretrain architecture upgrades (N660 MoE stability + N649 SpellEncoder slot pooling)."""
import tempfile
from pathlib import Path

import pytest
import torch

from slm.layers import Block, MoEMLP
from slm.model import SLM, Config, SpellEncoder, grow, load, save
from slm.swap import draw, standing
from slm.tok import VOCAB, Vocab


def _tiny_cfg(**kw):
    base = dict(
        d=64, n_head=4, head=16, kv_heads=2, mlp=128, n_pre=1, n_loop=2, coda=1,
        coda_n_head=4, coda_kv_heads=2, coda_mlp=128, max_loops=4, chunk=16,
        dk=32, dv=16, expand=64, active=8, qk_norm=True, relu2=True,
        fed_once=True, mem_gate=True, feed=True, point=16, ahead=True,
        nowhere=True, after_spot=True,
        moe_experts=4, moe_top_k=2, moe_dim=64, moe_shared=64, moe_loop=True,
        loop_split_gates=16, sg_pre_norm=True, moe_center_logits=True,
    )
    base.update(kw)
    return Config(**base)


def test_sg_pre_norm_bounds_moe_input_and_preserves_residual():
    torch.manual_seed(1)
    c_old = _tiny_cfg(sg_pre_norm=False)
    c_new = _tiny_cfg(sg_pre_norm=True)
    b_old = Block(c_old, group="loop", use_moe=True, split_gates=16).eval()
    b_new = Block(c_new, group="loop", use_moe=True, split_gates=16).eval()
    b_new.load_state_dict(b_old.state_dict())

    x = torch.randn(2, 16, 64)
    sg_zero = torch.zeros_like(x)
    sg_big = torch.full_like(x, 4.0)  # max SplitCondGates cap

    # Exact identity when sg_m == 0
    with torch.no_grad():
        assert torch.allclose(b_old.mlp(x, sg_m=sg_zero), b_new.mlp(x, sg_m=sg_zero), atol=1e-6)

    # Capture |xn| entering MoE under max-cap sg_m = 4.0
    norms = {}
    for name, blk in (("old", b_old), ("new", b_new)):
        seen = []
        h = blk.moe.register_forward_hook(lambda _m, inp, _o, s=seen: s.append(inp[0].norm(dim=-1).mean().item()))
        with torch.no_grad():
            blk.mlp(x, sg_m=sg_big)
        h.remove()
        norms[name] = seen[0]
    # Old post-norm blows up |xn| to ~32+ (`sqrt(64) * 4`), new pre-norm stays tightly bounded at `~sqrt(64) = 8.0`!
    assert norms["old"] > 25.0
    assert 6.0 <= norms["new"] <= 10.0

    # Verify Block.finish matches Block.mlp when att=0
    att_z = torch.zeros(2, 4, 16, 16)
    with torch.no_grad():
        y_fin = b_new.finish(x, att_z, sg_m=sg_big)
        y_mlp = b_new.mlp(x, sg_m=sg_big)
    assert torch.allclose(y_fin, y_mlp, atol=1e-6)


def test_moe_center_logits_shift_invariance_and_no_dead_top_w():
    torch.manual_seed(2)
    m_old = MoEMLP(64, n_experts=8, top_k=2, expert_dim=64, shared_dim=64, center_logits=False).eval()
    m_new = MoEMLP(64, n_experts=8, top_k=2, expert_dim=64, shared_dim=64, center_logits=True).eval()
    m_new.load_state_dict(m_old.state_dict())

    # Inject a huge negative shift across all router weights for a positive-mean input
    x = torch.randn(32, 64) + 1.0
    with torch.no_grad():
        m_old.router.weight.sub_(0.5)
        m_new.router.weight.sub_(0.5)
        lg = m_new.router(x)
        # Raw logits are deeply negative (<-25 -> sigmoid < 1e-11 -> dead top_w without centering)
        assert lg.max(dim=-1).values.mean().item() < -15.0
        lg_c = lg - lg.mean(dim=-1, keepdim=True)
        sc_c = torch.sigmoid(lg_c)
        ti = (sc_c + m_new.router_bias).topk(2, dim=-1).indices
        tw_sum = sc_c.gather(-1, ti).sum(dim=-1)
        assert tw_sum.min().item() > 0.5  # impossible to collapse to dead_tw < 1e-6!

    # Adding a constant shift to every row of router.weight must leave centered MoEMLP output & grad invariant
    x_g = torch.randn(16, 64, requires_grad=True)
    y1 = m_new(x_g)
    g_out = torch.randn_like(y1)
    y1.backward(g_out)
    gx1 = x_g.grad.clone()
    gw1 = m_new.router.weight.grad.clone()

    # Exact shift invariance: add identical vector v to every expert's router row -> adds constant (x @ v) to all E logits
    v = torch.randn(1, 64) * 5.0
    with torch.no_grad():
        m_new.router.weight.add_(v)
    m_new.zero_grad()
    x_g2 = x_g.detach().clone().requires_grad_(True)
    y2 = m_new(x_g2)
    y2.backward(g_out)
    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gx1, x_g2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gw1, m_new.router.weight.grad, atol=1e-5, rtol=1e-4)
    # Row-sum of router weight grad must be 0 (exact Jacobian of mean-centering)
    assert m_new.router.weight.grad.sum(dim=0).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_center_logits_triton_cuda_fwd_bwd_parity():
    from slm.moe_kernel import moe_routed_top2_relu2
    dev = torch.device("cuda")
    torch.manual_seed(3)
    N, D, E, DE = 128, 64, 8, 64
    x = torch.randn(N, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    logits = (torch.randn(N, E, device=dev, dtype=torch.bfloat16) - 20.0).requires_grad_(True)
    bias = torch.randn(E, device=dev, dtype=torch.float32) * 0.05
    y_sh = torch.randn(N, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_fc = (torch.randn(E, D, DE, device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    w_out = (torch.randn(E, DE, D, device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    go = torch.randn(N, D, device=dev, dtype=torch.bfloat16)

    y_tri, _ = moe_routed_top2_relu2(x, logits, bias, y_sh, w_fc, w_out, E, center_logits=True)
    y_tri.backward(go)

    # Eager reference in fp32/bf16
    x_r = x.detach().clone().requires_grad_(True)
    l_r = logits.detach().clone().requires_grad_(True)
    sh_r = y_sh.detach().clone().requires_grad_(True)
    wf_r = w_fc.detach().clone().requires_grad_(True)
    wo_r = w_out.detach().clone().requires_grad_(True)
    lg = l_r.float()
    lg = lg - lg.mean(dim=-1, keepdim=True)
    sc = torch.sigmoid(lg)
    sel = sc + bias
    i0 = sel.argmax(-1, keepdim=True)
    i1 = sel.scatter(-1, i0, float("-inf")).argmax(-1, keepdim=True)
    ti = torch.cat((i0, i1), -1)
    tw = sc.gather(-1, ti)
    tw = (tw / tw.sum(-1, keepdim=True).clamp(min=1e-6)).to(x_r.dtype)
    y_r = sh_r.clone()
    for e in range(E):
        for k in range(2):
            m = ti[:, k] == e
            if m.any():
                h = torch.relu(x_r[m] @ wf_r[e].to(x_r.dtype)).square()
                y_r[m] = y_r[m] + tw[m, k:k + 1] * (h @ wo_r[e].to(x_r.dtype))
    y_r.backward(go)

    for a, b in (
        (y_tri, y_r),
        (logits.grad, l_r.grad),
        (x.grad, x_r.grad),
        (w_fc.grad, wf_r.grad),
        (w_out.grad, wo_r.grad),
    ):
        af, bf = a.float(), b.float()
        rel_max = (af - bf).abs().max().item() / max(1e-6, bf.abs().max().item())
        assert rel_max < 1.5e-2, f"rel_max={rel_max}"
        assert torch.nn.functional.cosine_similarity(af.reshape(-1), bf.reshape(-1), dim=0).item() > 0.9999
    # Centered router Jacobian projects out the all-ones vector (within bf16 quantization)
    assert logits.grad.float().sum(dim=-1).abs().max().item() < 2e-2


def test_spell_encoder_slot_pooling_weights_parity_and_swap():
    # 1) Slot weight partition-of-unity across lengths 0..20
    lens = torch.tensor([0, 1, 2, 4, 8, 13, 20], dtype=torch.long)
    sw = SpellEncoder.make_slot_weights(lens, SpellEncoder.MAX_LEN, 4)
    assert sw.shape == (len(lens), SpellEncoder.MAX_LEN, 4)
    for idx_i, L in enumerate(lens.tolist()):
        if L > 0:
            row_sums = sw[idx_i, :L].sum(dim=-1)
            assert torch.allclose(row_sums, torch.ones(L), atol=1e-6)
        if L < SpellEncoder.MAX_LEN:
            assert sw[idx_i, L:].abs().max().item() == 0.0
        if L >= 4:
            # All 4 slots actively populated for any word of length >= 4
            assert (sw[idx_i].sum(dim=0) > 0).all()

    # 2) Full SLM integration: long middle-letter anagram contrast, swap parity, save/load, grow
    words = [
        "bouquets", "boquuets", "conventions", "covnentions",
        "licensee", "lincsee", "rotunda", "rontoda",
        "eiffel", "feemis", "a", "supercalifragilisticexpialidocious",
    ]
    tok = Vocab(words)
    torch.manual_seed(17)
    cfg = _tiny_cfg(
        words=len(tok), dw=64, small_emb=True, in_proj=True, untied_vocab=True,
        id_dim=16, id_scale=1.0, spell_dim=32, spell_out=True, spell_slots=4,
    )
    m = SLM(cfg).eval()
    m.tok = tok
    feat = m._spell_features()
    assert feat.shape == (len(tok), 32 * 4 + SpellEncoder.CHAR_DIM + SpellEncoder.LEN_DIM + SpellEncoder.WS_DIM)
    assert torch.isfinite(feat).all()
    for a, b in ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)):
        assert not torch.allclose(feat[a], feat[b], atol=1e-3)

    # Swap training (standing) exact idea parity + finite grads on all spell params
    m.train()
    idx = torch.tensor([[VOCAB + (i % len(tok)) for i in range(16)]], dtype=torch.long)
    mask = torch.zeros_like(idx, dtype=torch.float32)
    mask[:, 8:] = 1.0
    think = torch.zeros_like(idx, dtype=torch.bool)
    gen = torch.Generator().manual_seed(99)
    plan = draw(idx, mask > 0, None, None, None, len(tok), 4, 1.0, 1.0, gen, cfg.dw - cfg.id_dim, True, cfg.id_dim)
    _sp_out = m.spell_delta(read=False, rows=plan.words)
    _sp_in = m.spell_delta(read=True, rows=plan.words)
    with standing(m, plan.rows(m.vocab, m.id_scale, extra=_sp_out), plan.rows(m.vocab_in, m.id_scale, extra=_sp_in)):
        vecs_in = m.vectors(read=True)
        for k in range(len(plan.words)):
            wi = int(plan.words[k].item())
            assert torch.allclose(vecs_in[VOCAB + len(tok) + k, :-cfg.id_dim], vecs_in[VOCAB + wi, :-cfg.id_dim], atol=1e-5)
        loss, _ = m.loss(plan.remap(idx), mask, think)
    loss.backward()
    for name, p in m.named_parameters():
        if name.startswith("spell."):
            assert p.grad is not None and p.grad.abs().sum().item() > 0

    # Save/load round-trip + forward vs prefill+step parity + grow()
    m.eval()
    with torch.no_grad():
        lg_f, _ = m(idx, overlay=True)
        st = m.init_state(1, idx.device)
        m.prefill(idx[:, :-1], st)
        lg_s = m.step(idx[:, -1], st)
        assert torch.allclose(lg_f[0, -1], lg_s[0], atol=1e-4, rtol=1e-4)
    with tempfile.TemporaryDirectory() as td:
        save(m, td)
        ck = torch.load(Path(td) / "model.pt", map_location="cpu")
        assert ck["cfg"]["spell_slots"] == 4
        assert ck["cfg"]["sg_pre_norm"] is True
        assert ck["cfg"]["moe_center_logits"] is True
        assert "_word_slot_w" not in ck["model"]
        m2 = load(str(Path(td) / "model.pt"), device="cpu")
        with torch.no_grad():
            lg_2, _ = m2(idx, overlay=True)
        assert torch.allclose(lg_f, lg_2, atol=1e-6)
    m_g = grow(m, ["intervention", "intervetnion"], like=4, noise=0.1)
    assert m_g._word_slot_w.shape == (len(tok) + 2, SpellEncoder.MAX_LEN, 4)
    fg = m_g._spell_features()
    assert not torch.allclose(fg[-2], fg[-1], atol=1e-3)
