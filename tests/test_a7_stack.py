"""Integration tests for the combined A7 stack (perf-r5 + 8h@128 + zbias + d_out=768 + out_bias +
OOW fixes [dv=256, retro_write_cost, lex_eta_min] + 768@top2 MoE + atomic-free D320 SpellEncoder)."""
from pathlib import Path
import tempfile
import torch
import torch.nn.functional as F
import pytest

from slm.model import Config, SLM, SpellEncoder, load, save
from slm.layers import MoEMLP
from slm.swap import draw, standing
from slm.tok import VOCAB, Vocab


def _tiny_a7_cfg(vocab, moe_experts=6):
    return Config(
        d=64, n_head=2, head=32, kv_heads=1,
        coda=1, coda_n_head=2, coda_kv_heads=1,
        n_pre=2, n_loop=1, max_loops=3, cap=4, chunk=16,
        mlp=128, loop_mlp=128, coda_mlp=128, relu2=True, qk_norm=True,
        words=len(vocab), dw=64, id_dim=16, small_emb=True, in_proj=True, untied_vocab=True,
        d_out=96, out_bias=True,
        spell_dim=32, spell_out=True,
        expand=64, active=8, dk=32, dv=48, no_m=True,
        mem_pre_loop=True, mem_gate=True, fed_once=True,
        retro_bind=16, retro_heads=2, mem_read_heads=2,
        lex_ent=64, lex_eta_min=0.25,
        block_attn_res=True,
        moe_experts=moe_experts, moe_top_k=2, moe_dim=64, moe_shared=64,
        slots=2, feed=True, point=16, ahead=True, nowhere=True,
    )


def test_spell_encoder_gemm_exact_parity_vs_conv1d():
    """Verify fast zero-atomic GEMM SpellEncoder matches eager Conv1d + nn.Embedding forward & backward."""
    torch.manual_seed(7)
    vocab = Vocab(["strawberry", "apple", "banana", "xyz", "ing", "the", "a", "supercalifragilisticexpialidocious"])
    cfg = Config(
        d=32, n_head=2, head=16, kv_heads=1, n_pre=1, n_loop=1, max_loops=2, chunk=16,
        mlp=64, words=len(vocab), dw=32, id_dim=8, small_emb=True, in_proj=True, untied_vocab=True,
        d_out=48, spell_dim=32, spell_out=True,
    )
    m = SLM(cfg)
    m.tok = vocab
    sp = m.spell

    # Reference naive computation (exact E319 math)
    def ref_features():
        e = sp.byte_emb(m.word_bytes)
        mk = m.word_mask.to(e.dtype).unsqueeze(-1)
        pf = sp.pos_fwd.to(e.dtype).unsqueeze(0)
        pb = sp.pos_bwd[m.word_bwd].to(e.dtype)
        inv_s = sp.MAX_LEN ** -0.5
        bag = (e * mk).sum(dim=1) * inv_s
        z = (e * (1.0 + pf + pb) + pf + pb) * mk
        h = F.relu(sp.conv(z.transpose(1, 2)).transpose(1, 2)).square()
        pos = (h * mk.to(h.dtype)).sum(dim=1) * inv_s
        lf = sp.len_emb(m.word_lens).to(e.dtype)
        wf = sp.ws_emb(m.word_ws).to(e.dtype)
        return sp.feat_norm(torch.cat((pos.to(e.dtype), bag, lf, wf), dim=-1))

    g_out = torch.randn(len(vocab), sp.proj_in.in_features)
    y_ref = ref_features()
    (y_ref * g_out).sum().backward()
    grads_ref = {k: p.grad.clone() for k, p in sp.named_parameters() if p.grad is not None}

    sp.zero_grad(set_to_none=True)
    y_fast = m._spell_features()
    (y_fast * g_out).sum().backward()
    grads_fast = {k: p.grad.clone() for k, p in sp.named_parameters() if p.grad is not None}

    assert (y_fast - y_ref).abs().max().item() < 1e-5
    assert set(grads_fast) == set(grads_ref)
    for k in grads_ref:
        diff = (grads_fast[k] - grads_ref[k]).abs().max().item()
        assert diff < 1e-4, f"grad mismatch on {k}: {diff}"


@pytest.mark.parametrize("moe_experts", [6, 8])
def test_a7_combined_loss_swap_zbias_decode_save_load(moe_experts):
    """All A7 features composed: loss+swap backward, zbias mean-0, prefill+step parity, save/load."""
    torch.manual_seed(11 + moe_experts)
    words = [f"word{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(40)]
    vocab = Vocab(words)
    cfg = _tiny_a7_cfg(vocab, moe_experts=moe_experts)
    m = SLM(cfg)
    m.tok = vocab

    # Shapes compose cleanly: vocab_in is dw-id_dim, vocab is d_out-id_dim
    assert m.vocab_in.shape == (len(vocab), cfg.dw - cfg.id_dim)
    assert m.vocab.shape == (len(vocab), cfg.d_out - cfg.id_dim)
    assert m.spell.proj_in.out_features == cfg.dw - cfg.id_dim
    assert m.spell.proj_out.out_features == cfg.d_out - cfg.id_dim
    assert m.vocab_bias.shape == (len(vocab),)

    # Forward + swap + loss + backward (all A7 losses active)
    B, T = 2, 32
    idx = torch.randint(VOCAB, VOCAB + len(vocab), (B, T))
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, T // 2:] = True
    weight = torch.where(mask, 1.0, 0.1)
    think = F.pad(mask[:, 1:], (0, 1))
    gen = torch.Generator().manual_seed(42)
    plan = draw(idx, mask, None, None, None, len(vocab), 8, 1.0, 1.0, gen, cfg.dw - cfg.id_dim, True, cfg.id_dim)
    idx_s = plan.remap(idx)
    sp_out = m.spell_delta(read=False, rows=plan.words)
    sp_in = m.spell_delta(read=True, rows=plan.words)
    with standing(m, plan.rows(m.vocab, m.id_scale, extra=sp_out),
                  plan.rows(m.vocab_in, m.id_scale, extra=sp_in),
                  bias_rows=m.vocab_bias[plan.words]):
        loss, stats = m.loss(
            idx_s, weight, think, None, None, 1.0, 0.25,
            retro_write_cost=0.02, retro_write_target=0.05,
        )
    assert torch.isfinite(loss)
    loss.backward()

    # Key A7 parameters must all receive finite gradients
    must_grad = (
        "out_fc.weight", "out_norm.w", "emb_out.weight", "emb_bias", "vocab_bias",
        "spell.proj_in.weight", "spell.proj_out.weight", "spell.scale_in", "spell.scale_out",
        "spell.byte_emb.weight", "spell.pos_fwd", "spell.pos_bwd", "spell.conv.weight",
        "spell.len_emb.weight", "spell.ws_emb.weight",
    )
    pmap = dict(m.named_parameters())
    for k in must_grad:
        assert pmap[k].grad is not None and torch.isfinite(pmap[k].grad).all(), f"bad grad on {k}"
        assert pmap[k].grad.abs().sum().item() > 0, f"zero grad on {k}"

    # Zero-mean router_bias centering for both E=6 and E=8
    m.update_moe_biases(rate=0.05)
    for mod in m.modules():
        if isinstance(mod, MoEMLP):
            assert abs(mod.router_bias.mean().item()) < 1e-6

    # Eval forward == step-by-step & prefill + step parity
    m.eval()
    with torch.no_grad():
        x_eval = idx[:, :16]
        lg_full, _ = m(x_eval, overlay=True, thr=0.5)
        st = m.init_state(B, x_eval.device)
        step_logits = [m.step(x_eval[:, t], st, overlay=True, thr=0.5, head=True) for t in range(x_eval.shape[1])]
        lg_step = torch.stack(step_logits, 1)
        assert (lg_full - lg_step).abs().max().item() < 1e-4

        st2 = m.init_state(B, x_eval.device)
        m.prefill(x_eval[:, :-1], st2)
        lg_last = m.step(x_eval[:, -1], st2, overlay=True, thr=0.5, head=True)
        assert (lg_full[:, -1] - lg_last).abs().max().item() < 1e-4

        # Save / load round-trip exact parity
        with tempfile.TemporaryDirectory() as td:
            save(m, td)
            m2 = load(str(Path(td) / "model.pt"))
            assert m2.n_params() == m.n_params()
            lg_rt, _ = m2(x_eval, overlay=True, thr=0.5)
            assert (lg_rt - lg_full).abs().max().item() < 1e-5


def test_triton_muon_bumps_version_and_refreshes_moe_cache():
    """Regression test: raw Triton in-place updates in Muon must bump PyTorch `_version` counters
    so `_version`-stamped BF16 caches (`MoEMLP._w_fc_cast/_w_out_cast`, `Block._qkva_cache`, etc.)
    never serve stale weights across optimizer steps."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton Muon version-counter regression test")
    from slm.layers import MoEMLP
    import train as tr

    torch.manual_seed(7)
    vocab = _make_test_vocab() if "_make_test_vocab" in globals() else Vocab(["cat", "dog", "hat", "sun"])
    cfg = _tiny_a7_cfg(vocab, moe_experts=6)
    m = SLM(cfg).cuda().train()
    m.tok = vocab
    moes = [mod for mod in m.modules() if isinstance(mod, MoEMLP)]
    assert moes, "expected at least one MoEMLP layer"
    muon_ps = [p for n, p in m.named_parameters() if p.ndim in (2, 3) and not n.startswith(("emb", "vocab", "word", "spell", "mem.M"))]
    opt = tr.Muon(muon_ps, lr=1e-2, weight_decay=0.01, normuon=True, normuon_beta2=0.95, use_triton=True)
    assert opt.use_triton, "expected Triton Muon path active on CUDA"

    # Populate BF16 MoE shadow caches at step 0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        m._sync_moe_casts(torch.device("cuda"))
    m0 = moes[0]
    assert m0._w_fc_cast is not None and m0._w_out_cast is not None
    v_fc_0, v_out_0 = m0.w_fc._version, m0.w_out._version
    v_qkv_0 = m.pre[0].qkv.weight._version
    cast_fc_0 = m0._w_fc_cast.clone()
    cast_out_0 = m0._w_out_cast.clone()

    # Step Triton Muon with non-zero gradients
    for p in muon_ps:
        p.grad = torch.randn_like(p) * 0.1
    opt.step()

    assert m0.w_fc._version > v_fc_0, f"w_fc._version stuck at {m0.w_fc._version}"
    assert m0.w_out._version > v_out_0, f"w_out._version stuck at {m0.w_out._version}"
    assert m.pre[0].qkv.weight._version > v_qkv_0, f"qkv._version stuck at {m.pre[0].qkv.weight._version}"

    # Refresh BF16 shadow caches and confirm they match the updated FP32 weights (not stale step-0 weights)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        m._sync_moe_casts(torch.device("cuda"))
    assert torch.equal(m0._w_fc_cast, m0.w_fc.bfloat16()), "BF16 w_fc cache is stale after Triton Muon step!"
    assert torch.equal(m0._w_out_cast, m0.w_out.bfloat16()), "BF16 w_out cache is stale after Triton Muon step!"
    assert not torch.equal(m0._w_fc_cast, cast_fc_0), "BF16 w_fc cache did not change!"
    assert not torch.equal(m0._w_out_cast, cast_out_0), "BF16 w_out cache did not change!"


def _tiny_a7_loop3_cfg(vocab, *, loop_mid_mlp_only=False, loop0_frozen_kv=False, loop_deep_experts=0, loop_deep_from=3):
    return Config(
        d=64, n_head=2, head=32, kv_heads=1,
        coda=2, coda_n_head=2, coda_kv_heads=1,
        n_pre=2, n_loop=3, max_loops=3, cap=6, chunk=16,
        mlp=128, loop_mlp=128, coda_mlp=128, relu2=True, qk_norm=True,
        words=len(vocab), dw=64, id_dim=16, small_emb=True, in_proj=True, untied_vocab=True,
        d_out=96, out_bias=True,
        spell_dim=32, spell_out=True,
        expand=64, active=8, dk=32, dv=48, no_m=True,
        mem_pre_loop=True, mem_gate=True, fed_once=True,
        anchor=True, lanes=4, lane_k=2, simple_hc=True,
        pass_attn=16, pass_attn_heads=2, loopback=True,
        step_gate=16, step_gate_dx=True, attn_gate=True, v_res=True,
        loop_mid_kv=True, pre_canon=True,
        retro_bind=16, retro_heads=1, mem_read_heads=2,
        lex_ent=64, lex_eta_min=0.25,
        block_attn_res=True,
        moe_experts=8, moe_top_k=2, moe_dim=64, moe_shared=64, moe_loop=True,
        loop_split_gates=16,
        loop_mid_mlp_only=loop_mid_mlp_only,
        loop0_frozen_kv=loop0_frozen_kv,
        loop_deep_experts=loop_deep_experts,
        loop_deep_from=loop_deep_from,
        slots=2, feed=True, point=16, ahead=True, nowhere=True,
    )


def _alpha_vocab(n=32):
    return Vocab([f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(n)])


def test_idea1_kv_batch_factored_exact_parity():
    """Idea 1: factored loop[0] KV projection matches naive (x_s + lift) forward & backward."""
    torch.manual_seed(17)
    vocab = _alpha_vocab(16)
    cfg = _tiny_a7_loop3_cfg(vocab)
    m = SLM(cfg)
    blk = m.loop[0]
    U, S = 24, 5
    x_s = torch.randn(U, cfg.d, requires_grad=True)
    lifts = torch.randn(S, cfg.d, requires_grad=True)
    from slm.layers import rope
    cis = rope(0, U, cfg.hd, x_s.device)
    v0 = torch.randn(1, blk.g, U, cfg.hd, requires_grad=True)

    y_ref = blk.kv(x_s[None] + lifts[:, None], cis, v0)
    g = torch.randn_like(y_ref)
    dx_r, dl_r, dv_r = torch.autograd.grad(y_ref, (x_s, lifts, v0), g)

    y_fac = blk.kv_batch_factored(x_s, lifts, cis, v0)
    dx_f, dl_f, dv_f = torch.autograd.grad(y_fac, (x_s, lifts, v0), g)

    assert (y_fac - y_ref).abs().max().item() < 1e-5
    assert (dx_f - dx_r).abs().max().item() < 1e-4
    assert (dl_f - dl_r).abs().max().item() < 1e-4
    assert (dv_f - dv_r).abs().max().item() < 1e-5


def test_idea2_loop_mid_mlp_only_parity_across_paths():
    """Idea 2: loop[1] full Attn+MoE on pass 0, MLP-only on passes r >= 1; exact parity across
    dense, thin_mlp, rows, beyond (r >= max_loops), step, prefill+step, and save/load."""
    torch.manual_seed(23)
    vocab = _alpha_vocab(32)
    cfg = _tiny_a7_loop3_cfg(vocab, loop_mid_mlp_only=True)
    m = SLM(cfg)
    m.tok = vocab
    assert m.loop[1].sg.mlp_only and not m.loop[0].sg.mlp_only and not m.loop[2].sg.mlp_only

    B, T = 2, 32
    idx = torch.randint(VOCAB, VOCAB + len(vocab), (B, T))
    # Force multi-pass AND deep passes (r >= 3) during eval parity
    with torch.no_grad():
        m.halt.bias.fill_(-5.0)
        m.says.bias.fill_(2.0)
    m.eval()
    with torch.no_grad():
        # Dense reference (alone=0, thin_fed=False)
        m.alone = m.alone_fed = 0.0
        m.thin_fed = False
        m.thin_mlp = False
        lg_dense, _ = m(idx, overlay=True, thr=0.5)

        # Thin + thin_mlp path
        m.thin_fed = True
        m.thin_mlp = True
        lg_thin, _ = m(idx, overlay=True, thr=0.5)
        assert (lg_thin - lg_dense).abs().max().item() < 1e-4

        # Rows path (alone=1.0)
        m.alone = 1.0
        lg_rows, _ = m(idx, overlay=True, thr=0.5)
        assert (lg_rows - lg_dense).abs().max().item() < 1e-4

        # Step-by-step decode (runs r=0..5 including r >= max_loops deep overlay!)
        m.alone = 1 / 32
        st = m.init_state(B, idx.device)
        lg_step = torch.stack([m.step(idx[:, t], st, overlay=True, thr=0.5, head=True) for t in range(T)], 1)
        assert (lg_step - lg_dense).abs().max().item() < 1e-4

        # Prefill + step parity: prompt tokens before <asst> run pass 0, then <asst> + reply run multi-pass!
        from slm.tok import ASST, USER
        idx_p = idx.clone()
        idx_p[:, 0] = USER
        idx_p[:, 15] = ASST
        lg_ref_p, _ = m(idx_p, overlay=True, thr=0.5)
        st2 = m.init_state(B, idx.device)
        m.prefill(idx_p[:, :15], st2)
        lg_p15 = m.step(idx_p[:, 15], st2, overlay=True, thr=0.5, head=True)
        lg_p16 = m.step(idx_p[:, 16], st2, overlay=True, thr=0.5, head=True)
        assert (lg_p15 - lg_ref_p[:, 15]).abs().max().item() < 1e-4
        assert (lg_p16 - lg_ref_p[:, 16]).abs().max().item() < 1e-4

        # Save/load round-trip
        with tempfile.TemporaryDirectory() as td:
            save(m, td)
            m2 = load(str(Path(td) / "model.pt"))
            assert m2.c.loop_mid_mlp_only is True
            assert m2.n_params() == m.n_params()
            lg_rt, _ = m2(idx, overlay=True, thr=0.5)
            assert (lg_rt - lg_dense).abs().max().item() < 1e-5


def test_idea3_loop_deep_experts_routing_grads_and_parity():
    """Idea 3: 2 dedicated deep experts per loop layer activated from r >= loop_deep_from alongside shared
    with learned 2-way mixing; 0 extra weights, zero deep grad when r < loop_deep_from, Muon coverage,
    and exact forward == step parity."""
    import train as tr
    torch.manual_seed(31)
    vocab = _alpha_vocab(32)
    cfg_base = _tiny_a7_loop3_cfg(vocab, loop_deep_experts=0)
    cfg_deep = _tiny_a7_loop3_cfg(vocab, loop_deep_experts=2, loop_deep_from=3)
    m_base = SLM(cfg_base)
    m_deep = SLM(cfg_deep)
    m_deep.tok = vocab

    # Exact zero extra base weights!
    assert m_deep.n_params() == m_base.n_params()
    for blk in m_deep.loop:
        assert blk.moe.n_experts == 6 and blk.moe.deep_experts == 2 and blk.moe.router.out_features == 8
        assert blk.moe.w_fc.shape == (6, cfg_deep.d, cfg_deep.moe_dim)
        assert blk.moe.w_fc_deep.shape == (2, cfg_deep.d, cfg_deep.moe_dim)
    for blk in (*m_deep.pre[1:], *m_deep.coda):
        assert blk.moe.n_experts == 8 and blk.moe.deep_experts == 0

    # MUON regex must match both general and deep 3D expert tensors
    for name, p in m_deep.named_parameters():
        if name.endswith(("moe.w_fc_deep", "moe.w_out_deep")):
            assert tr.MUON.fullmatch(name), f"MUON regex missed {name}"

    # 1. Shallow-only forward (cap=3, max r=2 < loop_deep_from=3): deep experts MUST receive grad=None
    B, T = 2, 32
    idx = torch.randint(VOCAB, VOCAB + len(vocab), (B, T))
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, T // 2:] = True
    weight = torch.where(mask, 1.0, 0.1)
    think = F.pad(mask[:, 1:], (0, 1))
    m_deep.train()
    m_deep.zero_grad(set_to_none=True)
    loss_sh, _ = m_deep.loss(idx, weight, think, None, None, 1.0, 0.5, rest=True)
    loss_sh.backward()
    for li, blk in enumerate(m_deep.loop):
        assert blk.moe.w_fc.grad is not None and blk.moe.w_fc.grad.abs().sum().item() > 0
        assert blk.moe.w_fc_deep.grad is None, f"loop.{li}.moe.w_fc_deep got grad on shallow-only batch!"
        assert blk.moe.w_out_deep.grad is None

    # 2. Deep-chain forward (thoughts forcing passes r=3,4 >= loop_deep_from=3): deep experts & router[6:] MUST get grads
    thoughts = torch.full((B, 5, cfg_deep.slots, T), -1, dtype=torch.long)
    thoughts[0, :4, 0, T // 2 + 2] = VOCAB + 3
    far = torch.tensor([[0, T // 2 + 2]], dtype=torch.long)
    m_deep.zero_grad(set_to_none=True)
    loss_dp, _ = m_deep.loss(idx, weight, think, None, None, 1.0, 0.5, thoughts=thoughts, far=far)
    assert torch.isfinite(loss_dp)
    loss_dp.backward()
    for li, blk in enumerate(m_deep.loop):
        assert blk.moe.w_fc_deep.grad is not None and blk.moe.w_fc_deep.grad.abs().sum().item() > 0, f"no deep grad on loop.{li}"
        assert blk.moe.w_out_deep.grad is not None and blk.moe.w_out_deep.grad.abs().sum().item() > 0
        assert blk.moe.router.weight.grad[6:].abs().sum().item() > 0, f"no deep mixing router grad on loop.{li}"

    # Mixed E=8 (pre/coda) + E=6 (loop) bias update works cleanly
    m_deep.update_moe_biases(rate=0.05)
    for mod in m_deep.modules():
        if isinstance(mod, MoEMLP):
            assert abs(mod.router_bias.mean().item()) < 1e-6

    # Eval forward == step-by-step parity across BOTH r < 3 and r >= 3
    with torch.no_grad():
        m_deep.halt.bias.fill_(-5.0)
        m_deep.says.bias.fill_(2.0)
    m_deep.eval()
    with torch.no_grad():
        lg_full, _ = m_deep(idx, overlay=True, thr=0.5)
        st = m_deep.init_state(B, idx.device)
        lg_step = torch.stack([m_deep.step(idx[:, t], st, overlay=True, thr=0.5, head=True) for t in range(T)], 1)
        assert (lg_step - lg_full).abs().max().item() < 1e-4

        with tempfile.TemporaryDirectory() as td:
            save(m_deep, td)
            m2 = load(str(Path(td) / "model.pt"))
            assert m2.c.loop_deep_experts == 2 and m2.c.loop_deep_from == 3
            lg_rt, _ = m2(idx, overlay=True, thr=0.5)
            assert (lg_rt - lg_full).abs().max().item() < 1e-5


def test_ideas4_5_and_all5_composed():
    """Ideas 4+5 (unbiased 25% aux subsampling + sparse final coda[-1]) + all 5 ideas composed together."""
    torch.manual_seed(41)
    vocab = _alpha_vocab(32)
    cfg = _tiny_a7_loop3_cfg(vocab, loop_mid_mlp_only=True, loop_deep_experts=2, loop_deep_from=3)
    m = SLM(cfg)
    m.tok = vocab

    B, T = 2, 32
    idx = torch.randint(VOCAB, VOCAB + len(vocab), (B, T))
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, T - 6:] = True
    weight = torch.where(mask, 1.0, 0.1)
    think = F.pad(mask[:, 1:], (0, 1))
    thoughts = torch.full((B, 5, cfg.slots, T), -1, dtype=torch.long)
    thoughts[0, :4, 0, T - 4] = VOCAB + 5
    far = torch.tensor([[0, T - 4]], dtype=torch.long)

    # Sparse coda exact parity vs dense coda (with Ideas 1+2+3 active!)
    m.train()
    torch.manual_seed(99)
    m.zero_grad(set_to_none=True)
    l_dense, _ = m.loss(idx, weight, think, None, None, 1.0, 0.5, thoughts=thoughts, far=far, aux_sample=1.0, sparse_coda=False)
    l_dense.backward()
    g_dense = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    torch.manual_seed(99)
    m.zero_grad(set_to_none=True)
    l_sparse, _ = m.loss(idx, weight, think, None, None, 1.0, 0.5, thoughts=thoughts, far=far, aux_sample=1.0, sparse_coda=True)
    l_sparse.backward()
    g_sparse = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    assert abs(l_dense.item() - l_sparse.item()) < 1e-6
    assert set(g_dense) == set(g_sparse)
    max_gd = max((g_dense[k] - g_sparse[k]).abs().max().item() for k in g_dense)
    assert max_gd < 1e-5, f"sparse_coda grad diff {max_gd}"

    # Combined aux_sample=0.25 + sparse_coda=True finite loss & backward
    m.zero_grad(set_to_none=True)
    l_sub, _ = m.loss(idx, weight, think, None, None, 1.0, 0.5, thoughts=thoughts, far=far, aux_sample=0.25, sparse_coda=True)
    assert torch.isfinite(l_sub)
    l_sub.backward()


def test_next1_decode_kv_passes_factored_fp64_parity():
    """Next Test 1: Block.kv_passes_factored matches naive Block.kv across L=1, ragged L=1, and L>1 prefill in FP64,
    plus multi-chunk SLM prefill+step parity."""
    from slm.layers import rope
    from slm.tok import ASST, USER

    torch.manual_seed(51)
    vocab = _alpha_vocab(24)
    cfg = _tiny_a7_loop3_cfg(vocab)
    m = SLM(cfg).double().eval()
    m.tok = vocab
    blk = m.loop[0]

    B, S = 3, 4
    lifts = torch.randn(S, cfg.d, dtype=torch.float64)
    # 1a. L=1 uniform
    bx1 = torch.randn(B, 1, cfg.d, dtype=torch.float64)
    cis1 = rope(5, 1, cfg.hd, bx1.device).double()
    v0_1 = torch.randn(B, blk.g, 1, cfg.hd, dtype=torch.float64)
    ref1 = blk.kv((bx1[:, None] + lifts[None, :, None]).flatten(0, 1), cis1, v0=v0_1[:, None].expand(-1, S, -1, -1, -1).flatten(0, 1)).unflatten(0, (B, S))
    got1 = blk.kv_passes_factored(bx1, lifts, cis1, v0=v0_1)
    assert (got1 - ref1).abs().max().item() < 1e-12

    # 1b. L=1 ragged (B, 1, 1, 1, hd//2, 2) — exact shape from decode.py line 1466
    cis_rag = rope(0, 16, cfg.hd, bx1.device).double()[torch.tensor([2, 7, 13])][:, None]
    cis_rag_rep = cis_rag.repeat_interleave(S, dim=0)
    ref_rag = blk.kv((bx1[:, None] + lifts[None, :, None]).flatten(0, 1), cis_rag_rep, v0=v0_1[:, None].expand(-1, S, -1, -1, -1).flatten(0, 1)).unflatten(0, (B, S))
    got_rag = blk.kv_passes_factored(bx1, lifts, cis_rag, v0=v0_1)
    assert (got_rag - ref_rag).abs().max().item() < 1e-12

    # 1c. L=7 prefill
    L = 7
    bxL = torch.randn(B, L, cfg.d, dtype=torch.float64)
    cisL = rope(3, L, cfg.hd, bxL.device).double()
    v0_L = torch.randn(B, blk.g, L, cfg.hd, dtype=torch.float64)
    refL = blk.kv((bxL[:, None] + lifts[None, :, None]).flatten(0, 1), cisL, v0=v0_L[:, None].expand(-1, S, -1, -1, -1).flatten(0, 1)).unflatten(0, (B, S))
    gotL = blk.kv_passes_factored(bxL, lifts, cisL, v0=v0_L)
    assert (gotL - refL).abs().max().item() < 1e-12

    # 1d. Multi-chunk end-to-end prefill + step parity (T=48 = 3*C > 2*C=32)
    T = 48
    idx = torch.randint(VOCAB, VOCAB + len(vocab), (2, T))
    idx[:, 0] = USER
    idx[:, 20] = ASST
    with torch.no_grad():
        lg_full, _ = m(idx, overlay=True, thr=0.5)
        st = m.init_state(2, idx.device)
        m.prefill(idx[:, :20], st)
        lg_tail = torch.stack([m.step(idx[:, t], st, overlay=True, thr=0.5, head=True) for t in range(20, T)], dim=1)
        assert (lg_tail - lg_full[:, 20:]).abs().max().item() < 1e-11


def test_next2_factored_precompute_and_attn_thin_tail_fp64_parity():
    """Next Test 2: kv_precompute_base(..., passes=...) + attn_thin_tail(kv_lift=..., inv_rms=...) exact FP64 fwd+bwd parity."""
    from slm.layers import rope

    torch.manual_seed(61)
    vocab = _alpha_vocab(16)
    cfg = _tiny_a7_loop3_cfg(vocab)
    m = SLM(cfg).double()
    blk = m.loop[0]
    B, T, C, S = 2, 32, cfg.chunk, 4
    base_p0 = torch.randn(B, T, cfg.d, dtype=torch.float64, requires_grad=True)
    lifts = torch.randn(S, cfg.d, dtype=torch.float64, requires_grad=True)
    b = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    t = torch.tensor([3, 19, 2, 17, 29], dtype=torch.long)
    bk_m = torch.randn(len(b), cfg.d, dtype=torch.float64, requires_grad=True)
    v0 = torch.randn(B, blk.g, T, cfg.hd, dtype=torch.float64, requires_grad=True)
    sg_qkv = torch.randn(len(b), blk.qkv.out_features, dtype=torch.float64, requires_grad=True)
    cis = rope(0, T, cfg.hd, base_p0.device).double()

    kv0_lin, x0_sq, kv_lifts, inv_rms_all = blk.kv_precompute_base(base_p0, passes=lifts)
    assert kv_lifts.shape[0] == S and inv_rms_all.shape == (S, B, T)
    outs_fac, outs_ref = [], []
    for s in range(S):
        outs_fac.append(
            blk.attn_thin_tail(
                base_p0, cis, C, b, t, v0=v0, sg_qkv=sg_qkv,
                kv0_lin=kv0_lin, x0_sq=x0_sq, lift=lifts[s], bk_m=bk_m,
                kv_lift=kv_lifts[s], inv_rms=inv_rms_all[s],
            )
        )
        y_ref = base_p0.index_put((b, t), bk_m) + lifts[s]
        outs_ref.append(blk.attn_thin_tail(y_ref, cis, C, b, t, v0=v0, sg_qkv=sg_qkv))

    yf = torch.stack(outs_fac, 0)
    yr = torch.stack(outs_ref, 0)
    assert (yf - yr).abs().max().item() < 1e-12

    g = torch.randn_like(yf)
    targets = (base_p0, lifts, bk_m, v0, sg_qkv, blk.qkv.weight, blk.n1.w, blk.v_lam)
    gf = torch.autograd.grad(yf, targets, g)
    gr = torch.autograd.grad(yr, targets, g)
    for idx_t, (a_g, b_g) in enumerate(zip(gf, gr)):
        diff = (a_g - b_g).abs().max().item()
        assert diff < 1e-11, f"grad mismatch on target {idx_t}: {diff}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_next2_cuda_triton_kv_pack_factored_fwd_bwd(dtype):
    """CUDA-only Triton forward+backward parity for slm::kv_pack_factored_fwd/bwd (FP32 exact + BF16)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton kv_pack_factored test")
    from slm import kv_pack_kernel as kp
    from slm.layers import rope

    torch.manual_seed(63)
    B, T, g_kv, hd = 2, 64, 2, 64
    K = 11
    dev = torch.device("cuda")
    kv0_lin = torch.randn(B, T, 2 * g_kv * hd, device=dev, dtype=dtype, requires_grad=True)
    kv_lift = torch.randn(2 * g_kv * hd, device=dev, dtype=dtype, requires_grad=True)
    inv_rms = (torch.rand(B, T, device=dev, dtype=torch.float32) + 0.5).requires_grad_(True)
    b_idx = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], device=dev, dtype=torch.long)
    t_idx = torch.tensor([1, 7, 15, 31, 60, 0, 9, 22, 33, 47, 63], device=dev, dtype=torch.long)
    kv_act = torch.randn(K, 2 * g_kv * hd, device=dev, dtype=dtype, requires_grad=True)
    cis = rope(0, T, hd, dev)
    v0 = torch.randn(B, g_kv, T, hd, device=dev, dtype=dtype, requires_grad=True)
    v_lam = torch.full((g_kv,), 0.3, device=dev, dtype=torch.float32, requires_grad=True)
    qk_scale = torch.randn(hd, device=dev, dtype=torch.float32, requires_grad=True)

    # Reference PyTorch path (FP32 internal accumulation, matching kernel math)
    kv_lin_r = ((kv0_lin.float() + kv_lift.float()) * inv_rms[..., None]).reshape(B * T, 2 * g_kv * hd)
    kv_lin_r = kv_lin_r.index_put((b_idx * T + t_idx,), kv_act.float())
    kv_raw = kv_lin_r.view(B, T, 1, 2 * g_kv, hd)
    kf = F.rms_norm(kv_raw[..., :g_kv, :], (hd,), eps=1e-6) * qk_scale
    ka, kb = kf.unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = cis.unbind(-1)
    k_ref = torch.stack((ka * cos - kb * sin, ka * sin + kb * cos), -1).flatten(-2).to(dtype)[:, :, 0].transpose(1, 2)
    vr = kv_raw[:, :, 0, g_kv:].transpose(1, 2)
    v_ref = (vr + v_lam.view(1, g_kv, 1, 1) * (v0.float() - vr)).to(dtype)
    out_ref = torch.cat((k_ref, v_ref), dim=-1)

    out_tri = kp.kv_rope_vres_pack_factored(
        kv0_lin, kv_lift, inv_rms, kv_act, b_idx, t_idx, cis, B, T, g_kv, hd,
        gk=qk_scale, v0=v0, v_lam=v_lam,
    )
    fwd_tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert (out_tri.float() - out_ref.float()).abs().max().item() < fwd_tol

    go = torch.randn_like(out_ref)
    ts = (kv0_lin, kv_lift, inv_rms, kv_act, v0, v_lam, qk_scale)
    gr = torch.autograd.grad(out_ref, ts, go)
    gt = torch.autograd.grad(out_tri, ts, go)
    bwd_tol = 1e-4 if dtype == torch.float32 else 3e-2
    for i, (a_g, b_g) in enumerate(zip(gt, gr)):
        err = (a_g.float() - b_g.float()).abs().max().item()
        rel = err / (b_g.float().abs().max().item() + 1e-6)
        assert rel < bwd_tol, f"Triton kv_pack_factored bwd mismatch ({dtype}) on arg {i}: abs={err} rel={rel}"


@pytest.mark.parametrize("coda_ckpt", [False, True])
def test_next3_split_coda_kv_sparse_fp64_parity(coda_ckpt):
    """Next Test 3: split _coda_prefix_kv (+ _ckpt) + _coda_sparse_last matches dense _coda_kv in FP64 fwd+bwd."""
    from slm.layers import rope

    torch.manual_seed(71 + int(coda_ckpt))
    vocab = _alpha_vocab(24)
    cfg = _tiny_a7_loop3_cfg(vocab)
    m = SLM(cfg).double().train()
    m.coda_ckpt = coda_ckpt
    B, T = 2, 32
    x = torch.randn(B, T, cfg.d, dtype=torch.float64, requires_grad=True)
    cis = rope(0, T, cfg.hd, x.device).double()
    sup = torch.zeros(B, T, dtype=torch.bool)
    sup[0, [2, 11, 19, 30]] = True
    sup[1, [5, 16, 28]] = True
    sb, st = sup.nonzero(as_tuple=True)

    y_dense, _ = m._coda_kv(x, cis)
    y_dense_s = y_dense[sb, st]
    g = torch.randn_like(y_dense_s)
    params = [p for n, p in m.named_parameters() if n.startswith(("coda.", "coda_ar_q"))]
    gd = torch.autograd.grad(y_dense_s, [x, *params], g, allow_unused=True)

    y_sparse_s, _ = m._coda_kv_sparse(x, cis, sb, st)
    gs = torch.autograd.grad(y_sparse_s, [x, *params], g, allow_unused=True)

    assert (y_sparse_s - y_dense_s).abs().max().item() < 1e-12
    for i, (a_g, b_g) in enumerate(zip(gs, gd)):
        assert (a_g is None) == (b_g is None)
        if a_g is not None:
            diff = (a_g - b_g).abs().max().item()
            assert diff < 1e-11, f"coda sparse grad mismatch idx={i}: {diff}"


@pytest.mark.parametrize("loop_mid_mlp_only", [False, True])
def test_next4_loop0_frozen_kv_full_fp64_parity(loop_mid_mlp_only):
    """Next Test 4: Config.loop0_frozen_kv=True (+0w): exact FP64 parity across dense, thin_mlp, alone=1.0,
    split_rows, step (staggered shallow+deep halts), prefill+step (sparse_mid=False/True), train fwd+bwd, and save/load."""
    from slm.tok import ASST, USER

    torch.manual_seed(81 + int(loop_mid_mlp_only))
    vocab = _alpha_vocab(32)
    cfg_base = _tiny_a7_loop3_cfg(vocab, loop_mid_mlp_only=loop_mid_mlp_only, loop0_frozen_kv=False)
    cfg = _tiny_a7_loop3_cfg(vocab, loop_mid_mlp_only=loop_mid_mlp_only, loop0_frozen_kv=True)
    m_base = SLM(cfg_base)
    m = SLM(cfg).double()
    m.tok = vocab
    assert m.n_params() == m_base.n_params(), "loop0_frozen_kv must add 0 base weights"

    # Multi-chunk T=48 = 3*C > 2*C=32; mixed halting via varied halt bias/weights so tokens stop at different passes
    B, T = 2, 48
    idx = torch.randint(VOCAB, VOCAB + len(vocab), (B, T))
    idx[:, 0] = USER
    idx[:, 18] = ASST
    with torch.no_grad():
        m.halt.bias.fill_(-0.3)
        m.says.bias.fill_(0.5)

    m.eval()
    with torch.no_grad():
        # Dense reference
        m.alone = m.alone_fed = 0.0
        m.thin_fed = False
        m.thin_mlp = False
        lg_dense, _ = m(idx, overlay=True, thr=0.5)

        # Thin + thin_mlp
        m.thin_fed = True
        m.thin_mlp = True
        lg_thin, _ = m(idx, overlay=True, thr=0.5)
        assert (lg_thin - lg_dense).abs().max().item() < 1e-11

        # Rows path (alone=1.0 -> exercises _rows_pass with kv_mid propagation!)
        m.alone = 1.0
        lg_rows, _ = m(idx, overlay=True, thr=0.5)
        assert (lg_rows - lg_dense).abs().max().item() < 1e-11

        # Step-by-step decode (both shallow halts & deep passes r >= D)
        m.alone = 1 / 32
        st = m.init_state(B, idx.device)
        lg_step = torch.stack([m.step(idx[:, t], st, overlay=True, thr=0.5, head=True) for t in range(T)], dim=1)
        assert (lg_step - lg_dense).abs().max().item() < 1e-11

        # Prefill + step parity with sparse_mid=False AND sparse_mid=True
        for sm in (False, True):
            m.sparse_mid = sm
            st2 = m.init_state(B, idx.device)
            m.prefill(idx[:, :18], st2)
            lg_tail = torch.stack([m.step(idx[:, t], st2, overlay=True, thr=0.5, head=True) for t in range(18, T)], dim=1)
            assert (lg_tail - lg_dense[:, 18:]).abs().max().item() < 1e-11, f"prefill+step mismatch sparse_mid={sm}"
        m.sparse_mid = False

        # Save / load round-trip
        with tempfile.TemporaryDirectory() as td:
            save(m, td)
            m2 = load(str(Path(td) / "model.pt")).double()
            assert m2.c.loop0_frozen_kv is True
            assert m2.n_params() == m.n_params()
            lg_rt, _ = m2(idx, overlay=True, thr=0.5)
            assert (lg_rt - lg_dense).abs().max().item() < 1e-12

    # Training FP64 forward + backward parity: dense vs thin_mlp+thin_ckpt vs _rows_tail (story rest=True)
    m.train()
    T_tr = 32
    idx_tr = torch.randint(VOCAB, VOCAB + len(vocab), (B, T_tr))
    mask = torch.zeros(B, T_tr, dtype=torch.bool)
    mask[:, T_tr - 8:] = True
    weight = torch.where(mask, 1.0, 0.1).double()
    think = F.pad(mask[:, 1:], (0, 1))
    thoughts = torch.full((B, 5, cfg.slots, T_tr), -1, dtype=torch.long)
    thoughts[0, :4, 0, T_tr - 5] = VOCAB + 3
    far = torch.tensor([[0, T_tr - 5]], dtype=torch.long)

    # 4a. TASK batch: dense vs thin_mlp (both thin_ckpt=False & True) + sparse_coda
    def _run_task(thin_fed, thin_mlp, thin_ckpt):
        m.alone = m.alone_fed = 0.0
        m.thin_fed, m.thin_mlp, m.thin_ckpt = thin_fed, thin_mlp, thin_ckpt
        torch.manual_seed(101)
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx_tr, weight, think, None, None, 1.0, 0.5, thoughts=thoughts, far=far, sparse_coda=True)
        loss.backward()
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    ld, gd = _run_task(False, False, False)
    for tc in (False, True):
        lt, gt = _run_task(True, True, tc)
        assert abs(lt - ld) < 1e-12, f"TASK loss mismatch thin_ckpt={tc}: {lt} vs {ld}"
        assert set(gt) == set(gd)
        max_g = max((gt[k] - gd[k]).abs().max().item() for k in gd)
        assert max_g < 1e-10, f"TASK grad mismatch thin_ckpt={tc}: {max_g}"

    # 4b. TASK batch with split_rows=True (p_seq=0.5: mixed dense + _rows_pass via _split_pass!)
    m.alone = m.alone_fed = 1.0
    m.thin_fed = m.thin_mlp = False
    m.split = False
    torch.manual_seed(155)
    m.zero_grad(set_to_none=True)
    l_nosplit, _ = m.loss(idx_tr, weight, think, None, None, 0.5, 0.5, thoughts=thoughts, far=far)
    l_nosplit.backward()
    g_nosplit = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    m.split = True
    torch.manual_seed(155)
    m.zero_grad(set_to_none=True)
    l_split, _ = m.loss(idx_tr, weight, think, None, None, 0.5, 0.5, thoughts=thoughts, far=far)
    l_split.backward()
    g_split = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    m.split = False
    assert abs(l_split.item() - l_nosplit.item()) < 1e-12, f"split_rows loss mismatch: {l_split.item()} vs {l_nosplit.item()}"
    assert set(g_split) == set(g_nosplit)
    max_spg = max((g_split[k] - g_nosplit[k]).abs().max().item() for k in g_nosplit)
    assert max_spg < 1e-10, f"split_rows grad mismatch: {max_spg}"

    # 4c. STORY (rest=True) batch: dense vs _rows_tail (alone=1.0)
    w_st = torch.ones(B, T_tr, dtype=torch.float64)
    th_st = torch.zeros(B, T_tr, dtype=torch.bool)
    calm_st = torch.ones(B, T_tr, dtype=torch.bool)

    def _run_story(alone):
        m.alone = m.alone_fed = alone
        m.thin_fed = False
        m.thin_mlp = False
        torch.manual_seed(202)
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx_tr, w_st, th_st, None, None, 0.0, 0.0, calm=calm_st, rest=True)
        loss.backward()
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    ls_d, gs_d = _run_story(0.0)
    ls_r, gs_r = _run_story(1.0)
    assert abs(ls_r - ls_d) < 1e-12, f"STORY _rows_tail loss mismatch: {ls_r} vs {ls_d}"
    assert set(gs_r) == set(gs_d)
    max_sg = max((gs_r[k] - gs_d[k]).abs().max().item() for k in gs_d)
    assert max_sg < 1e-10, f"STORY _rows_tail grad mismatch: {max_sg}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("K,H,G,HD", [(18, 8, 2, 128), (64, 8, 2, 128), (128, 8, 2, 64), (1, 4, 4, 64)])
def test_rows_sdpa_idx_tc_split_cuda_parity(dtype, K, H, G, HD):
    """CUDA-only Triton forward+backward parity for Tensor-Core Split-N `rows_sdpa_indexed` (both direct and shared)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton rows_sdpa_idx test")
    import math
    from slm import rows_sdpa_kernel as rk

    torch.manual_seed(91 + K + HD)
    dev = torch.device("cuda")
    C2 = 1024
    U = 1536
    q = torch.randn(K, H, HD, device=dev, dtype=dtype, requires_grad=True)
    kv_u = torch.randn(U, G, 2 * HD, device=dev, dtype=dtype, requires_grad=True)
    new_kv = torch.randn(K, G, 2 * HD, device=dev, dtype=dtype, requires_grad=True)
    back = torch.randint(0, U, (K, C2), device=dev, dtype=torch.int32)
    tlim = torch.randint(0, C2, (K,), device=dev, dtype=torch.int32)
    tlim[0] = 0
    if K > 1:
        tlim[-1] = C2 - 1

    # Construct 0..4 valid sparse overlaps per row (including at wwe <= tlim and wwe > tlim)
    wi_l, wj_l, ww_l = [], [], []
    bounds_l = [0]
    for ki in range(K):
        n_ov = ((ki + 1) * 3) % 4 if K == 1 else (ki * 3) % 4
        if n_ov > 0:
            used_w = set()
            for j in range(n_ov):
                wwe = min(C2 - 1, int(tlim[ki].item()) if j == 0 else ((ki * 17 + j * 97) % C2))
                if wwe not in used_w:
                    used_w.add(wwe)
                    wi_l.append(ki)
                    wj_l.append((ki + j) % K)
                    ww_l.append(wwe)
        bounds_l.append(len(wi_l))
    bounds = torch.tensor(bounds_l, device=dev, dtype=torch.int32)
    wj = torch.tensor(wj_l, device=dev, dtype=torch.int32)
    ww = torch.tensor(ww_l, device=dev, dtype=torch.int32)

    # Exact FP32 reference SDPA over gathered windows with sparse new_kv overrides
    q_r = q.detach().float().requires_grad_(True)
    kv_r = kv_u.detach().float().requires_grad_(True)
    nk_r = new_kv.detach().float().requires_grad_(True)
    win = kv_r[back.long()]  # (K, C2, G, 2*HD)
    if len(wi_l):
        win = win.index_put((torch.tensor(wi_l, device=dev), ww.long()), nk_r[wj.long()])
    k_r, v_r = win.chunk(2, dim=-1)  # (K, C2, G, HD)
    gm = H // G
    k_rep = k_r.permute(0, 2, 1, 3).repeat_interleave(gm, dim=1)  # (K, H, C2, HD)
    v_rep = v_r.permute(0, 2, 1, 3).repeat_interleave(gm, dim=1)
    scores = torch.einsum("khd,khnd->khn", q_r, k_rep) * (1.0 / math.sqrt(HD))
    mask = torch.arange(C2, device=dev)[None, :] <= tlim[:, None]
    scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out_ref = torch.einsum("khn,khnd->khd", attn, v_rep)

    go = torch.randn(K, H, HD, device=dev, dtype=dtype)
    gr_q, gr_kv, gr_nk = torch.autograd.grad(out_ref, (q_r, kv_r, nk_r), go.float())

    for use_shared in (False, True):
        qt = q.detach().clone().requires_grad_(True)
        kvt = kv_u.detach().clone().requires_grad_(True)
        nkt = new_kv.detach().clone().requires_grad_(True)
        sh = rk.rows_sdpa_shared(kvt) if use_shared else None
        out_tri = rk.rows_sdpa_indexed(qt, kvt, back, nkt, tlim, bounds, wj, ww, shared_kv=sh, chunk_grouped=False)
        fwd_tol = 2e-5 if dtype == torch.float32 else 2.5e-2
        fdiff = (out_tri.float() - out_ref).abs().max().item()
        assert fdiff < fwd_tol, f"fwd mismatch ({dtype}, K={K}, shared={use_shared}): {fdiff}"
        gt_q, gt_kv, gt_nk = torch.autograd.grad(out_tri, (qt, kvt, nkt), go)
        bwd_tol = 2e-4 if dtype == torch.float32 else 3.5e-2
        for nm, gt, gr in (("dq", gt_q, gr_q), ("dkv", gt_kv, gr_kv), ("dnew", gt_nk, gr_nk)):
            err = (gt.float() - gr).abs().max().item()
            rel = err / (gr.abs().max().item() + 1e-6)
            assert rel < bwd_tol, f"bwd {nm} mismatch ({dtype}, K={K}, shared={use_shared}): abs={err} rel={rel}"



