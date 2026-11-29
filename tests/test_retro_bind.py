"""Tests for v17 (D230) causal retrospective pointer-gathered dM binder (`Config.retro_bind`)."""
import tempfile
from pathlib import Path

import torch

from slm.model import Config, SLM, load, save
from slm.tok import ASST, BOS, END, EOT, PAD, RES, USER, VOCAB


def _make_model(expand=64, retro_bind=16, near=True, no_m=True, fed_once=True, lex_ent=64, dtype=torch.float64):
    torch.manual_seed(7)
    cfg = Config(
        d=32, n_head=4, head=8, kv_heads=2, mlp=64, n_pre=2, n_loop=2, coda=1,
        max_loops=4, cap=8, chunk=16, dk=24, dv=16, expand=expand, active=4,
        point=8, ahead=True, nowhere=True, feed=True, slots=2,
        no_m=no_m, near=near, qk_norm=True, fed_once=fed_once, mem_gate=True,
        relu2=True, anchor=True, lex_ent=lex_ent, retro_bind=retro_bind,
    )
    m = SLM(cfg).to(dtype).eval()
    return m


def _sample_conv(B, T, seed=11):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(32, 120, (B, T), generator=g)
    idx[:, 0] = BOS
    # Realistic USER / ASST turn boundaries so `prefill` takes runs and `step` takes generated tokens
    for b in range(B):
        idx[b, 1] = USER
        idx[b, 12] = ASST
        idx[b, 18] = EOT
        idx[b, 19] = USER
        idx[b, 35] = ASST
        idx[b, 41] = EOT
        idx[b, 42] = USER
        if T > 46:
            idx[b, 46] = PAD
    return idx


def test_retro_bind_forward_step_prefill_parity_sparse():
    """Bit-exact (fp64) parity across `forward`, `step`, and mixed `prefill`+`step` over 3 chunks."""
    m = _make_model(expand=64, retro_bind=16, near=True, fed_once=True, lex_ent=64)
    # Open retro_g weights so retrospective writes have substantial magnitude in dM
    with torch.no_grad():
        m.mem.retro_g.weight.normal_(0, 0.5)
        m.mem.retro_g.bias.fill_(0.2)
    idx = _sample_conv(B=2, T=48)
    with torch.no_grad():
        whole, info = m(idx)

        # 1. Pure token-by-token `step`
        st = m.init_state(2, "cpu")
        stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
        mask = idx != PAD
        assert torch.allclose(whole[mask], stepped[mask], atol=1e-9), f"step logit diff {(whole - stepped)[mask].abs().max()}"
        assert torch.allclose(info["dM"], st["dM"], atol=1e-9), f"step dM diff {(info['dM'] - st['dM']).abs().max()}"

        # 2. Mixed `prefill` + `step` across chunk boundaries
        st2 = m.init_state(2, "cpu")
        t = 0
        T = idx.shape[1]
        outs = []
        while t < T:
            taken = m.prefill(idx[:, t:], st2)
            if taken:
                # Prefill does not return logits; run step on the remaining non-fed token
                outs.extend([None] * taken)
                t += taken
            if t < T:
                outs.append(m.step(idx[:, t], st2))
                t += 1
        assert torch.allclose(info["dM"], st2["dM"], atol=1e-9), f"prefill dM diff {(info['dM'] - st2['dM']).abs().max()}"
        for t, o in enumerate(outs):
            if o is not None:
                valid_t = idx[:, t] != PAD
                assert torch.allclose(whole[valid_t, t], o[valid_t], atol=1e-9), f"prefill+step logit diff at t={t}"


def test_retro_bind_forward_step_parity_dense_and_loaded_sets():
    """Exact fp64 parity for dense (expand=0) dM and for `write_set` loaded mid-conversation."""
    for expand in (0, 64):
        m = _make_model(expand=expand, retro_bind=16, near=bool(expand), no_m=False, fed_once=False, lex_ent=0)
        with torch.no_grad():
            m.mem.retro_g.weight.normal_(0, 0.5)
            m.mem.retro_g.bias.fill_(0.0)
        B, C = 2, m.c.chunk
        sh = torch.randint(32, 120, (B, 2 * C))
        sh[1, 20:] = PAD
        with torch.no_grad():
            dM_s1 = m.write_set(sh, sweeps=1)
            dM_s2 = m.write_set(sh, sweeps=2)
            assert dM_s1.shape == (B, expand or m.c.dk, m.c.dv)
            assert not torch.allclose(dM_s1, dM_s2), "2-sweep write_set should refine 1-sweep dM"
            # Verify write_set matches forward(sh)["dM"] bit-exact!
            _, info_sh = m(sh)
            assert torch.allclose(dM_s1, info_sh["dM"], atol=1e-9), f"write_set vs forward diff (expand={expand})"

            # Verify loading `dM_s1` at token 5 matches between `forward(..., sets=...)` and `step`
            idx = torch.randint(32, 120, (B, 3 * C))
            sets = dM_s1[:, None]
            load_at = torch.tensor([[5], [C + 3]])
            whole, info = m(idx, sets=sets, load_at=load_at)
            st = m.init_state(B, "cpu")
            stepped = []
            for t in range(3 * C):
                for b in range(B):
                    if load_at[b, 0].item() == t:
                        st["dM"][b] = st["dM"][b] + sets[b, 0]
                stepped.append(m.step(idx[:, t], st))
            stepped = torch.stack(stepped, 1)
            assert torch.allclose(whole, stepped, atol=1e-9), f"loaded-set logit diff (expand={expand})"
            assert torch.allclose(info["dM"], st["dM"], atol=1e-9), f"loaded-set dM diff (expand={expand})"


def test_retro_bind_fast_paths_and_gradients():
    """Verify fast_crowd / fast_near / back_reuse parity and full gradient flow into all mem.retro_* params."""
    m_ref = _make_model(expand=64, retro_bind=16, near=True, lex_ent=0, dtype=torch.float32).train()
    with torch.no_grad():
        m_ref.mem.retro_g.weight.normal_(0, 0.3)
        m_ref.mem.retro_g.bias.fill_(-1.0)
    m_fast = _make_model(expand=64, retro_bind=16, near=True, lex_ent=0, dtype=torch.float32).train()
    m_fast.load_state_dict(m_ref.state_dict())
    m_fast.mem.fast_crowd = True
    m_fast.mem.fast_near = True
    m_fast.mem.near_half = True
    m_fast.mem.near_reuse = True
    m_fast.mem.one_back = True
    m_fast.back_reuse = True

    B, C = 2, m_ref.c.chunk
    idx = _sample_conv(B, 3 * C, seed=23)
    weight = (idx != PAD).float()
    think = idx != PAD
    sh = torch.randint(32, 120, (B, 1, 2 * C))
    load_at = torch.tensor([[4], [C + 2]])

    torch.manual_seed(99)
    loss_ref, _ = m_ref.loss(idx, weight, think, sheets=sh, load_at=load_at, write_cost=0.01)
    loss_ref.backward()

    torch.manual_seed(99)
    loss_fast, _ = m_fast.loss(idx, weight, think, sheets=sh, load_at=load_at, write_cost=0.01)
    loss_fast.backward()

    assert torch.allclose(loss_ref, loss_fast, atol=1e-4, rtol=1e-4), f"loss mismatch ref={loss_ref.item()} fast={loss_fast.item()}"
    retro_params = [(n, p) for n, p in m_fast.named_parameters() if n.startswith("mem.retro_")]
    assert len(retro_params) == 7, f"expected 7 retro params, got {[n for n, _ in retro_params]}"
    for n, p in retro_params:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0, f"missing/zero grad on {n}"


def test_retro_bind_save_load_and_param_count():
    """Verify save/load round-trip and exact base-weight delta (+55,617 at d=192, dk=160, retro_bind=64)."""
    m0 = SLM(Config(d=192, n_head=6, head=32, kv_heads=2, mlp=768, loop_mlp=1024, coda_mlp=768,
                    n_pre=2, n_loop=2, coda=1, chunk=256, dk=160, dv=64, expand=4096, active=32,
                    words=64, dw=80, in_proj=True, id_dim=32,
                    point=64, ahead=True, nowhere=True, feed=True, slots=4, no_m=True, small_emb=True,
                    after_spot=True, near=True, qk_norm=True, fed_once=True, mem_gate=True, relu2=True,
                    lex_ent=1024, retro_bind=0))
    m1 = SLM(Config(d=192, n_head=6, head=32, kv_heads=2, mlp=768, loop_mlp=1024, coda_mlp=768,
                    n_pre=2, n_loop=2, coda=1, chunk=256, dk=160, dv=64, expand=4096, active=32,
                    words=64, dw=80, in_proj=True, id_dim=32,
                    point=64, ahead=True, nowhere=True, feed=True, slots=4, no_m=True, small_emb=True,
                    after_spot=True, near=True, qk_norm=True, fed_once=True, mem_gate=True, relu2=True,
                    lex_ent=1024, retro_bind=64))
    assert m1.n_params() - m0.n_params() == 55_617, f"unexpected delta {m1.n_params() - m0.n_params()}"

    m = _make_model(expand=64, retro_bind=16, dtype=torch.float32)
    idx = _sample_conv(1, 48)
    with torch.no_grad():
        y0, info0 = m(idx)
    with tempfile.TemporaryDirectory() as td:
        save(m, td)
        m_loaded = load(str(Path(td) / "model.pt"), "cpu")
        assert m_loaded.c.retro_bind == 16
        with torch.no_grad():
            y1, info1 = m_loaded(idx)
        assert torch.equal(y0, y1) and torch.equal(info0["dM"], info1["dM"])
