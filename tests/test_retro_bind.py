"""Tests for v17 (D230) causal retrospective pointer-gathered dM binder (`Config.retro_bind`)."""
import tempfile
from pathlib import Path

import torch

from slm.model import Config, SLM, load, save
from slm.tok import ASST, BOS, END, EOT, PAD, RES, USER, VOCAB


def _make_model(expand=64, retro_bind=16, retro_heads=1, near=True, no_m=True, fed_once=True, lex_ent=64, dtype=torch.float64):
    torch.manual_seed(7)
    cfg = Config(
        d=32, n_head=4, head=8, kv_heads=2, mlp=64, n_pre=2, n_loop=2, coda=1,
        max_loops=4, cap=8, chunk=16, dk=24, dv=16, expand=expand, active=4,
        point=8, ahead=True, nowhere=True, feed=True, slots=2,
        no_m=no_m, near=near, qk_norm=True, fed_once=fed_once, mem_gate=True,
        relu2=True, anchor=True, lex_ent=lex_ent, retro_bind=retro_bind, retro_heads=retro_heads,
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


def test_retro_heads_2_parity_grads_and_param_count():
    """Verify v18 (D235) 2-head retro_bind (`retro_heads=2`): exact fp64 forward/step/prefill/write_set parity,
    fast-path loss/gradient parity, save/load round-trip, and exact +111,234 (+55,617 over v17) at 2x64."""
    m1 = SLM(Config(d=192, n_head=6, head=32, kv_heads=2, mlp=768, loop_mlp=1024, coda_mlp=768,
                    n_pre=2, n_loop=2, coda=1, chunk=256, dk=160, dv=64, expand=4096, active=32,
                    words=64, dw=80, in_proj=True, id_dim=32,
                    point=64, ahead=True, nowhere=True, feed=True, slots=4, no_m=True, small_emb=True,
                    after_spot=True, near=True, qk_norm=True, fed_once=True, mem_gate=True, relu2=True,
                    lex_ent=1024, retro_bind=64, retro_heads=1))
    m2 = SLM(Config(d=192, n_head=6, head=32, kv_heads=2, mlp=768, loop_mlp=1024, coda_mlp=768,
                    n_pre=2, n_loop=2, coda=1, chunk=256, dk=160, dv=64, expand=4096, active=32,
                    words=64, dw=80, in_proj=True, id_dim=32,
                    point=64, ahead=True, nowhere=True, feed=True, slots=4, no_m=True, small_emb=True,
                    after_spot=True, near=True, qk_norm=True, fed_once=True, mem_gate=True, relu2=True,
                    lex_ent=1024, retro_bind=64, retro_heads=2))
    assert m2.n_params() - m1.n_params() == 55_617, f"unexpected delta {m2.n_params() - m1.n_params()}"

    # 1. fp64 forward == step == prefill+step == write_set parity with retro_heads=2
    m = _make_model(expand=64, retro_bind=16, retro_heads=2, near=True, fed_once=True, lex_ent=64)
    with torch.no_grad():
        m.mem.retro_g.weight.normal_(0, 0.5)
        m.mem.retro_g.bias.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
    idx = _sample_conv(B=2, T=48)
    with torch.no_grad():
        whole, info = m(idx)
        st = m.init_state(2, "cpu")
        stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
        mask = idx != PAD
        assert torch.allclose(whole[mask], stepped[mask], atol=1e-9), f"h2 step diff {(whole - stepped)[mask].abs().max()}"
        assert torch.allclose(info["dM"], st["dM"], atol=1e-9), f"h2 step dM diff {(info['dM'] - st['dM']).abs().max()}"

        st2 = m.init_state(2, "cpu")
        t, outs = 0, []
        while t < idx.shape[1]:
            taken = m.prefill(idx[:, t:], st2)
            if taken:
                outs.extend([None] * taken)
                t += taken
            if t < idx.shape[1]:
                outs.append(m.step(idx[:, t], st2))
                t += 1
        assert torch.allclose(info["dM"], st2["dM"], atol=1e-9), f"h2 prefill dM diff {(info['dM'] - st2['dM']).abs().max()}"
        for t, o in enumerate(outs):
            if o is not None:
                vt = idx[:, t] != PAD
                assert torch.allclose(whole[vt, t], o[vt], atol=1e-9), f"h2 prefill+step diff at t={t}"

        sh = torch.randint(32, 120, (2, 2 * m.c.chunk))
        sh[1, 20:] = PAD
        assert torch.allclose(m.write_set(sh, sweeps=1), m(sh)[1]["dM"], atol=1e-9)

    # 2. Fast-path loss & full gradients across both heads
    mr = _make_model(expand=64, retro_bind=16, retro_heads=2, near=True, lex_ent=0, dtype=torch.float32).train()
    with torch.no_grad():
        mr.mem.retro_g.weight.normal_(0, 0.3)
        mr.mem.retro_g.bias.copy_(torch.tensor([-0.5, -0.8]))
    mf = _make_model(expand=64, retro_bind=16, retro_heads=2, near=True, lex_ent=0, dtype=torch.float32).train()
    mf.load_state_dict(mr.state_dict())
    mf.mem.fast_crowd = mf.mem.fast_near = mf.mem.near_half = mf.mem.near_reuse = mf.mem.one_back = mf.back_reuse = True
    B, C = 2, mr.c.chunk
    idx3 = _sample_conv(B, 3 * C, seed=31)
    sh3 = torch.randint(32, 120, (B, 1, 2 * C))
    la3 = torch.tensor([[4], [C + 2]])
    torch.manual_seed(77)
    lr, _ = mr.loss(idx3, (idx3 != PAD).float(), idx3 != PAD, sheets=sh3, load_at=la3, write_cost=0.01)
    lr.backward()
    torch.manual_seed(77)
    lf, _ = mf.loss(idx3, (idx3 != PAD).float(), idx3 != PAD, sheets=sh3, load_at=la3, write_cost=0.01)
    lf.backward()
    assert torch.allclose(lr, lf, atol=1e-4, rtol=1e-4), (lr.item(), lf.item())
    for n, p in mf.named_parameters():
        if n.startswith("mem.retro_"):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0, n
            # Both head halves receive non-zero gradient!
            half = p.shape[0] // 2
            assert p.grad[:half].abs().sum().item() > 0 and p.grad[half:].abs().sum().item() > 0, f"dead head grad on {n}"

    # 3. Save/load round-trip preserves retro_heads=2
    with tempfile.TemporaryDirectory() as td:
        mr.eval()
        save(mr, td)
        ml = load(str(Path(td) / "model.pt"), "cpu")
        assert ml.c.retro_bind == 16 and ml.c.retro_heads == 2
        with torch.no_grad():
            assert torch.equal(mr(idx3)[0], ml(idx3)[0])

    # 4. Warm-start widening 1 -> 2 heads keeps head 0 exact and head 1 near-zero gate
    m_old = _make_model(expand=64, retro_bind=16, retro_heads=1, dtype=torch.float32)
    m_new = _make_model(expand=64, retro_bind=16, retro_heads=2, dtype=torch.float32)
    old_sd = m_old.state_dict()
    merged = {}
    for k, v in m_new.state_dict().items():
        if k in old_sd and old_sd[k].shape == v.shape:
            merged[k] = old_sd[k]
        elif k.startswith("mem.retro_") and k in old_sd and old_sd[k].shape[0] < v.shape[0]:
            w_new = v.clone()
            w_new[:old_sd[k].shape[0]] = old_sd[k]
            merged[k] = w_new
        else:
            merged[k] = v
    m_new.load_state_dict(merged)
    assert torch.equal(m_new.mem.retro_qp.weight[:16], m_old.mem.retro_qp.weight)
    assert torch.equal(m_new.mem.retro_k.weight[:24], m_old.mem.retro_k.weight)
    assert abs(float(m_new.mem.retro_g.bias[1].detach()) - (-1.2)) < 1e-6 and float(m_new.mem.retro_g.weight[1].detach().abs().max()) < 0.1


def test_dv_128_retro_128_parity_and_param_count():
    """Verify widened dv=128 + retro_bind=128 (retro_heads=1): exact param delta and fp64 parity."""
    c64 = Config(d=192, dk=160, dv=64, expand=4096, active=32, no_m=True, lex_ent=1024, retro_bind=64, retro_heads=1)
    c128 = Config(d=192, dk=160, dv=128, expand=4096, active=32, no_m=True, lex_ent=1024, retro_bind=128, retro_heads=1)
    # +64 dims on mem.v, mem.o, lex.v_self, lex.v_sh1, lex.o_ent, retro_qp, retro_kp (7*192*64=86,016) + 2*64 gains = 86,144
    assert SLM(c128).n_params() - SLM(c64).n_params() == 86_144

    # fp64 forward == step == prefill == write_set parity with dv=32, retro_bind=32 (doubled vs small test default 16)
    torch.manual_seed(13)
    cfg = Config(
        d=32, n_head=4, head=8, kv_heads=2, mlp=64, n_pre=2, n_loop=2, coda=1,
        max_loops=4, cap=8, chunk=16, dk=24, dv=32, expand=64, active=4,
        point=8, ahead=True, nowhere=True, feed=True, slots=2,
        no_m=True, near=True, qk_norm=True, fed_once=True, mem_gate=True,
        relu2=True, anchor=True, lex_ent=64, retro_bind=32, retro_heads=1,
    )
    m = SLM(cfg).to(torch.float64).eval()
    with torch.no_grad():
        m.mem.retro_g.weight.normal_(0, 0.4)
        m.mem.retro_g.bias.fill_(-0.3)
        m.lex_ent.o_ent.weight.normal_(0, 0.1)
    idx = _sample_conv(2, 3 * cfg.chunk, seed=71)
    whole, info = m(idx)
    st = m.init_state(2, "cpu")
    stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
    mask = idx != PAD
    assert torch.allclose(whole[mask], stepped[mask], atol=1e-9)
    assert torch.allclose(info["dM"], st["dM"], atol=1e-9)
    sh = torch.randint(32, 120, (2, 2 * cfg.chunk))
    assert torch.allclose(m.write_set(sh, sweeps=1), m(sh)[1]["dM"], atol=1e-9)


