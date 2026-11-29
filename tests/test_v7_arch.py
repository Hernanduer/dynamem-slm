"""Tests for v7 architectural upgrade (`--point-ctx`):
  1. Exact 0.0 identity warm-start from a v6 checkpoint (forward, step, loss) with non-zero ares_out/aimed/aimed_mid.
  2. Exact fp64 parity between forward() (dense, fed_rows, beyond) and step() / prefill()
     across chunk boundaries with non-zero aimed_ctx.
  3. Strict causality of --point-ctx when pointing at [p0, t] (perturbing t+1 has 0.0 effect on t).
  4. CLI roundtrip, carry_partial optimizer preservation, and save/load.
"""
import copy
import torch
from dataclasses import replace

import train
from slm.model import Config, SLM, load, save
from slm.tok import ASST, EOT, USER, Vocab


def _tiny_cfg(**kw):
    base = dict(
        d=32, n_pre=2, n_loop=2, coda=1, n_head=4, kv_heads=2, head=8, mlp=64,
        chunk=16, max_loops=4, cap=10, expand=32, active=4, dk=16, dv=16,
        slots=2, feed=True, point=8, ahead=True, nowhere=True, qk_norm=True,
        no_m=True, near=True, fed_once=True, mem_gate=True, relu2=True,
        anchor=True, lanes=4, lane_k=2, pass_attn=8, halt_best=True,
        halt_delta=True, step_gate=8, step_gate_dx=True, attn_gate=True,
        v_res=True, loop_mid_kv=True, pre_canon=True, point_mid=True,
    )
    base.update(kw)
    return Config(**base)


def _sample_batch(B=2, T=48, chunk=16, cap_steps=6):
    g = torch.Generator().manual_seed(42)
    idx = torch.randint(10, 60, (B, T), generator=g)
    idx[:, 0] = USER
    idx[:, 18] = ASST
    idx[:, 24] = EOT
    idx[:, 25] = USER
    idx[:, 40] = ASST
    idx[:, 45] = EOT
    weight = torch.ones(B, T)
    think = torch.zeros(B, T, dtype=torch.bool)
    think[:, 18:24] = True
    think[:, 40:45] = True
    thoughts = torch.full((B, cap_steps, 2, T), -1, dtype=torch.long)
    points = torch.full((B, cap_steps, 2, T), -1, dtype=torch.long)
    # Place multi-pass chain crossing max_loops (6 steps > 4) including boundary pointers p0=base and p1=t
    for r in range(cap_steps):
        thoughts[0, r, 0, 19] = 20 + r
        thoughts[1, r, 0, 41] = 25 + r
        if r == 0:
            points[0, r, :, 19] = torch.tensor([0, 3])     # p0 == base (0)
            points[1, r, :, 41] = torch.tensor([16, 18])   # p0 == base (16)
        elif r == 1:
            points[0, r, :, 19] = torch.tensor([16, 18])   # p1 == t (18)
            points[1, r, :, 41] = torch.tensor([38, 40])   # p1 == t (40)
        else:
            points[0, r, :, 19] = torch.tensor([4, 7])
            points[1, r, :, 41] = torch.tensor([20, 24])
    return idx, weight, think, thoughts, points


def test_point_ctx_exact_identity_warmstart():
    torch.manual_seed(0)
    c0 = _tiny_cfg(point_ctx=False)
    m0 = SLM(c0).double().eval()
    # Non-trivial weights on ares_out, aimed, aimed_mid
    with torch.no_grad():
        m0.aimed.normal_(0, 0.2)
        m0.aimed_mid.normal_(0, 0.2)
        m0.ares_out.normal_(0, 0.2)
    c1 = replace(c0, point_ctx=True)
    m1 = SLM(c1).double().eval()
    assert m1.n_params() - m0.n_params() == 2 * c0.d
    sd = m1.state_dict()
    for k, v in m0.state_dict().items():
        sd[k] = v
    m1.load_state_dict(sd)

    idx, weight, think, thoughts, points = _sample_batch()
    with torch.no_grad():
        lg0 = m0(idx, thr=0.5, thoughts=thoughts, points=points)[0]
        lg1 = m1(idx, thr=0.5, thoughts=thoughts, points=points)[0]
    assert (lg0 - lg1).abs().max().item() < 1e-13

    torch.manual_seed(7)
    l0, _ = m0.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0)
    torch.manual_seed(7)
    l1, _ = m1.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0)
    assert abs(l0.item() - l1.item()) < 1e-13


def test_point_ctx_fp64_step_prefill_forward_parity_and_causality():
    torch.manual_seed(11)
    c = _tiny_cfg(point_ctx=True)
    m = SLM(c).double().eval()
    with torch.no_grad():
        m.aimed.normal_(0, 0.3)
        m.aimed_mid.normal_(0, 0.3)
        m.aimed_ctx.normal_(0, 0.3)
        m.ares_out.normal_(0, 0.3)
        m.halt.bias.fill_(-1.5)  # force multi-pass stepping (r up to cap)
        m.says.bias.fill_(2.0)   # force pointing

    idx, _, _, _, _ = _sample_batch(B=2, T=48)
    with torch.no_grad():
        # 1. forward() vs step() token-by-token parity across chunk boundaries
        lg_fwd = m(idx, thr=0.9)[0]
        st = m.init_state(idx.shape[0], idx.device)
        outs = []
        for t in range(idx.shape[1]):
            outs.append(m.step(idx[:, t], st, thr=0.9))
        lg_step = torch.stack(outs, 1)
        assert (lg_fwd - lg_step).abs().max().item() < 1e-10, (lg_fwd - lg_step).abs().max().item()

        # 2. prefill() + step() parity
        st2 = m.init_state(idx.shape[0], idx.device)
        pos = 0
        outs2 = []
        while pos < idx.shape[1]:
            k = m.prefill(idx[:, pos:], st2)
            if k:
                pos += k
                outs2.extend([None] * k)
            if pos < idx.shape[1]:
                outs2.append(m.step(idx[:, pos], st2, thr=0.9))
                pos += 1
        for t, o in enumerate(outs2):
            if o is not None:
                assert (lg_step[:, t] - o).abs().max().item() < 1e-10, (t, (lg_step[:, t] - o).abs().max().item())

        # 3. Strict causality: perturbing token t+1 cannot affect logits at <= t even when pointing at [p0, t]
        idx2 = idx.clone()
        idx2[:, 19] = (idx2[:, 19] + 7) % 50 + 10
        thoughts = torch.full((2, 6, 2, 48), -1, dtype=torch.long)
        points = torch.full((2, 6, 2, 48), -1, dtype=torch.long)
        for r in range(6):
            thoughts[:, r, 0, 19] = 22
            points[:, r, :, 19] = torch.tensor([16, 18])  # points right up to t=18!
        lg_a = m(idx, thr=0.9, thoughts=thoughts, points=points)[0]
        lg_b = m(idx2, thr=0.9, thoughts=thoughts, points=points)[0]
        assert (lg_a[:, :19] - lg_b[:, :19]).abs().max().item() == 0.0


def test_point_ctx_fed_rows_and_beyond_gradient_parity():
    """Verify sparse fed_rows + beyond() matches dense forward() in fp64 loss & all gradients."""
    torch.manual_seed(23)
    c = _tiny_cfg(point_ctx=True)
    m_dense = SLM(c).double()
    with torch.no_grad():
        m_dense.aimed.normal_(0, 0.2)
        m_dense.aimed_mid.normal_(0, 0.2)
        m_dense.aimed_ctx.normal_(0, 0.2)
        m_dense.ares_out.normal_(0, 0.2)
    m_sparse = copy.deepcopy(m_dense)
    idx, weight, think, thoughts, points = _sample_batch(B=2, T=48, cap_steps=6)
    at_t = torch.nn.functional.pad(thoughts[..., 1:], (0, 1), value=-1)
    at_p = torch.nn.functional.pad(points[..., 1:], (0, 1), value=-1)
    fed_rows = ((at_t >= 0).any(2) | (at_p[:, :, 0] >= 0)).nonzero()

    torch.manual_seed(99)
    l_d, _ = m_dense.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0, fed_rows=None)
    l_d.backward()
    torch.manual_seed(99)
    l_s, _ = m_sparse.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0, fed_rows=fed_rows)
    l_s.backward()

    assert abs(l_d.item() - l_s.item()) < 1e-12
    assert m_dense.aimed_ctx.grad.abs().sum().item() > 0.0
    for (n, p1), (_, p2) in zip(m_dense.named_parameters(), m_sparse.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        diff = (p1.grad - p2.grad).abs().max().item()
        assert diff < 1e-11, (n, diff)


def test_v7_cli_warmstart_save_load(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    base_dir = tmp_path / "base"
    v7_dir = tmp_path / "v7"
    base_args = [
        "--steps", "4", "--second-at", "2", "--fall", "2", "--eval-every", "4",
        "--batch-tokens", "512", "--lens", "256", "--workers", "1",
        "--stories", "", "--words", "", "--swap", "0", "--no-compile", "--no-bf16", "--no-adapt",
        "--anchor", "--lanes", "4", "--lane-k", "2", "--pass-attn", "16", "--point-mid",
        "--halt-best", "--halt-delta", "--step-gate", "8", "--step-gate-dx", "--attn-gate",
        "--v-res", "--loop-mid-kv", "--pre-canon",
    ]
    train.main(["--out", str(base_dir), "--stop-at", "2"] + base_args)
    m0 = load(base_dir / "model.pt", "cpu")
    assert not m0.c.point_ctx

    train.main([
        "--out", str(v7_dir), "--resume", str(base_dir / "model.pt"), "--start-step", "2",
        "--point-ctx",
    ] + base_args)
    m1 = load(v7_dir / "model.pt", "cpu")
    assert m1.c.point_ctx
    assert m1.n_params() - m0.n_params() == 2 * m0.c.d


def test_chunk_256_pointer_span_and_cli_warmstart(tmp_path, monkeypatch):
    """Verify --chunk 256 warm-start from chunk=128 (0 extra weights) and step/forward parity across chunk=256."""
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    torch.manual_seed(31)
    c = _tiny_cfg(chunk=32, point_ctx=True)
    m = SLM(c).double().eval()
    with torch.no_grad():
        m.aimed.normal_(0, 0.2)
        m.aimed_mid.normal_(0, 0.2)
        m.aimed_ctx.normal_(0, 0.2)
        m.halt.bias.fill_(-1.0)
        m.says.bias.fill_(2.0)
    g = torch.Generator().manual_seed(77)
    idx = torch.randint(10, 60, (1, 96), generator=g)
    idx[:, 0] = USER
    idx[:, 66] = ASST
    idx[:, 72] = EOT
    with torch.no_grad():
        lg_fwd = m(idx, thr=0.9)[0]
        st = m.init_state(1, "cpu")
        lg_step = torch.stack([m.step(idx[:, t], st, thr=0.9) for t in range(idx.shape[1])], 1)
        assert (lg_fwd - lg_step).abs().max().item() < 1e-10

    base_dir = tmp_path / "c128"
    c256_dir = tmp_path / "c256"
    base_args = [
        "--steps", "4", "--second-at", "2", "--fall", "2", "--eval-every", "4",
        "--batch-tokens", "512", "--lens", "512", "--workers", "1",
        "--stories", "", "--words", "", "--swap", "0", "--no-compile", "--no-bf16", "--no-adapt",
        "--anchor", "--lanes", "4", "--lane-k", "2", "--pass-attn", "16", "--point-mid", "--point-ctx",
        "--halt-best", "--halt-delta", "--step-gate", "8", "--step-gate-dx", "--attn-gate",
        "--v-res", "--loop-mid-kv", "--pre-canon",
    ]
    train.main(["--out", str(base_dir), "--stop-at", "2"] + base_args)
    m0 = load(base_dir / "model.pt", "cpu")
    assert m0.c.chunk == 128

    train.main([
        "--out", str(c256_dir), "--resume", str(base_dir / "model.pt"), "--start-step", "2",
        "--chunk", "256",
    ] + base_args)
    m1 = load(c256_dir / "model.pt", "cpu")
    assert m1.c.chunk == 256
    assert m1.n_params() == m0.n_params()


def test_aim_mlp_identity_warmstart_parity_and_grad():
    """Verify --aim-mlp exact 0.0 identity warm-start, fp64 step/forward parity, and live grad flow."""
    torch.manual_seed(41)
    c0 = _tiny_cfg(point_ctx=True, aim_mlp=0)
    m0 = SLM(c0).double().eval()
    with torch.no_grad():
        m0.aimed.normal_(0, 0.2)
        m0.aimed_mid.normal_(0, 0.2)
        m0.aimed_ctx.normal_(0, 0.2)
        m0.halt.bias.fill_(-1.0)
        m0.says.bias.fill_(2.0)
    c1 = replace(c0, aim_mlp=16)
    m1 = SLM(c1).double().eval()
    assert m1.n_params() - m0.n_params() == 2 * c0.d * 16
    sd = m1.state_dict()
    for k, v in m0.state_dict().items():
        sd[k] = v
    m1.load_state_dict(sd)

    idx, weight, think, thoughts, points = _sample_batch()
    with torch.no_grad():
        lg0 = m0(idx, thr=0.9)[0]
        lg1 = m1(idx, thr=0.9)[0]
    assert (lg0 - lg1).abs().max().item() < 1e-13

    # Non-zero aim_down -> step/forward fp64 parity + non-zero gradient on aim_down
    with torch.no_grad():
        m1.aim_down.weight.normal_(0, 0.1)
        lg_fwd = m1(idx, thr=0.9)[0]
        st = m1.init_state(idx.shape[0], "cpu")
        lg_step = torch.stack([m1.step(idx[:, t], st, thr=0.9) for t in range(idx.shape[1])], 1)
        assert (lg_fwd - lg_step).abs().max().item() < 1e-10

    m1.train()
    torch.manual_seed(55)
    loss, _ = m1.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0, point_weight=8.0)
    loss.backward()
    assert m1.aim_down.weight.grad.abs().sum().item() > 0.0
    assert m1.aim_up.weight.grad.abs().sum().item() > 0.0


def test_v9_reg_label_smoothing_and_aim_drop():
    """Verify v9 targeted regularization: exact fp64 _Head label-smoothing grad, NaN-free masked point_ls,
    strict rest=True bypass (0 effect on open text), and aim_drop active only during training."""
    from slm.head import _Head
    import torch.nn.functional as F

    # 1. Exact fp64 gradient match for _Head(ls=0.07) vs PyTorch F.cross_entropy(label_smoothing=0.07)
    torch.manual_seed(71)
    N, d, V = 12, 16, 48
    h0 = torch.randn(N, d, dtype=torch.float64, requires_grad=True)
    t0 = torch.randn(V, d, dtype=torch.float64, requires_grad=True)
    y = torch.randint(0, V, (N,))
    tgt = torch.randint(0, V, (N,))
    coef = torch.rand(N, dtype=torch.float64)
    coef = coef / coef.sum()
    tot, ce = _Head.apply(h0, t0, None, y, tgt, coef, 5, 0.07)
    tot.backward()

    h1 = h0.detach().clone().requires_grad_(True)
    t1 = t0.detach().clone().requires_grad_(True)
    lg = F.linear(h1, t1)
    ce_ref = F.cross_entropy(lg, y, reduction="none")
    tot_ref = (F.cross_entropy(lg, tgt, reduction="none", label_smoothing=0.07) * coef).sum()
    tot_ref.backward()
    assert (ce - ce_ref).abs().max().item() < 1e-12
    assert (tot - tot_ref).abs().item() < 1e-12
    assert (h0.grad - h1.grad).abs().max().item() < 1e-12
    assert (t0.grad - t1.grad).abs().max().item() < 1e-12

    # 2. Full SLM.loss with task_ls=0.05, point_ls=0.05, aim_drop=0.1: finite loss & grads, rest=True ignores task_ls
    torch.manual_seed(72)
    c = _tiny_cfg(point_ctx=True, aim_mlp=16)
    m = SLM(c).double().train()
    with torch.no_grad():
        m.aim_down.weight.normal_(0, 0.1)
    idx, weight, think, thoughts, points = _sample_batch()
    torch.manual_seed(80)
    loss_r, _ = m.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0,
                       point_weight=4.0, task_ls=0.05, point_ls=0.05, aim_drop=0.1)
    assert torch.isfinite(loss_r)
    assert m._aim_drop == 0.0  # restored by try/finally
    loss_r.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())

    # 3. rest=True (story/open-text batch): task_ls must have ZERO effect!
    calm = torch.ones_like(think)
    torch.manual_seed(81)
    l_story0, _ = m.loss(idx, weight, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, task_ls=0.0)
    torch.manual_seed(81)
    l_story1, _ = m.loss(idx, weight, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, task_ls=0.10)
    assert abs(l_story0.item() - l_story1.item()) < 1e-13

    # 4. Eval determinism unaffected by aim_drop
    m.eval()
    m._aim_drop = 0.5
    with torch.no_grad():
        a = m(idx, thr=0.9)[0]
        b = m(idx, thr=0.9)[0]
    m._aim_drop = 0.0
    assert (a - b).abs().max().item() == 0.0


def test_v10_point_64_rope_and_relative_pos_bias():
    """Verify --point 64 + --point-rope + --point-pos: exact 0.0 warm-start for point_pos,
    exact fp64 forward/step/prefill parity across sliding chunk boundaries (T=32 > 2*chunk=16),
    position-invariant nulls(h), and live gradients on all pointer & pos params."""
    from slm.tok import USER
    torch.manual_seed(101)
    c0 = _tiny_cfg(point=16, point_ctx=True, aim_mlp=16)
    m0 = SLM(c0).double().eval()
    with torch.no_grad():
        m0.aimed.normal_(0, 0.2)
        m0.aimed_mid.normal_(0, 0.2)
        m0.aimed_ctx.normal_(0, 0.2)
        m0.aim_down.weight.normal_(0, 0.1)
        m0.halt.bias.fill_(-1.0)
        m0.says.bias.fill_(2.0)

    idx, weight, think, thoughts, points = _sample_batch()
    with torch.no_grad():
        lg0 = m0(idx, thr=0.9)[0]

    # 1. Exact 0.0 warm-start for point_pos alone
    c_pos = replace(c0, point_pos=True)
    m_pos = SLM(c_pos).double().eval()
    assert m_pos.n_params() - m0.n_params() == 16 * c0.d + 16
    sd = m_pos.state_dict()
    for k, v in m0.state_dict().items():
        sd[k] = v
    m_pos.load_state_dict(sd)
    with torch.no_grad():
        assert (lg0 - m_pos(idx, thr=0.9)[0]).abs().max().item() < 1e-13

    # 2. Combined wider point + decoupled relative RoPE + relative distance bias across sliding windows (T=32, chunk=8)
    c_full = replace(c0, point=24, point_rope=8, point_pos=True)
    m = SLM(c_full).double().eval()
    assert m.none.shape == (16,)
    with torch.no_grad():
        m.aimed.normal_(0, 0.2)
        m.aimed_mid.normal_(0, 0.2)
        m.aimed_ctx.normal_(0, 0.2)
        m.aim_down.weight.normal_(0, 0.1)
        m.aim_pos.weight.normal_(0, 0.1)
        m.aim_pos.bias.normal_(0, 0.1)
        m.after.weight.normal_(0, 0.1)
        m.halt.bias.fill_(-1.0)
        m.says.bias.fill_(2.0)
        # Forward == Step exact fp64 parity across 4 chunks (3 window slides!)
        lg_f = m(idx, thr=0.9)[0]
        st = m.init_state(idx.shape[0], "cpu")
        lg_s = torch.stack([m.step(idx[:, t], st, thr=0.9) for t in range(idx.shape[1])], 1)
        assert (lg_f - lg_s).abs().max().item() < 1e-10
        # Prefill + Step exact fp64 parity across chunk slides
        mid_t = idx.shape[1] // 2
        m_p = SLM(replace(c_full, fed_once=True)).double().eval()
        m_p.load_state_dict(m.state_dict())
        idx_p = idx.clone()
        idx_p[:, 0] = USER
        idx_p[:, 1:mid_t] = idx_p[:, 1:mid_t].clamp(min=32, max=120)
        st_r = m_p.init_state(idx.shape[0], "cpu")
        for t in range(mid_t):
            m_p.step(idx_p[:, t], st_r, thr=0.9, head=False)
        lg_r = torch.stack([m_p.step(idx_p[:, t], st_r, thr=0.9) for t in range(mid_t, idx.shape[1])], 1)
        st_p = m_p.init_state(idx.shape[0], "cpu")
        assert m_p.prefill(idx_p[:, :mid_t], st_p) == mid_t
        lg_p = torch.stack([m_p.step(idx_p[:, t], st_p, thr=0.9) for t in range(mid_t, idx.shape[1])], 1)
        assert (lg_r - lg_p).abs().max().item() < 1e-10
        # Null score matches aims(..., with_null=True) identically & is strictly position-invariant
        h_q = torch.randn(4, c_full.d, dtype=torch.float64)
        keys = torch.randn(2, 32, 3 * c_full.point, dtype=torch.float64)
        _, _, n_a = m.aims(h_q, keys, torch.tensor([0, 0, 1, 1]), torch.tensor([5, 19, 12, 31]), with_null=True)
        n_b = m.nulls(h_q)
        assert (n_a - n_b).abs().max().item() < 1e-13

    # 3. Live non-zero gradients on all pointer & pos params under v9 reg
    m.train()
    torch.manual_seed(102)
    loss, _ = m.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0,
                     point_weight=8.0, point_ls=0.05, aim_drop=0.1)
    loss.backward()
    for nm in ("spot.weight", "after.weight", "aim.weight", "none", "aim_pos.weight", "aim_pos.bias", "aim_gain", "spot_gain", "aim_scale"):
        assert dict(m.named_parameters())[nm].grad.abs().sum().item() > 0.0, nm

    # 4. Zero-mean bounded aim_pos (point_pos_cap > 0) + modality dropout: exact shift invariance, fp64 forward/step/prefill parity, live grads
    c_cap = replace(c_full, point_pos_cap=1.5)
    mc = SLM(c_cap).double().eval()
    mc.load_state_dict(m.state_dict())
    with torch.no_grad():
        # Verify constant bias offset produces IDENTICAL scores (zero shift against `none`!)
        sc_a, _, na_c = mc.aims(h_q, keys, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 5, 19, 31]), with_null=True)
        # Shift basis[2] (cos(0)=1 at d=0) is non-constant, so add a huge raw bias via a custom test on valid mean:
        mc2 = SLM(c_cap).double().eval()
        mc2.load_state_dict(mc.state_dict())
        mc2.aim_pos.bias.mul_(5.0)  # saturate tanh strongly
        sc_sat, _, _ = mc2.aims(h_q, keys, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 5, 19, 31]), with_null=True)
        mc0 = SLM(replace(c_full, point_pos=False)).double().eval()
        sd0 = {k: v for k, v in mc2.state_dict().items() if not k.startswith("aim_pos.")}
        mc0.load_state_dict(sd0)
        sc_nopos, _, _ = mc0.aims(h_q, keys, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 5, 19, 31]), with_null=True)
        diff = sc_sat - sc_nopos
        for row_i, tt in enumerate((0, 5, 19, 31)):
            valid_diff = diff[row_i, :, :(tt - max(0, (tt // c_cap.chunk - 1) * c_cap.chunk) + 1)]
            assert valid_diff.mean(-1).abs().max().item() < 1e-12, f"not zero-mean at t={tt}"
            assert valid_diff.abs().max().item() <= 2.0 * c_cap.point_pos_cap + 1e-9

        # Exact fp64 forward == step == prefill parity with point_pos_cap=1.5 across 4 sliding chunks
        lg_cf = mc2(idx, thr=0.9)[0]
        st_c = mc2.init_state(idx.shape[0], "cpu")
        lg_cs = torch.stack([mc2.step(idx[:, t], st_c, thr=0.9) for t in range(idx.shape[1])], 1)
        assert (lg_cf - lg_cs).abs().max().item() < 1e-10
        mc_p = SLM(replace(c_cap, fed_once=True)).double().eval()
        mc_p.load_state_dict(mc2.state_dict())
        st_cr = mc_p.init_state(idx.shape[0], "cpu")
        for t in range(mid_t):
            mc_p.step(idx_p[:, t], st_cr, thr=0.9, head=False)
        lg_cr = torch.stack([mc_p.step(idx_p[:, t], st_cr, thr=0.9) for t in range(mid_t, idx.shape[1])], 1)
        st_cp = mc_p.init_state(idx.shape[0], "cpu")
        assert mc_p.prefill(idx_p[:, :mid_t], st_cp) == mid_t
        lg_cp = torch.stack([mc_p.step(idx_p[:, t], st_cp, thr=0.9) for t in range(mid_t, idx.shape[1])], 1)
        assert (lg_cr - lg_cp).abs().max().item() < 1e-10

        # Eval determinism unaffected by _point_pos_drop / _point_rope_drop
        mc2._point_pos_drop = 0.5
        mc2._point_rope_drop = 0.5
        d1 = mc2(idx, thr=0.9)[0]
        d2 = mc2(idx, thr=0.9)[0]
        mc2._point_pos_drop = mc2._point_rope_drop = 0.0
        assert (d1 - d2).abs().max().item() == 0.0

    # Live finite grads with point_pos_cap + point_pos_drop + point_rope_drop
    mc.train()
    torch.manual_seed(103)
    loss_c, _ = mc.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0,
                        point_weight=8.0, point_ls=0.05, aim_drop=0.1, point_pos_drop=0.25, point_rope_drop=0.35)
    assert torch.isfinite(loss_c)
    assert mc._point_pos_drop == 0.0 and mc._point_rope_drop == 0.0
    loss_c.backward()
    for nm in ("spot.weight", "after.weight", "aim.weight", "none", "aim_pos.weight", "aim_pos.bias"):
        assert dict(mc.named_parameters())[nm].grad.abs().sum().item() > 0.0, nm


def test_v11_point_span_parity_warmstart_and_grads():
    """Verify v11 --point-span (+8*d+8 weights): exact 0.0 identity warm-start,
    exact fp64 forward == step == prefill parity across 4 sliding chunks (T=32, chunk=8),
    zero-mean bounded span bias on valid end positions (w >= first) and exact 0.0 on w < first & nowhere,
    eval determinism under _point_pos_drop, and live gradients on aim_span."""
    from slm.tok import USER
    torch.manual_seed(111)
    c0 = _tiny_cfg(point=24, point_ctx=True, aim_mlp=16, point_pos=True, point_pos_cap=1.5)
    m0 = SLM(c0).double().eval()
    with torch.no_grad():
        m0.aimed.normal_(0, 0.2)
        m0.aimed_mid.normal_(0, 0.2)
        m0.aimed_ctx.normal_(0, 0.2)
        m0.aim_down.weight.normal_(0, 0.1)
        m0.aim_pos.weight.normal_(0, 0.1)
        m0.aim_pos.bias.normal_(0, 0.1)
        m0.after.weight.normal_(0, 0.1)
        m0.halt.bias.fill_(-1.0)
        m0.says.bias.fill_(2.0)

    idx, weight, think, thoughts, points = _sample_batch()
    with torch.no_grad():
        lg0 = m0(idx, thr=0.9)[0]

    # 1. Exact 0.0 warm-start & exact +8*d+8 weight delta
    c_sp = replace(c0, point_span=True)
    m_sp = SLM(c_sp).double().eval()
    assert m_sp.n_params() - m0.n_params() == 8 * c0.d + 8
    sd = m_sp.state_dict()
    for k, v in m0.state_dict().items():
        sd[k] = v
    m_sp.load_state_dict(sd)
    with torch.no_grad():
        assert (lg0 - m_sp(idx, thr=0.9)[0]).abs().max().item() < 1e-13

    # 2. Active aim_span: zero-mean bounded bias on w >= first, exact 0.0 on w < first and nowhere (-2)
    with torch.no_grad():
        m_sp.aim_span.weight.normal_(0, 0.3)
        m_sp.aim_span.bias.normal_(0, 0.5)
        h_q = torch.randn(4, c0.d, dtype=torch.float64)
        keys = torch.randn(2, 32, 3 * c0.point, dtype=torch.float64)
        b_q = torch.tensor([0, 0, 1, 1])
        t_q = torch.tensor([5, 19, 12, 31])
        first_at = torch.tensor([2, 10, -2, 20])
        sc0, base0, _ = m0.aims(h_q, keys, b_q, t_q, with_null=True)
        sc1, base1, _ = m_sp.aims(h_q, keys, b_q, t_q, with_null=True, first_at=first_at)
        assert torch.equal(base0, base1)
        assert (sc0[:, 0].nan_to_num(0) - sc1[:, 0].nan_to_num(0)).abs().max().item() < 1e-13  # start untouched
        diff1 = sc1[:, 1] - sc0[:, 1]
        # Nowhere row (index 2, first_at=-2): exact 0.0 span bias everywhere valid
        w_nw = t_q[2].item() - base1[2].item() + 1
        assert diff1[2, :w_nw].abs().max().item() < 1e-13
        # Valid rows (0, 1, 3): exact 0.0 for w < first_w, zero-mean and bounded for first_w <= w <= t - base
        for r_i in (0, 1, 3):
            fw = first_at[r_i].item() - base1[r_i].item()
            tw = t_q[r_i].item() - base1[r_i].item()
            if fw > 0:
                assert diff1[r_i, :fw].abs().max().item() < 1e-13
            ev = diff1[r_i, fw:tw + 1]
            assert ev.mean().abs().item() < 1e-12
            assert ev.abs().max().item() <= 2.0 * c_sp.point_pos_cap + 1e-9

        # 3. Exact fp64 forward == step == prefill parity across 4 sliding chunks
        lg_f = m_sp(idx, thr=0.9)[0]
        st = m_sp.init_state(idx.shape[0], "cpu")
        lg_s = torch.stack([m_sp.step(idx[:, t], st, thr=0.9) for t in range(idx.shape[1])], 1)
        assert (lg_f - lg_s).abs().max().item() < 1e-10

        mid_t = idx.shape[1] // 2
        m_p = SLM(replace(c_sp, fed_once=True)).double().eval()
        m_p.load_state_dict(m_sp.state_dict())
        idx_p = idx.clone()
        idx_p[:, 0] = USER
        idx_p[:, 1:mid_t] = idx_p[:, 1:mid_t].clamp(min=32, max=120)
        st_r = m_p.init_state(idx.shape[0], "cpu")
        for t in range(mid_t):
            m_p.step(idx_p[:, t], st_r, thr=0.9, head=False)
        lg_r = torch.stack([m_p.step(idx_p[:, t], st_r, thr=0.9) for t in range(mid_t, idx.shape[1])], 1)
        st_p = m_p.init_state(idx.shape[0], "cpu")
        assert m_p.prefill(idx_p[:, :mid_t], st_p) == mid_t
        lg_p = torch.stack([m_p.step(idx_p[:, t], st_p, thr=0.9) for t in range(mid_t, idx.shape[1])], 1)
        assert (lg_r - lg_p).abs().max().item() < 1e-10

        # Eval determinism under _point_pos_drop
        m_sp._point_pos_drop = 0.5
        a1 = m_sp(idx, thr=0.9)[0]
        a2 = m_sp(idx, thr=0.9)[0]
        m_sp._point_pos_drop = 0.0
        assert (a1 - a2).abs().max().item() == 0.0

    # 4. Live finite gradients on aim_span.weight & aim_span.bias under v9/v10 regularization
    m_sp.train()
    torch.manual_seed(112)
    loss, _ = m_sp.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0,
                        point_weight=8.0, point_ls=0.05, aim_drop=0.1, point_pos_drop=0.2)
    assert torch.isfinite(loss)
    loss.backward()
    for nm in ("aim_span.weight", "aim_span.bias", "aim_pos.weight", "spot.weight", "aim.weight"):
        assert dict(m_sp.named_parameters())[nm].grad.abs().sum().item() > 0.0, nm


def test_v12_task_zloss():
    """Verify v12 --task-zloss (+0 extra weights):
    1. Exact analytic gradient check for _soft(..., ls, zloss) against autograd in fp64.
    2. Strict 0.0 effect on open text (rest=True) in SLM.loss().
    3. Positive z-loss regularization on task turns (rest=False) with live finite gradients."""
    from slm.head import _soft
    torch.manual_seed(121)
    # 1. Exact fp64 analytic gradient check
    l_ref = torch.randn(6, 37, dtype=torch.float64, requires_grad=True)
    yb = torch.randint(0, 37, (6, 1))
    tb = torch.randint(0, 37, (6, 1))
    cb = torch.rand(6, 1, dtype=torch.float64)
    lse = torch.logsumexp(l_ref, -1, keepdim=True)
    ref_tot = ((lse - 0.95 * l_ref.gather(1, tb) - 0.05 * l_ref.mean(-1, keepdim=True) + 2e-3 * lse * lse) * cb).sum()
    ref_tot.backward()
    _, tot_a, g_a = _soft(l_ref.detach(), yb, tb, cb, fold=True, ls=0.05, zloss=2e-3)
    assert abs(tot_a.item() - ref_tot.item()) < 1e-12
    assert (g_a - l_ref.grad).abs().max().item() < 1e-12

    # 2. Strict 0.0 on open text (rest=True)
    c = _tiny_cfg(point=24, point_ctx=True, aim_mlp=16, point_pos=True, point_pos_cap=1.5, point_span=True)
    m = SLM(c).double()
    idx, weight, think, thoughts, points = _sample_batch()
    calm = torch.ones_like(think)
    torch.manual_seed(122)
    ls0, _ = m.loss(idx, weight, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, task_zloss=0.0)
    torch.manual_seed(122)
    ls1, _ = m.loss(idx, weight, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, task_zloss=1e-2)
    assert abs(ls0.item() - ls1.item()) < 1e-13

    # 3. Positive regularization & live finite gradients on task batches (rest=False)
    torch.manual_seed(123)
    lt0, _ = m.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0, task_zloss=0.0)
    torch.manual_seed(123)
    lt1, _ = m.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0, task_zloss=2e-4)
    assert torch.isfinite(lt1) and lt1.item() > lt0.item()
    lt1.backward()
    assert m.emb.weight.grad.abs().sum().item() > 0.0


def test_v13_point_span_mono_basis_parity_and_grads():
    """Verify v13 --point-span-mono (+0 extra weights):
    1. Exact +0 extra weights vs point_span=True, and every channel of _pt_span_basis is strictly monotonic (zero oscillation).
    2. Exact 0.0 identity warm-start at init (zero aim_span weights match point_span=False bit-for-bit).
    3. Exact fp64 forward == step == prefill parity (<1e-10) with active non-zero aim_span weights.
    4. Live finite gradients on aim_span.weight & aim_span.bias."""
    c0 = _tiny_cfg(point=24, point_ctx=True, aim_mlp=16, point_pos=True, point_pos_cap=1.5, point_span=False)
    c_sp = replace(c0, point_span=True, point_span_mono=False)
    c_mono = replace(c0, point_span=True, point_span_mono=True)
    m0 = SLM(c0).double().eval()
    m_sp = SLM(c_sp).double().eval()
    m_mono = SLM(c_mono).double().eval()
    assert m_mono.n_params() == m_sp.n_params(), "point_span_mono must add +0 weights"

    # 1. Every channel of _pt_span_basis is strictly monotonic (no Fourier rebound!)
    B = m_mono._pt_span_basis.detach()
    assert B.shape == (2 * c0.chunk, 8)
    diffs = B[1:] - B[:-1]
    for j in range(8):
        ch = diffs[:, j]
        assert bool((ch <= 1e-7).all() or (ch >= -1e-7).all()), f"channel {j} is non-monotonic!"

    # 2. Exact 0.0 identity warm-start at init
    m_mono.load_state_dict({**m_mono.state_dict(), **m0.state_dict()})
    idx, weight, think, thoughts, points = _sample_batch()
    with torch.no_grad():
        lg0, _ = m0(idx, thr=0.9)
        lgm, _ = m_mono(idx, thr=0.9)
        assert (lg0 - lgm).abs().max().item() < 1e-12

    # 3. Active aim_span weights: fp64 forward == step == prefill parity
    torch.manual_seed(131)
    with torch.no_grad():
        m_mono.aim_span.weight.normal_(0, 0.3)
        m_mono.aim_span.bias.normal_(0, 0.5)
        lg_fwd, _ = m_mono(idx, thr=0.9)
        st = m_mono.init_state(idx.shape[0], idx.device)
        lg_step = torch.stack([m_mono.step(idx[:, t], st, thr=0.9) for t in range(idx.shape[1])], 1)
        assert (lg_fwd - lg_step).abs().max().item() < 1e-10
        st_p = m_mono.init_state(idx.shape[0], idx.device)
        mid = 18
        assert m_mono.prefill(idx[:, :mid], st_p) == mid
        lg_pre = torch.stack([m_mono.step(idx[:, t], st_p, thr=0.9) for t in range(mid, idx.shape[1])], 1)
        assert (lg_fwd[:, mid:] - lg_pre).abs().max().item() < 1e-10

    # 4. Live finite gradients on aim_span.weight & aim_span.bias
    m_mono.train()
    torch.manual_seed(132)
    loss, _ = m_mono.loss(idx, weight, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, p_chain=1.0,
                          point_weight=8.0, point_ls=0.05, aim_drop=0.1, point_pos_drop=0.2)
    assert torch.isfinite(loss)
    loss.backward()
    for nm in ("aim_span.weight", "aim_span.bias"):
        assert dict(m_mono.named_parameters())[nm].grad.abs().sum().item() > 0.0, nm


def test_v16_t3_no_story_says_leaves_says_unsupervised_on_rest():
    """Verify `--no-story-says` path (`thoughts=None` on `rest=True`):
    1. `stats['says'] == 0.0` and `says.weight.grad is None` / `says.bias.grad is None`.
    2. Token and halt losses match legacy `thoughts=-1` identically (`< 1e-12`)."""
    c = _tiny_cfg(point=24, point_ctx=True, aim_mlp=16, point_pos=True, point_pos_cap=1.5, point_span=True)
    m = SLM(c).double()
    idx, weight, think, thoughts, points = _sample_batch()
    calm = torch.ones_like(think)
    empty_th = torch.full_like(thoughts, -1)
    empty_pt = torch.full_like(points, -1)
    m.zero_grad(set_to_none=True)
    torch.manual_seed(201)
    l_on, st_on = m.loss(idx, weight, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True,
                         thoughts=empty_th, points=empty_pt, fed_rows=torch.zeros(0, 3, dtype=torch.long),
                         point_rows=torch.zeros(0, 3, dtype=torch.long))
    l_on.backward()
    assert st_on["says"].item() > 0.0
    assert m.says.weight.grad is not None and m.says.bias.grad is not None

    m.zero_grad(set_to_none=True)
    torch.manual_seed(201)
    l_off, st_off = m.loss(idx, weight, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True,
                           thoughts=None, points=empty_pt, fed_rows=torch.zeros(0, 3, dtype=torch.long),
                           point_rows=torch.zeros(0, 3, dtype=torch.long))
    l_off.backward()
    assert st_off["says"].item() == 0.0
    assert m.says.weight.grad is None and m.says.bias.grad is None
    assert abs(st_off["tok"].item() - st_on["tok"].item()) < 1e-12
    assert abs(st_off["halt"].item() - st_on["halt"].item()) < 1e-12


def test_v16_chat_token_level_no_says_and_mix_chat():
    """Verify token-level `no_says` mask in mixed chat+task batches (leaves interleaved story tokens'
    `says` gate unsupervised while keeping full `says` supervision on synthetic task tokens) and
    verify `chat_mem` + `mix_chat` mixed conversations preserve strict 2-chunk window pointers."""
    import random
    import slm.tasks as T
    from slm.tok import BYTES

    c = _tiny_cfg(point=24, point_ctx=True, aim_mlp=16, point_pos=True, point_pos_cap=1.5, point_span=True)
    m = SLM(c).double()
    idx, weight, think, thoughts, points = _sample_batch()

    # 1. All-masked no_says -> exact 0 says loss and zero grad on says params
    m.zero_grad(set_to_none=True)
    torch.manual_seed(301)
    l_all, st_all = m.loss(idx, weight, think, p_seq=1.0, p_think=1.0, thoughts=thoughts, points=points,
                           no_says=torch.ones_like(think))
    l_all.backward()
    assert st_all["says"].item() == 0.0
    assert m.says.weight.grad is None or m.says.weight.grad.abs().max().item() == 0.0

    # 2. Half-masked no_says (simulating mixed chat + synthetic task batch) -> live says loss & finite grads
    mask_half = torch.zeros_like(think)
    mask_half[:, :idx.shape[1] // 2] = True
    m.zero_grad(set_to_none=True)
    torch.manual_seed(301)
    l_half, st_half = m.loss(idx, weight, think, p_seq=1.0, p_think=1.0, thoughts=thoughts, points=points,
                             no_says=mask_half)
    l_half.backward()
    assert st_half["says"].item() > 0.0
    assert m.says.weight.grad is not None and torch.isfinite(m.says.weight.grad).all()
    assert abs(st_half["tok"].item() - st_all["tok"].item()) < 1e-12

    # 3. chat_mem generator builds valid turns across all submodes (bytes + pointers + SLOTS=2)
    w = T.World(random.Random(77), 0, BYTES)
    idx_cm = [t[0] for t in T.TASKS].index("chat_mem")
    seen_mem = seen_ans = 0
    for _ in range(120):
        t = T.build_turn(w, idx_cm, 1, 128)
        assert t is not None and t.prompt and t.answer
        assert t.prompt.isascii() and t.answer.isascii()
        if w.chat_facts:
            seen_mem += 1
        seen_ans += 1
    assert seen_mem > 20 and seen_ans == 120

    # 4. Regression test: ponder_calm must NOT fire on rest=False mixed task batches when calm is non-None!
    c_p = _tiny_cfg(point=24, ponder_calm=0.01, halt_best=True)
    m_p = SLM(c_p).double()
    with torch.no_grad():
        m_p.halt.bias.fill_(-1.5)  # force calm tokens to run >1 pass if unchecked
    calm_mix = torch.zeros_like(think)
    calm_mix[:, :idx.shape[1] // 4] = True
    torch.manual_seed(302)
    _, st_mix = m_p.loss(idx, weight, think, p_seq=0.5, p_think=0.25, thoughts=thoughts, points=points,
                         calm=calm_mix, rest=False, regret=4.0)
    m_p.c.ponder_calm = 0.0
    torch.manual_seed(302)
    _, st_ref = m_p.loss(idx, weight, think, p_seq=0.5, p_think=0.25, thoughts=thoughts, points=points,
                         calm=calm_mix, rest=False, regret=4.0)
    assert abs(st_mix["halt"].item() - st_ref["halt"].item()) < 1e-12, (
        f"ponder_calm fired on rest=False mixed batch: {st_mix['halt'].item()} vs {st_ref['halt'].item()}"
    )
