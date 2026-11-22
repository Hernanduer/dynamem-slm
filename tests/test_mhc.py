"""Tests for N325 mHC K-lane multi-lane loop residuals (`Config.lanes`)."""
import torch

from slm.model import SLM, Config, load, save
from slm.tok import ASST, END, EOT, PAD, READ, RES, USER, Vocab


def _tiny_cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, mlp=64, loop_mlp=64,
        n_pre=1, n_loop=1, coda=1, coda_mlp=64, coda_n_head=2, coda_kv_heads=1,
        chunk=8, max_loops=4, cap=10, dk=16, dv=16, expand=64, active=8,
        no_m=True, feed=True, slots=2, point=8, ahead=True, after_spot=True,
        nowhere=True, qk_norm=True, fed_once=True, mem_gate=True, near=True,
        relu2=True, anchor=True, silent_on=3,
    )
    base.update(kw)
    return Config(**base)


def _sample_conv(B=2, T=16):
    # Mix prompt tokens (fed_once=True) and model-produced tokens (fed_once=False) across 2 chunks.
    seq = [USER, 65, 66, 67, ASST, 68, 69, 70, EOT, USER, 71, READ, 72, RES, 73, ASST]
    idx = torch.tensor([seq, [USER, 74, 75, ASST, 76, 77, 78, 79, EOT, USER, 80, ASST, 81, 82, 83, EOT]])
    assert idx.shape == (B, T)
    return idx


def _randomize_mhc(m, seed=123):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.mhc_in.copy_(torch.randn(m.mhc_in.shape, generator=g, dtype=m.mhc_in.dtype) * 0.3)
        m.mhc_out.copy_(torch.randn(m.mhc_out.shape, generator=g, dtype=m.mhc_out.dtype) * 0.3)
        m.mhc_gate.weight.copy_(torch.randn(m.mhc_gate.weight.shape, generator=g, dtype=m.mhc_gate.weight.dtype) * 0.2)
        m.mhc_gate.bias.copy_(torch.randn(m.mhc_gate.bias.shape, generator=g, dtype=m.mhc_gate.bias.dtype) * 0.5)
        if m.c.anchor:
            m.anchor.copy_(torch.randn(m.anchor.shape, generator=g, dtype=m.anchor.dtype) * 0.2)
        # Make halt logits varied so some tokens stop early, some run mid, some enter beyond()
        m.halt.weight.copy_(torch.randn(m.halt.weight.shape, generator=g, dtype=m.halt.weight.dtype) * 0.5)
        m.halt.bias.fill_(-0.2)
        m.says.bias.fill_(0.5)


def test_sinkhorn_doubly_stochastic():
    g = torch.Generator().manual_seed(7)
    logits = torch.randn(5, 3, 3, generator=g) + 2.0 * torch.eye(3)
    M = SLM._sinkhorn(logits)
    assert torch.allclose(M.sum(-1), torch.ones(5, 3), atol=0.05)
    assert torch.allclose(M.sum(-2), torch.ones(5, 3), atol=1e-4)
    M20 = SLM._sinkhorn(logits, iters=20)
    assert torch.allclose(M20.sum(-1), torch.ones(5, 3), atol=1e-4)
    assert torch.allclose(M20.sum(-2), torch.ones(5, 3), atol=1e-4)
    assert (M >= 0).all()
    sv = torch.linalg.svdvals(M20)
    assert sv.max().item() <= 1.0 + 1e-4


def test_mhc_param_count_and_identity_warmstart():
    # Exact parameter count on design-192 (BASE + TABLE + mlp=384, kv_heads=2, expand=4096, feed/point/STEPS/SLOTS)
    from train import BASE, TABLE
    from slm.tasks import SLOTS, STEPS
    common = dict(**BASE, **TABLE, mlp=384, kv_heads=2, head=32, expand=4096, words=16384, small_emb=True,
                  in_proj=True, feed=True, max_loops=STEPS + 1, cap=100, slots=SLOTS, point=32, ahead=True, nowhere=True, anchor=True)
    torch.manual_seed(0)
    m1 = SLM(Config(**common, lanes=1))
    torch.manual_seed(0)
    m4 = SLM(Config(**common, lanes=4))
    assert m4.n_params() - m1.n_params() == 4047
    assert m4.n_params() == 1_404_343

    # Exact fp64 identity warm-start: forward, loss, and step match lanes=1 to < 1e-12
    torch.manual_seed(42)
    a1 = SLM(_tiny_cfg(lanes=1)).double().eval()
    torch.manual_seed(42)
    a4 = SLM(_tiny_cfg(lanes=4)).double().eval()
    # Verify all shared weights are bit-identical despite mhc creation
    for k, v in a1.state_dict().items():
        assert torch.equal(v, a4.state_dict()[k]), f"init drift on {k}"
    idx = _sample_conv()
    out1, st1 = a1(idx)
    out4, st4 = a4(idx)
    assert (out1 - out4).abs().max().item() < 1e-12
    assert (st1["dM"] - st4["dM"]).abs().max().item() < 1e-12

    # Step-1 backward gives strictly non-zero, distinct gradients to mhc_in across lanes
    a4.train()
    weight = torch.ones_like(idx, dtype=torch.float64)
    think = torch.ones_like(idx, dtype=torch.bool)
    torch.manual_seed(9)
    loss, _ = a4.loss(idx, weight, think, p_seq=1.0, p_think=1.0)
    loss.backward()
    assert a4.mhc_in.grad is not None
    assert a4.mhc_in.grad.abs().max().item() > 1e-6
    # Distinct across lanes because mhc_out has deterministic orthogonal signs
    assert (a4.mhc_in.grad[0] - a4.mhc_in.grad[1]).abs().max().item() > 1e-6


def test_mhc_forward_paths_and_step_prefill_exact():
    """With non-zero mHC + anchor + coda + near + silent_on + beyond:
    dense forward == _rows_pass == _thin_go == _split_pass == step == prefill+step in fp64."""
    torch.manual_seed(11)
    m = SLM(_tiny_cfg(lanes=4)).double().eval()
    _randomize_mhc(m, seed=99)
    idx = _sample_conv()

    # 1. Dense reference (alone=0, thin_fed=False, split=False)
    m.alone = m.alone_fed = 0.0
    m.thin_fed = False
    m.split = False
    with torch.no_grad():
        ref_logits, ref_info = m(idx)

    # 2. _rows_pass path (alone=1.0)
    m.alone = 1.0
    with torch.no_grad():
        rows_logits, _ = m(idx)
    assert (rows_logits - ref_logits).abs().max().item() < 1e-10

    # 3. step() one token at a time (exercises both few and full branches + win.unfiled())
    m.alone = 0.0
    st = m.init_state(idx.shape[0], idx.device)
    step_logits = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
    assert (step_logits - ref_logits).abs().max().item() < 1e-10
    assert (st["dM"] - ref_info["dM"]).abs().max().item() < 1e-10

    # 4. prefill() + step()
    st_p = m.init_state(idx.shape[0], idx.device)
    got_p = []
    t = 0
    while t < idx.shape[1]:
        n = m.prefill(idx[:, t:], st_p)
        if n:
            t += n
        if t < idx.shape[1]:
            got_p.append((t, m.step(idx[:, t], st_p)))
            t += 1
    assert len(got_p) > 0
    for pos, lg in got_p:
        assert (lg - ref_logits[:, pos]).abs().max().item() < 1e-10
    assert (st_p["dM"] - ref_info["dM"]).abs().max().item() < 1e-10

    # 5. Training deep paths: dense vs thin_fed (thin_once True/False) vs split vs alone_fed
    m.train()
    m.mem.fast_near = True
    explore = torch.zeros_like(idx, dtype=torch.bool)
    explore[0] = True  # row 0 explores whole, row 1 does not -> tests _split_pass!
    explore[1, 5] = True
    def run_deep(alone_fed=0.0, thin_fed=False, thin_once=False, split=False):
        m.alone = 0.0
        m.alone_fed = alone_fed
        m.thin_fed = thin_fed
        m.thin_once = thin_once
        m.split = split
        with torch.no_grad():
            res = m(idx, explore=explore, deep=True)
        return res[0], res[1], res[-1][1]  # hs (R,B,T,d), stops (R,B,T), final x

    h_ref, s_ref, x_ref = run_deep()
    for name, kw in [
        ("thin_fed_once", dict(thin_fed=True, thin_once=True)),
        ("thin_fed_each", dict(thin_fed=True, thin_once=False)),
        ("split_rows", dict(split=True, alone_fed=0.0)),
        ("alone_fed", dict(alone_fed=1.0)),
    ]:
        if name == "split_rows":
            m.alone = 1.0
        h_got, s_got, x_got = run_deep(**kw)
        assert (h_got - h_ref).abs().max().item() < 1e-10, f"{name} h mismatch"
        assert (s_got - s_ref).abs().max().item() < 1e-10, f"{name} stop mismatch"
        assert (x_got - x_ref).abs().max().item() < 1e-10, f"{name} final x mismatch"


def test_mhc_beyond_with_silent_drop_and_save_load(tmp_path):
    """Test beyond() with both far chains and silent_on rows (exercising dropped=True sk[:free] slice) and save/load."""
    torch.manual_seed(23)
    m = SLM(_tiny_cfg(lanes=4, cap=12, max_loops=4, silent_on=2, silent_explore=0.5, words=0, small_emb=False, in_proj=False))
    _randomize_mhc(m, seed=77)
    idx = _sample_conv()
    weight = torch.ones_like(idx, dtype=torch.float32)
    think = torch.ones_like(idx, dtype=torch.bool)
    # Build a synthetic 7-step chain (> max_loops + silent_on = 6) so dropped=True triggers at r == 6!
    thoughts = torch.full((2, 8, 2, 16), -1, dtype=torch.long)
    thoughts[0, :7, 0, 5] = 65  # 7-step chain at (0, 5) -> runs passes 0..7
    far = torch.tensor([[0, 5]], dtype=torch.long)
    loss, _ = m.loss(idx, weight, think, thoughts=thoughts, far=far, p_seq=1.0, p_think=1.0)
    loss.backward()
    for name in ("mhc_in", "mhc_out", "mhc_gate.weight", "mhc_gate.bias"):
        p = dict(m.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for {name}"

    # Save / load roundtrip
    m.eval()
    m.tok = Vocab()
    save(m, str(tmp_path))
    m2 = load(str(tmp_path / "model.pt"))
    assert m2.c.lanes == 4
    with torch.no_grad():
        assert torch.allclose(m(idx)[0], m2(idx)[0], atol=1e-6)
