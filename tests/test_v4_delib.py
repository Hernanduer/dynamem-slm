"""Unit tests for v4/delib upgrades: --step-gate-dx, --calm-focus, --rand-is, --gate-drop, and Stage-3 --swa-cooldown/--swa-from."""
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import train
from slm.model import Config, SLM, load, save
from slm.tasks import SLOTS, STEPS
from slm.tok import ASST, EOT, PAD, USER, Vocab


def _tiny_cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, head=8, mlp=64, loop_mlp=64, coda_mlp=64,
        n_pre=2, n_loop=2, coda=1, max_loops=3, cap=8, chunk=8,
        dk=16, dv=16, expand=32, active=4, slots=2, feed=True, point=8,
        ahead=True, nowhere=True, no_m=True, small_emb=True, in_proj=True,
        words=32, dw=16, id_dim=8, qk_norm=True, fed_once=True, mem_gate=True,
        near=True, relu2=True, anchor=True, lanes=4,
        halt_best=True, halt_delta=True, step_gate=8, attn_gate=True,
        v_res=True, loop_mid_kv=True, pre_canon=True, explore_mode="p2",
    )
    base.update(kw)
    return Config(**base)


def _rand_nonzero(m, seed=19):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if (any(name.startswith(k) for k in ("anchor", "mhc_in", "halt_delta", "halt_mag", "step_up", "step_dx", "fed", "aimed"))
                    or ".agate." in name or name.endswith((".v_lam", ".canon"))):
                p.normal_(0, 0.25, generator=g)


def test_v4_delib_param_counts_and_exact_identity_warmstart():
    base_cfg = Config(
        **train.BASE, **train.TABLE, small_emb=True, expand=4096, words=16384, in_proj=True,
        head=32, kv_heads=2, mlp=384, max_loops=STEPS + 1, cap=100, slots=SLOTS,
        feed=True, point=32, ahead=True, nowhere=True, anchor=True, lanes=4,
        halt_best=True, halt_delta=True, step_gate=16, attn_gate=True, v_res=True, loop_mid_kv=True, pre_canon=True,
    )
    m0 = SLM(base_cfg)
    assert m0.n_params() == 1_417_432

    m_dx = SLM(replace(base_cfg, step_gate_dx=True))
    assert m_dx.n_params() - m0.n_params() == 192 * 16  # 3,072

    m_all = SLM(replace(base_cfg, step_gate_dx=True, calm_focus=True, rand_is=8.0, gate_drop=0.5))
    assert m_all.n_params() == 1_417_432 + 3_072 == 1_420_504
    assert m_all.n_params() <= 1_500_000

    # Exact 0.0 identity warm-start from existing Loop-3 checkpoint weights
    torch.manual_seed(0)
    c0 = _tiny_cfg()
    a = SLM(c0).double().eval()
    _rand_nonzero(a, seed=3)
    b = SLM(replace(c0, step_gate_dx=True)).double().eval()
    st_a = a.state_dict()
    b.load_state_dict({k: st_a[k] if k in st_a else v for k, v in b.state_dict().items()})
    idx = torch.tensor([[USER, 20, 21, ASST, 22, 23, EOT, PAD, USER, 24, ASST, 25, 26, EOT, PAD, PAD]])
    la, ia = a(idx, thr=0.5)
    lb, ib = b(idx, thr=0.5)
    assert (la - lb).abs().max().item() == 0.0
    assert ia["passes"].item() == ib["passes"].item()


@pytest.mark.parametrize("halt_delta", [True, False])
def test_v4_delib_all_paths_and_step_prefill_exact_fp64(halt_delta):
    """Verify dense == _rows_pass == step == prefill+step and training dense == thin == split == rows < 1e-10 in fp64
    with non-zero step_dx across 3 chunks + beyond()."""
    torch.manual_seed(23)
    cfg = _tiny_cfg(halt_delta=halt_delta, step_gate_dx=True)
    m = SLM(cfg).double()
    m.mem.fast_crowd = m.mem.fast_near = True
    _rand_nonzero(m, seed=29)
    m.eval()

    idx = torch.tensor([
        [USER, 20, 21, ASST, 22, 23, 24, EOT, USER, 25, 26, ASST, 27, 28, EOT, USER, 20, 22, ASST, 23, 24, EOT, PAD, PAD],
        [USER, 29, 30, 31, ASST, 32, 33, EOT, USER, 34, ASST, 35, 36, 37, EOT, USER, 21, 25, 26, ASST, 27, 28, EOT, PAD],
    ])
    m.alone = m.alone_fed = 0.0
    m.thin_fed = m.split = False
    ref_logits, ref_info = m(idx, thr=0.6)

    # _rows_pass
    m.alone = 1.0
    rows_logits, rows_info = m(idx, thr=0.6)
    assert (ref_logits - rows_logits).abs().max().item() < 1e-10
    assert ref_info["passes"].item() == rows_info["passes"].item()

    # step()
    m.alone = 0.0
    st = m.init_state(2, idx.device)
    step_logits = torch.stack([m.step(idx[:, t], st, thr=0.6) for t in range(idx.shape[1])], 1)
    assert (ref_logits - step_logits).abs().max().item() < 1e-10
    assert ref_info["passes"].item() == st["passes"].item()

    # prefill() + step()
    st2 = m.init_state(2, idx.device)
    pref_out, t = [], 0
    while t < idx.shape[1]:
        n = m.prefill(idx[:, t:], st2)
        if n:
            t += n
            pref_out.extend([None] * n)
        else:
            pref_out.append(m.step(idx[:, t], st2, thr=0.6))
            t += 1
    for t, lg in enumerate(pref_out):
        if lg is not None:
            assert (ref_logits[:, t] - lg).abs().max().item() < 1e-10

    # Training forward/backward across dense, thin_fed, _split_pass, _rows_pass + beyond()
    m.train()
    w = torch.ones_like(idx, dtype=torch.double)
    think = torch.zeros_like(idx, dtype=torch.bool)
    think[:, [3, 4, 5, 6, 11, 12, 13]] = True
    thoughts = torch.full((2, 5, 2, 24), -1, dtype=torch.long)
    thoughts[0, :5, 0, 4] = torch.tensor([20, 21, 22, 23, 24])
    points = torch.full((2, 5, 2, 24), -1, dtype=torch.long)
    points[0, 0, :, 4] = torch.tensor([1, 2])
    points[0, 3, :, 4] = torch.tensor([1, 2])

    def run_loss(thin=False, split=False, alone_fed=0.0):
        m.thin_fed, m.thin_once, m.thin_mlp = thin, thin, thin
        m.split, m.alone_fed, m.alone = split, alone_fed, 0.0
        torch.manual_seed(99)
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx, w, think, p_seq=0.5, p_think=0.5, thoughts=thoughts, points=points)
        loss.backward()
        assert m.step_dx.weight.grad is not None and torch.isfinite(m.step_dx.weight.grad).all()
        return loss.item(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    l_dense, g_dense = run_loss(thin=False, split=False)
    for tag, kw in (("thin", dict(thin=True)), ("split", dict(split=True)), ("rows", dict(alone_fed=1.0))):
        lv, gv = run_loss(**kw)
        assert abs(l_dense - lv) < 1e-10, f"{tag} loss diff {abs(l_dense - lv)}"
        md = max((g_dense[k] - gv[k]).abs().max().item() for k in g_dense)
        assert md < 1e-10, f"{tag} max grad diff {md}"


def test_calm_focus_and_rand_is_behavior_and_gradients():
    """Verify calm_focus excludes u1_rand from pass-r>=1 token loss while preserving halt calibration,
    weights explore_ent by pass-0 uncertainty, and rand_is changes calm halt weighting cleanly."""
    torch.manual_seed(31)
    base = _tiny_cfg(ponder_calm=0.008, explore_ent=0.25, explore_rand=0.1, pass0_full=1, calm_later=1.0,
                     step_gate_dx=True)
    m_plain = SLM(replace(base, calm_focus=False, rand_is=0.0)).double().train()
    _rand_nonzero(m_plain, seed=31)
    with torch.no_grad():
        m_plain.halt.bias.fill_(4.0)  # keep gate closed so only explore_ent + u1_rand run passes 1..2

    m_foc = SLM(replace(base, calm_focus=True, rand_is=4.0)).double().train()
    m_foc.load_state_dict(m_plain.state_dict())

    idx = torch.randint(10, 35, (2, 16))
    idx[:, 0] = ASST
    w = torch.ones(2, 16, dtype=torch.double)
    think = torch.ones(2, 16, dtype=torch.bool)
    calm = torch.ones(2, 16, dtype=torch.bool)

    torch.manual_seed(7)
    l_p, st_p = m_plain.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
    torch.manual_seed(7)
    l_f, st_f = m_foc.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
    assert torch.isfinite(l_f) and torch.isfinite(l_p)
    assert st_f["tok"].item() < st_p["tok"].item()
    assert abs(st_f["halt"].item() - st_p["halt"].item()) > 1e-5
    l_f.backward()
    assert m_foc.step_dx.weight.grad is not None and m_foc.step_dx.weight.grad.abs().max() > 0
    assert m_foc._u1_score is None and m_foc._u1_rand is None


def test_gate_drop_breaks_dead_step_gate_and_matches_paths_fp64():
    """Verify --gate-drop: (1) no-op at eval (0.0 diff vs gate_drop=0), (2) dense == thin_fed == _rows_pass < 1e-10
    in fp64 during training, and (3) unblocks loop gradient when step_gate is collapsed (step_up.bias = -4.0)."""
    torch.manual_seed(41)
    base = _tiny_cfg(ponder_calm=0.006, explore_ent=0.4, explore_rand=0.1, pass0_full=1, calm_later=1.0,
                     calm_focus=True, rand_is=3.0)
    m0 = SLM(replace(base, gate_drop=0.0)).double()
    _rand_nonzero(m0, seed=41)
    with torch.no_grad():
        m0.step_up.bias.fill_(-4.0)
        m0.step_up.weight.zero_()
        m0.halt.bias.fill_(5.0)
    m1 = SLM(replace(base, gate_drop=0.5)).double()
    m1.load_state_dict(m0.state_dict())

    idx = torch.randint(10, 35, (2, 16))
    idx[:, 0] = ASST
    m0.eval(); m1.eval()
    assert (m0(idx, thr=0.5)[0] - m1(idx, thr=0.5)[0]).abs().max().item() == 0.0

    m1.train()
    w = torch.ones(2, 16, dtype=torch.double)
    think = torch.ones(2, 16, dtype=torch.bool)
    calm = torch.ones(2, 16, dtype=torch.bool)

    def run_cfg(model, thin=False, alone=0.0):
        model.thin_fed = model.thin_once = model.thin_mlp = thin
        model.alone = alone
        torch.manual_seed(77)
        model.zero_grad(set_to_none=True)
        loss, _ = model.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True)
        loss.backward()
        return loss.item(), {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    ld, gd = run_cfg(m1, thin=False, alone=0.0)
    lt, gt = run_cfg(m1, thin=True, alone=0.0)
    lr_, gr = run_cfg(m1, thin=False, alone=1.0)
    assert abs(ld - lt) < 1e-10 and abs(ld - lr_) < 1e-10
    assert max((gd[k] - gt[k]).abs().max().item() for k in gd) < 1e-10
    assert max((gd[k] - gr[k]).abs().max().item() for k in gd) < 1e-10
    assert m1._u1_gdrop is None

    m0.train()
    l0, g0 = run_cfg(m0, thin=False, alone=0.0)
    assert abs(ld - l0) > 1e-3
    assert (gd["loop.0.out.weight"] - g0["loop.0.out.weight"]).abs().max().item() > 1e-5


def test_legacy_halt_mlp_zero_checkpoint_loads(tmp_path):
    """Checkpoints saved with dropped halt_mlp=0 still load cleanly; non-zero halt_mlp raises."""
    m = SLM(_tiny_cfg(step_gate_dx=True))
    m.tok = Vocab([f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(32)])
    save(m, tmp_path)
    p = tmp_path / "model.pt"
    ck = torch.load(p, map_location="cpu")
    ck["cfg"]["halt_mlp"] = 0
    torch.save(ck, p)
    m2 = load(str(p), "cpu")
    assert m2.c.step_gate_dx is True

    ck["cfg"]["halt_mlp"] = 16
    torch.save(ck, p)
    with pytest.raises(AssertionError, match="halt_mlp"):
        load(str(p), "cpu")


def test_v4_delib_save_load_and_swa_cooldown_exact_and_resume(tmp_path, monkeypatch):
    """Verify CLI roundtrip for v4/delib + Stage-3 SWA: exact average math, vocab.pt save_swa,
    and --stop-at / --start-step resume matches an uninterrupted SWA run bit-for-bit."""
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)

    common = [
        "--steps", "6", "--second-at", "2", "--fall", "4", "--eval-every", "6",
        "--batch-tokens", "512", "--lens", "256", "--workers", "1", "--stories", "", "--words", "",
        "--no-compile", "--seed", "0",
        "--anchor", "--lanes", "4", "--halt-best", "--halt-delta", "--step-gate", "16",
        "--step-gate-dx", "--calm-focus", "--rand-is", "8.0", "--gate-drop", "0.5",
        "--ponder-calm", "0.010", "--explore-ent", "0.2", "--explore-rand", "0.03",
        "--pass0-full", "stories", "--calm-later", "1.0", "--explore-mode", "p2",
        "--swa-cooldown", "--swa-every", "1",
    ]
    # 1) Uninterrupted 6-step run vs 2) --stop-at 5 / --start-step 5 resume (single-thread for bit-exact CPU check)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        out_full = tmp_path / "full"
        train.main(["--out", str(out_full)] + common)
        m_end = load(str(out_full / "model.pt"), "cpu")
        m_swa = load(str(out_full / "swa" / "model.pt"), "cpu")
        assert m_end.c.step_gate_dx is True and m_end.c.calm_focus is True and m_end.c.rand_is == pytest.approx(8.0) and m_end.c.gate_drop == pytest.approx(0.5)
        assert torch.load(out_full / "swa" / "model.pt", map_location="cpu")["swa_n"] == 3
        assert (m_end.state_dict()["loop.0.out.weight"] - m_swa.state_dict()["loop.0.out.weight"]).abs().max().item() > 1e-6

        out_res = tmp_path / "res"
        train.main(["--out", str(out_res), "--stop-at", "5"] + common)
        assert torch.load(out_res / "swa" / "model.pt", map_location="cpu")["swa_n"] == 2
        train.main(["--out", str(out_res), "--resume", str(out_res / "model.pt"), "--start-step", "5"] + common)
        m_swa_res = load(str(out_res / "swa" / "model.pt"), "cpu")
        assert torch.load(out_res / "swa" / "model.pt", map_location="cpu")["swa_n"] == 3
        for k, v in m_swa.state_dict().items():
            if v.is_floating_point():
                assert (v - m_swa_res.state_dict()[k]).abs().max().item() == 0.0, f"resume SWA mismatch on {k}"
    finally:
        torch.set_num_threads(old_threads)

    # 3) Direct save_swa() check with word table (vocab.pt averaged cleanly alongside model.pt)
    mv = SLM(_tiny_cfg(step_gate_dx=True))
    mv.tok = Vocab([f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(32)])
    sd1 = {k: v.detach().cpu().float().clone() for k, v in mv.state_dict().items() if v.is_floating_point()}
    with torch.no_grad():
        for p in mv.parameters():
            p.add_(0.2)
    sd2 = {k: v.detach().cpu().float().clone() for k, v in mv.state_dict().items() if v.is_floating_point()}
    swa_sum = {k: sd1[k] + sd2[k] for k in sd1}
    swa_dir = tmp_path / "swa_words"
    train.save_swa(mv, swa_sum, 2, swa_dir, step=6)
    mv_loaded = load(str(swa_dir / "model.pt"), "cpu")
    assert (mv_loaded.state_dict()["vocab"] - 0.5 * (sd1["vocab"] + sd2["vocab"])).abs().max().item() < 1e-6
    assert (mv_loaded.state_dict()["loop.0.out.weight"] - 0.5 * (sd1["loop.0.out.weight"] + sd2["loop.0.out.weight"])).abs().max().item() < 1e-6

    # 4) Save/load roundtrip on SWA checkpoint
    idx = torch.full((1, m_swa.c.chunk), PAD, dtype=torch.long)
    idx[0, :6] = torch.tensor([USER, 20, ASST, 21, 22, EOT])
    with tempfile.TemporaryDirectory() as d:
        save(m_swa, d)
        m2 = load(str(Path(d) / "model.pt"))
        assert (m_swa.eval()(idx)[0] - m2.eval()(idx)[0]).abs().max().item() < 1e-6
