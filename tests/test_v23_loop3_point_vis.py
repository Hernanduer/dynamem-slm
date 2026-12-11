"""Comprehensive verification for v23 (`n_loop=3` + 2-channel signed query-conditioned `point_vis`).

Checks:
  1. Exact base weight count (2,568,325 -> 3,062,225 = +493,128 loop.2 + 772 aim_vis) & Muon/AdamW partition.
  2. Exact zero-init parity (`point_vis=True` at init == `point_vis=False`).
  3. `n_loop=3` `blocks_rows` (`thin_mlp=True`, multi-layer `kv_mid`) vs `blocks` fp64 exact parity.
  4. Full `forward`/`beyond` (incl. silent gap + compaction + chunk slide) vs `step`/`prefill` fp64 exact parity
     with `n_loop=3` + `point_vis=True` and NONZERO `aim_vis`.
  5. Exact RLVR `PickTF` rollout vs `replay` parity (`missed=0`, `<1e-11` fp64 & `<1e-5` fp32) with `n_loop=3` + `point_vis=True`.
  6. Existing CoT compatibility across ALL task archetypes (revisit, consec-overlap/backtrack, 0%-revisit) +
     gradients on `aim_vis` & `loop.2` + signed dual-mode capability proof (no CoT redefinition needed).
  7. Save/load checkpoint roundtrip.
"""
import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm.data import afar, fed, pointed
from slm.model import SLM, Config, fed_next, load, rope, save
from slm.rlvr import PickTF, make_questions, replay
import slm.tasks as tasks
from slm.tasks import unpack
from slm.tok import ASST, BOS, END, EOT, PAD, USER, Vocab
import train as train_mod


def _flagship_cfg(n_loop=3, point_vis=True, words=16384):
    kw = dict(train_mod.BASE)
    kw.update(
        small_emb=bool(words),
        expand=4096,
        words=words,
        in_proj=bool(words),
        head=32,
        kv_heads=2,
        mlp=768,
        loop_mlp=1024,
        coda_mlp=768,
        n_loop=n_loop,
        dw=80,
        id_dim=32,
        max_loops=8,
        cap=100,
        slots=2,
        feed=True,
        point=64,
        ahead=True,
        nowhere=True,
        chunk=256,
        dv=128,
        near=True,
        anchor=True,
        lanes=8,
        lane_k=4,
        pass_attn=32,
        halt_best=True,
        halt_delta=True,
        step_gate=16,
        step_gate_dx=True,
        attn_gate=True,
        v_res=True,
        loop_mid_kv=True,
        pre_canon=True,
        explore_mode="p2",
        ponder_calm=0.01,
        explore_ent=0.2,
        explore_rand=0.03,
        pass0_full=1,
        calm_later=1.0,
        calm_focus=True,
        rand_is=8.0,
        gate_drop=0.5,
        step_drop=0.05,
        whole_drop=0.08,
        point_mid=True,
        point_ctx=True,
        aim_mlp=64,
        point_pos=True,
        point_pos_cap=1.5,
        point_rope=0,
        point_span=True,
        point_span_mono=True,
        point_vis=point_vis,
        lex_ent=2048,
        retro_bind=128,
        retro_heads=1,
        mem_read_heads=2,
    )
    return Config(**kw)


def _tiny_cfg(n_loop=3, point_vis=True, chunk=16, max_loops=3, cap=8):
    return Config(
        d=48,
        n_head=3,
        head=16,
        kv_heads=1,
        mlp=96,
        loop_mlp=96,
        coda_mlp=64,
        coda=1,
        coda_n_head=2,
        coda_kv_heads=1,
        n_pre=2,
        n_loop=n_loop,
        max_loops=max_loops,
        cap=cap,
        chunk=chunk,
        dk=32,
        dv=32,
        expand=64,
        active=8,
        no_m=True,
        after_spot=True,
        qk_norm=True,
        fed_once=True,
        mem_gate=True,
        relu2=True,
        slots=2,
        feed=True,
        point=16,
        ahead=True,
        nowhere=True,
        near=True,
        anchor=True,
        lanes=4,
        lane_k=2,
        pass_attn=16,
        halt_best=True,
        halt_delta=True,
        step_gate=8,
        step_gate_dx=True,
        attn_gate=True,
        v_res=True,
        loop_mid_kv=True,
        pre_canon=True,
        point_mid=True,
        point_ctx=True,
        aim_mlp=16,
        point_pos=True,
        point_pos_cap=1.5,
        point_span=True,
        point_span_mono=True,
        point_vis=point_vis,
        mem_read_heads=2,
    )


def _enable_rich_weights(m, seed=7):
    """Give zero-init modules non-trivial weights so every branch (aim_vis, lanes, ares, etc.) is actively exercised."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name in (
                "aim_vis.weight", "aim_vis.bias", "aim_pos.weight", "aim_pos.bias",
                "aim_span.weight", "aim_span.bias", "aimed", "aimed_mid", "aimed_ctx",
                "fed", "anchor", "mhc_in", "ares_scale", "aim_up.weight", "aim_down.weight",
                "halt_delta", "halt_mag", "step_up.weight", "step_dx.weight",
            ):
                p.normal_(0.0, 0.35, generator=g)
        # Encourage multi-pass thinking and pointing so forward/beyond/step all exercise multiple passes
        m.halt.bias.fill_(-1.2)
        m.says.bias.fill_(1.2)
        m.says.weight.normal_(0.0, 0.2, generator=g)
        if hasattr(m, "none"):
            m.none.normal_(0.0, 0.05, generator=g)


def test_weight_counts_and_muon_partition():
    m_base = SLM(_flagship_cfg(n_loop=2, point_vis=False))
    m_v23 = SLM(_flagship_cfg(n_loop=3, point_vis=True))
    assert m_base.n_params() == 2_568_325, m_base.n_params()
    assert m_v23.n_params() == 3_062_225, m_v23.n_params()

    loop2_n = sum(p.numel() for n, p in m_v23.named_parameters() if n.startswith("loop.2."))
    vis_n = sum(p.numel() for n, p in m_v23.named_parameters() if n.startswith("aim_vis."))
    assert loop2_n == 493_128, loop2_n
    assert vis_n == 772, vis_n
    assert m_v23.n_params() - m_base.n_params() == loop2_n + vis_n

    hidden = [n for n, _ in m_v23.named_parameters() if train_mod.MUON.fullmatch(n)]
    assert len(hidden) == 38, len(hidden)
    assert "mem.q_extra.weight" in hidden and "mem.o_extra.weight" in hidden
    for k in ("loop.2.qkv.weight", "loop.2.proj.weight", "loop.2.fc.weight", "loop.2.out.weight"):
        assert k in hidden
    assert "aim_vis.weight" not in hidden
    assert "aim_vis.bias" not in hidden


def test_point_vis_zero_init_identity():
    torch.manual_seed(0)
    m0 = SLM(_tiny_cfg(n_loop=3, point_vis=False)).eval()
    m1 = SLM(_tiny_cfg(n_loop=3, point_vis=True)).eval()
    sd = m1.state_dict()
    for k, v in m0.state_dict().items():
        sd[k] = v.clone()
    m1.load_state_dict(sd)
    assert torch.all(m1.aim_vis.weight == 0)
    assert torch.all(m1.aim_vis.bias == 0)

    idx = torch.randint(16, 120, (2, 32))
    idx[:, 0], idx[:, 10] = USER, ASST
    l0, _ = m0(idx)
    l1, _ = m1(idx)
    assert (l0 - l1).abs().max().item() == 0.0


def test_loop3_blocks_rows_frozen_kv_fp64_parity():
    torch.manual_seed(11)
    m = SLM(_tiny_cfg(n_loop=3, point_vis=True, chunk=16)).double().eval()
    _enable_rich_weights(m, seed=11)
    B, T = 2, 32
    x = torch.randn(B, T, m.c.d, dtype=torch.float64)
    cis = rope(0, T, m.c.hd, x.device).double()
    v0 = torch.randn(B, m.c.kv_heads, T, m.c.hd, dtype=torch.float64)
    on0 = torch.ones(B, T, 1, dtype=torch.bool)
    lift0 = m.passes[0].double()
    y0, _, _, _, mid0, kv_mid0 = m.think(x, lift0, on0, cis, v0=v0)
    assert len(mid0) == 2 and len(kv_mid0) == 2

    # Pass 1: subset of tokens still active; compare dense `blocks` vs `blocks_rows(..., kv_mid=kv_mid0)`
    on1 = torch.zeros(B, T, 1, dtype=torch.bool)
    on1[0, [3, 7, 15, 22, 31], 0] = True
    on1[1, [1, 14, 17, 29], 0] = True
    b, t = on1[..., 0].nonzero(as_tuple=True)
    x1 = x.clone()
    x1[b, t] = torch.randn(len(b), m.c.d, dtype=torch.float64)
    lift1 = m.passes[1].double()

    y_ref, mid_ref = m.blocks(x1, lift1, on1, cis, v0=v0, mid=mid0)
    yk_got, mid_got, kv_got = m.blocks_rows(x1, lift1, cis, b, t, on=on1, v0=v0, mid=mid0, kv_mid=kv_mid0)
    assert (yk_got - y_ref[b, t]).abs().max().item() < 1e-11
    for i in range(2):
        assert (mid_got[i] - mid_ref[i]).abs().max().item() < 1e-11

    # Pass 2 with a subset of (b, t) now stopped (tests `keep` preservation in BOTH loop[1] and loop[2]!)
    on2 = on1.clone()
    on2[0, [3, 15], 0] = False
    on2[1, [14], 0] = False
    x2 = x1.clone()
    x2[on2[..., 0]] = torch.randn(int(on2.sum()), m.c.d, dtype=torch.float64)
    lift2 = m.passes[2].double()
    y_ref2, mid_ref2 = m.blocks(x2, lift2, on2, cis, v0=v0, mid=mid_ref)
    yk_got2, mid_got2, _ = m.blocks_rows(x2, lift2, cis, b, t, on=on2, v0=v0, mid=mid_got, kv_mid=kv_got)
    keep2 = on2[b, t, 0]
    assert (yk_got2[keep2] - y_ref2[b[keep2], t[keep2]]).abs().max().item() < 1e-11
    for i in range(2):
        assert (mid_got2[i] - mid_ref2[i]).abs().max().item() < 1e-11


def test_forward_beyond_vs_step_prefill_fp64_parity():
    """Bit-exact fp64 parity between `forward()`/`beyond()` and `step()`/`prefill()` with `n_loop=3`,
    `point_vis=True`, NONZERO `aim_vis`, chunk sliding (3 chunks = 48 tok), `beyond()`, and dynamic compaction."""
    torch.manual_seed(17)
    cfg = _tiny_cfg(n_loop=3, point_vis=True, chunk=16, max_loops=3, cap=8)
    m = SLM(cfg).double().eval()
    _enable_rich_weights(m, seed=17)
    m.COMPACT_MIN_K = 2  # force compaction inside beyond()

    # Build 2 conversations spanning 3 chunks (48 tokens): USER prompt (prefillable) + ASST multi-pass reply
    B, T = 2, 48
    idx = torch.randint(32, 120, (B, T))
    idx[:, 0] = USER
    idx[:, 19] = ASST
    idx[:, 35] = EOT
    idx[:, 36] = USER
    idx[:, 40] = ASST
    idx[:, 47] = EOT

    aimed_fwd = []
    said_fwd = []
    logits_fwd, info_fwd = m(idx, overlay=True, thr=0.5, aimed=aimed_fwd, said=said_fwd)

    # Verify multi-pass & pointing actually happened across BOTH main and beyond passes!
    total_pointed = sum(int((a[..., 0] >= 0).sum().item()) for a in aimed_fwd)
    assert total_pointed > 0, "test setup must exercise actual pointer emissions"
    assert len(aimed_fwd) > cfg.max_loops - 1, "test setup must enter beyond()"

    # Run `step()` one token at a time (including `prefill()` on initial USER prompt)
    st = m.init_state(B, idx.device)
    # Match `forward` by running `prefill` on prefix and `step` on the rest
    n_pre = m.prefill(idx, st, overlay=True)
    assert n_pre > 0
    step_logits = [None] * T
    for pos in range(n_pre, T):
        step_logits[pos] = m.step(idx[:, pos], st, overlay=True, thr=0.5)

    for pos in range(n_pre, T):
        diff = (logits_fwd[:, pos] - step_logits[pos]).abs().max().item()
        assert diff < 1e-11, f"pos={pos} max diff={diff}"
    assert int(st["passes"]) == int(info_fwd["passes"])

    # Also test pure `step()` from pos 0 (no prefill) AND verify `aimed` spans match bit-for-bit!
    st2 = m.init_state(B, idx.device)
    for pos in range(T):
        aimed_pos = []
        lg = m.step(idx[:, pos], st2, overlay=True, thr=0.5, aimed=aimed_pos)
        diff = (logits_fwd[:, pos] - lg).abs().max().item()
        assert diff < 1e-11, f"pure step pos={pos} max diff={diff}"
        for r_i, ap in enumerate(aimed_pos):
            if r_i < len(aimed_fwd):
                assert torch.equal(ap[:, 0], aimed_fwd[r_i][:, pos]), f"aimed mismatch pos={pos} r={r_i}"


def test_silent_pass_resets_v_prev_consistently():
    """Verify `v_prev` resets to 0 after a non-pointing pass while `v_hist` keeps prior visits."""
    m = SLM(_tiny_cfg(n_loop=3, point_vis=True, chunk=16)).eval()
    B, R, T = 1, 4, 32
    pts = torch.full((B, R, 2, T), -1, dtype=torch.int32)
    pts[0, 0, :, 20] = torch.tensor([4, 6])   # pass 0 visits [4..6]
    pts[0, 1, :, 20] = torch.tensor([-1, -1]) # pass 1 silent / nowhere
    pts[0, 2, :, 20] = torch.tensor([4, 5])   # pass 2 visits [4..5]
    b = torch.tensor([0, 0, 0, 0])
    r = torch.tensor([0, 1, 2, 3])
    t = torch.tensor([20, 20, 20, 20])
    base = torch.tensor([0, 0, 0, 0])
    vis = m.vis_from_points(pts, b, r, t, base)  # (4, 2, 32)
    # r=0: all zeros
    assert vis[0].abs().max().item() == 0.0
    # r=1: v_prev=1 on [4..6], v_hist=0.5 on [4..6]
    assert torch.all(vis[1, 0, 4:7] == 1.0) and vis[1, 0, 7:].sum().item() == 0.0
    assert torch.all(vis[1, 1, 4:7] == 0.5)
    # r=2 (after silent pass 1): v_prev=0 EVERYWHERE, v_hist still 0.5 on [4..6]
    assert vis[2, 0].sum().item() == 0.0
    assert torch.all(vis[2, 1, 4:7] == 0.5)
    # r=3 (after pass 2 hit [4..5]): v_prev=1 on [4..5], 0 at 6; v_hist=1.0 on [4..5], 0.5 at 6
    assert torch.all(vis[3, 0, 4:6] == 1.0) and vis[3, 0, 6].item() == 0.0
    assert torch.all(vis[3, 1, 4:6] == 1.0) and vis[3, 1, 6].item() == 0.5


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-11), (torch.float32, 1e-5)])
def test_rlvr_picktf_vs_replay_parity(dtype, tol):
    torch.manual_seed(29)
    cfg = _tiny_cfg(n_loop=3, point_vis=True, chunk=16, max_loops=3, cap=8)
    m = SLM(cfg).to(dtype=dtype).eval()
    _enable_rich_weights(m, seed=29)

    B, L = 2, 32
    idx = torch.randint(32, 120, (B, L))
    idx[:, 0] = USER
    idx[:, 12] = ASST
    idx[:, 28] = EOT
    idx[:, 29:] = PAD
    mine = (~fed_next(idx)) & (idx != PAD)
    mine[:, -1] = False

    pick = PickTF(mine, temp=0.8, stop_temp=0.8, says_temp=0.8, seed=42, device=idx.device)
    with torch.no_grad():
        m(idx, thr=0.5, pick=pick, cap=8)

    tr = pick.build_traj(m, idx, sets=None, load_at=None, K=1)
    tr.good = mine
    tr.pos_good = mine
    assert tr.points is not None and (tr.points >= 0).any(), "must record pointed spans during RLVR rollout"
    assert int(tr.ran.max().item()) > cfg.max_loops, "must exercise beyond() in RLVR rollout"

    m.train()
    per, missed, ce, ev_lp = replay(m, tr, temp=0.8, stop_temp=0.8, says_temp=0.8, thr=0.5, answer=True, cap=8)
    assert missed == 0, f"missed={missed}"
    max_diff = (ev_lp.double() - tr.d_lp.double()).abs().max().item()
    assert max_diff < tol, f"RLVR rollout vs replay max_diff={max_diff} (tol={tol})"
    # Verify gradients reach aim_vis and loop.2!
    (per.sum() + ce).backward()
    assert m.aim_vis.weight.grad is not None and torch.isfinite(m.aim_vis.weight.grad).all()
    assert m.aim_vis.weight.grad.abs().max().item() > 0.0
    assert m.loop[2].fc.weight.grad is not None and m.loop[2].fc.weight.grad.abs().max().item() > 0.0


def test_existing_cots_compatibility_and_dual_mode_signed_bias():
    """Verify existing CoTs across revisit, consec-overlap/backtrack, and 0%-revisit tasks train cleanly
    with zero CoT redefinition, finite losses/grads, and that `aim_vis` can simultaneously learn `+` (revisit)
    and `-` (avoid visited) conditioned on query state."""
    words = (ROOT / "slm" / "words.txt").read_text().split()
    tok = Vocab(words)
    archetypes = ["add", "mul", "var_if", "grid_steps", "rel_compose", "rules_branch", "world_track", "chain_multi"]
    conv, _, _ = make_questions(8, seed=123, tok=tok, max_len=256, chunk=64, names=archetypes, reach=36)
    thoughts, points = unpack(conv)
    point_rows = pointed(conv)
    fed_rows = fed(conv)
    far = afar(conv, 8)

    cfg = _tiny_cfg(n_loop=3, point_vis=True, chunk=64, max_loops=8, cap=40)
    cfg.words = len(tok)
    cfg.dw = 48
    cfg.id_dim = 16
    cfg.small_emb = True
    cfg.in_proj = True
    cfg.step_drop = 0.1
    cfg.whole_drop = 0.1
    m = SLM(cfg).train()
    m.tok = tok

    # Run SFT loss on real tasks batch (including step_drop & whole_drop)
    idx = conv[:, 0].long()
    mask = conv[:, 1]
    weight = torch.where(mask == 1, 1.0, torch.where(mask == 2, 4.0, torch.where(idx != PAD, 0.1, 0.0)))
    think = mask >= 1
    assert points is not None and len(point_rows) > 0, "real tasks batch must have pointer targets"

    loss, stats = m.loss(
        idx, weight, think,
        thoughts=thoughts.long(), points=points.long(), point_rows=point_rows,
        far=far, fed_rows=fed_rows,
        step_drop=0.1, whole_drop=0.1, point_ls=0.05,
    )
    assert torch.isfinite(loss), f"non-finite loss: {loss}"
    loss.backward()
    assert m.aim_vis.weight.grad is not None and torch.isfinite(m.aim_vis.weight.grad).all()
    assert m.aim_vis.bias.grad is not None and torch.isfinite(m.aim_vis.bias.grad).all()
    assert m.aim_vis.weight.grad.abs().max().item() > 0.0
    assert m.loop[2].fc.weight.grad is not None and m.loop[2].fc.weight.grad.abs().max().item() > 0.0
    assert m.loop[2].out.weight.grad is not None and m.loop[2].out.weight.grad.abs().max().item() > 0.0

    # Dual-mode capability test: one shared `aim_vis` simultaneously locks onto `v_prev` for `add`/`sp_v`
    # AND suppresses `v_hist` for DFS hop queries while keeping unvisited positions strictly 0.0!
    m2 = SLM(_tiny_cfg(n_loop=3, point_vis=True, chunk=16)).train()
    opt = torch.optim.Adam(m2.aim_vis.parameters(), lr=0.2)
    hq_revisit = torch.zeros(1, m2.c.d)
    hq_revisit[0, 0] = 2.0
    hq_avoid = torch.zeros(1, m2.c.d)
    hq_avoid[0, 1] = 2.0
    hq_both = torch.cat((hq_revisit, hq_avoid), 0)  # (2, d)
    vis = torch.zeros(2, 2, 32)
    # Query 0 (revisit/sp_v): slot 5 was just visited (v_prev=1, v_hist=0.5), slot 10 unvisited (0, 0)
    vis[0, 0, 5], vis[0, 1, 5] = 1.0, 0.5
    # Query 1 (DFS hop): slot 5 visited twice (v_prev=0, v_hist=1.0), slot 10 unvisited (0, 0)
    vis[1, 0, 5], vis[1, 1, 5] = 0.0, 1.0
    for _ in range(40):
        opt.zero_grad()
        vb = m2._aim_vis_bias(hq_both, vis, torch.float32)  # (2, 2, 32)
        # Want query 0 to pick visited slot 5; query 1 to pick unvisited slot 10 (suppressing slot 5)
        l_rev = torch.nn.functional.cross_entropy(vb[0, 0:1, [5, 10]], torch.tensor([0]))
        l_avd = torch.nn.functional.cross_entropy(vb[1, 0:1, [5, 10]], torch.tensor([1]))
        (l_rev + l_avd).backward()
        opt.step()
    with torch.no_grad():
        vb = m2._aim_vis_bias(hq_both, vis, torch.float32)
        assert m2.c.point_vis_cap == 1.0
        assert 0.9 < vb[0, 0, 5].item() <= 1.0, f"revisit boost out of calibrated cap=1.0 range: {vb[0, 0, 5].item()}"
        assert -1.0 <= vb[1, 0, 5].item() < -0.9, f"avoid penalty out of calibrated cap=1.0 range: {vb[1, 0, 5].item()}"
        assert vb[0, 0, 10].item() == 0.0 and vb[1, 0, 10].item() == 0.0


def test_save_load_roundtrip(tmp_path):
    m = SLM(_tiny_cfg(n_loop=3, point_vis=True)).eval()
    _enable_rich_weights(m, seed=31)
    save(m, str(tmp_path), step=10)
    m2 = load(str(tmp_path / "model.pt"), "cpu")
    assert m2.c.n_loop == 3 and m2.c.point_vis is True
    assert torch.equal(m.aim_vis.weight, m2.aim_vis.weight)
    assert torch.equal(m.aim_vis.bias, m2.aim_vis.bias)
    assert torch.equal(m.loop[2].fc.weight, m2.loop[2].fc.weight)


def test_res26_simple_hc_loopback_point_vis_parity():
    """Verify `SimpleHC + Loopback H=4` (`res26`) + `point_vis=True (cap=1.0)` exact weight count,
    fp64 `forward/beyond == step` parity, and RLVR `PickTF == replay` parity."""
    c_r6 = _flagship_cfg(n_loop=3, point_vis=False)
    c_r6.simple_hc = True
    c_r6.loopback = True
    c_r6.pass_attn_heads = 4
    c_v25 = copy.deepcopy(c_r6)
    c_v25.point_vis = True
    c_v25.point_vis_cap = 1.0
    m_r6 = SLM(c_r6)
    m_v25 = SLM(c_v25)
    assert m_r6.n_params() == 3_052_004, m_r6.n_params()
    assert m_v25.n_params() == 3_052_776, m_v25.n_params()
    assert m_v25.n_params() - m_r6.n_params() == 772

    cfg = _tiny_cfg(n_loop=3, point_vis=True, chunk=16, max_loops=3, cap=8)
    cfg.simple_hc = True
    cfg.loopback = True
    cfg.pass_attn_heads = 4
    cfg.point_vis_cap = 1.0
    torch.manual_seed(42)
    m = SLM(cfg).double().eval()
    _enable_rich_weights(m, seed=42)
    g = torch.Generator().manual_seed(43)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.startswith("lb_"):
                p.normal_(0.0, 0.35, generator=g)
    m.COMPACT_MIN_K = 2
    B, T = 2, 48
    x = torch.randint(32, 120, (B, T))
    x[:, 0], x[:, 19], x[:, 35], x[:, 36], x[:, 40], x[:, 47] = USER, ASST, EOT, USER, ASST, EOT
    aimed_fwd = []
    lf, _ = m(x, overlay=True, thr=0.5, aimed=aimed_fwd)
    assert len(aimed_fwd) > cfg.max_loops - 1 and sum(int((a[..., 0] >= 0).sum()) for a in aimed_fwd) > 0
    st = m.init_state(B, x.device)
    for pos in range(T):
        ls = m.step(x[:, pos], st, overlay=True, thr=0.5)
        assert (lf[:, pos] - ls).abs().max().item() < 1e-11, f"pos={pos}"

    mine = (~fed_next(x)) & (x != PAD)
    mine[:, -1] = False
    pick = PickTF(mine, temp=0.8, stop_temp=0.8, says_temp=0.8, seed=7, device=x.device)
    with torch.no_grad():
        m(x, thr=0.5, pick=pick, cap=8)
    tr = pick.build_traj(m, x, sets=None, load_at=None, K=1)
    tr.good = mine
    tr.pos_good = mine
    m.train()
    _, missed, _, ev_lp = replay(m, tr, temp=0.8, stop_temp=0.8, says_temp=0.8, thr=0.5, answer=True, cap=8)
    assert missed == 0
    assert (ev_lp.double() - tr.d_lp.double()).abs().max().item() < 1e-11
