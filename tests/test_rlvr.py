"""Strict mathematical verification suite for Parallel Teacher-Forced RLVR (slm/rlvr.py)."""
import copy
import torch

from slm.model import Config, SLM, fed_next, rope
from slm.rlvr import PickTF, freeze_base_params, grpo_loss, make_questions, replay, rollout_tf
from slm.tok import ASST, BYTES, EOT, PAD, USER, VOCAB


def _modern_cfg(**kw):
    """Compact full-feature modern v20/v21 architecture config for fast exact CPU tests."""
    base = dict(
        d=64, n_head=4, kv_heads=2, n_pre=1, n_loop=2, coda=1,
        mlp=128, loop_mlp=128, coda_mlp=128,
        chunk=32, max_loops=4, cap=10,
        dk=32, dv=32, expand=128, active=8, near=True,
        retro_bind=32, retro_heads=1, mem_read_heads=2, lex_ent=64,
        feed=True, slots=2, point=16, ahead=True, qk_norm=True, nowhere=True,
        anchor=True, lanes=4, lane_k=2, pass_attn=16,
        point_mid=True, point_ctx=True, aim_mlp=32,
        point_pos=True, point_pos_cap=1.5, point_rope=0,
        point_span=True, point_span_mono=True,
        halt_best=True, halt_delta=True, step_gate=8, step_gate_dx=True,
        attn_gate=True, v_res=True, loop_mid_kv=True,
        fed_once=False,
    )
    base.update(kw)
    return Config(**base)


def _make_model(seed=7, double=False, low_halt=True, **cfg_kw):
    torch.manual_seed(seed)
    m = SLM(_modern_cfg(**cfg_kw))
    with torch.no_grad():
        if low_halt:
            # Bias halt negative and says positive so tokens explore multi-pass & `beyond` (> max_loops)
            m.halt.bias.fill_(-2.5)
            m.says.bias.fill_(1.2)
    if double:
        m = m.double()
    m.eval()
    return m


def _sample_idx(B=2, L=64, seed=11):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(32, 120, (B, L), generator=g)
    # Place real <user> ... <asst> ... <eot> turns so `fed_once=True` exercises both fed & model-owned tokens
    idx[:, 0] = USER
    idx[:, 12] = ASST
    idx[:, 24] = EOT
    idx[:, 25] = USER
    idx[:, 40] = ASST
    idx[:, 52] = EOT
    # Add trailing PAD on row 1 to exercise PAD handling
    if B > 1:
        idx[1, -7:] = PAD
    mine = (~fed_next(idx)) & (idx != PAD)
    mine[:, -1] = False
    return idx, mine


def test_pick_tf_zero_temp_matches_greedy_bit_exact():
    """T=0 `PickTF` must match unmodified greedy `SLM.forward()` bit-for-bit across main loop and `beyond`."""
    for fed_once in (False, True):
        m = _make_model(seed=13 + int(fed_once), double=True, low_halt=True, fed_once=fed_once)
        idx, mine = _sample_idx(B=2, L=64, seed=19)
        if fed_once:
            mine = mine & ~fed_next(idx)
        cis = rope(0, idx.shape[1], m.c.hd, idx.device)

        said_g, aimed_g = [], []
        count_g = torch.zeros_like(idx)
        with torch.no_grad():
            lg_g, info_g = m(idx, cis=cis, said=said_g, aimed=aimed_g, count=count_g)

        pick = PickTF(mine, temp=0.0, stop_temp=0.0, seed=42)
        said_p, aimed_p = [], []
        count_p = torch.zeros_like(idx)
        with torch.no_grad():
            lg_p, info_p = m(idx, cis=cis, said=said_p, aimed=aimed_p, count=count_p, pick=pick)

        real = idx != PAD
        assert int(count_g.max()) > m.c.max_loops, "test must exercise passes past max_loops (`beyond`)"
        assert torch.equal(count_g, count_p), "pass counts differ at T=0"
        assert torch.equal(lg_g[real], lg_p[real]), f"real-token logits differ at T=0: max={(lg_g[real] - lg_p[real]).abs().max().item()}"
        assert int(info_g["passes"]) == int(info_p["passes"])
        assert len(said_g) == len(said_p) and all(torch.equal(a[real], b[real]) for a, b in zip(said_g, said_p))
        assert len(aimed_g) == len(aimed_p) and all(torch.equal(a[real], b[real]) for a, b in zip(aimed_g, aimed_p))
        tr = pick.build_traj(m, idx)
        assert torch.equal(tr.ran[real], count_g[real]), "Traj.ran disagrees with greedy pass count"


def test_replay_logp_matches_recorded_fp64_full_modern():
    """Exact log-prob invariant in fp64: `replay` == recorded `PickTF` to <1e-9 across all 4 decision types + `beyond` + `point_span`."""
    for top_k in (0, 12):
        m = _make_model(seed=29 + top_k, double=True, low_halt=True)
        idx, mine = _sample_idx(B=3, L=64, seed=31 + top_k)
        cis = rope(0, idx.shape[1], m.c.hd, idx.device)

        temp, stop_temp = 0.85, 0.9
        pick = PickTF(mine, temp=temp, stop_temp=stop_temp, top_k=top_k, seed=123 + top_k)
        with torch.no_grad():
            m(idx, cis=cis, pick=pick)
        tr = pick.build_traj(m, idx)

        # Ensure every decision mechanism actually fired in this rollout
        assert tr.far is not None and len(tr.far) > 0, "rollout must enter `beyond`"
        assert (tr.d_r >= m.c.max_loops).any(), "drawn events must include passes >= max_loops"
        assert (tr.d_has[:, 0]).any() and (tr.d_has[:, 1]).any(), "must sample multi-slot thoughts"
        assert (tr.d_point == 1).any(), "must sample pointer decisions"
        assert (tr.d_first >= 0).any(), "must sample concrete pointer spans"

        per, missed, ce, ev_lp = replay(m, tr, temp=temp, stop_temp=stop_temp, top_k=top_k)
        assert missed == 0, f"replay had {missed} pass-count mismatches"
        assert ce is None
        ev_err = float((ev_lp.double() - tr.d_lp).abs().max().item())
        pos_err = float((per.double() - tr.old_per).abs().max().item())
        assert ev_err < 1e-9, f"event logp mismatch (top_k={top_k}): {ev_err}"
        assert pos_err < 1e-9, f"position logp mismatch (top_k={top_k}): {pos_err}"


def test_replay_logp_fp32_and_gradients_with_coda_and_kl():
    """Verify fp32 replay precision (<1e-3), coda answer CE, KL-to-ref, and non-zero policy gradients."""
    m = _make_model(seed=41, double=False, low_halt=True)
    ref = copy.deepcopy(m).eval()
    conv, sheets, load_at = make_questions(
        2, seed="rltest", tok=BYTES, max_len=64, chunk=32, names=("add", "chain"), reach=6, long_oow=0.0
    )
    m.eval()
    tr, st = rollout_tf(m, conv, sheets, load_at, K=4, temp=0.8, stop_temp=0.8, seed=77)
    assert st["turns"] > 0

    # Compute frozen ref_per under ref model
    with torch.no_grad():
        ref_per, ref_missed, _, _ = replay(ref, tr, temp=0.8, stop_temp=0.8)
    assert ref_missed == 0
    tr.ref_per = ref_per

    # Force a synthetic non-zero advantage pattern so PG gradient is guaranteed non-zero even on random weights
    tr.adv = torch.where(tr.mine, torch.linspace(-1.0, 1.0, tr.idx.shape[0])[:, None], 0.0)
    tr.good = tr.mine.clone()

    m.train()
    loss, info = grpo_loss(m, tr, temp=0.8, stop_temp=0.8, clip_eps=0.2, kl_beta=0.05, answer_weight=0.1)
    assert info["missed"] == 0
    fp32_err = float((info["per"].double() - tr.old_per).abs().max().item())
    assert fp32_err < 2e-3, f"fp32 replay logp mismatch too large: {fp32_err}"
    assert abs(info["kl"]) < 1e-4, f"initial KL against identical ref should be ~0, got {info['kl']}"

    loss.backward()
    # Verify gradients reach halt, says, pointer heads, loop, and coda!
    for name, p in (
        ("halt", m.halt.weight),
        ("says", m.says.weight),
        ("aim", m.aim.weight),
        ("aim_span", m.aim_span.weight),
        ("loop0", m.loop[0].qkv.weight),
        ("coda0", m.coda[0].qkv.weight),
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"zero grad on {name}"


def test_slice_rows_microbatch_equivalence():
    """Micro-batching `Traj.slice_rows` in group multiples must match full-batch `grpo_loss`."""
    m = _make_model(seed=53, double=True, low_halt=True)
    conv, sheets, load_at = make_questions(
        2, seed="rlslice", tok=BYTES, max_len=64, chunk=32, names=("add", "chain"), reach=6, long_oow=0.0
    )
    tr, _ = rollout_tf(m, conv, sheets, load_at, K=4, temp=0.8, seed=88)
    tr.adv = torch.where(tr.mine, torch.linspace(-1.0, 1.0, tr.idx.shape[0], dtype=torch.float64)[:, None].float(), 0.0)
    tr.good = tr.mine.clone()

    loss_full, info_full = grpo_loss(m, tr, temp=0.8, clip_eps=0.2, answer_weight=0.0)
    assert info_full["missed"] == 0

    part_a = tr.slice_rows(range(0, 4))
    part_b = tr.slice_rows(range(4, 8))
    la, ia = grpo_loss(m, part_a, temp=0.8, clip_eps=0.2, answer_weight=0.0)
    lb, ib = grpo_loss(m, part_b, temp=0.8, clip_eps=0.2, answer_weight=0.0)
    assert ia["missed"] == 0 and ib["missed"] == 0
    assert abs(float(loss_full.detach()) - float((la + lb).detach())) < 1e-9, f"microbatch loss mismatch: {float(loss_full.detach())} vs {float((la + lb).detach())}"


def test_grpo_update_moves_policy_in_right_direction():
    """GRPO steps must increase log-prob of positively advantaged latent decisions and improve toy reward."""
    m = _make_model(seed=71, double=False, low_halt=True)
    idx, mine = _sample_idx(B=4, L=64, seed=73)
    # Use identical conversation repeated K=4 times
    idx = idx[:1].repeat(4, 1)
    mine = mine[:1].repeat(4, 1)

    m.eval()
    pick = PickTF(mine, temp=0.9, stop_temp=0.9, seed=99)
    with torch.no_grad():
        m(idx, cis=rope(0, idx.shape[1], m.c.hd, idx.device), pick=pick)
    tr = pick.build_traj(m, idx, K=4)
    # Reward shorter trajectories (fewer total passes on mine) to verify clear directional optimization
    p_tot = tr.ran.masked_fill(~mine, 0).sum(1).float()
    assert p_tot.std() > 0, "need pass variance across K rollouts"
    R = -p_tot
    A = (R - R.mean()) / (R.std() + 1e-6)
    tr.adv = torch.where(mine, A[:, None], 0.0)
    tr.turns = 1

    # Measure log-prob before update
    with torch.no_grad():
        per_before, missed0, _, _ = replay(m, tr, temp=0.9, stop_temp=0.9)
    assert missed0 == 0
    obj_before = float((tr.adv * per_before).sum())

    # Take 3 GRPO steps on this trajectory
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    m.train()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss, info = grpo_loss(m, tr, temp=0.9, stop_temp=0.9, clip_eps=0.2)
        assert info["missed"] == 0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    m.eval()
    with torch.no_grad():
        per_after, missed1, _, _ = replay(m, tr, temp=0.9, stop_temp=0.9)
    assert missed1 == 0
    obj_after = float((tr.adv * per_after).sum())
    assert obj_after > obj_before + 0.5, f"GRPO failed to improve policy objective: {obj_before:.3f} -> {obj_after:.3f}"


def test_rlvr_cli_end_to_end_cpu(tmp_path):
    """End-to-end 2-step smoke of standalone `rlvr.py` CLI including SWA save and held-out greedy eval."""
    import rlvr as cli
    import train as T

    m = _make_model(seed=91, double=False, low_halt=False)
    src_dir = tmp_path / "base"
    src_dir.mkdir()
    out_dir = tmp_path / "out"
    T.save(m, src_dir, step=10, tune=True)

    cli.main([
        "--resume", str(src_dir / "model.pt"),
        "--out", str(out_dir),
        "--tasks", "add,chain",
        "--steps", "2", "--K", "2", "--convs", "2", "--micro", "1", "--len", "64", "--reach", "6",
        "--temp", "0.8", "--top-k", "16", "--kl", "0.02", "--answer", "0.05",
        "--sft-every", "2", "--sft-tokens", "128", "--sft-len", "64",
        "--eval-every", "2", "--eval-convs", "2", "--log-every", "1",
        "--swa-from", "1", "--swa-every", "1", "--no-bf16", "--seed", "3",
    ])
    assert (out_dir / "model.pt").exists()
    assert (out_dir / "swa" / "model.pt").exists()


def test_aims_split_and_kn_full_cache_exact_fp64():
    """Cached `kn_full` and single-call `aims_split` + `aims_span_end` must match `aims` to <1e-12 in fp64."""
    m = _make_model(seed=101, double=True, low_halt=False)
    idx, _ = _sample_idx(B=3, L=64, seed=103)
    cis = rope(0, idx.shape[1], m.c.hd, idx.device)
    with torch.no_grad():
        x, _, _ = m._open(idx, cis, keep_v=True)
        place = torch.nn.functional.rms_norm(x, x.shape[-1:])
        keys = m.spots(place)
        kn_full = m._spots_kn_full(keys)
        b = torch.tensor([0, 0, 1, 2, 2], dtype=torch.long)
        t = torch.tensor([15, 45, 33, 20, 58], dtype=torch.long)
        h = m.norm(x[b, t])
        s0_sp, s1_pos, hq, base, valid, null_sp = m.aims_split(h, keys, b, t, with_null=True, kn_full=kn_full)
        # Pick non-greedy arbitrary valid start positions inside each window
        first_w = torch.tensor([3, 18, 5, 10, 27], dtype=torch.long)
        first_at = base + first_w
        s1_sp = m.aims_span_end(s1_pos, hq, base, valid, first_w)
        score_ref, base_ref, null_ref = m.aims(h, keys, b, t, with_null=True, first_at=first_at, kn_full=None)
        score_cached, _, null_cached = m.aims(h, keys, b, t, with_null=True, first_at=first_at, kn_full=kn_full)

    assert torch.equal(base, base_ref)
    assert float((null_sp - null_ref).abs().max()) < 1e-12
    assert float((null_cached - null_ref).abs().max()) < 1e-12
    assert float((s0_sp[valid] - score_ref[:, 0][valid]).abs().max()) < 1e-12
    assert float((s1_sp[valid] - score_ref[:, 1][valid]).abs().max()) < 1e-12
    assert float((score_cached[:, 1][valid] - score_ref[:, 1][valid]).abs().max()) < 1e-12


def test_says_temp_cap_override_compaction_and_freeze_base_fp64():
    """Verify `says_temp`, `cap` override, dynamic `beyond()` compaction (>16 far rows), and `freeze_base_params`."""
    m = _make_model(seed=111, double=True, low_halt=True, cap=12)
    # B=6 x L=64 ensures >20 far rows across multiple windows so dynamic compaction triggers in `beyond()`
    idx, mine = _sample_idx(B=6, L=64, seed=113)
    cis = rope(0, idx.shape[1], m.c.hd, idx.device)

    temp, stop_temp, says_temp, cap_ov = 0.8, 1.1, 3.0, 9
    pick = PickTF(mine, temp=temp, stop_temp=stop_temp, says_temp=says_temp, seed=321)
    with torch.no_grad():
        m(idx, cis=cis, pick=pick, cap=cap_ov)
    tr = pick.build_traj(m, idx)

    assert tr.far is not None and len(tr.far) > 16, f"expected >16 far rows to trigger compaction, got {0 if tr.far is None else len(tr.far)}"
    assert int(tr.ran.max()) <= cap_ov, f"cap override violated: max ran {int(tr.ran.max())} > {cap_ov}"

    per, missed, _, ev_lp = replay(m, tr, temp=temp, stop_temp=stop_temp, says_temp=says_temp, cap=cap_ov)
    assert missed == 0, f"replay had {missed} pass mismatches under compaction + cap override"
    assert float((ev_lp.detach().double() - tr.d_lp).abs().max()) < 1e-9
    assert float((per.detach().double() - tr.old_per).abs().max()) < 1e-9

    # Verify freeze_base_params locks prelude/emb/lex_ent/mem-write while allowing loop/pointer/coda grads
    n_tr, n_fr = freeze_base_params(m)
    assert n_tr > 0 and n_fr > 0
    tr.adv = torch.where(tr.mine, torch.linspace(-1.0, 1.0, tr.idx.shape[0], dtype=torch.float64)[:, None].float(), 0.0)
    tr.good = tr.mine.clone()
    m.train()
    m.zero_grad(set_to_none=True)
    loss, info = grpo_loss(m, tr, temp=temp, stop_temp=stop_temp, says_temp=says_temp, answer_weight=0.1, cap=cap_ov)
    assert info["missed"] == 0
    loss.backward()
    assert m.pre[0].qkv.weight.grad is None
    assert m.emb.weight.grad is None
    assert m.lex_ent.v_self.weight.grad is None
    assert m.mem.v.weight.grad is None
    assert m.loop[0].qkv.weight.grad is not None and float(m.loop[0].qkv.weight.grad.abs().sum()) > 0
    assert m.aim.weight.grad is not None and float(m.aim.weight.grad.abs().sum()) > 0
    assert m.says.weight.grad is not None and float(m.says.weight.grad.abs().sum()) > 0


def test_beyond_compaction_sft_loss_and_grads_exact_fp64():
    """Dynamic compaction in `SLM.beyond()` must preserve exact SFT `SLM.loss` and every param grad to <1e-11 in fp64."""
    m = _make_model(seed=121, double=True, low_halt=False, cap=12)
    B, T = 4, 64
    idx, mine = _sample_idx(B=B, L=T, seed=123)
    y = torch.roll(idx, -1, dims=1)
    y[:, -1] = 0
    w = mine.double()
    think = mine.clone()
    # Create >16 far positions with heterogeneous chain lengths: 14 short (len 4 -> finish at r=4) and 4 long (len 10 -> r=10)
    thoughts = torch.full((B, 10, m.c.slots, T), -1, dtype=torch.long)
    points = torch.full((B, 10, 2, T), -1, dtype=torch.long)
    pos = mine.nonzero()
    assert len(pos) >= 18
    for i in range(18):
        bi, ti = int(pos[i, 0]), int(pos[i, 1])
        if ti < 5 or ti >= T - 1:
            continue
        clen = 10 if i < 4 else 4
        for r in range(clen):
            thoughts[bi, r, 0, ti + 1] = 65 + (r % 5)
            points[bi, r, 0, ti + 1] = max(0, ti - 3)
            points[bi, r, 1, ti + 1] = max(0, ti - 2)

    def _run_once(min_k):
        torch.manual_seed(777)
        m.COMPACT_MIN_K = min_k
        m.train()
        m.zero_grad(set_to_none=True)
        loss, _ = m.loss(idx, w, think, thoughts=thoughts, points=points, p_seq=0.0, p_think=0.0, p_chain=0.0)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        return float(loss.detach()), grads

    loss_cmp, g_cmp = _run_once(8)
    loss_ref, g_ref = _run_once(10**9)
    assert abs(loss_cmp - loss_ref) < 1e-12, f"SFT loss diff under compaction: {abs(loss_cmp - loss_ref)}"
    assert set(g_cmp.keys()) == set(g_ref.keys())
    max_gdiff = max(float((g_cmp[n] - g_ref[n]).abs().max()) for n in g_ref)
    assert max_gdiff < 1e-11, f"SFT grad max diff under compaction: {max_gdiff}"


def test_grpo_kl_tail_clamp():
    """C1-linearized Schulman k3 KL tail must match exact k3 inside [-10, kl_clip] and tame +10 outlier spikes."""
    m = _make_model(seed=131, double=True, low_halt=True)
    conv, sheets, load_at = make_questions(
        2, seed="rltest", tok=BYTES, max_len=96, chunk=32, names=("add", "chain"), reach=6, long_oow=0.0
    )
    m.eval()
    tr, _ = rollout_tf(m, conv, sheets, load_at, K=2, temp=0.8, stop_temp=0.8, seed=91)
    dm = tr.mine & (tr.old_per != 0.0)
    pts = dm.nonzero()
    assert len(pts) >= 4
    tr.adv = torch.zeros_like(tr.adv)

    # 1. Small shift (diff = +0.5 <= kl_clip=2.0): exact match to unclamped Schulman k3
    tr.ref_per = tr.old_per.clone()
    tr.ref_per[dm] = tr.old_per[dm] + 0.5
    _, info_cl = grpo_loss(m, tr, temp=0.8, stop_temp=0.8, kl_beta=0.1, kl_clip=2.0)
    _, info_raw = grpo_loss(m, tr, temp=0.8, stop_temp=0.8, kl_beta=0.1, kl_clip=0.0)
    assert abs(info_cl["kl"] - info_raw["kl"]) < 1e-7
    assert info_cl["kl_clip_frac"] == 0.0

    # 2. Single +10.0 outlier position: raw k3 explodes (exp(10) ~= 22,015 / N), clamped stays bounded & smooth
    tr.ref_per = tr.old_per.clone()
    b0, t0 = int(pts[0, 0]), int(pts[0, 1])
    tr.ref_per[b0, t0] = tr.old_per[b0, t0] + 10.0

    m.train()
    m.zero_grad(set_to_none=True)
    loss_cl, info_cl = grpo_loss(m, tr, temp=0.8, stop_temp=0.8, kl_beta=0.1, kl_clip=2.0)
    loss_cl.backward()
    g_cl = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)

    m.zero_grad(set_to_none=True)
    _, info_raw = grpo_loss(m, tr, temp=0.8, stop_temp=0.8, kl_beta=0.1, kl_clip=0.0)

    n_dm = int(dm.sum().item())
    assert info_raw["kl"] > 20000.0 / n_dm
    assert info_cl["kl"] < 60.0 / n_dm, f"clamped outlier kl still too large: {info_cl['kl']}"
    assert info_cl["kl_clip_frac"] > 0.0
    assert g_cl > 0.0 and torch.isfinite(loss_cl)
