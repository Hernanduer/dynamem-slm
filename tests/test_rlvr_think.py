"""Unit tests for Closed-Loop Outcome-Level Hybrid Thinking RLVR (`slm/rlvr_think.py`)."""
import copy
import math
import random

import torch

from slm import tasks as T
from slm.model import Config, SLM
from slm.rlvr_think import (
    ThinkProblem,
    ThinkTaskPool,
    _check_grid_steps,
    _check_kinship,
    _check_rules_branch,
    _check_short_span,
    _check_yes_no,
    _make_options_mc_checker,
    _make_story_pick_checker,
    _make_world_track_checker,
    _split_think_answer,
    freeze_think_rlvr_base,
    grpo_think_loss,
    replay_tokens,
    replay_tokens_per_pass,
    rollout_closed_loop,
)
from slm.tok import END, EOT, THINK, Vocab


def _tiny_model(double=False, seed=11, full=False):
    torch.manual_seed(seed)
    kw = dict(
        d=48, n_head=4, kv_heads=2, head=12, mlp=96, n_pre=1, n_loop=2, coda=1,
        chunk=32, max_loops=3, dk=24, dv=16, expand=64, active=4,
        feed=True, slots=2, point=16, nowhere=True, fed_once=True,
        halt_best=True, halt_delta=True,
    )
    if full:
        kw.update(
            cap=6, loopback=True, lanes=4, lane_k=2, pass_attn=8, pass_attn_heads=2,
            step_gate=8, step_gate_dx=True, attn_gate=True, v_res=True,
            loop_mid_kv=True, pre_canon=True, qk_norm=True,
            point_pos=True, point_span=True, point_mid=True, point_ctx=True,
            point_vis=True, retro_bind=16, lex_ent=32,
        )
    c = Config(**kw)
    m = SLM(c)
    if double:
        m = m.double()
    m.eval()
    return m


def test_closed_loop_rollout_and_replay_logp_exact_fp64():
    """Aligned ragged `rollout_closed_loop` (incl. shared `[ASST]` expansion, `_compact_state`,
    single- & multi-turn mixed lengths, `temp_asst`, `top_k`, and `max_think` force-close)
    must match one-pass `replay_tokens` to <1e-8 in fp64 on both base and full-feature models."""
    for full in (False, True):
        m = _tiny_model(double=True, seed=17 + int(full), full=full)
        with torch.no_grad():
            m.emb.weight[THINK].mul_(2.0)
            m.emb.weight[END].mul_(1.5)
        probs = [
            ThinkProblem((), "what is 5 + 5?", "fast_path", False, lambda a, t: True),
            ThinkProblem((("hi", "ok"),), "fifteen plus ten ?", "word_math", True, lambda a, t: False),
            ThinkProblem((), "A longer single-turn prompt to force ragged prompt lengths!", "grid_steps", True, lambda a, t: True),
        ]
        tr, _ = rollout_closed_loop(
            m, probs, K=4, temp=0.9, temp_asst=1.2, top_k=24, thr=0.5,
            max_gen=16, max_think=4, seed=99, explore_think=1,
        )
        assert tr.sampled_mask.any()
        assert tr.idx.shape[1] % m.c.chunk == 0
        with torch.no_grad():
            rep = replay_tokens(m, tr, thr=0.5, top_k=24)
        sm = tr.sampled_mask
        err = float((rep[sm].double() - tr.old_logp[sm].double()).abs().max().item())
        assert err < 1e-8, f"fp64 closed-loop rollout vs replay logp mismatch (full={full}): {err}"


def test_grpo_think_loss_gradients_and_zero_initial_kl():
    """Verify KL==0 against identical ref and non-zero policy gradients reach emb[THINK], loop, coda, and halt."""
    m = _tiny_model(double=False, seed=23, full=True)
    ref = copy.deepcopy(m).eval()
    probs = [
        ThinkProblem((), "5 + 1", "fast_path", False, lambda a, t: len(a) % 2 == 0),
        ThinkProblem((), "fifteen + ten ?", "word_math", True, lambda a, t: len(t) > 0),
    ]
    tr, _ = rollout_closed_loop(m, probs, K=4, temp=0.9, temp_asst=1.1, top_k=0, max_gen=12, max_think=5, seed=7)
    with torch.no_grad():
        tr.ref_logp = replay_tokens(ref, tr, thr=0.5, top_k=0)
    tr.adv = torch.tensor([1.0, -1.0, 0.5, -0.5, 1.0, -1.0, 0.5, -0.5])
    tr.n_active = int((tr.sampled_mask & (tr.adv[:, None] != 0.0)).sum().item())

    n_tr, n_fr = freeze_think_rlvr_base(m)
    assert n_tr > 0 and n_fr > 0 and m.emb.weight.requires_grad

    m.train()
    loss, info = grpo_think_loss(m, tr, thr=0.5, top_k=0, clip_eps=0.2, kl_beta=0.05, on_policy=True)
    assert abs(info["kl"]) < 1e-4, f"initial KL against identical ref should be ~0, got {info['kl']}"
    loss.backward()
    assert m.emb.weight.grad is not None and m.emb.weight.grad.abs().sum().item() > 0
    assert m.loop[0].qkv.weight.grad is not None and m.loop[0].qkv.weight.grad.abs().sum().item() > 0
    assert m.coda[0].qkv.weight.grad is not None and m.coda[0].qkv.weight.grad.abs().sum().item() > 0


def test_tier4_verifiers_and_zero_hack():
    """Verify 100% gold acceptance and zero empty/refusal/conflict acceptance across all 5 Tier-4 tasks."""
    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split())

    # Exact edge cases
    assert _check_grid_steps("lower-left", "lower-left")
    assert _check_grid_steps("lower left.", "lower-left")
    assert not _check_grid_steps("left", "lower-left")
    assert not _check_grid_steps("lower-left or right", "lower-left")
    assert _check_grid_steps("the parlor", "the parlor")
    assert _check_grid_steps("parlor.", "the parlor")
    assert not _check_grid_steps("the parlor or the attic", "the parlor")
    assert _check_grid_steps("A", "A")
    assert _check_grid_steps("the block A", "A")
    assert not _check_grid_steps("A or B", "A")
    assert not _check_grid_steps("a box near B", "A")
    assert _check_kinship("mother-in-law", "mother-in-law")
    assert not _check_kinship("mother", "mother-in-law")
    assert not _check_kinship("mother and aunt", "mother")
    assert not _check_kinship("I'm sorry, I'm not sure what you're asking.", "mother")
    assert _check_rules_branch("False.", "False")
    assert _check_rules_branch("not true", "False")
    assert not _check_rules_branch("True or False", "True")

    # D326 world_track verifiers: prior-room, transfer person names, "no one", counts, colored prev-container
    p_pr = "Dan stood in the shed. Dan picked up the ball. Dan went to the harbor. Dan entered the barn. Before the barn, where was the ball?"
    chk_pr = _make_world_track_checker(p_pr, "in the harbor")
    assert chk_pr("in the harbor", [])
    assert not chk_pr("in the barn", [])
    assert not chk_pr("in the barn or in the harbor", [])

    p_tr = "Mia passed the doll to Lucy. Who handed the doll to Lucy?"
    chk_tr = _make_world_track_checker(p_tr, "Mia")
    assert chk_tr("Mia.", [])
    assert not chk_tr("Lucy", [])
    assert not chk_tr("Mia and Lucy", [])

    p_no = "Andy picked up the ball. Andy dropped the ball. Who has the ball now?"
    chk_no = _make_world_track_checker(p_no, "no one")
    assert chk_no("no one", [])
    assert chk_no("Nobody.", [])
    assert not chk_no("Andy", [])
    assert not chk_no("no one, Andy", [])

    p_cnt = "Andy picked up the ball and the cup. How many objects is Andy carrying?"
    chk_cnt = _make_world_track_checker(p_cnt, "2")
    assert chk_cnt("2", [])
    assert chk_cnt("two.", [])
    assert not chk_cnt("1", [])
    assert not chk_cnt("1 or 2", [])

    p_col = "The green crib holds the car. The pink crib is empty. Move the car from the green crib to the pink crib. Where was the car right before it was moved to the pink crib?"
    chk_col = _make_world_track_checker(p_col, "the green crib")
    assert chk_col("the green crib", [])
    assert not chk_col("the pink crib", [])

    # Order-invariant Boxes multi-item set check & duplicate-drop rejection
    p_box = "Crate 1 contains the apple, the drum and the lamp. Crate 2 contains the ring. What is inside Crate 1?"
    chk_box = _make_world_track_checker(p_box, "the apple and the drum and the lamp")
    assert chk_box("the lamp and the apple and the drum", [])
    assert not chk_box("the apple and the drum", [])           # dropped 1 item -> 0
    assert not chk_box("the apple, the drum, the lamp, the ring", [])  # extra item -> 0
    assert not chk_box("nothing", [])

    p_emp = "Crate 1 contains the apple. Ann empties Crate 1. What is inside Crate 1?"
    chk_emp = _make_world_track_checker(p_emp, "nothing")
    assert chk_emp("Nothing.", [])
    assert not chk_emp("nothing, the apple", [])

    # 100 draws per Tier-4 generator: 100% gold pass, 0% empty/refusal pass
    for kind, fn in (
        ("grid_steps", T.t_grid_steps),
        ("rel_compose", T.t_rel_compose),
        ("rules_branch", T.t_rules_branch),
        ("world_track", T.t_world_track),
        ("story_pick", T.t_story_pick),
    ):
        r = random.Random(314)
        for _ in range(100):
            w = T.World(r, tok=tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1024
            prompt, pol = fn(w)
            gold = pol(None)
            if kind == "grid_steps":
                chk = lambda a, th, g=gold: _check_grid_steps(a, g)
            elif kind == "rel_compose":
                chk = lambda a, th, g=gold: _check_kinship(a, g)
            elif kind == "rules_branch":
                chk = lambda a, th, g=gold: _check_rules_branch(a, g)
            elif kind == "world_track":
                chk = _make_world_track_checker(prompt, gold)
            else:
                chk = _make_story_pick_checker(prompt, gold)
            assert chk(gold, []), f"{kind} rejected its own gold={gold!r} on prompt={prompt[-100:]!r}"
            assert not chk("", []), f"{kind} accepted empty answer"
            assert not chk("I'm sorry, I'm not sure what you're asking for.", []), f"{kind} accepted refusal"


def test_split_think_answer_and_task_pool():
    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split())
    gen = [THINK] + tok.enc("15 + 10 = 25") + [END] + tok.enc("25.") + [EOT]
    th, ans, unc, n_th = _split_think_answer(gen, tok)
    assert th == ["15 + 10 = 25"] and ans == "25." and not unc and n_th > 0

    gen_unc = [THINK] + tok.enc("still thinking") + [EOT]
    th2, ans2, unc2, _ = _split_think_answer(gen_unc, tok)
    assert th2 == ["still thinking"] and ans2 == "" and unc2

    pool = ThinkTaskPool(tok, mode="tier4", hard_p=0.5)
    probs = pool.sample(350, seed=42)
    kinds = {p.kind for p in probs}
    assert {"grid_steps", "rel_compose", "rules_branch", "world_track", "word_math", "reasoning", "meta_reset", "fast_path"} <= kinds
    assert all(not p.check_fn("", []) for p in probs)


def test_general_verifiers_and_pool():
    assert _check_yes_no("Yes.", "yes")
    assert _check_yes_no("False", "no")
    assert not _check_yes_no("Yes or no", "yes")
    assert not _check_yes_no("", "yes")

    assert _check_short_span("Arthur's Magazine", "Arthur's Magazine")
    assert _check_short_span("The answer is Arthur's Magazine.", "Arthur's Magazine")
    assert not _check_short_span("I'm sorry, I'm not sure.", "Arthur's Magazine")
    assert not _check_short_span("A " + " ".join(["filler"] * 40) + " Arthur's Magazine", "Arthur's Magazine")
    assert _check_short_span("No.", "no")
    assert not _check_short_span("Yes, not no", "no")

    opts = ThinkTaskPool._parse_options("Which one? which one: bees, rocks, car pools or earth?")
    assert opts == ["bees", "rocks", "car pools", "earth"]
    opts2 = ThinkTaskPool._parse_options("Q?\nOptions: alpha; beta; gamma")
    assert opts2 == ["alpha", "beta", "gamma"]

    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split())
    gpool = ThinkTaskPool(tok, mode="general", hard_p=0.5)
    gprobs = gpool.sample(250, seed=99)
    gkinds = {p.kind for p in gprobs}
    assert {"read_mc", "logic_mc", "folio_tr", "strategy_boolq", "world_track", "fast_path"} <= gkinds
    assert all(not p.check_fn("", []) for p in gprobs)
    assert all(not p.check_fn("I'm sorry, I'm not sure what you're asking.", []) for p in gprobs)

    # Tightened MC verifier must reject `;`-separated multi-option dumps & overly long dumps
    mc_chk = _make_options_mc_checker(["I have nerve pain", "I have a cold", "I am tired"], "I have nerve pain")
    assert mc_chk("I have nerve pain.", [])
    assert not mc_chk("I have nerve pain; I have other head glands.", [])
    assert not mc_chk("I have nerve pain " + "extra " * 20, [])

    # 100% context-grounded pool must exclude closed-book `sci_cs_mc` trivia and include `compound_mc`
    gr_pool = ThinkTaskPool(tok, mode="grounded", hard_p=0.5)
    assert len(gr_pool.sci_cs_mc) == 0
    gr_probs = gr_pool.sample(250, seed=101)
    gr_kinds = {p.kind for p in gr_probs}
    assert "sci_cs_mc" not in gr_kinds
    assert {"read_mc", "hotpot_qa", "logic_mc", "folio_tr", "world_track", "compound_mc", "fast_path"} <= gr_kinds

    # Anti-repetition, DSL leak guards, and compound_mc SFT/format cold-start
    from slm.rlvr_think import _has_dsl_leak, _has_think_repetition, compound_mc_sft_conv
    from slm.data import as_tensor
    assert _has_think_repetition(["The conclusion is False. The conclusion is False."])
    assert _has_think_repetition(["Go to W (left). Go to Y (right). Go to W (left). Go to Y (right). Go to W (left)."])
    assert not _has_think_repetition(["From Alice, we reach Bob as son. From Bob, we reach Cara as sister, giving daughter."])
    assert _has_dsl_leak(["A -> B => C"])
    assert not _has_dsl_leak(["Start at A at (0, 0). From A, go to B (right: 1, 0) at (1, 0)."])

    cmp_prob = gr_pool._compound_mc(random.Random(7))
    assert cmp_prob.format_fn is not None
    opts_tail = cmp_prob.prompt.split("which one: ", 1)[1].rstrip("?")
    opt0, rest_o = opts_tail.split("; ", 1)
    assert cmp_prob.format_fn(opt0)
    assert not cmp_prob.format_fn(opt0.split(",")[0])  # truncated half-option rejected!
    cconv = compound_mc_sft_conv(random.Random(7), 1024, tok)
    assert len(cconv.turns) >= 2
    batch_c, _, _ = as_tensor([cconv], 1024, 512, 1)
    assert batch_c.shape[0] == 1 and batch_c.shape[-1] == 1024


def test_explore_depth_rollout_and_per_pass_replay_exact_fp64():
    """Counterfactual `explore_depth` (shallow thr=0.0 vs deep thr=1.0 starting at `[ASST]`) and
    `replay_tokens_per_pass` (`SLM.forward(deep=True)` + `_coda_rows`) must match `SLM.step()` rollout
    `old_logp` to <1e-8 in fp64 across base, full-feature, and no-coda models."""
    for full, coda in ((False, 1), (True, 1), (False, 0)):
        m = _tiny_model(double=True, seed=31 + int(full) + 2 * coda, full=full)
        if coda == 0:
            kw = dict(
                d=48, n_head=4, kv_heads=2, head=12, mlp=96, n_pre=1, n_loop=2, coda=0,
                chunk=32, max_loops=3, dk=24, dv=16, expand=64, active=4,
                feed=True, slots=2, point=16, nowhere=True, fed_once=True,
                halt_best=True, halt_delta=True,
            )
            torch.manual_seed(41)
            m = SLM(Config(**kw)).double().eval()
        with torch.no_grad():
            m.emb.weight[THINK].mul_(2.0)
            m.emb.weight[END].mul_(1.5)
        probs = [
            ThinkProblem((), "what is 5 + 5?", "fast_path", False, lambda a, t: True),
            ThinkProblem((("hi", "ok"),), "fifteen plus ten ?", "word_math", True, lambda a, t: False),
        ]
        tr, st = rollout_closed_loop(
            m, probs, K=6, temp=0.9, temp_asst=1.2, top_k=24, thr=0.5,
            max_gen=12, max_think=4, seed=77, explore_think=1, explore_depth=2, depth_mode="direct",
        )
        assert tr.thr_map is not None and tr.depth_mode is not None
        assert st["sh_n"] == 2 and st["dp_n"] == 2
        assert abs(st["sh_avg_passes"] - 1.0) < 1e-6, f"shallow probe must run 1.0 pass/tok, got {st['sh_avg_passes']}"
        assert abs(st["dp_avg_passes"] - float(m.c.max_loops)) < 1e-6, (
            f"deep probe must run max_loops={m.c.max_loops} passes/tok, got {st['dp_avg_passes']}"
        )
        with torch.no_grad():
            pr = replay_tokens_per_pass(m, tr, thr=0.5, top_k=24, cap=m.c.max_loops)
            rep_plain = replay_tokens(m, tr, thr=0.5, top_k=24, cap=m.c.max_loops)
        sm = tr.sampled_mask
        err_roll = float((pr.cur[sm].double() - tr.old_logp[sm].double()).abs().max().item())
        err_plain = float((pr.cur[sm].double() - rep_plain[sm].double()).abs().max().item())
        assert err_roll < 1e-8, f"fp64 per-pass replay vs rollout mismatch (full={full}, coda={coda}): {err_roll}"
        assert err_plain < 1e-10, f"fp64 per-pass cur vs plain replay mismatch (full={full}, coda={coda}): {err_plain}"

        # Deep-probe rows must have exact multi-pass coverage (`R == max_loops`, all passes finite at sampled positions)
        deep_rows = (tr.depth_mode == 1).nonzero()[:, 0]
        assert pr.pass_logp.shape[0] == m.c.max_loops
        for dr in deep_rows.tolist():
            s_pos = sm[dr].nonzero()[:, 0]
            assert len(s_pos) > 0
            assert pr.pass_mask[:, dr, s_pos].all(), "every generated token on deep probe must run all passes"
            assert torch.isfinite(pr.pass_logp[:, dr, s_pos]).all()
            # Pass 0 of `[ASST]` (first sampled position, where all prior prompt tokens are identical)
            # must match a pure 1-pass `thr=0.0` replay at `[ASST]`!
            t0 = int(s_pos[0].item())
            tr_1p = tr.slice_rows([dr])
            tr_1p.thr_map = tr_1p.thr_map.clone()
            tr_1p.thr_map[0, t0:] = 0.0
            with torch.no_grad():
                lp_1p = replay_tokens(m, tr_1p, thr=0.5, top_k=0, cap=m.c.max_loops)[0, t0].double()
            err_p0 = abs(float(pr.pass_logp[0, dr, t0].double().item()) - float(lp_1p.item()))
            assert err_p0 < 1e-8, f"intermediate pass-0 coda_rows mismatch vs 1-pass forward (full={full}, coda={coda}): {err_p0}"


def test_per_pass_grpo_gradients_all_passes_and_halt():
    """Per-pass GRPO must produce 0 initial KL (both final & per-pass) against identical ref,
    and deliver non-zero gradients into EVERY pass vector `passes[0..R-1]`, `halt`, `step_gate`, `loop`, and `coda`."""
    m = _tiny_model(double=False, seed=53, full=True)
    ref = copy.deepcopy(m).eval()
    probs = [
        ThinkProblem((), "5 + 1", "fast_path", False, lambda a, t: len(a) % 2 == 0),
        ThinkProblem((), "fifteen + ten ?", "word_math", True, lambda a, t: len(t) > 0),
    ]
    tr, _ = rollout_closed_loop(
        m, probs, K=6, temp=0.9, temp_asst=1.1, top_k=0, max_gen=10, max_think=4,
        seed=19, explore_think=1, explore_depth=2, depth_mode="direct",
    )
    with torch.no_grad():
        rpr = replay_tokens_per_pass(ref, tr, thr=0.5, top_k=0, cap=m.c.max_loops)
        tr.ref_logp = rpr.cur
        tr.ref_pass_logp = rpr.pass_logp
        tr.ref_pass_mask = rpr.pass_mask
    # Ensure deep-probe rows (index 5 and 11) have positive advantage so PonderNet halt loss activates
    adv_vals = [-0.5, 0.5, -0.5, 0.5, -0.5, 1.0, -0.5, 0.5, -0.5, 0.5, -0.5, 1.0]
    tr.adv = torch.tensor(adv_vals, dtype=torch.float32)
    tr.n_active = int((tr.sampled_mask & (tr.adv[:, None] != 0.0)).sum().item())

    # `step_up` starts zero-initialized (identity gate), so make it non-zero to verify grad flow through step_down/step_dx too
    with torch.no_grad():
        if hasattr(m, "step_up"):
            m.step_up.weight.fill_(0.1)
    freeze_think_rlvr_base(m)
    m.train()
    loss, info = grpo_think_loss(
        m, tr, thr=0.5, top_k=0, clip_eps=0.2, kl_beta=0.05, on_policy=True, cap=m.c.max_loops,
        per_pass=True, pass_pg_weight=0.35, pass_kl_weight=1.0, halt_weight=0.15, halt_beta=0.02,
    )
    assert abs(info["kl"]) < 1e-4 and abs(info["kl_pass"]) < 1e-4, f"initial KLs must be ~0, got {info}"
    assert info["multi_frac"] > 0.0 and info["mean_passes"] > 1.0
    assert info["halt"] >= 0.0
    loss.backward()
    assert m.passes.grad is not None
    for r in range(m.c.max_loops):
        assert m.passes.grad[r].abs().sum().item() > 0, f"passes[{r}] received zero gradient!"
    assert m.halt.weight.grad is not None and m.halt.weight.grad.abs().sum().item() > 0
    assert m.halt.bias.grad is not None and m.halt.bias.grad.abs().sum().item() > 0
    assert m.loop[0].qkv.weight.grad is not None and m.loop[0].qkv.weight.grad.abs().sum().item() > 0
    assert m.coda[0].qkv.weight.grad is not None and m.coda[0].qkv.weight.grad.abs().sum().item() > 0
    for sg_attr in ("step_down", "step_up", "step_dx"):
        if hasattr(m, sg_attr):
            p = getattr(m, sg_attr).weight
            assert p.grad is not None and p.grad.abs().sum().item() > 0, f"{sg_attr} received zero gradient!"
    assert getattr(m, "_x_pre", None) is None and getattr(m, "_xs_halt", None) is None, "replay leaked _x_pre/_xs_halt"


def test_per_pass_audit_regressions():
    """Regression suite covering every audit finding:
    1. `thr != 0.5` mixed prompt lengths rollout vs replay parity
    2. `explore_mask` forces all `max_loops` passes (`rest=False`)
    3. `top_k=5` gives uniform full-softmax `pass_logp` across all passes while keeping `cur` rollout-exact
    4. `top_k=1` with `THINK` as argmax never produces NaN in `explore_think` / `explore_depth`
    5. Early `EOT` on deep probe keeps exact `dp_avg_passes == max_loops` even when siblings continue
    6. Multi-microbatch exact loss & gradient invariance (`eff_micro=2` vs full batch)
    7. `on_policy=False` (`epochs > 1`) engages PPO clipping on `pg_pass` via `old_pass_logp`."""
    # 1. Mixed prompt lengths at thr=0.3 must match fp64 rollout-vs-replay
    m64 = _tiny_model(double=True, seed=71, full=True)
    probs_mix = [
        ThinkProblem((), "hi?", "fast_path", False, lambda a, t: True),
        ThinkProblem((("a", "b"),), "this is a much longer multi-turn prompt for mixed lengths!", "word_math", True, lambda a, t: False),
    ]
    tr_t, _ = rollout_closed_loop(
        m64, probs_mix, K=2, temp=0.9, temp_asst=1.0, top_k=0, thr=0.3,
        max_gen=6, max_think=3, seed=5, cap_loops=m64.c.max_loops,
    )
    with torch.no_grad():
        pr_t = replay_tokens_per_pass(m64, tr_t, thr=0.3, top_k=0, cap=m64.c.max_loops)
    err_t = float((pr_t.cur[tr_t.sampled_mask].double() - tr_t.old_logp[tr_t.sampled_mask].double()).abs().max().item())
    assert err_t < 1e-8, f"thr=0.3 mixed-length rollout vs replay diverged: {err_t}"
    assert getattr(m64, "_x_pre", None) is None and getattr(m64, "_xs_halt", None) is None

    # 2. explore_mask forces every explored token to run all max_loops passes
    with torch.no_grad():
        pr_exp = replay_tokens_per_pass(m64, tr_t, thr=0.3, top_k=0, cap=m64.c.max_loops, explore_mask=tr_t.sampled_mask)
    assert pr_exp.pass_mask.shape[0] == m64.c.max_loops
    assert (pr_exp.pass_mask.sum(0)[tr_t.sampled_mask] == m64.c.max_loops).all(), "explore_mask did not run all passes!"

    # 3. top_k=5: cur matches top_k=5 rollout, while pass_logp[at] matches full-softmax top_k=0 (no +3.6 nat bias)
    tr_k5, _ = rollout_closed_loop(
        m64, probs_mix, K=4, temp=0.9, temp_asst=1.0, top_k=5, thr=0.5,
        max_gen=6, max_think=3, seed=9, explore_depth=2, depth_mode="direct",
    )
    with torch.no_grad():
        pr_k5 = replay_tokens_per_pass(m64, tr_k5, thr=0.5, top_k=5, cap=m64.c.max_loops)
        pr_k0 = replay_tokens_per_pass(m64, tr_k5, thr=0.5, top_k=0, cap=m64.c.max_loops)
    sm5 = tr_k5.sampled_mask
    assert float((pr_k5.cur[sm5].double() - tr_k5.old_logp[sm5].double()).abs().max().item()) < 1e-8
    assert float((pr_k5.pass_logp[pr_k5.pass_mask].double() - pr_k0.pass_logp[pr_k0.pass_mask].double()).abs().max().item()) < 1e-10

    # 4. top_k=1 with argmax == THINK must not crash or produce NaN in explore_think / explore_depth
    m_th = _tiny_model(double=False, seed=73, full=False)
    with torch.no_grad():
        m_th.emb.weight.zero_()
        m_th.emb.weight[THINK].fill_(50.0)
        m_th.emb.weight[EOT].fill_(1.0)
    tr_k1, _ = rollout_closed_loop(
        m_th, [ThinkProblem((), "hi?", "fast_path", False, lambda a, t: True)],
        K=6, temp=0.9, temp_asst=1.0, top_k=1, thr=0.5, max_gen=4, max_think=2,
        seed=11, explore_think=1, explore_depth=2, depth_mode="direct",
    )
    assert not torch.isnan(tr_k1.old_logp).any()
    # Counterfactual direct rollouts under top_k=1 sample #2 token (not THINK), so their unmasked top_k=1 logp is -inf (finite on free rollouts)
    assert torch.isfinite(tr_k1.old_logp[:3][tr_k1.sampled_mask[:3]]).all()

    # 5. Early EOT on deep probe keeps exact dp_avg_passes == max_loops when siblings keep running
    m_eot = _tiny_model(double=False, seed=79, full=False)
    with torch.no_grad():
        m_eot.emb.weight[EOT].mul_(3.0)
    _, st_eot = rollout_closed_loop(
        m_eot, probs_mix, K=6, temp=1.0, temp_asst=1.0, top_k=0, thr=0.5,
        max_gen=12, max_think=4, seed=13, explore_think=1, explore_depth=2, depth_mode="direct",
    )
    assert abs(st_eot["dp_avg_passes"] - float(m_eot.c.max_loops)) < 1e-6, f"early EOT skewed dp_avg_passes: {st_eot['dp_avg_passes']}"

    # 6. Multi-microbatch exact loss & gradient invariance (eff_micro=2 vs full batch B=8)
    m_mb = _tiny_model(double=False, seed=83, full=True)
    ref_mb = copy.deepcopy(m_mb).eval()
    tr_mb, _ = rollout_closed_loop(
        m_mb, probs_mix, K=4, temp=0.9, temp_asst=1.1, top_k=0, thr=0.5,
        max_gen=8, max_think=3, seed=17, explore_depth=2, depth_mode="direct",
    )
    tr_mb.adv = torch.tensor([-0.5, 0.5, -0.5, 1.0, 0.0, 0.0, -0.5, 1.0], dtype=torch.float32)
    tr_mb.n_active = int((tr_mb.sampled_mask & (tr_mb.adv[:, None] != 0.0)).sum().item())
    tr_mb.n_sampled = int(tr_mb.sampled_mask.sum().item())
    with torch.no_grad():
        rpr = replay_tokens_per_pass(ref_mb, tr_mb, thr=0.5, top_k=0, cap=m_mb.c.max_loops)
        tr_mb.ref_logp = rpr.cur
        tr_mb.ref_pass_logp = rpr.pass_logp
        tr_mb.ref_pass_mask = rpr.pass_mask
        # Slightly perturb model so KL > 0 and gradients are non-trivial across all terms
        m_mb.passes.add_(0.05)
    ref_tp = tr_mb.ref_pass_mask.sum(0)
    mp_all = ref_tp >= 2
    tr_mb.n_mp_active = int((mp_all & (tr_mb.adv[:, None] != 0.0)).sum().item())
    tr_mb.n_mid_kl = int((ref_tp - 1).clamp(min=0).sum().item())
    tr_mb.win_mp_adv_sum = float(torch.where(mp_all & (tr_mb.adv[:, None] > 0.0), tr_mb.adv[:, None].clamp(min=0.0), 0.0).sum().item())

    m_mb.train()
    m_mb.zero_grad(set_to_none=True)
    loss_full, info_full = grpo_think_loss(
        m_mb, tr_mb, thr=0.5, top_k=0, kl_beta=0.05, on_policy=True, cap=m_mb.c.max_loops,
        per_pass=True, pass_pg_weight=0.35, pass_kl_weight=1.0, halt_weight=0.15, halt_beta=0.02,
    )
    loss_full.backward()
    grads_full = {n: p.grad.clone() for n, p in m_mb.named_parameters() if p.grad is not None}

    m_mb.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for s0 in range(0, len(tr_mb.idx), 2):
        sub = tr_mb.slice_rows(range(s0, s0 + 2))
        l_sub, _ = grpo_think_loss(
            m_mb, sub, thr=0.5, top_k=0, kl_beta=0.05, on_policy=True, cap=m_mb.c.max_loops,
            per_pass=True, pass_pg_weight=0.35, pass_kl_weight=1.0, halt_weight=0.15, halt_beta=0.02,
        )
        l_sub.backward()
        loss_sum += float(l_sub.detach().item())
    assert abs(loss_sum - float(loss_full.detach().item())) < 1e-5, f"microbatch loss mismatch: {loss_sum} vs {loss_full.item()}"
    for n, g_f in grads_full.items():
        g_m = dict(m_mb.named_parameters())[n].grad
        diff = float((g_m - g_f).abs().max().item())
        assert diff < 1e-5, f"microbatch grad mismatch on {n}: {diff}"

    # 7. on_policy=False with old_pass_logp engages PPO clipping on pg_pass (different from on_policy=True when perturbed)
    tr_mb.old_pass_logp = info_full["pass_logp"].clone()
    with torch.no_grad():
        m_mb.passes.add_(0.4)  # large shift so ratio_mid moves away from 1.0
    _, info_on = grpo_think_loss(
        m_mb, tr_mb, thr=0.5, top_k=0, clip_eps=0.1, kl_beta=0.0, on_policy=True, cap=m_mb.c.max_loops,
        per_pass=True, pass_pg_weight=0.35, pass_kl_weight=0.0, halt_weight=0.0,
    )
    _, info_off = grpo_think_loss(
        m_mb, tr_mb, thr=0.5, top_k=0, clip_eps=0.1, kl_beta=0.0, on_policy=False, cap=m_mb.c.max_loops,
        per_pass=True, pass_pg_weight=0.35, pass_kl_weight=0.0, halt_weight=0.0,
    )
    assert abs(info_off["pg_pass"] - info_on["pg_pass"]) > 1e-3, (
        f"on_policy=False did not use old_pass_logp for PPO clipping: on={info_on['pg_pass']} off={info_off['pg_pass']}"
    )


def test_per_pass_kl_catches_late_pass_drift_and_ponder_direction():
    """Verify (1) per-pass KL detects drift in passes r>=1 even when pass 0 is unchanged, and
    (2) PonderNet halt loss pushes stop[0] DOWN when pass 2 beats pass 0 and UP when pass 0 already wins."""
    m = _tiny_model(double=False, seed=61, full=True)
    ref = copy.deepcopy(m).eval()
    probs = [ThinkProblem((), "fifteen + ten ?", "word_math", True, lambda a, t: True)]
    tr, _ = rollout_closed_loop(
        m, probs, K=4, temp=0.9, temp_asst=1.1, top_k=0, max_gen=8, max_think=3,
        seed=29, explore_think=0, explore_depth=2, depth_mode="direct",
    )
    with torch.no_grad():
        rpr = replay_tokens_per_pass(ref, tr, thr=0.5, top_k=0, cap=m.c.max_loops)
        tr.ref_logp = rpr.cur
        tr.ref_pass_logp = rpr.pass_logp
        tr.ref_pass_mask = rpr.pass_mask
        # Perturb ONLY pass 1 vector -> pass 0 unchanged, intermediate pass 1 drifts!
        m.passes[1].add_(0.5)
    tr.adv = torch.tensor([0.0, 0.0, -0.5, 0.5])
    tr.n_active = int((tr.sampled_mask & (tr.adv[:, None] != 0.0)).sum().item())
    _, info = grpo_think_loss(
        m, tr, thr=0.5, top_k=0, kl_beta=0.05, on_policy=True, cap=m.c.max_loops,
        per_pass=True, pass_pg_weight=0.0, pass_kl_weight=1.0, halt_weight=0.0,
    )
    assert info["kl_pass"] > 1e-4, f"per-pass KL must detect pass-1 drift, got {info['kl_pass']}"

    # PonderNet direction check:
    from slm.objectives import _ponder
    ran = torch.ones((3, 1, 1), dtype=torch.bool)
    w = torch.ones((1, 1))
    # Case A: pass 2 much better than pass 0 -> gradient descent must push stop[0] DOWN (grad > 0)
    s_a = torch.zeros((3, 1, 1), requires_grad=True)
    _ponder(s_a, torch.tensor([2.5, 1.0, 0.1]).view(3, 1, 1), ran, w).backward()
    assert s_a.grad[0].item() > 0, f"pass 2 wins -> dL/dstop[0] must be > 0 (push stop DOWN), got {s_a.grad[0].item()}"
    # Case B: pass 0 already best -> gradient descent must push stop[0] UP (grad < 0)
    s_b = torch.zeros((3, 1, 1), requires_grad=True)
    _ponder(s_b, torch.tensor([0.05, 0.15, 0.25]).view(3, 1, 1), ran, w).backward()
    assert s_b.grad[0].item() < 0, f"pass 0 wins -> dL/dstop[0] must be < 0 (push stop UP), got {s_b.grad[0].item()}"


def test_thought_quality_audit_and_chat_pool():
    """Verify upgraded RLVR thought-quality audit catches DSL leaks (`q:`, `; check:`, `; opt:`),
    word-stutter, tautologies, thought-answer contradictions, and ungrounded gibberish while passing
    clean plain-English traces; and verify `chat_recall` / `chat_concise` tasks sample & check cleanly."""
    from slm.rlvr_think import audit_think_quality

    # 1. Expanded DSL leak catches old & residual check/opt/q/text DSL
    assert audit_think_quality(["q: person? text: Hello; check: right? no; opt: left? yes"], "Who left?", "left", "read_mc")["dsl"]
    assert audit_think_quality(["Step A -> Step B"], "Where is B from A?", "right", "grid_steps")["dsl"]
    assert not audit_think_quality(["Path from Ted to Carl: Emma is daughter. Reached Carl: daughter."], "Who is Carl to Ted?", "daughter", "rel_compose")["dsl"]

    # 2. Stutter, tautology, semicolon ping-pong, visited-entity cycle, and name-math gibberish detection
    assert audit_think_quality(["Writing: Writing; Writing:Will. He was a helpful team."], "Context here", "yes", "anli_tr")["rep"]
    assert audit_think_quality(["Not all coaches are coaches, so the conclusion is false."], "Coaches play.", "False", "folio_tr")["rep"]
    assert audit_think_quality(
        ["Path from Jason to Chad: Robert is grandson; Jason is grandfather, so grandson; Robert is grandfather, so grandson; Jason is grandson, so grandson; Robert is grandfather, so grandson. Reached Chad: grandson."],
        "Robert is Chad's brother. Jason is grandfather of Robert. Who is Chad to Jason?", "grandson", "rel_compose",
    )["rep"]
    assert audit_think_quality(
        "Guillermina + Myrna = Guillermina + Guillermina\nGuillermina + Guillermina = Guillermina",
        "Who is Guillermina to Myrna?", "daughter", "rel_compose",
    )["rep"]
    assert not audit_think_quality(["For the fox, we know the fox does not serve the fox. The question asks if the fox does not serve the fox: that matches, so yes."], "The fox does not serve the fox.", "yes", "rules_branch")["rep"]
    # Accept plain str or list[str] seamlessly
    assert audit_think_quality("Path from Ted to Carl: Carl is uncle. Reached Carl: uncle.", "Who is Carl to Ted?", "uncle", "rel_compose")["clean"]

    # 3. Thought-answer contradiction detection (including 'cannot determine' + False and chat_concise mismatches)
    assert audit_think_quality(["For the rabbit, cold and sees the lion, so is not young. The question asks if the rabbit is not young: that matches, so yes."], "no", "no", "rules_branch")["contra"]
    assert audit_think_quality(["If Roger Federer is an NBA player then not centerback. Therefore, the conclusion is not clear."], "Roger Federer is a player.", "True", "folio_tr")["contra"]
    assert audit_think_quality(["For the conclusion, we cannot determine whether he is a professor. Therefore, the statement is False."], "He teaches history.", "False", "folio_tr")["contra"]
    assert audit_think_quality(["Ordering from oldest to youngest: first is Alice, second is Bob, and third is Carl. So second is Bob."], "Who is second oldest?", "Tom is second oldest.", "chat_concise")["contra"]
    assert audit_think_quality(["The spoon is silver and the bowl is wooden. Being inside does not change its color, so the spoon is still silver."], "What color is the spoon?", "Lend.", "chat_concise")["contra"]
    assert audit_think_quality(["Ordering from oldest to youngest: first is Alice, second is Bob, and third is Carl. So second is Bob."], "Who is second oldest?", "Bob is second oldest.", "chat_concise")["clean"]
    assert not audit_think_quality(["For the rabbit, cold and sees the lion, so is not young. The question asks if the rabbit is not young: that matches, so yes."], "The rabbit is not young?", "yes", "rules_branch")["contra"]
    assert audit_think_quality(["Goal: U to K. Start at U (0, 0). Reached K at (0, 2): above."], "Where is K from U?", "below", "grid_steps")["contra"]
    assert audit_think_quality(["Path from Ted to Carl: Carl is uncle. Reached Carl: uncle."], "Who is Carl to Ted?", "father", "rel_compose")["contra"]

    # 4. Ungrounded gibberish detection
    assert audit_think_quality(["The banana flew across the quiet moonlit ocean yesterday."], "Premise: All tigers eat meat and hunt deer in forests.", "True", "folio_tr")["ungrounded"]
    assert not audit_think_quality(["Since all tigers eat meat, the tiger in the forest eats meat. So True."], "Premise: All tigers eat meat and hunt deer in forests.", "True", "folio_tr")["ungrounded"]
    assert not audit_think_quality(["Goal: U to K. Start at U (0, 0). To K, above (0, 1): (0, 1). Reached K at (0, 1): above."], "K is above U. Where is K from U?", "above", "grid_steps")["ungrounded"]

    # 5. Chat tasks in ThinkTaskPool(mode='grounded')
    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split())
    pool = ThinkTaskPool(tok, mode="grounded", hard_p=0.5)
    r = random.Random(2026)
    seen = set()
    for _ in range(300):
        p = pool.sample_one(r)
        seen.add(p.kind)
        if p.kind == "chat_recall":
            assert p.prefix_turns, "chat_recall must include multi-turn prefix"
            assert not p.check_fn("I'm sorry, I can't help with that.", [])
        if p.kind == "chat_concise":
            assert not p.check_fn("I'm sorry, I'm not sure what you're asking.", [])
    assert "chat_recall" in seen and "chat_concise" in seen
    assert "rel_compose" in seen and "grid_steps" in seen and "rules_branch" in seen


def test_fixed_cot_generators_invariants():
    """Verify E278 CoT fixes across ProofWriter, StepGame, CLUTRR, and `_attach_think_policy`."""
    import re
    tok = Vocab(open("runs/diag/words/16384-mix10b.txt").read().split())
    old_reach, old_fit = T.REACH, T.FIT
    T.REACH, T.FIT = 36, 36
    try:
        r = random.Random(123)
        # 1. StepGame: zero cardinal answers on relative/relation prompts, compact <think>
        sg_idx = [x[0] for x in T.TASKS].index("grid_steps")
        sg_th = []
        for _ in range(80):
            w = T.World(r, tok=tok); w.training = True; w.at = (0, 512); w.left = 1024
            turn = T.build_turn(w, sg_idx, 0, 512)
            assert turn is not None
            if "relative" in turn.prompt.lower() or "relation" in turn.prompt.lower():
                assert turn.answer not in ("north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest")
            if THINK in turn.toks and END in turn.toks:
                i0 = turn.toks.index(THINK) + 1; i1 = turn.toks.index(END, i0)
                sg_th.append(i1 - i0)
        assert sg_th and (sum(sg_th) / len(sg_th)) < 215, f"StepGame <think> too bloated: avg={sum(sg_th)/len(sg_th):.1f}t"

        # 2. CLUTRR: zero unintended gender contradictions in training (explicit text-over-gender uses '(stated as ...)'), compact <think> (<115 avg toks)
        cl_idx = [x[0] for x in T.TASKS].index("rel_compose")
        cl_th = []
        for _ in range(80):
            w = T.World(r, tok=tok); w.training = True; w.at = (0, 512); w.left = 1024
            turn = T.build_turn(w, cl_idx, 0, 512)
            assert turn is not None
            if THINK in turn.toks and END in turn.toks:
                i0 = turn.toks.index(THINK) + 1; i1 = turn.toks.index(END, i0)
                cl_th.append(i1 - i0)
                th_s = tok.dec(turn.toks[i0:i1])
                if "(stated as " not in th_s:
                    for mn in T.T4_MALE:
                        assert not re.search(rf"\b{mn.capitalize()} is (?:mother|daughter|sister|wife|aunt|niece|grandmother|granddaughter)\b", th_s), th_s
                    for fnm in T.T4_FEMALE:
                        assert not re.search(rf"\b{fnm.capitalize()} is (?:father|son|brother|husband|uncle|nephew|grandfather|grandson)\b", th_s), th_s
        assert cl_th and (sum(cl_th) / len(cl_th)) < 115, f"CLUTRR <think> too bloated: avg={sum(cl_th)/len(cl_th):.1f}t"

        # 3. ProofWriter: explicit match/contradict polarity check & grammatical verb phrases
        pw_idx = [x[0] for x in T.TASKS].index("rules_branch")
        pw_checked = 0
        for _ in range(100):
            w = T.World(r, tok=tok); w.training = True; w.at = (0, 512); w.left = 1024
            turn = T.build_turn(w, pw_idx, 0, 512)
            assert turn is not None
            if THINK in turn.toks and END in turn.toks:
                i0 = turn.toks.index(THINK) + 1; i1 = turn.toks.index(END, i0)
                th_s = tok.dec(turn.toks[i0:i1])
                if "The question asks if" in th_s and ("that matches" in th_s or "that contradicts it" in th_s):
                    pw_checked += 1
                    assert not ("that matches, so no" in th_s or "that contradicts it, so yes" in th_s), th_s
                    assert not ("that matches, so False" in th_s or "that contradicts it, so True" in th_s), th_s
                assert not re.search(r"For the [a-z]+, not [a-z]+\.", th_s), th_s
        assert pw_checked >= 15, f"Expected explicit match/contradict PW traces, got {pw_checked}"
    finally:
        T.REACH, T.FIT = old_reach, old_fit


def test_length_bucket_trimming_defer_sync_and_rollout_pool_parity():
    """Verify (1) length-bucketed trimmed micro-batches + `defer_sync=True` match full-batch `grpo_think_loss`
    loss & gradients to fp64 precision, and (2) `RolloutPool` single-backing prefix views match unpooled
    `rollout_closed_loop` bit-for-bit across compaction & weight syncs (with zero CUDA Graph recaptures on GPU)."""
    from slm.rlvr_think import RolloutPool, pack_length_buckets

    # 1. Exact fp64 parity for length-bucketed trimmed micro-batches + defer_sync=True
    m64 = _tiny_model(double=True, seed=71, full=True)
    ref64 = copy.deepcopy(m64).eval()
    probs = [
        ThinkProblem((), "a?", "word_math", False, lambda a, t: True),
        ThinkProblem((), "a much longer prompt crossing chunk boundaries for mixed lengths?", "word_math", True, lambda a, t: False),
    ]
    tr, _ = rollout_closed_loop(
        m64, probs, K=4, temp=0.9, temp_asst=1.1, top_k=0, max_gen=12, max_think=4,
        seed=41, explore_think=1, explore_depth=2, depth_mode="direct",
    )
    assert tr.row_lens is not None and len(tr.row_lens) == 8
    C = m64.c.chunk
    # Ensure we actually exercise >= 2 distinct chunk-aligned length buckets
    L_full = tr.idx.shape[1]
    assert L_full >= 2 * C, f"Expected multi-chunk batch, got L={L_full}, C={C}"
    plan = pack_length_buckets(tr, C, max_rows=3, max_tokens=2 * L_full, min_rows=2, split_deep=True, deep_max_tokens=2 * L_full)
    assert any(l_mb < L_full for _, l_mb in plan), f"Expected trimmed bucket < {L_full}, got {plan}"
    assert all(len(rows_mb) >= 2 for rows_mb, _ in plan), f"Expected min_rows>=2, got {plan}"

    # Ref pass via trimmed buckets vs full batch
    with torch.no_grad():
        rpr_full = replay_tokens_per_pass(ref64, tr, thr=0.5, top_k=0, cap=m64.c.max_loops)
        D_max = m64.c.max_loops
        ref_lp = torch.zeros((len(tr.idx), L_full), dtype=rpr_full.cur.dtype)
        ref_pp = torch.zeros((D_max, len(tr.idx), L_full), dtype=rpr_full.pass_logp.dtype)
        ref_pm = torch.zeros((D_max, len(tr.idx), L_full), dtype=torch.bool)
        for rows_mb, l_mb in plan:
            sub = tr.slice_rows(rows_mb, max_len=l_mb)
            rpr_mb = replay_tokens_per_pass(ref64, sub, thr=0.5, top_k=0, cap=D_max)
            R_c = min(D_max, rpr_mb.pass_logp.shape[0])
            rt = torch.tensor(rows_mb, dtype=torch.long)
            ref_lp[rt, :l_mb] = rpr_mb.cur
            ref_pp[:R_c, rt, :l_mb] = rpr_mb.pass_logp[:R_c]
            ref_pm[:R_c, rt, :l_mb] = rpr_mb.pass_mask[:R_c]
        assert (ref_lp - rpr_full.cur).abs().max().item() < 1e-12
        R_f = rpr_full.pass_logp.shape[0]
        assert (ref_pp[:R_f] - rpr_full.pass_logp).abs().max().item() < 1e-12
        assert torch.equal(ref_pm[:R_f], rpr_full.pass_mask)

    tr.ref_logp = rpr_full.cur
    tr.ref_pass_logp = rpr_full.pass_logp
    tr.ref_pass_mask = rpr_full.pass_mask
    tr.adv = torch.tensor([0.5, -0.5, 0.25, -0.25, 0.4, -0.4, 0.0, 0.0], dtype=torch.float64)
    tr.n_active = int((tr.sampled_mask & (tr.adv[:, None] != 0.0)).sum().item())
    tr.n_sampled = int(tr.sampled_mask.sum().item())
    ref_tp = rpr_full.pass_mask.sum(0)
    mp_all = ref_tp >= 2
    tr.n_mp_active = int((mp_all & (tr.adv[:, None] != 0.0)).sum().item())
    tr.n_mid_kl = int((ref_tp - 1).clamp(min=0).sum().item())
    tr.win_mp_adv_sum = float(torch.where(mp_all & (tr.adv[:, None] > 0.0), tr.adv[:, None].clamp(min=0.0).float(), 0.0).sum().item())

    m64.zero_grad(set_to_none=True)
    l_full, info_full = grpo_think_loss(
        m64, tr, thr=0.5, top_k=0, kl_beta=0.04, on_policy=True, cap=m64.c.max_loops,
        per_pass=True, pass_pg_weight=0.35, pass_kl_weight=1.0, halt_weight=0.15, halt_beta=0.02,
    )
    l_full.backward()
    grads_full = {n: p.grad.clone() for n, p in m64.named_parameters() if p.grad is not None}

    m64.zero_grad(set_to_none=True)
    l_sum = 0.0
    acc_t = torch.zeros(8, dtype=torch.float32)
    for rows_mb, l_mb in plan:
        w_mb = len(rows_mb) / len(tr.idx)
        sub = tr.slice_rows(rows_mb, max_len=l_mb)
        l_mb_t, info_mb = grpo_think_loss(
            m64, sub, thr=0.5, top_k=0, kl_beta=0.04, on_policy=True, cap=m64.c.max_loops,
            per_pass=True, pass_pg_weight=0.35, pass_kl_weight=1.0, halt_weight=0.15, halt_beta=0.02,
            defer_sync=True,
        )
        l_mb_t.backward()
        l_sum += float(l_mb_t.detach().item())
        acc_t.add_(info_mb["_tensors"])
    assert abs(l_sum - float(l_full.detach().item())) < 1e-11
    for i, k in enumerate(("pg", "pg_pass", "kl", "kl_pass", "halt", "clip_frac", "multi_frac", "mean_passes")):
        assert abs(acc_t[i].item() - info_full[k]) < 1e-5, f"defer_sync mismatch on {k}: {acc_t[i].item()} vs {info_full[k]}"
    for n, gf in grads_full.items():
        gm = dict(m64.named_parameters())[n].grad
        assert (gm - gf).abs().max().item() < 1e-11, f"trimmed grad mismatch on {n}"

    # 2. RolloutPool bit-exact parity on CPU (fp64) across compaction & multi-step reuse
    rp64 = RolloutPool(m64, buckets=(8, 4, 2), bf16=False)
    rp64.sync_from(m64)
    for step_i in range(2):
        if step_i == 1:
            with torch.no_grad():
                m64.halt.bias.add_(0.05)
            rp64.sync_from(m64)
        tr_ref, st_ref = rollout_closed_loop(
            m64, probs, K=4, temp=0.0, temp_asst=0.0, top_k=0, max_gen=10, max_think=4,
            seed=100 + step_i, explore_think=0, explore_depth=0,
        )
        tr_pool, st_pool = rollout_closed_loop(
            m64, probs, K=4, temp=0.0, temp_asst=0.0, top_k=0, max_gen=10, max_think=4,
            seed=100 + step_i, explore_think=0, explore_depth=0, roll_pool=rp64,
        )
        assert torch.equal(tr_ref.idx, tr_pool.idx)
        assert torch.equal(tr_ref.sampled_mask, tr_pool.sampled_mask)
        assert abs(st_ref["avg_passes"] - st_pool["avg_passes"]) < 1e-9

    # 3. CUDA: verify fixed table/qkva/lb_bias pointers + zero CG recapture + Triton sample_logp_step + compile_rlvr parity
    if torch.cuda.is_available():
        from slm.step_kernel import sample_logp_step
        dev = torch.device("cuda")
        # 3a. Triton sample_logp_step exact log-prob & ban mask check
        torch.manual_seed(0)
        lg_t = torch.randn((8, 1024), device=dev, dtype=torch.bfloat16) * 2.0
        bm_t = torch.zeros((1024,), dtype=torch.uint8, device=dev)
        ban_ids = [0, 1, 2, 17, 511, 1023]
        bm_t[ban_ids] = 1
        out_p = sample_logp_step(lg_t, bm_t, temp=0.90, seed=42)
        tk_t = out_p[:, 0].long()
        assert not any(int(t) in ban_ids for t in tk_t.tolist())
        ref_lg = lg_t.float().clone()
        ref_lg[:, ban_ids] = float("-inf")
        ref_lp = torch.nn.functional.log_softmax(ref_lg / 0.90, dim=-1).gather(1, tk_t[:, None])[:, 0]
        assert (out_p[:, 1] - ref_lp).abs().max().item() < 1e-4

        # 3b. RolloutPool pointer invariance (table, qkva, _lb_bias_cache fp32+bf16, _w_q_all/_w_o_all) + zero CG recapture
        m_cu = SLM(Config(
            d=128, n_head=4, kv_heads=2, mlp=256, n_pre=1, n_loop=2, coda=1,
            chunk=16, max_loops=3, cap=0, dk=16, dv=16, expand=32, active=4,
            words=32, small_emb=True, in_proj=True, untied_vocab=True,
            feed=True, point=16, mem_read_heads=2,
            lanes=4, lane_k=2, pass_attn=16, pass_attn_heads=2,
            loopback=True, step_gate=8, step_gate_dx=True, attn_gate=True,
            v_res=True, pre_canon=True, loop_mid_kv=True, halt_delta=True,
            lex_ent=32, retro_bind=16, retro_heads=1, fed_once=True,
        )).float().to(dev).eval()
        rp_cu = RolloutPool(m_cu, buckets=(8, 4), bf16=torch.cuda.is_bf16_supported())
        rp_cu.sync_from(m_cu)
        with torch.no_grad():
            t_ptr0 = rp_cu.model.table(read=False).data_ptr()
            tr_ptr0 = rp_cu.model.table(read=True).data_ptr()
            q_ptrs0 = [b._qkva_weight().data_ptr() for grp in (rp_cu.model.pre, rp_cu.model.loop, rp_cu.model.coda) for b in grp if b.agate is not None]
            lb_f32_0 = rp_cu.model._loopback_bias(torch.float32).data_ptr()
            wq_ptr0 = rp_cu.model.mem._w_q_all().data_ptr()
            wo_ptr0 = rp_cu.model.mem._w_o_all().data_ptr()
        # Step 1 warms & captures bucket graphs
        rollout_closed_loop(m_cu, probs, K=4, temp=0.8, temp_asst=1.0, max_gen=12, max_think=4, explore_depth=2, seed=1, roll_pool=rp_cu)
        cg_b8_before = rp_cu._views[8].get("_cg")
        assert cg_b8_before is not None
        # Mutate training weights & sync -> all cache pointers must stay invariant and _cg must NOT be recaptured!
        with torch.no_grad():
            m_cu.word.weight.add_(1e-3)
            m_cu.loop[0].qkv.weight.add_(1e-3)
            m_cu.lb_decay.add_(1e-3)
            m_cu.mem.q.weight.add_(1e-3)
            m_cu.mem.o.weight.add_(1e-3)
        rp_cu.sync_from(m_cu)
        with torch.no_grad():
            assert rp_cu.model.table(read=False).data_ptr() == t_ptr0
            assert rp_cu.model.table(read=True).data_ptr() == tr_ptr0
            q_ptrs1 = [b._qkva_weight().data_ptr() for grp in (rp_cu.model.pre, rp_cu.model.loop, rp_cu.model.coda) for b in grp if b.agate is not None]
            assert q_ptrs1 == q_ptrs0
            assert rp_cu.model._loopback_bias(torch.float32).data_ptr() == lb_f32_0
            assert rp_cu.model.mem._w_q_all().data_ptr() == wq_ptr0
            assert rp_cu.model.mem._w_o_all().data_ptr() == wo_ptr0
        rollout_closed_loop(m_cu, probs, K=4, temp=0.8, temp_asst=1.0, max_gen=12, max_think=4, explore_depth=2, seed=2, roll_pool=rp_cu)
        assert rp_cu._views[8].get("_cg") is cg_b8_before

        # 3c. SLM.compile_rlvr() parity against eager replay_tokens_per_pass
        m_cmp = copy.deepcopy(m_cu).train()
        m_cu.train()
        tr_cu, _ = rollout_closed_loop(m_cu.eval(), probs, K=4, temp=0.8, temp_asst=1.0, max_gen=8, max_think=4, explore_depth=2, seed=7)
        m_cu.train()
        m_cmp.compile_rlvr(workers=1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
            pr_e = replay_tokens_per_pass(m_cu, tr_cu, thr=0.5, top_k=0, cap=m_cu.c.max_loops)
            pr_c = replay_tokens_per_pass(m_cmp, tr_cu, thr=0.5, top_k=0, cap=m_cmp.c.max_loops)
        assert (pr_e.cur - pr_c.cur).abs().max().item() < 2e-2
        assert (pr_e.stop - pr_c.stop).abs().max().item() < 2e-2


def test_rlvr_v3_seq_norm_dynamic_sampling_and_v3_pool():
    """Verify RLVR v3 fixes:
    1. `pg_norm="seq"` eliminates length bias (`pg == 0` on-policy when `sum(adv) == 0` across mixed lengths)
       and matches full-batch loss & grads to fp64 precision across length-bucketed trimmed micro-batches.
    2. `clip_eps_high` applies DAPO asymmetric upper clipping (`1 + clip_eps_high`) while keeping `1 - clip_eps`.
    3. `pass_norm="global"` matches full-batch across trimmed micro-batches and scales down sparse `pg_pass`.
    4. `filter_active_groups` + `concat_trajs` drop 0/K, K/K, and `< min_adv` jitter groups cleanly across rounds.
    5. `easy_think_pen` penalizes `<think>` on `want_think=False` prompts without affecting `want_think=True`.
    6. `ThinkTaskPool(mode="v3")` draws frontier kinds and excludes noisy `hotpot_qa`/`sci_cs_mc`.
    """
    from slm.rlvr_think import concat_trajs, filter_active_groups, pack_length_buckets

    # 1 & 3. fp64 exact parity for pg_norm="seq" + clip_eps_high + pass_norm="global"
    m64 = _tiny_model(double=True, seed=91, full=True)
    ref64 = copy.deepcopy(m64).eval()
    probs = [
        ThinkProblem((), "short?", "fast_path", False, lambda a, t: True),
        ThinkProblem((), "a much longer prompt crossing chunk boundaries for mixed lengths?", "word_math", True, lambda a, t: False),
    ]
    tr, _ = rollout_closed_loop(
        m64, probs, K=4, temp=0.9, temp_asst=1.1, top_k=0, max_gen=14, max_think=5,
        seed=53, explore_think=0, explore_depth=0,
    )
    # Zero-sum group advantages across unequal rollout lengths -> on-policy pg_norm="seq" MUST be identically 0!
    tr.adv = torch.tensor([0.5, -0.5, 0.25, -0.25, 0.4, -0.4, 0.0, 0.0], dtype=torch.float64)
    tr.n_active = int((tr.sampled_mask & (tr.adv[:, None] != 0.0)).sum().item())
    tr.n_sampled = int(tr.sampled_mask.sum().item())
    tr.n_active_rows = int((tr.sampled_mask.any(dim=1) & (tr.adv != 0.0)).sum().item())
    with torch.no_grad():
        rpr = replay_tokens_per_pass(ref64, tr, thr=0.5, top_k=0, cap=m64.c.max_loops)
        tr.ref_logp = rpr.cur
        tr.ref_pass_logp = rpr.pass_logp
        tr.ref_pass_mask = rpr.pass_mask
        ref_tp = rpr.pass_mask.sum(0)
        mp_all = ref_tp >= 2
        tr.n_mp_active = int((mp_all & (tr.adv[:, None] != 0.0)).sum().item())
        tr.n_mid_kl = int((ref_tp - 1).clamp(min=0).sum().item())
        tr.win_mp_adv_sum = float(torch.where(mp_all & (tr.adv[:, None] > 0.0), tr.adv[:, None].clamp(min=0.0).float(), 0.0).sum().item())

    m64.zero_grad(set_to_none=True)
    l_full, info_full = grpo_think_loss(
        m64, tr, thr=0.5, top_k=0, clip_eps=0.2, clip_eps_high=0.28, kl_beta=0.02, on_policy=True,
        cap=m64.c.max_loops, per_pass=True, pass_pg_weight=0.15, pass_kl_weight=0.25, halt_weight=0.10,
        pg_norm="seq", pass_norm="global",
    )
    assert abs(info_full["pg"]) < 1e-12, f"on-policy zero-sum pg_norm='seq' must be 0, got {info_full['pg']}"
    l_full.backward()
    grads_full = {n: p.grad.clone() for n, p in m64.named_parameters() if p.grad is not None}

    plan = pack_length_buckets(tr, m64.c.chunk, max_rows=3, max_tokens=2 * tr.idx.shape[1], min_rows=2)
    m64.zero_grad(set_to_none=True)
    l_sum = 0.0
    for rows_mb, l_mb in plan:
        sub = tr.slice_rows(rows_mb, max_len=l_mb)
        l_mb_t, _ = grpo_think_loss(
            m64, sub, thr=0.5, top_k=0, clip_eps=0.2, clip_eps_high=0.28, kl_beta=0.02, on_policy=True,
            cap=m64.c.max_loops, per_pass=True, pass_pg_weight=0.15, pass_kl_weight=0.25, halt_weight=0.10,
            pg_norm="seq", pass_norm="global", defer_sync=True,
        )
        l_mb_t.backward()
        l_sum += float(l_mb_t.detach().item())
    assert abs(l_sum - float(l_full.detach().item())) < 1e-11
    for n, gf in grads_full.items():
        gm = dict(m64.named_parameters())[n].grad
        assert (gm - gf).abs().max().item() < 1e-11, f"pg_norm='seq' trimmed grad mismatch on {n}"

    # 2. DAPO asymmetric Clip-Higher: ratio=1.25 should NOT clip at clip_eps_high=0.28, SHOULD clip at 0.20
    with torch.no_grad():
        cur_now = replay_tokens(m64, tr, thr=0.5, top_k=0, cap=m64.c.max_loops)
        tr.old_logp = cur_now - math.log(1.25)  # makes exp(cur - old) == 1.25 on every sampled token
    _, info_sym = grpo_think_loss(m64, tr, thr=0.5, top_k=0, clip_eps=0.20, clip_eps_high=0.20, kl_beta=0.0, on_policy=False, pg_norm="seq", cap=m64.c.max_loops)
    _, info_hi = grpo_think_loss(m64, tr, thr=0.5, top_k=0, clip_eps=0.20, clip_eps_high=0.28, kl_beta=0.0, on_policy=False, pg_norm="seq", cap=m64.c.max_loops)
    assert info_sym["clip_frac"] > 0.99 and info_hi["clip_frac"] < 1e-6

    # 4. filter_active_groups + concat_trajs across multi-round dynamic sampling
    tr1, _ = rollout_closed_loop(m64, probs, K=4, temp=0.9, top_k=0, max_gen=10, max_think=4, seed=11)
    tr1.adv = torch.tensor([0.002, -0.002, 0.0, 0.0, 0.5, -0.5, 0.5, -0.5], dtype=torch.float32)  # group 0 = jitter, group 1 = real
    sub1, n1 = filter_active_groups(tr1, min_adv=0.05)
    assert n1 == 1 and sub1 is not None and sub1.idx.shape[0] == 4
    tr2, _ = rollout_closed_loop(m64, probs, K=4, temp=0.9, top_k=0, max_gen=16, max_think=4, seed=12)
    tr2.adv = torch.tensor([0.75, -0.25, -0.25, -0.25, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)  # group 0 = real, group 1 = 0
    sub2, n2 = filter_active_groups(tr2, min_adv=0.05)
    assert n2 == 1 and sub2 is not None and sub2.idx.shape[0] == 4
    cat = concat_trajs([sub1, sub2], chunk=m64.c.chunk, max_groups=2)
    assert cat.idx.shape[0] == 8 and cat.idx.shape[1] % m64.c.chunk == 0
    assert cat.n_active_rows == 8 and cat.n_active == int((cat.sampled_mask & (cat.adv[:, None] != 0.0)).sum().item())
    cat_cap = concat_trajs([sub1, sub2], chunk=m64.c.chunk, max_groups=1)
    assert cat_cap.idx.shape[0] == 4

    # 5. easy_think_pen penalizes <think> on want_think=False
    with torch.no_grad():
        m64.emb.weight[THINK].mul_(3.0)
    p_easy = [ThinkProblem((), "hi", "fast_path", False, lambda a, t: True)]
    tr_no, _ = rollout_closed_loop(m64, p_easy, K=4, temp=0.9, temp_asst=1.2, max_gen=10, max_think=4, seed=3, explore_think=2, easy_think_pen=0.0)
    tr_pen, _ = rollout_closed_loop(m64, p_easy, K=4, temp=0.9, temp_asst=1.2, max_gen=10, max_think=4, seed=3, explore_think=2, easy_think_pen=0.25)
    assert float((tr_no.rewards - tr_pen.rewards).max().item()) >= 0.24
    assert float(tr_pen.rewards.max().item()) == float(tr_no.rewards.max().item())

    # 6. ThinkTaskPool mode="v3"
    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split())
    v3_pool = ThinkTaskPool(tok, mode="v3", hard_p=0.5)
    assert len(v3_pool.hotpot_qa) == 0 and len(v3_pool.sci_cs_mc) == 0
    v3_probs = v3_pool.sample(300, seed=77)
    v3_kinds = {p.kind for p in v3_probs}
    assert "hotpot_qa" not in v3_kinds and "sci_cs_mc" not in v3_kinds
    assert {"igsm", "logic_puzzle", "pddl_plan", "grid_steps", "rel_compose", "rules_branch", "world_track", "read_mc", "logic_mc", "folio_tr", "fast_path"} <= v3_kinds
    assert all(not p.check_fn("", []) for p in v3_probs)

    # 7. RolloutPool must never consume/corrupt `_asst_views` KV when `cap > max_loops` triggers `deep` fallback
    from slm.rlvr_think import RolloutPool, audit_think_quality
    qa_loop = audit_think_quality(["So key is in box (1+1+1+1+1+1+1+1)"], "box", "box")
    assert qa_loop["rep"] and not qa_loop["clean"]
    qa_bp = audit_think_quality(["Okay, the user is asking about math. Let me start by recalling what I know about history."], "1+1", "2")
    assert qa_bp["boilerplate"] and not qa_bp["clean"]
    qa_mth = audit_think_quality(["First thought.", "Second hallucinated thought."], "hi", "hi")
    assert qa_mth["multi_think"] and not qa_mth["clean"]
    # Class-balanced folio_by_label
    assert len(v3_pool.folio_by_label) >= 3
    m_deep = _tiny_model(double=True, seed=97, full=True)
    with torch.no_grad():
        m_deep.halt.bias.fill_(-10.0)  # force `[ASST]` beyond `max_loops=3` into `deep` (`cap=6`)
    rp_d = RolloutPool(m_deep, buckets=(8, 4), bf16=False)
    rp_d.sync_from(m_deep)
    for r_i in range(2):
        tr_u, _ = rollout_closed_loop(m_deep, probs, K=4, temp=0.0, temp_asst=0.0, top_k=0, max_gen=8, max_think=3, seed=5 + r_i, cap_loops=None)
        tr_p, _ = rollout_closed_loop(m_deep, probs, K=4, temp=0.0, temp_asst=0.0, top_k=0, max_gen=8, max_think=3, seed=5 + r_i, cap_loops=None, roll_pool=rp_d)
        assert torch.equal(tr_u.idx, tr_p.idx), f"RolloutPool corrupted round {r_i} under cap>max_loops deep fallback"
        for av in rp_d._asst_views.values():
            assert all(k is not None for k in av["kv"])



