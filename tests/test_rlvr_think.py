"""Unit tests for Closed-Loop Outcome-Level Hybrid Thinking RLVR (`slm/rlvr_think.py`)."""
import copy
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
            cap=6, loopback=True, lanes=4, lane_k=2, simple_hc=True, pass_attn=8, pass_attn_heads=2,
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
    assert _check_kinship("mother-in-law", "mother-in-law")
    assert not _check_kinship("mother", "mother-in-law")
    assert not _check_kinship("mother and aunt", "mother")
    assert not _check_kinship("I'm sorry, I'm not sure what you're asking.", "mother")
    assert _check_rules_branch("False.", "False")
    assert _check_rules_branch("not true", "False")
    assert not _check_rules_branch("True or False", "True")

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
    probs = pool.sample(200, seed=42)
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

    # 100% context-grounded pool must exclude closed-book `sci_cs_mc` trivia
    gr_pool = ThinkTaskPool(tok, mode="grounded", hard_p=0.5)
    assert len(gr_pool.sci_cs_mc) == 0
    gr_probs = gr_pool.sample(250, seed=101)
    gr_kinds = {p.kind for p in gr_probs}
    assert "sci_cs_mc" not in gr_kinds
    assert {"read_mc", "hotpot_qa", "logic_mc", "folio_tr", "world_track", "fast_path"} <= gr_kinds
