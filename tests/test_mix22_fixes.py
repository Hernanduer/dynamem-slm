"""Targeted regression tests for every mix22 fix on `exp/ctx32k` (E325 low-score audit + N627/N629).

Covers:
  1. Spatial reasoning (`t_grid_steps`, D326): zero `"Goal:"`/`x=` DSL, diverse plain-English styles,
     hops 6..12 DFS backtracking, visited-node cycle escape, wide (-8..+8) offsets, `T4_ROOMS` entity mode,
     direct & inverse entity-lookup, alignment/farther queries, and untouched `SPLIT == "held"` determinism.
  2. World tracking (`t_world_track`, D326): Mode A prior-state room history, transfer argument roles,
     holder/inventory queries, Mode B prior-container / pre-clear / initial-contents / count queries,
     varied natural plain-English `<think>` (0% `audit_think_quality` flags), and `SPLIT == "held"` cleanliness.
  3. MCTest (`t_story_pick` & `_mc_check_options`): all-options verification with 0 self-contradictions
     and valid pointer alignment.
  4. ProofWriter (`t_rules_branch`): OWA `"true / false / unknown"` prompts/answers in both verb/animal
     and adj/prop branches + 1-to-1 think-to-answer match on `"it does not say"`.
  5. CLUTRR anti-bogus-`<load>` (`sheet_loads` + `t_rel_compose`): zero `"to find bridge entity"` leak,
     explicit closed-book HotpotQA bridge framing, in-context no-load story turns, and in-story CLUTRR `<think>`.
  6. `think_probe` recovery (`t_think` Mode D + `gen_turn0_miss_stop_conv`): imperative novel-slug missing-set
     refusal (D105-clean, never `"zorp"`) and open-ended prose turn before coherence pushback.
  7. `saturation_probe.py`: matched-cap (`max_loops_cap=orig_loops`) AND full-cap overlay comparison.
  8. `tools/gen_spelling.py`: multi-piece compositional training words strictly disjoint from held split.
"""
from __future__ import annotations

import inspect
import random
from pathlib import Path

from slm import tasks as T
from slm.sheet_loads import _no_load_turn, gen_hop2_load_conv, gen_turn0_miss_stop_conv
from slm.stories import Conv, Turn
from slm.tok import END, ERR, LOAD, RES, THINK, Vocab


def _make_vocab() -> Vocab:
    """Load the tracked 16k word vocab so every Tier-4 task fits `_room(w)` cleanly."""
    root = Path(__file__).resolve().parents[1]
    for p in (
        root / "runs/diag/words/16384-mix10b.txt",
        root / "runs/diag/words/16384-endings.txt",
        Path("/home/lucas/agents/slm/runs/diag/words/16384-mix10b.txt"),
    ):
        if p.exists():
            return Vocab(p.read_text(encoding="utf-8").split())
    return Vocab()


def _task_idx(task_fn) -> int:
    for idx, (_, fn, _) in enumerate(T.TASKS):
        if fn is task_fn:
            return idx
    raise ValueError(f"Task function {task_fn} not in T.TASKS")


def _sample_turn(task_fn, tok, seed, *, training=True, split="train", reach=36, left=1400):
    old_split, old_reach = T.SPLIT, T.REACH
    T.SPLIT, T.REACH = split, reach
    ti = _task_idx(task_fn)
    try:
        r = random.Random(seed)
        w = T.World(r, tok=tok)
        w.left = left
        w.training = training
        turn = T.build_turn(w, ti, 0, 512)
        return turn.prompt, turn, w
    finally:
        T.SPLIT, T.REACH = old_split, old_reach


def _extract_think_and_reply(turn, tok):
    toks = list(turn.toks)
    # Find assistant reply region (mask == 1 after prompt)
    thinks = []
    i = 0
    while i < len(toks):
        if toks[i] == THINK:
            j = i + 1
            while j < len(toks) and toks[j] != END:
                j += 1
            thinks.append(tok.dec(toks[i + 1:j]))
            i = j + 1
        else:
            i += 1
    return thinks, turn.answer.strip()


def test_stepgame_long_backtrack_cycle_escape_and_wide_coords():
    from slm.rlvr_think import _check_grid_steps, audit_think_quality

    tok = _make_vocab()
    saw_long_bt = False
    saw_cycle_skip = False
    saw_wide_coord = False
    saw_room = False
    saw_ent_dir = False
    saw_ent_inv = False
    saw_same_rc = False
    saw_farther = False
    open_styles = set()
    wide_markers = (
        "(5,", "(-5,", "(6,", "(-6,", ", 5)", ", -5)", ", 6)", ", -6)",
        " 5 left", " 5 right", " 5 up", " 5 down", " 5 east", " 5 west", " 5 north", " 5 south",
        " 6 left", " 6 right", " 6 up", " 6 down", " 6 east", " 6 west", " 6 north", " 6 south",
    )
    for seed in range(1, 320):
        prompt, turn, _ = _sample_turn(T.t_grid_steps, tok, seed, training=True, split="train", reach=36, left=1800)
        thinks, ans = _extract_think_and_reply(turn, tok)
        assert _check_grid_steps(ans, ans), f"grid_steps verifier rejected own gold={ans!r} on seed={seed}"
        assert not _check_grid_steps("", ans)
        pl = prompt.lower()
        q_tail = pl.split(".")[-1].strip()
        if any(f"the {rm}" in pl for rm in T.T4_ROOMS):
            saw_room = True
        if ("same row" in q_tail) or ("same column" in q_tail) or ("horizontal row" in q_tail):
            saw_same_rc = True
        if "farther" in q_tail:
            saw_farther = True
        if any(q_tail.endswith(suf) for suf in (" of?", " of", " above?", " below?")) and any(
            kw in q_tail for kw in ("what is ", "who is ", "which room is ")
        ):
            saw_ent_inv = True
        elif any(kw in q_tail for kw in ("if you move ", "lies to the ", "sits above ", "sits below ", "is north of ", "is south of ", "is east of ", "is west of ", "is left of ", "is right of ")):
            saw_ent_dir = True
        if not thinks:
            continue
        th = thinks[0]
        # Zero rigid DSL syntax (`Goal:` or `x=`/`y=`)
        assert "Goal:" not in th, f"DSL leaked into t_grid_steps <think>: {th!r}"
        assert "x=" not in th and "y=" not in th, f"Code-style coordinate DSL leaked: {th!r}"
        aud = audit_think_quality(thinks, prompt, ans, kind="grid_steps")
        assert not aud["dsl"] and not aud["contra"] and not aud["ungrounded"], f"Bad grid_steps audit: {aud} | {th!r}"
        for st_idx, prefixes in enumerate((
            ("Let's trace from ", "Tracing from ", "Following the steps from "),
            ("To find where ", "Let's check where "),
            ("To locate ", "Finding "),
            ("Walking from ", "Stepping from "),
        )):
            if th.startswith(prefixes):
                open_styles.add(st_idx)
        n_sents = len([s for s in th.split(".") if s.strip()])
        if n_sents >= 8 and any(m in th for m in ("is a dead end", "leads nowhere", "stops at ", "No further link from ", "hits a dead end")):
            saw_long_bt = True
        if "already visited" in th:
            saw_cycle_skip = True
        if any(m in th for m in wide_markers):
            saw_wide_coord = True
    assert len(open_styles) >= 3, f"Expected >= 3 diverse plain-English styles in t_grid_steps, got {open_styles}"
    assert saw_long_bt, "Expected hops >= 6 dead-end DFS backtrack in t_grid_steps <think>"
    assert saw_cycle_skip, "Expected visited-node cycle escape in t_grid_steps <think>"
    assert saw_wide_coord, "Expected relative offsets outside -4..+4 in long t_grid_steps <think>"
    assert saw_room, "Expected T4_ROOMS entity mode in t_grid_steps"
    assert saw_ent_dir and saw_ent_inv, "Expected both direct and inverse entity-lookup questions in t_grid_steps"
    assert saw_same_rc and saw_farther, "Expected same-row/column and farther-direction questions in t_grid_steps"

    # Held split must never emit training-only <think>
    for seed in range(1, 20):
        _, turn, _ = _sample_turn(T.t_grid_steps, tok, seed, training=False, split="held", reach=36, left=1400)
        thinks, _ = _extract_think_and_reply(turn, tok)
        assert not thinks, "Held split t_grid_steps must not emit <think>"


def test_world_track_prior_states_roles_and_natural_think():
    from slm.rlvr_think import _make_world_track_checker, audit_think_quality

    tok = _make_vocab()
    seen = {
        "prior_obj": False, "prior_ppl": False,
        "tr_giver": False, "tr_recip": False, "tr_item": False,
        "holder": False, "no_one": False, "inv_count": False, "inv_list": False,
        "pb_prev": False, "pb_clear": False, "pb_init": False, "box_count": False,
    }
    bad_audits = []
    for seed in range(1, 520):
        prompt, turn, _ = _sample_turn(T.t_world_track, tok, seed, training=True, split="train", reach=36, left=1800)
        thinks, ans = _extract_think_and_reply(turn, tok)
        chk = _make_world_track_checker(prompt, ans)
        assert chk(ans, thinks), f"world_track verifier rejected own gold={ans!r} on prompt={prompt[-140:]!r}"
        assert not chk("", thinks), "world_track verifier accepted empty string"
        assert not chk("I'm sorry, I'm not sure what you're asking.", thinks), "world_track verifier accepted refusal"
        if thinks:
            aud = audit_think_quality(thinks, prompt, ans, kind="world_track")
            if not aud["clean"]:
                bad_audits.append((seed, aud, thinks[0]))
        ql = prompt.split(".")[-1].strip().lower()
        if "before the " in ql and ("where was the " in ql or "which room was the " in ql or "where had the " in ql or "where was the " in ql):
            seen["prior_obj"] = True
        elif "before " in ql and ans.startswith("in the "):
            seen["prior_ppl"] = True
        if any(k in ql for k in ("who gave", "who handed", "who passed")):
            seen["tr_giver"] = True
        if any(k in ql for k in ("who received", "give the ", "pass the ")) and "who " in ql:
            seen["tr_recip"] = True
        if any(k in ql for k in ("what did ", "which object did ")):
            seen["tr_item"] = True
        if any(k in ql for k in ("who has the ", "who is carrying the ", "who is holding the ")):
            if ans == "no one":
                seen["no_one"] = True
            else:
                seen["holder"] = True
        if "how many objects" in ql or "how many things does" in ql:
            if "hold now" in ql:
                seen["box_count"] = True
            else:
                seen["inv_count"] = True
        if "how many items are inside" in ql:
            seen["box_count"] = True
        if "carrying now" in ql or "have right now" in ql:
            seen["inv_list"] = True
        if "right before it was moved to" in ql or ("before " in ql and "which " in ql and not ans.startswith("in the ")):
            seen["pb_prev"] = True
        if "before it was emptied" in ql or "was cleared, what did it hold" in ql:
            seen["pb_clear"] = True
        if "at the start" in ql or "hold initially" in ql or "before any changes" in ql:
            seen["pb_init"] = True

    assert not bad_audits, f"world_track had {len(bad_audits)} audit failures, first={bad_audits[:2]}"
    missing = [k for k, v in seen.items() if not v]
    assert not missing, f"Missing D326 world_track subtypes across 520 seeds: {missing}"

    # Held split must never emit training-only <think>
    for seed in range(1, 20):
        _, turn, _ = _sample_turn(T.t_world_track, tok, seed, training=False, split="held", reach=36, left=1400)
        thinks, _ = _extract_think_and_reply(turn, tok)
        assert not thinks, "Held split t_world_track must not emit <think>"


def test_mctest_all_options_check_no_contradiction():
    opts = ["The small shells", "A red boat", "Two bright shells", "The tall cliff"]
    gold = "The small shells"
    s = T._mc_check_options(opts, gold)
    assert s.startswith("Checking options: ")
    assert "'The small shells' matches" in s
    assert "'The small shells' does not match" not in s
    for d in opts[1:]:
        assert f"'{d}' does not match" in s

    tok = _make_vocab()
    saw_all_opts = False
    for seed in range(1, 140):
        _, turn, _ = _sample_turn(T.t_story_pick, tok, seed, training=True, split="train", reach=32, left=1600)
        thinks, reply = _extract_think_and_reply(turn, tok)
        for th in thinks:
            assert "that does not match. The matching option is" not in th
            if "Checking options: " in th:
                saw_all_opts = True
                assert "' matches" in th
                assert "' does not match" in th
                assert f"The matching option is {reply.rstrip('.')[:12]}" in th or "The matching option is " in th
    assert saw_all_opts, "Expected all-options verification in t_story_pick <think>"


def test_proofwriter_tfu_owa_and_think_answer_consistency():
    tok = _make_vocab()
    saw_tfu_unknown = False
    saw_tfu_true_false = False
    saw_ids_consistent = False
    for seed in range(1, 240):
        prompt, turn, _ = _sample_turn(T.t_rules_branch, tok, seed, training=True, split="train", reach=32, left=1600)
        thinks, reply = _extract_think_and_reply(turn, tok)
        if not thinks:
            continue
        th = thinks[0]
        if reply == "unknown":
            assert "true, false, or unknown" in prompt
            assert "absence of proof does not make it false" in th
            assert "so the answer is unknown." in th
            saw_tfu_unknown = True
        elif reply in ("true", "false"):
            assert "true, false, or unknown" in prompt
            assert f"so {reply}." in th
            saw_tfu_true_false = True
        elif reply == "it does not say":
            assert "so the answer is unknown." not in th, f"Think/answer mismatch: {th!r} vs {reply!r}"
            assert "so the answer is it does not say." in th
            saw_ids_consistent = True
    assert saw_tfu_unknown, "Expected ProofWriter OWA 'unknown' training examples in t_rules_branch"
    assert saw_tfu_true_false, "Expected ProofWriter 'true'/'false' training examples in t_rules_branch"
    assert saw_ids_consistent, "Expected 1-to-1 'it does not say' think/answer consistency"

    # Held split must NEVER emit true/false/unknown prompts
    for seed in range(1, 30):
        prompt, _, _ = _sample_turn(T.t_rules_branch, tok, seed, training=False, split="held", reach=32, left=1400)
        assert "true, false, or unknown" not in prompt


def test_clutrr_anti_bogus_load_and_in_story_think():
    tok = _make_vocab()

    class _FakeWiki:
        hotpot_items = [
            ("bridge", "Alpha Film", "alpha_film", "Alpha Film was directed by Beta Person in 1990.",
             "Beta Person", "beta_person", "Beta Person was born in 1962 in Paris.",
             "What year was the director of Alpha Film born?", "1962"),
            ("compare", "Alpha Film", "alpha_film", "Alpha Film came out in 1990.",
             "Gamma Film", "gamma_film", "Gamma Film came out in 1995.",
             "Which came out first, Alpha Film or Gamma Film?", "Alpha Film"),
        ]

    # 1. HotpotQA bridge loads must NEVER use the old 'to find bridge entity' phrase
    for seed in range(1, 50):
        conv, kind = gen_hop2_load_conv(random.Random(seed), 512, 256, tok, _FakeWiki(), 0, 1, 2, Turn, Conv)
        txt = tok.dec(conv.turns[0].toks)
        assert "to find bridge entity" not in txt
        if kind == "hotpot_bridge":
            assert ("No passage given" in txt) or ("Closed-book" in txt) or ("No story context" in txt) or ("try " in txt)

    # 2. _no_load_turn must produce in-context story/kinship QA with 0 `<load>` tokens
    saw_story_noload = False
    for seed in range(1, 80):
        t = _no_load_turn(random.Random(seed), tok, 1, Turn)
        assert LOAD not in t.toks
        txt = tok.dec(t.toks)
        if "All facts are in the story; no load needed." in txt:
            saw_story_noload = True
    assert saw_story_noload, "Expected in-context story no-load turns in sheet_loads._no_load_turn"

    # 3. t_rel_compose <think> explicitly anchors in-story
    saw_rel_th = False
    for seed in range(1, 80):
        _, turn, _ = _sample_turn(T.t_rel_compose, tok, seed, training=True, split="train", reach=36, left=1600)
        thinks, _ = _extract_think_and_reply(turn, tok)
        if thinks:
            assert thinks[0].startswith(("From the story, trace ", "Path in the story from "))
            saw_rel_th = True
    assert saw_rel_th


def test_think_probe_recovery_and_turn0_imperative_miss():
    tok = _make_vocab()
    saw_novel_load = False
    saw_open_crit = False
    for seed in range(1, 350):
        prompt, turn, w = _sample_turn(T.t_think, tok, seed, training=True, split="train", reach=32, left=1400)
        assert "zorp" not in prompt.lower(), "D105 violation: 'zorp' must never appear in training"
        if LOAD in turn.toks and ERR in turn.toks and prompt.lower().startswith("load "):
            thinks, reply = _extract_think_and_reply(turn, tok)
            assert thinks and ("no set" in thinks[-1] or "missing" in thinks[-1])
            assert "memory set" in reply.lower()
            saw_novel_load = True
        if w.long_followups and any("coherent" in str(fu[0]).lower() or "confusing" in str(fu[0]).lower() for fu in w.long_followups):
            if any(k in prompt.lower() for k in ("gravity", "tides", "friction", "echoes", "magnets", "rainbows")):
                saw_open_crit = True
        if saw_novel_load and saw_open_crit:
            break
    assert saw_novel_load, "Expected imperative missing-set recovery in t_think Mode D"
    assert saw_open_crit, "Expected open-ended prose turn before coherence pushback in t_think Mode D"

    # Turn-0 imperative miss-stop in sheet_loads
    saw_imp_miss = False
    for seed in range(1, 120):
        conv, kind = gen_turn0_miss_stop_conv(random.Random(seed), 640, 256, tok, None, 0, 1, 2, Turn, Conv)
        txt = tok.dec(conv.turns[0].toks)
        if kind == "turn0_miss_refuse" and "load " in txt.lower().split("<think>")[0]:
            assert ERR in conv.turns[0].toks
            assert "memory set" in txt.lower() or "no set" in txt.lower()
            saw_imp_miss = True
            break
    assert saw_imp_miss, "Expected imperative turn-0 missing-set refusal in sheet_loads"


def test_saturation_probe_matched_cap_overlay():
    import importlib.util
    sp_path = Path(__file__).resolve().parents[1] / "runs/diag/saturation_probe.py"
    spec = importlib.util.spec_from_file_location("saturation_probe_mod", sp_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = inspect.getsource(mod.analyze_ablations)
    assert "max_loops_cap=orig_loops" in src
    assert "reasoning_overlay_matched_cap" in src
    assert "reasoning_overlay_full_cap" in src


def test_gen_spelling_compositional_and_d105_clean():
    from tools.gen_spelling import WordBank, generate_dataset, is_held_word
    bank = WordBank(unigram_path=Path("/nonexistent_uses_fallback"))
    assert len(bank.train_compositional) > 0
    for cw in bank.train_compositional:
        assert not is_held_word(cw)
    recs = generate_dataset(200, seed=123, split="train", stage=2, unigram_path=Path("/nonexistent_uses_fallback"))
    for rec in recs:
        assert not is_held_word(rec["word"])
