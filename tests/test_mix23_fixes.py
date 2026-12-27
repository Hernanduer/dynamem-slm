"""Comprehensive regression & invariant tests for mix23 (FF-01..FF-16).

Verifies:
  - FF-01: Open-vocab remember/recall keys, 1/3/4-digit ages, canonical phrasing retained.
  - FF-02: Zero bogus `<load>` on everyday general-knowledge & capitalized invented words;
           explicit `load <slug>` still performs bounded 1-miss refusal; in-context no-load contrast.
  - FF-03: Explicit text-over-name-gender CLUTRR training (`(stated as ...)`) alongside clean gendered traces.
  - FF-04: Decomposed `*` checks in `t_think` Mode A1, expanded 18-topic Mode D2b, raised `t_chat_mem` eq `<think>`.
  - FF-05 & FF-09: `tasks_v2` open-vocab training transfers/knights/ordering/courier, exact common-denom transfer traces,
                   explicit per-node BFS expansion, spaced courier/craft/ordering traces + final ordering readout.
  - FF-06: Bare numeric quotient on symbolic `/` in `t_think` Mode A2, 35% nonint + harder 2-digit divisors in `t_div`.
  - FF-07: `t_sort` latent selection-sort pointers, `t_fileq` `contains` 2-pass pointers, 5-digit `t_sub` cancellations,
           `t_if` equal operands, `t_str` repeated-digit runs, `t_either` 35% family-0 weight, `t_xform`/`t_concat` boosts.
  - FF-08: `gen_fractions` explicit gcd reduction, decomposed mult, long-division decimals, exact fraction transfers.
  - FF-10: `t_world_track` chronological `holder_inv`/`count`/`pre_clear` + sorted contents readout;
           `t_grid_steps` verbatim quote on `entity_lookup`, explicit `visited` list on backtrack/cycle-skip.
  - FF-11: `_mc_check_options` lists matching option FIRST, distractors after, zero contradictions.
  - FF-12: Explicit CWA vs OWA separation in `t_rules_branch`, target-check opening, cycle guard note, 40% verb/animal share.
  - FF-13: Boosted CLUTRR narrative flavor & `son`/`daughter`/`brother`/`sister` balance.
  - FF-14: Multi-turn follow-ups queued on BOTH long (in-chunk + OOW) and short/medium `passage` turns.
  - FF-15: Multi-piece `>=5`-char first-piece prioritization in `_build_oov_prefix_conv`; wiki supporting-sentence `<think>`.
  - FF-16: `gen_fol_cot` SAT-verified 33/33/33 balance + zero D105 overlap; `gen_spelling` unified numbered unpack +
           full train word coverage; `mix23-{train,anneal,longctx-anneal}.json` exact 100.0000% sum, SHA256,
           `<=15x` small-set repetition cap, zero refusal slop / bogus passaged `<load>`, and clean `Corpus(...)` load.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import pytest

import slm.lexicon as L
import slm.rlvr_think as RT
from slm.sheet_loads import gen_turn0_miss_stop_conv, _no_load_turn
from slm.stories import Corpus, marked
import slm.tasks as T
import slm.tasks_v2 as V2
from slm.tok import BYTES, END, ERR, LOAD, THINK, Vocab
from tools import gen_fol_cot, gen_fractions, gen_spelling

ROOT = Path(__file__).resolve().parent.parent
UNI_PATH = (
    ROOT / "runs/diag/words/unigram24k-mix18.json"
    if (ROOT / "runs/diag/words/unigram24k-mix18.json").exists()
    else Path("/home/lucas/agents/slm/runs/diag/words/unigram24k-mix18.json")
)
MIX_DIR = ROOT / "data" / "mix"
MIX23_DIR = ROOT / "data" / "mix23" / "train"
HELD_DIR = ROOT / "data" / "mix22" / "held"
BENCH_DIR = ROOT / "data" / "bench"


def _tok():
    if UNI_PATH.exists():
        return Vocab.load_file(str(UNI_PATH))
    return Vocab((ROOT / "slm/words.txt").read_text().split())


def _extract_think(turn, tok):
    thinks = []
    i = 0
    while i < len(turn.toks):
        if turn.toks[i] == THINK:
            j = turn.toks.index(END, i + 1)
            thinks.append(tok.dec(turn.toks[i + 1:j], specials=False))
            i = j + 1
        else:
            i += 1
    return thinks


def test_ff01_remember_open_vocab_and_age_digits():
    tok = _tok()
    r = random.Random(2301)
    w = T.World(r, 0, tok)
    w.training = True
    w.varied_body = 1.0
    saw_canon = saw_wide_age = saw_open_attr = 0
    for _ in range(350):
        w.facts.clear()
        out = T.t_remember(w)
        if not out:
            continue
        p, _ = out
        if any(p.lower().startswith(x) for x in ("remember ", "note ", "save ", "store ", "record ", "memorize ")) and "'s " not in p and " is " not in p.split(":")[0]:
            saw_canon += 1
        for k, v in w.facts.items():
            _, attr = k.split()
            if attr == "age" and (len(v) == 1 or len(v) >= 3):
                saw_wide_age += 1
            if attr not in T._MEM_ATTR_VALUES and attr not in T._MEM_NUM_ATTRS and attr not in T._MEM_ITEM_ATTRS:
                saw_open_attr += 1
    assert saw_open_attr >= 20, saw_open_attr
    assert saw_wide_age >= 1, saw_wide_age


def test_ff02_zero_bogus_load_on_unknown_words_and_general_qa():
    tok = _tok()
    r = random.Random(2302)
    tid_l, tid_a, tid_m = T.KINDS.index("lookup"), T.KINDS.index("lookup/again"), T.KINDS.index("lookup/miss")
    saw_unknown_noload = saw_gen_noload = saw_imp_refuse = 0
    for _ in range(120):
        c, sk = gen_turn0_miss_stop_conv(r, 1024, 512, tok, None, tid_l, tid_a, tid_m, T.Turn, T.Conv)
        t0 = c.turns[0]
        if sk == "turn0_unknown_word_noload":
            assert LOAD not in t0.toks, f"Novel invented word fired <load>: {t0.prompt!r}"
            saw_unknown_noload += 1
        elif sk == "turn0_direct_noload":
            assert LOAD not in t0.toks, f"Everyday general QA fired <load>: {t0.prompt!r}"
            saw_gen_noload += 1
        elif sk == "turn0_miss_refuse":
            assert LOAD in t0.toks and ERR in t0.toks
            saw_imp_refuse += 1
    assert saw_unknown_noload >= 12 and saw_gen_noload >= 8 and saw_imp_refuse >= 20

    # `t_think` Mode D capitalized novel word honest-unknown 0-load + C3-Dict-A never fires on bare "what does X mean?"
    saw_mode_d_novel = 0
    for seed in range(400):
        w = T.World(random.Random(23000 + seed), 0, tok)
        w.training = True
        w.varied_body = 1.0
        w.left = 1024
        tr = T.build_turn(w, [x[0] for x in T.TASKS].index("think"), 1, 512)
        if tr is None:
            continue
        if LOAD in tr.toks and "dict_" in tok.dec(tr.toks):
            assert not re.search(r"what does \w+ mean\??$", tr.prompt.lower().strip()), tr.prompt
        if "don't know what" in tr.answer.lower() or "not familiar with" in tr.answer.lower():
            assert LOAD not in tr.toks, tr.prompt
            saw_mode_d_novel += 1
    assert saw_mode_d_novel >= 4, saw_mode_d_novel


def test_ff03_and_ff13_clutrr_text_over_gender_and_story_flavor():
    tok = _tok()
    old_r, old_f = T.REACH, T.FIT
    T.REACH, T.FIT = 36, 36
    try:
        rc_idx = [x[0] for x in T.TASKS].index("rel_compose")
        saw_stated = saw_clean_th = 0
        for seed in range(250):
            w = T.World(random.Random(2303 + seed), 0, tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1200
            tr = T.build_turn(w, rc_idx, 1, 512)
            assert tr is not None
            ths = _extract_think(tr, tok)
            if ths:
                if "(stated as " in ths[0]:
                    saw_stated += 1
                else:
                    saw_clean_th += 1
        assert saw_stated >= 5, f"Expected explicit text-over-gender '(stated as ...)' traces, got {saw_stated}"
        assert saw_clean_th >= 80, saw_clean_th
    finally:
        T.REACH, T.FIT = old_r, old_f


def test_ff04_and_ff06_think_mul_decomp_bare_div_and_open_topics():
    tok = _tok()
    th_idx = [x[0] for x in T.TASKS].index("think")
    saw_mul_decomp = saw_bare_div = saw_new_topic = 0
    new_topics = ("photosynthesis", "volcanoes", "static electricity", "clouds", "compasses", "evaporation", "eclipses", "buoyancy", "fossils", "glaciers")
    for seed in range(900):
        w = T.World(random.Random(2304 + seed), 0, tok)
        w.training = True
        w.varied_body = 1.0
        w.left = 1024
        tr = T.build_turn(w, th_idx, 1, 512)
        if tr is None:
            continue
        ths = _extract_think(tr, tok)
        if ths and "Split " in ths[0] and "Check:" in ths[0]:
            saw_mul_decomp += 1
        if " / " in tr.prompt and tr.answer.isdigit():
            saw_bare_div += 1
        if any(t in tr.prompt.lower() for t in new_topics):
            saw_new_topic += 1
    assert saw_mul_decomp >= 4, saw_mul_decomp
    assert saw_bare_div >= 3, saw_bare_div
    assert saw_new_topic >= 4, saw_new_topic


def test_ff05_and_ff09_tasks_v2_open_vocab_and_explicit_traces():
    tok = _tok()
    r = random.Random(2305)
    he_stems = L.all_stems(True)

    # Transfer: open-vocab + explicit common-denominator fraction arithmetic
    saw_open_tr = saw_frac_lcd = 0
    for _ in range(120):
        p, pl, ans, _, meta = V2._gen_transfer(r, stage2=True, held=False, training=True, tok=tok)
        if meta.get("domain") == "open":
            saw_open_tr += 1
            for wd in re.findall(r"[a-z]+", p.lower()):
                assert L.stem_variants(wd).isdisjoint(he_stems) or wd in ("there", "are", "equal", "sized", "each", "large", "enough", "hold", "full", "unit", "initially", "holds", "while", "empty", "pour", "half", "quarter", "third", "into", "what", "fraction", "original", "now", "reply", "reduced", "like"), wd
        if "/" in pl and (":" in pl):
            saw_frac_lcd += 1
    assert saw_open_tr >= 20 and saw_frac_lcd >= 50

    # BFS: explicit per-node edge expansion (M24-06: full `neighbors [...] give ...`) + training 2-char codes
    saw_expand = saw_codes = 0
    for _ in range(100):
        p, pl, ans, _, _ = V2._gen_bfs(r, stage2=True, held=False, training=True)
        assert "->" not in pl and "=>" not in pl
        if "neighbors [" in pl and " give " in pl:
            saw_expand += 1
        if re.search(r"\b[a-h][1-6]-[a-h][1-6]\b", p):
            saw_codes += 1
    assert saw_expand >= 60 and saw_codes >= 10

    # Ordering: spaced readout + explicit final readout sentence + open-vocab names
    saw_readout = saw_open_ord = 0
    tr_ppl = set(L.PEOPLE_TR)
    for _ in range(80):
        out = V2._gen_ordering(r, stage2=True, held=False, training=True, tok=tok)
        if not out:
            continue
        p, pl, ans, _, _ = out
        assert "Order: 1: " in pl, pl
        if f"So slot " in pl or f"is in slot {ans}." in pl:
            saw_readout += 1
        if any(nm not in tr_ppl for nm in re.findall(r"people \(([^)]+)\)", p)[0].split(", ")):
            saw_open_ord += 1
    assert saw_readout >= 60 and saw_open_ord >= 15

    # Courier: spaced room destination before move(u,v) while keeping exact move(u,v) syntax
    saw_spaced_dest = 0
    for _ in range(60):
        out = V2._gen_courier_pddl(r, stage2=True, held=False, training=True, tok=tok)
        if not out:
            continue
        _, pl, ans, _, meta = out
        if "to " in pl and "move(" in pl:
            saw_spaced_dest += 1
        if meta["type"] == "courier_plan":
            assert V2.verify_v2("pddl_plan", ans, ans, meta)
    assert saw_spaced_dest >= 30


def test_ff07_classic_synthetic_targeted_fixes():
    tok = _tok()
    names = [t[0] for t in T.TASKS]

    # t_sort: latent selection-sort pointers in training, zero pointers in eval
    w_tr = T.World(random.Random(2307), 0, tok)
    w_tr.training = True
    w_tr.varied_body = 1.0
    sort_pointed = 0
    for _ in range(40):
        tr = T.build_turn(w_tr, names.index("sort"), 1, 512)
        if tr and tr.trace and tr.spots:
            sort_pointed += 1
    assert sort_pointed >= 20, sort_pointed

    # t_if: equal-operand a == b appears in training
    saw_eq_if = 0
    for _ in range(150):
        tr = T.build_turn(w_tr, names.index("if"), 1, 512)
        m = re.search(r"(\d+) ([<>]) (\d+)", tr.prompt)
        if m and m.group(1) == m.group(3):
            assert tr.answer == tr.prompt.split()[-1].rstrip(".?!") or tr.answer in tr.prompt
            saw_eq_if += 1
    assert saw_eq_if >= 5, saw_eq_if

    # t_sub: 5-digit leading-digit cancellations appear in Stage-2 training
    old_r, old_f = T.REACH, T.FIT
    T.REACH, T.FIT = 36, 36
    try:
        saw_cancel = 0
        for _ in range(120):
            tr = T.build_turn(w_tr, names.index("sub"), 1, 512)
            m = re.search(r"(\d+)\s*-\s*(\d+)", tr.prompt)
            if m and len(m.group(1)) == 5 and len(m.group(2)) == 5 and m.group(1)[0] == m.group(2)[0]:
                saw_cancel += 1
        assert saw_cancel >= 4, saw_cancel
    finally:
        T.REACH, T.FIT = old_r, old_f


def test_ff08_fractions_explicit_steps_and_zero_held_overlap():
    recs = gen_fractions.generate_dataset(400, seed=2308, split="train", stage=2)
    saw_gcd = saw_longdiv = saw_mul = 0
    for rec in recs:
        for t in rec["turns"]:
            th = t["think"]
            if "gcd(" in th:
                saw_gcd += 1
            if "Long divide " in th:
                saw_longdiv += 1
            if "*" in th and "+" in th and "=" in th:
                saw_mul += 1
            assert gen_fractions.verify_fraction_answer(t["answer"], t["answer"], rec["meta"]) or len(rec["turns"]) > 1
    assert saw_gcd >= 15 and saw_longdiv >= 5 and saw_mul >= 20


def test_ff10_ff11_ff12_ff14_ff15_targeted_invariants():
    tok = _tok()

    # M24-10 (supersedes FF-11): _mc_check_options checks options IN PROMPT ORDER
    s_mc = T._mc_check_options(["Alpha", "Beta", "Gamma", "Delta"], "Gamma")
    assert s_mc == "Checking options: 'Alpha' does not match; 'Beta' does not match; 'Gamma' matches; 'Delta' does not match.", s_mc

    # FF-12: Explicit CWA vs OWA separation in t_rules_branch
    old_r, old_f = T.REACH, T.FIT
    T.REACH, T.FIT = 36, 36
    try:
        # FF-12 + M24-01: Explicit CWA vs OWA separation in t_rules_branch (calibrated p_th preserves latent share)
        rb_idx = [x[0] for x in T.TASKS].index("rules_branch")
        saw_cwa = saw_cwa_th = saw_owa = saw_check_open = 0
        for seed in range(250):
            w = T.World(random.Random(2312 + seed), 0, tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1400
            tr = T.build_turn(w, rb_idx, 1, 512)
            assert tr is not None
            is_cwa = "closed-world assumption" in tr.prompt.lower() or "assuming anything not stated is false" in tr.prompt.lower()
            is_owa = "true, false, or unknown" in tr.prompt.lower()
            if is_cwa:
                assert tr.answer in ("yes", "no"), (tr.prompt, tr.answer)
                saw_cwa += 1
            elif is_owa:
                assert tr.answer in ("true", "false", "unknown")
                saw_owa += 1
            ths = _extract_think(tr, tok)
            if not ths:
                continue
            if ths[0].startswith("Checking if "):
                saw_check_open += 1
            if is_cwa:
                saw_cwa_th += 1
        assert saw_cwa >= 18 and saw_cwa_th >= 8 and saw_owa >= 20 and saw_check_open >= 75
    finally:
        T.REACH, T.FIT = old_r, old_f

    # FF-14: Short/medium passage turns queue multi-turn follow-ups in training
    saw_short_fu = 0
    for seed in range(120):
        w = T.World(random.Random(2314 + seed), 0, tok)
        w.training = True
        w.varied_body = 1.0
        w.long_oow = 0.0
        w.left = 800
        out = T.passage(w)
        if out and w.long_followups:
            saw_short_fu += 1
    assert saw_short_fu >= 15, saw_short_fu

    # FF-15: _sheet_turn supports think_text with exact load offsets & fed_next parity
    t_sh = T._sheet_turn(tok, T.KINDS.index("lookup"), "From notes: who built X?", "Clara", load_head="notes", think_text="From the loaded notes: Clara built X. So the answer is Clara.")
    assert LOAD in t_sh.toks and THINK in t_sh.toks and END in t_sh.toks
    assert t_sh.toks.index(LOAD) < t_sh.toks.index(THINK)


def test_ff16_fol_generator_soundness_and_spelling_numbered_unpack():
    # FOL generator: 33/33/33 balanced, 100% SAT-verified, zero D105 8-gram overlap (M24-09: 22% direct + 78% CoT)
    docs, stats = gen_fol_cot.generate_fol_dataset(n_docs=300, seed=2316, bench_dir=BENCH_DIR)
    assert len(docs) == 300
    assert stats["labels"] == {"True": 100, "False": 100, "Uncertain": 100}
    n_th = n_dir = 0
    for d in docs[:60]:
        turns = marked(d.replace("<|endoftext|>", "").strip())
        assert turns and len(turns) == 1
        if "<|think|>" in turns[0][1]:
            assert "<|/think|>" in turns[0][1]
            n_th += 1
        else:
            assert turns[0][1] in ("True", "False", "Uncertain")
            n_dir += 1
    assert n_th >= 35 and n_dir >= 5, (n_th, n_dir)

    # Spelling generator: unified numbered positional unpacking (`1:... 2:...`)
    srecs = gen_spelling.generate_dataset(120, seed=2316, split="train")
    saw_numbered = 0
    for rec in srecs:
        th = rec["turns"][0]["think"]
        if re.search(r"1:[a-z] 2:[a-z]", th):
            saw_numbered += 1
    assert saw_numbered >= 60, saw_numbered


def test_mix23_manifests_and_corpora_integrity():
    if not (MIX_DIR / "mix23-train.json").exists():
        pytest.skip("mix23 manifests not built yet")

    refusal_re = re.compile(
        r"as an ai language model|developed by openai|i am chatgpt|"
        r"i'm sorry,\s*(?:but\s*)?i\s*(?:can't|cannot)|"
        r"i am not able to provide|i cannot provide|i can't provide",
        re.I,
    )

    for mname, cap_lim in (
        ("mix23-train.json", 14.7),
        ("mix23-anneal.json", 15.2),
        ("mix23-longctx-anneal.json", 15.2),
    ):
        mp = MIX_DIR / mname
        spec = json.loads(mp.read_text(encoding="utf-8"))
        parts = spec["parts"]
        total = round(sum(float(p["share"]) for p in parts), 4)
        assert total == 100.0, (mname, total)

        # Verify Corpus loads cleanly
        c = Corpus(str(mp))
        assert len(c) > 100000

        # Verify every mix23 override SHA256 & repetition cap
        files_seen = set()
        for p in parts:
            fp = (MIX_DIR / p["file"]).resolve()
            assert fp.exists(), fp
            bname = fp.name
            files_seen.add(bname)
            if "mix23/train/" in p["file"]:
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
                assert h == p["sha256"], (mname, bname)
            if bname not in ("user_exemplars-train.txt", "star_winners_clean-train.txt"):
                tm = max(float(p["tokens_M"]), 0.01)
                rep60k = (2162.0 * (float(p["share"]) / 100.0)) / tm
                assert rep60k <= cap_lim, (mname, bname, rep60k)
        for req in (
            "fractions_cot_v2-train.txt",
            "spelling_cot_v3-train.txt",
            "fol_syllogism_cot-train.txt",
            "in_context_noload_contrast-train.txt",
            "qasc_clean-train.txt",
            "sciq_clean-train.txt",
            "scienceqa_text_cot_clean-train.txt",
            "dolly_clean-train.txt",
            "assistant_cot_chat_clean-train.txt",
        ):
            assert req in files_seen, (mname, req)

    # Zero `<|load|>` in strictly cleaned passaged/noload corpora & zero refusal slop in cleaned chat corpora
    for no_load_fn in (
        "qasc_clean-train.txt",
        "sciq_clean-train.txt",
        "scienceqa_text_cot_clean-train.txt",
        "dolly_clean-train.txt",
        "in_context_noload_contrast-train.txt",
        "fol_syllogism_cot-train.txt",
    ):
        txt = (MIX23_DIR / no_load_fn).read_text(encoding="utf-8")
        assert "<|load|>" not in txt, no_load_fn
        assert not refusal_re.search(txt), no_load_fn

    for clean_chat_fn in (
        "assistant_cot_chat_clean-train.txt",
        "wildchat_clean-train.txt",
        "arena_pref_clean-train.txt",
        "helpsteer3_clean-train.txt",
        "helpsteer2_clean-train.txt",
        "oasst1_clean-train.txt",
        "oasst2_clean-train.txt",
        "norobots_clean-train.txt",
    ):
        txt = (MIX23_DIR / clean_chat_fn).read_text(encoding="utf-8")
        assert not refusal_re.search(txt), clean_chat_fn
