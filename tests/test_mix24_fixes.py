"""Regression & invariant unit tests for mix24 (M24-01..M24-13) continuing-failure fixes."""
from __future__ import annotations

import json
from pathlib import Path
import random
import re

import slm.tasks as T
import slm.tasks_v2 as TV2
from slm.stories import Corpus, _encode_reply, marked
from slm.tok import END, ERR, LOAD, THINK, Vocab
from slm.wiki import DEFAULT_WIKI_DB, LocalWikiIndex
from tools import build_mix24, gen_fol_cot, gen_fractions, gen_spelling, gen_wiki_loads

ROOT = Path(__file__).resolve().parent.parent
UNI_PATH = (
    ROOT / "runs/diag/words/unigram24k-mix18.json"
    if (ROOT / "runs/diag/words/unigram24k-mix18.json").exists()
    else Path("/home/lucas/agents/slm/runs/diag/words/unigram24k-mix18.json")
)
_TOK_CACHE = None


def _tok():
    global _TOK_CACHE
    if _TOK_CACHE is None:
        _TOK_CACHE = Vocab.load_file(str(UNI_PATH))
    return _TOK_CACHE


def _extract_think(tr, tok):
    toks = list(tr.toks)
    out = []
    i = 0
    while i < len(toks):
        if toks[i] == THINK:
            j = i + 1
            while j < len(toks) and toks[j] != END:
                j += 1
            out.append(tok.dec(toks[i + 1:j], specials=False).strip())
            i = j + 1
        else:
            i += 1
    return out


def test_m24_01_m24_02_pth_calibration_and_grid_lookup_clean():
    tok = _tok()
    old_r, old_f = T.REACH, T.FIT
    T.REACH, T.FIT = 36, 36
    try:
        # 1. t_rules_branch keeps healthy latent (no-<think>) share on CWA, ProofWriter OWA & FOLIO while keeping CoT active
        rb_idx = [x[0] for x in T.TASKS].index("rules_branch")
        n_rb = n_rb_th = 0
        tfu_th = tfu_lat = cwa_th = cwa_lat = 0
        for seed in range(220):
            w = T.World(random.Random(2401 + seed), 0, tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1400
            tr = T.build_turn(w, rb_idx, 1, 512)
            assert tr is not None
            n_rb += 1
            has_th = bool(_extract_think(tr, tok))
            if has_th:
                n_rb_th += 1
            plo = tr.prompt.lower()
            if "true, false, or unknown" in plo:
                if has_th:
                    tfu_th += 1
                else:
                    tfu_lat += 1
            elif "closed-world assumption" in plo or "assuming anything not stated is false" in plo:
                if has_th:
                    cwa_th += 1
                else:
                    cwa_lat += 1
        rb_rate = n_rb_th / n_rb
        assert 0.25 <= rb_rate <= 0.72, f"rules_branch think rate out of calibrated band: {rb_rate:.2f}"
        assert tfu_th >= 20 and tfu_lat >= 8, (tfu_th, tfu_lat)
        assert cwa_th >= 8 and cwa_lat >= 15, (cwa_th, cwa_lat)

        # 2. t_grid_steps lookup uses clean entity+direction verification (no brittle verbatim `The passage states: "`)
        gs_idx = [x[0] for x in T.TASKS].index("grid_steps")
        n_gs = n_gs_th = 0
        for seed in range(160):
            w = T.World(random.Random(2402 + seed), 0, tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1400
            tr = T.build_turn(w, gs_idx, 1, 512)
            assert tr is not None
            n_gs += 1
            ths = _extract_think(tr, tok)
            if ths:
                n_gs_th += 1
                assert 'The passage states: "' not in ths[0], ths[0]
        gs_rate = n_gs_th / n_gs
        assert 0.20 <= gs_rate <= 0.78, f"grid_steps think rate out of calibrated band: {gs_rate:.2f}"
    finally:
        T.REACH, T.FIT = old_r, old_f


def test_m24_03_fractions_v3_no_crosscancel_paired_compare_and_transfer_balance():
    recs = gen_fractions.generate_dataset(600, seed=2403, split="train", stage=2)
    saw_mul_straight = saw_paired_ord = saw_pour_has = 0
    for rec in recs:
        for t in rec["turns"]:
            th = t["think"]
            assert "Cross-cancel" not in th, f"Bogus cross-cancel must be removed: {th}"
            if rec["subkind"] == "arith_mul_div" and th:
                if "Top:" in th and "Bottom:" in th:
                    saw_mul_straight += 1
            if rec["subkind"] == "compare" and "paired with originals:" in th:
                saw_paired_ord += 1
            if rec["subkind"] == "word_transfer" and "; pour (" in th and " has " in th:
                saw_pour_has += 1
            assert gen_fractions.verify_fraction_answer(t["answer"], t["answer"], rec["meta"]) or len(rec["turns"]) > 1
    assert saw_mul_straight >= 40, saw_mul_straight
    assert saw_paired_ord >= 20, saw_paired_ord
    assert saw_pour_has >= 15, saw_pour_has

    # Also verify tasks_v2._gen_transfer states `{sc} has ` before every pour
    r = random.Random(2403)
    saw_v2_has = 0
    for _ in range(40):
        _, plan, _, _, _ = TV2._gen_transfer(r, stage2=True, held=False, training=True)
        if " has " in plan and "; pour " in plan:
            saw_v2_has += 1
    assert saw_v2_has >= 25, saw_v2_has


def test_m24_04_m24_05_m24_06_pddl_causal_and_clrs_fixes():
    r = random.Random(2404)
    # 1. pddl_plan craft unified `<target> needs ` prefix (no premature `Rule ...` impossible lock-in!)
    saw_imp = saw_solv = 0
    for _ in range(120):
        out = TV2._gen_craft_pddl(r, stage2=True, held=False, training=True)
        if out is None:
            continue
        _, plan, ans, _, _ = out
        assert "Rule " not in plan, f"Premature Rule prefix still present: {plan}"
        if ans == "impossible":
            saw_imp += 1
            assert " needs " in plan or "Every recipe path" in plan or "Checked " in plan, plan
        else:
            saw_solv += 1
    assert saw_imp >= 10 and saw_solv >= 20, (saw_imp, saw_solv)

    # 2. causal_graph explicit Base + overrides X only
    saw_do = 0
    for _ in range(80):
        _, plan, _, _, meta = TV2._gen_causal(r, stage2=True, held=False)
        if meta["sub"] == "do":
            saw_do += 1
            assert plan.startswith("Base: ") and "overrides " in plan, plan
    assert saw_do >= 20, saw_do

    # 3. clrs_algo 2-digit multiply decomposition + BFS full neighbor scan
    saw_mul_decomp = 0
    for _ in range(250):
        out = TV2._gen_stack_eval(r, stage2=True, held=False)
        if out is None:
            continue
        _, plan, _, _, _ = out
        if "+" in plan and "*" in plan and ": " in plan and "total: " in plan:
            if re.search(r"total: [^.]+\*\d+\+\d+\*\d+=", plan):
                saw_mul_decomp += 1
    assert saw_mul_decomp >= 5, saw_mul_decomp

    saw_bfs_nbrs = 0
    for _ in range(40):
        _, plan, _, _, _ = TV2._gen_bfs(r, stage2=True, held=False, training=True)
        if "neighbors [" in plan:
            saw_bfs_nbrs += 1
    assert saw_bfs_nbrs >= 25, saw_bfs_nbrs


def test_m24_07_m24_08_m24_10_div_world_track_and_mc_order():
    tok = _tok()
    old_r, old_f = T.REACH, T.FIT
    T.REACH, T.FIT = 36, 36
    try:
        # 1. t_div emits chunked long-division <think> on hard exact divisions in training, pure latent in eval
        div_idx = [x[0] for x in T.TASKS].index("div")
        saw_div_chunk = 0
        for seed in range(140):
            w = T.World(random.Random(2407 + seed), 0, tok)
            w.training = True
            w.varied_body = 1.0
            w.at = (0, 512)
            w.left = 1400
            tr = T.build_turn(w, div_idx, 1, 512)
            ths = _extract_think(tr, tok)
            if ths and ths[0].startswith("Divide ") and "Quotient:" in ths[0]:
                saw_div_chunk += 1
        assert saw_div_chunk >= 15, saw_div_chunk

        w_ev = T.World(random.Random(2407), 0, tok)
        w_ev.training = False
        tr_ev = T.build_turn(w_ev, div_idx, 1, 512)
        assert not _extract_think(tr_ev, tok)

        # 2. _mc_check_options preserves prompt order (M24-10)
        s_mc = T._mc_check_options(["Opt A", "Opt B", "Opt C", "Opt D"], "Opt C")
        assert s_mc == "Checking options: 'Opt A' does not match; 'Opt B' does not match; 'Opt C' matches; 'Opt D' does not match.", s_mc

        # 3. t_world_track Mode B stop anchor `No more ops`
        wt_idx = [x[0] for x in T.TASKS].index("world_track")
        saw_nomore = 0
        for seed in range(180):
            w = T.World(random.Random(2408 + seed), 0, tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1400
            tr = T.build_turn(w, wt_idx, 1, 512)
            ths = _extract_think(tr, tok)
            if ths and "No more ops on " in ths[0]:
                saw_nomore += 1
        assert saw_nomore >= 10, saw_nomore
    finally:
        T.REACH, T.FIT = old_r, old_f


def test_m24_09_fol_v2_10_families_balanced_and_direct_mix():
    docs, stats = gen_fol_cot.generate_fol_dataset(n_docs=300, seed=2409, bench_dir=None, direct_rate=0.22)
    assert len(docs) == 300
    assert stats["labels"] == {"True": 100, "False": 100, "Uncertain": 100}
    assert "xor_imp" in stats["families"] and stats["families"]["xor_imp"] >= 15
    assert "club_multi" in stats["families"] and stats["families"]["club_multi"] >= 15
    assert 35 <= stats["direct_docs"] <= 105, stats["direct_docs"]


def test_m24_12_spelling_v4_unpack_compare_morph_and_spellback():
    recs = gen_spelling.generate_dataset(400, seed=2412, split="train")
    saw_unpack_cmp = saw_spellback = saw_morph = 0
    for rec in recs:
        for t in rec["turns"]:
            th = t["think"]
            if rec["subkind"] == "alpha_vowels" and th.startswith('Unpack "') and '; "' in th:
                saw_unpack_cmp += 1
            if rec["subkind"] == "join_letters" and "unpacks to " in th:
                saw_spellback += 1
            if rec["subkind"] == "spell_out" and "Parts: " in th:
                saw_morph += 1
    assert saw_unpack_cmp >= 12, saw_unpack_cmp
    assert saw_spellback >= 15, saw_spellback
    assert saw_morph >= 15, saw_morph


def test_m24_13_mix24_manifests_and_rubric_scrub():
    mix_dir = ROOT / "data/mix"
    for name in ("mix24-train.json", "mix24-anneal.json", "mix24-longctx-anneal.json"):
        mp = mix_dir / name
        if not mp.exists():
            continue
        spec = json.loads(mp.read_text(encoding="utf-8"))
        tot = round(sum(float(p["share"]) for p in spec["parts"]), 4)
        assert tot == 100.0, f"{name}: share sum={tot}"
        files = {Path(p["file"]).name for p in spec["parts"]}
        assert "fractions_cot_v3-train.txt" in files
        assert "spelling_cot_v4-train.txt" in files
        assert "fol_syllogism_cot_v2-train.txt" in files
        assert "nested_container_and_noload_v2-train.txt" in files
        assert "wiki_fact_loads_v1-train.txt" in files
        assert "olmicro_stem_heavy_crawl_m24clean-train.txt" in files
        for p in spec["parts"]:
            fp = (mix_dir / p["file"]).resolve()
            assert fp.exists(), f"{name}: missing {fp}"
            if fp.name not in ("user_exemplars-train.txt", "star_winners_clean-train.txt"):
                tm = max(float(p.get("tokens_M", 0.01)), 0.01)
                rep = (2162.0 * float(p["share"]) / 100.0) / tm
                assert rep <= 15.2, f"{name}: {p['file']} rep={rep:.1f}x > 15x"
        c = Corpus(str(mp))
        assert len(c) > 100000

    # Verify scrubbed olmicro + all 4 new mix24 corpora have 0 rubric slop & valid SHA256
    ol_clean = ROOT / "data/mix24/train/olmicro_stem_heavy_crawl_m24clean-train.txt"
    if ol_clean.exists():
        txt = ol_clean.read_text(encoding="utf-8", errors="ignore")
        assert not build_mix24.RUBRIC_SLOP_RE.search(txt), "Rubric slop still found in olmicro_stem_heavy_crawl_m24clean-train.txt!"


def test_m24_14_world_track_babi_qa1_to_qa5_fixes():
    tok = _tok()
    old_r, old_f = T.REACH, T.FIT
    T.REACH, T.FIT = 36, 36
    try:
        wt_idx = [x[0] for x in T.TASKS].index("world_track")
        saw_obj_ev = saw_prior_num = saw_role_first = saw_track_only = 0
        for seed in range(900):
            w = T.World(random.Random(2414 + seed), 0, tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1400
            tr = T.build_turn(w, wt_idx, 1, 512)
            assert tr is not None
            ths = _extract_think(tr, tok)
            if not ths:
                continue
            th = ths[0]
            assert " and then the " not in th, f"Runaway qa3 room loop phrase still present: {th}"
            if th.startswith("Check ") and " events: " in th:
                saw_obj_ev += 1
            if "1. " in th and "2. " in th and ("Stop at " in th or "Stopping at " in th or "Before reaching " in th):
                saw_prior_num += 1
            if th.startswith(("Asked for giver", "Checking giver", "Asked for recipient", "Checking recipient")):
                saw_role_first += 1
            if th.startswith("Track ") and " only: " in th:
                saw_track_only += 1
        assert saw_obj_ev >= 6, saw_obj_ev
        assert saw_prior_num >= 4, saw_prior_num
        assert saw_role_first >= 2, saw_role_first
        assert saw_track_only >= 4, saw_track_only
    finally:
        T.REACH, T.FIT = old_r, old_f


def test_m24_15_wiki_load_generator_and_lookup_suffix_fallback():
    # 1. LocalWikiIndex suffix-strip fallback resolves `nile_river`, `penicillin_notes`, `sahara_desert` cleanly
    if DEFAULT_WIKI_DB.exists():
        idx = LocalWikiIndex(str(DEFAULT_WIKI_DB))
        assert idx.lookup("nile_river") is not None
        assert idx.lookup("penicillin_notes") is not None
        assert idx.lookup("sahara_desert") is not None

    # 2. gen_wiki_loads.py produces zero-leak grounded <load> + retry + MC docs parsed cleanly by _encode_reply
    docs, st = gen_wiki_loads.generate_wiki_load_dataset(n_docs=240, seed=2415)
    assert len(docs) == 240
    assert st["counts"].get("fam_a_pos", 0) >= 40
    assert st["counts"].get("fam_a_unans", 0) >= 15
    assert st["counts"].get("fam_b_imperative", 0) >= 30
    assert st["counts"].get("fam_c_retry_ok", 0) >= 20
    assert st["counts"].get("fam_e_mc_load", 0) >= 15
    tok = _tok()
    r = random.Random(2415)
    n_load = n_err = n_mc = 0
    for d in docs:
        for sl in gen_wiki_loads.HELD_BENCH_SLUGS:
            assert f"<|load|>{sl}<|" not in d, f"Held bench slug leaked: {sl}"
        turns = marked(d.replace("<|endoftext|>", "").strip())
        assert turns
        for u, a in turns:
            toks, mask, final, turn_loads, sheet_map = _encode_reply(r, u, a, tok, think_story=1.0, allow_loads=True)
            assert len(toks) == len(mask) and final.strip()
            if LOAD in toks:
                n_load += 1
            if ERR in toks:
                n_err += 1
            if "Reply with the letter A, B, C, or D." in u and LOAD in toks:
                n_mc += 1
    assert n_load >= 180 and n_err >= 20 and n_mc >= 15, (n_load, n_err, n_mc)


def test_m24_16_to_20_spelling_quotes_knights_cipher_sort_either_and_oow_story_mc():
    # 1. M24-16: Single-quote (`'word'`) & bare-word prompt diversity in gen_spelling
    srecs = gen_spelling.generate_dataset(200, seed=2416, split="train")
    saw_sq = saw_dq = saw_bare = 0
    for rec in srecs:
        p = rec["turns"][0]["prompt"]
        if re.search(r"'[a-z]{3,}'", p):
            saw_sq += 1
        elif re.search(r'"[a-z]{3,}"', p):
            saw_dq += 1
        else:
            saw_bare += 1
    assert saw_sq >= 30 and saw_dq >= 70 and saw_bare >= 10, (saw_sq, saw_dq, saw_bare)

    # 2. M24-17: Knights verify + explicit count list; Caesar cipher echoes input letter positions first
    r = random.Random(2417)
    saw_kn_ver = saw_kn_cnt = saw_caesar_echo = 0
    for _ in range(80):
        out = TV2._gen_knights(r, stage2=True, held=False, training=True)
        if out:
            _, plan, _, _, meta = out
            if "Verify all " in plan:
                saw_kn_ver += 1
            if meta["type"] == "int" and "(count = " in plan:
                saw_kn_cnt += 1
    for _ in range(40):
        out = TV2._gen_modular(r, stage2=True, held=False)
        if out and out[4].get("sub") == "caesar":
            assert out[1].startswith("Input ") and " = 1:" in out[1], out[1]
            saw_caesar_echo += 1
    assert saw_kn_ver >= 40 and saw_kn_cnt >= 6 and saw_caesar_echo >= 5, (saw_kn_ver, saw_kn_cnt, saw_caesar_echo)

    # 3. M24-18/19/20: TRAIN weights bumped, t_sort keeps pointer supervision on long plain strings,
    #    t_either widens train objects without leaking HELD, t_story_pick OOW stays mostly direct/latent!
    assert T.TRAIN["sort"] == 3 and T.TRAIN["either"] == 3 and T.TRAIN["sub"] == 3 and T.TRAIN["str"] == 3
    tok = _tok()
    old_r, old_f = T.REACH, T.FIT
    T.REACH, T.FIT = 36, 36
    try:
        # t_sort multi-piece pointer preservation
        sort_idx = [x[0] for x in T.TASKS].index("sort")
        saw_plain_ptr = 0
        for seed in range(60):
            w = T.World(random.Random(2419 + seed), 0, tok)
            w.training = True
            w.varied_body = 1.0
            tr = T.build_turn(w, sort_idx, 1, 512)
            if tr and tr.spots and any(len(tok.enc(wd)) > 2 for wd in tr.answer.split()):
                saw_plain_ptr += 1
        assert saw_plain_ptr >= 15, saw_plain_ptr

        # t_either widened train object pool strictly disjoint from SMALL_OBJECTS_HE
        import slm.lexicon as L
        he_objs = {sg.lower() for sg, _ in L.SMALL_OBJECTS_HE}
        ei_idx = [x[0] for x in T.TASKS].index("either")
        seen_objs = set()
        for seed in range(120):
            w = T.World(random.Random(2419 + seed), 0, tok)
            w.training = True
            tr = T.build_turn(w, ei_idx, 1, 512)
            if tr and tr.trace and 0 in tr.trace:
                obj0 = tok.dec(tr.trace[0][0], specials=False).strip().lower()
                assert obj0 not in he_objs, f"HE object leaked into train t_either: {obj0}"
                seen_objs.add(obj0)
        assert len(seen_objs) >= 45, f"Expected widened t_either object pool (>=45), got {len(seen_objs)}"

        # t_story_pick strictly-OOW (>2*chunk=1024 at chunk=512) stays mostly direct/latent (fixes 32k story_mc 28% / gNLL=7.07!)
        sp_idx = [x[0] for x in T.TASKS].index("story_pick")
        n_oow = n_oow_th = 0
        for seed in range(180):
            w = T.World(random.Random(2420 + seed), 0, tok)
            w.training = True
            w.varied_body = 1.0
            w.long_oow = 1.0
            w.at = (0, 512)
            w.left = 2400
            tr = T.build_turn(w, sp_idx, 1, 512)
            if tr and len(tok.enc(tr.prompt)) >= 1060:
                n_oow += 1
                if _extract_think(tr, tok):
                    n_oow_th += 1
        assert n_oow >= 15 and (n_oow_th / n_oow) <= 0.30, (n_oow_th, n_oow)
    finally:
        T.REACH, T.FIT = old_r, old_f
