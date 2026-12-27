"""Regression & variety unit tests for mix25 synthetic generator upgrades (M25-01..M25-12)."""
from __future__ import annotations

import json
from pathlib import Path
import random
import re

import torch

import slm.tasks as T
import slm.tasks_v2 as TV2
import train
from slm.sheet_loads import _RETRY_SUFFIXES as SL_RETRY_SFX, _find_supp_sent, _no_load_turn, _postload_think
from slm.stories import Corpus, Turn
from slm.tok import LOAD, THINK, END, Vocab
from tools import build_mix25, gen_fol_cot, gen_fractions, gen_spelling, gen_wiki_loads
from tools.data_studio.catalog import DataStudio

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


def test_m25_01_wiki_loads_v2_variety_multifact_and_two_ent():
    assert len(gen_wiki_loads._EVERYDAY_CONCISE_QAS) >= 85
    for sfx in ("_river", "_planet", "_mission", "_desert", "_tower", "_2025"):
        assert sfx in gen_wiki_loads._RETRY_SUFFIXES
    docs, st = gen_wiki_loads.generate_wiki_load_dataset(n_docs=260, seed=2501)
    assert len(docs) == 260
    assert st["counts"].get("fam_f_two_ent", 0) >= 20, st["counts"]
    assert st["counts"].get("fam_a_multifact", 0) >= 10, st["counts"]
    # Verify diverse post-load CoT openings (not a single rigid template!)
    post_openings = set()
    saw_possessive_strip = False
    saw_two_ent = False
    for d in docs:
        for sl in gen_wiki_loads.HELD_BENCH_SLUGS:
            assert f"<|load|>{sl}<|" not in d
        if "strip possessive 's" in d:
            saw_possessive_strip = True
        if "the specific subject asked about is " in d:
            saw_two_ent = True
        ths = re.findall(r"<\|think\|>(.*?)<\|/think\|>", d)
        if len(ths) >= 2:
            post_openings.add(" ".join(ths[-1].split()[:3]))
    assert len(post_openings) >= 6, f"Expected >=6 diverse post-load CoT styles, got {post_openings}"
    assert saw_possessive_strip and saw_two_ent


def test_m25_02_fol_v3_12_families_prose_compound_and_owa_derived_set():
    assert len(gen_fol_cot.VERBS) >= 50
    assert len(gen_fol_cot.STEMS) >= 12
    assert len(gen_fol_cot.FAMILIES) >= 12
    docs, st = gen_fol_cot.generate_fol_dataset(n_docs=360, seed=2502, bench_dir=None, direct_rate=0.22)
    assert st["labels"] == {"True": 120, "False": 120, "Uncertain": 120}
    assert st["families"].get("prose_compound", 0) >= 15, st["families"]
    assert st["families"].get("owa_derived_set", 0) >= 15, st["families"]
    saw_derived_set = any("Derived set for " in d for d in docs)
    saw_compound = any(("Unless someone is " in d or " only if " in d or " neither " in d) for d in docs)
    assert saw_derived_set and saw_compound


def test_m25_03_m25_04_fractions_v4_and_spelling_v5_fixes_and_lint():
    assert len(gen_fractions._VESSEL_DOMAINS) >= 12
    assert len(gen_fractions._QTY_ITEMS) >= 24
    assert len(gen_fractions._FOOD_ITEMS) >= 16
    assert len(gen_fractions._PEOPLE) >= 30

    studio = DataStudio(ROOT)
    frecs = gen_fractions.generate_dataset(320, seed=2503, split="train", stage=2)
    saw_cmp_sub = saw_coprime_test = saw_mixed_th = 0
    for rec in frecs:
        for t in rec["turns"]:
            wt = "never" if not t["think"] else "always"
            res = studio.lint_cot(t["prompt"], t["think"], t["answer"], want_think=wt)
            assert res["status"] == "clean", (rec["subkind"], res, t)
            if rec["subkind"] == "compare" and " > 0, so " in t["think"]:
                saw_cmp_sub += 1
            if rec["subkind"] in ("simplify", "arith_mul_div") and "Test primes (" in t["think"] and "keep " in t["think"]:
                saw_coprime_test += 1
            if rec["subkind"] == "mixed":
                assert t["think"], f"mixed must always emit <think>: {t}"
                saw_mixed_th += 1
    assert saw_cmp_sub >= 10 and saw_coprime_test >= 8 and saw_mixed_th >= 15, (saw_cmp_sub, saw_coprime_test, saw_mixed_th)

    srecs = gen_spelling.generate_dataset(320, seed=2504, split="train", stage=2)
    saw_title_case = 0
    spell_openings = set()
    for rec in srecs:
        assert not gen_spelling.is_held_word(rec["word"])
        for t in rec["turns"]:
            wt = "never" if not t["think"] else "always"
            res = studio.lint_cot(t["prompt"], t["think"], t["answer"], want_think=wt)
            assert res["status"] == "clean", (rec["subkind"], res, t)
            if t["think"].startswith('Lowercase "'):
                saw_title_case += 1
            if rec["subkind"] == "spell_out" and t["think"]:
                spell_openings.add(" ".join(t["think"].split()[:2]))
    assert saw_title_case >= 8, saw_title_case
    assert len(spell_openings) >= 5, spell_openings


def test_m25_05_kinship_graph_and_paraphrase_mc_variety():
    r = random.Random(2505)
    seen_rels = set()
    seen_openings = set()
    for _ in range(400):
        got = build_mix25._gen_kinship_story(r)
        assert got is not None
        pr, th, ans = got
        assert "All facts are in the story; no load needed." not in th
        assert ans in build_mix25._REL_GENDER
        seen_rels.add(ans)
        seen_openings.add(" ".join(th.split()[:3]))
    assert len(seen_rels) >= 14, f"Expected >=14 distinct kinship relations, got {seen_rels}"
    assert any(inlaw in seen_rels for inlaw in ("father-in-law", "mother-in-law", "brother-in-law", "sister-in-law", "son-in-law", "daughter-in-law"))
    assert len(seen_openings) >= 8, seen_openings

    # Paraphrase-aware 4-choice MC
    saw_text_mc = saw_let_mc = 0
    for _ in range(120):
        pr, th, ans = build_mix25._gen_paraphrase_mc_doc(r)
        assert "paraphrases" in th.lower()
        if ans in ("A", "B", "C", "D"):
            saw_let_mc += 1
        else:
            saw_text_mc += 1
            # Gold option must be a paraphrase, never verbatim substring of the story body
            story_part = pr.split("\n\nQuestion:")[0].lower()
            assert ans.lower() not in story_part
    assert saw_text_mc >= 35 and saw_let_mc >= 35, (saw_text_mc, saw_let_mc)


def test_m25_06_sheet_loads_quote_extract_and_diversified_noload():
    r = random.Random(2506)
    for sfx in ("river", "planet", "mission", "desert", "tower", "2025"):
        assert sfx in SL_RETRY_SFX
    sheet = "Marie Curie was a physicist. She was born in Warsaw in 1867. She won two Nobel Prizes."
    supp = _find_supp_sent(sheet, "1867", "What year was she born?")
    assert "1867" in supp
    styles = set()
    for _ in range(40):
        th = _postload_think(r, "test_slug", "the answer", has_lead=False, supp_sent=supp, ans="1867")
        assert supp in th and "1867" in th
        styles.add(" ".join(th.split()[:3]))
    assert len(styles) >= 5, styles

    tok = _tok()
    nl_openings = set()
    for seed in range(1, 140):
        t = _no_load_turn(random.Random(seed), tok, 1, Turn)
        assert LOAD not in t.toks
        ths = _extract_think(t, tok)
        if ths and ("?" in t.prompt) and ("no load" in ths[0].lower() or "story" in ths[0].lower() or "prompt" in ths[0].lower() or "context" in ths[0].lower() or "passage" in ths[0].lower()):
            nl_openings.add(ths[0].split(".")[0])
    assert len(nl_openings) >= 4, f"Expected diversified _no_load_turn story openings, got {nl_openings}"


def test_m25_07_to_12_online_tasks_v2_and_oow_remix_protection():
    tok = _tok()
    old_r, old_f = T.REACH, T.FIT
    T.REACH, T.FIT = 36, 36
    try:
        # M25-07: t_rules_branch explicit derived-set membership checks
        rb_idx = [x[0] for x in T.TASKS].index("rules_branch")
        saw_der_unk = saw_der_hit = 0
        for seed in range(220):
            w = T.World(random.Random(2507 + seed), 0, tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1400
            tr = T.build_turn(w, rb_idx, 1, 512)
            ths = _extract_think(tr, tok)
            if ths:
                if "Derived set for " in ths[0] or "not in the " in ths[0]:
                    saw_der_unk += 1
                if "Derived '" in ths[0]:
                    saw_der_hit += 1
        assert saw_der_unk >= 12 and saw_der_hit >= 12, (saw_der_unk, saw_der_hit)

        # M25-08: t_world_track long dense stories + Mode B cross-box filtering
        wt_idx = [x[0] for x in T.TASKS].index("world_track")
        saw_long_a = saw_box_only = 0
        for seed in range(360):
            w = T.World(random.Random(2508 + seed), 0, tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1600
            tr = T.build_turn(w, wt_idx, 1, 512)
            if tr.prompt.count(".") >= 17 and "where is " in tr.prompt.lower():
                saw_long_a += 1
            ths = _extract_think(tr, tok)
            if ths and ("(ignore other " in ths[0] or "(skip other " in ths[0]):
                saw_box_only += 1
        assert saw_long_a >= 3 and saw_box_only >= 6, (saw_long_a, saw_box_only)

        # M25-10: Semantic MC helper preserves exact _mc_check_options contract
        s_sem = T._mc_check_options_semantic(["Alpha", "Beta", "Gamma"], "Beta")
        assert "paraphrases count" in s_sem and "'Beta' matches the passage meaning best" in s_sem
        s_orig = T._mc_check_options(["Alpha", "Beta"], "Beta")
        assert s_orig == "Checking options: 'Alpha' does not match; 'Beta' matches."
    finally:
        T.REACH, T.FIT = old_r, old_f

    # M25-11: tasks_v2 BFS queue exhaustion & Knights per-speaker verify
    r = random.Random(2511)
    saw_bfs_q = 0
    for _ in range(80):
        _, plan, ans, _, _ = TV2._gen_bfs(r, stage2=True, held=False, training=True)
        if ans == "-1":
            assert "Queue exhausted: visited {" in plan and ", no path to " in plan, plan
            saw_bfs_q += 1
    assert saw_bfs_q >= 8, saw_bfs_q

    saw_kn_ver = 0
    for _ in range(40):
        out = TV2._gen_knights(r, stage2=True, held=False, training=True)
        if out and "Verify all " in out[1] and ("(K=T)" in out[1] or "(V=F)" in out[1]):
            assert "Only one assignment satisfies all statements:" in out[1]
            saw_kn_ver += 1
    assert saw_kn_ver >= 20, saw_kn_ver

    # M25-12: TRAIN restores OOW passage/who/color/where (sum==196) AND ADAPT_EXCLUDE pins them + div at 1.0x!
    assert T.TRAIN["passage"] == 4 and T.TRAIN["who"] == 3 and T.TRAIN["color"] == 2 and T.TRAIN["where"] == 2
    assert sum(T.TRAIN.values()) == 196
    for nm in ("div", "passage", "who", "color", "where"):
        assert nm in train.ADAPT_EXCLUDE
    names = [t[0] for t in T.TASKS]
    score = {}
    for nm in ("passage", "who", "color", "where", "div", "igsm", "add"):
        tid = T.KINDS.index(nm)
        score[tid, 0] = 0 if nm == "div" else (100 if nm in ("passage", "who", "color", "where", "add") else 40)
        score[tid, 1] = 100
    base_w = torch.tensor([float(T.TRAIN.get(n, 1)) for n in names], dtype=torch.float64)
    _, times = train.remix(score, hi=4.0, base_weights=base_w)
    for nm in ("div", "passage", "who", "color", "where"):
        assert abs(float(times[names.index(nm)]) - 1.0) < 1e-6, (nm, float(times[names.index(nm)]))


def test_m25_13_mix25_manifests_when_built():
    mix_dir = ROOT / "data/mix"
    for name in ("mix25-train.json", "mix25-anneal.json", "mix25-longctx-anneal.json"):
        mp = mix_dir / name
        if not mp.exists():
            continue
        spec = json.loads(mp.read_text(encoding="utf-8"))
        assert round(sum(float(p["share"]) for p in spec["parts"]), 4) == 100.0
        files = {Path(p["file"]).name for p in spec["parts"]}
        for expected in (
            "fractions_cot_v4-train.txt",
            "spelling_cot_v5-train.txt",
            "fol_syllogism_cot_v3-train.txt",
            "reasoning_variety_v3-train.txt",
            "wiki_fact_loads_v2-train.txt",
            "olmicro_stem_heavy_crawl_m24clean-train.txt",
        ):
            assert expected in files, (name, expected)
        for p in spec["parts"]:
            fp = (mix_dir / p["file"]).resolve()
            assert fp.exists(), (name, fp)
            if fp.name not in ("user_exemplars-train.txt", "star_winners_clean-train.txt"):
                tm = max(float(p.get("tokens_M", 0.01)), 0.01)
                rep = (2162.0 * float(p["share"]) / 100.0) / tm
                assert rep <= 15.2, f"{name}: {p['file']} rep={rep:.1f}x > 15x"
        c = Corpus(str(mp))
        assert len(c) > 100000
