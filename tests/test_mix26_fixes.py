"""Unit & Data-Studio lint tests for mix26 synthetic generator upgrades (M26-01..M26-06)."""
from __future__ import annotations

import json
from pathlib import Path
import random
import re

from tools import build_mix26, gen_fol_cot, gen_fractions, gen_spelling, gen_wiki_loads, gen_world_state
from tools.data_studio.catalog import DataStudio

ROOT = Path(__file__).resolve().parent.parent


def test_m26_01_wiki_loads_v3_deep_body_and_multiword():
    docs, st = gen_wiki_loads.generate_wiki_load_dataset(n_docs=240, seed=2601)
    assert len(docs) == 240
    assert st["wiki_articles"] >= 500, st["wiki_articles"]
    assert st["wiki_multi_fact"] >= 100, st["wiki_multi_fact"]
    saw_skip_lead = any("Skip the opening summary" in d or "(not just the lead)" in d for d in docs)
    saw_multiword = any("do NOT truncate to generic" in d for d in docs)
    assert saw_skip_lead and saw_multiword
    for d in docs:
        for sl in gen_wiki_loads.HELD_BENCH_SLUGS:
            assert f"<|load|>{sl}<|" not in d


def test_m26_02_world_state_cot_v1_all_5_families_and_lint():
    studio = DataStudio(ROOT)
    docs, st = gen_world_state.generate_world_state_dataset(n_docs=250, seed=2602, bench_dir=None)
    assert len(docs) == 250
    for k in ("w1_latest_loc", "w2_object_carry", "w3_before_room", "w4_spatial_rel", "w5_transfer_role"):
        assert st["counts"].get(k, 0) >= 35, st["counts"]
    for d in docs[:100]:
        u, rest = d.split("\n<|reply|>\n", 1)
        body = rest.split("\n<|endoftext|>", 1)[0]
        if "<|think|>" in body:
            th = body.split("<|think|>", 1)[1].split("<|/think|>", 1)[0]
            ans = body.split("<|/think|>", 1)[1]
            res = studio.lint_cot(u, th, ans, want_think="always")
        else:
            res = studio.lint_cot(u, "", body, want_think="never")
        assert res["status"] == "clean", (res, d[:180])


def test_m26_03_reasoning_variety_v4_generators_and_lint():
    studio = DataStudio(ROOT)
    r = random.Random(2603)
    for fn in (
        build_mix26._gen_possessive_kinship_story,
        build_mix26._gen_multiparagraph_mc,
        build_mix26._gen_boxes_doc,
        build_mix26._gen_stepgame_compact,
    ):
        for _ in range(30):
            pr, th, ans = fn(r)
            assert pr and th and ans
            res = studio.lint_cot(pr, th, ans, want_think="always")
            assert res["status"] == "clean", (fn.__name__, res, th[:160])

    # Verify Boxes multi-item formatting ("contains the A and the B and the C")
    saw_3item = False
    for _ in range(120):
        _, _, ans = build_mix26._gen_boxes_doc(r)
        if ans.count(" and the ") >= 2 and ans.startswith("contains the "):
            saw_3item = True
            break
    assert saw_3item


def test_m26_04_fol_v4_15_families_and_balanced_labels():
    assert len(gen_fol_cot.FAMILIES) == 15
    docs, st = gen_fol_cot.generate_fol_dataset(n_docs=450, seed=2604, bench_dir=None, direct_rate=0.20)
    assert st["labels"] == {"True": 150, "False": 150, "Uncertain": 150}
    for fam in ("verb_animal_pw", "converse_inverse_traps", "long_folio_chain"):
        assert st["families"].get(fam, 0) >= 15, st["families"]


def test_m26_05_m26_06_fractions_v5_and_spelling_v6_lint():
    studio = DataStudio(ROOT)
    frecs = gen_fractions.generate_dataset(240, seed=2605, split="train", stage=2)
    saw_rem_proof = saw_bracket = 0
    for rec in frecs:
        for t in rec["turns"]:
            wt = "never" if not t["think"] else "always"
            res = studio.lint_cot(t["prompt"], t["think"], t["answer"], want_think=wt)
            assert res["status"] == "clean", (rec["subkind"], res, t)
            if "does not divide " in t["think"] and "+" in t["think"]:
                saw_rem_proof += 1
            if rec["subkind"] == "mixed" and ("<= " in t["think"] or "without going over" in t["think"]):
                saw_bracket += 1
    assert saw_rem_proof >= 4 and saw_bracket >= 5, (saw_rem_proof, saw_bracket)

    srecs = gen_spelling.generate_dataset(500, seed=2606, split="train", stage=2, cover_all_train=False)
    saw_tc = sum(1 for rec in srecs for t in rec["turns"] if t["think"].startswith('Lowercase "'))
    assert saw_tc >= 18, saw_tc
