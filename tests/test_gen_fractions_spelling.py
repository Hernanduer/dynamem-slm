"""Tests for procedural fractions and spelling dataset generators (`tools/gen_fractions.py`, `tools/gen_spelling.py`)."""
from __future__ import annotations

from fractions import Fraction
import random
import tempfile
from pathlib import Path

from tools import gen_fractions as GF
from tools import gen_spelling as GS
from tools.data_studio.catalog import DataStudio, iter_records, parse_record_turns


def test_fractions_all_subtasks_verified_and_disjoint():
    tr = GF.generate_dataset(400, seed=101, split="train", stage=2, multi_turn_rate=0.2)
    he = GF.generate_dataset(200, seed=202, split="held", stage=2, multi_turn_rate=0.2)
    assert set(GF.SUBTASKS) <= {r["subkind"] for r in tr}
    assert set(GF.SUBTASKS) <= {r["subkind"] for r in he}
    tr_keys = {r["key"] for r in tr}
    he_keys = {r["key"] for r in he}
    assert tr_keys.isdisjoint(he_keys), f"train/held leak: {tr_keys & he_keys}"
    for rec in tr + he:
        assert GF.verify_fraction_answer(rec["answer"], rec["answer"], rec["meta"])
        assert rec["marked"].endswith("<|endoftext|>\n")
        assert "<|reply|>" in rec["marked"]


def test_fractions_verifier_rejects_unreduced_and_wrong():
    assert GF.verify_fraction_answer("3/4", "3/4", {"type": "frac"})
    assert not GF.verify_fraction_answer("6/8", "3/4", {"type": "frac"})
    assert not GF.verify_fraction_answer("3/1", "3", {"type": "frac"})
    assert GF.verify_fraction_answer("3", "3", {"type": "frac"})
    assert GF.verify_fraction_answer("0.875", "0.875", {"type": "dec"})
    assert GF.verify_fraction_answer(".875", "0.875", {"type": "dec"})
    assert not GF.verify_fraction_answer("0.87", "0.875", {"type": "dec"})
    assert GF.verify_fraction_answer("2 3/4", "2 3/4", {"type": "mixed"})
    assert not GF.verify_fraction_answer("2 6/8", "2 3/4", {"type": "mixed"})
    assert GF.verify_fraction_answer("1/4, 1/2, 3/4", "1/4, 1/2, 3/4", {"type": "frac_list"})
    assert not GF.verify_fraction_answer("1/2, 1/4, 3/4", "1/4, 1/2, 3/4", {"type": "frac_list"})


def test_fractions_decimal_bridge_exact():
    for num, den, exp in [(1, 2, "0.5"), (7, 8, "0.875"), (3, 16, "0.1875"), (9, 4, "2.25")]:
        assert GF.fmt_decimal_exact(Fraction(num, den)) == exp


def test_spelling_all_subtasks_verified_and_disjoint_words():
    tr = GS.generate_dataset(400, seed=101, split="train", stage=2, multi_turn_rate=0.25)
    he = GS.generate_dataset(200, seed=202, split="held", stage=2, multi_turn_rate=0.25)
    assert set(GS.SUBTASKS) <= {r["subkind"] for r in tr}
    assert set(GS.SUBTASKS) <= {r["subkind"] for r in he}
    # Disjoint words across splits (including alpha_vowels pairs)
    def _words(recs):
        out = set()
        for r in recs:
            if r.get("word"):
                out.add(r["word"])
            for w in r["meta"].get("words", []):
                out.add(w)
        return out
    tr_w, he_w = _words(tr), _words(he)
    assert tr_w.isdisjoint(he_w), f"word leak between train and held: {tr_w & he_w}"
    for rec in tr + he:
        assert GS.verify_spelling_answer(rec["answer"], rec["answer"], rec["meta"])
        assert rec["marked"].endswith("<|endoftext|>\n")


def test_spelling_verifier_strict():
    assert GS.verify_spelling_answer("s-t-r-a-w-b-e-r-r-y", "s-t-r-a-w-b-e-r-r-y", {"type": "letters"})
    assert GS.verify_spelling_answer("s t r a w b e r r y", "s-t-r-a-w-b-e-r-r-y", {"type": "letters"})
    assert not GS.verify_spelling_answer("s-t-r-a-w-b-e-r-y", "s-t-r-a-w-b-e-r-r-y", {"type": "letters"})
    assert GS.verify_spelling_answer("3", "3", {"type": "int"})
    assert not GS.verify_spelling_answer("2", "3", {"type": "int"})
    assert GS.verify_spelling_answer("r", "r", {"type": "char"})
    assert not GS.verify_spelling_answer("rr", "r", {"type": "char"})


def test_marked_roundtrip_and_studio_lint_clean():
    studio = DataStudio(GF.ROOT)
    for mod in (GF, GS):
        recs = mod.generate_dataset(120, seed=77, split="train", stage=2, multi_turn_rate=0.2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.txt"
            p.write_text("".join(r["marked"] for r in recs), encoding="utf-8")
            parsed = list(iter_records(p))
            assert len(parsed) == len(recs)
            for (_, raw), orig in zip(parsed, recs):
                turns = parse_record_turns(raw, how="marked")
                assert len(turns) == len(orig["turns"])
                for pt, ot in zip(turns, orig["turns"]):
                    assert pt["prompt"] == ot["prompt"]
                    assert pt["think"] == ot["think"]
                    assert pt["answer"] == ot["answer"]
                    wt = "never" if not pt["think"] else "always"
                    res = studio.lint_cot(pt["prompt"], pt["think"], pt["answer"], want_think=wt)
                    assert res["status"] == "clean", (orig["subkind"], res, pt)


def test_determinism():
    a = GF.generate_dataset(30, seed=1234, split="train")
    b = GF.generate_dataset(30, seed=1234, split="train")
    assert [x["marked"] for x in a] == [x["marked"] for x in b]
    c = GS.generate_dataset(30, seed=1234, split="train")
    d = GS.generate_dataset(30, seed=1234, split="train")
    assert [x["marked"] for x in c] == [x["marked"] for x in d]
