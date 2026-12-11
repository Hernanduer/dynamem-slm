"""Tests for raw UTF-8 Corpus support (`raw_utf8=True`) and self-contained mix17 path resolution."""
import json
from pathlib import Path

from slm.stories import Corpus
from slm.tok import Vocab


def test_corpus_raw_utf8_preserves_unicode_and_legacy_tidy_unchanged(tmp_path):
    raw_doc = '“Café” — naïve résumé: α + β ≤ π, 3×4 = 12… €50 & £20 → done.'
    txt = tmp_path / "sample.txt"
    txt.write_text(raw_doc + "\n<|endoftext|>\n", encoding="utf-8")

    # Legacy default normalizes curly quotes / dashes / ellipsis via TIDY
    legacy = Corpus(str(txt))
    assert legacy[0] == '"Café" - naïve résumé: α + β ≤ π, 3×4 = 12... €50 & £20 → done.'

    # Direct raw_utf8=True skips TIDY and keeps every UTF-8 char verbatim
    utf8 = Corpus(str(txt), raw_utf8=True)
    assert utf8[0] == raw_doc

    # JSON manifest with `"raw_utf8": true` propagates raw UTF-8 to parts
    man = tmp_path / "mix17-test.json"
    man.write_text(json.dumps({
        "raw_utf8": True,
        "parts": [{
            "name": "utf8 sample",
            "file": "sample.txt",
            "start": 0,
            "end": 1,
            "how": "page",
            "share": 100.0,
            "tok_per_text": 30.0,
        }],
    }), encoding="utf-8")
    cm = Corpus(str(man))
    assert cm.raw_utf8 is True
    assert cm[0] == raw_doc

    # Vocab encodes and decodes raw UTF-8 losslessly via raw byte tokens 0..255
    tok = Vocab(["done", "and", "the"])
    ids = tok.enc(cm[0])
    assert tok.dec(ids) == raw_doc


def test_corpus_raw_utf8_preserve_indent(tmp_path):
    raw_doc = "  “indented” — line 1\n    α → β\n"
    txt = tmp_path / "code.txt"
    txt.write_text(raw_doc + "<|endoftext|>\n", encoding="utf-8")
    c = Corpus(str(txt), preserve_indent=True, raw_utf8=True)
    assert c[0] == "  “indented” — line 1\n    α → β"
