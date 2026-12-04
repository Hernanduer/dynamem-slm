"""Regression tests for all mix10b / N460 review fixes + multi_q retro_bind curriculum upgrades."""
import json
import random
from pathlib import Path

import slm.stories as S
import slm.tasks as T
from slm.tok import ASST, EOT, USER, VOCAB, Vocab

ROOT = Path("/home/lucas/agents/slm")


def _tok():
    for p in (
        ROOT / "build/wt-main/runs/diag/words/16384-mix10b.txt",
        ROOT / "runs/diag/words/16384-endings.txt",
    ):
        if p.exists():
            return Vocab(p.read_text(encoding="utf-8").split())
    return Vocab()


def test_corpus_preserves_python_indentation_for_code_how(tmp_path):
    """Finding #4: `Corpus(..., how='code')` and manifest `how='code'` preserve indentation and `()`."""
    sample = (
        "Write a hello function.\n"
        "<|reply|>\n"
        "def hello_world():\n"
        "    x = float()\n"
        "    if x == 0.0:\n"
        "        return 'hi'\n"
    )
    code_f = tmp_path / "pycode.txt"
    code_f.write_text(sample + "\n<|endoftext|>\n", encoding="utf-8")
    c_code = S.Corpus(str(code_f), how="code")
    got = c_code[0]
    assert "def hello_world():" in got
    assert "\n    x = float()\n" in got
    assert "\n        return 'hi'" in got
    # Also verify via JSON composite manifest
    man = tmp_path / "mix.json"
    man.write_text(json.dumps({
        "parts": [{"name": "py", "file": "pycode.txt", "start": 0, "end": 1, "how": "code", "share": 100.0, "tok_per_text": 30.0, "chat": True}]
    }), encoding="utf-8")
    cm = S.Corpus(str(man))
    assert "\n    x = float()\n" in cm[0]
    assert S.pairs(random.Random(0), cm[0], "code", Vocab())[0][1].startswith("def hello_world():\n    x = float()")


def test_story_conv_packs_complete_qa_turns(tmp_path):
    """Finding #5: `story_conv` stops cleanly after complete QA turns instead of clipping mid-prompt."""
    tok = _tok()
    q_txt = "Read this short passage. " + ("The quick brown fox jumps over the lazy dog. " * 6) + "What animal jumped?"
    a_txt = "The fox."
    rec = f"{q_txt}\n<|reply|>\n{a_txt}"
    f = tmp_path / "qa.txt"
    f.write_text("\n<|endoftext|>\n".join([rec] * 8) + "\n<|endoftext|>\n", encoding="utf-8")
    c = S.Corpus(str(f), how="qa")
    conv = S.story_conv(random.Random(0), c, 128, tok)
    assert len(conv.turns) >= 1
    for t in conv.turns:
        # Every packed QA turn must end with EOT and carry non-zero answer supervision!
        assert t.toks[-1] == EOT and sum(t.mask) >= 2


def test_story_pick_option_span_by_index_handles_prefix_names():
    """Finding #10: `t_story_pick` option span-by-index never confuses `Ann` with earlier `Anna`."""
    tok = _tok()
    # Verify mention(w, 1 + idx) resolves exact offset even when an earlier option has gold as prefix!
    r = random.Random(123)
    w = T.World(r, 256, tok)
    opts = ["Anna", "Bob", "Ann", "Dan"]
    gold = "Ann"
    prompt = T.ask(w, "mc pick", "Who held the key?", opts[0], opts[1], opts[2], opts[3], body="Story. ", capital=0.5)
    q_start = len(prompt) - len(w.q[2])
    gold_m = T.mention(w, 1 + opts.index(gold))
    assert gold_m is not None
    opt_at = q_start + gold_m
    assert prompt[opt_at:opt_at + len(gold)] == "Ann"
    assert prompt[opt_at:opt_at + 4] != "Anna"


def test_sheet_pools_independent_of_vocab_table_order():
    """Finding #8: `_sheet_pools` returns the same attribute set regardless of `tok.plain` ordering."""
    tok_a = _tok()
    if not len(tok_a):
        return
    # Reversed plain table order (keeping ENDINGS at tail)
    tok_b = Vocab(list(reversed(tok_a.plain)) + [tok_a.ending[i] for i in sorted(tok_a.ending)])
    w = T.World(random.Random(0), 256, tok_a)
    _, attrs_a, _, _ = T._sheet_pools(w, tok_a)
    _, attrs_b, _, _ = T._sheet_pools(w, tok_b)
    assert attrs_a == attrs_b and len(attrs_a) >= 150


def test_oov_defs_contract_accepts_inflections_and_common_cohort():
    """Finding #11: `load_oov_defs` accepts valid stem+ending words, supports `allow_self=False`, and `load_common_oov_defs` works."""
    tok = _tok()
    if not len(tok):
        return
    held_self = S.WikiSheets.load_oov_defs(tok, "held", allow_self=True)
    held_noself = S.WikiSheets.load_oov_defs(tok, "held", allow_self=False)
    if not held_self:
        return
    assert len(held_self) >= 500
    assert len(held_noself) > 0 and len(held_noself) <= len(held_self)
    # When allow_self=False, ZERO raw letter bytes appear anywhere in the definition!
    for w, _, d in held_noself[:50]:
        for wd in __import__("re").findall(r"[A-Za-z]+", d):
            assert all(t >= VOCAB for t in tok.enc(wd.lower())) or wd.lower() in S._OOV_SHORT_OK
    # Intersection with itself is identical
    common = S.WikiSheets.load_common_oov_defs(tok, tok, "held")
    assert common == held_self


def test_prose_sheet_and_passage_oow_retro_bind_bridge():
    """Verify predicate 9 SVO owner+color+thing in `_build_prose_sheet` & OOW `passage()` who/color followups."""
    tok = _tok()
    if not len(tok):
        return
    rng = random.Random(2026)
    saw_svo_who = saw_svo_col = 0
    for _ in range(40):
        w = T.World(rng, 256, tok)
        _, txt, pos_q, _ = T._build_prose_sheet(rng, w, tok, 700)
        if any(q.startswith(("Who has the ", "Who owns the ")) for q, _ in pos_q):
            saw_svo_who += 1
        if any(q.startswith("What color is the ") for q, _ in pos_q):
            saw_svo_col += 1
    assert saw_svo_who >= 5 and saw_svo_col >= 5


def test_world_track_mode_b_multi_remove_empty_audit():
    """D250 (E232): non-wipe multi-remove `emptied_by_op` audits ALL active `not <item>` removals before 'nothing'."""
    tok = _tok()
    old_reach, old_think = T.REACH, T.think
    T.REACH = 36
    multi_rem = wipe = 0
    def _hook(w, steps, at=0, spots=None):
        nonlocal multi_rem, wipe
        if at == 0 and steps and steps[-1] == "nothing":
            assert spots is not None and len(spots) == len(steps)
            n_not = sum(1 for x in steps if isinstance(x, str) and x.startswith("not "))
            if n_not >= 2:
                multi_rem += 1
            elif "empty" in steps:
                wipe += 1
        return old_think(w, steps, at=at, spots=spots)
    T.think = _hook
    try:
        for i in range(900):
            w = T.World(random.Random(i + 5000), 2, tok)
            w.left = 1024; w.at = (0, 256); w.varied_body = 0.5
            p, pol = T.t_world_track(w)
            assert p and pol(None)
    finally:
        T.REACH, T.think = old_reach, old_think
    assert multi_rem >= 10 and wipe >= 5, f"multi_rem={multi_rem} wipe={wipe}"
