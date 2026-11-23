"""Tests for Tier 4 synthetic reasoning tasks: rules_branch, world_track, grid_steps, rel_compose.

Checks:
  1. Generation, pointer span validity, SLOTS=2 thought fit, ROOM <= 120, pack/unpack round-trip
     across BYTES, 4k WORDS, and (when present) 16384-endings vocabs, and train/held/short splits.
  2. REACH=24 scaling for grid_steps and rel_compose without breaking ROOM or attention windows.
  3. Answer diversity (all modes, directions, kinship terms, yes/no/unsaid/empty covered).
  4. Strict D105 contamination check: 0% 8-gram overlap with ALL data/bench/*/items.jsonl test sets.
  5. Zero OOV ASCII letter bytes on 16384-endings.txt (excluding intentional single-letter nodes A..Z).
"""
import json
import random
from collections import Counter
from pathlib import Path

import slm.tasks as T
from slm.tok import BYTES, Vocab

ROOT = Path(__file__).resolve().parent.parent
WORDS_4K = Vocab((ROOT / "slm/words.txt").read_text().split())
WORDS_16K_PATH = Path("/home/lucas/agents/slm/runs/diag/words/16384-endings.txt")
BENCH_DIR = Path("/home/lucas/agents/slm/data/bench")
TIER4 = ("rules_branch", "world_track", "grid_steps", "rel_compose", "story_pick")


def _check_turn(t, tok, max_steps=T.STEPS, max_prompt=T.ROOM):
    assert t is not None
    assert t.prompt and t.answer
    if len(tok):
        assert len(tok.enc(t.prompt)) <= max_prompt, (T.task_name(t.tid), len(tok.enc(t.prompt)), max_prompt, t.prompt)
        assert len(t.toks) <= max_prompt + 40, (T.task_name(t.tid), len(t.toks), t.prompt, t.answer)
        assert t.trace, (T.task_name(t.tid), "missing trace", t.prompt)
        assert t.spots, (T.task_name(t.tid), "missing spots", t.prompt)
    for at, chain in t.trace.items():
        assert 1 <= len(chain) <= max_steps, (T.task_name(t.tid), len(chain), max_steps)
        for item in chain:
            assert 1 <= len(item) <= T.SLOTS, (T.task_name(t.tid), item)
        if at in t.spots:
            spots = t.spots[at]
            assert len(spots) == len(chain)
            for i, j in spots:
                if (i, j) not in (T.NOWHERE, T.QUIET):
                    assert 1 <= i <= j < t.start - 1, (T.task_name(t.tid), (i, j), t.start, t.prompt)


def test_tier4_generation_splits_and_vocabs():
    names = [t[0] for t in T.TASKS]
    vocabs = [("bytes", BYTES), ("4k", WORDS_4K)]
    if WORDS_16K_PATH.exists():
        vocabs.append(("16k", Vocab(WORDS_16K_PATH.read_text().split())))
    for vname, tok in vocabs:
        for split in ("train", "held", "short"):
            if vname == "bytes" and split != "train":
                continue
            T.SPLIT = split
            try:
                w = T.World(random.Random(f"t4-{vname}-{split}"), 0, tok)
                for name in TIER4:
                    idx = names.index(name)
                    for _ in range(40):
                        t = T.build_turn(w, idx, 1, 128)
                        _check_turn(t, tok)
            finally:
                T.SPLIT = "train"


def test_tier4_coverage_and_pack_roundtrip():
    names = [t[0] for t in T.TASKS]
    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    w = T.World(random.Random(7), 0, tok)

    # 1. rules_branch: balanced yes / no / it does not say
    ans_rb = Counter()
    for _ in range(300):
        t = T.build_turn(w, names.index("rules_branch"), 1, 128)
        _check_turn(t, tok)
        ans_rb[t.answer] += 1
    assert set(ans_rb) == {"yes", "no", "it does not say"}, ans_rb
    assert all(v >= 45 for v in ans_rb.values()), ans_rb

    # 2. world_track: Mode A (rooms, yes/no, maybe, unsaid) & Mode B (colored & numbered containers, none, nothing)
    ans_wt = Counter()
    for _ in range(600):
        t = T.build_turn(w, names.index("world_track"), 1, 128)
        _check_turn(t, tok)
        if t.answer.startswith("in the "):
            ans_wt["room"] += 1
        elif t.answer in ("yes", "no", "maybe", "it does not say", "nothing", "none"):
            ans_wt[t.answer] += 1
        elif any(c in t.answer for c in set(T.T4_CONTAINERS) | set(T.T4_NUM_CONTAINERS)):
            ans_wt["container"] += 1
        else:
            ans_wt["items"] += 1
    for k in ("room", "yes", "no", "maybe", "it does not say", "nothing", "container", "items"):
        assert ans_wt[k] >= 10, (k, ans_wt)

    # 3. grid_steps: covers all 8 relative + 8 cardinal + overlap/same spot + yes/no
    ans_gs = Counter()
    for _ in range(900):
        t = T.build_turn(w, names.index("grid_steps"), 1, 128)
        _check_turn(t, tok)
        ans_gs[t.answer] += 1
    zero_lbl = "overlap" if len(tok) > 5000 else "same spot"
    expected_dirs = ((set(T.T4_DIRS_REL.values()) | set(T.T4_DIRS_CARD.values())) - {"same spot"}) | {zero_lbl, "yes", "no"}
    assert expected_dirs <= set(ans_gs), expected_dirs - set(ans_gs)

    # 4. rel_compose: covers all 20 standard kinship terms
    ans_rc = Counter()
    for _ in range(900):
        t = T.build_turn(w, names.index("rel_compose"), 1, 128)
        _check_turn(t, tok)
        ans_rc[t.answer] += 1
    assert set(T.T4_KIN_GENDER) <= set(ans_rc), set(T.T4_KIN_GENDER) - set(ans_rc)

    # 5. story_pick: covers who/where/what/color/why (including multi-word & `Because ...` answers)
    ans_sp = Counter()
    for _ in range(300):
        t = T.build_turn(w, names.index("story_pick"), 1, 128)
        _check_turn(t, tok)
        if t.answer.startswith("Because "):
            ans_sp["why"] += 1
        elif t.answer in T.COLORS:
            ans_sp["color"] += 1
        elif t.answer in T.T4_ST_PLACES:
            ans_sp["where"] += 1
        elif t.answer.startswith("a ") or t.answer in T.T4_ST_ITEMS:
            ans_sp["what"] += 1
        else:
            ans_sp["who"] += 1
    for k in ("who", "where", "what", "color", "why"):
        assert ans_sp[k] >= 25, (k, ans_sp)

    # 6. Conversation + 2-chunk window pointer guarantee (`base <= i <= j < t` for ALL pointers in training convs!)
    cum = T.boosted({**{n: 0 for n in names}, "rules_branch": 1, "world_track": 1, "grid_steps": 1, "rel_compose": 1, "story_pick": 1})
    saw_long = False
    for s_i in range(30):
        conv = T.conversation(random.Random(1000 + s_i), 1024, 128, tok, cum, narrow=0.15, near=0.5)
        pos = 1
        for t in conv.turns:
            if len(tok.enc(t.prompt)) > T.ROOM:
                saw_long = True
            for at, sps in t.spots.items():
                pred_pos = pos + t.start + at - 1
                base = max((pred_pos // 128) - 1, 0) * 128
                for i, j in sps:
                    if i >= 0:
                        assert base <= pos + i <= pos + j <= pred_pos, (T.task_name(t.tid), base, pos + i, pos + j, pred_pos)
            pos += len(t.toks)
    assert saw_long, "expected 2-chunk >120 tok training prompts"
    packed = T.pack(conv, 1024)
    import torch
    th, pt = T.unpack(torch.from_numpy(packed)[None])
    assert (th >= 0).any() and (pt >= 0).any()


def test_tier4_reach_scaling():
    names = [t[0] for t in T.TASKS]
    w = T.World(random.Random(19), 0, WORDS_4K)
    T.REACH = 24
    try:
        for name in ("grid_steps", "rel_compose"):
            turns = [T.build_turn(w, names.index(name), 1, 128) for _ in range(200)]
            for t in turns:
                _check_turn(t, WORDS_4K, max_steps=24)
            deep = max(len(t.trace[0]) for t in turns)
            assert deep > T.STEPS, (name, deep)
    finally:
        T.REACH = T.STEPS


def test_tier4_16k_zero_oov_and_d105_zero_bench_overlap():
    if not WORDS_16K_PATH.exists():
        return
    tok = Vocab(WORDS_16K_PATH.read_text().split())
    names = [t[0] for t in T.TASKS]
    w = T.World(random.Random(2026), 0, tok)

    # Load ALL 8-grams across ALL 6 data/bench/* test sets (D105 strictly test-only)
    bench_ngrams = set()
    if BENCH_DIR.exists():
        for bdir in sorted(BENCH_DIR.iterdir()):
            ip = bdir / "items.jsonl"
            if not ip.exists():
                continue
            with open(ip) as f:
                for line in f:
                    ws = json.loads(line).get("prompt", "").lower().split()
                    for j in range(max(0, len(ws) - 7)):
                        bench_ngrams.add(" ".join(ws[j:j + 8]))

    for name in TIER4:
        idx = names.index(name)
        oov_lower = 0
        hits = 0
        for _ in range(500):
            t = T.build_turn(w, idx, 1, 128)
            txt = t.prompt + " " + t.answer
            if name == "rel_compose":
                # Strip intentional synthetic byte-spelled OOV names (T4_OOV_NAMES) before checking unintended OOV bytes
                for onm in T.T4_OOV_NAMES:
                    txt = txt.replace(onm.capitalize(), "Anna").replace(onm, "anna")
            ids = tok.enc(txt)
            # Zero unintended lowercase ASCII letter bytes (97..122); uppercase A..Z only allowed as single-letter nodes in grid_steps
            oov_lower += sum(1 for x in ids if 97 <= x <= 122)
            if name != "grid_steps":
                oov_lower += sum(1 for x in ids if 65 <= x <= 90)
            if bench_ngrams:
                ws = t.prompt.lower().split()
                if any(" ".join(ws[j:j + 8]) in bench_ngrams for j in range(max(0, len(ws) - 7))):
                    hits += 1
        assert oov_lower == 0, (name, oov_lower)
        assert hits == 0, (name, hits)
