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
import re
from collections import Counter
from pathlib import Path

import slm.tasks as T
from slm.tok import BYTES, THINK, Vocab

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
        # D290: plain-English <think> plans may run up to max_plan_toks=500 before the answer.
        max_extra = 540 if THINK in t.toks else 40
        assert len(t.toks) <= max_prompt + max_extra, (T.task_name(t.tid), len(t.toks), t.prompt, t.answer)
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

    # 5. story_pick: covers who/where/what/color/why/sent (including full-sentence & `Because ...` answers)
    ans_sp = Counter()
    for _ in range(360):
        t = T.build_turn(w, names.index("story_pick"), 1, 128)
        _check_turn(t, tok)
        if t.answer.startswith("Because "):
            ans_sp["why"] += 1
        elif t.answer.startswith(("Carried ", "Share ")):
            ans_sp["sent"] += 1
        elif t.answer in T.COLORS:
            ans_sp["color"] += 1
        elif t.answer in T.T4_ST_PLACES:
            ans_sp["where"] += 1
        elif t.answer.startswith("a ") or t.answer in T.T4_ST_ITEMS:
            ans_sp["what"] += 1
        else:
            ans_sp["who"] += 1
    for k in ("who", "where", "what", "color", "why", "sent"):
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


def test_tier4_v8_multichunk_story_pick_and_oov_clean():
    """Verify Priority 2 multi-chunk (>256 tok) dM overlay story_pick in Stage-2 training conversations:
    valid pointer windows (OOW evidence uses NOWHERE, option match stays in-window), zero OOV bytes on 16k vocab,
    and zero 8-gram overlap with data/bench/*."""
    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    names = [t[0] for t in T.TASKS]
    cum_sp = T.boosted({**{n: 0 for n in names}, "story_pick": 1})
    bench_ngrams = set()
    if BENCH_DIR.exists():
        for bdir in sorted(BENCH_DIR.iterdir()):
            ip = bdir / "items.jsonl"
            if ip.exists():
                for line in ip.read_text().splitlines():
                    ws = json.loads(line).get("prompt", "").lower().split()
                    for j in range(max(0, len(ws) - 7)):
                        bench_ngrams.add(" ".join(ws[j:j + 8]))
    T.REACH = 24
    saw_dm_oow = 0
    saw_dm_inwin = 0
    saw_synth = 0
    try:
        for s_i in range(70):
            conv = T.conversation(random.Random(5000 + s_i), 1024, 128, tok, cum_sp, narrow=0.15, near=0.5)
            pos = 1
            for t in conv.turns:
                plen = len(tok.enc(t.prompt))
                if 0 in t.trace and 0 in t.spots:
                    if len(t.trace[0]) >= 3:
                        saw_synth += 1
                    if plen > 256:
                        if t.spots[0][0] == T.NOWHERE:
                            saw_dm_oow += 1
                        else:
                            saw_dm_inwin += 1
                        assert t.spots[0][-1][0] >= 0, "final option match spot must stay inside the 2-chunk window"
                for at, sps in t.spots.items():
                    pred_pos = pos + t.start + at - 1
                    base = max((pred_pos // 128) - 1, 0) * 128
                    for i, j in sps:
                        if i >= 0:
                            assert base <= pos + i <= pos + j <= pred_pos, (base, pos + i, pos + j, pred_pos)
                if WORDS_16K_PATH.exists():
                    ids = tok.enc(t.prompt + " " + t.answer)
                    assert not any(65 <= x <= 90 or 97 <= x <= 122 for x in ids), t.prompt
                if bench_ngrams:
                    ws = t.prompt.lower().split()
                    assert not any(" ".join(ws[j:j + 8]) in bench_ngrams for j in range(max(0, len(ws) - 7)))
                pos += len(t.toks)
    finally:
        T.REACH = T.STEPS
    assert saw_dm_oow >= 10, f"expected >=10 multi-chunk >256 tok OOW dM story_pick turns, got {saw_dm_oow}"
    assert saw_dm_inwin >= 2, f"expected >=2 multi-chunk >256 tok in-window story_pick turns, got {saw_dm_inwin}"
    assert saw_synth >= 5, f"expected >=5 multi-hop 3-step synthesis story_pick turns, got {saw_synth}"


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
                    txt = re.sub(rf"\b{re.escape(onm.capitalize())}\b", "Anna", txt)
                    txt = re.sub(rf"\b{re.escape(onm)}\b", "anna", txt)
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


def test_prose_comparatives_and_followups_training_only():
    """Verify prose comparatives in t_order/t_bigger and multi-turn follow-ups in conversation()
    stay strictly training-only (zero shift on eval) and emit valid pointer spans & answers."""
    import random
    import slm.tasks as T
    from slm.tok import Vocab

    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    names = [t[0] for t in T.TASKS]

    # Eval (prose_cmp=0) must remain purely symbolic ">"
    w_eval = T.World(random.Random(11), 0, tok)
    w_eval.training = False
    for name in ("order", "bigger"):
        idx = names.index(name)
        for _ in range(30):
            t = T.build_turn(w_eval, idx, 1, 128)
            assert " > " in t.prompt

    # Training (prose_cmp=T.PROSE_CMP) generates prose comparatives with valid in-bounds pointer spans
    w_tr = T.World(random.Random(22), 0, tok)
    w_tr.training = True
    w_tr.prose_cmp = T.PROSE_CMP
    for name in ("order", "bigger"):
        idx = names.index(name)
        prose_seen = 0
        for _ in range(80):
            t = T.build_turn(w_tr, idx, 1, 128)
            if " > " not in t.prompt:
                prose_seen += 1
                assert " than " in t.prompt
                assert t.trace and 0 in t.trace
                if 0 in t.spots:
                    for lo, hi in t.spots[0]:
                        if lo >= 0:
                            assert 0 <= lo <= hi < t.start
        assert prose_seen >= 10, f"{name}: expected prose variants in training, got {prose_seen}"

    # Multi-turn follow-ups appear when follow=T.FOLLOW_RATE and never when follow=0 (eval / legacy streams)
    eval_fu = 0
    for s in range(20):
        c = T.conversation(random.Random(s), 1024, 128, tok)
        eval_fu += sum(1 for t in c.turns if t.prompt in T._SURE_QS or t.prompt in T._WHY_QS)
    assert eval_fu == 0

    tr_fu = 0
    for s in range(30):
        c = T.conversation(random.Random(s), 1024, 128, tok, narrow=T.NARROW, near=T.NEAR,
                           follow=T.FOLLOW_RATE, prose_cmp=T.PROSE_CMP)
        for k, t in enumerate(c.turns):
            if t.prompt in T._SURE_QS or t.prompt in T._WHY_QS:
                tr_fu += 1
                assert k > 0 and c.turns[k - 1].answer in t.answer
                if t.prompt in T._WHY_QS and "first " in t.answer and ", so the answer" in t.answer:
                    steps_part = t.answer.split("first ", 1)[1].split(", so the answer")[0]
                    assert not any(ch.isdigit() for ch in steps_part), t.answer
    assert tr_fu >= 3


def test_v5_r3_benchmark_targeted_skills():
    """Verify v5-r3 synthetic skill upgrades:
      1. rules_branch: 2-pass direct d0 halt even with distractor facts on p, plus d1 1-hop modes.
      2. world_track Mode B: uniform container fill across indices, 'contains' verb, declarative ops, balanced non-empty list.
      3. grid_steps: dead-end distractors attached directly to chain nodes, plus o'clock / 45-degree / parallel phrasings.
      4. rel_compose: 2nd-order kinship input edges ('grandson', 'uncle', 'grandfather', ...) composing cleanly.
      5. _t_bigger_prose: 3-entity prose chains & 1-pass bottom-entity 'no'."""
    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    names = [t[0] for t in T.TASKS]
    w = T.World(random.Random(303), 0, tok)

    # 1. rules_branch: direct 2-pass chains (len==2) & 1-hop 3-4 pass chains
    rb_lens = Counter(len(T.build_turn(w, names.index("rules_branch"), 1, 128).trace[0]) for _ in range(300))
    assert rb_lens[2] >= 25, f"expected >=25 2-pass direct d0 chains, got {rb_lens}"
    assert rb_lens[3] + rb_lens[4] >= 40, f"expected >=40 d1/short chains, got {rb_lens}"

    # 2. world_track Mode B: 'contains', declarative ops, and non-empty multi-item list answers >= 55% of list turns
    wt_contains = wt_decl = wt_nonempty_list = wt_empty_list = 0
    for _ in range(400):
        t = T.build_turn(w, names.index("world_track"), 1, 128)
        _check_turn(t, tok)
        if "contains" in t.prompt or "contain" in t.prompt:
            wt_contains += 1
        if any(v in t.prompt for v in (" puts ", " moves ", " removes ", " takes ", " empties ", " clears ")):
            wt_decl += 1
        if t.answer == "nothing":
            wt_empty_list += 1
        elif t.answer.startswith("the ") and not t.answer.startswith("in the "):
            wt_nonempty_list += 1
    assert wt_contains >= 40, wt_contains
    assert wt_decl >= 40, wt_decl
    assert wt_nonempty_list > wt_empty_list * 1.5, (wt_nonempty_list, wt_empty_list)

    # 3. grid_steps: o'clock & 45-degree / parallel phrasings + 1-hop share
    gs_clock = gs_45 = gs_1hop = 0
    for _ in range(400):
        t = T.build_turn(w, names.index("grid_steps"), 1, 128)
        _check_turn(t, tok)
        if "o'clock" in t.prompt:
            gs_clock += 1
        if "45 degree" in t.prompt or "stay level" in t.prompt or "off to the" in t.prompt:
            gs_45 += 1
        if len(t.trace[0]) in (4, 5):
            gs_1hop += 1
    assert gs_clock >= 10, gs_clock
    assert gs_45 >= 15, gs_45
    assert gs_1hop >= 80, gs_1hop

    # 4. rel_compose: 2nd-order kinship terms appearing as INPUT story edges
    rc_ext = 0
    ext_words = ("grandson", "granddaughter", "grandfather", "grandmother", "uncle", "aunt", "nephew", "niece")
    for _ in range(400):
        t = T.build_turn(w, names.index("rel_compose"), 1, 128)
        _check_turn(t, tok)
        if any(ew in t.prompt.lower() for ew in ext_words):
            rc_ext += 1
    assert rc_ext >= 40, rc_ext

    # 5. _t_bigger_prose: 1-pass bottom-entity 'no' prose chains
    w.training = True
    w.prose_cmp = 1.0
    one_pass_no = 0
    for _ in range(200):
        t = T.build_turn(w, names.index("bigger"), 1, 128)
        if " > " not in t.prompt and t.answer == "no" and len(t.trace[0]) == 1:
            one_pass_no += 1
    assert one_pass_no >= 10, one_pass_no


def test_composite_json_corpus(tmp_path):
    """Verify zero-copy JSON composite Corpus indexing, given(), pick(), and pickle roundtrip."""
    import json
    import pickle
    import random
    from slm.stories import Corpus, given, pick

    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("story zero\n<|endoftext|>\nstory one\n<|endoftext|>\nstory two\n<|endoftext|>\n", encoding="utf-8")
    f2.write_text("Hi\n<|reply|>\nHello there.\n<|endoftext|>\nHow are you?\n<|reply|>\nGood.\n<|endoftext|>\n", encoding="utf-8")
    spec = {
        "parts": [
            {"name": "a", "file": "a.txt", "start": 0, "end": 2, "how": "story", "share": 50.0, "tok_per_text": 10.0},
            {"name": "b", "file": "b.txt", "start": 0, "end": 2, "how": "qa", "share": 50.0, "tok_per_text": 10.0},
        ]
    }
    jf = tmp_path / "mix.json"
    jf.write_text(json.dumps(spec), encoding="utf-8")

    c = Corpus(str(jf))
    assert len(c) == 4
    assert c[0] == "story zero" and c[1] == "story one"
    assert "Hello there." in c[2] and "Good." in c[3]
    assert given(c, 0) == "story" and given(c, 2) == "qa"

    # Pickle roundtrip (used by DataLoader worker processes)
    c2 = pickle.loads(pickle.dumps(c))
    assert c2[1] == "story one" and c2[3] == c[3]
    rng = random.Random(0)
    drawn = {pick(rng, c2) for _ in range(50)}
    assert drawn == {0, 1, 2, 3}


def test_tier4_v6_polarity_arrival_and_rule_variety():
    """Verify v6 synthetic reasoning fixes:
      1. rules_branch monotonic polarity invariant: answer=='yes' <-> final spot points into Q (not NOWHERE);
         answer in ('no', 'it does not say') <-> final spot == NOWHERE (fixes negated-question double-negation confusion).
      2. rules_branch covers bare plural universal rules ('Cold things are ...') and 3-premise conjunctive rules.
      3. grid_steps & rel_compose final hop points explicitly at target entity in the question (arrival halt signal).
    """
    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    names = [t[0] for t in T.TASKS]
    w = T.World(random.Random(2027), 0, tok)

    # 1 & 2. rules_branch monotonic polarity + bare plural / 3-premise variety
    saw_bare_plural = 0
    saw_and3 = 0
    saw_neg_q_no = 0
    saw_neg_q_yes = 0
    for _ in range(600):
        t = T.build_turn(w, names.index("rules_branch"), 1, 128)
        _check_turn(t, tok)
        last_spot = t.spots[0][-1]
        if t.answer == "yes":
            assert last_spot != T.NOWHERE and last_spot != T.QUIET, (t.prompt, t.answer, t.spots[0])
        else:
            assert last_spot == T.NOWHERE, (t.prompt, t.answer, t.spots[0])
        if re.search(r"(?:^|\. )[A-Z][a-z]+(?:, [a-z]+){0,2} (?:things|people) are ", t.prompt):
            saw_bare_plural += 1
        if re.search(r"[a-z]+, [a-z]+, [a-z]+ (?:things|people) are ", t.prompt) or re.search(r"[a-z]+, [a-z]+ and [a-z]+", t.prompt):
            saw_and3 += 1
        q_part = t.prompt[t.prompt.rfind(". ") + 2:] if ". " in t.prompt else t.prompt
        if "not " in q_part.lower():
            if t.answer == "no":
                saw_neg_q_no += 1
            elif t.answer == "yes":
                saw_neg_q_yes += 1
    assert saw_bare_plural >= 30, saw_bare_plural
    assert saw_and3 >= 20, saw_and3
    assert saw_neg_q_no >= 25 and saw_neg_q_yes >= 25, (saw_neg_q_no, saw_neg_q_yes)

    # 2b. world_track Mode B: 1-to-1 aligned removal elimination chains (`not X -> survivor`, zero stale `empty` on non-empty!)
    saw_mut_chain = 0
    for _ in range(300):
        t = T.build_turn(w, names.index("world_track"), 1, 128)
        _check_turn(t, tok)
        if t.answer.startswith("the ") and 0 in t.trace:
            tr0 = [tok.dec(list(x), specials=False).strip() for x in t.trace[0]]
            assert "empty" not in tr0, (t.prompt, t.answer, tr0)
            if len(tr0) >= 2 and any(s.startswith("not ") for s in tr0):
                sp_last = t.spots[0][-1]
                assert sp_last[0] >= 0
                pointed_last = tok.dec(t.toks[sp_last[0]:sp_last[1] + 1], specials=False).strip().lower()
                assert tr0[-1].lower() in pointed_last, (tr0, pointed_last, t.prompt)
                saw_mut_chain += 1
    assert saw_mut_chain >= 20, saw_mut_chain

    # 3. grid_steps & rel_compose arrival pointer on final hop points strictly into the question
    for name in ("grid_steps", "rel_compose"):
        idx = names.index(name)
        for _ in range(250):
            t = T.build_turn(w, idx, 1, 128)
            _check_turn(t, tok)
            sps = t.spots[0]
            # Last hop spot is sps[-2] on grid_steps (preceded by body sp_v at sps[-3] with matching coord,
            # followed by dir_thought) and sps[-1] on rel_compose (unified plain & -in-law!)
            arr = sps[-2] if name == "grid_steps" else sps[-1]
            assert arr != T.QUIET and arr != T.NOWHERE, (name, t.prompt, t.answer, sps)
            q_char = t.prompt.rfind(". ") + 2
            q_tok_start = len(tok.enc(t.prompt[:q_char]))
            assert arr[0] >= q_tok_start, (name, arr, q_tok_start, t.prompt)
            if name == "grid_steps":
                body_v = sps[-3]
                assert body_v[0] >= 0 and body_v[1] < q_tok_start, (body_v, q_tok_start, t.prompt)
                assert t.trace[0][-3] == t.trace[0][-2], (t.trace[0], t.prompt)
            else:
                body_v = sps[-2]
                assert body_v[0] >= 0 and body_v[1] < q_tok_start, (body_v, q_tok_start, t.prompt)


def test_v12_round3_varied_body_diversity():
    """Verify Round-3 training-only core statement diversity (`varied_body`):
    1. `varied_body=0.0` (eval / fixed_convs) stays 100% canonical.
    2. Across 100+ varied_body=1.0 turns of every diversified core task:
       - genuine statement variety observed,
       - 100% valid in-bounds pointer spans (and non-None pointers on every pointed task),
       - zero unintended OOV ASCII bytes on 16384-endings.txt,
       - 0% 8-gram overlap with ALL D105 outside benchmarks (`data/bench/*`).
    3. Canonical parsers (`gives`, `with`, `var_if`) stay intact with `varied_body=1.0`."""
    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    names = [t[0] for t in T.TASKS]

    # 1. varied_body=0.0 stays strictly canonical
    w0 = T.World(random.Random(1201), 2, tok)
    for name, must_have in (("chain", "if "), ("chain_and", "if "), ("deref", "="), ("every", "Every "), ("either", " is with ")):
        idx = names.index(name)
        for _ in range(15):
            t = T.build_turn(w0, idx, 1, 128)
            assert t is not None and must_have in t.prompt, (name, t.prompt)

    # 2. varied_body=1.0 across all diversified core tasks + canonical callers (`gives`, `with`, `var_if`)
    w = T.World(random.Random(1202), 3, tok)
    w.training = True
    w.varied_body = 1.0
    w.prose_cmp = T.PROSE_CMP

    check_tasks = (
        "chain", "chain_multi", "chain_and", "chain_not", "gives", "with",
        "deref", "deref_alike", "deref_multi", "var_if",
        "passage", "who", "color", "where", "every", "either",
        "remember", "recall", "lookup", "word_math", "story_pick",
    )
    prompts_for_d105 = []
    seen_non_canon = Counter()
    pointed_tasks = {"chain_multi", "chain_and", "chain_not", "gives", "with", "deref_multi", "every", "either", "story_pick"}
    no_byte_tasks = {"chain", "chain_and", "chain_not", "passage", "who", "color", "where", "every", "either", "word_math", "story_pick"}

    for name in check_tasks:
        idx = names.index(name)
        n_ok = 0
        for _ in range(120):
            if name in ("recall", "lookup") and not w.facts:
                T.build_turn(w, names.index("remember"), 1, 128)
            t = T.build_turn(w, idx, 1, 128)
            if t is None:
                continue
            n_ok += 1
            prompts_for_d105.append(t.prompt)
            # Check valid pointer spans on EVERY pointed pass
            for at, sps in t.spots.items():
                assert len(sps) == len(t.trace[at]), (name, t.prompt, sps)
                for i, j in sps:
                    if (i, j) not in (T.NOWHERE, T.QUIET):
                        max_tok = len(t.toks) - 1 if name == "word_math" else t.start - 1
                        assert 1 <= i <= j < max_tok, (name, (i, j), max_tok, t.prompt)
            if name in pointed_tasks and t.trace:
                assert t.spots, (name, "lost pointers!", t.prompt)
            # Track non-canonical phrasing hits
            p = t.prompt
            if name in ("chain", "chain_multi", "chain_and", "chain_not") and any(k in p for k in (" when ", "whenever ", " means ", " gives ", " implies ", " leads to ", " mean ", " give ", " imply ", " holds.", " is known.", " is a fact.")):
                seen_non_canon[name] += 1
            elif name in ("deref", "deref_alike", "deref_multi") and any(k in p for k in (" equals ", " set ", "let ", " holds ", " matches ", " is ")):
                seen_non_canon[name] += 1
            elif name in ("passage", "who", "color", "where") and any(k in p for k in (" owns ", " holds ", " keeps ", " carries ", " sits ", " rests ", " waits ", " hides ", " loves ", " enjoys ", " prefers ", " looks ", " painted ", " handed ", " passed ", " lent ", " traded ")):
                seen_non_canon[name] += 1
            elif name == "every" and any(k in p for k in ("Each ", "Any ", "counts as ", "kind of ", "Not a single ", "Nothing that is ", "known as ")):
                seen_non_canon[name] += 1
            elif name == "either" and any(k in p for k in ("belongs to ", "held by ", "was given to ", "could be with ", "does not belong to ", "cannot be with ")):
                seen_non_canon[name] += 1
            elif name in ("remember", "recall", "lookup") and any(k in p for k in ("'s ", "for ", " of ", "mark down ", "write this down:")):
                seen_non_canon[name] += 1
            elif name == "word_math" and any(k in p for k in ("collected ", "saved ", "picked ", "earned ", "borrowed ", "shared ", "dropped ", "sold ", "removed ")):
                seen_non_canon[name] += 1
            elif name == "story_pick" and any(k in p for k in ("strolled ", "hurried ", "reached ", "halted ", "lingered ", "gathered ", "grabbed ")):
                seen_non_canon[name] += 1
            # Zero unintended ASCII letter OOV bytes on 16k vocab
            if WORDS_16K_PATH.exists() and name in no_byte_tasks:
                ids = tok.enc(p)
                bad = [chr(b) for b in ids if 97 <= b <= 122]
                assert not bad, (name, bad, p)
        assert n_ok >= 30, (name, n_ok)

    for must_vary in ("chain", "chain_multi", "chain_and", "chain_not", "deref", "passage", "every", "either", "remember", "recall", "word_math", "story_pick"):
        assert seen_non_canon[must_vary] >= 15, (must_vary, seen_non_canon)

    # 3. Strict D105 contamination check: 0 8-gram overlaps across all 6 outside benchmarks
    if BENCH_DIR.exists():
        bench_8 = set()
        for f in BENCH_DIR.glob("*/items.jsonl"):
            for line in f.read_text().splitlines():
                d = json.loads(line)
                ctx = d.get("context", "")
                if isinstance(ctx, list):
                    ctx = " ".join(map(str, ctx))
                ws = re.findall(r"[a-z0-9]+", (str(d.get("prompt", "")) + " " + str(ctx)).lower())
                for k in range(len(ws) - 7):
                    bench_8.add(tuple(ws[k:k + 8]))
        hits = 0
        for p in prompts_for_d105:
            ws = re.findall(r"[a-z0-9]+", p.lower())
            if any(tuple(ws[k:k + 8]) in bench_8 for k in range(len(ws) - 7)):
                hits += 1
        assert hits == 0, f"D105 8-gram overlap: {hits} / {len(prompts_for_d105)}"


def test_v13_long_oow_expansion():
    """Verify v13 long-prompt & strictly-OOW expansion across all expanded families:
      - Generates both cross-512w (257-512) and strictly-OOW (>512, start < base) turns at chunk=256.
      - Universal 2-chunk pointer safety: EVERY non-NOWHERE/non-QUIET pointer stays inside [base, pred_pos]
        at both chunk=128 and chunk=256 across all tasks and follow-ups.
      - Zero unintended OOV bytes on 16384-endings.txt and 0 D105 8-gram overlap across all 6 outside benchmarks.
      - Training-only: long_oow=0.0 produces zero >512 turns (eval/default untouched).
      - Vectorized --oow-weight turn-start detection matches exact loop calculation."""
    import torch
    import torch.nn.functional as F

    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    cum = T.boosted(T.TRAIN)
    bench_8 = set()
    if BENCH_DIR.exists():
        for f in BENCH_DIR.glob("*/items.jsonl"):
            for line in f.read_text().splitlines():
                d = json.loads(line)
                ctx = d.get("context", "")
                if isinstance(ctx, list):
                    ctx = " ".join(map(str, ctx))
                ws = re.findall(r"[a-z0-9]+", (str(d.get("prompt", "")) + " " + str(ctx)).lower())
                for k in range(len(ws) - 7):
                    bench_8.add(tuple(ws[k:k + 8]))

    T.REACH = 24
    T.FIT = 24
    saw_257_512 = Counter()
    saw_gt_512 = Counter()
    saw_oow_start = Counter()
    tot_toks = 0
    long_toks = 0
    d105_hits = 0
    checked_prompts = 0
    try:
        for chunk in (256, 128):
            lens = (1024, 2048, 4096) if chunk == 256 else (1024,)
            for L in lens:
                for si in range(12 if chunk == 256 else 4):
                    conv = T.conversation(
                        random.Random(f"v13-oow-{chunk}-{L}-{si}"), L, chunk, tok, cum,
                        narrow=T.NARROW, near=T.NEAR, follow=T.FOLLOW_RATE,
                        prose_cmp=T.PROSE_CMP, varied_body=T.VARIED_BODY, long_oow=T.LONG_OOW,
                    )
                    pos = 1
                    for t in conv.turns:
                        name = T.task_name(t.tid)
                        plen = len(tok.enc(t.prompt))
                        pred0 = pos + t.start - 1
                        base0 = max((pred0 // chunk) - 1, 0) * chunk
                        if chunk == 256:
                            tot_toks += len(t.toks)
                            if plen > 256:
                                long_toks += len(t.toks)
                            if 257 <= plen <= 512:
                                saw_257_512[name] += 1
                            elif plen > 512:
                                saw_gt_512[name] += 1
                            if pos + 1 < base0:
                                saw_oow_start[name] += 1
                        # Strict universal pointer window invariant on EVERY pass of EVERY turn!
                        for at, sps in t.spots.items():
                            pred_pos = pos + t.start + at - 1
                            base = max((pred_pos // chunk) - 1, 0) * chunk
                            assert len(sps) == len(t.trace[at]), (name, at, sps, t.trace[at])
                            for i, j in sps:
                                if (i, j) not in (T.NOWHERE, T.QUIET):
                                    assert base <= pos + i <= pos + j <= pred_pos, (
                                        name, chunk, base, pos + i, pos + j, pred_pos
                                    )
                        if chunk == 256 and plen > 256:
                            checked_prompts += 1
                            if WORDS_16K_PATH.exists() and (name in ("passage", "who", "color", "where", "world_track", "rules_branch", "every") or (name == "story_pick" and not t.real_corpus)):
                                ids = tok.enc(t.prompt + " " + t.answer)
                                bad = [chr(b) for b in ids if 97 <= b <= 122]
                                assert not bad, (name, bad, t.prompt[:200])
                            if bench_8:
                                ws = re.findall(r"[a-z0-9]+", t.prompt.lower())
                                if any(tuple(ws[k:k + 8]) in bench_8 for k in range(len(ws) - 7)):
                                    d105_hits += 1
                        pos += len(t.toks)
                    # Pack round-trip check
                    packed = T.pack(conv, L)
                    assert packed.shape[1] == L
                    # Verify vectorized oow_long + oow_fu calculation matches exact semantics
                    turn_id = torch.from_numpy(packed[3:4]).long()
                    tid_t = torch.from_numpy(packed[2:3]).long()
                    pos_idx = torch.arange(L)[None, :]
                    new_t = F.pad(turn_id[:, 1:] != turn_id[:, :-1], (1, 0), value=True)
                    my_start = torch.where(new_t, pos_idx, 0).cummax(1).values
                    pred_base = (((pos_idx - 1).clamp(min=0) // chunk) - 1).clamp(min=0) * chunk
                    oow_vec = (turn_id > 0) & ((my_start + 1) < pred_base)
                    last_oow_pos = torch.where(oow_vec, pos_idx, -10000).cummax(1).values
                    last_oow_tid = tid_t.gather(1, last_oow_pos.clamp(min=0))
                    oow_fu = (turn_id > 0) & (pos_idx - last_oow_pos <= 180) & (tid_t == last_oow_tid) & (my_start >= last_oow_pos)
                    cur_p = 1
                    for t in conv.turns:
                        for k_t in range(len(t.toks)):
                            p_abs = cur_p + k_t
                            exp = (cur_p + 1) < max(((p_abs - 1) // chunk) - 1, 0) * chunk
                            assert bool(oow_vec[0, p_abs].item()) == exp, (cur_p, p_abs, chunk)
                        cur_p += len(t.toks)
                    assert (oow_vec | oow_fu).sum() >= oow_vec.sum()
    finally:
        T.REACH = T.STEPS
        T.FIT = None

    assert d105_hits == 0, f"D105 8-gram overlap on v13 long OOW prompts: {d105_hits}/{checked_prompts}"
    assert sum(saw_gt_512.values()) >= 8, f"expected >=8 strictly >512 tok turns at chunk=256, got {dict(saw_gt_512)}"
    assert sum(saw_oow_start.values()) >= 12, f"expected >=12 turns with start<base at chunk=256, got {dict(saw_oow_start)}"
    assert sum(saw_257_512.values()) >= 8, f"expected >=8 cross-512w turns at chunk=256, got {dict(saw_257_512)}"
    # Multiple distinct task families must participate in long OOW prompts (not just story_pick!)
    oow_fams = {k for k, v in (saw_gt_512 + saw_oow_start).items() if v > 0}
    assert len(oow_fams) >= 4, f"expected >=4 task families in OOW turns, got {oow_fams}"
    # Long-turn token share must stay lean (true population ~29%; 0.43 allows finite-sample variance over 12 seeds)
    assert 0.08 <= long_toks / max(tot_toks, 1) <= 0.43, (long_toks, tot_toks)


def test_v13b_no_story_oow_distortion_and_no_accidental_oow_wipes():
    """Regression tests for the two v13 bugs fixed in v13b:
      1. `train.oow_loss_weights` MUST leave STORY batches (`tid == story_tid`) 100% untouched
         (hard == 1.0 and ctx_w == ctx_weight even on 1024-token stories).
      2. `allow_oow=False` tasks (`grid_steps`, `rel_compose`, `deref*`, `chain*`, `every`) MUST NEVER
         accidentally scroll their prompt start outside the 2-chunk window (`pos + 1 >= base`) regardless
         of `pos % chunk`."""
    import torch
    import train as TR

    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    story_tid = T.KINDS.index("story")

    # 1. Story batch invariance under oow_weight=3.5 and oow_ctx_norm=True
    L = 1024
    conv_s = torch.zeros((2, 4, L), dtype=torch.long)
    conv_s[:, 0, :] = 10  # non-PAD tokens
    conv_s[:, 1, 200:] = 1  # mask==1 after a 200-tok prompt (>128)
    conv_s[:, 2, :] = story_tid
    conv_s[:, 3, 1:800] = 1   # long >512 story turn
    conv_s[:, 3, 800:] = 2    # second turn within 180 tok of turn 1
    hard0 = torch.ones((2, L), dtype=torch.float32)
    hard1, ctx1 = TR.oow_loss_weights(conv_s, hard0, 0.1, 256, 3.5, True, story_tid)
    assert torch.equal(hard1, hard0), "oow_weight distorted a STORY batch!"
    assert ctx1 == 0.1 if isinstance(ctx1, float) else bool((ctx1 == 0.1).all()), "oow_ctx_norm distorted a STORY batch!"

    # Also verify mixed/task batch DOES trigger oow_weight & oow_ctx_norm on true OOW task turns
    conv_t = conv_s.clone()
    conv_t[:, 2, :] = T.KINDS.index("passage")
    hard_t, ctx_t = TR.oow_loss_weights(conv_t, hard0, 0.1, 256, 3.5, True, story_tid)
    assert float(hard_t[:, 600:].max()) == 3.5, "oow_weight failed to boost true OOW task turn"
    assert float(hard_t[:, 820].max()) == 3.5, "oow_weight failed to boost OOW follow-up turn"
    assert float(ctx_t[:, 50].min()) < 0.05, "oow_ctx_norm failed to normalize long task prompt"

    # 2. Zero accidental OOW starts on allow_oow=False tasks across 60 Stage-2 conversations
    no_oow_tasks = {"grid_steps", "rel_compose", "deref", "deref_multi", "deref_alike",
                    "chain", "chain_multi", "chain_and", "chain_not", "every"}
    cum = T.boosted({**{t[0]: 1 for t in T.TASKS}, "grid_steps": 10, "rel_compose": 10, "deref_multi": 6, "chain_multi": 6})
    T.REACH = 24
    T.FIT = 24
    checked_no_oow = 0
    try:
        for L_c in (1024, 2048):
            for si in range(30):
                conv = T.conversation(
                    random.Random(f"v13b-inwin-{L_c}-{si}"), L_c, 256, tok, cum,
                    narrow=T.NARROW, near=T.NEAR, follow=T.FOLLOW_RATE,
                    prose_cmp=T.PROSE_CMP, varied_body=T.VARIED_BODY, long_oow=1.0,
                )
                pos = 1
                for t in conv.turns:
                    name = T.task_name(t.tid)
                    if name in no_oow_tasks:
                        checked_no_oow += 1
                        # D290: plain-English <think> blocks (stay_in_win=False) are allowed to roll older
                        # prefix tokens into dM; check that the prompt itself never accidentally starts OOW.
                        end_off = t.toks.index(THINK) if THINK in t.toks else (len(t.toks) - 2)
                        pred_end = pos + end_off
                        base = max((pred_end // 256) - 1, 0) * 256
                        assert pos + 1 >= base, (
                            f"Accidental OOW on allow_oow=False task {name}: pos={pos}, len={len(t.toks)}, base={base}"
                        )
                    pos += len(t.toks)
    finally:
        T.REACH = T.STEPS
        T.FIT = None
    assert checked_no_oow >= 100, checked_no_oow


def test_v16_t2_boxes_deep_hops_and_anticycle():
    """Verify v16-t2 synthetic upgrades (D221):
      - world_track Mode B: dense 6-12 op streams, high notX->survivor ratio (kills notX->nothing attractor),
        and empty-then-filled coverage.
      - grid_steps: deep 8-10 hop Stage-2 chains (within REACH=24) + split-anchor diagonals, vertical pairs,
        pronoun back-reference, and center-first/between-hour clock phrasings.
      - rel_compose: deep 8-10 hop Stage-2 chains + colloquial aliases (dad/mom/grandpa/grandma) + all-hop token-1 supervision.
      - rules_branch: non-cyclic rule walk even when theories contain explicit 2-cycles."""
    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    names = [t[0] for t in T.TASKS]
    T.REACH = 24
    T.FIT = 24
    try:
        w = T.World(random.Random(20261128), 0, tok)
        w.at = (10, 256)
        w.left = 900
        w.training = True
        w.long_oow = 1.0

        # 1. grid_steps: deep hops (8..10) + new spatial forms + valid spans
        gs_deep = 0
        gs_forms = Counter()
        for _ in range(550):
            t = T.build_turn(w, names.index("grid_steps"), 1, 256)
            _check_turn(t, tok, max_steps=24, max_prompt=480)
            if 0 in t.trace:
                h = (len(t.trace[0]) - 2) // 2
                if h >= 8:
                    gs_deep += 1
            if "clock center" in t.prompt:
                gs_forms["clock_center"] += 1
            if "between" in t.prompt:
                gs_forms["clock_between"] += 1
            if "column" in t.prompt or "vertically" in t.prompt:
                gs_forms["vert_pair"] += 1
            if " of it." in t.prompt or " it." in t.prompt:
                gs_forms["pronoun_it"] += 1
            if "and off to the" in t.prompt or "toward the" in t.prompt:
                gs_forms["split_diag"] += 1
        assert gs_deep >= 15, gs_deep
        for k in ("clock_center", "clock_between", "vert_pair", "pronoun_it", "split_diag"):
            assert gs_forms[k] >= 5, (k, gs_forms)

        # 2. rel_compose: deep hops (8..10) + colloquial + all-hop token-1 supervision
        rc_deep = rc_colloq = rc_tok1_deep = 0
        for _ in range(650):
            t = T.build_turn(w, names.index("rel_compose"), 1, 256)
            _check_turn(t, tok, max_steps=24, max_prompt=480)
            if 0 in t.trace:
                h = (len(t.trace[0]) - 1) // 2
                if h >= 8:
                    rc_deep += 1
                if h >= 4 and 1 in t.trace:
                    rc_tok1_deep += 1
            if any(k in t.prompt.lower() for k in (" dad", " mom", " grandpa", " grandma")):
                rc_colloq += 1
        assert rc_deep >= 20 and rc_colloq >= 15 and rc_tok1_deep >= 5, (rc_deep, rc_colloq, rc_tok1_deep)

        # 3. world_track Mode B: notX->survivor strictly dominates notX->nothing + dense ops >= 8 sents
        w_wt = T.World(random.Random(20261128 + 3), 0, tok)
        w_wt.at = (10, 256)
        w_wt.left = 900
        w_wt.training = True
        w_wt.long_oow = 1.0
        not_surv = not_empty = dense_ops = 0
        for _ in range(850):
            t = T.build_turn(w_wt, names.index("world_track"), 1, 256)
            _check_turn(t, tok, max_steps=24, max_prompt=1024)
            tr = [tok.dec(x).strip() for x in t.trace.get(0, [])]
            has_not = any(s.startswith("not ") for s in tr)
            if t.answer == "nothing" and has_not:
                not_empty += 1
            elif t.answer.startswith("the "):
                if has_not:
                    not_surv += 1
                if t.prompt.count(".") >= 8:
                    dense_ops += 1
        assert not_surv >= 25 and not_surv >= not_empty and dense_ops >= 30, (not_surv, not_empty, dense_ops)

        # 4. rules_branch: multi-dead-end backtracking chains (>6 steps) with zero repeated steps in any single branch
        rb_long = 0
        for _ in range(600):
            t = T.build_turn(w, names.index("rules_branch"), 1, 256)
            _check_turn(t, tok, max_steps=24, max_prompt=1024)
            if len(t.trace.get(0, [])) >= 7:
                rb_long += 1
        assert rb_long >= 25, rb_long
    finally:
        T.REACH = T.STEPS
        T.FIT = None


def test_chat_mem_oov_d105_and_mix_chat():
    """Verify `chat_mem` (conversational personal memory, informal equality chains, casual math, mini-notes):
    1. Pure ASCII, zero multi-letter OOV on 16384-endings.txt, and 0% 8-gram overlap with ALL data/bench/*.
    2. Valid SLOTS=2 thoughts & 2-chunk window pointers whenever traces are emitted.
    3. `CUM` evaluation weights untouched (`chat_mem` weight == 0 in `TASKS`, positive in `TRAIN`)."""
    names = [t[0] for t in T.TASKS]
    cm_idx = names.index("chat_mem")
    assert T.TASKS[cm_idx][2] == 0
    assert T.TRAIN["chat_mem"] > 0

    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    bench_ngrams = set()
    if BENCH_DIR.exists():
        for bdir in sorted(BENCH_DIR.iterdir()):
            ip = bdir / "items.jsonl"
            if ip.exists():
                with open(ip) as f:
                    for line in f:
                        ws = json.loads(line).get("prompt", "").lower().split()
                        for j in range(max(0, len(ws) - 7)):
                            bench_ngrams.add(" ".join(ws[j:j + 8]))

    w = T.World(random.Random(20261129), 0, tok)
    oov = []
    hits = 0
    n_traced = 0
    for _ in range(300):
        t = T.build_turn(w, cm_idx, 10, 256)
        assert t is not None and t.prompt and t.answer
        assert t.prompt.isascii() and t.answer.isascii()
        assert len(tok.enc(t.prompt)) <= 256
        if t.trace:
            n_traced += 1
            for at, chain in t.trace.items():
                assert 1 <= len(chain) <= T.STEPS
                for item in chain:
                    assert 1 <= len(item) <= T.SLOTS
                if at in t.spots:
                    assert len(t.spots[at]) == len(chain)
                    for i, j in t.spots[at]:
                        if i >= 0:
                            assert 0 <= i <= j < t.start + at
        if WORDS_16K_PATH.exists():
            for word in re.findall(r"[A-Za-z]{2,}", t.prompt + " " + t.answer):
                if word.lower() not in {"im"} and any(97 <= x <= 122 for x in tok.enc(word)):
                    oov.append(word)
        if bench_ngrams:
            ws = t.prompt.lower().split()
            if any(" ".join(ws[j:j + 8]) in bench_ngrams for j in range(max(0, len(ws) - 7))):
                hits += 1
    assert not oov, set(oov)
    assert hits == 0, hits
    assert len(w.chat_facts) >= 5 and n_traced >= 120, (len(w.chat_facts), n_traced)


def test_v17_t4_causal_pointers_and_full_diag_spans():
    """Verify v17-t4 root-cause pointer fixes:
      1. `grid_steps`: relative diagonal edge spans ALWAYS contain both vertical and horizontal axis words.
      2. `story_pick`: backward in-window evidence emits 2-pass backward anchor (`sp[0] > sp[1]`), OOW MC turns
         anchor Pass 0 on the query cue inside the question (past the 4 options), and `a {col} {item}` thinks
         the exact color token at `at=1`."""
    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    names = [t[0] for t in T.TASKS]

    # 1. grid_steps zero-blind-spot diagonal spans: adjacent 2-word diagonals put both axes on dedicated
    # `_span_read` slots `{p0-1, p0, p1, p1+1}`, while separated diagonals decompose into 2 full-weight axis passes!
    w_g = T.World(random.Random(17041), 2, tok)
    w_g.training = True
    checked_adj = checked_split = 0
    v_cues = {"upper", "lower", "up", "down", "above", "below"}
    h_cues = {"left", "right"}
    for _ in range(550):
        t = T.build_turn(w_g, names.index("grid_steps"), 1, 256)
        _check_turn(t, tok, max_prompt=300)
        if 0 not in t.trace or 0 not in t.spots:
            continue
        sps = t.spots[0]
        tr = [tok.dec(list(x), specials=False).strip() for x in t.trace[0]]
        for pi in range(len(sps) - 1):
            sp = sps[pi]
            if sp[0] < 0 or not (len(tr[pi]) == 2 and tr[pi].isdigit()):
                continue
            # Dedicated full-weight `_span_read` slots: `vl=p0-1, v0=p0, v1=p1, vr=p1+1`
            slot_idxs = [j for j in (sp[0] - 1, sp[0], sp[1], sp[1] + 1) if 0 <= j < len(t.toks)]
            slot_words = {tok.dec([t.toks[j]], specials=False).strip().lower() for j in slot_idxs}
            if (slot_words & v_cues) and (slot_words & h_cues):
                checked_adj += 1
            if pi + 1 < len(tr) - 1 and len(tr[pi + 1]) == 2 and tr[pi + 1].isdigit():
                c0, c1 = tr[pi], tr[pi + 1]
                # Single-axis step between two consecutive coordinate thoughts = compositional 2-pass diagonal split!
                if (c0[0] != c1[0]) ^ (c0[1] != c1[1]):
                    checked_split += 1
    assert checked_adj >= 40 and checked_split >= 40, (checked_adj, checked_split)

    # 2. story_pick backward 2-pass + OOW Q-anchor + exact first_diff color pointer
    T.REACH = 24
    saw_back = saw_oow_q = saw_col_diff = 0
    try:
        w_s = T.World(random.Random(17042), 2, tok)
        w_s.training = True
        w_s.at = (10, 256)
        w_s.left = 900
        w_s.long_oow = 1.0
        for _ in range(600):
            w_s.long_budget = 10
            t = T.build_turn(w_s, names.index("story_pick"), 1, 256)
            if 0 in t.trace and 0 in t.spots:
                sps0 = t.spots[0]
                if len(sps0) == 3 and sps0[0][0] >= 0 and sps0[1][0] >= 0 and sps0[0][0] > sps0[1][1]:
                    saw_back += 1
                if len(tok.enc(t.prompt)) > 550 and len(sps0) == 2 and sps0[0][0] >= 400:
                    saw_oow_q += 1
            if t.answer.startswith("a ") and 1 in t.trace and 1 in t.spots:
                col_w = t.answer.split()[1].lower()
                said1 = tok.dec(list(t.trace[1][-1]), specials=False).strip().lower()
                sp1 = t.spots[1][-1]
                if sp1[0] >= 0 and said1 == col_w:
                    pt1 = tok.dec(t.toks[sp1[0]:sp1[1] + 1], specials=False).strip().lower()
                    assert pt1 == col_w, (said1, pt1, t.answer)
                    saw_col_diff += 1
    finally:
        T.REACH = T.STEPS
    assert saw_back >= 15 and saw_oow_q >= 15 and saw_col_diff >= 5, (saw_back, saw_oow_q, saw_col_diff)


def test_v21_boxes_clutrr_mctest_fixes():
    """Verify v21 root-cause fixes for Boxes (world_track), CLUTRR (rel_compose), and MCTest (RACE real-story MC):
      1. world_track Mode B: 'contains the X and the Y and the Z' emitted (~50% of 3-item contains),
         verb-to-container _op_span on Put/Move-to Pass 1 + exact 1-token sp_it Pass 2, intervening active_rems.
      2. rel_compose: new T4_KIN_STEP closures, 2-sentence pronoun coreference, reduced -in-law share,
         and causal body sp_v before q_first_spot.
      3. story_pick Stage-2 real-passage RACE MC: valid in-window & OOW pointers, multi-turn follow-ups,
         and 0% 8-gram overlap with ALL D105 outside benchmarks."""
    tok = Vocab(WORDS_16K_PATH.read_text().split()) if WORDS_16K_PATH.exists() else WORDS_4K
    names = [t[0] for t in T.TASKS]

    # 1. world_track Mode B: 'contains the X and the Y and the Z' + multi-token _op_span on Put/Move-to
    w1 = T.World(random.Random(2101), 2, tok)
    w1.training = True
    saw_and3_contains = saw_put_opspan = 0
    for _ in range(300):
        t = T.build_turn(w1, names.index("world_track"), 1, 256)
        _check_turn(t, tok, max_prompt=320)
        if re.search(r"(holds|keeps|has|stores|carries) the \w+ and the \w+ and the \w+", t.prompt):
            saw_and3_contains += 1
        if t.answer.startswith("the ") and 0 in t.spots and len(t.spots[0]) >= 3:
            sp_mid = t.spots[0][-2]
            if sp_mid[0] >= 0 and sp_mid[1] > sp_mid[0]:
                pt_mid = tok.dec(t.toks[sp_mid[0]:sp_mid[1] + 1], specials=False).strip().lower()
                if any(v in pt_mid for v in ("put", "move", "place", "add", "shift", "carry", "bring", "drop", "set", "pack", "tuck", "transfer")):
                    saw_put_opspan += 1
    assert saw_and3_contains >= 10, saw_and3_contains
    assert saw_put_opspan >= 15, saw_put_opspan

    # 2. rel_compose: 2-sentence coref + reduced -in-law prior + T4_KIN_STEP closure present
    assert T.T4_KIN_STEP[("son", "grandmother")] == "mother"
    assert T.T4_KIN_STEP[("daughter", "grandfather")] == "father"
    w2 = T.World(random.Random(2102), 2, tok)
    saw_2sent = saw_inlaw = 0
    for _ in range(300):
        t = T.build_turn(w2, names.index("rel_compose"), 1, 256)
        _check_turn(t, tok, max_prompt=320)
        if " is named " in t.prompt or " is called " in t.prompt or " name is " in t.prompt or " adopted " in t.prompt:
            saw_2sent += 1
        if "-in-law" in t.answer:
            saw_inlaw += 1
    assert saw_2sent >= 20, saw_2sent
    assert 1 <= saw_inlaw <= 35, saw_inlaw

    # 3. story_pick Stage-2 real-passage RACE MC (only when 16k vocab & race-train.txt exist)
    if WORDS_16K_PATH.exists() and T._load_race_mc():
        bench_ngrams = set()
        if BENCH_DIR.exists():
            for bdir in sorted(BENCH_DIR.iterdir()):
                ip = bdir / "items.jsonl"
                if ip.exists():
                    with open(ip) as f:
                        for line in f:
                            ws = json.loads(line).get("prompt", "").lower().split()
                            for j in range(max(0, len(ws) - 7)):
                                bench_ngrams.add(" ".join(ws[j:j + 8]))
        T.REACH = 24
        T.FIT = 24
        try:
            w3 = T.World(random.Random(2103), 2, tok)
            w3.training = True
            w3.at = (10, 256)
            w3.left = 960
            w3.long_oow = 1.0
            n_race = n_traced = n_fu = n_syn_oow = hits = 0
            for _ in range(200):
                w3.long_budget = 10
                t = T.build_turn(w3, names.index("story_pick"), 1, 256)
                assert t is not None and t.prompt and t.answer
                assert len(tok.enc(t.prompt)) <= 960
                for at, sps in t.spots.items():
                    assert len(sps) == len(t.trace[at]) <= 24
                    for s0, s1 in sps:
                        assert (s0, s1) == T.NOWHERE or (0 <= s0 <= s1 < len(t.toks))
                if w3._used_race:
                    assert not w3._used_long, "RACE MC must never steal w.long_budget"
                    n_race += 1
                    if 0 in t.trace:
                        n_traced += 1
                    if w3.long_followups:
                        n_fu += 1
                elif w3._used_long:
                    n_syn_oow += 1
                if bench_ngrams:
                    ws = t.prompt.lower().split()
                    if any(" ".join(ws[j:j + 8]) in bench_ngrams for j in range(max(0, len(ws) - 7))):
                        hits += 1
            assert n_syn_oow >= 60, f"synthetic OOW story_mc starved: {n_syn_oow}/200"
            assert 12 <= n_race <= 55 and n_traced >= 8 and n_fu >= 3, (n_race, n_traced, n_fu)
            assert hits == 0, hits
        finally:
            T.REACH = T.STEPS
            T.FIT = None







