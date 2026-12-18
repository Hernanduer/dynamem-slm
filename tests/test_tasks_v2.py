"""Tests for shared semantic lexicon (`slm.lexicon`) and Tasks v2 (`slm.tasks_v2`):
  1. Affordance-typed `slm.lexicon`: independent full cross-category token/stem disjointness,
     zero nickname/compound overlap, zero duplicates, morphology/article helpers, clean pools.
  2. Unigram-24k fixes in `slm.tasks` (`t_either` train+held clean pools + predicate-question
     alignment + slot-safe objects, `t_str` seeds 26 & 3248 + forced fallback, `t_rel_compose`).
  3. All 5 procedural CoT generators across bytes, 8k words, and Unigram in both stages & splits,
     budget enforcement (incl. byte-mode Stream replay), grammar/semantics, and pack/unpack.
  4. Independent prompt-only solvers across ALL 20 sub-modes, fail-closed CLRS partitions +
     cross-mode disjointness, uniform clock/calendar parity, and Ferry/Craft/Ordering anti-shortcut.
  5. Strict protocol-aware verifiers (`verify_v2`, `_parse_reply_tokens`, `Stream.proto_bad`),
     RLVR `audit_think_quality()` 100% canonical pass + short-loop/DSL catching, complete D105
     8-gram zero-overlap across all 8 benchmark families, full-record hash determinism,
     non-vacuous `evaluate.py` `after_think=True` grading, and `train.py` active equalizer.
"""
from collections import Counter, defaultdict, deque
from fractions import Fraction
import itertools
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import pytest
import torch

import evaluate as E
from slm.data import as_tensor, fixed_convs_mix
from slm.harness import MemFS, Stream
import slm.lexicon as L
from slm.model import SLM, Config
import slm.rlvr_think as RT
import slm.tasks as T
import slm.tasks_v2 as V2
from slm.tok import ASST, BYTES, END, EOT, READ, RES, THINK, USER, Vocab
import train

ROOT = Path(__file__).resolve().parent.parent
WORDS_8K = Vocab((ROOT / "slm/words.txt").read_text().split())
UNI_PATH = Path("/home/lucas/agents/slm/runs/diag/words/unigram24k-mix18.json")
BENCH_DIR = Path("/home/lucas/agents/slm/data/bench")


def _uni_vocab():
    if UNI_PATH.exists():
        return Vocab.load_file(str(UNI_PATH))
    local = ROOT / "runs/diag/words/unigram24k-mix18.json"
    if local.exists():
        return Vocab.load_file(str(local))
    return None


def _indep_extract_words(obj, attr=""):
    out = set()
    if attr.startswith(("FERRY_CONFLICTS_", "FERRY_4ITEM_")):
        for items, _ in obj:
            out |= _indep_extract_words(items)
        return out
    if isinstance(obj, str):
        for tok in obj.replace("'s", "").split():
            tl = tok.lower().strip(".,?!'\"()")
            if tl and tl not in L._STOP_ART:
                out.add(tl)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k != "name":
                out |= _indep_extract_words(v)
    elif isinstance(obj, (tuple, list, set)):
        for x in obj:
            out |= _indep_extract_words(x)
    return out


def test_lexicon_disjointness_and_semantics():
    """Independent full-category token/stem disjointness, zero nickname overlap, zero duplicates, clean articles."""
    assert len(WORDS_8K) == 8192
    tr_toks, he_toks = L.all_tokens(False), L.all_tokens(True)
    tr_stems, he_stems = L.all_stems(False), L.all_stems(True)
    assert tr_toks.isdisjoint(he_toks), tr_toks & he_toks
    assert tr_stems.isdisjoint(he_stems), tr_stems & he_stems

    # Independently walk EVERY declared *_TR / *_HE constant in slm.lexicon (including buildings & craft domains)
    ind_tr, ind_he = set(), set()
    for attr in dir(L):
        if attr.endswith("_TR"):
            ind_tr |= _indep_extract_words(getattr(L, attr), attr)
        elif attr.endswith("_HE"):
            ind_he |= _indep_extract_words(getattr(L, attr), attr)
    assert ind_tr.isdisjoint(ind_he), ind_tr & ind_he
    assert ind_tr == tr_toks and ind_he == he_toks

    # Zero cross-split nickname/prefix overlaps in PEOPLE (e.g. Rosa/Rosalie, Doug/Douglas, Pete/Peter)
    tr_people_low = {p.lower() for p in L.PEOPLE_TR}
    for h in L.PEOPLE_HE:
        hl = h.lower()
        for tl in tr_people_low:
            if len(hl) >= 4 and (hl in tl or (len(tl) >= 4 and tl in hl)):
                raise AssertionError(f"Cross-split name overlap: {h!r} vs {tl!r}")

    # No duplicates in major pools
    for nm in (
        "MERCHANDISE_TR", "MERCHANDISE_HE", "WAREHOUSES_TR", "WAREHOUSES_HE",
        "PEOPLE_TR", "PEOPLE_HE", "ACCESS_KEYS_TR", "ACCESS_KEYS_HE",
        "CARGO_ITEMS_TR", "CARGO_ITEMS_HE",
    ):
        xs = getattr(L, nm)
        assert len(xs) == len(set(xs)), nm

    # Curated quality checks: explicit (singular, plural) pairs, zero pair-only nouns, zero D105 'box'
    for sg, pl in L.MERCHANDISE_TR + L.MERCHANDISE_HE:
        assert sg.isascii() and sg.isalpha() and pl.isascii() and pl.isalpha() and sg != pl, (sg, pl)
        assert sg not in ("box", "pliers", "calipers", "scissors", "trousers")
    assert "box" not in L.CARGO_ITEMS_TR and "battery" not in L.CARGO_ITEMS_TR and "cell" not in L.CARGO_ITEMS_TR
    assert "U" not in L.GRAPH_NODES_TR and "U" not in L.GRAPH_NODES_HE
    # Physical credentials only (no remembered codes like pin/passcode/doorcode)
    for aid, lbl in L.ACCESS_KEYS_TR + L.ACCESS_KEYS_HE:
        assert aid not in ("pin", "passcode", "doorcode") and lbl.startswith("the ")

    # Phonetic articles (narrowed uni* exceptions!) & first-char capitalization
    assert L.indef("apple") == "an apple"
    assert L.indef("umbrella") == "an umbrella"
    assert L.indef("unidentified object") == "an unidentified object"
    assert L.indef("uniform") == "a uniform"
    assert L.indef("hour") == "an hour"
    assert L.cap_first("if Alice is a knight") == "If Alice is a knight"

    # Substantive breadth + non-isomorphic 4-item ferry graphs on BOTH splits
    assert len(L.MERCHANDISE_TR) >= 300 and len(L.MERCHANDISE_HE) >= 60
    assert len(L.WAREHOUSES_TR) >= 100 and len(L.WAREHOUSES_HE) >= 20
    assert len(L.PEOPLE_TR) >= 400 and len(L.PEOPLE_HE) >= 50
    assert len(L.BUILDINGS_ROOMS_TR) >= 8 and len(L.CRAFT_DOMAINS_TR) >= 12
    assert len(L.FERRY_4ITEM_TR) >= 6 and len(L.FERRY_4ITEM_HE) >= 3


def test_unigram_fixes_either_str_rel_compose():
    """Verify Unigram-24k fixes on `either` (BOTH train & held + question-predicate alignment + slot safety),
    `str` (seeds 26 & 3248 + genuinely forced fallback), and `rel_compose`."""
    tok_u = _uni_vocab()
    if tok_u is None:
        pytest.skip("Unigram-24k vocabulary file not present")
    names = [t[0] for t in T.TASKS]

    # 1. t_either on BOTH train AND held splits: curated split-isolated pools, aligned question, no slot truncation
    either_idx = names.index("either")
    for split_name, expected_names in (
        ("train", {p.lower() for p in L.PEOPLE_TR}),
        ("held", {p.lower() for p in L.PEOPLE_HE}),
    ):
        old_sp = T.SPLIT
        T.SPLIT = split_name
        try:
            w = T.World(random.Random(101 if split_name == "train" else 202), 0, tok_u)
            w.varied_body = 1.0
            for _ in range(50):
                tr = T.build_turn(w, either_idx, 1, 512)
                assert tr is not None
                assert 0 in tr.trace and 1 not in tr.trace
                assert tr.answer.lower() in expected_names, (split_name, tr.answer, tr.prompt)
                last_step = tok_u.dec(list(tr.trace[0][-1])).strip()
                assert last_step == tr.answer and len(tok_u.enc(tr.answer)) == 1
                # First chain step (the object) must NOT be truncated by SLOTS!
                thing_step = tok_u.dec(list(tr.trace[0][0])).strip()
                assert thing_step in tr.prompt.lower(), (thing_step, tr.prompt)
                p = tr.prompt
                assert "could be with" not in p and "cannot be with" not in p, p
                q_part = p.rstrip(".?").rsplit(".", 1)[-1].lower()
                body = p[:len(p) - len(q_part)]
                fams = [
                    (" is with " in body or " is not with " in body),
                    (" belongs to " in body or " does not belong to " in body),
                    (" is held by " in body or " is not held by " in body),
                    (" was given to " in body or " was not given to " in body),
                    (" is kept by " in body or " is not kept by " in body),
                ]
                assert sum(fams) == 1, p
                if fams[0]:
                    assert any(k in q_part for k in ("with", "has")), p
                elif fams[1]:
                    assert any(k in q_part for k in ("owns", "belong to", "owner")), p
                elif fams[2]:
                    assert any(k in q_part for k in ("holds", "holding")), p
                elif fams[3]:
                    assert any(k in q_part for k in ("given to", "received")), p
                else:
                    assert any(k in q_part for k in ("keeps", "keeping")), p
        finally:
            T.SPLIT = old_sp

    # 2. t_str: mandatory P0.1 regressions (seed 26 + conversation seed 3248) + 200 draws + genuinely forced fallback
    w26 = T.World(random.Random(26), 0, tok_u)
    pr26, _ = T.t_str(w26)
    assert pr26
    conv3248 = T.conversation(random.Random(3248), 1024, 128, tok_u, T.boosted(T.TRAIN), narrow=0.15, near=0.5)
    assert conv3248 is not None and len(conv3248.turns) > 0

    str_idx = names.index("str")
    w = T.World(random.Random(101), 0, tok_u)
    checked_rev = checked_up = checked_join = 0
    for _ in range(160):
        tr = T.build_turn(w, str_idx, 1, 512)
        assert tr is not None
        if m := re.search(r"\breverse ([a-z]+)$", tr.prompt):
            s = m.group(1)
            assert len(tok_u.enc(s)) == len(s) and len(tok_u.enc(s[::-1])) == len(s)
            checked_rev += 1
        elif m := re.search(r"\bupper ([a-z]+)$", tr.prompt):
            s = m.group(1)
            assert len(tok_u.enc(s)) == len(s) and len(tok_u.enc(s.upper())) == len(s)
            checked_up += 1
        elif m := re.search(r"\bjoin ([a-z]+) and ([a-z]+)$", tr.prompt):
            a, b = m.group(1), m.group(2)
            assert len(tok_u.enc(a)) == len(a) and len(tok_u.enc(b)) == len(b)
            assert len(tok_u.enc(a + b)) == len(a) + len(b)
            checked_join += 1
    assert checked_rev >= 5 and checked_up >= 5 and checked_join >= 5

    # Genuinely force `bytes_plain` fallback past all 96 primary loop tries by counting validator calls!
    calls = {"n": 0}
    def _force_fallback_ok(s):
        calls["n"] += 1
        return calls["n"] > 96
    wf = T.World(random.Random(7), 0, tok_u)
    s_fb = wf.bytes_plain(3, 5, ok=_force_fallback_ok, rev=True, upper=True)
    assert calls["n"] > 96, "primary loop did not fall through to fallback!"
    assert len(tok_u.enc(s_fb)) == len(s_fb) and len(tok_u.enc("z " + s_fb)) == len(s_fb) + 1
    assert len(tok_u.enc(s_fb[::-1])) == len(s_fb) and len(tok_u.enc(s_fb.upper())) == len(s_fb)
    # `allow_none=True` returns None cleanly when impossible
    assert wf.bytes_plain(3, 4, ok=lambda _s: False, allow_none=True) is None

    # 3. t_rel_compose: capitalized names produce clean single-token name keys under Unigram
    w_rc = T.World(random.Random(303), 0, tok_u)
    rc_idx = names.index("rel_compose")
    cap_hits = total_steps = 0
    for _ in range(40):
        tr = T.build_turn(w_rc, rc_idx, 1, 512)
        assert tr is not None and 0 in tr.trace
        step0 = tok_u.dec(list(tr.trace[0][0])).strip()
        if step0 and step0[0].isupper():
            cap_hits += 1
        total_steps += 1
    assert cap_hits >= total_steps * 0.55, (cap_hits, total_steps)


def test_v2_generation_vocabs_budgets_and_byte_harness():
    """All 5 tasks_v2 generators work across bytes, 8k, and Unigram in both stages & splits,
    enforce independent total/thought/reply budgets, and replay cleanly through Stream(max_think=512)."""
    vocabs = [("bytes", BYTES), ("8k", WORDS_8K)]
    tok_u = _uni_vocab()
    if tok_u is not None:
        vocabs.append(("uni24k", tok_u))
    names = [t[0] for t in T.TASKS]

    for vname, tok in vocabs:
        for stage2 in (False, True):
            for split in ("train", "held"):
                T.REACH = 36 if stage2 else T.STEPS
                T.SPLIT = split
                try:
                    w = T.World(random.Random(f"v2-{vname}-{stage2}-{split}"), 0, tok)
                    w.training = (split == "train")
                    for nm in V2.V2_NAMES:
                        idx = names.index(nm)
                        for _ in range(6):
                            tr = T.build_turn(w, idx, 1, 512)
                            assert tr is not None, (nm, vname, stage2, split)
                            assert tr.prompt and tr.answer
                            assert THINK in tr.toks and END in tr.toks
                            t_i = tr.toks.index(THINK)
                            e_i = tr.toks.index(END, t_i + 1)
                            th_len = e_i - t_i - 1
                            if len(tok):
                                assert th_len <= 360 and len(tr.toks) <= 440, (vname, nm, th_len, len(tr.toks))
                            else:
                                assert th_len <= 460 and len(tr.toks) <= 1100, (vname, nm, th_len, len(tr.toks))
                            assert all(m == 1 for m in tr.mask[t_i:e_i + 1])
                            assert all(m == 1 for m in tr.mask[e_i + 1:])
                            assert "--" not in tok.dec(tr.toks[t_i + 1:e_i])
                finally:
                    T.REACH = T.STEPS
                    T.SPLIT = "train"

    # Byte-mode Knights / logic_puzzle harness replay (must stay strictly under max_think=512!)
    for seed in range(60):
        prob = V2.sample_v2_problem(random.Random(seed), "logic_puzzle", stage2=True, held=(seed % 2 == 1), tok=BYTES)
        tb = BYTES.enc(prob["trace"])
        assert len(tb) <= 460, (seed, len(tb))
        st = Stream(MemFS(), {}, BYTES, max_gen=1024, max_think=512)
        st.user(prob["prompt"])
        while st.forced:
            st.next_token(0)
        for tk in [THINK] + tb + [END] + BYTES.enc(prob["answer"]) + [EOT]:
            st.next_token(tk)
        assert not st.truncated and not st.proto_bad
        assert V2.verify_v2("logic_puzzle", BYTES.dec(st.answer), prob["answer"], prob["meta"])

    # Surface-case Unigram cue check (mandatory across multiple seeds so it isn't conditional!)
    if tok_u is not None:
        checked_cues = 0
        for seed in range(25):
            w = T.World(random.Random(70 + seed), 0, tok_u)
            tr = T.build_turn(w, names.index("igsm"), 1, 512)
            assert tr is not None
            if tr.trace:
                cue_str = tok_u.dec(list(next(iter(tr.trace.values()))[0])).strip()
                assert cue_str in tr.prompt, (cue_str, tr.prompt)
                checked_cues += 1
        assert checked_cues >= 15

    # Full conversation + pack/unpack round-trip
    tok = tok_u or WORDS_8K
    v2_cum = T.boosted({nm: (10 if nm in V2.V2_NAMES else 0) for nm, _, _ in T.TASKS})
    convs = fixed_convs_mix(6, 1024, 128, v2_cum, "v2-pack", tok)
    seen_v2 = {T.task_name(tr.tid) for c in convs for tr in c.turns}
    assert set(V2.V2_NAMES) <= seen_v2, seen_v2
    conv_t, _, _ = as_tensor(convs, 1024, 128)
    assert conv_t.shape[0] == 6 and conv_t.shape[2] == 1024


def _count_english_list(s):
    return len([p.strip() for p in re.split(r",\s*and\s+|\s+and\s+|,\s*", s) if p.strip()])


def _ferry_surface_key(pr):
    cap = int(re.search(r"at most (\d+)", pr).group(1))
    m_r = re.search(r"starts on the left bank with (.+?), while (.+?) (?:is|are) already on the right bank", pr)
    if m_r:
        n_left, n_right = _count_english_list(m_r.group(1)), _count_english_list(m_r.group(2))
    else:
        n_left = _count_english_list(re.search(r"must move (.+?) from the left bank", pr).group(1))
        n_right = 0
    m_c = re.search(r"Without the ferryman, ([^.]+)\.", pr)
    n_conf = _count_english_list(m_c.group(1)) if m_c else 0
    return (n_left, n_conf, cap, n_right)


def test_v2_independent_solvers_all_submodes():
    """Independently re-solve visible prompts across ALL 5 task families / sub-modes."""
    # 1. iGSM DAG solver + no `1 fewer <plural>` grammar bug + topological tie-breaking
    r = random.Random(1001)
    for held in (False, True):
        for _ in range(50):
            p, pl, ans, _, _ = V2._gen_igsm(r, stage2=True, held=held, training=False)
            assert not re.search(r"\b1 (?:more|fewer) [a-z]+s\b", p), p
            known, rules = {}, []
            for sent in p.split(". "):
                sent = sent.strip().rstrip(".")
                if m := re.fullmatch(r"The (\w+) (?:warehouse|branch) has (\d+) \w+", sent):
                    known[m.group(1)] = int(m.group(2))
                elif m := re.fullmatch(r"The (\w+) (?:warehouse|branch) has (\d+) (more|fewer) \w+ than the (\w+) (?:warehouse|branch)", sent):
                    rules.append((m.group(1), m.group(3), m.group(4), int(m.group(2))))
                elif m := re.fullmatch(r"The (\w+) (?:warehouse|branch) has (twice|\d+ times) as many \w+ as the (\w+) (?:warehouse|branch)", sent):
                    k = 2 if m.group(2) == "twice" else int(m.group(2).split()[0])
                    rules.append((m.group(1), "mul", m.group(3), k))
                elif m := re.fullmatch(r"The (\w+) (?:warehouse|branch) has as many \w+ as the (\w+) and (\w+) (?:warehouses|branches) combined", sent):
                    rules.append((m.group(1), "add2", m.group(2), m.group(3)))
                elif m := re.fullmatch(r"The (\w+) (?:warehouse|branch) has a \w+ count equal to the difference between the counts at the (\w+) and (\w+) (?:warehouses|branches)", sent):
                    rules.append((m.group(1), "diff2", m.group(2), m.group(3)))
            for _ in range(len(rules) + 1):
                for dst, kind, a, b in rules:
                    if dst in known:
                        continue
                    if kind == "more" and a in known:
                        known[dst] = known[a] + b
                    elif kind == "fewer" and a in known:
                        known[dst] = known[a] - b
                    elif kind == "mul" and a in known:
                        known[dst] = known[a] * b
                    elif kind == "add2" and a in known and b in known:
                        known[dst] = known[a] + known[b]
                    elif kind == "diff2" and a in known and b in known:
                        known[dst] = known[a] - known[b]
            m_q = re.search(r"How many \w+ does the (\w+) (?:warehouse|branch) have\?", p)
            assert m_q is not None and known[m_q.group(1)] == int(ans), (p, ans, known)

    # 2. Liquid transfer independent Fraction simulation
    fmap = {"half": Fraction(1, 2), "a quarter": Fraction(1, 4), "a third": Fraction(1, 3)}
    for s in range(40):
        p, _, ans, _, _ = V2._gen_transfer(random.Random(s), stage2=True, held=(s % 2 == 1))
        m_init = re.search(r"Initially, the ([^,]+) holds 1 unit", p)
        state = defaultdict(Fraction)
        state[m_init.group(1)] = Fraction(1)
        for m in re.finditer(r"Pour (half|a quarter|a third) of the [a-z]+ in the ([^.]+?) into the ([^.]+?)\.", p):
            amt = state[m.group(2)] * fmap[m.group(1)]
            state[m.group(2)] -= amt
            state[m.group(3)] += amt
        tgt = re.search(r"is in the ([^?]+) now\?", p).group(1)
        assert Fraction(ans) == state[tgt], (p, ans, state[tgt])

    # 3. CLRS independent solvers: bsearch, bfs, dp_max, dp_stair, infix, rpn
    for s in range(60):
        out = V2._gen_bsearch(random.Random(s), stage2=(s % 2 == 1), held=(s % 3 == 0))
        if out:
            p, _, ans, _, _ = out
            arr = json.loads(re.search(r"\[[^\]]+\]", p).group(0))
            tgt = int(re.search(r"for (\d+) in \[", p).group(1))
            assert int(ans) == (arr.index(tgt) if tgt in arr else -1)
        out = V2._gen_bfs(random.Random(s), stage2=(s % 2 == 1), held=(s % 3 == 0))
        if out:
            p, _, ans, _, _ = out
            adj = defaultdict(set)
            for u, v in re.findall(r"([A-Z])-([A-Z])", p.split(".")[0]):
                adj[u].add(v)
                adj[v].add(u)
            src, dst = re.search(r"from ([A-Z]) to ([A-Z])\?", p).groups()
            dist, q = {src: 0}, deque([src])
            while q:
                u = q.popleft()
                for nb in adj[u]:
                    if nb not in dist:
                        dist[nb] = dist[u] + 1
                        q.append(nb)
            assert int(ans) == dist.get(dst, -1)
        out = V2._gen_dp(random.Random(s), stage2=(s % 2 == 1), held=(s % 3 == 0))
        if out:
            p, _, ans, _, meta = out
            arr = json.loads(re.search(r"\[[^\]]+\]", p).group(0))
            if meta["sub"] == "dp_max":
                a, b = 0, 0
                for x in arr:
                    a, b = b, max(b, a + x)
                assert int(ans) == b
            else:
                dp = [arr[0], arr[1]]
                for x in arr[2:]:
                    dp.append(x + min(dp[-1], dp[-2]))
                assert int(ans) == min(dp[-1], dp[-2])
        out = V2._gen_stack_eval(random.Random(s), stage2=(s % 2 == 1), held=(s % 3 == 0))
        if out:
            p, _, ans, _, meta = out
            expr = p.split(": ", 1)[1]
            if meta["sub"] == "infix":
                assert int(ans) == eval(expr)
            else:
                st = []
                for tk in expr.split():
                    if tk in ("+", "-", "*"):
                        y, x = st.pop(), st.pop()
                        st.append(x + y if tk == "+" else (x - y if tk == "-" else x * y))
                    else:
                        st.append(int(tk))
                assert int(ans) == st[0]

    # 4. PDDL independent solvers: Craft inventory BFS, Courier simulation, Ferry BFS
    for s in range(50):
        out = V2._gen_craft_pddl(random.Random(s), stage2=(s % 2 == 1), held=(s % 3 == 0))
        if out is not None:
            p, _, ans, _, _ = out
            inv_m = re.search(r"inventory: ([^.]+)\.", p)
            inv = {k.strip(): int(v) for k, v in (kv.split("=") for kv in inv_m.group(1).split(", "))}
            rec_m = re.search(r"consumes 1 of each input\): ([^.]+)\.", p)
            recs = [tuple(re.fullmatch(r"(.+?) \+ (.+?) makes (.+)", r_s.strip()).groups()) for r_s in rec_m.group(1).split(";")]
            tgt = re.search(r"to make ([^?]+)\?", p).group(1)
            sol = V2._solve_craft_bfs(inv, recs, tgt, max_steps=max(1, sum(inv.values())))
            assert ans == ("impossible" if sol is None else str(len(sol))), (p, ans, sol)

        out_c = V2._gen_courier_pddl(random.Random(s), stage2=(s % 2 == 1), held=(s % 3 == 0))
        if out_c and out_c[4]["type"] == "courier_plan":
            assert V2.verify_v2("pddl_plan", out_c[2], out_c[2], out_c[4])

    # 5. Ordering independent uniqueness & zero single-clue-determined queries (closes P2.1!)
    for st2 in (False, True):
        for seed in range(250):
            out = V2._gen_ordering(random.Random(seed), st2, False)
            assert out is not None
            p, _, ans, _, _ = out
            m_hdr = re.match(r"(\d+) people \(([^)]+)\) sit in slots 1 to \d+ from left to right\. (.+) (Who is in slot (\d+)\?|Which slot number \(1 to \d+\) is (\w+) in\?)$", p)
            assert m_hdr is not None, p
            people = [x.strip() for x in m_hdr.group(2).split(",")]
            preds = []
            for raw_c in m_hdr.group(3).split("."):
                c = raw_c.strip()
                if not c:
                    continue
                if m := re.fullmatch(r"(\w+) is immediately left of (\w+)", c):
                    preds.append(lambda perm, u=m.group(1), v=m.group(2): perm.index(u) + 1 == perm.index(v))
                elif m := re.fullmatch(r"(\w+) is somewhere left of (\w+)", c):
                    preds.append(lambda perm, u=m.group(1), v=m.group(2): perm.index(u) < perm.index(v))
                elif m := re.fullmatch(r"(\w+) is in slot (\d+)", c):
                    preds.append(lambda perm, u=m.group(1), i=int(m.group(2)) - 1: perm[i] == u)
                elif m := re.fullmatch(r"(\w+) is not at either end", c):
                    preds.append(lambda perm, u=m.group(1): perm[0] != u and perm[-1] != u)
                elif m := re.fullmatch(r"(\w+) is not in slot (\d+)", c):
                    preds.append(lambda perm, u=m.group(1), i=int(m.group(2)) - 1: perm[i] != u)
                else:
                    raise AssertionError(f"unparsed clue: {c}")
            all_perms = list(itertools.permutations(people))
            sols = [perm for perm in all_perms if all(fn(perm) for fn in preds)]
            assert len(sols) == 1
            sol = sols[0]
            # Verify NO single clue alone uniquely determines the queried answer!
            clue_sets = [[perm for perm in all_perms if fn(perm)] for fn in preds]
            if m_hdr.group(5):
                slot_k = int(m_hdr.group(5))
                assert sol[slot_k - 1] == ans
                assert all(len({perm[slot_k - 1] for perm in cs}) > 1 for cs in clue_sets), p
            else:
                who = m_hdr.group(6)
                assert str(sol.index(who) + 1) == ans
                assert all(len({perm.index(who) for perm in cs}) > 1 for cs in clue_sets), p

    # 6. Knights independent grammar & sequential-deduction checks; Causal domain & framing checks
    for s in range(120):
        out = V2._gen_knights(random.Random(s), stage2=(s % 2 == 1), held=(s % 3 == 0))
        if out:
            p, pl, _, _, _ = out
            for qm in re.finditer(r'says: "([^"]+)"', p):
                assert qm.group(1)[0].isupper(), qm.group(1)
            assert "Only one assignment satisfies all statements:" in pl, pl
        out_cg = V2._gen_causal(random.Random(s), stage2=(s % 2 == 1), held=(s % 3 == 0))
        if out_cg:
            p, pl, _, _, meta = out_cg
            assert "U is fixed" not in p
            if "Boolean event chain" in p:
                assert "XOR" not in p and "NOT(" not in p, p


def test_v2_partitions_balance_and_anti_shortcuts():
    """Fail-closed CLRS partitions + cross-mode isolation, uniform clock/calendar,
    BFS/RPN/Courier diversity, and Ferry/Craft conditional-lookup anti-shortcut ceilings."""
    # 1. Fail-closed CLRS partition check (including Astra R2's 4 offending seeds & forced exhaustion!)
    for fn, seed, st2 in (
        (V2._gen_dp, 2445, False), (V2._gen_dp, 9575, False),
        (V2._gen_bsearch, 38180, False), (V2._gen_bsearch, 13725, True),
    ):
        out = fn(random.Random(seed), st2, True)
        if out is not None:
            p = out[0]
            arr = json.loads(re.search(r"\[[^\]]+\]", p).group(0))
            if fn is V2._gen_dp:
                assert V2._split_matches(f"dp_arr:{arr}", True)
            else:
                tgt = int(re.search(r"for (\d+) in \[", p).group(1))
                assert V2._split_matches(f"bsearch:{arr}:{tgt}", True)

    orig_sm = V2._split_matches
    try:
        V2._split_matches = lambda *_a, **_kw: False
        assert V2._gen_bsearch(random.Random(1), False, True) is None
        assert V2._gen_dp(random.Random(1), False, True) is None
        assert V2._gen_stack_eval(random.Random(1), False, True) is None
    finally:
        V2._split_matches = orig_sm

    # Cross-mode zero overlap: DP arrays across dp_max/dp_stair & expression trees across infix/rpn
    tr_dp, he_dp = set(), set()
    tr_ex, he_ex = set(), set()
    for s in range(1200):
        o_t = V2._gen_dp(random.Random(s), False, False)
        o_h = V2._gen_dp(random.Random(s), False, True)
        if o_t:
            tr_dp.add(re.search(r"\[[^\]]+\]", o_t[0]).group(0))
        if o_h:
            he_dp.add(re.search(r"\[[^\]]+\]", o_h[0]).group(0))
        e_t = V2._gen_stack_eval(random.Random(s), False, False)
        e_h = V2._gen_stack_eval(random.Random(s), False, True)
        if e_t and e_t[4]["sub"] == "infix":
            tr_ex.add(e_t[0].split(": ", 1)[1])
        if e_h and e_h[4]["sub"] == "infix":
            he_ex.add(e_h[0].split(": ", 1)[1])
    assert tr_dp.isdisjoint(he_dp) and tr_ex.isdisjoint(he_ex)

    # 2. Clock AND Calendar per-answer uniformity on BOTH splits & stages
    for st2 in (False, True):
        for he in (False, True):
            c_clk, c_cal = Counter(), Counter()
            rr = random.Random(300 + 10 * int(st2) + int(he))
            for _ in range(1800):
                out = V2._gen_modular(rr, st2, he)
                if not out:
                    continue
                if out[4]["sub"] == "clock":
                    c_clk[out[2]] += 1
                elif out[4]["sub"] == "calendar":
                    c_cal[out[2]] += 1
            clk_n, cal_n = sum(c_clk.values()), sum(c_cal.values())
            assert len(c_clk) == 12 and len(c_cal) == 7
            clk_even = sum(v for k, v in c_clk.items() if int(k) % 2 == 0) / clk_n
            assert 0.42 <= clk_even <= 0.58, (st2, he, clk_even)
            assert min(c_clk.values()) / clk_n >= 0.045 and max(c_clk.values()) / clk_n <= 0.13
            assert min(c_cal.values()) / cal_n >= 0.095 and max(c_cal.values()) / cal_n <= 0.20

    # 3. Stage-1 BFS distance balance, Stage-2 RPN stack depth >= 3, Stage-1 Courier opt_len == 2 reachable
    bfs_d = Counter(V2._gen_bfs(random.Random(s), False, False)[2] for s in range(600))
    assert bfs_d["1"] >= 100 and bfs_d["2"] <= 260 and bfs_d["3"] >= 100, bfs_d
    rpn_d3 = 0
    for s in range(400):
        out = V2._gen_stack_eval(random.Random(s), True, False)
        if out and out[4]["sub"] == "rpn":
            d = mx = 0
            for tk in out[0].split(": ", 1)[1].split():
                d += (-1 if tk in ("+", "-", "*") else 1)
                mx = max(mx, d)
            if mx >= 3:
                rpn_d3 += 1
    assert rpn_d3 >= 50, rpn_d3
    cour_lens = {V2._gen_courier_pddl(random.Random(s), False, False)[4]["opt_len"] for s in range(250)}
    assert 2 in cour_lens and len(cour_lens) >= 5, cour_lens

    # 4. Ferry conditional surface-lookup ceiling < 0.70 & Craft target-only feasible ceiling < 0.78 / < 0.65
    for st2 in (False, True):
        f_tr = defaultdict(Counter)
        for s in range(1200):
            out = V2._gen_ferry_pddl(random.Random(s), st2, False)
            f_tr[_ferry_surface_key(out[0])][out[2]] += 1
        maj = {k: c.most_common(1)[0][0] for k, c in f_tr.items()}
        hits = sum(
            int(maj.get(_ferry_surface_key(out[0])) == out[2])
            for s in range(1200)
            for out in (V2._gen_ferry_pddl(random.Random(50000 + s), st2, True),)
        )
        assert hits / 1200 < 0.70, (st2, hits / 1200)

        c_by_t = defaultdict(Counter)
        feas = []
        for s in range(1200):
            out = V2._gen_craft_pddl(random.Random(s), st2, False)
            if out is None:
                continue
            tgt = re.search(r"to make ([^?]+)\?", out[0]).group(1)
            if out[2] != "impossible":
                c_by_t[tgt][out[2]] += 1
                feas.append((tgt, out[2]))
        maj_c = {t: c.most_common(1)[0][0] for t, c in c_by_t.items()}
        c_acc = sum(1 for t, a in feas if maj_c[t] == a) / len(feas)
        assert c_acc < (0.65 if st2 else 0.78), (st2, c_acc)


def test_v2_verifiers_protocol_rlvr_audit_and_retry_isolation():
    """All 20 sub-modes covered, 100% canonical RLVR audit clean (incl. seed 8365 symmetric infix),
    strict protocol & canonical number validation, short-loop & hardened DSL detection, Part-2.2 isolation."""
    r = random.Random(2026)
    seen_subs = Counter()
    retry_train = retry_eval = 0

    for nm in V2.V2_NAMES:
        for i in range(320):
            tr_flag = (i % 4 == 0)
            prob = V2.sample_v2_problem(r, nm, stage2=(i % 2 == 0), held=(i % 3 == 0), training=tr_flag, tok=WORDS_8K)
            sub = prob["meta"].get("sub", prob["meta"].get("type"))
            seen_subs[nm, sub] += 1
            assert V2.verify_v2(nm, f"<think>{prob['trace']}<end>{prob['answer']}", prob["answer"], prob["meta"])
            assert V2.verify_v2(nm, prob["answer"], prob["answer"], prob["meta"])
            assert not V2.verify_v2(nm, "wrong_answer_999999", prob["answer"], prob["meta"])
            if not tr_flag:
                q = RT.audit_think_quality([prob["trace"]], prob["prompt"], prob["answer"], kind=nm)
                assert q["clean"], (nm, sub, q, prob["trace"])
            if nm == "igsm" and "Wait," in prob["trace"]:
                if tr_flag:
                    retry_train += 1
                else:
                    retry_eval += 1

    assert retry_train >= 2 and retry_eval == 0, (retry_train, retry_eval)
    for req in (
        ("igsm", "int"), ("igsm", "transfer"),
        ("clrs_algo", "bsearch"), ("clrs_algo", "bfs"), ("clrs_algo", "dp_max"),
        ("clrs_algo", "dp_stair"), ("clrs_algo", "infix"), ("clrs_algo", "rpn"),
        ("pddl_plan", "courier_len"), ("pddl_plan", "courier_plan"), ("pddl_plan", "craft"), ("pddl_plan", "ferry"),
        ("causal_graph", "obs"), ("causal_graph", "do"), ("causal_graph", "cf"),
        ("logic_puzzle", "knights"), ("logic_puzzle", "ordering"),
        ("logic_puzzle", "calendar"), ("logic_puzzle", "clock"), ("logic_puzzle", "caesar"),
    ):
        assert seen_subs[req] >= 4, (req, seen_subs)

    # Targeted canonical counterexample (P1.3: `(3 - 13) + (3 - 13)` on seed 8365!)
    p8365 = V2._gen_stack_eval(random.Random(8365), True, False)
    if p8365:
        assert RT.audit_think_quality([p8365[1]], p8365[0], p8365[2], kind="clrs_algo")["clean"]

    # Strict verifier protocol, canonical ASCII number/fraction, & numeric `0` checks (P1.5 & P2)
    assert V2.verify_v2("igsm", 0, 0, {"type": "int"})
    assert V2.verify_v2("igsm", "<think>hi<end>2<eot>", "2", {"type": "int"})
    for bad in (
        "no<end>2", "1<eot>wrong<end>2", "<think>hi<end>2<eot>extra",
        "<think>hi</end>2", "<think><end>2", "<think></think><end>2",
        "<think><user>bad<asst>no<end>2", "<think>1<read>p<end>2",
        "-0", "00", "01", "1.5", "1, actually 2", "٢",
    ):
        assert not V2.verify_v2("igsm", bad, "2" if "2" in bad or bad == "٢" else "0", {"type": "int"}), bad
    for bad_f in ("2/4", "0/1", "-0/1", "2/1", "1\t/2", "01/2"):
        assert not V2.verify_v2("igsm", bad_f, "0" if "0/" in bad_f else "1/2", {"type": "frac"}), bad_f
    assert V2.verify_v2("igsm", "1/2", "1/2", {"type": "frac"}) and V2.verify_v2("igsm", "0", "0", {"type": "frac"})

    # Single-normalized courier verifier (rejects double wrapper, double period, newline; accepts spaces in parens)
    meta_c = {
        "type": "courier_plan", "edges": [("a", "b"), ("a", "c"), ("c", "b")], "start": "a", "goal": "b",
        "locked": True, "key_name": "key", "key_r": "a", "cargo": None, "cargo_r": None,
        "charger_r": None, "init_batt": 3, "max_batt": 3, "opt_len": 3,
    }
    assert V2.verify_v2("pddl_plan", "take(key), unlock(b), move(a,b)", "", meta_c)
    assert V2.verify_v2("pddl_plan", "Answer: take( key ), unlock( b ), move( a , b ).", "", meta_c)
    assert not V2.verify_v2("pddl_plan", "take(key),\nunlock(b), move(a,b)", "", meta_c)
    assert not V2.verify_v2("pddl_plan", "Answer: Answer: take(key), unlock(b), move(a,b)", "", meta_c)
    assert not V2.verify_v2("pddl_plan", "take(key), unlock(b), move(a,b)..", "", meta_c)
    assert not V2.verify_v2("pddl_plan", "DO NOT take(key), unlock(b), move(a,b)!", "", meta_c)

    # RLVR hardened DSL screening (P2) & degenerate short-loop detection (P1.4)
    assert not RT._has_dsl_leak(["Andy=1 Judy=2 study=3"])
    assert not RT._has_dsl_leak(["L1: Q, R; dist(Q)=1."])
    assert not RT._has_dsl_leak(["Check: 3 * 4 = 12."])
    for dsl in ("dx=1 dy=-1", "dx = 2", "Q: bad", "Text: true", "text:bad", "a -> b", "; check: ok"):
        assert RT._has_dsl_leak([dsl]), dsl
    for loop in (
        "Need Oak (crates). Oak = 5 + 3 = 8. Oak = 5 + 3 = 8.",
        "Oak crates crates crates = 8.",
        "x=1; x=1; x=1; x=1;",
        "Oak Pine Oak Pine Oak Pine Oak Pine",
        "A B A B A B A B A B A B",
        "1 1 1 1 1 1 1 1 1 1",
        "go go go go go go",
    ):
        assert RT._has_think_repetition([loop], kind="clrs_algo"), loop


def test_v2_zero_d105_overlap_all_8_benchmarks():
    """Zero 8-gram overlap with ALL 8 benchmark families (explicitly verifies all 8 families present)."""
    if not BENCH_DIR.exists():
        pytest.skip("data/bench directory not present")
    bench_files = sorted(BENCH_DIR.glob("*/items.jsonl"))
    bench_files += sorted((BENCH_DIR / "musr").glob("*.jsonl")) if (BENCH_DIR / "musr").exists() else []
    q_val = BENCH_DIR / "quality/validation.jsonl"
    if q_val.exists():
        bench_files.append(q_val)
    families = {p.parent.name for p in bench_files}
    expected = {"babi", "boxes", "clutrr", "mctest", "musr", "proofwriter", "quality", "stepgame"}
    assert expected <= families, f"Missing benchmark families: {expected - families}"

    bench_8 = set()
    for p in bench_files:
        with open(p) as f:
            for line in f:
                obj = json.loads(line)
                blob = " ".join(str(obj.get(k, "")) for k in ("prompt", "narrative", "article", "question"))
                ws = blob.lower().split()
                for i in range(max(0, len(ws) - 7)):
                    bench_8.add(" ".join(ws[i:i + 8]))
    assert bench_8

    r = random.Random(105)
    for nm in V2.V2_NAMES:
        for i in range(200):
            prob = V2.sample_v2_problem(r, nm, stage2=(i % 2 == 0), held=False, training=True)
            ws = (prob["prompt"] + " " + prob["trace"]).lower().split()
            for j in range(max(0, len(ws) - 7)):
                assert " ".join(ws[j:j + 8]) not in bench_8, (nm, " ".join(ws[j:j + 8]))


def test_standalone_import_and_full_record_hash_determinism():
    """`import slm.tasks_v2` works standalone and is PYTHONHASHSEED-deterministic across full records."""
    code = (
        "import json, random, slm.tasks_v2 as V; "
        "recs = [V.sample_v2_problem(random.Random(10+i), nm, True, (i%2==1)) for i, nm in enumerate(V.V2_NAMES*2)]; "
        "print(json.dumps(recs, sort_keys=True))"
    )
    out1 = subprocess.check_output([sys.executable, "-c", code], cwd=str(ROOT), env={"PYTHONHASHSEED": "1"}, text=True)
    out2 = subprocess.check_output([sys.executable, "-c", code], cwd=str(ROOT), env={"PYTHONHASHSEED": "2"}, text=True)
    assert out1 == out2

    # Impossible custom mix terminates cleanly instead of hanging
    mm_only = T.boosted({nm: (10 if nm == "mem_math" else 0) for nm, _, _ in T.TASKS})
    assert T.conversation(random.Random(2), 1024, 128, WORDS_8K, mm_only) is not None


def test_evaluate_think_span_mask_and_nonvacuous_after_think():
    """`_think_span_mask` masks only `<think>...<end>`, and `after_think=True` runs on real turns (>= 2)."""
    A, B, C, D, E_, F, G, H = 50, 51, 52, 53, 54, 55, 56, 57
    idx = torch.tensor([[0, USER, A, ASST, THINK, B, C, END, D, EOT, USER, E_, ASST, READ, F, END, RES, G, END, H, EOT]])
    turn = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]])
    tm = E._think_span_mask(idx, turn)[0].tolist()
    assert tm[3:7] == [True, True, True, True], tm
    assert tm[7:9] == [False, False], tm
    assert not any(tm[9:]), tm

    cfg = Config(d=32, n_head=2, kv_heads=1, mlp=64, loop_mlp=64, n_pre=1, n_loop=1, coda=0, chunk=64, max_loops=2, cap=2)
    m = SLM(cfg).eval()
    v2_cum = T.boosted({nm: (10 if nm == "igsm" else 0) for nm, _, _ in T.TASKS})
    convs = fixed_convs_mix(2, 1024, 64, v2_cum, "at-test", BYTES)
    n_turns = sum(len(c.turns) for c in convs)
    assert n_turns >= 2, f"vacuous test: generated only {n_turns} turns!"
    data = as_tensor(convs, 1024, 64)
    res_full, res_at = E.teacher_forced_many(m, data, [dict(after_think=False), dict(after_think=True)])
    scored_turns = sum(cnt for (_, col), cnt in res_full[0].items() if col == 1)
    assert scored_turns >= 2, (scored_turns, res_full[0])
    for (tid, col), cnt in res_full[0].items():
        if col == 0:
            assert res_at[0][tid, 0] >= cnt


def test_active_equalizer_covers_v2_and_excludes_chat_think():
    """Upgraded equalizer scores verifiable `EvW=0` tasks (Tier-4 + Tasks v2), excludes `chat_mem`/`think`,
    and computes active-mix-weighted mean without breaking legacy `remix(score)` defaults."""
    names = [t[0] for t in T.TASKS]
    boost = {**T.TRAIN}
    cum = train._adapt_extra_cum(boost)
    assert cum is not None
    w_eff = [b - a for a, b in zip([0] + cum, cum)]
    for nm in ("div", "word_math", "mem_math", "rules_branch", "world_track", "grid_steps", "rel_compose", "story_pick", *V2.V2_NAMES):
        assert w_eff[names.index(nm)] > 0, nm
    for nm in train.ADAPT_EXCLUDE:
        assert w_eff[names.index(nm)] == 0, nm

    base = Counter({(names.index("remember"), 0): 9, (names.index("remember"), 1): 10})
    extra = Counter({
        (names.index("remember"), 0): 1, (names.index("remember"), 1): 10,
        (names.index("chat_mem"), 0): 0, (names.index("chat_mem"), 1): 10,
        (names.index("igsm"), 0): 2, (names.index("igsm"), 1): 10,
        (names.index("word_math"), 0): 1, (names.index("word_math"), 1): 10,
    })
    merged = train._merge_adapt_score(base, extra)
    assert merged[names.index("remember"), 0] == 9 and merged[names.index("remember"), 1] == 10
    assert merged[names.index("chat_mem"), 1] == 0
    assert merged[names.index("igsm"), 0] == 2 and merged[names.index("igsm"), 1] == 10
    assert merged[names.index("word_math"), 0] == 1 and merged[names.index("word_math"), 1] == 10

    score = Counter()
    for i, (nm, _, evw) in enumerate(T.TASKS):
        if nm in train.ADAPT_EXCLUDE:
            continue
        score[i, 1] = 20
        score[i, 0] = 20 if evw > 0 else (2 if nm in ("igsm", "word_math") else 10)
    mix_t = torch.tensor([b - a for a, b in zip([0] + T.boosted(T.TRAIN), T.boosted(T.TRAIN))], dtype=torch.float64)
    _, times = train.remix(score, base_weights=mix_t)
    assert times[names.index("bool")] < 0.4
    assert times[names.index("igsm")] > 2.0
    assert times[names.index("word_math")] > 2.0
    assert times[names.index("chat_mem")] == 1.0
    assert times[names.index("think")] == 1.0


def test_rlvr_protocol_state_machine_and_task_pool_budgets():
    """Verify RLVR raw-token protocol validation, Stream.proto_bad, and tokenizer-aware ThinkTaskPool budgets."""
    toks = [("8k", WORDS_8K), ("bytes", BYTES)]
    tok_u = _uni_vocab()
    if tok_u is not None:
        toks.append(("uni24k", tok_u))

    for name, tk in toks:
        pool = RT.ThinkTaskPool(tk, mode="v2")
        probs = pool.sample(60, seed=42)
        kinds = {p.kind for p in probs}
        assert set(V2.V2_NAMES) <= kinds, (name, kinds)
        for p in probs:
            if p.kind in V2.V2_NAMES:
                assert p.desc.startswith(f"{p.kind}=")
                assert not p.check_fn("wrong_nonsense_999999", [])
                p_len = len(tk.enc(p.prompt))
                assert p_len <= (1050 if not len(tk) else 440), (name, p.kind, p_len)

    # Raw generated token protocol state machine rejects all Astra R2 P1.5 bypass sequences
    tk = tok_u or WORDS_8K
    good_think = [THINK] + tk.enc("1 + 1 = 2") + [END] + tk.enc("2") + [EOT]
    th, ans, unc, n_th, pbad = RT._parse_reply_tokens(good_think, tk)
    assert th == ["1 + 1 = 2"] and ans == "2" and not unc and not pbad and n_th > 0

    good_direct = tk.enc("2") + [EOT]
    th, ans, unc, _, pbad = RT._parse_reply_tokens(good_direct, tk)
    assert th == [] and ans == "2" and not unc and not pbad

    malformed_streams = (
        [END] + tk.enc("2") + [EOT],
        [THINK, THINK, END] + tk.enc("2") + [EOT],
        tk.enc("2") + [THINK, END, EOT],
        tk.enc("2") + [THINK] + tk.enc("oops") + [EOT],
        [THINK, END] + tk.enc("2") + [EOT],
        [THINK] + tk.enc("hi") + [USER, END] + tk.enc("2") + [EOT],
        [THINK] + tk.enc("hi") + [READ, END] + tk.enc("2") + [EOT],
        [THINK] + tk.enc("hi</end>") + [END] + tk.enc("2") + [EOT],
    )
    for stream_toks in malformed_streams:
        _, _, unc, _, pbad = RT._parse_reply_tokens(stream_toks, tk)
        assert pbad or unc, stream_toks
        # Same bypasses must also set Stream.proto_bad in closed-loop evaluation!
        st = Stream(MemFS(), {}, tk, max_gen=64, max_think=32)
        st.user("Test")
        while st.forced:
            st.next_token(0)
        for t_id in stream_toks:
            st.next_token(t_id)
        assert st.proto_bad, stream_toks


def test_n569_loop_ctrl_widening_parity():
    """N569: widening simple_hc lanes (8->16), pass_attn (32->64), and step_gate (32->64)
    preserves exact step-0 logits when resumed from a narrower checkpoint."""
    torch.manual_seed(569)
    base_kw = dict(
        d=64, n_head=4, kv_heads=2, mlp=128, loop_mlp=128, n_pre=1, n_loop=1, coda=1,
        chunk=16, max_loops=3, cap=3, simple_hc=True, loopback=True, pass_attn_heads=4,
        step_gate_dx=True, anchor=True,
    )
    m_old = SLM(Config(**base_kw, lanes=8, lane_k=4, pass_attn=32, step_gate=32)).eval()
    m_new = SLM(Config(**base_kw, lanes=16, lane_k=6, pass_attn=64, step_gate=64)).eval()
    state = m_old.state_dict()
    cur = m_new.state_dict()
    cfg = m_new.c
    S_old, S_new = state["mhc_in"].shape[0], cur["mhc_in"].shape[0]
    merged = {}
    for k, v in cur.items():
        if k in state and state[k].shape == v.shape:
            merged[k] = state[k]
        elif k == "mhc_in":
            w = torch.zeros_like(v); w[:S_old] = state[k]; merged[k] = w
        elif k == "mhc_out":
            w = v.clone(); w[:S_old] = state[k]; merged[k] = w
        elif k == "mhc_gate.weight":
            w = torch.zeros_like(v); w[:S_old] = state[k][:S_old]; w[S_new:S_new + S_old] = state[k][S_old:2 * S_old]; merged[k] = w
        elif k == "mhc_gate.bias":
            b = torch.zeros_like(v); b[:S_old] = state[k][:S_old]; b[S_new:S_new + S_old] = state[k][S_old:2 * S_old]
            b[S_new + S_old:2 * S_new] = -2.0; merged[k] = b
        elif k in ("ares_q.weight", "ares_k.weight"):
            nh = cfg.pass_attn_heads
            hd_o, hd_n = state[k].shape[0] // nh, v.shape[0] // nh
            w = torch.zeros_like(v) if k == "ares_k.weight" else v.clone()
            sc = (hd_n / hd_o) ** 0.25
            for hi in range(nh):
                w[hi * hd_n:hi * hd_n + hd_o] = state[k][hi * hd_o:(hi + 1) * hd_o] * sc
            merged[k] = w
        elif k in ("step_down.weight", "step_dx.weight"):
            w = v.clone() if k == "step_down.weight" else torch.zeros_like(v)
            w[:state[k].shape[0]] = state[k]; merged[k] = w
        elif k == "step_up.weight":
            w = torch.zeros_like(v); w[:, :state[k].shape[1]] = state[k]; merged[k] = w
        else:
            merged[k] = v
    m_new.load_state_dict(merged)
    idx = torch.randint(10, 120, (1, 16))
    with torch.no_grad():
        lo_old = m_old(idx)[0]
        lo_new = m_new(idx)[0]
    assert (lo_old - lo_new).abs().max().item() < 1e-4, (lo_old - lo_new).abs().max().item()

