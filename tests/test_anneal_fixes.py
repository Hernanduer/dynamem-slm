"""Tests for fresh-anneal fixes:
1. Dynamic task balancing (`train.remix`) immune to ack-diversity phrasing variance (`remember`, tool acks).
2. `evaluate._ack_tail_mask` masks ONLY stochastic closing acks after `<write|append>...<end><res>...<end>`
   while grading 100% of deterministic tool calls and non-writing `sum` numeric answers.
3. `slm.sheet_loads.gen_turn0_miss_stop_conv` & bounded `_retry_steps` preserve every `sheet_conv`/`Scan`
   invariant, emit Turn-0 miss->stop + miss->fallback + 0-load restraint, and never emit duplicate slugs.
4. `slm.harness.Stream` returns `already tried` on duplicate failed loads and sets `block_ops` after 3 misses.
"""
from collections import Counter
import random

import torch

import evaluate
import train
from slm.data import Scan, as_tensor, fixed_convs_mix
from slm.harness import MemFS, Stream
from slm.sheet_loads import _alt_retry_slugs, _retry_steps, gen_turn0_miss_stop_conv
from slm.tasks import Conv, KINDS, TASKS, TRAIN, Turn, boosted, sheet_conv
from slm.tok import APPEND, BOS, BYTES, END, EOT, ERR, LOAD, OPS, RES, WRITE


def test_remix_excludes_remember_and_prevents_hijack():
    names = [t[0] for t in TASKS]
    idx_rem = names.index("remember")
    idx_igsm = names.index("igsm")
    idx_write = names.index("write")
    idx_add = names.index("add")

    score = Counter()
    # remember gets 0/200 (100% fake ack error), write & add are 98/100, igsm is 40/100
    score[KINDS.index("remember"), 0] = 0
    score[KINDS.index("remember"), 1] = 200
    score[KINDS.index("write"), 0] = 98
    score[KINDS.index("write"), 1] = 100
    score[KINDS.index("add"), 0] = 98
    score[KINDS.index("add"), 1] = 100
    score[KINDS.index("igsm"), 0] = 40
    score[KINDS.index("igsm"), 1] = 100

    base_w = torch.tensor([float(TRAIN.get(t[0], 1)) for t in TASKS], dtype=torch.float64)
    _, times = train.remix(score, hi=3.0, base_weights=base_w)
    assert times[idx_rem].item() == 1.0, f"remember must stay pinned at 1.0, got {times[idx_rem].item()}"
    assert times[idx_igsm].item() > 1.5, f"genuinely hard igsm must get boosted, got {times[idx_igsm].item()}"
    assert times[idx_write].item() < 0.4 and times[idx_add].item() < 0.4


def test_ack_tail_mask_exact_boundaries():
    w = {name: 0 for name, _, _ in TASKS}
    for nm in ("write", "append", "copy", "xform", "sum", "cond", "concat", "evalto", "remember", "recall_write"):
        w[nm] = 10
    convs = fixed_convs_mix(12, 1024, 512, boosted(w), "ack-mask-test", BYTES)
    conv_t, _, _ = as_tensor(convs, 1024, 512)
    idx, mask, tid, turn = conv_t[:, :4].unbind(1)
    am = evaluate._ack_tail_mask(idx, turn, tid)
    assert am.any(), "expected at least one masked file-tool closing ack"

    # Verify invariants on every row & turn
    idx_l = idx.tolist()
    am_l = am.tolist()
    turn_l = turn.tolist()
    tid_l = tid.tolist()
    non_write_sum_seen = 0
    write_ack_seen = 0
    for bi in range(len(idx_l)):
        row, arow, trow, idrow = idx_l[bi], am_l[bi], turn_l[bi], tid_l[bi]
        T = len(row)
        j = 1
        while j < T:
            tr = trow[j]
            if tr <= 0:
                j += 1
                continue
            s = j
            while j < T and trow[j] == tr:
                j += 1
            e = j
            nm = KINDS[idrow[s]].split("/")[0]
            # Never mask any tool-call token (<write>, <append>, <read>, etc.) or its args before RES..END
            last_op = -1
            last_op_pos = -1
            for p in range(s, e):
                if row[p] in OPS:
                    last_op = row[p]
                    last_op_pos = p
            if nm == "sum" and last_op not in (WRITE, APPEND):
                non_write_sum_seen += 1
                assert not any(arow[p - 1] for p in range(s, e)), "non-writing sum answer must NOT be masked"
            elif nm in evaluate._TOOL_ACK_NAMES and last_op in (WRITE, APPEND):
                # Nothing up through last_op_pos..first END after last_op_pos may be masked
                p = last_op_pos
                while p < e and row[p] != END:
                    assert not arow[p - 1], f"tool call token at {p} in {nm} was masked!"
                    p += 1
                if p < e:
                    assert not arow[p - 1], f"tool call END at {p} in {nm} was masked!"
                # Tokens after RES..END must be masked
                while p < e and row[p] != RES:
                    p += 1
                if p < e:
                    while p < e and row[p] != END:
                        p += 1
                    if p + 1 < e:
                        write_ack_seen += 1
                        assert arow[p], f"closing ack token after RES..END in {nm} should be masked"
    assert write_ack_seen >= 10, f"expected >=10 write-ack turns checked, got {write_ack_seen}"
    assert non_write_sum_seen >= 1, "expected at least one non-writing sum turn verified unmasked"


def test_sheet_loads_turn0_miss_stop_and_bounded_retries():
    r = random.Random(12345)
    # 1. Bounded retry slugs: <=1 candidate, never equal to slug or slug_slug
    for slug in ("rainbow", "divide", "alder_harbor", "new_york_city", "mars"):
        cands = _alt_retry_slugs(r, slug)
        assert len(cands) <= 1
        for bad_s, _ in cands:
            assert bad_s != slug and bad_s != f"{slug}_{slug}"
        steps = _retry_steps(r, slug.replace("_", " "), slug, None, "Found it.")
        errs = [st[1] for st in steps if st[0] == "load_err"]
        assert len(errs) <= 1 and slug not in errs

    # 2. Turn-0 miss-stop conversations preserve all sheet_conv/Scan invariants and hit all 3 subkinds
    subkinds = Counter()
    tid_l, tid_a, tid_m = KINDS.index("lookup"), KINDS.index("lookup/again"), KINDS.index("lookup/miss")
    convs = []
    for _ in range(60):
        c, sk = gen_turn0_miss_stop_conv(r, 1024, 512, BYTES, None, tid_l, tid_a, tid_m, Turn, Conv)
        subkinds[sk] += 1
        assert 1 <= len(c.loads) <= 2
        ids = [BOS] + [tok_i for turn in c.turns for tok_i in turn.toks]
        for slug, pos in c.loads.items():
            assert slug in c.sheets
            assert ids[pos] == END and ids[pos + 1] == RES
        # Turn 0 must never repeat a failed slug
        t0 = c.turns[0]
        seen_err_slugs = []
        toks = t0.toks
        i = 0
        while i < len(toks):
            if toks[i] == LOAD:
                j = i + 1
                while j < len(toks) and toks[j] != END:
                    j += 1
                if j + 1 < len(toks) and toks[j + 1] == ERR:
                    s_txt = BYTES.dec(toks[i + 1:j])
                    assert s_txt not in seen_err_slugs, f"duplicate failed slug {s_txt!r} in Turn 0"
                    seen_err_slugs.append(s_txt)
                i = j + 1
            else:
                i += 1
        assert len(seen_err_slugs) <= 2
        convs.append(c)

    assert subkinds["turn0_miss_refuse"] >= 10
    assert subkinds["turn0_miss_fallback"] >= 10
    assert subkinds["turn0_direct_noload"] >= 5

    # Verify full tensor packing & Scan pass cleanly
    conv_t, sheets_t, load_at_t = as_tensor(convs[:8], 1024, 512)
    scan = Scan(512, None, False, None, torch.ones(len(KINDS), dtype=torch.bool))
    got = scan(conv_t, sheets_t, load_at_t)
    assert got["sheet"] and len(got["held"]) > 0

    # Also sample via sheet_conv directly
    for i in range(25):
        c = sheet_conv(random.Random(900 + i), 1024, 512, BYTES)
        assert 1 <= len(c.loads) <= 2


def test_harness_duplicate_load_and_miss_streak_blocks_ops():
    s = Stream(MemFS(), sets={"valid": torch.zeros(1)}, tok=BYTES, max_calls=6)
    s.user("What is rainbow?")
    assert not s.block_ops

    def feed_load(name):
        # Drain queued prompt/res tokens first
        while s.forced:
            s.next_token(0)
        s.next_token(LOAD)
        for t in BYTES.enc(name):
            s.next_token(t)
        s.next_token(END)
        # Read forced <res|err>...<end>
        resp = []
        while s.forced:
            resp.append(s.next_token(0))
        return resp

    r1 = feed_load("rainbow")
    assert r1[0] == ERR and BYTES.dec(r1[1:-1]) == "no set"
    assert s._miss_streak == 1 and not s.block_ops

    # Duplicate failed slug -> distinct "already tried" error
    r2 = feed_load("rainbow")
    assert r2[0] == ERR and BYTES.dec(r2[1:-1]) == "already tried"
    assert s._miss_streak == 2 and not s.block_ops

    # 3rd consecutive miss -> block_ops becomes True so run() masks OPS instead of looping/truncating blank
    r3 = feed_load("rainbow_info")
    assert r3[0] == ERR and BYTES.dec(r3[1:-1]) == "no set"
    assert s._miss_streak == 3 and s.block_ops

    # New user turn resets state cleanly
    s.user("Now check valid.")
    assert not s.block_ops and s._miss_streak == 0 and not s._failed_loads

    # Successful load resets miss streak
    feed_load("missing_a")
    feed_load("missing_b")
    assert s._miss_streak == 2
    r_ok = feed_load("valid")
    assert r_ok[0] == RES and s._miss_streak == 0 and not s.block_ops
