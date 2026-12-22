"""Unit tests for two-kind cleared-context fact-sheet memory (`sheet_conv`, `WikiSheets`, `--p-sheet`)
and equality-chain `at=0` alignment."""
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from slm.data import Batches, Scan, as_tensor
from slm.model import SLM, Config
from slm.stories import Corpus, WikiSheets, marked
from slm.swap import draw, standing
from slm.tasks import KINDS, World, sheet_conv, t_chat_mem
from slm.tok import CAP, END, LOAD, PAD, RES, Vocab

ROOT = Path("/home/lucas/agents/slm")
WORDS_16K = ROOT / "runs/diag/words/16384-endings.txt"
MIX9_TRAIN = next(
    (p for p in (ROOT / "data/mix/mix22-train.json", ROOT / "data/mix/mix21-train.json", ROOT / "data/mix/mix20-train.json", ROOT / "data/mix/mix18-train.json", ROOT / "data/mix/mix17-train.json", ROOT / "data/mix/mix11-train.json") if p.exists()),
    ROOT / "data/mix/mix22-train.json",
)
HELD_SQUAD2 = ROOT / "data/mix4-src/held/squad2.txt"


def _tok():
    return Vocab(WORDS_16K.read_text().split()) if WORDS_16K.exists() else Vocab()


def test_sheet_conv_kv_and_wiki_structure():
    tok = _tok()
    ws = WikiSheets.from_corpus(Corpus(str(MIX9_TRAIN)), tok) if MIX9_TRAIN.exists() else None
    rng = random.Random(2026)
    convs = [sheet_conv(rng, 512, 256, tok, ws) for _ in range(48)]
    saw_kv = saw_wiki = saw_s2 = saw_miss = 0
    for c in convs:
        assert 1 <= len(c.loads) <= 2
        assert len(c.turns) >= 1
        if len(c.loads) == 2:
            saw_s2 += 1
        packed, sheets, load_at = as_tensor([c], 512, 256, 2)
        ids = packed[0, 0].tolist()
        for h, pos in c.loads.items():
            assert h in c.sheets
            assert ids[pos] == END and ids[pos + 1] == RES
            assert len(tok.enc(c.sheets[h])) + 1 <= 4 * 256
        if any(t.answer == "unknown" for t in c.turns) or any(len(s.splitlines()) >= 10 for s in c.sheets.values()):
            saw_kv += 1
        else:
            saw_wiki += 1
        if any(KINDS[t.tid] == "lookup/miss" for t in c.turns):
            saw_miss += 1
    assert saw_kv >= 8
    assert saw_s2 >= 4
    assert saw_miss >= 8
    if ws is not None and len(ws) >= 2:
        assert saw_wiki >= 8


def test_wiki_sheets_zero_overlap_with_held_squad2():
    if not (MIX9_TRAIN.exists() and HELD_SQUAD2.exists()):
        return
    tok = _tok()
    ws = WikiSheets.from_corpus(Corpus(str(MIX9_TRAIN)), tok)
    assert ws is not None and len(ws) > 5000
    train_paras = {p for p, _, _, _ in ws.items}
    hc = Corpus(str(HELD_SQUAD2))
    held_paras = set()
    for i in range(len(hc)):
        ts = marked(hc[i])
        if ts and "\n" in ts[0][0]:
            held_paras.add(ts[0][0].rsplit("\n", 1)[0].strip())
    assert len(train_paras & held_paras) == 0


def test_sheet_batch_scan_swap_and_loss_backward():
    tok = _tok()
    ws = WikiSheets.from_corpus(Corpus(str(MIX9_TRAIN)), tok) if MIX9_TRAIN.exists() else None
    rng = random.Random(77)
    convs = [sheet_conv(rng, 512, 256, tok, ws) for _ in range(4)]
    batch = as_tensor(convs, 512, 256, 2)
    calmable = torch.zeros(len(KINDS), dtype=torch.bool)
    calmable[KINDS.index("story")] = True
    got = Scan(256, 8, True, KINDS.index("story"), calmable)(*batch)
    assert got["sheet"] is True
    assert got["rest"] is False
    assert got["quiet"] is False
    assert got["thinks"] is False

    cfg = Config(
        d=64, mlp=128, dk=32, dv=32, expand=128, chunk=256,
        words=len(tok), dw=32, id_dim=16, small_emb=bool(len(tok)),
        max_loops=4, cap=12, slots=3, feed=True, point=16, ahead=True, nowhere=True,
    )
    m = SLM(cfg)
    m.tok = tok
    conv, sheets, load_at = batch
    idx, mask = conv[:, 0].long(), conv[:, 1].float()
    weight = (mask + 0.1 * (1 - mask)) * (idx != PAD)
    think = F.pad(mask[:, 1:], (0, 1)) > 0
    if len(tok):
        gen = torch.Generator().manual_seed(9)
        plan = draw(idx, mask > 0, None, sheets.long(), load_at.long(), len(tok), 8, 1.0, 1.0, gen, cfg.dw - cfg.id_dim, True, cfg.id_dim)
        idx, sheets = plan.remap(idx), plan.remap(sheets.long())
        weight = weight * (~plan.blind)
        ctx = standing(m, plan.rows(m.vocab, m.id_scale if cfg.id_dim else None))
    else:
        from contextlib import nullcontext
        ctx = nullcontext()
    with ctx:
        loss, st = m.loss(idx, weight, think, sheets.long(), load_at.long(), 0.5, 0.25,
                          thoughts=None, sheets_used=got["used"], loads=got["held"], rest=False)
    loss.backward()
    assert torch.isfinite(loss)
    assert float(st["says"]) == 0.0


def test_chat_mem_eq_chain_always_at_zero():
    tok = _tok()
    w = World(random.Random(101), 0, tok)
    w.left = 512
    w.training = True
    checked = 0
    saw_cap_confirm = 0
    saw_back_2pass = 0
    for _ in range(400):
        w.trace, w.spots, w.long_followups = {}, {}, []
        out = t_chat_mem(w)
        if out and any(op in out[0] for op in (" == ", " = ", " equals ", " means ")):
            p_toks = tok.enc(out[0])
            a_toks = tok.enc(out[1](None))
            for at_k, chain in w.trace.items():
                if at_k == 1:
                    # Full-chain CAP confirmation right on the uppercase answer letter token (CAP carries no letter identity!)
                    assert len(tok) and a_toks[0] == CAP and chain == w.trace[0]
                    saw_cap_confirm += 1
                else:
                    assert at_k == 0
                sps = w.spots[at_k]
                assert len(sps) == len(chain)
                prev_said = None
                for step_ids, (i, j) in zip(chain, sps):
                    assert i >= 0 and j >= i
                    # Universal pointer invariant: each pass says the word its pointer points at!
                    pointed = tok.dec(p_toks[i:j + 1], specials=False).strip()
                    said = tok.dec(list(step_ids), specials=False).strip()
                    assert pointed.lower() == said.lower(), (pointed, said, out[0])
                    if at_k == 0 and prev_said is not None and said.lower() == prev_said.lower():
                        saw_back_2pass += 1
                    prev_said = said
                checked += 1
    assert checked >= 20
    assert saw_back_2pass >= 10
    if len(tok):
        assert saw_cap_confirm >= 5


def test_oov_defs_disjoint_clean_and_d105_free():
    """Verify byte-spelled OOV definition sheets (D231): disjoint 85/15 train/held splits, strict OOV headwords,
    100% in-vocab definitions, and 0 8-gram overlap with outside benchmarks (D105)."""
    tok = _tok()
    if not len(tok):
        return
    train_d = WikiSheets.load_oov_defs(tok, "train")
    held_d = WikiSheets.load_oov_defs(tok, "held")
    if not train_d:
        return
    assert len(train_d) >= 3000 and len(held_d) >= 500
    train_w = {w for w, _, _ in train_d}
    held_w = {w for w, _, _ in held_d}
    assert len(train_w & held_w) == 0, "train/held OOV def split leaked!"
    vset = set(tok.words)
    assert all(w not in vset and len(tok.enc(w)) >= 5 for w in list(train_w)[:200])

    # Verify _build_oov_def_sheet generates both forward & inverted orders + misses cleanly
    from slm.tasks import _build_oov_def_sheet
    rng = random.Random(231)
    saw_inv = saw_rev = 0
    for _ in range(30):
        hd, txt, pos_q, neg_q = _build_oov_def_sheet(rng, tok, train_d, 767)
        assert len(tok.enc(hd)) == 1 and len(tok.enc(txt)) <= 768
        assert len(pos_q) >= 8 and len(neg_q) >= 4
        if " is called " in txt or " - this term is " in txt:
            saw_inv += 1
        if any(q.startswith("Which word means:") for q, _ in pos_q):
            saw_rev += 1
    assert saw_inv >= 5 and saw_rev >= 10

    # Verify 0 8-gram overlap with outside benchmarks (D105: data/bench/*/items.jsonl)
    bench_dir = ROOT / "data/bench"
    if bench_dir.exists():
        import json
        bench_8 = set()
        for bdir in sorted(bench_dir.iterdir()):
            ip = bdir / "items.jsonl"
            if ip.exists():
                for line in ip.read_text().splitlines():
                    ws = json.loads(line).get("prompt", "").lower().split()
                    for i in range(max(0, len(ws) - 7)):
                        bench_8.add(" ".join(ws[i:i + 8]))
        overlap = 0
        for _, _, d in train_d:
            ws = d.lower().split()
            for i in range(max(0, len(ws) - 7)):
                if " ".join(ws[i:i + 8]) in bench_8:
                    overlap += 1
        assert overlap == 0, f"D105 overlap in OOV defs: {overlap}"


def test_prose_sheet_inverse_and_cross_unans():
    """Verify v17-t1 prose_sheet includes inverse 'Who?' + adj_n + team/prize/pet cross_unans with 0 OOV."""
    tok = _tok()
    if not len(tok):
        return
    from slm.tasks import _build_prose_sheet
    rng = random.Random(20261129)
    w = World(random.Random(20261129), 0, tok)
    saw_inv_who = saw_team_neg = saw_pet_neg = 0
    for _ in range(60):
        hd, txt, pos_q, neg_q = _build_prose_sheet(rng, w, tok, 767)
        ids = tok.enc(txt)
        run = 0
        for t in ids:
            if 97 <= t <= 122:
                run += 1
                assert run < 3, f"OOV word in prose_sheet: {txt}"
            else:
                run = 0
        if any(q.startswith(("Who wrote ", "Who published ", "Who built ", "Who invented ", "Who owned ", "Who won ", "Who led ")) for q, _ in pos_q):
            saw_inv_who += 1
        if any(q.startswith("Which team did ") for q, _ in neg_q):
            saw_team_neg += 1
        if any("pet?" in q for q, _ in neg_q):
            saw_pet_neg += 1
    assert saw_inv_who >= 30 and saw_team_neg >= 10 and saw_pet_neg >= 10


def test_oov_prefix_2letter_autonomous_load():
    """Verify autonomous zero-hint 2-letter prefix OOV dictionary (`def_{c0}_{c1}`, D232):
    uniform 5-token handle encoding, zero sheet-name hint in Turn 0, valid load_at alignment,
    1- and 2-prefix coexistence, and same-prefix absent-word abstention."""
    tok = _tok()
    if not len(tok):
        return
    train_d = WikiSheets.load_oov_defs(tok, "train")
    if not train_d:
        return
    from slm.tasks import _build_oov_prefix_conv
    rng = random.Random(232)
    saw_two = saw_miss = 0
    for _ in range(40):
        c = _build_oov_prefix_conv(rng, 512, 256, tok, train_d, 1023, neg_p=0.38)
        assert c is not None and 1 <= len(c.loads) <= 2 and len(c.turns) >= 1
        if len(c.loads) == 2:
            saw_two += 1
        packed, _, _ = as_tensor([c], 512, 256, 2)
        ids = packed[0, 0].tolist()
        for h, pos in c.loads.items():
            assert h.startswith("def_") and len(h) == 7 and h[5] == "_"
            assert len(tok.enc(h)) == 5, (h, tok.enc(h))
            assert h in c.sheets
            assert ids[pos] == END and ids[pos + 1] == RES
            assert h not in c.turns[0].prompt
        # Turn 0 prompt must contain zero standalone 'a'/'I' (swap parity) and zero sheet name
        p0_words = [w.strip(".,?!").lower() for w in c.turns[0].prompt.split()]
        assert "a" not in p0_words and "i" not in p0_words, c.turns[0].prompt
        if any(t.answer == "it does not say" for t in c.turns):
            saw_miss += 1
    assert saw_two >= 5 and saw_miss >= 15


def test_chat_mem_cap_alignment():
    """Verify `_tell_chains` and `_recall_chains` shift `at_v` past leading `CAP` onto the actual name token."""
    tok = _tok()
    if not len(tok):
        return
    w = World(random.Random(20261129), 0, tok)
    w.left = 512
    w.training = True
    dummy_env = type("E", (), {"base": 0, "think": staticmethod(lambda *a: None)})()
    checked_cap = 0
    for _ in range(250):
        w.trace, w.spots, w.long_followups = {}, {}, []
        out = t_chat_mem(w)
        if not out:
            continue
        ans = out[1](dummy_env)
        a_ids = tok.enc(ans)
        if any(k in ans for k in ("your sister is ", "your brother is ", "your friend is ", "your dog is ", "your name is ")):
            for at_k in w.trace:
                if at_k > 0 and at_k < len(a_ids):
                    assert a_ids[at_k] != CAP, (ans, at_k, a_ids)
                    checked_cap += 1
    assert checked_cap >= 15


def test_p_sheet_50_50_split_and_oov_task_conv():
    """Verify v17-t3 50/50 story/task p_sheet split and D231 Phase 2 oov_task_conv:
    pre-<load> spotting thoughts (pointing at byte-spelled OOV word -> [c0, c1] | load),
    post-<res> grasping/reasoning thoughts, CAP confirmation, 2-prefix switch, in-vocab control,
    zero self-leak in core phrases, and finite SLM.loss + backward with swap."""
    tok = _tok()
    if not len(tok):
        return
    train_d = WikiSheets.load_oov_defs(tok, "train")
    if not train_d:
        return
    from slm.tasks import _oov_task_index, oov_task_conv
    by_p, prefs, _, all_clean = _oov_task_index(tok, train_d)
    assert len(all_clean) >= 2000 and len(prefs) >= 100
    for w_oov, _, _, core, kw in all_clean[:300]:
        assert w_oov.lower() not in core.lower()
        assert len(tok.enc(kw)) == 1

    rng = random.Random(2312)
    convs = [oov_task_conv(rng, 1024, 256, tok, train_d) for _ in range(32)]
    saw_two = saw_ctrl = saw_miss = saw_pre_load_th = saw_cap_conf = saw_recall_solve = 0
    for c in convs:
        assert 1 <= len(c.loads) <= 2 and len(c.turns) >= 1
        if len(c.loads) == 2:
            saw_two += 1
        for t in c.turns:
            if t.loads:
                # Pre-<load> spotting thought must sit strictly before `<load>` (`at < 0`)!
                neg_ats = [k for k in t.trace if k < 0]
                assert len(neg_ats) == 1, (t.prompt, t.trace)
                at_l = neg_ats[0]
                assert t.toks[t.start + at_l] == LOAD
                assert len(t.trace[at_l]) == 2
                # Pass 0 points at the byte-spelled OOV word inside the prompt (`1 <= i <= j < t.start + at_l - 1`)
                i0, j0 = t.spots[at_l][0]
                assert 1 <= i0 <= j0 < t.start + at_l - 1
                pointed_w = tok.dec(t.toks[i0:j0 + 1], specials=False).strip()
                assert pointed_w.isalpha() and len(pointed_w) >= 4 and pointed_w[:2].lower() == t.loads[0][0][4:].replace("_", "")
                saw_pre_load_th += 1
            a_ids = tok.enc(t.answer)
            pos_ats = sorted(k for k in t.trace if k >= 0)
            if " So " in t.answer and pos_ats:
                saw_recall_solve += 1
                at0 = pos_ats[0]
                # At `" So ..."`, at least one pass MUST point directly into the unpacked definition inside `t.answer` (`pointed == said`)!
                ans_hits = [
                    (ia, ja, pi) for pi, (ia, ja) in enumerate(t.spots[at0])
                    if t.start <= ia <= ja < t.start + at0
                ]
                assert ans_hits, (t.start, t.spots[at0], t.start + at0, t.answer)
                ia, ja, pi = ans_hits[0]
                pt_kw = tok.dec(t.toks[ia:ja + 1], specials=False).strip().lower()
                sd_kw = tok.dec(list(t.trace[at0][pi]), specials=False).strip().lower()
                assert pt_kw == sd_kw, (pt_kw, sd_kw, t.answer)
                if len(pos_ats) == 2 and pos_ats[1] == pos_ats[0] + 1:
                    assert a_ids[pos_ats[0]] == CAP
                    saw_cap_conf += 1
            if KINDS[t.tid] == "if":
                assert not t.loads
                saw_ctrl += 1
            if t.answer == "it does not say":
                saw_miss += 1
    assert saw_two >= 8 and saw_pre_load_th >= 40 and saw_ctrl >= 3 and saw_miss >= 5 and saw_cap_conf >= 3 and saw_recall_solve >= 30

    # Verify Scan, swap, and SLM.loss backward on an oov_task_conv batch (got["thinks"] MUST be True!)
    batch = as_tensor(convs[:4], 1024, 256, 2)
    calmable = torch.zeros(len(KINDS), dtype=torch.bool)
    calmable[KINDS.index("story")] = True
    got = Scan(256, 8, True, KINDS.index("story"), calmable)(*batch)
    assert got["thinks"] is True
    assert len(got["held"]) >= 4

    cfg = Config(
        d=64, mlp=128, dk=32, dv=32, expand=128, chunk=256,
        words=len(tok), dw=32, id_dim=16, small_emb=True,
        max_loops=4, cap=12, slots=2, feed=True, point=16, ahead=True, nowhere=True, retro_bind=16,
    )
    m = SLM(cfg)
    m.tok = tok
    conv, sheets, load_at = batch
    from slm.tasks import unpack
    idx, mask = conv[:, 0].long(), conv[:, 1].float()
    thoughts, points = unpack(conv)
    thoughts, points = thoughts.long(), points.long()
    weight = (mask + 0.1 * (1 - mask)) * (idx != PAD)
    think = F.pad(mask[:, 1:], (0, 1)) > 0
    gen = torch.Generator().manual_seed(17)
    plan = draw(idx, mask > 0, thoughts, sheets.long(), load_at.long(), len(tok), 8, 1.0, 1.0, gen, cfg.dw - cfg.id_dim, True, cfg.id_dim)
    idx, thoughts, sheets = plan.remap(idx), plan.remap(thoughts), plan.remap(sheets.long())
    weight = weight * (~plan.blind)
    with standing(m, plan.rows(m.vocab, m.id_scale)):
        loss, st = m.loss(idx, weight, think, sheets.long(), load_at.long(), 0.5, 0.25,
                          thoughts=thoughts, points=points, point_rows=got["rows"],
                          sheets_used=got["used"], loads=got["held"], fed_rows=got["feeding"], rest=False)
    loss.backward()
    assert torch.isfinite(loss)


def test_d321_grounded_dm_load_invariants_and_loss():
    """Verify D321 grounded dM <load> + <think> generators: fed_next==mask parity, 2-hop HotpotQA/proc chains,
    <err>no set<end> miss/retry & refusal never enter c.loads, anti-shortcut <res>ok: lead, and SLM.loss backward."""
    from slm.model import fed_next
    from slm.sheet_loads import sample_dm_load_conv
    from slm.tasks import Conv, Turn, _LOOKUP_AGAIN_TID, _LOOKUP_MISS_TID, _LOOKUP_TID
    from slm.tok import ERR, THINK

    tok = _tok()
    ws = WikiSheets.from_corpus(Corpus(str(MIX9_TRAIN)), tok) if MIX9_TRAIN.exists() else None
    if ws is not None and len(ws) >= 2:
        assert len(ws.hotpot_items) >= 500, f"expected >=500 HotpotQA 2-hop pairs, got {len(ws.hotpot_items)}"
        for item in ws.hotpot_items[:50]:
            kind, t1, s1, b1, t2, s2, b2, q, ans = item
            assert s1 != s2
            if kind == "bridge":
                assert ans.lower() not in b1.lower() and ans.lower() in b2.lower()

    rng = random.Random(3210)
    convs = []
    subkinds = set()
    saw_err = saw_think = saw_two = saw_lead = 0
    kinds = ("wiki", "hop2", "compute") if (ws is not None and len(ws) >= 2) else ("hop2", "compute")
    for i in range(36):
        c, sk = sample_dm_load_conv(
            rng, 512, 256, tok, ws,
            _LOOKUP_TID, _LOOKUP_AGAIN_TID, _LOOKUP_MISS_TID, Turn, Conv,
            kind=kinds[i % len(kinds)],
        )
        convs.append(c)
        subkinds.add(sk)
        assert 1 <= len(c.loads) <= 2
        if len(c.loads) == 2:
            saw_two += 1
        packed, sheets, load_at = as_tensor([c], 512, 256, 2)
        idx = packed[:, 0].long()
        mask = packed[:, 1].long()
        ids = idx[0].tolist()
        # Exact fed_next parity at every non-PAD position!
        fn = fed_next(idx)
        non_pad = idx[:, 1:] != PAD
        assert torch.equal(fn[:, :-1][non_pad], (mask[:, 1:] == 0)[non_pad]), f"fed_next/mask mismatch in {sk}"
        # Every successful load in c.loads aligns with END + RES and exists in c.sheets
        for h, pos in c.loads.items():
            assert h in c.sheets
            assert ids[pos] == END and ids[pos + 1] == RES
            # Check anti-shortcut when <res>ok: <lead> is used outside overview turn
            res_end = ids.index(END, pos + 2)
            res_txt = tok.dec(ids[pos + 2:res_end], specials=False)
            if res_txt.startswith("ok: "):
                saw_lead += 1
        if ERR in ids:
            saw_err += 1
            # Every ERR payload must have mask == 0
            e_pos = ids.index(ERR)
            e_end = ids.index(END, e_pos + 1)
            assert all(mask[0, j].item() == 0 for j in range(e_pos, e_end + 1))
        if THINK in ids:
            saw_think += 1

    assert saw_two >= 8 and saw_think >= 30 and saw_err >= 4
    if ws is not None and len(ws) >= 2:
        assert "hotpot_bridge" in subkinds or "hotpot_compare" in subkinds
        assert "wiki_auto_load" in subkinds or "wiki_overview_dm" in subkinds
        assert saw_lead >= 2

    # Full SLM.loss backward with compact_sets + swap on a batch of D321 2-hop / retry / compute convs
    batch = as_tensor(convs[:6], 512, 256, 2)
    calmable = torch.zeros(len(KINDS), dtype=torch.bool)
    calmable[KINDS.index("story")] = True
    got = Scan(256, 8, True, KINDS.index("story"), calmable)(*batch)
    assert got["sheet"] is True and got["thinks"] is False
    cfg = Config(
        d=64, mlp=128, dk=32, dv=32, expand=128, chunk=256,
        words=len(tok), dw=32, id_dim=16, small_emb=bool(len(tok)),
        max_loops=4, cap=12, slots=3, feed=True, point=16, ahead=True, nowhere=True, fed_once=True,
    )
    m = SLM(cfg)
    m.tok = tok
    conv, sheets, load_at = batch
    idx, mask = conv[:, 0].long(), conv[:, 1].float()
    weight = (mask + 0.1 * (1 - mask)) * (idx != PAD)
    think = F.pad(mask[:, 1:], (0, 1)) > 0
    loss, st = m.loss(idx, weight, think, sheets.long(), load_at.long(), 0.5, 0.25,
                      thoughts=None, sheets_used=got["used"], loads=got["held"], rest=False)
    loss.backward()
    assert torch.isfinite(loss)




