"""Held-out Two-Kind Fact-Sheet Memory Probe (D228, R003).

Tests cleared-context recall purely from saved memory sets (`write_set` + `<load>`, ZERO sheet tokens in KV window):
  Kind 1 (`kv_sheet`): Dense structured `"a is b"` sheets of N = 25, 50, 100 facts -> `<load>` -> recall of 12 random
                       facts spread across the sheet + 4 negative miss checks ("unknown"/"it does not say").
  Kind 2 (`wiki_sheet`): Held-out Wikipedia sections (`data/mix4-src/held/squad2.txt`, 589 unseen wiki paragraphs)
                         -> saved via `write_set` -> `<load>` -> multi-question factual recall + unanswerable checks
                         (measured by exact/token-F1 + answer NLL `gNLL`, overlay=True vs overlay=False).

Tests both `sweeps=1` (single-pass online save speed) and `sweeps=4` (offline `/ingest` multi-sweep save).

Usage:
  PYTHONPATH=build/wt-main OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= .venv/bin/python runs/diag/sheet_probe.py CKPT [--dev cpu]
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "build/wt-main") not in sys.path and not Path("slm").is_dir():
    sys.path.insert(0, str(ROOT / "build/wt-main"))

from slm.harness import MemFS, Stream, run as run_harness
from slm.model import load
from slm.stories import Corpus, WikiSheets, marked
from slm.tasks import (
    ANIMALS, ATTRS, CHAT_HOBBIES, CHAT_JOBS, CHAT_SUBJS, COLORS, FOODS, NAMES, PEOPLE,
    T4_ROOMS, T4_ST_ITEMS, T4_ST_PLACES, THINGS, World, _EXTRA_ATTR_NOUNS, pack_sheets,
)
from slm.tok import ASST, BOS, END, EOT, LOAD, PAD, RES, THINK, USER, Vocab


def _norm_txt(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def _squad_norm(s):
    ws = [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ("a", "an", "the")]
    return " ".join(ws)


def _token_f1(pred, gold):
    p, g = _norm_txt(pred).split(), _norm_txt(gold).split()
    if not p or not g:
        return float(p == g)
    common = {}
    for w in p:
        common[w] = common.get(w, 0) + 1
    hit = 0
    for w in g:
        if common.get(w, 0) > 0:
            hit += 1
            common[w] -= 1
    if not hit:
        return 0.0
    prec, rec = hit / len(p), hit / len(g)
    return 2 * prec * rec / (prec + rec)


def _pad_chunk(ids, chunk):
    r = len(ids) % chunk
    return ids + [PAD] * ((chunk - r) % chunk)


def build_kv_cases(tok, n_facts, n_sheets=8, n_ask=10, n_miss=2, seed=42):
    """Build dense N-fact structured `a is b` sheets + cleared-context `<load>` recall/miss conversations."""
    rng = random.Random(seed + n_facts * 31)
    cases = []
    # Pool of distinct entities and clean non-stopword attributes (clean vocab words)
    ents_pool = [w for w in (list(NAMES) + list(PEOPLE) + list(THINGS)) if len(tok.enc(w)) == 1 and w != "unknown"]
    _ban = {"unknown", "nothing", "the", "and", "for", "that", "with", "this", "from", "have", "are", "was", "were",
            "not", "but", "what", "when", "where", "who", "why", "how", "can", "will", "would", "could", "should",
            "they", "them", "their", "there", "here", "then", "than", "into", "over", "about", "after", "before",
            "because", "while", "since", "very", "just", "also", "more", "most", "some", "any", "all", "each", "its",
            "his", "her", "our", "your", "she", "him", "you", "one", "two", "out", "off", "too", "yet", "now", "has", "had"}
    cand_attrs = (
        list(ATTRS) + list(_EXTRA_ATTR_NOUNS) + list(THINGS) + list(FOODS) + list(ANIMALS)
        + list(T4_ST_ITEMS) + list(T4_ST_PLACES) + list(T4_ROOMS)
        + list(CHAT_JOBS) + list(CHAT_HOBBIES) + list(CHAT_SUBJS)
    )
    attrs_pool = list(dict.fromkeys([w for w in cand_attrs
                                     if w in tok and len(tok.enc(w)) == 1 and w.isalpha() and len(w) >= 3 and w not in _ban]))
    for si in range(n_sheets):
        w = World(random.Random(f"sp-kv-{n_facts}-{si}"), 0, tok)
        head = rng.choice(("facts", "notes", "records", "sheet", "roster"))
        facts = []
        used_keys = set()
        # Multi-entity dense table: ~n_facts//3 entities x 3 attrs each (realistic high-key fan-out)
        n_ents = max(4, min(len(ents_pool), n_facts // 3))
        chosen_ents = rng.sample(ents_pool, n_ents)
        for _ in range(n_facts * 6):
            if len(facts) >= n_facts:
                break
            e = rng.choice(chosen_ents)
            a = rng.choice(attrs_pool)
            if (e, a) in used_keys:
                continue
            used_keys.add((e, a))
            v = w.value(a)
            facts.append((e, a, v))
        sheet_txt = "\n".join(f"{e} {a} is {v}" for e, a, v in facts)
        # Pick evenly spaced positive recalls across the whole sheet (early, middle, late!)
        idxs = [int(k * len(facts) / n_ask) for k in range(n_ask)]
        qs = [(f"what is {facts[j][0]} {facts[j][1]}?", facts[j][2], True) for j in idxs]
        # Add negative miss checks (known entity + unstored attribute)
        for _ in range(n_miss):
            e = rng.choice(chosen_ents)
            for _t in range(40):
                a = rng.choice(attrs_pool)
                if (e, a) not in used_keys:
                    qs.append((f"what is {e} {a}?", "unknown", False))
                    break
        cases.append({"head": head, "sheet": sheet_txt, "n_facts": len(facts), "qs": qs})
    return cases


def build_wiki_cases(tok, n_sections=24, max_qs=6, seed=77):
    """Build held-out realistic Wikipedia section sheets from consolidated mix22/held/squad_v2.txt."""
    for rel in ("data/mix22/held/squad_v2.txt", "data/mix17/held/squad_v2.txt", "data/mix4-src/held/squad2.txt"):
        held_p = ROOT / rel
        if held_p.exists():
            break
    c = Corpus(str(held_p), raw_utf8=True)
    cands = []
    for i in range(len(c) - 1):
        turns = marked(c[i])
        if not turns or len(turns) < 3 or "\n" not in turns[0][0]:
            continue
        para, q0 = turns[0][0].rsplit("\n", 1)
        para = para.strip()
        if not (180 <= len(para) <= 1400):
            continue
        qas = [(q0.strip(), turns[0][1].strip())] + [(u.strip(), a.strip()) for u, a in turns[1:]]
        pos_qas = [(q, a) for q, a in qas if a.lower() not in ("it does not say", "it does not say.")]
        neg_qas = [(q, a) for q, a in qas if a.lower() in ("it does not say", "it does not say.")]
        if len(pos_qas) < 2:
            continue
        # Extract clean single-word lowercase topic handle
        m_w = re.findall(r"[A-Za-z]{3,14}", para)
        head = "wiki"
        for cand_w in m_w[:8]:
            lw = cand_w.lower()
            if lw not in ("the", "and", "for", "are", "was", "were", "has", "had", "not", "but", "his", "her", "its", "she",
                          "one", "two", "this", "that", "from", "with", "during", "after", "before", "many", "most", "some",
                          "sir", "new", "all", "can", "may", "out") and len(tok.enc(lw)) == 1:
                head = lw
                break
        pick = pos_qas[:max_qs - 1] + neg_qas[:1]
        cands.append({"head": head, "sheet": para, "qs": [(q, a, a.lower() not in ("it does not say", "it does not say.")) for q, a in pick]})
    rng = random.Random(seed)
    rng.shuffle(cands)
    return cands[:n_sections]


def build_oov_def_cases(tok, n_sheets=12, n_words=16, n_ask=6, n_miss=2, seed=231, ref_tok=None):
    """Build cleared-context sheets of HELD-OUT byte-spelled OOV words paired with in-vocab definitions (D231)."""
    held = list(WikiSheets.load_common_oov_defs(tok, ref_tok, "held") if ref_tok is not None else WikiSheets.load_oov_defs(tok, "held"))
    if len(held) < n_words + n_miss:
        return []
    rng = random.Random(seed)
    cases = []
    for si in range(n_sheets):
        chosen = rng.sample(held, n_words + n_miss)
        entries, absent = chosen[:n_words], chosen[n_words:]
        lines = []
        for idx_e, (w_oov, pos, defn) in enumerate(entries):
            body = defn[:-1] if defn.endswith(".") else defn
            if idx_e % 4 == 3 and body.startswith(("A ", "An ", "The ", "To ")) and w_oov not in body.lower():
                lines.append(f"{body} is called {w_oov}.")
            else:
                lines.append(f"{w_oov} ({pos}): {defn}")
        ask_entries = [entries[int(k * len(entries) / n_ask)] for k in range(n_ask)]
        qs = [(f"What does {w_oov} mean?", defn, True) for w_oov, _, defn in ask_entries]
        qs += [(f"What does {wa} mean?", "it does not say", False) for wa, _, _ in absent]
        cases.append({"head": rng.choice(("word", "term", "note", "guide", "list", "sheet")), "sheet": "\n".join(lines), "qs": qs})
    return cases


def build_oov_prefix_cases(tok, n_sheets=16, max_words=14, max_ask=5, seed=232, ref_tok=None):
    """Build HELD-OUT zero-hint 2-letter prefix OOV dictionary cases (`def_{c0}_{c1}`, D232):
    Turn 0 mentions NO sheet name; every case tests BOTH autonomous `<load>def_{c0}_{c1}<end>` routing AND
    verbatim definition recall + same-prefix absent-word abstention ('it does not say')."""
    held = list(WikiSheets.load_common_oov_defs(tok, ref_tok, "held") if ref_tok is not None else WikiSheets.load_oov_defs(tok, "held"))
    by_p = {}
    for item in held:
        w = item[0]
        if len(w) >= 2 and w[:2].isalpha():
            by_p.setdefault(w[:2].lower(), []).append(item)
    prefs = [p for p in sorted(by_p) if len(by_p[p]) >= 4]
    if not prefs:
        return []
    rng = random.Random(seed)
    rng.shuffle(prefs)
    cases = []
    for pref in prefs[:n_sheets]:
        buck = list(by_p[pref])
        rng.shuffle(buck)
        n_miss = min(2, max(1, len(buck) // 4))
        entries = buck[:min(max_words, len(buck) - n_miss)]
        absent = buck[len(entries):len(entries) + n_miss]
        lines = []
        for idx_e, (w_oov, pos, defn) in enumerate(entries):
            body = defn[:-1] if defn.endswith(".") else defn
            if idx_e % 4 == 3 and body.startswith(("A ", "An ", "The ", "To ")) and w_oov not in body.lower():
                lines.append(f"{body} is called {w_oov}.")
            else:
                lines.append(f"{w_oov} ({pos}): {defn}")
        ask_k = min(max_ask, len(entries))
        ask_entries = [entries[int(k * len(entries) / ask_k)] for k in range(ask_k)]
        qs = [(f"What does {w_oov} mean?", defn, True) for w_oov, _, defn in ask_entries]
        qs += [(f"What does {wa} mean?", "it does not say", False) for wa, _, _ in absent]
        cases.append({"head": f"def_{pref[0]}_{pref[1]}", "pref": pref, "sheet": "\n".join(lines), "qs": qs})
    return cases


@torch.no_grad()
def eval_sheet_cases(model, dev, cases, sweeps=1, overlay=True, kind="kv"):
    """Teacher-forced exact/NLL + top-1 token accuracy on cleared-context `<load>` sheet conversations.
    When `kind == "oov_prefix"`, Turn 0 uses a ZERO-HINT user prompt and also scores exact autonomous
    `<load>def_{c0}_{c1}<end>` emission accuracy."""
    tok, C = model.tok, model.c.chunk
    pos_exact = pos_tok_ok = pos_tok_tot = pos_tot = 0
    pos_t0_ok = pos_t0_nt_ok = pos_t0_think = pos_t1_ok = pos_t1_tot = 0
    neg_exact = neg_tot = 0
    load_exact = load_tot = 0
    pos_nll_sum = 0.0
    neg_nll_sum = 0.0

    for case in cases:
        head, sheet_txt, qs = case["head"], case["sheet"], case["qs"]
        # Encode sheet & write memory set (pass-0 only via write_set!)
        sh = torch.tensor(pack_sheets([sheet_txt], C, tok), dtype=torch.long, device=dev)  # (1, L_sh)
        dM = model.write_set(sh, sweeps=sweeps) if overlay else model.mem.q.weight.new_zeros(1, model.c.expand or model.c.dk, model.c.dv)
        sets = dM[:, None]  # (1, 1, keys, dv)

        # Build cleared-context conversation: Turn 0 loads `head`, Turns 1..K query directly from overlay!
        conv_ids = [BOS]
        load_pos = -1
        load_span = None
        ans_spans = []  # (start_idx, end_idx, is_pos, gold_str)
        for ti, (q, ans, is_pos) in enumerate(qs):
            if ti == 0 and kind == "oov_prefix":
                u_txt = q  # ZERO sheet/file hint!
            elif ti == 0 and kind == "wiki":
                u_txt = f"from the {head} notes: {q}"
            elif ti == 0:
                u_txt = f"load {head}: {q}"
            else:
                u_txt = q
            conv_ids += [USER] + tok.enc(u_txt) + [ASST]
            if ti == 0:
                args = tok.enc(head)
                l0 = len(conv_ids)
                conv_ids += [LOAD] + args + [END]
                load_pos = len(conv_ids) - 1  # exact `<end>` of `<load>NAME<end>` matching Rec.load / harness!
                load_span = (l0, len(conv_ids))
                conv_ids += [RES] + tok.enc("ok") + [END]
            a_ids = tok.enc(ans)
            a_start = len(conv_ids)
            conv_ids += a_ids + [EOT]
            ans_spans.append((a_start, a_start + len(a_ids), is_pos, ans))

        padded = _pad_chunk(conv_ids, C)
        idx = torch.tensor([padded], dtype=torch.long, device=dev)
        load_at = torch.tensor([[load_pos if overlay else -1]], dtype=torch.long, device=dev)
        logits, _ = model(idx, overlay=overlay, sets=sets if overlay else None, load_at=load_at if overlay else None)

        if load_span is not None:
            l0, l1 = load_span
            l_pred = logits[0, l0 - 1:l1 - 1].float().argmax(-1)
            load_tot += 1
            load_exact += int((l_pred == idx[0, l0:l1]).all())

        for a0, a1, is_pos, gold in ans_spans:
            if a1 <= a0:
                continue
            lg = logits[0, a0 - 1:a1 - 1].float()
            tgt = idx[0, a0:a1]
            pred = lg.argmax(-1)
            nll = float(F.cross_entropy(lg, tgt, reduction="mean"))
            ok_all = bool((pred == tgt).all())
            ok_toks = int((pred == tgt).sum())
            if is_pos:
                pos_tot += 1
                pos_exact += int(ok_all)
                pos_tok_ok += ok_toks
                pos_tok_tot += len(tgt)
                pos_nll_sum += nll
                pos_t0_ok += int(pred[0].item() == tgt[0].item())
                pos_t0_think += int(pred[0].item() == THINK)
                lg0_nt = lg[0].clone()
                if lg0_nt.shape[0] > THINK:
                    lg0_nt[THINK] = float("-inf")
                pos_t0_nt_ok += int(lg0_nt.argmax(-1).item() == tgt[0].item())
                if len(tgt) > 1:
                    pos_t1_ok += int((pred[1:] == tgt[1:]).sum())
                    pos_t1_tot += len(tgt) - 1
            else:
                neg_tot += 1
                neg_exact += int(ok_all)
                neg_nll_sum += nll

    return {
        "pos_exact": round(100.0 * pos_exact / max(pos_tot, 1), 1),
        "pos_tok": round(100.0 * pos_tok_ok / max(pos_tok_tot, 1), 1),
        "pos_t0": round(100.0 * pos_t0_ok / max(pos_tot, 1), 1),
        "pos_t0_nt": round(100.0 * pos_t0_nt_ok / max(pos_tot, 1), 1),
        "pos_t0_think": round(100.0 * pos_t0_think / max(pos_tot, 1), 1),
        "pos_t1": round(100.0 * pos_t1_ok / max(pos_t1_tot, 1), 1) if pos_t1_tot else None,
        "pos_nll": round(pos_nll_sum / max(pos_tot, 1), 3),
        "pos_n": pos_tot,
        "neg_exact": round(100.0 * neg_exact / max(neg_tot, 1), 1) if neg_tot else None,
        "neg_nll": round(neg_nll_sum / max(neg_tot, 1), 3) if neg_tot else None,
        "neg_n": neg_tot,
        "load_exact": round(100.0 * load_exact / max(load_tot, 1), 1) if load_tot else None,
        "load_n": load_tot,
    }


@torch.no_grad()
def eval_wiki_closed_loop(model, dev, cases, sweeps=1, overlay=True, max_think=4096, max_gen=4608):
    """Closed-loop multi-turn cleared-context `<load>` evaluation on held-out Wikipedia sections.
    Allows autonomous `<load>head<end>` and `<think>...<end>` sentence recall before emitting the final answer."""
    tok, C = model.tok, model.c.chunk
    streams = []
    turn_idx = [0] * len(cases)
    records = [[] for _ in cases]  # per-case list of (pred, think_str, think_toks, trunc, gold, is_pos, q)

    for case in cases:
        head, sheet_txt, qs = case["head"], case["sheet"], case["qs"]
        sh = torch.tensor(pack_sheets([sheet_txt], C, tok), dtype=torch.long, device=dev)
        dM = model.write_set(sh, sweeps=sweeps)[0] if overlay else model.mem.q.weight.new_zeros(model.c.expand or model.c.dk, model.c.dv)
        s = Stream(MemFS(), sets={head: dM}, tok=tok, max_gen=max_gen, max_think=max_think)
        q0 = qs[0][0]
        s.user(f"from the {head} notes: {q0}")
        streams.append(s)

    def on_idle(i, s):
        ti = turn_idx[i]
        qs = cases[i]["qs"]
        if ti < len(qs):
            q, gold, is_pos = qs[ti]
            pred = tok.dec(s.answer, specials=False).strip()
            th_toks = sum(len(b) for b in s.think_blocks)
            th_str = " | ".join(tok.dec(b, specials=False).strip() for b in s.think_blocks)
            records[i].append((pred, th_str, th_toks, bool(s.truncated), gold, is_pos, q))
            turn_idx[i] = ti + 1
            if turn_idx[i] < len(qs):
                s.user(qs[turn_idx[i]][0])

    state = model.init_state(len(streams), dev)
    run_harness(model, streams, state, on_idle=on_idle, overlay=overlay, thr=0.5, max_steps=16384)

    pos_n = neg_n = pos_exact = pos_ci = pos_norm = pos_gip = 0
    neg_exact = neg_soft = trunc_n = think_n = think_tok_sum = 0
    f1_sum = 0.0
    load_ok = sum(int(case["head"] in s.loaded) for case, s in zip(cases, streams))
    samples = []
    for case, recs in zip(cases, records):
        for pred, th_str, th_toks, trunc, gold, is_pos, q in recs:
            trunc_n += int(trunc)
            if th_toks > 0:
                think_n += 1
                think_tok_sum += th_toks
            if is_pos:
                pos_n += 1
                ok_ex = (pred == gold)
                ok_ci = (pred.lower() == gold.lower())
                ok_nm = (_squad_norm(pred) == _squad_norm(gold))
                ng, np_ = _norm_txt(gold), _norm_txt(pred)
                ok_gip = bool(ng and ng in np_)
                f1 = _token_f1(pred, gold)
                pos_exact += int(ok_ex)
                pos_ci += int(ok_ci)
                pos_norm += int(ok_nm)
                pos_gip += int(ok_gip)
                f1_sum += f1
                if len(samples) < 8:
                    samples.append({"head": case["head"], "pos": True, "q": q, "gold": gold, "think": th_str,
                                    "pred": pred, "exact": ok_ex, "norm": ok_nm, "f1": round(f1, 2)})
            else:
                neg_n += 1
                pl = pred.lower().rstrip(".")
                neg_exact += int(pl == "it does not say")
                neg_soft += int(pl in ("it does not say", "unknown", "not stated"))
                if len(samples) < 10 and sum(1 for x in samples if not x["pos"]) < 2:
                    samples.append({"head": case["head"], "pos": False, "q": q, "gold": gold, "think": th_str,
                                    "pred": pred, "exact": pl == "it does not say"})
    tot = max(pos_n + neg_n, 1)
    return {
        "exact": round(100.0 * pos_exact / max(pos_n, 1), 1),
        "ci": round(100.0 * pos_ci / max(pos_n, 1), 1),
        "norm_em": round(100.0 * pos_norm / max(pos_n, 1), 1),
        "f1": round(100.0 * f1_sum / max(pos_n, 1), 1),
        "gold_in_pred": round(100.0 * pos_gip / max(pos_n, 1), 1),
        "pos_n": pos_n,
        "unans": round(100.0 * neg_exact / max(neg_n, 1), 1) if neg_n else None,
        "unans_soft": round(100.0 * neg_soft / max(neg_n, 1), 1) if neg_n else None,
        "neg_n": neg_n,
        "load_ok": round(100.0 * load_ok / max(len(cases), 1), 1),
        "think_rate": round(100.0 * think_n / tot, 1),
        "avg_think_toks": round(think_tok_sum / max(think_n, 1), 1) if think_n else 0.0,
        "trunc": trunc_n,
        "samples": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--kv-sheets", type=int, default=8)
    ap.add_argument("--wiki-sections", type=int, default=24)
    ap.add_argument("--common-words", help="optional reference word list to also score a fixed cross-vocab held OOV cohort")
    ap.add_argument("--no-cl", action="store_true", help="skip closed-loop generation eval on wiki_sheet")
    ap.add_argument("--json", help="optional JSON output path")
    a = ap.parse_args()

    t0 = time.time()
    m = load(a.ckpt, a.dev).eval()
    res = {"ckpt": str(a.ckpt), "params": m.n_params(), "kv": {}, "wiki": {}}

    print(f"=== FACT-SHEET MEMORY PROBE: {a.ckpt} ({m.n_params():,} base weights, dev={a.dev}) ===")
    print("\n--- [Kind 1: Dense 'a is b' Fact Sheets (cleared context, <load>)] ---")
    for nf in (25, 50, 100):
        cases = build_kv_cases(m.tok, nf, n_sheets=a.kv_sheets)
        r1 = eval_sheet_cases(m, a.dev, cases, sweeps=1, overlay=True, kind="kv")
        r4 = eval_sheet_cases(m, a.dev, cases, sweeps=4, overlay=True, kind="kv")
        roff = eval_sheet_cases(m, a.dev, cases, sweeps=1, overlay=False, kind="kv")
        res["kv"][str(nf)] = {"s1": r1, "s4": r4, "off": roff}
        print(f"  kv_{nf:3d} facts | 1-sweep: exact={r1['pos_exact']:5.1f}% (nll={r1['pos_nll']:.2f}, miss={r1['neg_exact']:5.1f}%) | "
              f"4-sweep: exact={r4['pos_exact']:5.1f}% (nll={r4['pos_nll']:.2f}) | off={roff['pos_exact']:4.1f}% (nll={roff['pos_nll']:.2f})")

    print("\n--- [Kind 2: Realistic Held-Out Wikipedia Sections (cleared context, <load>)] ---")
    wcases = build_wiki_cases(m.tok, n_sections=a.wiki_sections)
    w1 = eval_sheet_cases(m, a.dev, wcases, sweeps=1, overlay=True, kind="wiki")
    w4 = eval_sheet_cases(m, a.dev, wcases, sweeps=4, overlay=True, kind="wiki")
    woff = eval_sheet_cases(m, a.dev, wcases, sweeps=1, overlay=False, kind="wiki")
    res["wiki"] = {"s1": w1, "s4": w4, "off": woff}
    print(f"  wiki ({len(wcases)} secs, {w1['pos_n']} pos / {w1['neg_n']} neg Qs):")
    print(f"    1-sweep: exact={w1['pos_exact']:5.1f}% tok={w1['pos_tok']:5.1f}% (t0={w1['pos_t0']:5.1f}%/nt={w1['pos_t0_nt']:5.1f}%/th0={w1['pos_t0_think']:4.1f}% t1={w1['pos_t1']}%) nll={w1['pos_nll']:.3f} | unans={w1['neg_exact']}% (nll={w1['neg_nll']})")
    print(f"    4-sweep: exact={w4['pos_exact']:5.1f}% tok={w4['pos_tok']:5.1f}% (t0={w4['pos_t0']:5.1f}%/nt={w4['pos_t0_nt']:5.1f}%/th0={w4['pos_t0_think']:4.1f}% t1={w4['pos_t1']}%) nll={w4['pos_nll']:.3f} | unans={w4['neg_exact']}% (nll={w4['neg_nll']})")
    print(f"    off    : exact={woff['pos_exact']:5.1f}% tok={woff['pos_tok']:5.1f}% nll={woff['pos_nll']:.3f} (dM_nll_gain: 1s={w1['pos_nll']-woff['pos_nll']:+.3f}, 4s={w4['pos_nll']-woff['pos_nll']:+.3f})")
    if not a.no_cl:
        cl1 = eval_wiki_closed_loop(m, a.dev, wcases, sweeps=1, overlay=True)
        cl4 = eval_wiki_closed_loop(m, a.dev, wcases, sweeps=4, overlay=True)
        cloff = eval_wiki_closed_loop(m, a.dev, wcases, sweeps=1, overlay=False)
        res["wiki_cl"] = {"s1": cl1, "s4": cl4, "off": cloff}
        print("  wiki closed-loop (allows autonomous <load> + <think>...<end>):")
        for lbl, cl in (("1-sweep", cl1), ("4-sweep", cl4), ("off    ", cloff)):
            print(f"    {lbl}: exact={cl['exact']:5.1f}% ci={cl['ci']:5.1f}% norm={cl['norm_em']:5.1f}% F1={cl['f1']:5.1f}% gip={cl['gold_in_pred']:5.1f}% | "
                  f"unans={cl['unans']}% load={cl['load_ok']:5.1f}% think={cl['think_rate']:5.1f}% (avg={cl['avg_think_toks']:.1f}t, trunc={cl['trunc']})")
        if cl4["samples"]:
            print("  wiki_cl 4-sweep sample audit (first 4):")
            for sm in cl4["samples"][:4]:
                th_p = (sm["think"][:110] + "...") if len(sm["think"]) > 110 else sm["think"]
                print(f"    [{sm['head']}] Q={sm['q']!r} | gold={sm['gold']!r} | pred={sm['pred']!r} | think={th_p!r}")

    ocases = build_oov_def_cases(m.tok)
    if ocases:
        print("\n--- [Kind 3: Held-Out Byte-Spelled OOV Definitions (15% unseen OOV split, cleared context <load>)] ---")
        o1 = eval_sheet_cases(m, a.dev, ocases, sweeps=1, overlay=True, kind="wiki")
        o4 = eval_sheet_cases(m, a.dev, ocases, sweeps=4, overlay=True, kind="wiki")
        ooff = eval_sheet_cases(m, a.dev, ocases, sweeps=1, overlay=False, kind="wiki")
        res["oov_def"] = {"s1": o1, "s4": o4, "off": ooff}
        print(f"  oov_def ({len(ocases)} sheets x 16 OOV words, {o1['pos_n']} pos / {o1['neg_n']} neg Qs):")
        print(f"    1-sweep: exact={o1['pos_exact']:5.1f}% tok={o1['pos_tok']:5.1f}% nll={o1['pos_nll']:.3f} | unans={o1['neg_exact']}% (nll={o1['neg_nll']})")
        print(f"    4-sweep: exact={o4['pos_exact']:5.1f}% tok={o4['pos_tok']:5.1f}% nll={o4['pos_nll']:.3f} | unans={o4['neg_exact']}% (nll={o4['neg_nll']})")
        print(f"    off    : exact={ooff['pos_exact']:5.1f}% tok={ooff['pos_tok']:5.1f}% nll={ooff['pos_nll']:.3f} (dM_nll_gain: 1s={o1['pos_nll']-ooff['pos_nll']:+.3f}, 4s={o4['pos_nll']-ooff['pos_nll']:+.3f})")

    pcases = build_oov_prefix_cases(m.tok)
    if pcases:
        print("\n--- [Kind 4: Autonomous Zero-Hint 2-Letter Prefix OOV Dictionary (`def_{c0}_{c1}`, D232)] ---")
        p1 = eval_sheet_cases(m, a.dev, pcases, sweeps=1, overlay=True, kind="oov_prefix")
        p4 = eval_sheet_cases(m, a.dev, pcases, sweeps=4, overlay=True, kind="oov_prefix")
        poff = eval_sheet_cases(m, a.dev, pcases, sweeps=1, overlay=False, kind="oov_prefix")
        res["oov_prefix"] = {"s1": p1, "s4": p4, "off": poff}
        print(f"  oov_prefix ({len(pcases)} held prefixes, {p1['pos_n']} pos / {p1['neg_n']} same-prefix neg Qs):")
        print(f"    auto_load (`<load>def_x_y<end>`, 0 user hint): {p1['load_exact']:5.1f}% ({p1['load_n']} cases)")
        print(f"    1-sweep: exact={p1['pos_exact']:5.1f}% tok={p1['pos_tok']:5.1f}% nll={p1['pos_nll']:.3f} | unans={p1['neg_exact']}% (nll={p1['neg_nll']})")
        print(f"    4-sweep: exact={p4['pos_exact']:5.1f}% tok={p4['pos_tok']:5.1f}% nll={p4['pos_nll']:.3f} | unans={p4['neg_exact']}% (nll={p4['neg_nll']})")
        print(f"    off    : exact={poff['pos_exact']:5.1f}% tok={poff['pos_tok']:5.1f}% nll={poff['pos_nll']:.3f} (dM_nll_gain: 1s={p1['pos_nll']-poff['pos_nll']:+.3f}, 4s={p4['pos_nll']-poff['pos_nll']:+.3f})")

    if a.common_words and Path(a.common_words).exists():
        ref_tok = Vocab(Path(a.common_words).read_text(encoding="utf-8").split())
        ccases = build_oov_def_cases(m.tok, ref_tok=ref_tok)
        if ccases:
            c1 = eval_sheet_cases(m, a.dev, ccases, sweeps=1, overlay=True, kind="wiki")
            c4 = eval_sheet_cases(m, a.dev, ccases, sweeps=4, overlay=True, kind="wiki")
            res["oov_def_common"] = {"ref": str(a.common_words), "s1": c1, "s4": c4}
            print(f"\n--- [Fixed Common OOV Cohort vs {Path(a.common_words).name}] ---")
            print(f"  oov_def_common ({c1['pos_n']} pos / {c1['neg_n']} neg): 1s={c1['pos_exact']:5.1f}% (nll={c1['pos_nll']:.3f}) | 4s={c4['pos_exact']:5.1f}% (nll={c4['pos_nll']:.3f})")
    print(f"\nDone in {time.time() - t0:.1f}s.")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
