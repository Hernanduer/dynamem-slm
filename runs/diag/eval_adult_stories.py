#!/usr/bin/env python3
"""Held-out Adult Story Benchmarks (D287 / D105 TEST ONLY): MuSR + QuALITY.

1. MuSR (TAUR-Lab/MuSR, 700-2,200 tok): adult narrative reasoning across 3 splits
   (murder_mysteries [2-way, chance 50%], object_placements [3-way, chance 33.3%],
   team_allocation [3-way, chance 33.3%]). Evaluates:
     - Closed-loop generation (Normal + paired THINK-masked ablation)
     - Direct-MC option log-prob (overlay=ON vs overlay=OFF OOW memory ablation)
2. QuALITY (emozilla/quality val, 3,300-13,900 tok): real published adult short stories
   (4-way MC, chance 25.0%). Evaluates:
     - Direct-MC option log-prob (overlay=ON vs overlay=OFF, split <=7.5k vs >7.5k tok & easy vs hard)
     - Closed-loop generation (Normal + paired THINK-masked) on <=7.5k tok stories

Usage:
    PYTHONPATH=build/wt-main .venv/bin/python runs/diag/eval_adult_stories.py path/to/model.pt --dev cuda [--json out.json]
"""
import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

_repo_p = Path(__file__).resolve().parents[2]
ROOT = _repo_p if (_repo_p / "data").exists() else Path("/home/lucas/agents/slm")
_repo = str(_repo_p)
if _repo not in sys.path:
    sys.path.append(_repo)

import torch
import torch.nn.functional as F

from slm.harness import MemFS, Stream, _prefill_aligned, _sel0, run
from slm.model import load
from slm.tok import ASST, BOS, EOT, THINK, USER


def _clean(s):
    return (
        (s or "")
        .replace("\u2018", "'").replace("\u2019", "'")
        .replace("\u201c", '"').replace("\u201d", '"')
        .replace("\u2013", "-").replace("\u2014", "-")
        .replace("\u00a0", " ")
        .strip()
    )


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", _clean(s).lower())).strip()


def _se_pct(ok, n):
    if n <= 0:
        return 0.0
    p = ok / n
    return 100.0 * math.sqrt(p * (1.0 - p) / n)


def _fmt_mc_prompt(passage, question, options):
    p = _clean(passage)
    q = _clean(question)
    opts = [_clean(o) for o in options]
    if len(opts) == 2:
        opt_s = f"{opts[0]} or {opts[1]}"
    else:
        sep = "; " if any("," in o for o in opts) else ", "
        opt_s = sep.join(opts[:-1]) + f" or {opts[-1]}"
    return f"{p}\n\n{q} which one: {opt_s}?"


def _grade_mc_reply(reply, options, gold_idx):
    """Return (strict_ok, lenient_ok) matching the model's generated answer against MC options."""
    rn = _norm(reply)
    if not rn:
        return False, False
    onorms = [_norm(o) for o in options]
    gn = onorms[gold_idx]
    strict = (rn == gn)
    if strict:
        return True, True
    # Unique exact option substring match
    hits = [i for i, on in enumerate(onorms) if on and (on == rn or f" {on} " in f" {rn} ")]
    if len(hits) == 1:
        return False, hits[0] == gold_idx
    # Fallback: highest distinctive token-overlap option (only if strictly unique winner with >=50% gold tokens)
    rws = set(rn.split())
    scores = []
    for i, on in enumerate(onorms):
        ows = set(on.split()) - {"the", "a", "an", "of", "to", "and", "in", "on", "is", "are", "for"}
        if not ows:
            ows = set(on.split())
        ov = len(rws & ows) / max(1, len(ows))
        scores.append((ov, i))
    scores.sort(reverse=True)
    if scores[0][0] >= 0.6 and (len(scores) == 1 or scores[0][0] > scores[1][0] + 0.15):
        return False, scores[0][1] == gold_idx
    return False, False


def _clone_obj(x):
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, list):
        return [_clone_obj(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_clone_obj(v) for v in x)
    if isinstance(x, dict):
        return {k: _clone_obj(v) for k, v in x.items()}
    return x


def _expand_b1(x, B):
    """Expand a B=1 inference state tensor/container along dim 0 to batch size B (exact clone)."""
    if torch.is_tensor(x):
        if x.ndim == 0:
            return x.clone()
        return x.expand(B, *x.shape[1:]).contiguous()
    if isinstance(x, list):
        return [_expand_b1(v, B) for v in x]
    if isinstance(x, tuple):
        return tuple(_expand_b1(v, B) for v in x)
    if isinstance(x, dict):
        return {k: _expand_b1(v, B) for k, v in x.items()}
    return x


def clone_state(st):
    out = {k: _clone_obj(v) for k, v in st.items() if k != "_dM_zero_ref"}
    if st.get("_dM_zero_ref") is st.get("dM") and st["dM"]._version == 0:
        out["_dM_zero_ref"] = out["dM"]
    return out


def expand_state_from_b1(st, B):
    """Expand a post-prefill B=1 state (`deep == {}`) to batch size B for parallel option scoring."""
    out = {}
    for k, v in st.items():
        if k == "_dM_zero_ref":
            continue
        elif k in ("pos", "passes", "tokens", "retro_n", "retro_pos", "lex_has"):
            out[k] = v
        elif k == "deep":
            out[k] = {
                r: [(torch.arange(B, device=rows.device, dtype=rows.dtype), slot,
                     [m.expand(B, *m.shape[1:]).contiguous() for m in mine])
                    for rows, slot, mine in entries]
                for r, entries in v.items()
            }
        elif k == "near":
            out[k] = None if v is None else [_expand_b1(v[i], B) for i in range(5)] + [v[5]]
        else:
            out[k] = _expand_b1(v, B)
    if st.get("_dM_zero_ref") is st.get("dM") and st["dM"]._version == 0:
        out["_dM_zero_ref"] = out["dM"]
    return out


def _feed_prefix_b1(model, toks, st, dev, overlay=True):
    """Feed a list of prompt token IDs into a B=1 state using chunked `prefill` + eager tail."""
    if not toks:
        return
    x_p = torch.tensor([toks], dtype=torch.long, device=dev)
    took = model.prefill(x_p, st, overlay=overlay) if getattr(model.c, "fed_once", False) and len(toks) > 1 else 0
    for t in toks[took:]:
        model.step(torch.tensor([t], dtype=torch.long, device=dev), st, overlay=overlay, thr=0.5, head=False)


@torch.no_grad()
def score_options_from_state(model, q_toks, options, st_base, dev, overlay=True):
    """Score options starting from an already-prefilled B=1 article state (or empty state).
    100% mathematically equivalent to `score_options_batched`, avoiding redundant multi-option/multi-question prefills."""
    tok = model.tok
    st = clone_state(st_base)
    # Feed question tokens (excluding final [ASST] which produces the first option logits)
    if len(q_toks) > 1:
        _feed_prefix_b1(model, q_toks[:-1], st, dev, overlay=overlay)
    opt_ids = [tok.enc(_clean(o)) + [EOT] for o in options]
    B = len(options)
    # Run the final [ASST] token once at B=1 for first-token log-probs, THEN expand state to B=len(options)!
    logits0 = model.step(torch.tensor([q_toks[-1]], dtype=torch.long, device=dev), st, overlay=overlay, thr=0.5, head=True)
    lps0 = F.log_softmax(logits0[0].float(), dim=-1)
    totals = [float(lps0[opt_ids[i][0]]) for i in range(B)]
    max_l = max(len(o) for o in opt_ids)
    if max_l > 1:
        st_b = expand_state_from_b1(st, B)
        for pos in range(max_l - 1):
            cur = [opt_ids[i][pos] if pos < len(opt_ids[i]) - 1 else EOT for i in range(B)]
            logits = model.step(torch.tensor(cur, dtype=torch.long, device=dev), st_b, overlay=overlay, thr=0.5, head=True)
            lps = F.log_softmax(logits.float(), dim=-1)
            for i in range(B):
                if pos < len(opt_ids[i]) - 1:
                    totals[i] += float(lps[i, opt_ids[i][pos + 1]])
    return [totals[i] / len(opt_ids[i]) for i in range(B)]


@torch.no_grad()
def score_options_batched(model, prompt, options, dev, overlay=True):
    """Exact length-normalized mean log-prob per option via B=1 chunked prefill + option-only expansion."""
    tok = model.tok
    pref = [BOS, USER] + tok.enc(prompt) + [ASST]
    st0 = model.init_state(1, dev)
    return score_options_from_state(model, pref, options, st0, dev, overlay=overlay)


def _expand_state_indices(state, idx_list, dev):
    """Gather/replicate rows `idx_list` (may repeat indices) from scalar or ragged inference `state`."""
    idx_t = torch.tensor(idx_list, dtype=torch.long, device=dev)
    was_zero = (state.get("_dM_zero_ref") is state["dM"] and state["dM"]._version == 0)
    out = {"passes": 0, "tokens": 0}
    if isinstance(state.get("pos"), torch.Tensor):
        out["pos"] = state["pos"].index_select(0, idx_t)
        out["_pos_cpu"] = [state["_pos_cpu"][j] for j in idx_list]
    else:
        out["pos"] = state["pos"]
    if "_retro_n_cpu" in state:
        out["_retro_n_cpu"] = [state["_retro_n_cpu"][j] for j in idx_list]
    for k in ("retro_n", "retro_pos"):
        if k in state:
            out[k] = state[k]
    for k in ("kv", "dM", "key", "buf", "buf_rag", "retro_kv", "retro_buf", "retro_buf_rag",
              "lex_dM", "lex_buf", "lex_buf_rag", "lex_prev", "lex_pend", "lex_pend_rag", "lex_has",
              "place", "spot", "canon", "turn", "res"):
        if k in state and state[k] is not None:
            if k == "lex_has" and not torch.is_tensor(state[k]):
                out[k] = state[k]
            else:
                out[k] = _sel0(state[k], idx_t)
        elif k in state:
            out[k] = None
    if "_lex_has_any" in state:
        out["_lex_has_any"] = bool(out["lex_has"].any().item()) if torch.is_tensor(out.get("lex_has")) else state["_lex_has_any"]
    if was_zero:
        out["_dM_zero_ref"] = out["dM"]
    if state.get("near") is not None:
        nr = state["near"]
        out["near"] = [_sel0(nr[i], idx_t) for i in range(5)] + [nr[5]]
    else:
        out["near"] = None
    if state.get("deep"):
        by_old = defaultdict(list)
        for new_r, old_r in enumerate(idx_list):
            by_old[old_r].append(new_r)
        new_deep = {}
        for r, entries in state["deep"].items():
            kept_e = []
            for rows, slot, mine in entries:
                rows_l = rows.tolist()
                new_rows, src_k = [], []
                for k_i, old_r in enumerate(rows_l):
                    for nr in by_old.get(old_r, ()):
                        new_rows.append(nr)
                        src_k.append(k_i)
                if new_rows:
                    nr_t = torch.tensor(new_rows, dtype=torch.long, device=dev)
                    sk_t = torch.tensor(src_k, dtype=torch.long, device=dev)
                    s_new = slot.index_select(0, sk_t) if torch.is_tensor(slot) else slot
                    kept_e.append((nr_t, s_new, [m.index_select(0, sk_t) for m in mine]))
            if kept_e:
                new_deep[r] = kept_e
        out["deep"] = new_deep
    else:
        out["deep"] = {}
    return out


@torch.no_grad()
def score_questions_aligned(model, items, dev, overlay=True, batch_q=32):
    """Exact length-normalized MC-NLL across many long-context questions in aligned batches.
    Prefills `batch_q` stories in parallel via zero-copy `_prefill_aligned`, runs ONE batched `[ASST]` step
    across all `batch_q` questions, then expands only multi-token options to score remaining tokens in parallel."""
    tok = model.tok
    n_tot = len(items)
    results = [None] * n_tot
    order_all = sorted(range(n_tot), key=lambda i: len(items[i]["prompt"]))
    for s0 in range(0, n_tot, batch_q):
        part = order_all[s0:s0 + batch_q]
        Q = len(part)
        streams = [Stream(MemFS(), {}, tok) for _ in part]
        for s, idx in zip(streams, part):
            s.user(items[idx]["prompt"])
        st = model.init_state(Q, dev)
        if Q > 1 and len({len(s.forced) for s in streams}) > 1:
            ord_p = _prefill_aligned(model, streams, st, overlay=overlay, dev=dev, want_recent=False)
            part = [part[i] for i in ord_p]
            streams = [streams[i] for i in ord_p]
        else:
            L_p = len(streams[0].forced) - 1
            if L_p > 0:
                rows = [list(s.forced)[:L_p] for s in streams]
                toks_t = torch.tensor(rows, dtype=torch.long, device=dev)
                took = model.prefill(toks_t, st, overlay=overlay) if model.c.fed_once else 0
                for j in range(took, L_p):
                    model.step(toks_t[:, j], st, overlay=overlay, thr=0.5, head=False)
        logits0 = model.step(torch.full((Q,), ASST, dtype=torch.long, device=dev), st, overlay=overlay, thr=0.5, head=True)
        lps0 = F.log_softmax(logits0.float(), dim=-1)

        opt_ids_q = [[tok.enc(_clean(o)) + [EOT] for o in items[idx]["options"]] for idx in part]
        totals_q = [[float(lps0[q, ot[0]]) for ot in opt_ids_q[q]] for q in range(Q)]

        multi = [(q, oi, opt_ids_q[q][oi]) for q in range(Q) for oi in range(len(opt_ids_q[q])) if len(opt_ids_q[q][oi]) > 1]
        if multi:
            # Cap option expansion batch size so peak VRAM stays well under 6 GB even for 14k stories.
            opt_chunk = 128
            for m0 in range(0, len(multi), opt_chunk):
                sub_m = multi[m0:m0 + opt_chunk]
                st_m = _expand_state_indices(st, [q for q, _, _ in sub_m], dev)
                max_l = max(len(ot) for _, _, ot in sub_m)
                for pos in range(max_l - 1):
                    step_t = torch.tensor([ot[pos] if pos < len(ot) - 1 else EOT for _, _, ot in sub_m], dtype=torch.long, device=dev)
                    logits = model.step(step_t, st_m, overlay=overlay, thr=0.5, head=True)
                    lps = F.log_softmax(logits.float(), dim=-1)
                    for row_i, (q, oi, ot) in enumerate(sub_m):
                        if pos + 1 < len(ot):
                            totals_q[q][oi] += float(lps[row_i, ot[pos + 1]])

        for q, idx in enumerate(part):
            results[idx] = [totals_q[q][oi] / len(opt_ids_q[q][oi]) for oi in range(len(opt_ids_q[q]))]
    return results


@torch.no_grad()
def run_closed_loop(model, prompts, batch=64, max_gen=4608, max_think=4096, thr=0.5, mask_think=False):
    dev = next(model.parameters()).device
    orig_step = model.step
    if mask_think:
        def step_no_think(*args, **kwargs):
            logits = orig_step(*args, **kwargs)
            if logits is not None:
                logits = logits.clone()
                logits[..., THINK] = -1e9
            return logits
        model.step = step_no_think
    try:
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        for s in range(0, len(order), batch):
            part = order[s:s + batch]
            streams = [Stream(MemFS(), {}, model.tok, max_gen=max_gen, max_think=(0 if mask_think else max_think)) for _ in part]
            for st, i in zip(streams, part):
                st.user(prompts[i])
            state = model.init_state(len(part), dev)
            run(model, streams, state, thr=thr, compact=True, align=True)
            for st, i in zip(streams, part):
                out[i] = {
                    "reply": model.tok.dec(st.answer),
                    "think": [model.tok.dec(tb) for tb in st.think_blocks],
                    "think_toks": sum(len(tb) for tb in st.think_blocks),
                    "used_think": bool(st.think_blocks),
                    "truncated": st.truncated,
                }
        return out
    finally:
        model.step = orig_step


@torch.no_grad()
def run_closed_loop_from_state(model, q_toks_list, st_base, max_gen=4608, max_think=4096, thr=0.5, mask_think=False):
    """Run closed-loop generation for `B` questions sharing an already-prefilled B=1 article state `st_base`."""
    dev = next(model.parameters()).device
    orig_step = model.step
    if mask_think:
        def step_no_think(*args, **kwargs):
            logits = orig_step(*args, **kwargs)
            if logits is not None:
                logits = logits.clone()
                logits[..., THINK] = -1e9
            return logits
        model.step = step_no_think
    try:
        B = len(q_toks_list)
        streams = [Stream(MemFS(), {}, model.tok, bos=False, max_gen=max_gen, max_think=(0 if mask_think else max_think)) for _ in range(B)]
        for s, qt in zip(streams, q_toks_list):
            s.forced.extend(qt)
            s.turn_done = False
        state = expand_state_from_b1(st_base, B)
        run(model, streams, state, thr=thr, compact=True, align=True)
        return [{
            "reply": model.tok.dec(s.answer),
            "think": [model.tok.dec(tb) for tb in s.think_blocks],
            "think_toks": sum(len(tb) for tb in s.think_blocks),
            "used_think": bool(s.think_blocks),
            "truncated": s.truncated,
        } for s in streams]
    finally:
        model.step = orig_step


def load_musr(n_per_split=100):
    items = []
    for sp in ("murder_mysteries", "object_placements", "team_allocation"):
        rows = [json.loads(l) for l in (ROOT / "data/bench/musr" / f"{sp}.jsonl").read_text().splitlines() if l.strip()]
        # Deterministic evenly-spaced subsample across split
        step = max(1, len(rows) / n_per_split)
        picked = [rows[min(len(rows) - 1, int(round(i * step)))] for i in range(min(n_per_split, len(rows)))]
        for r in picked:
            items.append({
                "split": sp,
                "passage": _clean(r["narrative"]),
                "q_tail": _fmt_mc_prompt("", r["question"], r["choices"]).lstrip("\n"),
                "prompt": _fmt_mc_prompt(r["narrative"], r["question"], r["choices"]),
                "options": [_clean(c) for c in r["choices"]],
                "gold": int(r["answer_index"]),
            })
    return items


def load_quality(tok, n_short=60, n_long=60):
    rows = [json.loads(l) for l in (ROOT / "data/bench/quality/validation.jsonl").read_text().splitlines() if l.strip()]
    # Cache token length per unique article
    art_len = {}
    short_rows, long_rows = [], []
    for r in rows:
        k = r["article"][:200]
        if k not in art_len:
            art_len[k] = len(tok.enc(_clean(r["article"])))
        al = art_len[k]
        rec = {
            "bucket": "<=7.5k" if al <= 7500 else ">7.5k",
            "art_toks": al,
            "hard": bool(r["hard"]),
            "passage": _clean(r["article"]),
            "q_tail": _fmt_mc_prompt("", r["question"], r["options"]).lstrip("\n"),
            "prompt": _fmt_mc_prompt(r["article"], r["question"], r["options"]),
            "options": [_clean(o) for o in r["options"]],
            "gold": int(r["answer"]),
        }
        (short_rows if al <= 7500 else long_rows).append(rec)

    def pick_strat(pool, n):
        # Balance hard & easy evenly across stories
        easy = [x for x in pool if not x["hard"]]
        hard = [x for x in pool if x["hard"]]
        out = []
        for sub, tgt in ((easy, n // 2), (hard, n - n // 2)):
            if not sub:
                continue
            step = max(1.0, len(sub) / tgt)
            out.extend(sub[min(len(sub) - 1, int(round(i * step)))] for i in range(min(tgt, len(sub))))
        return out

    return pick_strat(short_rows, n_short), pick_strat(long_rows, n_long)


def eval_musr(model, dev, n_per_split=100, batch=16):
    t0 = time.time()
    items = load_musr(n_per_split)
    prompts = [it["prompt"] for it in items]

    # 1. Closed-loop Normal & Masked
    preds_n = run_closed_loop(model, prompts, batch=batch, max_gen=4608, max_think=4096, mask_think=False)
    preds_m = run_closed_loop(model, prompts, batch=batch, max_gen=128, max_think=0, mask_think=True)

    # 2. Direct-MC (overlay ON & OFF) via aligned multi-story batched prefill & [ASST]!
    mc_on, mc_off = defaultdict(lambda: [0, 0, 0.0]), defaultdict(lambda: [0, 0, 0.0])
    for overlay, mc_tbl in ((True, mc_on), (False, mc_off)):
        scores_all = score_questions_aligned(model, items, dev, overlay=overlay, batch_q=batch)
        for it, sc in zip(items, scores_all):
            ok = int(max(range(len(sc)), key=lambda i: sc[i]) == it["gold"])
            for k in (it["split"], "ALL"):
                mc_tbl[k][0] += 1; mc_tbl[k][1] += ok; mc_tbl[k][2] += -sc[it["gold"]]

    # Aggregate closed-loop stats
    def agg(preds):
        st = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])  # n, strict, len, th, th_ok, trunc, th_toks
        for it, rec in zip(items, preds):
            sok, lok = _grade_mc_reply(rec["reply"], it["options"], it["gold"])
            for k in (it["split"], "ALL"):
                s = st[k]
                s[0] += 1; s[1] += int(sok); s[2] += int(lok)
                s[3] += int(rec["used_think"]); s[4] += int(rec["used_think"] and lok)
                s[5] += int(rec["truncated"]); s[6] += rec["think_toks"]
        return st

    sn, sm = agg(preds_n), agg(preds_m)
    sec = time.time() - t0
    print(f"\n=== MuSR ADULT NARRATIVE REASONING (n={len(items)}, {sec:.1f}s) ===", flush=True)
    res = {"n": len(items), "sec": round(sec, 1), "splits": {}}
    for k in ("murder_mysteries", "object_placements", "team_allocation", "ALL"):
        n, sok, lok, th, th_ok, tr, tht = sn[k]
        _, msok, mlok, *_ = sm[k]
        _, d_on, nll_on = mc_on[k]
        _, d_off, nll_off = mc_off[k]
        len_p, str_p = 100 * lok / n, 100 * sok / n
        mlen_p = 100 * mlok / n
        don_p, doff_p = 100 * d_on / n, 100 * d_off / n
        wth = f"{100*th_ok/th:4.1f}%({th_ok}/{th})" if th else "None"
        noth = f"{100*(lok-th_ok)/(n-th):4.1f}%" if n > th else "None"
        print(
            f"  [{k:17s}] n={n:3d} | CL len={len_p:5.1f}±{_se_pct(lok,n):3.1f}% strict={str_p:5.1f}% "
            f"(masked={mlen_p:5.1f}%, lift={len_p-mlen_p:+5.1f}pt) | th={100*th/n:4.1f}% w/th={wth} no/th={noth} trunc={tr} "
            f"| MC-NLL on={don_p:5.1f}% (off={doff_p:5.1f}%, oow={don_p-doff_p:+5.1f}pt, gNLL={nll_on/n:.3f})",
            flush=True,
        )
        res["splits"][k] = {
            "n": n, "cl_lenient": round(len_p, 2), "cl_strict": round(str_p, 2),
            "cl_masked": round(mlen_p, 2), "think_lift": round(len_p - mlen_p, 2),
            "think_rate": round(100 * th / n, 1), "n_think": th, "th_ok": th_ok, "trunc": tr,
            "mc_on": round(don_p, 2), "mc_off": round(doff_p, 2), "oow_lift": round(don_p - doff_p, 2),
            "gnll_on": round(nll_on / n, 4),
        }
    return res


def eval_quality(model, dev, n_short=60, n_long=60, batch_cl=32):
    t0 = time.time()
    short_items, long_items = load_quality(model.tok, n_short=n_short, n_long=n_long)
    all_items = short_items + long_items

    # 1. Direct-MC (overlay ON vs OFF) via aligned multi-story batching (32 stories in parallel!)
    mc_on, mc_off = defaultdict(lambda: [0, 0, 0.0]), defaultdict(lambda: [0, 0, 0.0])
    for overlay, mc_tbl in ((True, mc_on), (False, mc_off)):
        scores_all = score_questions_aligned(model, all_items, dev, overlay=overlay, batch_q=batch_cl)
        for it, sc in zip(all_items, scores_all):
            ok = int(max(range(len(sc)), key=lambda i: sc[i]) == it["gold"])
            for k in (it["bucket"], "hard" if it["hard"] else "easy", "ALL"):
                mc_tbl[k][0] += 1; mc_tbl[k][1] += ok; mc_tbl[k][2] += -sc[it["gold"]]

    # 2. Closed-loop Normal & Masked on <=7.5k stories (32 stories in parallel, aligned at [ASST]!)
    s_prompts = [it["prompt"] for it in short_items]
    preds_n = run_closed_loop(model, s_prompts, batch=batch_cl, max_gen=4608, max_think=4096, mask_think=False)
    preds_m = run_closed_loop(model, s_prompts, batch=batch_cl, max_gen=96, max_think=0, mask_think=True)

    cl_n = [0, 0, 0, 0, 0]  # n, strict, len, th, th_ok
    cl_m = [0, 0, 0]        # n, strict, len
    for it, rn, rm in zip(short_items, preds_n, preds_m):
        sn_ok, ln_ok = _grade_mc_reply(rn["reply"], it["options"], it["gold"])
        sm_ok, lm_ok = _grade_mc_reply(rm["reply"], it["options"], it["gold"])
        cl_n[0] += 1; cl_n[1] += int(sn_ok); cl_n[2] += int(ln_ok)
        cl_n[3] += int(rn["used_think"]); cl_n[4] += int(rn["used_think"] and ln_ok)
        cl_m[0] += 1; cl_m[1] += int(sm_ok); cl_m[2] += int(lm_ok)

    sec = time.time() - t0
    print(f"\n=== QuALITY LONG ADULT SHORT STORIES (4-way, chance 25.0%, n={len(all_items)}, {sec:.1f}s) ===", flush=True)
    res = {"n": len(all_items), "sec": round(sec, 1), "mc": {}, "cl_short": {}}
    for k in ("<=7.5k", ">7.5k", "easy", "hard", "ALL"):
        n, d_on, nll_on = mc_on[k]
        _, d_off, nll_off = mc_off[k]
        if n == 0:
            continue
        don_p, doff_p = 100 * d_on / n, 100 * d_off / n
        print(
            f"  MC-NLL [{k:6s}] n={n:3d} | overlay ON={don_p:5.1f}±{_se_pct(d_on,n):3.1f}% (gNLL={nll_on/n:.3f}) "
            f"| OFF={doff_p:5.1f}% (gNLL={nll_off/n:.3f}) | OOW lift={don_p-doff_p:+5.1f}pt",
            flush=True,
        )
        res["mc"][k] = {
            "n": n, "mc_on": round(don_p, 2), "mc_off": round(doff_p, 2),
            "oow_lift": round(don_p - doff_p, 2),
            "gnll_on": round(nll_on / n, 4), "gnll_off": round(nll_off / n, 4),
        }
    n_s, sok, lok, th, th_ok = cl_n
    mlok = cl_m[2]
    print(
        f"  CL (<=7.5k, n={n_s}): len={100*lok/n_s:5.1f}% strict={100*sok/n_s:5.1f}% "
        f"| masked={100*mlok/n_s:5.1f}% (lift={100*(lok-mlok)/n_s:+5.1f}pt) | th={100*th/n_s:4.1f}% ({th_ok}/{th})",
        flush=True,
    )
    res["cl_short"] = {
        "n": n_s, "lenient": round(100 * lok / n_s, 2), "strict": round(100 * sok / n_s, 2),
        "masked": round(100 * mlok / n_s, 2), "think_lift": round(100 * (lok - mlok) / n_s, 2),
        "think_rate": round(100 * th / n_s, 1), "n_think": th, "th_ok": th_ok,
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--musr-n", type=int, default=100, help="items per MuSR split (x3)")
    ap.add_argument("--quality-short", type=int, default=60)
    ap.add_argument("--quality-long", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--batch-quality", type=int, default=32)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    print(f"=== ADULT STORY BENCHMARKS (MuSR + QuALITY): {a.ckpt} ===", flush=True)
    model = load(a.ckpt, a.dev).eval()
    musr_res = eval_musr(model, a.dev, n_per_split=a.musr_n, batch=a.batch)
    qual_res = eval_quality(model, a.dev, n_short=a.quality_short, n_long=a.quality_long, batch_cl=a.batch_quality)
    out = {"ckpt": a.ckpt, "musr": musr_res, "quality": qual_res}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"SAVED -> {a.json}", flush=True)


if __name__ == "__main__":
    main()
