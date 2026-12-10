"""Held-out Human-Authored Puzzle Eval (D277): RiddleSense dev (1,021) + FOLIO v2 validation (203).

Scores exact option log-likelihood (length-normalized mean log-prob across choices) with zero `<think>` leakage,
so results track cleanly across pre-`<think>` and Hybrid Thinking checkpoints and future model sizes.

Usage:
    .venv/bin/python runs/diag/puzzle_eval.py path/to/model.pt --dev cuda [--n-rs 400] [--n-folio 203]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from slm.harness import MemFS, Stream, _prefill_aligned, _sel0
from slm.model import load
from slm.tok import ASST, BOS, EOT, USER


def _clean(s):
    return (s or "").replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ").strip()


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
def _score_questions_aligned(model, items, dev, batch_q=32):
    """Exact length-normalized option log-prob scoring across many questions in aligned batches.
    Prefills `batch_q` prompts in lockstep via `_prefill_aligned`, runs ONE `[ASST]` step for all `batch_q`
    questions, then expands only multi-token options to score remaining tokens in parallel."""
    tok = model.tok
    n_tot = len(items)
    results = [None] * n_tot
    order_all = sorted(range(n_tot), key=lambda i: len(items[i][0]))
    for s0 in range(0, n_tot, batch_q):
        part = order_all[s0:s0 + batch_q]
        Q = len(part)
        streams = [Stream(MemFS(), {}, tok) for _ in part]
        for s, idx in zip(streams, part):
            s.user(items[idx][0])
        st = model.init_state(Q, dev)
        if Q > 1 and len({len(s.forced) for s in streams}) > 1:
            ord_p = _prefill_aligned(model, streams, st, overlay=True, dev=dev, want_recent=False)
            part = [part[i] for i in ord_p]
            streams = [streams[i] for i in ord_p]
        else:
            L_p = len(streams[0].forced) - 1
            if L_p > 0:
                rows = [list(s.forced)[:L_p] for s in streams]
                toks_t = torch.tensor(rows, dtype=torch.long, device=dev)
                took = model.prefill(toks_t, st, overlay=True) if model.c.fed_once else 0
                for j in range(took, L_p):
                    model.step(toks_t[:, j], st, overlay=True, thr=0.5, head=False)
        # Step [ASST] once for all Q questions -> token 0 log-probs for every option!
        logits0 = model.step(torch.full((Q,), ASST, dtype=torch.long, device=dev), st, overlay=True, thr=0.5, head=True)
        lps0 = F.log_softmax(logits0.float(), dim=-1)

        opt_ids_q = [[tok.enc(o) + [EOT] for o in items[idx][1]] for idx in part]
        totals_q = [[float(lps0[q, ot[0]]) for ot in opt_ids_q[q]] for q in range(Q)]

        # Collect all options with >1 token (always true since EOT is appended) and expand state across them.
        multi = [(q, oi, opt_ids_q[q][oi]) for q in range(Q) for oi in range(len(opt_ids_q[q])) if len(opt_ids_q[q][oi]) > 1]
        if multi:
            st_m = _expand_state_indices(st, [q for q, _, _ in multi], dev)
            max_l = max(len(ot) for _, _, ot in multi)
            for pos in range(max_l - 1):
                step_t = torch.tensor([ot[pos] if pos < len(ot) - 1 else EOT for _, _, ot in multi], dtype=torch.long, device=dev)
                logits = model.step(step_t, st_m, overlay=True, thr=0.5, head=True)
                lps = F.log_softmax(logits.float(), dim=-1)
                for row_i, (q, oi, ot) in enumerate(multi):
                    if pos + 1 < len(ot):
                        totals_q[q][oi] += float(lps[row_i, ot[pos + 1]])

        for q, idx in enumerate(part):
            results[idx] = [totals_q[q][oi] / len(opt_ids_q[q][oi]) for oi in range(len(opt_ids_q[q]))]
    return results


@torch.no_grad()
def _score_options(model, prompt, options, dev):
    """Return length-normalized mean log-prob for each option string following `[BOS, USER, prompt, ASST]`."""
    tok = model.tok
    pref = [BOS, USER] + tok.enc(prompt) + [ASST]
    st0 = model.init_state(1, dev)
    # Prefill prefix once (excluding ASST, then step ASST cleanly to get exact logits for option tok 0)
    if len(pref) > 1:
        x_p = torch.tensor([pref[:-1]], dtype=torch.long, device=dev)
        if getattr(model.c, "fed_once", False) and len(pref) > 2:
            took = model.prefill(x_p, st0, overlay=True)
            for t in pref[took:-1]:
                model.step(torch.tensor([t], dtype=torch.long, device=dev), st0, overlay=True, thr=0.5, head=False)
        else:
            for t in pref[:-1]:
                model.step(torch.tensor([t], dtype=torch.long, device=dev), st0, overlay=True, thr=0.5, head=False)
    logits0 = model.step(torch.tensor([pref[-1]], dtype=torch.long, device=dev), st0, overlay=True, thr=0.5, head=True)[0]
    lp0 = F.log_softmax(logits0.float(), dim=-1)

    scores = []
    for opt in options:
        otoks = tok.enc(opt) + [EOT]
        if len(otoks) == 1:
            scores.append(float(lp0[otoks[0]]))
            continue
        # Copy minimal state tensors for multi-token options
        total = float(lp0[otoks[0]])
        if len(otoks) > 1:
            # Fast single-option continuation from cloned state
            st = {k: (v.clone() if torch.is_tensor(v) else
                      [z.clone() if torch.is_tensor(z) else z for z in v] if isinstance(v, list) else v)
                  for k, v in st0.items()}
            # Note: nested lists (kv, buf, near) may share sub-tensors; re-run full sequence for multi-token options safely
            full = pref + otoks
            st_c = model.init_state(1, dev)
            # Full parallel forward via model.step (short prompts <= 400 tokens)
            for t in pref[:-1]:
                model.step(torch.tensor([t], dtype=torch.long, device=dev), st_c, overlay=True, thr=0.5, head=False)
            l_cur = model.step(torch.tensor([pref[-1]], dtype=torch.long, device=dev), st_c, overlay=True, thr=0.5, head=True)[0]
            total = float(F.log_softmax(l_cur.float(), dim=-1)[otoks[0]])
            for j in range(len(otoks) - 1):
                l_cur = model.step(torch.tensor([otoks[j]], dtype=torch.long, device=dev), st_c, overlay=True, thr=0.5, head=True)[0]
                total += float(F.log_softmax(l_cur.float(), dim=-1)[otoks[j + 1]])
        scores.append(total / len(otoks))
    return scores


@torch.no_grad()
def _score_options_batched(model, prompt, options, dev):
    """Exact batched scoring of all candidate options for one prompt via parallel `model.step`."""
    tok = model.tok
    pref = [BOS, USER] + tok.enc(prompt) + [ASST]
    opt_ids = [tok.enc(o) + [EOT] for o in options]
    B = len(options)
    st = model.init_state(B, dev)
    if len(pref) > 1:
        x_p = torch.tensor([pref[:-1]] * B, dtype=torch.long, device=dev)
        took = model.prefill(x_p, st, overlay=True) if getattr(model.c, "fed_once", False) and len(pref) > 2 else 0
        for t in pref[took:-1]:
            model.step(torch.full((B,), t, dtype=torch.long, device=dev), st, overlay=True, thr=0.5, head=False)
    logits = model.step(torch.full((B,), pref[-1], dtype=torch.long, device=dev), st, overlay=True, thr=0.5, head=True)
    lps = F.log_softmax(logits.float(), dim=-1)
    totals = [float(lps[i, opt_ids[i][0]]) for i in range(B)]
    max_l = max(len(o) for o in opt_ids)
    for j in range(max_l - 1):
        step_t = torch.tensor([opt_ids[i][j] if j < len(opt_ids[i]) - 1 else EOT for i in range(B)], dtype=torch.long, device=dev)
        logits = model.step(step_t, st, overlay=True, thr=0.5, head=True)
        lps = F.log_softmax(logits.float(), dim=-1)
        for i in range(B):
            if j + 1 < len(opt_ids[i]):
                totals[i] += float(lps[i, opt_ids[i][j + 1]])
    return [totals[i] / len(opt_ids[i]) for i in range(B)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    _repo_data = Path(__file__).resolve().parents[2] / "data/puzzles/raw"
    _default_raw = str(_repo_data if _repo_data.exists() else Path("/home/lucas/agents/slm/data/puzzles/raw"))
    ap.add_argument("--raw-dir", default=_default_raw)
    ap.add_argument("--n-rs", type=int, default=300)
    ap.add_argument("--n-folio", type=int, default=203)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    model = load(a.ckpt, a.dev)
    raw = Path(a.raw_dir)

    # 1. RiddleSense dev (5-way MC, chance = 20.0%)
    rs_rows = [json.loads(l) for l in (raw / "rs_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:a.n_rs]
    rs_items, rs_gold = [], []
    for d in rs_rows:
        q = d["question"]
        stem = _clean(q["stem"])
        opts = [_clean(c["text"]) for c in q["choices"]]
        labels = [c["label"] for c in q["choices"]]
        if d["answerKey"] not in labels:
            continue
        rs_gold.append(labels.index(d["answerKey"]))
        rs_items.append((f"{stem} Options: {'; '.join(opts)}", opts))
    rs_scores = _score_questions_aligned(model, rs_items, a.dev, batch_q=a.batch)
    rs_n = len(rs_items)
    rs_ok = sum(int(max(range(len(sc)), key=sc.__getitem__) == g) for sc, g in zip(rs_scores, rs_gold))
    rs_nll = sum(-sc[g] for sc, g in zip(rs_scores, rs_gold))

    # 2. FOLIO v2 validation (3-way True/False/Uncertain, chance = 33.3%)
    fo_rows = [json.loads(l) for l in (raw / "folio_v2_validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:a.n_folio]
    fo_opts = ["True", "False", "Uncertain"]
    fo_items, fo_gold = [], []
    for d in fo_rows:
        lab = _clean(d.get("label", ""))
        if lab not in fo_opts:
            continue
        fo_gold.append(fo_opts.index(lab))
        prompt = f"{_clean(d['premises'])}\n\nBased on the premises above, is the following conclusion True, False, or Uncertain?\nConclusion: {_clean(d['conclusion'])}"
        fo_items.append((prompt, fo_opts))
    fo_scores = _score_questions_aligned(model, fo_items, a.dev, batch_q=a.batch)
    fo_n = len(fo_items)
    fo_ok = sum(int(max(range(len(sc)), key=sc.__getitem__) == g) for sc, g in zip(fo_scores, fo_gold))
    fo_nll = sum(-sc[g] for sc, g in zip(fo_scores, fo_gold))

    res = {
        "ckpt": a.ckpt,
        "riddlesense_dev": {"acc": rs_ok / max(rs_n, 1), "ok": rs_ok, "n": rs_n, "nll": rs_nll / max(rs_n, 1), "chance": 0.20},
        "folio_v2_val": {"acc": fo_ok / max(fo_n, 1), "ok": fo_ok, "n": fo_n, "nll": fo_nll / max(fo_n, 1), "chance": 1 / 3},
    }
    print(f"=== PUZZLE EVAL (D277 held-out): {a.ckpt} ===")
    print(f"  RiddleSense dev (5-way, chance 20.0%): {rs_ok}/{rs_n} ({100*rs_ok/max(rs_n,1):.1f}%) | gold mNLL={rs_nll/max(rs_n,1):.3f}")
    print(f"  FOLIO v2 val    (3-way, chance 33.3%): {fo_ok}/{fo_n} ({100*fo_ok/max(fo_n,1):.1f}%) | gold mNLL={fo_nll/max(fo_n,1):.3f}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
