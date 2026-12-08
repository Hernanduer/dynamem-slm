"""Held-out Human-Authored Puzzle Eval (D277): RiddleSense dev (1,021) + FOLIO v2 validation (203).

Scores exact option log-likelihood (length-normalized mean log-prob across choices) with zero `<think>` leakage,
so results track cleanly across pre-`<think>` and Hybrid Thinking checkpoints and future model sizes.

Usage:
    .venv/bin/python runs/diag/puzzle_eval.py path/to/model.pt --dev cuda [--n-rs 400] [--n-folio 203]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from slm.model import load
from slm.tok import ASST, BOS, EOT, USER


def _clean(s):
    return (s or "").replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ").strip()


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
    ap.add_argument("--raw-dir", default="/home/lucas/agents/slm/data/puzzles/raw")
    ap.add_argument("--n-rs", type=int, default=300)
    ap.add_argument("--n-folio", type=int, default=203)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    model = load(a.ckpt, a.dev)
    raw = Path(a.raw_dir)

    # 1. RiddleSense dev (5-way MC, chance = 20.0%)
    rs_rows = [json.loads(l) for l in (raw / "rs_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:a.n_rs]
    rs_ok = rs_n = 0
    rs_nll = 0.0
    for d in rs_rows:
        q = d["question"]
        stem = _clean(q["stem"])
        opts = [_clean(c["text"]) for c in q["choices"]]
        labels = [c["label"] for c in q["choices"]]
        if d["answerKey"] not in labels:
            continue
        gold_i = labels.index(d["answerKey"])
        prompt = f"{stem} Options: {'; '.join(opts)}"
        sc = _score_options_batched(model, prompt, opts, a.dev)
        pred_i = max(range(len(sc)), key=sc.__getitem__)
        rs_ok += int(pred_i == gold_i)
        rs_nll += -sc[gold_i]
        rs_n += 1

    # 2. FOLIO v2 validation (3-way True/False/Uncertain, chance = 33.3%)
    fo_rows = [json.loads(l) for l in (raw / "folio_v2_validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:a.n_folio]
    fo_opts = ["True", "False", "Uncertain"]
    fo_ok = fo_n = 0
    fo_nll = 0.0
    for d in fo_rows:
        lab = _clean(d.get("label", ""))
        if lab not in fo_opts:
            continue
        gold_i = fo_opts.index(lab)
        prompt = f"{_clean(d['premises'])}\n\nBased on the premises above, is the following conclusion True, False, or Uncertain?\nConclusion: {_clean(d['conclusion'])}"
        sc = _score_options_batched(model, prompt, fo_opts, a.dev)
        pred_i = max(range(len(sc)), key=sc.__getitem__)
        fo_ok += int(pred_i == gold_i)
        fo_nll += -sc[gold_i]
        fo_n += 1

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
