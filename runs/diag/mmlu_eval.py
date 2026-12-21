#!/usr/bin/env python3
"""Held-out MMLU Benchmark Eval (D105 TEST ONLY): Hendrycks 57-subject MMLU.

Evaluates a checkpoint on `data/bench/mmlu/test/*.csv` (with `dev/*.csv` for 5-shot) in two modes:
  1. `mc_text` (0-shot `Options: a; b; c; d` length-normalized option log-prob — matches `slm`'s
     native MC format in `puzzle_eval.py` / `eval_adult_stories.py`, zero `<think>` leakage).
  2. `letter_5shot` (standard 5-shot Hendrycks A/B/C/D single-token log-prob using official `dev/`
     examples as prior turns — directly comparable to published MMLU 5-shot scores).

Usage:
    PYTHONPATH=build/wt-main .venv/bin/python runs/diag/mmlu_eval.py path/to/model.pt --dev cuda
    PYTHONPATH=build/wt-main .venv/bin/python runs/diag/mmlu_eval.py path/to/model.pt --dev cuda --per-subject 0 --mode both
"""
import argparse
import csv
import json
import math
import random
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

from runs.diag.puzzle_eval import _clean, _score_questions_aligned
from slm.harness import MemFS, Stream, _prefill_aligned
from slm.model import load
from slm.tok import ASST, EOT

SUBJECT_GROUP = {
    # STEM (18)
    "abstract_algebra": "STEM",
    "astronomy": "STEM",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM",
    "high_school_physics": "STEM",
    "high_school_statistics": "STEM",
    "machine_learning": "STEM",
    # Humanities (13)
    "formal_logic": "Humanities",
    "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "international_law": "Humanities",
    "jurisprudence": "Humanities",
    "logical_fallacies": "Humanities",
    "moral_disputes": "Humanities",
    "moral_scenarios": "Humanities",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "professional_law": "Humanities",
    "world_religions": "Humanities",
    # Social Sciences (12)
    "econometrics": "Social Sciences",
    "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences",
    "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences",
    "high_school_psychology": "Social Sciences",
    "human_sexuality": "Social Sciences",
    "professional_psychology": "Social Sciences",
    "public_relations": "Social Sciences",
    "security_studies": "Social Sciences",
    "sociology": "Social Sciences",
    "us_foreign_policy": "Social Sciences",
    # Other (14)
    "anatomy": "Other",
    "business_ethics": "Other",
    "clinical_knowledge": "Other",
    "college_medicine": "Other",
    "global_facts": "Other",
    "human_aging": "Other",
    "management": "Other",
    "marketing": "Other",
    "medical_genetics": "Other",
    "miscellaneous": "Other",
    "nutrition": "Other",
    "professional_accounting": "Other",
    "professional_medicine": "Other",
    "virology": "Other",
}

LETTERS = ("A", "B", "C", "D")


def _load_csv(path):
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 6:
                continue
            q = _clean(row[0])
            opts = tuple(_clean(row[i]) for i in range(1, 5))
            ans = _clean(row[5]).upper()
            if q and all(opts) and ans in LETTERS:
                rows.append((q, opts, LETTERS.index(ans)))
    return rows


def load_mmlu(data_dir, per_subject=20, seed=0):
    test_dir = Path(data_dir) / "test"
    dev_dir = Path(data_dir) / "dev"
    csvs = sorted(test_dir.glob("*_test.csv"))
    assert len(csvs) == 57, f"expected 57 MMLU test CSVs in {test_dir}, found {len(csvs)}"
    rng = random.Random(seed)
    items = []
    devs = {}
    for p in csvs:
        subj = p.name[:-len("_test.csv")]
        assert subj in SUBJECT_GROUP, f"unmapped MMLU subject: {subj}"
        rows = _load_csv(p)
        if per_subject > 0 and len(rows) > per_subject:
            rows = rng.sample(rows, per_subject)
        for q, opts, gold_i in rows:
            items.append((subj, SUBJECT_GROUP[subj], q, opts, gold_i))
        dp = dev_dir / f"{subj}_dev.csv"
        devs[subj] = _load_csv(dp)[:5] if dp.exists() else []
    return items, devs


def _fmt_letter_q(subj, q, opts):
    label = subj.replace("_", " ")
    return (
        f"Subject: {label}\n{q}\n"
        f"A. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\n"
        f"Answer with a single letter (A, B, C, or D):"
    )


@torch.no_grad()
def eval_mc_text(model, items, dev, batch_q=32):
    """0-shot `Options: a; b; c; d` length-normalized option log-prob."""
    t0 = time.time()
    q_items = []
    for subj, grp, q, opts, gold_i in items:
        label = subj.replace("_", " ")
        prompt = f"Subject: {label}\n{q}\nOptions: " + "; ".join(opts)
        q_items.append((prompt, list(opts)))
    scores_all = _score_questions_aligned(model, q_items, dev, batch_q=batch_q)
    return _summarize(items, scores_all, time.time() - t0)


@torch.no_grad()
def eval_letter_5shot(model, items, devs, dev, batch_q=32):
    """Standard 5-shot Hendrycks A/B/C/D single-token log-prob using official `dev/` turns."""
    t0 = time.time()
    tok = model.tok
    letter_ids = [tok.enc(ch)[0] for ch in LETTERS]
    assert all(len(tok.enc(ch)) == 1 for ch in LETTERS), "A/B/C/D must encode as 1 token"

    n_tot = len(items)
    scores_all = [None] * n_tot
    # Group by length for efficient aligned prefill
    streams_meta = []
    for i, (subj, grp, q, opts, gold_i) in enumerate(items):
        s = Stream(MemFS(), {}, tok)
        for dq, dopts, dgold in devs.get(subj, ())[:5]:
            s.user(_fmt_letter_q(subj, dq, dopts))
            s.forced.extend(tok.enc(LETTERS[dgold]) + [EOT])
        s.user(_fmt_letter_q(subj, q, opts))
        streams_meta.append((len(s.forced), i, s))
    streams_meta.sort(key=lambda x: x[0])

    for s0 in range(0, n_tot, batch_q):
        chunk = streams_meta[s0:s0 + batch_q]
        Q = len(chunk)
        part_idx = [c[1] for c in chunk]
        streams = [c[2] for c in chunk]
        st = model.init_state(Q, dev)
        if Q > 1 and len({len(s.forced) for s in streams}) > 1:
            ord_p = _prefill_aligned(model, streams, st, overlay=True, dev=dev, want_recent=False)
            part_idx = [part_idx[k] for k in ord_p]
        else:
            L_p = len(streams[0].forced) - 1
            if L_p > 0:
                rows = [list(s.forced)[:L_p] for s in streams]
                toks_t = torch.tensor(rows, dtype=torch.long, device=dev)
                took = model.prefill(toks_t, st, overlay=True) if model.c.fed_once else 0
                for j in range(took, L_p):
                    model.step(toks_t[:, j], st, overlay=True, thr=0.5, head=False)
        logits0 = model.step(torch.full((Q,), ASST, dtype=torch.long, device=dev), st, overlay=True, thr=0.5, head=True)
        lps0 = F.log_softmax(logits0.float(), dim=-1)
        for q_i, orig_idx in enumerate(part_idx):
            scores_all[orig_idx] = [float(lps0[q_i, lid]) for lid in letter_ids]
        del st, logits0, lps0
    return _summarize(items, scores_all, time.time() - t0)


def _summarize(items, scores_all, elapsed):
    ok_tot = 0
    gnll_sum = 0.0
    by_grp = defaultdict(lambda: [0, 0])
    by_subj = defaultdict(lambda: [0, 0])
    for (subj, grp, _q, _opts, gold_i), sc in zip(items, scores_all):
        pred_i = max(range(len(sc)), key=lambda j: sc[j])
        ok = int(pred_i == gold_i)
        ok_tot += ok
        gnll_sum += -sc[gold_i]
        by_grp[grp][0] += ok
        by_grp[grp][1] += 1
        by_subj[subj][0] += ok
        by_subj[subj][1] += 1
    n = len(items)
    acc = ok_tot / max(1, n)
    se = math.sqrt(acc * (1.0 - acc) / max(1, n))
    grp_out = {g: {"ok": v[0], "n": v[1], "acc": round(100.0 * v[0] / max(1, v[1]), 2)} for g, v in sorted(by_grp.items())}
    subj_out = {s: {"ok": v[0], "n": v[1], "acc": round(100.0 * v[0] / max(1, v[1]), 2)} for s, v in sorted(by_subj.items())}
    return {
        "n": n,
        "ok": ok_tot,
        "acc": round(100.0 * acc, 2),
        "se": round(100.0 * se, 2),
        "gold_mnll": round(gnll_sum / max(1, n), 4),
        "sec": round(elapsed, 1),
        "by_group": grp_out,
        "by_subject": subj_out,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Hendrycks 57-subject MMLU evaluation for slm")
    ap.add_argument("ckpt")
    ap.add_argument("--data-dir", default=str(ROOT / "data/bench/mmlu"))
    ap.add_argument("--per-subject", type=int, default=20, help="stratified questions per subject (20 -> 1,140 Qs; 0 -> full 14,042 Qs)")
    ap.add_argument("--mode", choices=("mc_text", "letter_5shot", "both"), default="both")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--gpu-gb", type=float, default=11.0)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    if a.dev == "cuda" and a.gpu_gb > 0:
        total_gb = torch.cuda.get_device_properties(0).total_memory / (2 ** 30)
        if a.gpu_gb < total_gb:
            torch.cuda.set_per_process_memory_fraction(min(0.95, a.gpu_gb / total_gb))

    items, devs = load_mmlu(a.data_dir, per_subject=a.per_subject, seed=a.seed)
    m = load(a.ckpt, a.dev).eval()
    print(f"=== MMLU EVAL ({len(items)} Qs across 57 subjects, per_subj={a.per_subject}): {a.ckpt} ({m.n_params():,} base, dev={a.dev}) ===", flush=True)
    out = {"ckpt": a.ckpt, "base_params": m.n_params(), "per_subject": a.per_subject, "n": len(items)}

    if a.mode in ("mc_text", "both"):
        r = eval_mc_text(m, items, a.dev, batch_q=a.batch)
        out["mc_text"] = r
        gs = " | ".join(f"{g}:{v['acc']:5.1f}%" for g, v in r["by_group"].items())
        print(f"  [mc_text 0-shot  ] {r['ok']:5d}/{r['n']} ({r['acc']:5.2f}±{r['se']:4.2f}%) | gNLL={r['gold_mnll']:.3f} | {gs} ({r['sec']}s)", flush=True)

    if a.mode in ("letter_5shot", "both"):
        r5 = eval_letter_5shot(m, items, devs, a.dev, batch_q=a.batch)
        out["letter_5shot"] = r5
        gs = " | ".join(f"{g}:{v['acc']:5.1f}%" for g, v in r5["by_group"].items())
        print(f"  [letter 5-shot   ] {r5['ok']:5d}/{r5['n']} ({r5['acc']:5.2f}±{r5['se']:4.2f}%) | gNLL={r5['gold_mnll']:.3f} | {gs} ({r5['sec']}s)", flush=True)

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"SAVED -> {a.json}", flush=True)


if __name__ == "__main__":
    main()
