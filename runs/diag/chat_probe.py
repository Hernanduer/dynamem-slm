"""Run the extensible human-style chat evaluation suite against an SLM checkpoint via slm.harness.Session.

Usage:
    PYTHONPATH=build/wt-main OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= .venv/bin/python runs/diag/chat_probe.py CKPT
"""
import argparse
import json
import re
import tempfile
from pathlib import Path

import torch

from slm.harness import DirFS, Session, SetDir
from slm.model import load


def _contains_ci(haystack, needle):
    if len(needle) <= 2 and needle.isalpha():
        return re.search(rf"\b{re.escape(needle)}\b", haystack) is not None
    return needle.lower() in haystack.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--suite", default=str(Path(__file__).with_name("human_chat_prompts.json")))
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--rep", type=float, default=1.12)
    ap.add_argument("--ngram", type=int, default=4)
    ap.add_argument("--json", help="optional JSON output path")
    a = ap.parse_args()

    model = load(a.ckpt, a.dev)
    suite = json.loads(Path(a.suite).read_text(encoding="utf-8"))
    results = []
    checks_passed = 0
    checks_total = 0
    concise_ok = 0
    turns_total = 0
    total_thoughts = 0

    print(f"=== HUMAN CHAT PROBE: {a.ckpt} ({model.n_params():,} base weights, dev={a.dev}) ===")
    for s in suite["sessions"]:
        print(f"\n--- [{s['id']}] {s['desc']} ---")
        with tempfile.TemporaryDirectory() as td:
            sess = Session(model, DirFS(td), SetDir(td), thr=a.thr, temp=a.temp,
                           rep_penalty=a.rep, no_repeat_ngram=a.ngram)
            s_out = {"id": s["id"], "turns": []}
            for t in s["turns"]:
                turns_total += 1
                pos0, pass0 = sess.state["pos"], float(sess.state["passes"])
                ans_raw, _calls = sess.send(t["user"])
                ans = ans_raw.strip()
                n_tok = max(1, sess.state["pos"] - pos0)
                lpt = (float(sess.state["passes"]) - pass0) / n_tok
                words = ans.split()
                n_w = len(words)
                th = [" | ".join(model.tok.dec(item).strip() for item in chain) for chain in sess.thoughts if chain]
                total_thoughts += len(th)
                ok_parts = []
                if "expect_contains" in t:
                    checks_total += 1
                    hit = all(_contains_ci(ans, kw) for kw in t["expect_contains"])
                    checks_passed += int(hit)
                    ok_parts.append(f"contains={hit}")
                if "expect_any" in t:
                    checks_total += 1
                    hit = any(_contains_ci(ans, kw) for kw in t["expect_any"])
                    checks_passed += int(hit)
                    ok_parts.append(f"any={hit}")
                if "forbid_contains" in t:
                    checks_total += 1
                    hit = not any(_contains_ci(ans, kw) for kw in t["forbid_contains"])
                    checks_passed += int(hit)
                    ok_parts.append(f"clean={hit}")
                mw = t.get("max_words", 80)
                is_concise = (1 <= n_w <= mw)
                concise_ok += int(is_concise)
                status = " ".join(ok_parts) + f" words={n_w}/{mw} loops={lpt:.2f} th={len(th)}"
                print(f"  U: {t['user']}")
                if th:
                    print(f"  T: {th[:6]}")
                print(f"  A: {ans[:220]}{'...' if len(ans) > 220 else ''}")
                print(f"     [{status}]")
                s_out["turns"].append({
                    "user": t["user"], "answer": ans, "thoughts": th,
                    "words": n_w, "loops": round(lpt, 3), "checks": ok_parts, "concise": is_concise,
                })
            results.append(s_out)

    summary = {
        "ckpt": a.ckpt,
        "params": model.n_params(),
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks_pct": round(100.0 * checks_passed / max(1, checks_total), 1),
        "concise_ok": concise_ok,
        "turns_total": turns_total,
        "concise_pct": round(100.0 * concise_ok / max(1, turns_total), 1),
        "total_thoughts": total_thoughts,
        "sessions": results,
    }
    print(f"\n=== SUMMARY: checks={checks_passed}/{checks_total} ({summary['checks_pct']}%) | "
          f"concise={concise_ok}/{turns_total} ({summary['concise_pct']}%) | thoughts_emitted={total_thoughts} ===")
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
