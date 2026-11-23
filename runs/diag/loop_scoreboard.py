"""Render a side-by-side Markdown scoreboard from one or more `loop_bench.py` JSON files.

Usage:
    python runs/diag/loop_scoreboard.py build/loop-bench/*.json [--base exp-mix5-u1h2-mhc4-2k/model.pt]
"""
import argparse
import json
from pathlib import Path


def load_entries(paths):
    entries = {}
    for p in paths:
        data = json.loads(Path(p).read_text())
        if "eval" in data:
            label = "/".join(Path(data["ckpt"]).parts[-2:])
            entries[label] = data
        else:
            for k, v in data.items():
                entries[k] = v
    return entries


def fmt_md_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---:" if i > 0 else "---" for i in range(len(headers))) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--base", help="label to put first as reference baseline")
    a = ap.parse_args()
    entries = load_entries(a.jsons)
    keys = list(entries)
    if a.base and a.base in keys:
        keys.remove(a.base)
        keys.insert(0, a.base)

    def short(k):
        return k.replace("/model.pt", "").replace("exp-mix5-", "")

    print("## 1. Core Reasoning, Drift & Depth (`loop_bench.py` Axes 1–3, 6)")
    h1 = ["Run", "Params", "Eval", "Logic", "8p", "Mem/Far", "Drift (cat/cp/rw)", "Reach 8-11 / 12-15 / 16+", "WordMath (3s)", "MemMath", "Muted"]
    r1 = []
    for k in keys:
        d = entries[k]
        ev, rc, t3, si = d["eval"], d["reach"]["bands"], d["tier3"], d["silent"]
        dr = ev["drift_all_minus_gated"]
        r1.append([
            short(k), f"{d['params']:,}",
            f"{ev['all']:.2f}%", f"{ev['logic']:.2f}%", f"{ev['every_loop']:.2f}%", f"{ev['memory_far']:.1f}%",
            f"{dr.get('concat', 0):+.0f}/{dr.get('copy', 0):+.0f}/{dr.get('recall_write', 0):+.0f}",
            f"{rc['8-11']['ans']:.1f}/{rc['12-15']['ans']:.1f}/{rc['16+']['ans']:.1f}",
            f"{t3['wm_all']:.1f}% ({t3['wm_3step']:.1f}%)", f"{t3['mm_all']:.1f}%", f"{si['muted_gated']:.1f}%",
        ])
    print(fmt_md_table(h1, r1))

    print("\n## 2. Open-Text Deliberation, Outside Zero-Shot (D105) & Decode Latency (Axes 4–5, 7–8)")
    has_ext = any(any(x in entries[k].get("outside", {}) for x in ("stepgame", "clutrr", "boxes")) for k in keys)
    h2 = ["Run", "Pooled 1p/g/2p/3p", "BoolQ g (2p)", "SQuAD2 g (2p)", ">1p% (dec0-2)", "AUROC", "PW MC/NLL", "bAbI MC/NLL", "MCTest MC/NLL"]
    if has_ext:
        h2 += ["StepGame MC/NLL", "CLUTRR MC/NLL", "Boxes Ex/NLL"]
    h2 += ["Decode 1p/4p/g (ms)"]
    r2 = []
    for k in keys:
        d = entries[k]
        po, ks = d["open_text"]["pooled"], d["open_text"]["key_sources"]
        ou, dc = d.get("outside", {}), d.get("decode", {})
        pw, ba, mc = ou.get("proofwriter", {}), ou.get("babi", {}), ou.get("mctest", {})
        sg, cl, bx = ou.get("stepgame", {}), ou.get("clutrr", {}), ou.get("boxes", {})
        bq, sq = ks["boolq"], ks["squad2"]
        row = [
            short(k),
            f"{po['1p']:.4f}/{po['gated']:.4f}/{po['2p']:.4f}/{po['3p']:.4f}",
            f"{bq['gated']:.4f} ({bq['2p']:.4f})",
            f"{sq['gated']:.4f} ({sq['2p']:.4f})",
            f"{po['gt1_pct']:.1f}% ({po['easy_dec02_p']:.3f}p)",
            f"{po['auroc']:.3f}" if "auroc" in po else "-",
            f"{pw.get('gated_mc', '-')}%/{pw.get('gated_nll', '-')}" if pw else "-",
            f"{ba.get('gated_mc', '-')}%/{ba.get('gated_nll', '-')}" if ba else "-",
            f"{mc.get('gated_mc', '-')}%/{mc.get('gated_nll', '-')}" if mc else "-",
        ]
        if has_ext:
            row += [
                f"{sg.get('gated_mc', '-')}%/{sg.get('gated_nll', '-')}" if sg else "-",
                f"{cl.get('gated_mc', '-')}%/{cl.get('gated_nll', '-')}" if cl else "-",
                f"{bx.get('gated_mc', '-')}%/{bx.get('gated_nll', '-')}" if bx else "-",
            ]
        row.append(f"{dc['ms_1p']:.2f}/{dc['ms_4p']:.2f}/{dc['ms_gated']:.2f}" if dc else "-")
        r2.append(row)
    print(fmt_md_table(h2, r2))


if __name__ == "__main__":
    main()
