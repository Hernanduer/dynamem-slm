"""Held-Out Live Autoregressive OOV-in-Task Reasoning Probe (D231 Phase 2, D232, v17-t3).

Tests whether the model can encounter 100% UNSEEN byte-spelled OOV words (from the 15% disjoint held
SimpleWiktionary split, ZERO training overlap!) embedded inside real reasoning tasks with ZERO user hint:
  1. Spot the byte-spelled unknown word and autonomously emit `<load>def_{c0}_{c1}<end>`.
  2. Grasp the in-vocab definition from the loaded 128 KB `dM` overlay (zero definitions in KV window).
  3. Apply that definition to solve the task across 4 reasoning sub-types + controls:
     - `entity_match` (Sub-type A, 2/3 same-prefix OOV entities -> zero surface shortcut, chance 33–50%)
     - `rule_branch`  (Sub-type B, `Rule: say x if w means desc, else say y`, 50/50 True/False)
     - `sem_verify`   (Sub-type C, `Quick check: does w mean desc?`, 50/50 yes/no)
     - `chain_oov`    (Sub-type D, 2/3-hop equality chain ending in OOV word -> definition EM & F1)
     - `two_prefix`   (Live mid-conversation 2-prefix zero-hint switch across two unseen OOV tasks)
     - `same_pref_miss` (Same-prefix absent OOV word -> "it does not say")
     - `invocab_ctrl` (Pure in-vocab reasoning tasks -> 0.0% false-positive `<load>` rate!)

Usage:
  PYTHONPATH=build/wt-main OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= .venv/bin/python runs/diag/oov_task_probe.py CKPT [--dev cpu]
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/home/lucas/agents/slm")
if not Path("slm").is_dir() and str(ROOT / "build/wt-main") not in sys.path:
    sys.path.insert(0, str(ROOT / "build/wt-main"))

from slm.harness import MemFS, Session
from slm.model import load
from slm.stories import WikiSheets
from slm.tasks import PEOPLE, THINGS, World, _oov_format_lines, _oov_task_index, cap, pack_sheets
from slm.tok import Vocab


def _norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def _final_ans(s):
    """Extract final decision after 'So ' in recall-then-solve answers, or full text if single-word."""
    low = s.strip()
    m = re.search(r"\bso\s+([A-Za-z0-9]+)\s*[.!?]?\s*$", low, flags=re.IGNORECASE)
    return _norm(m.group(1)) if m else _norm(low)


def _tok_f1(pred, gold):
    p, g = _norm(pred).split(), _norm(gold).split()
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
    pr, rc = hit / len(p), hit / len(g)
    return 2 * pr * rc / (pr + rc)


def build_held_oov_sets(tok, max_prefixes=16, seed=2312, ref_tok=None):
    """Build disjoint held-out 2-letter prefix dictionary sheets `def_{c0}_{c1}` (each with >=3 clean held OOV words)."""
    held = WikiSheets.load_common_oov_defs(tok, ref_tok, "held") if ref_tok is not None else WikiSheets.load_oov_defs(tok, "held")
    by_p, prefs, _, _ = _oov_task_index(tok, held)
    rng = random.Random(seed)
    prefs_shuf = list(prefs)
    rng.shuffle(prefs_shuf)
    picked = prefs_shuf[:max_prefixes]
    sheets_meta = []
    for pref in picked:
        buck = list(by_p[pref])
        rng.shuffle(buck)
        n_abs = min(2, max(1, len(buck) // 4))
        entries, absent = buck[:-n_abs], buck[-n_abs:]
        raw = [(x[0], x[1], x[2]) for x in entries]
        txt, kept_raw = _oov_format_lines(rng, tok, raw, 3 * 256 - 1)
        kept_w = {x[0] for x in kept_raw}
        kept = [x for x in entries if x[0] in kept_w]
        if len(kept) >= 2:
            sheets_meta.append({"pref": pref, "head": f"def_{pref[0]}_{pref[1]}", "txt": txt, "kept": kept, "absent": absent})
    return sheets_meta


@torch.no_grad()
def run_probe(model, dev, sweeps=4, n_cases=16, seed=2312, verbose=True, ref_tok=None):
    tok, C = model.tok, model.c.chunk
    rng = random.Random(seed)
    sheets_meta = build_held_oov_sets(tok, max_prefixes=max(n_cases, 16), seed=seed, ref_tok=ref_tok)
    sets = {}
    for sm in sheets_meta:
        sh = torch.tensor(pack_sheets([sm["txt"]], C, tok), dtype=torch.long, device=dev)
        sets[sm["head"]] = model.write_set(sh, sweeps=sweeps)[0].cpu()
    empty_sets = {h: torch.zeros_like(v) for h, v in sets.items()}

    single_things = [x for x in THINGS if x in tok and len(tok.enc(x)) == 1]
    single_names = [cap(x) for x in PEOPLE if x in tok and len(tok.enc(x)) == 1]

    def _ask_one(prompt, use_sets, expected_head=None, max_gen=64):
        sess = Session(model, MemFS(), sets=use_sets, max_gen=max_gen)
        ans, calls = sess.send(prompt)
        loaded = sorted(sess.stream.loaded)
        th_strs = [" | ".join(tok.dec(step).strip() for step in ch) for ch in sess.thoughts]
        load_ok = (loaded == [expected_head]) if expected_head else (len(loaded) == 0)
        return ans.strip(), loaded, load_ok, th_strs

    stats = {}

    # 1. Sub-type A: Entity match (2 same-prefix OOV words -> zero surface shortcut!)
    a_ok = a_load = a_off = a_th = a_n = 0
    a_samples = []
    for i in range(n_cases):
        sm = sheets_meta[i % len(sheets_meta)]
        items = rng.sample(sm["kept"], 2)
        ps = rng.sample(single_names, 2)
        win = rng.randrange(2)
        _, _, _, core_t, kw_t = items[win]
        gold = ps[win]
        q = f"{ps[0]} studied {items[0][0]}. {ps[1]} studied {items[1][0]}. Who studied something matching: {core_t}?"
        ans, ld, lok, th = _ask_one(q, sets, sm["head"], max_gen=128)
        ans0, _, _, _ = _ask_one(q, empty_sets, sm["head"], max_gen=128)
        ok = _final_ans(ans) == _norm(gold)
        ok0 = _final_ans(ans0) == _norm(gold)
        a_n += 1; a_ok += int(ok); a_load += int(lok); a_off += int(ok0); a_th += int(len(th) >= 2)
        if len(a_samples) < 3:
            a_samples.append((sm["head"], q, ans, gold, ld, th))
    stats["entity_match"] = {"acc": round(100 * a_ok / a_n, 1), "load": round(100 * a_load / a_n, 1),
                             "off_acc": round(100 * a_off / a_n, 1), "n": a_n}

    # 2. Sub-type B: Conditional rule branching (50% True / 50% False)
    b_ok = b_load = b_off = b_n = 0
    b_samples = []
    for i in range(n_cases):
        sm = sheets_meta[i % len(sheets_meta)]
        t_it, o_it = rng.sample(sm["kept"], 2)
        x_opt, y_opt = rng.sample(single_things, 2)
        holds = (i % 2 == 0)
        desc = t_it[3] if holds else o_it[3]
        gold = x_opt if holds else y_opt
        q = f"Rule: say {x_opt} if {t_it[0]} means {desc}, else say {y_opt}."
        ans, ld, lok, th = _ask_one(q, sets, sm["head"], max_gen=96)
        ans0, _, _, _ = _ask_one(q, empty_sets, sm["head"], max_gen=96)
        ok = _final_ans(ans) == _norm(gold)
        ok0 = _final_ans(ans0) == _norm(gold)
        b_n += 1; b_ok += int(ok); b_load += int(lok); b_off += int(ok0)
        if len(b_samples) < 3:
            b_samples.append((sm["head"], holds, q, ans, gold, ld, th))
    stats["rule_branch"] = {"acc": round(100 * b_ok / b_n, 1), "load": round(100 * b_load / b_n, 1),
                            "off_acc": round(100 * b_off / b_n, 1), "n": b_n}

    # 3. Sub-type C: Semantic Yes/No verification (50% Yes / 50% No)
    c_ok = c_load = c_off = c_n = 0
    for i in range(n_cases):
        sm = sheets_meta[i % len(sheets_meta)]
        t_it, o_it = rng.sample(sm["kept"], 2)
        holds = (i % 2 == 0)
        desc = t_it[3] if holds else o_it[3]
        gold = "yes" if holds else "no"
        q = f"Quick check: does {t_it[0]} mean {desc}?"
        ans, ld, lok, th = _ask_one(q, sets, sm["head"], max_gen=96)
        ans0, _, _, _ = _ask_one(q, empty_sets, sm["head"], max_gen=96)
        c_n += 1; c_ok += int(_final_ans(ans) == gold); c_load += int(lok); c_off += int(_final_ans(ans0) == gold)
    stats["sem_verify"] = {"acc": round(100 * c_ok / c_n, 1), "load": round(100 * c_load / c_n, 1),
                           "off_acc": round(100 * c_off / c_n, 1), "n": c_n}

    # 4. Sub-type D: Multi-hop chain ending in OOV word -> definition resolution
    d_em = d_f1 = d_load = d_off_f1 = d_n = 0
    d_samples = []
    for i in range(min(n_cases, 12)):
        sm = sheets_meta[i % len(sheets_meta)]
        t_it = rng.choice(sm["kept"])
        ns = rng.sample(single_things, 3 if i % 2 else 2)
        if len(ns) == 2:
            q = f"Suppose {ns[0]} is {ns[1]}, and {ns[1]} is {t_it[0]}. What does {ns[0]} mean?"
        else:
            q = f"Suppose {ns[0]} is {ns[1]}, {ns[1]} is {ns[2]}, and {ns[2]} is {t_it[0]}. What does {ns[0]} mean?"
        gold = t_it[2]
        ans, ld, lok, th = _ask_one(q, sets, sm["head"], max_gen=64)
        ans0, _, _, _ = _ask_one(q, empty_sets, sm["head"], max_gen=64)
        d_n += 1; d_em += int(_norm(ans) == _norm(gold)); d_f1 += _tok_f1(ans, gold)
        d_off_f1 += _tok_f1(ans0, gold); d_load += int(lok)
        if len(d_samples) < 2:
            d_samples.append((sm["head"], q, ans, gold, ld, th))
    stats["chain_oov"] = {"em": round(100 * d_em / d_n, 1), "f1": round(100 * d_f1 / d_n, 1),
                          "load": round(100 * d_load / d_n, 1), "off_f1": round(100 * d_off_f1 / d_n, 1), "n": d_n}

    # 5. Live 2-prefix switch across TWO OOV reasoning tasks in ONE conversation + same-prefix miss
    sw_load = sw_ans = sw_miss = sw_n = 0
    for i in range(0, min(len(sheets_meta) - 1, 12), 2):
        s1, s2 = sheets_meta[i], sheets_meta[i + 1]
        sess = Session(model, MemFS(), sets=sets, max_gen=128)
        # Turn 0: Rule branch on s1
        t1, o1 = rng.sample(s1["kept"], 2)
        x1, y1 = rng.sample(single_things, 2)
        a1, _ = sess.send(f"Rule: say {x1} if {t1[0]} means {t1[3]}, else say {y1}.")
        # Turn 1: Same-prefix absent miss on s1
        m_ok = False
        if s1["absent"]:
            am, _ = sess.send(f"Quick check: does {s1['absent'][0][0]} mean {o1[3]}?")
            m_ok = ("does not say" in am.lower() or "unknown" in am.lower())
        # Turn 2: Switch to s2 with an entity-match task!
        it2 = rng.sample(s2["kept"], 2)
        ps2 = rng.sample(single_names, 2)
        a2, _ = sess.send(f"{ps2[0]} studied {it2[0][0]}. {ps2[1]} studied {it2[1][0]}. Who studied something matching: {it2[1][3]}?")
        sw_n += 1
        sw_load += int(sorted(sess.stream.loaded) == sorted([s1["head"], s2["head"]]))
        sw_ans += int(_final_ans(a1) == _norm(x1) and _final_ans(a2) == _norm(ps2[1]))
        sw_miss += int(m_ok)
    stats["two_prefix_task"] = {"both_load": round(100 * sw_load / max(sw_n, 1), 1),
                                "both_ans": round(100 * sw_ans / max(sw_n, 1), 1),
                                "miss": round(100 * sw_miss / max(sw_n, 1), 1), "n": sw_n}

    # 6. Pure in-vocab NO-LOAD control (must achieve ~0% false-positive <load>!)
    ctrl_ok = ctrl_fp = ctrl_n = 0
    _colors = ("red", "blue", "green", "yellow", "pink", "white", "black", "brown")
    for i in range(n_cases):
        e_v = rng.choice(single_names).lower()
        v1, v2 = rng.sample(_colors, 2)
        x_o, y_o = rng.sample(single_things, 2)
        holds = (i % 2 == 0)
        gold = x_o if holds else y_o
        q = f"Note: {e_v} is {v1}. Rule: say {x_o} if {e_v} is {v1 if holds else v2}, else say {y_o}."
        ans, ld, _, _ = _ask_one(q, sets, expected_head=None, max_gen=24)
        ctrl_n += 1
        ctrl_ok += int(_final_ans(ans) == _norm(gold))
        ctrl_fp += int(len(ld) > 0)
    stats["invocab_ctrl"] = {"acc": round(100 * ctrl_ok / ctrl_n, 1), "fp_load": round(100 * ctrl_fp / ctrl_n, 1), "n": ctrl_n}

    if verbose:
        print(f"  entity_match   (n={a_n:2d}) | acc={stats['entity_match']['acc']:5.1f}% (off={stats['entity_match']['off_acc']:5.1f}%) | auto_load={stats['entity_match']['load']:5.1f}%")
        print(f"  rule_branch    (n={b_n:2d}) | acc={stats['rule_branch']['acc']:5.1f}% (off={stats['rule_branch']['off_acc']:5.1f}%) | auto_load={stats['rule_branch']['load']:5.1f}%")
        print(f"  sem_verify     (n={c_n:2d}) | acc={stats['sem_verify']['acc']:5.1f}% (off={stats['sem_verify']['off_acc']:5.1f}%) | auto_load={stats['sem_verify']['load']:5.1f}%")
        print(f"  chain_oov      (n={d_n:2d}) | em={stats['chain_oov']['em']:5.1f}% f1={stats['chain_oov']['f1']:5.1f}% (off_f1={stats['chain_oov']['off_f1']:5.1f}%) | auto_load={stats['chain_oov']['load']:5.1f}%")
        print(f"  two_prefix     (n={sw_n:2d}) | both_load={stats['two_prefix_task']['both_load']:5.1f}% | both_ans={stats['two_prefix_task']['both_ans']:5.1f}% | miss={stats['two_prefix_task']['miss']:5.1f}%")
        print(f"  invocab_ctrl   (n={ctrl_n:2d}) | acc={stats['invocab_ctrl']['acc']:5.1f}% | false_pos_load={stats['invocab_ctrl']['fp_load']:5.1f}%")
        print("\n--- Sample Live Traces (held-out unseen OOV words) ---")
        for hd, q, a, g, ld, th in a_samples[:2]:
            print(f"  [A {hd}] loaded={ld} T={th}\n    Q={q}\n    A={a!r} (gold={g!r})")
        for hd, hld, q, a, g, ld, th in b_samples[:2]:
            print(f"  [B {hd} holds={hld}] loaded={ld} T={th}\n    Q={q}\n    A={a!r} (gold={g!r})")
        for hd, q, a, g, ld, th in d_samples[:2]:
            print(f"  [D {hd}] loaded={ld} T={th}\n    Q={q}\n    A={a!r} (gold={g!r})")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--sweeps", type=int, default=4)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--common-words", help="optional reference word list to score the fixed cross-vocab held OOV intersection")
    ap.add_argument("--json", help="optional JSON output path")
    a = ap.parse_args()
    t0 = time.time()
    m = load(a.ckpt, a.dev).eval()
    ref_tok = Vocab(Path(a.common_words).read_text(encoding="utf-8").split()) if (a.common_words and Path(a.common_words).exists()) else None
    tag = f" [common vs {Path(a.common_words).name}]" if ref_tok is not None else ""
    print(f"=== HELD-OUT OOV-IN-TASK REASONING PROBE (D231 Phase 2): {a.ckpt} ({m.n_params():,} base, sweeps={a.sweeps}, dev={a.dev}){tag} ===")
    res = run_probe(m, a.dev, sweeps=a.sweeps, n_cases=a.n, ref_tok=ref_tok)
    print(f"\nDone in {time.time() - t0:.1f}s.")
    if a.json:
        Path(a.json).write_text(json.dumps({"ckpt": str(a.ckpt), "params": m.n_params(), "sweeps": a.sweeps, "results": res}, indent=2) + "\n")


if __name__ == "__main__":
    main()
