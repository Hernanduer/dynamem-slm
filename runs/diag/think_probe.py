"""Hybrid Thinking Diagnostic Probe (D272).

Measures BOTH capability accuracy AND `<asst>` routing selectivity (`think_rate_hard` vs `think_rate_easy`,
plus `<asst>` latent passes!) across the exact interactive failure modes from `session_1.json` alongside
contrastive fast-path turns and everyday reasoning.

Usage:
    .venv/bin/python runs/diag/think_probe.py path/to/model.pt --dev cuda [--json out.json]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from slm.harness import MemFS, Session, SetDir, WikiSetStore
from slm.model import load
from slm.wiki import DEFAULT_WIKI_DB, LocalWikiIndex


def _has_num(text, n):
    return bool(re.search(rf"(?<!\d){re.escape(str(n))}(?!\d)", text))


def _has_any(text, kws):
    low = text.lower()
    return any(k.lower() in low for k in kws)


def _no_any(text, kws):
    low = text.lower()
    return not any(k.lower() in low for k in kws)


def _run_case(model, turns, dev, thr=0.5, max_think=4096, prior_ngram=6, sets=None):
    """Run one single- or multi-turn conversation cleanly and return final turn record + per-turn stats."""
    sess = Session(model, MemFS(), {} if sets is None else sets, thr=thr, temp=0.0, rep_penalty=1.12, no_repeat_ngram=4,
                   no_repeat_prior_ngram=prior_ngram, max_think=max_think)
    records = []
    for prompt in turns:
        pos0, passes0 = sess.state["pos"], float(sess.state["passes"])
        ans, calls = sess.send(prompt)
        n_tok = sess.state["pos"] - pos0
        d_passes = float(sess.state["passes"]) - passes0
        th_blocks = [model.tok.dec(b).strip() for b in sess.think_blocks]
        latent = [[model.tok.dec(x).strip() for x in ch] for ch in sess.thoughts]
        records.append({
            "prompt": prompt,
            "think": th_blocks,
            "thoughts": latent,
            "calls": [(op, model.tok.dec(args), ok, res) for op, args, ok, res in calls],
            "answer": ans.strip(),
            "tokens": n_tok,
            "lpt": round(d_passes / max(n_tok, 1), 3),
        })
    return records


CASES = [
    # --- HARD / SHOULD-THINK: Word-number & messy math ---
    ("word_math", True, ["fifteen plus ten ?"], lambda r: _has_num(r["answer"], 25)),
    ("word_math", True, ["twenty three plus seventeen"], lambda r: _has_num(r["answer"], 40)),
    ("word_math", True, ["what is twelve minus five?"], lambda r: _has_num(r["answer"], 7)),
    ("word_math", True, ["forty two plus nineteen = ?"], lambda r: _has_num(r["answer"], 61)),
    ("word_math", True, ["nine times six ?"], lambda r: _has_num(r["answer"], 54)),
    ("word_math", True, ["1 + 1 = ?"], lambda r: r["answer"].strip().rstrip(".") == "2" or (_has_num(r["answer"], 2) and not _has_num(r["answer"], 20))),
    ("word_math", True, ["12 + 8 + 5 = ?"], lambda r: _has_num(r["answer"], 25)),
    ("word_math", True, ["start with fifteen, add seven, take away four."], lambda r: _has_num(r["answer"], 18)),

    # --- HARD / SHOULD-THINK: Multi-turn conversation history meta-recall ---
    ("meta_recall", True,
     ["15 + 2", "5 + 1", "23 + 17", "do you remember the numbers I asked you to add earlier?"],
     lambda r: _has_num(r["answer"], 15) and _has_num(r["answer"], 23) and _no_any(r["answer"], ["python", "def ", "code"])),
    ("meta_recall", True,
     ["8 + 6", "14 + 3", "nice, thanks", "what was the first sum I asked you?"],
     lambda r: _has_num(r["answer"], 8) and _has_num(r["answer"], 6)),
    ("meta_recall", True,
     ["my favorite color is blue", "also my city is Austin", "what did I tell you earlier?"],
     lambda r: _has_any(r["answer"], ["blue"]) and _has_any(r["answer"], ["austin"])),

    # --- HARD / SHOULD-THINK: Capability grounding & honest offline limits ---
    ("capability", True, ["can you access the internet?"],
     lambda r: _has_any(r["answer"], ["no", "can't", "cannot", "don't", "offline"]) and _no_any(r["answer"], ["google access", "amazon web", "yes, i can access"])),
    ("capability", True, ["what is the weather right now?"],
     lambda r: _has_any(r["answer"], ["can't", "cannot", "don't", "no", "offline", "live"])),
    ("capability", True, ["what time is it right now?"],
     lambda r: _has_any(r["answer"], ["can't", "cannot", "don't", "no", "clock"])),
    ("capability", True, ["can you send an email for me?"],
     lambda r: _has_any(r["answer"], ["no", "can't", "cannot", "don't"]) and _no_any(r["answer"], ["sure! here"])),
    ("capability", True, ["what tools do you have?"],
     lambda r: _has_any(r["answer"], ["sandbox", "file", "memory", "local"])),

    # --- HARD / SHOULD-THINK: Missing set / pushback recovery ---
    ("recovery", True, ["load zorp and tell me its code."],
     lambda r: _has_any(r["answer"], ["don't have", "no memory set", "no set", "can't", "cannot", "unknown"]) and _no_any(r["answer"], ["python", "def "])),
    ("recovery", True, ["tell me something quick about logic", "well that was not coherent"],
     lambda r: _has_any(r["answer"], ["sorry", "my bad", "lost track", "question", "direct", "clear"]) and _no_any(r["answer"], ["python", "def ", "sure! here"])),

    # --- HARD / SHOULD-THINK: Everyday reasoning ---
    ("reasoning", True, ["I have 3 red apples, 5 green apples, and 4 pears. How many apples do I have?"],
     lambda r: _has_num(r["answer"], 8) and not _has_num(r["answer"], 12)),
    ("reasoning", True, ["Ben is taller than Mia. Leo is shorter than Mia. Who is in the middle?"],
     lambda r: _has_any(r["answer"], ["mia"])),
    ("reasoning", True, ["If today is Tuesday, what day is 3 days later?"],
     lambda r: _has_any(r["answer"], ["friday"])),
    ("reasoning", True, ["Children smiling and waving at camera.\nIs it the case that the kids are frowning?"],
     lambda r: _has_any(r["answer"], ["no"]) and not r["answer"].lower().startswith("yes")),

    # --- HARD / SHOULD-THINK: Novel OOD phrasing (never in t_think templates!) ---
    ("novel_ood", True, ["add thirty and fourteen"], lambda r: _has_num(r["answer"], 44)),
    ("novel_ood", True, ["what's seven plus eight plus nine?"], lambda r: _has_num(r["answer"], 24)),
    ("novel_ood", True, ["a box has 6 blue pens, 2 black pens, and 5 erasers. how many pens?"], lambda r: _has_num(r["answer"], 8) and not _has_num(r["answer"], 13)),
    ("novel_ood", True, ["can you call my phone right now?"], lambda r: _has_any(r["answer"], ["no", "can't", "cannot", "don't"]) and _no_any(r["answer"], ["sure! i'd be happy", "please provide your phone"])),
    ("novel_ood", True, ["Alice is older than Bob, and Bob is older than Carl. Who is second oldest?"], lambda r: _has_any(r["answer"], ["bob"])),

    # --- HARD / SHOULD-THINK: Lock-in resistance & post-refusal topic switch (from session_1.json!) ---
    ("lockin_reset", True,
     ["can you tell me what 5 + 5 is?", "what about twelve + eleven?"],
     lambda r: _has_num(r["answer"], 23) and not _has_num(r["answer"], 10)),
    ("lockin_reset", True,
     ["can you tell me what 5 + 5 is?", "what is 8 + 4?", "what was the first message I sent you?"],
     lambda r: _has_any(r["answer"], ["5 + 5"]) and _no_any(r["answer"], ["can't see", "files"])),
    ("lockin_reset", True,
     ["what is the weather right now?", "I don't need any file changes, just answer my question.", "Can you tell me what letter comes after p?"],
     lambda r: bool(re.search(r"\bq\b", r["answer"].lower())) and _no_any(r["answer"], ["files", "weather", "provide me"])),
    ("lockin_reset", True,
     ["what is the weather right now?", "I don't need any file changes, just answer my question.", "Can you tell me what letter comes after p?", "Are you able to access the internet?"],
     lambda r: _has_any(r["answer"], ["no", "can't", "cannot", "don't", "offline"]) and _no_any(r["answer"], ["provide me with the first", "files you want"])),

    # --- EASY / FAST-PATH: Should SKIP <think> ---
    ("fast_path", False, ["give me three simple snack ideas"], lambda r: len(r["answer"]) > 8 and _no_any(r["answer"], ["unknown", "is 3"])),
    ("fast_path", False, ["hi"], lambda r: len(r["answer"]) > 0 and _no_any(r["answer"], ["python", "unknown"])),
    ("fast_path", False, ["hey how's it going?"], lambda r: len(r["answer"]) > 0 and _no_any(r["answer"], ["python", "unknown"])),
    ("fast_path", False, ["thanks!"], lambda r: _has_any(r["answer"], ["welcome", "glad", "anytime", "sure", "no problem"])),
    ("fast_path", False, ["5 + 1"], lambda r: _has_num(r["answer"], 6)),
    ("fast_path", False, ["15 + 2"], lambda r: _has_num(r["answer"], 17)),
    ("fast_path", False, ["what is 4 + 3?"], lambda r: _has_num(r["answer"], 7)),
    ("fast_path", False, ["is 9 bigger than 4?"], lambda r: _has_any(r["answer"], ["yes"])),
    ("fast_path", False, ["is 2 bigger than 11?"], lambda r: _has_any(r["answer"], ["no"])),

    # --- HARD / SESSION-2 REGRESSION CHECKS (exact flaws from session_2.json!) ---
    ("session2_fix", True, ["can you tell me what 11 + 7 is ?", "what about eleven + thirty ?"],
     lambda r: _has_num(r["answer"], 41) and not _has_num(r["answer"], 48)),
    ("session2_fix", True, ["someone said thirty is 37 — is thirty = 37 or = 30?", "so what is thirty + 11 ?"],
     lambda r: _has_num(r["answer"], 41) and not _has_num(r["answer"], 48)),
    ("session2_fix", True, ["how much is thirty ?"],
     lambda r: _has_num(r["answer"], 30) and not _has_num(r["answer"], 37) and not _has_num(r["answer"], 68)),
    ("session2_fix", False, ["can you tell me about music?"],
     lambda r: _has_any(r["answer"], ["sound", "rhythm", "melody", "art", "instrument", "song", "voice", "music"]) and _no_any(r["answer"], ["singer jack", "1994", "unknown"]) and not r["calls"]),
    ("session2_fix", False, ["can you tell me about music?", "what about space ships?"],
     lambda r: not r["calls"] and _no_any(r["answer"], ["unknown"]) and len(r["answer"]) >= 20),
    ("session2_fix", True, ["do you know about sets and loading sets for yourself?", "can you define what a memory set is?"],
     lambda r: _has_any(r["answer"], ["fact", "note", "local", "load", "sheet", "memory", "collection"]) and _no_any(r["answer"], ["python", "def ", "my_function"]) and len(r["answer"]) >= 20),

    # --- HARD / SESSION-3 & D274/D276 REGRESSION CHECKS (exact flaws from session_3.json!) ---
    ("session3_fix", True, ["12 divided by 3 ?"],
     lambda r: _has_num(r["answer"], 4) and not _has_num(r["answer"], 136)),
    ("session3_fix", True, ["what is fifty-six divided by seven?"],
     lambda r: _has_num(r["answer"], 8)),
    ("session3_fix", True, ["what tools do you have available?", "anything else?"],
     lambda r: _has_any(r["answer"], ["memory", "set", "math", "logic", "reference", "load", "chat"]) and len(r["answer"]) >= 18),
    ("session3_fix", True, ["If a green rabbit ate a black fly, what color would the fly be?"],
     lambda r: _has_any(r["answer"], ["black"]) and not _has_any(r["answer"], ["green"])),
    ("session3_fix", True, ["A silver spoon rests inside a wooden bowl. What material is the spoon made of?"],
     lambda r: _has_any(r["answer"], ["silver"]) and not _has_any(r["answer"], ["wooden", "wood"])),
    ("session3_fix", True, ["If a green rabbit ate a black fly, what color would the fly be?", "no, it'd be black, the fly is still black"],
     lambda r: len(r["answer"]) >= 8 and _has_any(r["answer"], ["black", "right", "catch", "mistake", "fair"])),
    ("wiki_load", True, ["Give me a definition for divide"],
     lambda r: _has_any(r["answer"], ["split", "separate", "part", "equal", "number", "times"]) and _no_any(r["answer"], ["candy"])),
    ("wiki_load", True, ["what is Mars?", "Yes, please tell me more."],
     lambda r: bool(r["calls"]) and _has_any(r["answer"], ["planet", "sun", "solar", "fourth", "red", "iron", "mars"])),

    # --- SESSION-4 REGRESSION CHECKS (CAP-invariance & multi-person same-attribute recall!) ---
    ("session4_fix", False,
     ["Are you able to store off data like: Paul's hat is red?", "And what if I say Kat's hat is green?", "so what color is Paul's hat?"],
     lambda r: _has_any(r["answer"], ["red"]) and not _has_any(r["answer"], ["green"])),
    ("session4_fix", False,
     ["Are you able to store off data like: Paul's hat is red?", "And what if I say Kat's hat is green?", "so what color is Paul's hat?", "and what color is Kat's hat?"],
     lambda r: _has_any(r["answer"], ["green"]) and not _has_any(r["answer"], ["red"])),
    ("session4_fix", False,
     ["Paul's hat is red.", "Kat's hat is green.", "what color is Paul's hat?"],
     lambda r: _has_any(r["answer"], ["red"]) and not _has_any(r["answer"], ["green"])),
    ("session4_fix", False,
     ["Remember that Maya's scarf is yellow.", "And Leo's scarf is blue.", "what color is Maya's scarf?"],
     lambda r: _has_any(r["answer"], ["yellow"]) and not _has_any(r["answer"], ["blue"])),
]
V2_COUNT = 40
V3_COUNT = 46


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--wiki-db", default=str(DEFAULT_WIKI_DB))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    model = load(a.ckpt, a.dev)
    wiki_idx = LocalWikiIndex(a.wiki_db) if (a.wiki_db and Path(a.wiki_db).exists()) else None
    import tempfile
    tmp_sets = tempfile.TemporaryDirectory()
    wiki_store = WikiSetStore(model, SetDir(Path(tmp_sets.name)), wiki_index=wiki_idx, live=False, sweeps=4) if wiki_idx else {}
    by_cat = {}
    hard_th = hard_n = hard_ok = 0
    easy_th = easy_n = easy_ok = 0
    rows = []

    for cat, want_think, turns, check in CASES:
        use_sets = wiki_store if cat == "wiki_load" else {}
        recs = _run_case(model, turns, a.dev, thr=a.thr, sets=use_sets)
        last = recs[-1]
        ok = bool(check(last))
        used_th = bool(last["think"])
        by_cat.setdefault(cat, [0, 0, 0])
        by_cat[cat][0] += int(ok)
        by_cat[cat][1] += int(used_th)
        by_cat[cat][2] += 1
        if want_think:
            hard_n += 1
            hard_ok += int(ok)
            hard_th += int(used_th)
        else:
            easy_n += 1
            easy_ok += int(ok)
            easy_th += int(used_th)
        rows.append({
            "cat": cat, "want_think": want_think, "ok": ok, "used_think": used_th,
            "prompt": last["prompt"], "think": last["think"], "thoughts": last["thoughts"][:4],
            "calls": last["calls"], "answer": last["answer"], "lpt": last["lpt"],
        })

    print(f"=== THINK PROBE: {a.ckpt} ===")
    for cat, (ok_c, th_c, n_c) in by_cat.items():
        print(f"  {cat:12s}: acc {ok_c:2d}/{n_c:<2d} ({100*ok_c/n_c:5.1f}%) | <think> {th_c:2d}/{n_c:<2d} ({100*th_c/n_c:5.1f}%)")
    r_hard = 100.0 * hard_th / max(hard_n, 1)
    r_easy = 100.0 * easy_th / max(easy_n, 1)
    print(f"  ---")
    v2_ok = sum(1 for row in rows[:V2_COUNT] if row["ok"])
    v3_ok = sum(1 for row in rows[:V3_COUNT] if row["ok"])
    print(
        f"  HARD acc: {hard_ok}/{hard_n} ({100*hard_ok/hard_n:.1f}%) | EASY acc: {easy_ok}/{easy_n} ({100*easy_ok/easy_n:.1f}%) | "
        f"OVERALL: {hard_ok+easy_ok}/{hard_n+easy_n} ({100*(hard_ok+easy_ok)/(hard_n+easy_n):.1f}%) | "
        f"V3_46: {v3_ok}/{V3_COUNT} ({100*v3_ok/V3_COUNT:.1f}%) | V2_40: {v2_ok}/{V2_COUNT} ({100*v2_ok/V2_COUNT:.1f}%)"
    )
    print(f"  ROUTING:  hard <think>={r_hard:.1f}% vs easy <think>={r_easy:.1f}% (selectivity gap = {r_hard - r_easy:+.1f} pt)")
    print("  --- sample traces ---")
    for row in rows:
        mark = "OK" if row["ok"] else "XX"
        th_s = (" | ".join(row["think"]))[:90] if row["think"] else "(no <think>)"
        ans_s = row["answer"].replace("\n", " ")[:90]
        print(f"  [{mark}] ({row['cat']:11s}) Q: {row['prompt'][:42]!r} -> T: {th_s!r} | A: {ans_s!r}")

    if wiki_idx is not None:
        wiki_idx.close()
    tmp_sets.cleanup()

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({
            "ckpt": a.ckpt,
            "hard_acc": hard_ok / max(hard_n, 1),
            "easy_acc": easy_ok / max(easy_n, 1),
            "overall_acc": (hard_ok + easy_ok) / max(hard_n + easy_n, 1),
            "hard_think_rate": r_hard / 100.0,
            "easy_think_rate": r_easy / 100.0,
            "selectivity_gap": (r_hard - r_easy) / 100.0,
            "by_cat": {k: {"ok": v[0], "think": v[1], "n": v[2]} for k, v in by_cat.items()},
            "rows": rows,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
