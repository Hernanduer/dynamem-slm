#!/usr/bin/env python3
"""Harvest, strictly filter, D105-decontaminate, and adopt RLVR STaR winning `<think>` traces
(from E271 grounded RLVR + clean context-grounded E270 subset) into `data/mix14-star/` and build
`data/mix/mix14-pre50k-train.json` + `data/mix/mix14-pre50k-anneal.json` for our fresh 50k pretrain."""
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/home/lucas/agents/slm")
sys.path.insert(0, str(ROOT / "build" / "wt-main"))
sys.path.insert(0, str(ROOT / "runs" / "diag"))

from build_mix13_cot import (  # noqa: E402
    TOK,
    _BAD_BOILERPLATE,
    build_decontam,
    clean_text,
    is_contaminated,
    norm_words,
)
from slm import tasks as T  # noqa: E402
from slm.stories import Corpus, story_conv  # noqa: E402
from slm.tok import END, THINK  # noqa: E402

OUT_DIR = ROOT / "data" / "mix14-star"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_REFUSAL_RE = re.compile(r"(?i)\b(i'?m sorry|i cannot|i can'?t help|not sure what you'?re asking)\b")
_SYNTH_KINDS = {"world_track", "grid_steps", "rules_branch", "rel_compose", "word_math"}
_DROP_KINDS = {"sci_cs_mc", "fast_path", "meta_reset"}


def _rep_ratio_4gram(text):
    ws = norm_words(text)
    if len(ws) < 16:
        return 1.0
    grams = [tuple(ws[i:i + 4]) for i in range(len(ws) - 3)]
    return len(set(grams)) / max(1, len(grams))


def _is_clean_winner(rec, src_tag):
    kind = rec.get("kind", "")
    if kind in _DROP_KINDS:
        return None, f"drop_kind:{kind}"
    q_raw = rec.get("prompt", "")
    th_raw = rec.get("think", "")
    ans_raw = rec.get("answer", "")
    # Require passage-grounded BoolQ (drop bare 1-sentence StrategyQA trivia from E270)
    if kind == "strategy_boolq":
        if len(q_raw.strip()) < 180 and "Passage:" not in q_raw:
            return None, "bare_strategyqa"
    # Reject `;`-dump multi-option MC replies
    if (";" in ans_raw) and ("Options:" in q_raw or "which one:" in q_raw):
        return None, "semi_dump"
    q = clean_text(q_raw)
    th = clean_text(th_raw)
    ans = clean_text(ans_raw)
    if not q or not th or not ans:
        return None, "empty_after_clean"
    if _BAD_BOILERPLATE.search(q) or _BAD_BOILERPLATE.search(th) or _BAD_BOILERPLATE.search(ans):
        return None, "boilerplate"
    if _REFUSAL_RE.search(ans) or _REFUSAL_RE.search(th):
        return None, "refusal"
    if _rep_ratio_4gram(th) < 0.65:
        return None, "loop_rep"
    qt = len(TOK.enc(q))
    tt = len(TOK.enc(th))
    at = len(TOK.enc(ans))
    if not (6 <= qt <= 480):
        return None, "q_len"
    if not (8 <= tt <= 135):
        return None, "th_len"
    if not (1 <= at <= 90):
        return None, "ans_len"
    if qt + tt + at + 12 > 760:
        return None, "tot_len"
    doc = f"{q}\n<|reply|>\n<|think|>\n{th}\n<|/think|>\n{ans}"
    score = (
        (1.0 if src_tag == "e271" else 0.0),
        float(rec.get("adv", 0.0)),
        -float(rec.get("grp_acc", 1.0)),
    )
    return {"doc": doc, "kind": kind, "src": src_tag, "q": q, "th": th, "ans": ans, "tt": tt, "at": at, "qt": qt, "score": score, "grp_acc": rec.get("grp_acc", 1.0)}, "ok"


def build_star_file(winner_specs, bench_8, held_13):
    stats = Counter()
    by_key = {}
    for src_tag, path in winner_specs:
        if not path.exists():
            print(f"[warn] missing {path}")
            continue
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            stats[f"raw_{src_tag}"] += 1
            rec = json.loads(ln)
            item, reason = _is_clean_winner(rec, src_tag)
            if item is None:
                stats[f"filt_{reason}"] += 1
                continue
            c = is_contaminated(item["doc"], bench_8, held_13)
            if c:
                stats[f"filt_d105_{c}"] += 1
                continue
            dedup_k = hashlib.blake2b((item["q"][:260] + "||" + item["ans"][:80]).lower().encode(), digest_size=8).digest()
            prev = by_key.get(dedup_k)
            if prev is None or item["score"] > prev["score"]:
                by_key[dedup_k] = item
            else:
                stats["filt_dup"] += 1

    # Balance: keep all real grounded winners, cap synthetic Tier-4 winners at <=20% of final STaR file
    real_items = [v for v in by_key.values() if v["kind"] not in _SYNTH_KINDS]
    synth_items = [v for v in by_key.values() if v["kind"] in _SYNTH_KINDS]
    synth_items.sort(key=lambda x: x["score"], reverse=True)
    max_synth = max(40, int(len(real_items) * 0.25))
    kept = real_items + synth_items[:max_synth]
    rng = random.Random(272)
    rng.shuffle(kept)

    out_path = OUT_DIR / "star_winners_cot-train.txt"
    out_path.write_text("".join(x["doc"] + "\n<|endoftext|>\n" for x in kept), encoding="utf-8")
    n_bytes = out_path.stat().st_size
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    tok_per = sum(len(TOK.enc(x["doc"])) for x in kept) / max(1, len(kept))
    th_lens = sorted(x["tt"] for x in kept)
    th_med = th_lens[len(th_lens) // 2] if th_lens else 0
    ans_avg = sum(x["at"] for x in kept) / max(1, len(kept))
    tokens_m = round(len(kept) * tok_per / 1e6, 3)

    by_kind = Counter(x["kind"] for x in kept)
    by_src = Counter(x["src"] for x in kept)
    print(f"=== STAR WINNERS BUILT: {out_path} ===")
    print(f"  kept={len(kept)} docs (real={len(real_items)}, synth={min(len(synth_items), max_synth)}), {n_bytes/1e6:.2f} MB, {tokens_m:.3f}M tok, {tok_per:.1f} t/doc, th_med={th_med} tok")
    print(f"  by_src={dict(by_src)} | by_kind={by_kind.most_common()}")
    print(f"  filters={dict(stats)}")
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "docs": len(kept),
        "real_docs": len(real_items),
        "synth_docs": min(len(synth_items), max_synth),
        "bytes": n_bytes,
        "tok_per_text": round(tok_per, 1),
        "ans_tok_per_text": round(ans_avg + th_med, 1),
        "think_tok_med": th_med,
        "tokens_M": tokens_m,
        "sha256": sha,
        "by_src": dict(by_src),
        "by_kind": dict(by_kind),
        "stats": dict(stats),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "name": "STaR self-distilled context-grounded winning <think> traces (E271+E270)",
        "file": "../mix14-star/star_winners_cot-train.txt",
        "start": 0,
        "end": len(kept),
        "how": "qa",
        "chat": True,
        "tok_per_text": round(tok_per, 1),
        "ans_tok_per_text": round(ans_avg + th_med, 1),
        "think_tok_med": th_med,
        "tokens_M": tokens_m,
        "sha256": sha,
        "source": "slm-star-e271-e270",
        "filtered_bench": stats.get("filt_d105_bench", 0),
        "filtered_held": stats.get("filt_d105_held", 0),
    }


def _swap_balanced_folio(parts):
    """Replace imbalanced folio-train.txt with 33/33/33 balanced folio-train-bal.txt if present."""
    bal_p = ROOT / "data" / "mix11-src" / "folio-train-bal.txt"
    if not bal_p.exists():
        return parts
    bal_docs = [x for x in bal_p.read_text(encoding="utf-8", errors="replace").split("<|endoftext|>") if x.strip()]
    bal_sha = hashlib.sha256(bal_p.read_bytes()).hexdigest()
    out = []
    for p in parts:
        p = dict(p)
        if "folio-train.txt" in p.get("file", ""):
            p["name"] = "FOLIO first-order logic (balanced 33/33/33)"
            p["file"] = "../mix11-src/folio-train-bal.txt"
            p["end"] = len(bal_docs)
            p["sha256"] = bal_sha
        out.append(p)
    return out


def _drop_bloated_cot(parts):
    """Drop bloated 187-235t R1-Distill & SmolTalk2 CoT sources (replaced by compact mix13-cot-src + STaR)."""
    bad = ("deepseek_r1", "r1_distill", "smoltalk2", "openr1")
    return [dict(p) for p in parts if not any(b in p.get("file", "").lower() or b in p.get("name", "").lower() for b in bad)]


def build_mix_jsons(star_part):
    m12_tr = json.loads((ROOT / "data" / "mix" / "mix12-adult-train.json").read_text())
    m13_an = json.loads((ROOT / "data" / "mix" / "mix13-general-cot.json").read_text())

    # Extract the 7 compact plain-English mix13-cot-src entries from mix13-general-cot.json
    cot13_parts = [dict(p) for p in m13_an["parts"] if "mix13-cot-src" in p.get("file", "")]
    assert len(cot13_parts) == 7, f"Expected 7 mix13-cot-src parts, got {len(cot13_parts)}"

    # 1. Stage 1+2a (42k pretrain): 80.0% HQ adult/chat/QA/balanced-FOLIO + 18.0% compact plain-English CoT + 2.0% STaR winners
    base_tr = _drop_bloated_cot(_swap_balanced_folio(m12_tr["parts"]))
    base_tr_sum = sum(p["share"] for p in base_tr)
    for p in base_tr:
        p["share"] = round(p["share"] * 80.0 / base_tr_sum, 4)

    tr_cot_shares = {
        "hotpot_clues_cot": 4.5,
        "anli_reasons_cot": 3.0,
        "cot_coll_verified": 3.0,
        "flan_cot_general": 3.5,
        "gsm8k_socratic_cot": 1.4,
        "ecqa_human_cot": 1.3,
        "scienceqa_text_cot": 1.3,
    }
    cot_tr = []
    for p in cot13_parts:
        pc = dict(p)
        matched = next(v for k, v in tr_cot_shares.items() if k in pc["file"])
        pc["share"] = matched
        cot_tr.append(pc)
    star_tr = dict(star_part, share=2.0)

    parts_tr = base_tr + cot_tr + [star_tr]
    # Normalize rounding drift on largest base share so sum == 100.0
    drift_tr = round(100.0 - sum(p["share"] for p in parts_tr), 4)
    parts_tr[0]["share"] = round(parts_tr[0]["share"] + drift_tr, 4)
    mix14_tr = {
        "format": "mix14-pre50k-train (D289): 80% mix12-adult HQ/chat/QA/balanced-FOLIO (no R1/SmolTalk2 bloat) + 18% compact plain-English <think> (7 D105-clean sources) + 2% STaR grounded RLVR winners (E271+E270)",
        "total_share": round(sum(p["share"] for p in parts_tr), 4),
        "tokenizer_words": "runs/diag/words/16384-mix10b.txt",
        "parts": parts_tr,
    }
    p_tr = ROOT / "data" / "mix" / "mix14-pre50k-train.json"
    p_tr.write_text(json.dumps(mix14_tr, indent=2) + "\n", encoding="utf-8")

    # 2. Stage 2c (8k cooldown): 97.5% mix13-general-cot (HQ adult anneal + 22% compact plain-English CoT) + 2.5% STaR winners
    base_an = [dict(p) for p in m13_an["parts"]]
    an_sum = sum(p["share"] for p in base_an)
    for p in base_an:
        p["share"] = round(p["share"] * 97.5 / an_sum, 4)
    star_an = dict(star_part, share=2.5)
    parts_an = base_an + [star_an]
    drift_an = round(100.0 - sum(p["share"] for p in parts_an), 4)
    parts_an[0]["share"] = round(parts_an[0]["share"] + drift_an, 4)
    mix14_an = {
        "format": "mix14-pre50k-anneal (D289): 76% HQ adult anneal/chat/QA/balanced-FOLIO + 21.5% compact plain-English <think> + 2.5% STaR grounded RLVR winners (E271+E270)",
        "total_share": round(sum(p["share"] for p in parts_an), 4),
        "tokenizer_words": "runs/diag/words/16384-mix10b.txt",
        "parts": parts_an,
    }
    p_an = ROOT / "data" / "mix" / "mix14-pre50k-anneal.json"
    p_an.write_text(json.dumps(mix14_an, indent=2) + "\n", encoding="utf-8")

    # Verify story_conv parses BOTH mixes with 0 raw tag leaks!
    for label, mp in (("mix14-train", p_tr), ("mix14-anneal", p_an)):
        corp = Corpus(str(mp))
        rng = random.Random(272)
        n_th = leaks = 0
        th_lens = []
        for _ in range(300):
            conv = story_conv(rng, corp, 1024, TOK, think_story=0.85)
            toks = T.pack(conv, 1024)[0].tolist()
            txt = TOK.dec([t for t in toks if t not in (THINK, END)])
            if any(bad in txt for bad in ("<|think|>", "<|/think|>", "<think>", "</think>", "<|reply|>")):
                leaks += 1
            if THINK in toks:
                n_th += 1
                i0 = toks.index(THINK)
                i1 = toks.index(END, i0 + 1) if END in toks[i0 + 1:] else len(toks)
                th_lens.append(i1 - i0 - 1)
        th_lens.sort()
        med = th_lens[len(th_lens) // 2] if th_lens else 0
        print(f"  [audit {label:12s}] parts={len(corp._parts)} total_share={json.loads(mp.read_text())['total_share']} | 300-doc think_rate={100*n_th/300:.1f}% th_med={med}t | tag_leaks={leaks}")
        assert leaks == 0, f"RAW TAG LEAK in {label}!"


def main():
    t0 = time.time()
    bench_8, held_13 = build_decontam()
    winner_specs = [
        ("e271", ROOT / "runs" / "local" / "mix13-e271-grounded-rlvr" / "winners.jsonl"),
        ("e270", ROOT / "runs" / "local" / "mix13-e270-genrlvr" / "winners.jsonl"),
    ]
    star_part = build_star_file(winner_specs, bench_8, held_13)
    build_mix_jsons(star_part)
    print(f"=== MIX14 BUILD DONE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
