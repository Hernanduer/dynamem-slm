#!/usr/bin/env python3
"""Build clean additive mix22 corpus overrides in `data/mix22/train/` and update `data/mix/mix22-*.json`.

Fixes applied strictly additively (never modifies `data/mix18/`, `data/mix19/`, or `data/mix21/`):
  1. `hotpotqa_dm_v2-train.txt` & `hotpot_clues_cot_dm_v2-train.txt`:
     Replaces `"<|think|>Start with X -> load Y.<|/think|>"` and `"<|think|>Need facts on both "`
     with explicit closed-book `"No passage given; ..."` phrasing so HotpotQA bridge loads never
     leak onto in-context CLUTRR family stories.
  2. `star_winners_clean-train.txt`:
     Drops the broken single-distractor / self-contradicting `"Checking 'X', that does not match.
     The matching option is ..."` records from `star_winners_e289b-train.txt`.
  3. `spelling_cot_v2-train.txt`:
     Regenerates procedural spelling CoT using `tools/gen_spelling.py` against the actual 24k
     Unigram `vocab.pt` with 18% multi-piece compositional words (strictly disjoint from held words)
     and boosted `spell_out`/`reverse`/`join_letters` weights, verified 0 overlap vs `spelling_cot-held.jsonl`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path("/home/lucas/agents/slm/data")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm.stories import Corpus  # noqa: E402
from slm.tok import Vocab  # noqa: E402
from tools.gen_spelling import generate_dataset, is_held_word  # noqa: E402

SEP = "<|endoftext|>"
VOCAB_PT = Path("/home/lucas/agents/slm/runs/colab/mix21-e325-a7-anneal-v2/s2c/swa/vocab.pt")
SPELLING_HELD = DATA_ROOT / "mix22/held/spelling_cot-held.jsonl"
if not SPELLING_HELD.exists():
    SPELLING_HELD = DATA_ROOT / "mix19/held/spelling_cot-held.jsonl"
MIX22_TRAIN = DATA_ROOT / "mix22/train"
MIX_DIR = DATA_ROOT / "mix"


def _load_vocab() -> Vocab:
    import torch
    d = torch.load(VOCAB_PT, map_location="cpu", weights_only=False)
    return Vocab.unigram(
        [s.encode("utf-8") if isinstance(s, str) else s for s in d["pieces"]],
        d["scores"],
        d["lex_min_id"],
        d["word_min_id"],
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _split_docs(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return [d.strip() for d in raw.split(SEP) if d.strip()]


def _write_docs_and_stats(docs: list[str], out_path: Path, tok: Vocab) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(d.strip() + f"\n{SEP}\n")
    # Remove any stale index so Corpus rebuilds cleanly
    idx_p = Path(str(out_path) + ".idx.npy")
    if idx_p.exists():
        idx_p.unlink()
    # Sample up to 2,000 docs evenly for tok/doc estimate (exact if <=2000)
    n = len(docs)
    step = max(1, n // 2000)
    sample = docs[::step]
    tot_t = sum(len(tok.enc(d)) for d in sample)
    ans_t = 0
    for d in sample:
        parts = d.split("<|reply|>")
        if len(parts) > 1:
            ans_t += sum(len(tok.enc(p.split("<|user|>")[0])) for p in parts[1:])
        else:
            ans_t += len(tok.enc(d))
    tpt = round(tot_t / max(len(sample), 1), 1)
    atpt = round(ans_t / max(len(sample), 1), 1)
    return {
        "n_docs": n,
        "tok_per_text": tpt,
        "tok_per_text_full": tpt,
        "ans_tok_per_text": atpt,
        "tokens_M": round((tpt * n) / 1e6, 2),
        "sha256": _sha256(out_path),
    }


def build_clean_hotpot(src: Path, dst: Path, tok: Vocab) -> dict:
    docs = _split_docs(src)
    n_bridge = n_cmp = 0
    out_docs = []
    re_bridge = re.compile(r"<\|think\|>Start with ([^<]+?) -> load ([^<\n]+?)\.<\|/think\|>")
    re_cmp = re.compile(r"<\|think\|>Need facts on both ")
    for d in docs:
        d2, c1 = re_bridge.subn(r"<|think|>No passage given; need Wikipedia facts on \1 -> load \2.<|/think|>", d)
        d3, c2 = re_cmp.subn("<|think|>No passage given; need facts on both ", d2)
        n_bridge += c1
        n_cmp += c2
        out_docs.append(d3)
    stats = _write_docs_and_stats(out_docs, dst, tok)
    print(f"  [hotpot] {dst.name}: {stats['n_docs']:,} docs, rewrote bridge={n_bridge:,}, cmp={n_cmp:,}, tok/doc={stats['tok_per_text']}", flush=True)
    return stats


def build_clean_star_winners(src: Path, dst: Path, tok: Vocab) -> dict:
    docs = _split_docs(src)
    kept = []
    dropped = 0
    for d in docs:
        if "that does not match. The matching option is " in d:
            dropped += 1
            continue
        kept.append(d)
    stats = _write_docs_and_stats(kept, dst, tok)
    print(f"  [star  ] {dst.name}: {stats['n_docs']:,} docs (dropped {dropped} broken MC docs), tok/doc={stats['tok_per_text']}", flush=True)
    return stats


def build_spelling_v2(dst: Path, tok: Vocab, n_target: int = 30000) -> dict:
    held_rows = [json.loads(l) for l in SPELLING_HELD.read_text(encoding="utf-8").splitlines() if l.strip()]
    held_words = {r["word"].lower() for r in held_rows if r.get("word")}
    recs = generate_dataset(
        n_target,
        seed=202622,
        split="train",
        stage=2,
        multi_turn_rate=0.22,
        unigram_path=VOCAB_PT,
    )
    docs = []
    overlap = 0
    for rec in recs:
        w = (rec.get("word") or "").lower()
        if w in held_words or (w and is_held_word(w)):
            overlap += 1
            continue
        docs.append(rec["marked"].replace(SEP, "").strip())
    assert overlap == 0, f"Unexpected held-word overlap in spelling_cot_v2: {overlap}"
    stats = _write_docs_and_stats(docs, dst, tok)
    print(f"  [spell ] {dst.name}: {stats['n_docs']:,} docs (0/{len(held_words)} held overlaps), tok/doc={stats['tok_per_text']}, {stats['tokens_M']}M tok", flush=True)
    return stats


def update_manifest(path: Path, replacements: dict[str, tuple[str, dict, str | None]]):
    spec = json.loads(path.read_text(encoding="utf-8"))
    changed = 0
    for p in spec["parts"]:
        old_f = p["file"]
        if old_f in replacements:
            new_f, st, new_src = replacements[old_f]
            p["file"] = new_f
            p["start"] = 0
            p["end"] = st["n_docs"]
            p["tok_per_text"] = st["tok_per_text"]
            p["tok_per_text_full"] = st["tok_per_text_full"]
            p["ans_tok_per_text"] = st["ans_tok_per_text"]
            p["tokens_M"] = st["tokens_M"]
            p["sha256"] = st["sha256"]
            if new_src is not None:
                p["source"] = new_src
            changed += 1
    spec["total_docs"] = sum(int(p["end"]) - int(p.get("start", 0)) for p in spec["parts"])
    spec["total_share"] = round(sum(float(p["share"]) for p in spec["parts"]), 4)
    assert abs(spec["total_share"] - 100.0) < 1e-4, f"{path.name} total_share={spec['total_share']}"
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    c = Corpus(str(path))
    print(f"  [manifest] {path.name}: updated {changed} parts | total_docs={spec['total_docs']:,} (Corpus={len(c):,}) | share={spec['total_share']:.4f}%", flush=True)


def main():
    tok = _load_vocab()
    # Match original mix19 spelling doc count
    orig_spell = DATA_ROOT / "mix19/train/spelling_cot-train.txt"
    n_spell = len(_split_docs(orig_spell)) if orig_spell.exists() else 30000
    print(f"=== Cleaning mix22 corpus overrides into {MIX22_TRAIN} (target spelling={n_spell:,}) ===", flush=True)

    st_hp = build_clean_hotpot(
        DATA_ROOT / "mix21/train/hotpotqa_dm-train.txt",
        MIX22_TRAIN / "hotpotqa_dm_v2-train.txt",
        tok,
    )
    st_hpc = build_clean_hotpot(
        DATA_ROOT / "mix21/train/hotpot_clues_cot_dm-train.txt",
        MIX22_TRAIN / "hotpot_clues_cot_dm_v2-train.txt",
        tok,
    )
    st_sw = build_clean_star_winners(
        DATA_ROOT / "mix18/train/star_winners_e289b-train.txt",
        MIX22_TRAIN / "star_winners_clean-train.txt",
        tok,
    )
    st_sp = build_spelling_v2(
        MIX22_TRAIN / "spelling_cot_v2-train.txt",
        tok,
        n_target=n_spell,
    )

    reps = {
        "../mix21/train/hotpotqa_dm-train.txt": ("../mix22/train/hotpotqa_dm_v2-train.txt", st_hp, None),
        "../mix22/train/hotpotqa_dm_v2-train.txt": ("../mix22/train/hotpotqa_dm_v2-train.txt", st_hp, None),
        "../mix21/train/hotpot_clues_cot_dm-train.txt": ("../mix22/train/hotpot_clues_cot_dm_v2-train.txt", st_hpc, None),
        "../mix22/train/hotpot_clues_cot_dm_v2-train.txt": ("../mix22/train/hotpot_clues_cot_dm_v2-train.txt", st_hpc, None),
        "../mix18/train/star_winners_e289b-train.txt": ("../mix22/train/star_winners_clean-train.txt", st_sw, None),
        "../mix22/train/star_winners_clean-train.txt": ("../mix22/train/star_winners_clean-train.txt", st_sw, None),
        "../mix19/train/spelling_cot-train.txt": ("../mix22/train/spelling_cot_v2-train.txt", st_sp, "slm/gen_spelling-v2"),
        "../mix22/train/spelling_cot_v2-train.txt": ("../mix22/train/spelling_cot_v2-train.txt", st_sp, "slm/gen_spelling-v2"),
    }
    for mname in ("mix22-train.json", "mix22-anneal.json", "mix22-longctx-anneal.json"):
        update_manifest(MIX_DIR / mname, reps)


if __name__ == "__main__":
    main()
