#!/usr/bin/env python3
"""Build mix19-train.json and mix19-anneal.json from mix18b + Qwen4 unified CoTs + fractions/spelling.

Changes vs mix18b:
  - DROP: fairytaleqa (excluded in Studio families.json), dolci_wildchat_think (62.5% BP),
          nemotron_chat_think (45.0% BP).
  - REPLACE 5 raw files with Qwen4-35B-A3B unified-voice CoT distillations (data/mix19/train/*_unified-train.txt):
          r1_distill_cot, smoltalk2_think, smoltalk2_chat, smolchat, alpaca_cleaned.
  - ADD 2 procedural RLVR-clean CoT corpora (10,000 train / 1,000 held each, SHA-256 disjoint):
          fractions_cot-train.txt, spelling_cot-train.txt.
  - REALLOCATE leftover +2.20% (train) / +1.40% (anneal) to high-volume clean prose & organic human chat.
"""
from __future__ import annotations

import copy
import hashlib
import json
import statistics
import sys
from pathlib import Path

WT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = WT_ROOT.parents[1] if (WT_ROOT.parents[1] / "data" / "mix").exists() else WT_ROOT
sys.path.insert(0, str(WT_ROOT))

from slm.stories import Corpus, marked
from slm.tok import Vocab


UNIGRAM_PATH = (
    WT_ROOT / "runs/diag/words/unigram24k-mix18.json"
    if (WT_ROOT / "runs/diag/words/unigram24k-mix18.json").exists()
    else REPO_ROOT / "runs/diag/words/unigram24k-mix18.json"
)
MIX_DIR = REPO_ROOT / "data/mix"
MIX19_TRAIN_DIR = REPO_ROOT / "data/mix19/train"

DROP_FILES = frozenset({
    "../mix18/train/fairytaleqa-train.txt",
    "../mix18/train/dolci_wildchat_think-train.txt",
    "../mix18/train/nemotron_chat_think-train.txt",
})

# Old raw file -> (new relative file, display name, source label, train share, anneal share)
REPLACE_MAP = {
    "../mix18/train/r1_distill_cot-train.txt": (
        "../mix19/train/r1_distill_cot_unified-train.txt",
        "R1-Distill Qwen4 unified plain-English <think> (gold-verified)",
        "Qwen4-35B-A3B/R1-Distill-SFT:unified-v1",
        0.90,
        1.90,
    ),
    "../mix18/train/smoltalk2_think-train.txt": (
        "../mix19/train/smoltalk2_think_unified-train.txt",
        "SmolTalk2-Think Qwen4 unified <think> (clean English)",
        "Qwen4-35B-A3B/smoltalk2-think:unified-v1",
        1.10,
        2.35,
    ),
    "../mix18/train/smoltalk2_chat-train.txt": (
        "../mix19/train/smoltalk2_chat_unified-train.txt",
        "SmolTalk2-Chat Qwen4 unified <think> (orphan-free)",
        "Qwen4-35B-A3B/smoltalk2-chat:unified-v1",
        0.95,
        1.80,
    ),
    "../mix18/train/smolchat-train.txt": (
        "../mix19/train/smolchat_unified-train.txt",
        "SmolChat multi-turn Qwen4 unified <think>",
        "Qwen4-35B-A3B/smol-smoltalk:unified-v1",
        1.10,
        2.00,
    ),
    "../mix18/train/alpaca_cleaned-train.txt": (
        "../mix19/train/alpaca_cleaned_unified-train.txt",
        "Alpaca-Cleaned Qwen4 unified <think> + 41% fast-path",
        "Qwen4-35B-A3B/alpaca-cleaned:unified-v1",
        0.45,
        1.00,
    ),
}

NEW_PARTS = (
    (
        "../mix19/train/fractions_cot-train.txt",
        "Procedural fractions, decimals & pouring <think> (RLVR-clean)",
        "slm/gen_fractions-v1",
        1.20,
        1.20,
    ),
    (
        "../mix19/train/spelling_cot-train.txt",
        "Procedural spelling, letter-counting & typo-fix <think> (RLVR-clean)",
        "slm/gen_spelling-v1",
        1.20,
        1.20,
    ),
)

TRAIN_SHARE_BUMPS = {
    "../mix18/train/climbmix-train.txt": 1.00,
    "../mix18/train/fineweb_edu-train.txt": 0.50,
    "../mix18/train/wikipedia_en-train.txt": 0.80,
    "../mix18/train/cosmopedia_stem-train.txt": 0.60,
    "../mix18/train/finemath4-train.txt": 0.50,
    "../mix18/train/cranemath-train.txt": 0.50,
    "../mix18/train/wildchat-train.txt": 0.80,
    "../mix18/train/arena_pref-train.txt": 0.40,
    "../mix18/train/norobots-train.txt": 0.40,
    "../mix18/train/ultrachat-train.txt": 0.40,
}

ANNEAL_SHARE_BUMPS = {
    "../mix18/train/wildchat-train.txt": 0.40,
    "../mix18/train/arena_pref-train.txt": 0.40,
    "../mix18/train/norobots-train.txt": 0.30,
    "../mix18/train/finepdfs_edu-train.txt": 0.30,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def measure_marked_part(rel_file: str, tok: Vocab) -> dict:
    abs_path = (MIX_DIR / rel_file).resolve()
    assert abs_path.exists(), f"Missing part file: {abs_path}"
    corpus = Corpus(str(abs_path), raw_utf8=True)
    n_docs = len(corpus)
    while n_docs > 0 and not corpus[n_docs - 1].strip():
        n_docs -= 1
    assert n_docs > 0, f"Empty corpus: {abs_path}"

    tot_toks = 0
    ans_toks = 0
    think_lens: list[int] = []
    fast_turns = 0
    total_turns = 0

    for i in range(n_docs):
        txt = corpus[i]
        turns = marked(txt)
        assert turns, f"Unparseable marked record {i} in {abs_path.name}"
        rec_toks = 1  # EOT
        rec_ans = 0
        for ti, (u, a) in enumerate(turns):
            total_turns += 1
            rec_toks += len(tok.enc(u)) + 1 + (1 if ti > 0 else 0)  # prompt + REPLY (+ USER)
            if "<|think|>" in a and "<|/think|>" in a:
                pre, _, rest = a.partition("<|think|>")
                th, _, after = rest.partition("<|/think|>")
                th_n = len(tok.enc(th.strip()))
                ans_n = len(tok.enc(((pre + " " + after) if pre.strip() else after).strip()))
                think_lens.append(th_n)
                rec_toks += th_n + ans_n + 2  # THINK + /THINK
                rec_ans += th_n + ans_n + 2
            else:
                fast_turns += 1
                ans_n = len(tok.enc(a.strip()))
                rec_toks += ans_n
                rec_ans += ans_n
        tot_toks += rec_toks
        ans_toks += rec_ans

    tpt = round(tot_toks / n_docs, 1)
    atpt = round(ans_toks / n_docs, 1)
    return {
        "n_docs": n_docs,
        "tok_per_text": tpt,
        "tok_per_text_full": tpt,
        "ans_tok_per_text": atpt,
        "tokens_M": round(tot_toks / 1e6, 2),
        "think_tok_med": int(round(statistics.median(think_lens))) if think_lens else 0,
        "fast_turn_pct": round(100.0 * fast_turns / max(1, total_turns), 1),
        "sha256": sha256_file(abs_path),
        "total_toks": tot_toks,
        "total_turns": total_turns,
    }


def make_part_entry(rel_file: str, name: str, source: str, share: float, stats: dict) -> dict:
    return {
        "name": name,
        "file": rel_file,
        "start": 0,
        "end": stats["n_docs"],
        "how": "qa",
        "share": round(share, 4),
        "tok_per_text": stats["tok_per_text"],
        "tok_per_text_full": stats["tok_per_text_full"],
        "ans_tok_per_text": stats["ans_tok_per_text"],
        "tokens_M": stats["tokens_M"],
        "sha256": stats["sha256"],
        "source": source,
        "chat": True,
        "raw_utf8": True,
        "think_tok_med": stats["think_tok_med"],
    }


def build_manifest(base_path: Path, out_path: Path, *, is_anneal: bool, stats_cache: dict[str, dict]) -> dict:
    spec = copy.deepcopy(json.loads(base_path.read_text(encoding="utf-8")))
    bumps = ANNEAL_SHARE_BUMPS if is_anneal else TRAIN_SHARE_BUMPS
    new_parts = []
    inserted_procedural = False

    for p in spec["parts"]:
        fn = p["file"]
        if fn in DROP_FILES:
            continue
        if fn in REPLACE_MAP:
            rel_f, name, src, sh_tr, sh_an = REPLACE_MAP[fn]
            sh = sh_an if is_anneal else sh_tr
            new_parts.append(make_part_entry(rel_f, name, src, sh, stats_cache[rel_f]))
            if not inserted_procedural and fn == "../mix18/train/smoltalk2_think-train.txt":
                for p_rel, p_name, p_src, p_tr, p_an in NEW_PARTS:
                    new_parts.append(make_part_entry(p_rel, p_name, p_src, p_an if is_anneal else p_tr, stats_cache[p_rel]))
                inserted_procedural = True
            continue
        if fn in bumps:
            p["share"] = round(float(p["share"]) + bumps[fn], 4)
        new_parts.append(p)

    assert inserted_procedural, "Failed to insert procedural fractions/spelling parts"
    total_share = round(sum(float(p["share"]) for p in new_parts), 6)
    assert abs(total_share - 100.0) < 1e-6, f"Shares sum to {total_share}, expected 100.0"

    spec["parts"] = new_parts
    spec["total_share"] = 100.0
    spec["total_docs"] = sum(int(p["end"]) - int(p["start"]) for p in new_parts)
    out_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return spec


def main() -> int:
    tok = Vocab.load_file(str(UNIGRAM_PATH))
    assert len(tok) > 20000, f"Unigram vocab failed to load: {len(tok)}"

    stats_cache: dict[str, dict] = {}
    all_new = [(v[0], v[1]) for v in REPLACE_MAP.values()] + [(x[0], x[1]) for x in NEW_PARTS]
    print("=== MEASURING NEW MIX19 PARTS (exact Unigram-24k) ===")
    tot_new_toks = 0
    tot_new_docs = 0
    for rel_f, _name in all_new:
        st = measure_marked_part(rel_f, tok)
        stats_cache[rel_f] = st
        tot_new_toks += st["total_toks"]
        tot_new_docs += st["n_docs"]
        print(
            f"  {Path(rel_f).name:<36} docs={st['n_docs']:>6,} turns={st['total_turns']:>6,} "
            f"toks={st['total_toks']:>9,} ({st['tokens_M']:4.2f}M) tok/doc={st['tok_per_text']:5.1f} "
            f"think_med={st['think_tok_med']:>3} fast={st['fast_turn_pct']:4.1f}% sha={st['sha256'][:12]}"
        )
    print(f"  TOTAL NEW PARTS: {tot_new_docs:,} docs | {tot_new_toks:,} slm toks ({tot_new_toks/1e6:.2f}M)\n")

    tr = build_manifest(MIX_DIR / "mix18b-train.json", MIX_DIR / "mix19-train.json", is_anneal=False, stats_cache=stats_cache)
    an = build_manifest(MIX_DIR / "mix18b-anneal.json", MIX_DIR / "mix19-anneal.json", is_anneal=True, stats_cache=stats_cache)
    print(f"Wrote {MIX_DIR / 'mix19-train.json'}  (parts={len(tr['parts'])}, total_docs={tr['total_docs']:,}, total_share={tr['total_share']})")
    print(f"Wrote {MIX_DIR / 'mix19-anneal.json'} (parts={len(an['parts'])}, total_docs={an['total_docs']:,}, total_share={an['total_share']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
