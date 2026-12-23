#!/usr/bin/env python3
"""Build strictly-disjoint, decontaminated, unclipped 6k-38k token long-context corpus (`data/mix22/train/`)
and manifests (`data/mix/mix22-train.json`, `mix22-anneal.json`, `mix22-longctx-anneal.json`).

Fixes the 24k-char (~6k tok) prose/PDF and 18k-char (~4.5k tok) code ingestion ceilings of `build_mix17.py`
and `build_mix20.py` by pulling disjoint higher shards from our existing Hugging Face sources with:
  - `min_chars=24000` (prose/PDFs) / `18000` (code/math), `max_chars=150000` (prose/PDFs) / `130000` (code)
  - Strict Latin/English UTF-8 density guard (`non_latin_frac <= 0.03`, `bytes/chars <= 1.06`) to eliminate
    byte-inflated CJK/Thai PDFs
  - Exact D105 bench-8 + held-13 (incl. `cranecode-held.txt`) + parent-prefix deduplication.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = WT_ROOT.parents[1] if (WT_ROOT.parents[1] / "data" / "mix").exists() else WT_ROOT
sys.path.insert(0, str(WT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_mix17 as M17  # noqa: E402
from slm.stories import Corpus  # noqa: E402
from slm.tok import Vocab  # noqa: E402

MIX_DIR = REPO_ROOT / "data/mix"
MIX17_HELD = REPO_ROOT / "data/mix17/held"
MIX20_HELD = REPO_ROOT / "data/mix20/held"
MIX22_TRAIN = REPO_ROOT / "data/mix22/train"
UNIGRAM_PATH = (
    WT_ROOT / "runs/diag/words/unigram24k-mix18.json"
    if (WT_ROOT / "runs/diag/words/unigram24k-mix18.json").exists()
    else REPO_ROOT / "runs/diag/words/unigram24k-mix18.json"
)
END_SEP = "\n<|endoftext|>\n"
_CTRL_KEEP_WS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_english_ratio_ok(s: str) -> bool:
    """Reject CJK/Thai/symbol byte-bombs that inflate Unigram token counts on short char strings."""
    if not s:
        return False
    b_len = len(s.encode("utf-8"))
    if b_len / len(s) > 1.06:
        return False
    if M17._non_latin_script_frac(s) > 0.03:
        return False
    return True


def clean_code_long(raw: str, min_chars: int = 18000, max_chars: int = 130000) -> str | None:
    if not isinstance(raw, str) or len(raw) < min_chars:
        return None
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    s = _CTRL_KEEP_WS.sub("", s)
    s = M17._SENTINEL_RE.sub(" ", s)
    lines = [ln.rstrip() for ln in s.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    if len(lines) < 30:
        return None
    # Allow occasional long comment/string lines, but drop minified/data dumps
    if sum(1 for ln in lines if len(ln) > 260) > max(4, len(lines) // 50):
        return None
    if max(len(ln) for ln in lines) > 1200:
        return None
    s = "\n".join(lines)
    if len(s) > max_chars:
        cut_lines, acc = [], 0
        for ln in lines:
            add = len(ln) + (1 if cut_lines else 0)
            if acc + add > max_chars:
                break
            cut_lines.append(ln)
            acc += add
        while cut_lines and cut_lines[-1].strip() and (cut_lines[-1].startswith(" ") or cut_lines[-1].startswith("\t")):
            if len(cut_lines) <= 20:
                break
            cut_lines.pop()
        s = "\n".join(cut_lines).rstrip()
    if len(s) < min_chars or not _clean_english_ratio_ok(s):
        return None
    return s


def clean_prose_long(raw: str, min_chars: int = 24000, max_chars: int = 150000,
                     reject_code: bool = True, reject_rpkg: bool = False) -> str | None:
    if not isinstance(raw, str) or len(raw) < min_chars:
        return None
    doc = M17.trim_prose_utf8(raw, min_chars=min_chars, max_chars=max_chars,
                              reject_code=reject_code, reject_rpkg=reject_rpkg)
    if not doc or not _clean_english_ratio_ok(doc):
        return None
    return doc


# --- Strictly disjoint higher-shard generators (never overlap mix17/mix18 or mix20!) ---

def gen_dolmino_pdf_long():
    # mix17 used shards 0..9, mix20 used shards 10..27 -> we use 28..59
    pdf_files = {tp: M17.hf_list_ext(M17.DOLMA_REPO, f"data/olmocr_science_pdfs-high_quality-{tp}-2e13", ".jsonl.zst") for tp in M17.PDF_TOPICS}
    for si in range(28, 60):
        for tp in M17.PDF_TOPICS:
            fs = pdf_files.get(tp, [])
            if si >= max(0, len(fs) - 1):
                continue
            got_b = 0
            for t in M17.iter_jsonl_zst_texts(M17.DOLMA_REPO, fs[si], max_dl_mb=18.0):
                doc = clean_prose_long(t, min_chars=24000, max_chars=150000, reject_code=True, reject_rpkg=True)
                if doc:
                    yield doc
                    got_b += len(doc.encode("utf-8"))
                    if got_b >= 4_500_000:
                        break


def gen_finepdfs_long_32k():
    # mix17 used 0..5, mix20 used 6..19 -> we use 20..44
    fs = M17.hf_list_ext("HuggingFaceFW/finepdfs", "data/eng_Latn/train", ".parquet")
    for f in fs[20:45]:
        url = f"https://huggingface.co/datasets/HuggingFaceFW/finepdfs/resolve/main/{f}"
        for row in M17.iter_parquet_range(url, ["text", "full_doc_lid_score"], rg_indices=range(0, 400, 2)):
            if (row.get("full_doc_lid_score") or 1.0) < 0.88 or len(row["text"] or "") < 24000:
                continue
            doc = clean_prose_long(row["text"], min_chars=24000, max_chars=150000, reject_code=True)
            if doc:
                yield doc


def gen_finepdfs_edu_long():
    # mix17 used 0..3, mix20 used 4..15 -> we use 16..40
    fs = M17.hf_list_ext("HuggingFaceFW/finepdfs-edu", "data/eng_Latn/train", ".parquet")
    for f in fs[16:41]:
        url = f"https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/{f}"
        for row in M17.iter_parquet_range(url, ["text"], rg_indices=range(0, 400, 2)):
            if len(row["text"] or "") < 24000:
                continue
            doc = clean_prose_long(row["text"], min_chars=24000, max_chars=150000, reject_code=True)
            if doc:
                yield doc


def gen_cranecode_long():
    # mix20 used fs[:80] (held = fs[-1]) -> we use fs[80:220]
    fs = M17.hf_list_ext(M17.DOLMA_REPO, "data/cranecode", ".jsonl.zst")
    hi = min(220, max(80, len(fs) - 2))
    for f in fs[80:hi]:
        for t in M17.iter_jsonl_zst_texts(M17.DOLMA_REPO, f, max_dl_mb=18.0):
            doc = clean_code_long(t, min_chars=18000, max_chars=130000)
            if doc:
                yield doc


def gen_dolmino_cc_long():
    # mix17 used 0..9, mix20 used 10..27 -> we use 28..59
    cc_files = {tp: M17.hf_list_ext(M17.DOLMA_REPO, f"data/common_crawl-high-quality_20_{tp}", ".jsonl.zst") for tp in M17.CC_TOPICS}
    for si in range(28, 60):
        for tp in M17.CC_TOPICS:
            fs = cc_files.get(tp, [])
            if si >= max(0, len(fs) - 1):
                continue
            got_b = 0
            for t in M17.iter_jsonl_zst_texts(M17.DOLMA_REPO, fs[si], max_dl_mb=16.0):
                if len(t) < 20000:
                    continue
                doc = clean_prose_long(t, min_chars=20000, max_chars=150000, reject_code=True)
                if doc:
                    yield doc
                    got_b += len(doc.encode("utf-8"))
                    if got_b >= 2_500_000:
                        break


def gen_finemath4_long():
    # mix17 used 0..3, mix20 used 4..13 -> we use 14..38
    fs = M17.hf_list_ext("HuggingFaceTB/finemath", "finemath-4plus", ".parquet")
    for f in fs[14:39]:
        url = f"https://huggingface.co/datasets/HuggingFaceTB/finemath/resolve/main/{f}"
        for row in M17.iter_parquet_range(url, ["text"]):
            if len(row["text"] or "") < 18000:
                continue
            doc = clean_prose_long(row["text"], min_chars=18000, max_chars=150000, reject_code=True)
            if doc:
                yield doc


# (key, parent_rel_files, display_name, how, target_mb, gen_fn, source_label)
LONG_SPECS = [
    (
        "dolmino_pdf_long",
        ("../mix18/train/dolmino_pdf-train.txt", "../mix20/train/dolmino_pdf_ext-train.txt"),
        "Dolma3 olmOCR science PDFs unclipped (6k-38k tok)",
        "lesson", 120.0, gen_dolmino_pdf_long,
        "allenai/dolma3_dolmino_mix-100B-1025:olmocr_2e13:long32k",
    ),
    (
        "finepdfs_long_32k",
        ("../mix18/train/finepdfs_long-train.txt", "../mix20/train/finepdfs_long_ext-train.txt"),
        "FinePDFs-Long English docs unclipped (6k-38k tok)",
        "page", 120.0, gen_finepdfs_long_32k,
        "HuggingFaceFW/finepdfs:eng_Latn:long32k",
    ),
    (
        "finepdfs_edu_long",
        ("../mix18/train/finepdfs_edu-train.txt", "../mix20/train/finepdfs_edu_ext-train.txt"),
        "FinePDFs-Edu English PDFs unclipped (6k-38k tok)",
        "lesson", 100.0, gen_finepdfs_edu_long,
        "HuggingFaceFW/finepdfs-edu:eng_Latn:long32k",
    ),
    (
        "cranecode_long",
        ("../mix20/train/cranecode-train.txt",),
        "Dolma3 CraneCode full long source files (4.5k-35k tok)",
        "code", 90.0, gen_cranecode_long,
        "allenai/dolma3_dolmino_mix-100B-1025:cranecode:long32k",
    ),
    (
        "dolmino_cc_long",
        ("../mix18/train/dolmino_cc-train.txt", "../mix20/train/dolmino_cc_ext-train.txt"),
        "Dolma3 Dolmino-HQ CC v20 long articles (5k-38k tok)",
        "page", 70.0, gen_dolmino_cc_long,
        "allenai/dolma3_dolmino_mix-100B-1025:cc_hq_20:long32k",
    ),
    (
        "finemath4_long",
        ("../mix18/train/finemath4-train.txt", "../mix20/train/finemath4_ext-train.txt"),
        "FineMath-4+ long math prose unclipped (4.5k-38k tok)",
        "lesson", 50.0, gen_finemath4_long,
        "HuggingFaceTB/finemath:finemath-4plus:long32k",
    ),
]


def load_existing_prefixes(rel_files: tuple[str, ...]) -> set[bytes]:
    seen = set()
    for rel in rel_files:
        p = (MIX_DIR / rel).resolve()
        if not p.exists():
            continue
        c = Corpus(str(p), raw_utf8=True)
        for i in range(len(c)):
            s = c[i]
            if s:
                seen.add(hashlib.blake2b(s[:180].lower().encode("utf-8", "ignore"), digest_size=12).digest())
    return seen


def load_held_with_cranecode():
    bench8 = M17.build_or_load_bench8()
    held13, held_keys, _ = M17.build_held13_from_dir(MIX17_HELD)
    # Also include cranecode-held.txt 13-grams so cranecode_long has 0 train/held overlap
    cc_held = MIX20_HELD / "cranecode-held.txt"
    if cc_held.exists():
        import numpy as np
        c = Corpus(str(cc_held), raw_utf8=True, preserve_indent=True)
        extra = []
        for i in range(len(c)):
            s = c[i]
            if not s:
                continue
            for dk in M17.doc_dedup_keys(s, "code"):
                held_keys.add(dk)
            ws = M17.norm_words(s)
            if len(ws) >= 13:
                extra.append(M17._ngram_hashes(ws, 13))
        if extra:
            held13 = np.unique(np.concatenate([held13] + extra))
    return bench8, held13, held_keys


def write_source(key: str, out_path: Path, target_mb: float, gen_fn, how: str,
                 bench8, held13, held_keys, parent_prefixes: set[bytes], tok: Vocab) -> dict:
    meta_path = out_path.with_suffix(".meta.json")
    if out_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if out_path.stat().st_size > 1_000_000 and meta.get("n_docs", 0) > 0:
            print(f"  [skip existing] {key}: {meta['n_docs']:,} docs, {meta['tokens_M']}M tok (tpt={meta['tok_per_text']})", flush=True)
            return meta

    t0 = time.time()
    target_bytes = int(target_mb * 1024 * 1024)
    seen_local = set(parent_prefixes)
    written_b = 0
    n_docs = 0
    f_bench = f_held = f_dup = f_short = 0
    tok_lens = []
    tmp_path = out_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as fout:
        for doc in gen_fn():
            h_pref = hashlib.blake2b(doc[:180].lower().encode("utf-8", "ignore"), digest_size=12).digest()
            if h_pref in seen_local:
                f_dup += 1
                continue
            dks = M17.doc_dedup_keys(doc, how)
            if any(k in held_keys for k in dks):
                f_held += 1
                continue
            ws = M17.norm_words(doc)
            if len(ws) >= 8 and M17._any_in_sorted(M17._ngram_hashes(ws, 8), bench8):
                f_bench += 1
                continue
            if len(ws) >= 13 and M17._any_in_sorted(M17._ngram_hashes(ws, 13), held13):
                f_held += 1
                continue
            tl = len(tok.enc(doc)) + 4
            if tl < 4200 or tl > 42000:
                f_short += 1
                continue
            seen_local.add(h_pref)
            chunk = doc + END_SEP
            fout.write(chunk)
            written_b += len(chunk.encode("utf-8"))
            n_docs += 1
            tok_lens.append(tl)
            if written_b >= target_bytes:
                break
    tmp_path.replace(out_path)
    idx_p = Path(str(out_path) + ".idx.npy")
    idx_p.unlink(missing_ok=True)
    M17.build_idx(out_path)
    c = Corpus(str(out_path), raw_utf8=True, preserve_indent=(how == "code"))
    end_n = len(c)
    while end_n > 0 and not c[end_n - 1].strip():
        end_n -= 1
    assert end_n == n_docs, f"{key}: end_n={end_n} != n_docs={n_docs}"
    tok_lens.sort()
    tpt = round(sum(tok_lens) / max(1, len(tok_lens)), 1)
    tokens_M = round(sum(tok_lens) / 1e6, 2)
    p50 = tok_lens[len(tok_lens) // 2] if tok_lens else 0
    p90 = tok_lens[int(0.90 * len(tok_lens))] if tok_lens else 0
    max_t = tok_lens[-1] if tok_lens else 0
    gt8 = sum(1 for x in tok_lens if x > 8192)
    gt16 = sum(1 for x in tok_lens if x > 16384)
    meta = {
        "n_docs": end_n,
        "bytes_MB": round(written_b / 1e6, 1),
        "tok_per_text": tpt,
        "tok_per_text_full": tpt,
        "ans_tok_per_text": tpt,
        "tokens_M": tokens_M,
        "p50_tok": p50,
        "p90_tok": p90,
        "max_tok": max_t,
        "docs_gt8k": gt8,
        "docs_gt16k": gt16,
        "sha256": M17.sha256_file(out_path),
        "filtered_bench": f_bench,
        "filtered_held": f_held,
        "filtered_dup": f_dup,
        "filtered_len": f_short,
        "sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [done] {key:18s}: {end_n:5,d} docs | {meta['bytes_MB']:5.1f} MB | {tokens_M:5.1f}M tok "
        f"(mean={tpt:.0f} p50={p50} p90={p90} max={max_t} >8k:{gt8} >16k:{gt16}) "
        f"| bench={f_bench} held={f_held} dup={f_dup} in {meta['sec']}s",
        flush=True,
    )
    return meta


def _apply_longctx_manifest(base_path: Path, out_path: Path, meta_map: dict[str, dict],
                            long_shares: dict[str, float], fmt_desc: str, trim_pool: str = "parents"):
    """Carve `long_shares` proportionally from matching parent prose/code parts (or all non-chat prose/code
    when `trim_pool='prose_code'`) so total share remains exactly 100.0000% while chat/CoT/dM shares stay intact."""
    spec = copy.deepcopy(json.loads(base_path.read_text(encoding="utf-8")))
    spec["format"] = fmt_desc
    spec["raw_utf8"] = True

    total_add = sum(long_shares.values())
    if trim_pool == "parents":
        # Carve each long source's share from its parent parts (falling back to general web/prose if parent is smaller)
        parent_take: dict[str, float] = {}
        overflow = 0.0
        by_file = {p["file"]: p for p in spec["parts"]}
        for key, parents, _nm, _how, _mb, _fn, _src in LONG_SPECS:
            add_s = long_shares.get(key, 0.0)
            if add_s <= 0:
                continue
            avail_list = [(pf, float(by_file[pf]["share"])) for pf in parents if pf in by_file]
            avail_sum = sum(v for _, v in avail_list)
            # Keep at least 25% of parent short/medium docs so length distribution stays smooth (no 6k hole)
            can_take = min(add_s, avail_sum * 0.75)
            for pf, pv in avail_list:
                take = can_take * (pv / max(avail_sum, 1e-9))
                parent_take[pf] = parent_take.get(pf, 0.0) + take
            overflow += max(0.0, add_s - can_take)
        for p in spec["parts"]:
            tk = parent_take.get(p["file"], 0.0)
            if tk > 0:
                p["share"] = round(float(p["share"]) - tk, 4)
        if overflow > 1e-4:
            # Take remaining overflow proportionally from short general web prose (`climbmix`, `fineweb`, `wikipedia`, `cosmopedia`)
            web_parts = [p for p in spec["parts"] if p["how"] in ("page", "lesson", "story") and not p.get("chat")]
            w_tot = sum(float(p["share"]) for p in web_parts)
            for p in web_parts:
                p["share"] = round(float(p["share"]) - overflow * (float(p["share"]) / max(w_tot, 1e-9)), 4)
    else:
        # Proportional carve across ALL non-chat prose+code parts (preserves 100% of chat/CoT/dM/QA share!)
        prose_parts = [p for p in spec["parts"] if p["how"] in ("page", "lesson", "story", "code") and not p.get("chat")]
        p_tot = sum(float(p["share"]) for p in prose_parts)
        assert p_tot > total_add + 5.0, f"prose/code pool ({p_tot:.2f}%) too small for {total_add:.2f}%"
        for p in prose_parts:
            p["share"] = round(float(p["share"]) * (1.0 - total_add / p_tot), 4)

    for key, _parents, ename, ehow, _mb, _fn, esrc in LONG_SPECS:
        sh = long_shares.get(key, 0.0)
        if sh <= 0 or key not in meta_map:
            continue
        em = meta_map[key]
        entry = {
            "name": ename,
            "file": f"../mix22/train/{key}-train.txt",
            "start": 0,
            "end": em["n_docs"],
            "how": ehow,
            "share": round(sh, 4),
            "tok_per_text": em["tok_per_text"],
            "tok_per_text_full": em["tok_per_text_full"],
            "ans_tok_per_text": em["ans_tok_per_text"],
            "tokens_M": em["tokens_M"],
            "sha256": em["sha256"],
            "filtered_bench": em["filtered_bench"],
            "filtered_held": em["filtered_held"],
            "source": esrc,
            "raw_utf8": True,
        }
        if ehow == "code":
            entry["preserve_indent"] = True
        spec["parts"].append(entry)

    # Exact 100.0000% share normalization on largest web part (eliminates 0.0001 rounding drift)
    tot_sh = sum(float(p["share"]) for p in spec["parts"])
    drift = round(100.0 - tot_sh, 4)
    if abs(drift) > 0:
        spec["parts"][0]["share"] = round(float(spec["parts"][0]["share"]) + drift, 4)
    spec["total_share"] = round(sum(float(p["share"]) for p in spec["parts"]), 4)
    spec["total_docs"] = sum(int(p["end"]) - int(p.get("start", 0)) for p in spec["parts"])
    out_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    # Sanity-check Corpus load
    c = Corpus(str(out_path))
    print(f"  [manifest] {out_path.name}: {len(spec['parts'])} parts, {spec['total_docs']:,} docs (Corpus len={len(c):,}), total_share={spec['total_share']:.4f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb-scale", type=float, default=1.0, help="scale target MB per source (e.g. 0.1 for smoke test)")
    ap.add_argument("--workers", type=int, default=4, help="parallel HF download threads")
    args = ap.parse_args()

    MIX22_TRAIN.mkdir(parents=True, exist_ok=True)
    tok = Vocab.load_file(str(UNIGRAM_PATH))
    print(f"=== Building mix22 unclipped 6k-38k long-context corpus into {MIX22_TRAIN} (scale={args.mb_scale:g}) ===", flush=True)
    bench8, held13, held_keys = load_held_with_cranecode()
    print(f"[D105] bench8={len(bench8):,} 8-grams | held13={len(held13):,} 13-grams | held_keys={len(held_keys):,}", flush=True)

    prefixes = {key: load_existing_prefixes(parents) for key, parents, *_ in LONG_SPECS}
    meta_map: dict[str, dict] = {}

    def _run_one(spec_row):
        key, _parents, _nm, how, mb, gen_fn, _src = spec_row
        out_p = MIX22_TRAIN / f"{key}-train.txt"
        return key, write_source(key, out_p, mb * args.mb_scale, gen_fn, how,
                                 bench8, held13, held_keys, prefixes[key], tok)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_run_one, row) for row in LONG_SPECS]
        for f in as_completed(futs):
            k, m = f.result()
            meta_map[k] = m

    tot_tok = sum(m["tokens_M"] for m in meta_map.values())
    tot_docs = sum(m["n_docs"] for m in meta_map.values())
    tot_gt8 = sum(m.get("docs_gt8k", 0) for m in meta_map.values())
    tot_gt16 = sum(m.get("docs_gt16k", 0) for m in meta_map.values())
    print(f"\n[summary] mix22 long-context pool: {tot_docs:,} docs, {tot_tok:.1f}M unique tok | >8k: {tot_gt8:,} docs | >16k: {tot_gt16:,} docs", flush=True)

    # 1. mix22-train.json (~12% unclipped 6k-38k docs)
    _apply_longctx_manifest(
        MIX_DIR / "mix21-train.json",
        MIX_DIR / "mix22-train.json",
        meta_map,
        {
            "dolmino_pdf_long": 2.4,
            "finepdfs_long_32k": 2.6,
            "finepdfs_edu_long": 2.2,
            "cranecode_long": 2.0,
            "dolmino_cc_long": 1.6,
            "finemath4_long": 1.2,
        },
        "mix22 Stage-1/2a raw-UTF-8 corpus: mix21 + 12% unclipped 6k-38k token long-context PDFs, math & code",
        trim_pool="parents",
    )
    # 2. mix22-anneal.json (~16% unclipped 6k-38k docs)
    _apply_longctx_manifest(
        MIX_DIR / "mix21-anneal.json",
        MIX_DIR / "mix22-anneal.json",
        meta_map,
        {
            "dolmino_pdf_long": 3.4,
            "finepdfs_long_32k": 3.6,
            "finepdfs_edu_long": 3.0,
            "cranecode_long": 2.4,
            "dolmino_cc_long": 2.0,
            "finemath4_long": 1.6,
        },
        "mix22 Stage-2c anneal raw-UTF-8 corpus: mix21-anneal + 16% unclipped 6k-38k token long-context PDFs, math & code",
        trim_pool="parents",
    )
    # 3. mix22-longctx-anneal.json (dedicated 32k context-extension cooldown: 28% unclipped 6k-38k docs, 100% of chat/CoT/dM/QA intact)
    _apply_longctx_manifest(
        MIX_DIR / "mix21-anneal.json",
        MIX_DIR / "mix22-longctx-anneal.json",
        meta_map,
        {
            "dolmino_pdf_long": 6.0,
            "finepdfs_long_32k": 6.0,
            "finepdfs_edu_long": 5.0,
            "cranecode_long": 5.0,
            "dolmino_cc_long": 3.5,
            "finemath4_long": 2.5,
        },
        "mix22 32k-context extension anneal corpus: 28% unclipped 6k-38k token PDFs/code/math + intact mix21 chat, CoT & dM loads",
        trim_pool="prose_code",
    )


if __name__ == "__main__":
    main()
