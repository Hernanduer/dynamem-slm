#!/usr/bin/env python3
"""Pull D105-deduped production Olmicro / Dolma 3 subsets into `data/mix22/train/olmicro_*.txt`
and idempotently fold them into `data/mix/mix22-{train,anneal,longctx-anneal}.json`.

Subsets folded (11 clean parts):
  - Long-context (100% <= 32k unclipped so `story_conv(max_len=32768)` never drops them!):
      1. `olmicro_lc_synth_cwe_32k`   : 350 docs, 8k-29.5k tok S2PDF + exact recomputed multi-turn word-tally QA
      2. `olmicro_olmocr_pdfs_2e14`   : 500 docs, 15k-31.8k tok Longmino olmOCR PDFs (science/software/lit/history/health)
  - Plain-prose CoT & QA (mix21-grade canonical `marked` format):
      3. `olmicro_verifiable_gpt41`   : 2,500 docs, plain-prose `<|think|>` CoT
      4. `olmicro_program_verifiable` : 2,500 docs, plain-prose `<|think|>` CoT (cross-deduped vs gpt41)
      5. `olmicro_wiki_to_rcqa`       : 4,000 docs, multi-turn Wikipedia RCQA + verified `<|load|>`/`<|sheet|>`
      6. `olmicro_nemotron_synth_qa`  : 3,000 docs, passage + multi-turn QA
      7. `olmicro_reddit_flashcards`  : 3,500 docs, orphan/NSFW-filtered direct QA (kept direct per N626)
  - Math, STEM & Code:
      8. `olmicro_tinymath_mind`      : 3,000 docs, clean Socratic math dialogues
      9. `olmicro_megamatt`           : 3,000 docs, step-by-step math explanations
     10. `olmicro_stem_heavy_crawl`   : 3,000 docs, STEM-heavy web prose
     11. `olmicro_stack_edu_v19_code` : 3,000 docs, Py/Rs/TS/C/SQL code (`preserve_indent=True`)

Applies strict D105 deduplication (0 benchmark 8-gram overlap vs `data/bench/*`, 0 held 13-gram overlap
vs `data/mix17/held/*`, `data/mix19/held/*`, `data/mix20/held/*`, `data/mix/mix17-valid.txt`).
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

REPO_ROOT = Path("/home/lucas/agents/slm")
CODE_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"
OUT_DIR = DATA_ROOT / "mix22" / "train"
MIX_DIR = DATA_ROOT / "mix"
EOT_DELIM = "\n<|endoftext|>\n"

sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from slm.stories import Corpus, marked  # noqa: E402
from slm.tok import Vocab  # noqa: E402
from slm.wiki import LocalWikiIndex  # noqa: E402
import pull_olmicro_preview as POP  # noqa: E402

TOK = Vocab.load_file(str(CODE_ROOT / "runs/diag/words/unigram24k-mix18.json"))

_WORD_RE = re.compile(r"[a-z0-9]+")
_CWE_STOP = frozenset({
    "the", "and", "that", "this", "with", "from", "have", "were", "been", "their", "they", "them",
    "which", "when", "where", "what", "there", "these", "those", "into", "about", "after", "before",
    "between", "under", "over", "more", "most", "some", "such", "than", "then", "also", "only",
    "other", "each", "many", "much", "very", "well", "will", "would", "could", "should", "might",
    "must", "does", "done", "being", "through", "during", "while", "within", "without", "across",
    "because", "since", "however", "therefore", "although", "though", "both", "either", "neither",
    "first", "second", "third", "using", "used", "based", "given", "found", "shown", "table",
    "figure", "page", "section", "chapter", "http", "https", "www", "com", "org", "edu", "pdf",
    "html", "tbody", "thead", "class", "style", "width", "height", "colspan", "rowspan",
})

_CWE_ABSENT_POOL = (
    "glacier", "volcano", "pendulum", "orchard", "compass", "lantern", "submarine", "telescope",
    "tapestry", "cathedral", "labyrinth", "lighthouse", "meteorite", "cinnamon", "porcelain",
    "windmill", "accordion", "marigold", "albatross", "hourglass", "obsidian", "turquoise",
    "kaleidoscope", "archipelago", "chrysanthemum", "constellation", "monastery", "observatory",
)

_CWE_Q_TEMPLATES = (
    "How many times does the word '{w}' appear in the passage?",
    "Can you tally the exact occurrences of '{w}' in the text above?",
    "How many mentions of '{w}' are in this document?",
    "Count how many times '{w}' shows up in the passage.",
    "What is the exact frequency of the term '{w}' in the text?",
)

_CWE_A_TEMPLATES = (
    "It appears {n} times.",
    "There are {n} occurrences of '{w}' in the passage.",
    "I count exactly {n} mentions of '{w}'.",
    "The term '{w}' shows up {n} times.",
)


def _ngram_hashes(words: list[str], n: int):
    lim = len(words) - n + 1
    for i in range(max(0, lim)):
        yield hash(" ".join(words[i:i + n]))


def build_d105_filters() -> tuple[set[int], set[int]]:
    """Build compact fast in-process hash sets of benchmark 8-grams and held-split 13-grams (<250 MB RAM, <5s)."""
    bench_8: set[int] = set()
    held_13: set[int] = set()

    def _add_text(txt: str, n: int, dest: set[int]):
        w = _WORD_RE.findall(txt.lower())
        if len(w) >= n:
            dest.update(_ngram_hashes(w, n))

    # 1. Benchmarks (8-grams; cap huge 144 MB synthetic boxes/items.jsonl at first 8,000 items covering 100% of eval)
    bench_dir = DATA_ROOT / "bench"
    for p in sorted(bench_dir.rglob("*")):
        if not p.is_file() or p.suffix not in (".jsonl", ".json", ".txt", ".csv"):
            continue
        if p.name == "train.jsonl":
            continue
        if p.suffix == ".jsonl":
            max_lines = 8000 if p.stat().st_size > 20_000_000 else 100_000
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for li, line in enumerate(f):
                    if li >= max_lines:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for k in ("story", "context", "passage", "prompt", "question", "text", "premise"):
                        v = obj.get(k)
                        if isinstance(v, str) and len(v) >= 24:
                            _add_text(v, 8, bench_8)
        elif p.suffix == ".json":
            try:
                raw = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            stack = [raw]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    for k, v in cur.items():
                        if isinstance(v, str) and len(v) >= 24:
                            _add_text(v, 8, bench_8)
                        elif isinstance(v, (dict, list)):
                            stack.append(v)
                elif isinstance(cur, list):
                    stack.extend(cur)
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for seg in txt.split("<|endoftext|>"):
                if len(seg) >= 24:
                    _add_text(seg, 8, bench_8)

    # 2. Held splits (13-grams)
    held_paths: list[Path] = []
    v_adult = MIX_DIR / "mix17-valid.txt"
    if v_adult.exists():
        held_paths.append(v_adult)
    for hd in (DATA_ROOT / "mix22/held", DATA_ROOT / "mix17/held", DATA_ROOT / "mix19/held", DATA_ROOT / "mix20/held"):
        if hd.exists():
            held_paths.extend(sorted(p for p in hd.iterdir() if p.is_file() and p.suffix in (".txt", ".jsonl")))
    for p in held_paths:
        if p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        _add_text(line, 13, held_13)
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for seg in txt.split("<|endoftext|>"):
                if len(seg) >= 40:
                    _add_text(seg, 13, held_13)

    print(f"[D105] loaded {len(bench_8):,} bench 8-grams and {len(held_13):,} held 13-grams", flush=True)
    return bench_8, held_13


def is_d105_clean(text: str, bench_8: set[int], held_13: set[int]) -> tuple[bool, str]:
    w = _WORD_RE.findall(text.lower())
    if len(w) >= 8:
        for h in _ngram_hashes(w, 8):
            if h in bench_8:
                return False, "bench"
    if len(w) >= 13:
        for h in _ngram_hashes(w, 13):
            if h in held_13:
                return False, "held"
    return True, ""


def _crop_to_tok_budget(passage: str, target_toks: int) -> tuple[str, int] | None:
    """Cleanly crop a long S2PDF passage on a paragraph boundary to `[0.75*target, target]` tokens."""
    # Coarse character pre-slice so tokenization stays fast
    approx_chars = int(target_toks * 4.8)
    cand = passage[:approx_chars]
    paras = [p.strip() for p in re.split(r"\n{2,}", cand) if p.strip()]
    if len(paras) < 4:
        paras = [p.strip() for p in cand.splitlines() if p.strip()]
    if not paras:
        return None
    kept: list[str] = []
    tok_cnt = 0
    for p in paras:
        pt = len(TOK.enc(p)) + 1
        if tok_cnt + pt > target_toks:
            if tok_cnt >= max(7500, int(target_toks * 0.65)):
                break
            # Take prefix of this long paragraph if we still haven't hit minimum
            need_chars = max(400, int((target_toks - tok_cnt) * 3.5))
            sub = p[:need_chars]
            cut = max(sub.rfind(". "), sub.rfind("\n"))
            if cut > 200:
                sub = sub[:cut + 1]
            kept.append(sub.strip())
            tok_cnt += len(TOK.enc(sub)) + 1
            break
        kept.append(p)
        tok_cnt += pt
    out = "\n\n".join(kept).strip()
    n_toks = len(TOK.enc(out))
    if n_toks < 7000 or n_toks > 30000:
        return None
    return out, n_toks


def fmt_lc_cwe_32k(text: str, rng: random.Random) -> str | None:
    """Build 100% unclipped 8k-29.5k token S2PDF multi-turn exact word-count QA from `lc_synth-cwe_s2pdf`."""
    t = POP._clean_text(text)
    if len(t) < 25000:
        return None
    # Strip original trailing synthetic QA block if present
    tail_start = max(0, len(t) - 6500)
    m0 = re.search(r"\n+Question:", t[tail_start:])
    passage_raw = t[:tail_start + m0.start()].strip() if m0 else t
    # Varied lengths spanning 8k..28.5k tokens so both L=16384 and L=32768 rows see rich intact long QA
    target_toks = rng.choice((10000, 13000, 15000, 18000, 22000, 26000, 28500))
    cropped_res = _crop_to_tok_budget(passage_raw, target_toks)
    if cropped_res is None:
        return None
    passage, n_toks = cropped_res
    # Reject HTML-table-heavy boilerplate documents
    if passage.count("<td>") > 250 or passage.count("<tr>") > 120:
        return None
    # Exact case-insensitive whole-word frequencies over the cropped passage
    alpha_words = re.findall(r"\b[a-z]{5,14}\b", passage.lower())
    counts = Counter(w for w in alpha_words if w not in _CWE_STOP)
    cands = [(w, c) for w, c in counts.items() if 6 <= c <= 220]
    if len(cands) < 4:
        return None
    rng.shuffle(cands)
    picked = cands[:rng.randint(3, 5)]
    turns: list[tuple[str, str]] = []
    for i, (w, expected_c) in enumerate(picked):
        # Double-check exact regex count matches Counter count
        exact_c = len(re.findall(rf"\b{re.escape(w)}\b", passage, re.I))
        if exact_c != expected_c or exact_c <= 0:
            continue
        q = rng.choice(_CWE_Q_TEMPLATES).format(w=w)
        a = rng.choice(_CWE_A_TEMPLATES).format(w=w, n=exact_c)
        turns.append((f"{passage}\n\n{q}" if not turns else q, a))
    # Add 1 absent-word 0-count turn 65% of the time so the model checks instead of guessing positive counts
    if turns and rng.random() < 0.65:
        abs_cands = [aw for aw in _CWE_ABSENT_POOL if not re.search(rf"\b{re.escape(aw)}\b", passage, re.I)]
        if abs_cands:
            aw = rng.choice(abs_cands)
            q0 = rng.choice(_CWE_Q_TEMPLATES).format(w=aw)
            a0 = rng.choice((
                f"0 — the word '{aw}' does not appear in the passage.",
                f"There are 0 occurrences of '{aw}' in the text.",
            ))
            turns.append((q0, a0))
    if len(turns) < 2:
        return None
    rec = POP._format_marked_turns(turns)
    if len(TOK.enc(rec)) > 31500:
        return None
    return rec


def _write_mix22_part(
    slug: str,
    name: str,
    repo: str,
    folder0: str,
    docs: list[str],
    how: str,
    f_bench: int,
    f_held: int,
    chat: bool = False,
    preserve_indent: bool = False,
    dm_loads: dict | None = None,
) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"olmicro_{slug}-train.txt"
    with out_p.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(d.strip() + EOT_DELIM)
    idx_p = Path(str(out_p) + ".idx.npy")
    if idx_p.exists():
        idx_p.unlink()
    if how == "qa":
        n_m = sum(1 for d in docs[:200] if marked(d))
        assert n_m == min(len(docs), 200), f"{slug}: marked() parsed {n_m}/{min(len(docs), 200)}"
    step = max(1, len(docs) // 400)
    samp = docs[::step]
    tot_t = sum(len(TOK.enc(d)) for d in samp)
    ans_t = 0
    for d in samp:
        parts = d.split("<|reply|>")
        if len(parts) > 1:
            ans_t += sum(len(TOK.enc(p.split("<|user|>")[0])) for p in parts[1:])
        else:
            ans_t += len(TOK.enc(d))
    tpt = round(tot_t / max(len(samp), 1), 1)
    atpt = round(ans_t / max(len(samp), 1), 1)
    toks_m = round(tpt * len(docs) / 1e6, 2)
    h = hashlib.sha256()
    with out_p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    mb = out_p.stat().st_size / 1e6
    print(
        f"  [DONE] olmicro_{slug:22s}: docs={len(docs):5d} | {mb:6.2f} MB | tpt={tpt:7.1f} | "
        f"~{toks_m:5.2f}M tok | drop(bench={f_bench}, held={f_held})",
        flush=True,
    )
    part: dict = {
        "name": name,
        "file": f"../mix22/train/{out_p.name}",
        "start": 0,
        "end": len(docs),
        "how": how,
        "share": 0.0,  # filled per manifest
        "tok_per_text": tpt,
        "tok_per_text_full": tpt,
        "ans_tok_per_text": atpt,
        "tokens_M": toks_m,
        "sha256": h.hexdigest(),
        "filtered_bench": f_bench,
        "filtered_held": f_held,
        "source": f"{repo}:{folder0}",
        "raw_utf8": True,
    }
    if chat:
        part["chat"] = True
    if preserve_indent:
        part["preserve_indent"] = True
    if dm_loads is not None:
        part["dm_loads"] = dm_loads
    return part


def fold_into_manifest(manifest_path: Path, olmicro_parts: list[dict], share_map: dict[str, float]):
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Idempotent: strip any prior olmicro_* parts before re-adding
    base_parts = [p for p in spec["parts"] if not str(p.get("file", "")).startswith("../mix22/train/olmicro_")]
    base_sum = sum(float(p["share"]) for p in base_parts)
    new_total = sum(share_map[p["file"]] for p in olmicro_parts)
    scale = (100.0 - new_total) / base_sum
    merged = []
    for p in base_parts:
        p2 = dict(p)
        p2["share"] = round(float(p["share"]) * scale, 4)
        merged.append(p2)
    for op in olmicro_parts:
        op2 = dict(op)
        op2["share"] = round(share_map[op["file"]], 4)
        merged.append(op2)
    # Absorb tiny 0.0001 rounding drift into largest base prose part
    drift = round(100.0 - sum(float(p["share"]) for p in merged), 4)
    if abs(drift) > 0:
        merged[0]["share"] = round(float(merged[0]["share"]) + drift, 4)
    spec["parts"] = merged
    spec["total_share"] = round(sum(float(p["share"]) for p in merged), 4)
    spec["total_docs"] = sum(int(p["end"]) - int(p.get("start", 0)) for p in merged)
    assert abs(spec["total_share"] - 100.0) < 1e-4, f"{manifest_path.name}: share={spec['total_share']}"
    if "Olmicro" not in spec.get("format", ""):
        spec["format"] = spec.get("format", "") + " + D105-clean Olmicro/Dolma3 long-ctx, CoT, QA, math & code"
    manifest_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    c = Corpus(str(manifest_path))
    print(
        f"  [MANIFEST] {manifest_path.name}: {len(merged)} parts (+{len(olmicro_parts)} olmicro = {new_total:.2f}%), "
        f"total_docs={spec['total_docs']:,} (Corpus={len(c):,}), share={spec['total_share']:.4f}%",
        flush=True,
    )


def _reuse_existing_part(
    slug: str,
    name: str,
    repo: str,
    folder0: str,
    how: str,
    chat: bool = False,
    preserve_indent: bool = False,
) -> dict | None:
    out_p = OUT_DIR / f"olmicro_{slug}-train.txt"
    if not out_p.exists() or out_p.stat().st_size < 10_000:
        return None
    docs = [d.strip() for d in out_p.read_text(encoding="utf-8", errors="replace").split("<|endoftext|>") if d.strip()]
    if not docs:
        return None
    dm_loads = None
    if slug == "wiki_to_rcqa":
        w_loads = sum(1 for d in docs if "<|load|>" in d)
        w_turns = sum(d.count("<|reply|>") for d in docs)
        dm_loads = {
            "rewritten_turns": w_loads,
            "total_turns": w_turns,
            "docs": len(docs),
            "rate_pct": round(100.0 * w_loads / max(w_turns, 1), 2),
            "mode": "passaged_wiki_verified",
        }
    return _write_mix22_part(slug, name, repo, folder0, docs, how, 0, 0, chat=chat, preserve_indent=preserve_indent, dm_loads=dm_loads)


def main():
    bench_8, held_13 = build_d105_filters()
    idx = LocalWikiIndex()
    rng = random.Random(222026)
    repo_d = "allenai/dolma3_dolmino_mix-100B-1025"
    repo_l = "allenai/dolma3_longmino_mix-50B-1025"
    built: list[dict] = []

    def _keep_clean(rec: str, fb_fh: list[int]) -> bool:
        ok, why = is_d105_clean(rec, bench_8, held_13)
        if not ok:
            if why == "bench":
                fb_fh[0] += 1
            else:
                fb_fh[1] += 1
            return False
        return True

    # 1. `lc_synth_cwe_32k` (350 unclipped 8k-29.5k S2PDF multi-turn exact word-count QA)
    ex = _reuse_existing_part("lc_synth_cwe_32k", "Olmicro Longmino LC-Synth CWE S2PDF (8k-29.5k unclipped exact QA)", repo_l, "data/lc_synth-cwe_s2pdf", "qa", chat=True)
    if ex is not None:
        built.append(ex)
    else:
        docs, seen = [], set()
        stat = [0, 0]
        for fp in POP.list_hf_files(repo_l, "data/lc_synth-cwe_s2pdf", max_files=8):
            if len(docs) >= 350:
                break
            for obj in POP.stream_jsonl_zst(repo_l, fp, max_docs=140):
                rec = fmt_lc_cwe_32k(obj.get("text", ""), rng)
                if not rec:
                    continue
                h = hashlib.blake2b(rec[:512].encode("utf-8", errors="ignore"), digest_size=8).digest()
                if h in seen or not _keep_clean(rec, stat):
                    continue
                seen.add(h)
                docs.append(rec)
                if len(docs) >= 350:
                    break
        built.append(_write_mix22_part(
            "lc_synth_cwe_32k",
            "Olmicro Longmino LC-Synth CWE S2PDF (8k-29.5k unclipped exact QA)",
            repo_l, "data/lc_synth-cwe_s2pdf", docs, "qa", stat[0], stat[1], chat=True,
        ))

    # 2. `olmocr_pdfs_2e14` (266+ strictly <= 31.8k unclipped Longmino science/software/lit/history/health PDFs)
    pdf_folders = [
        "data/olmocr_science_pdfs-high_quality-science_tech-2e14",
        "data/olmocr_science_pdfs-high_quality-software_dev-2e14",
        "data/olmocr_science_pdfs-high_quality-literature-2e14",
        "data/olmocr_science_pdfs-high_quality-history-2e14",
        "data/olmocr_science_pdfs-high_quality-health-2e14",
    ]
    ex = _reuse_existing_part("olmocr_pdfs_2e14", "Olmicro Longmino olmOCR PDFs 2e14 (12k-31.8k unclipped)", repo_l, pdf_folders[0], "lesson")
    if ex is not None:
        built.append(ex)
    else:
        docs, seen = [], set()
        stat = [0, 0]
        for folder in pdf_folders:
            fgot = 0
            for fp in POP.list_hf_files(repo_l, folder, max_files=4):
                if fgot >= 100 or len(docs) >= 500:
                    break
                for obj in POP.stream_jsonl_zst(repo_l, fp, max_docs=120):
                    rec = POP.fmt_prose(obj.get("text", ""), 12000)
                    if not rec:
                        continue
                    nt = len(TOK.enc(rec))
                    if nt < 12000 or nt > 31800:
                        continue
                    h = hashlib.blake2b(rec[:512].encode("utf-8", errors="ignore"), digest_size=8).digest()
                    if h in seen or not _keep_clean(rec, stat):
                        continue
                    seen.add(h)
                    docs.append(rec)
                    fgot += 1
                    if fgot >= 100 or len(docs) >= 500:
                        break
        built.append(_write_mix22_part(
            "olmocr_pdfs_2e14",
            "Olmicro Longmino olmOCR PDFs 2e14 (12k-31.8k unclipped)",
            repo_l, pdf_folders[0], docs, "lesson", stat[0], stat[1],
        ))

    # 3 & 4. `verifiable_gpt41` & `program_verifiable` (2,500 each, plain-prose CoT, cross-deduped)
    verif_seen: set[str] = set()
    for slug, name, repo, folder, target in [
        ("verifiable_gpt41", "Olmicro Longmino Verifiable-GPT4.1 (plain-prose <think>)", repo_l, "data/verifiable-gpt41", 2500),
        ("program_verifiable", "Olmicro Dolma3 Program-Verifiable (plain-prose <think>)", repo_d, "data/program_verifiable", 2500),
    ]:
        ex = _reuse_existing_part(slug, name, repo, folder, "qa", chat=True)
        if ex is not None:
            built.append(ex)
            continue
        docs = []
        stat = [0, 0]
        for fp in POP.list_hf_files(repo, folder, max_files=8):
            if len(docs) >= target:
                break
            for obj in POP.stream_jsonl_zst(repo, fp, max_docs=1200):
                got = POP.fmt_verifiable_cot(obj.get("text", ""))
                if not got:
                    continue
                rec, dkey = got
                if dkey in verif_seen or not _keep_clean(rec, stat):
                    continue
                verif_seen.add(dkey)
                docs.append(rec)
                if len(docs) >= target:
                    break
        built.append(_write_mix22_part(slug, name, repo, folder, docs, "qa", stat[0], stat[1], chat=True))

    # 5. `wiki_to_rcqa` (4,000 multi-turn Wikipedia RCQA + verified closed-book `<|load|>`)
    ex = _reuse_existing_part("wiki_to_rcqa", "Olmicro Dolma3 Wiki-to-RCQA (reading QA + verified <load>) [+dM <load>]", repo_d, "data/wiki_to_rcqa-part1", "qa", chat=True)
    if ex is not None:
        built.append(ex)
    else:
        w_docs, w_seen = [], set()
        w_loads = w_turns = 0
        stat = [0, 0]
        for folder in ("data/wiki_to_rcqa-part1", "data/wiki_to_rcqa-part2", "data/wiki_to_rcqa-part3"):
            for fp in POP.list_hf_files(repo_d, folder, max_files=6):
                if len(w_docs) >= 4000:
                    break
                for obj in POP.stream_jsonl_zst(repo_d, fp, max_docs=450):
                    got = POP.fmt_wiki_rcqa_doc(obj.get("text", ""), idx, rng, convert_rate=0.70)
                    if not got:
                        continue
                    rec, has_load, dkey = got
                    if dkey in w_seen or not _keep_clean(rec, stat):
                        continue
                    w_seen.add(dkey)
                    w_docs.append(rec)
                    w_turns += rec.count("<|reply|>")
                    if has_load:
                        w_loads += 1
                    if len(w_docs) >= 4000:
                        break
        rng.shuffle(w_docs)
        built.append(_write_mix22_part(
            "wiki_to_rcqa",
            "Olmicro Dolma3 Wiki-to-RCQA (reading QA + verified <load>) [+dM <load>]",
            repo_d, "data/wiki_to_rcqa-part1", w_docs, "qa", stat[0], stat[1], chat=True,
            dm_loads={
                "rewritten_turns": w_loads,
                "total_turns": w_turns,
                "docs": len(w_docs),
                "rate_pct": round(100.0 * w_loads / max(w_turns, 1), 2),
                "mode": "passaged_wiki_verified",
            },
        ))

    # 6. `reddit_flashcards` (3,500 orphan/NSFW-filtered direct QA, kept direct pending next Qwen run per N626)
    rf_docs, rf_seen = [], set()
    stat = [0, 0]
    for fp in POP.list_hf_files(repo_l, "data/reddit_to_flashcards-high_relevance", max_files=8):
        if len(rf_docs) >= 3500:
            break
        for obj in POP.stream_jsonl_zst(repo_l, fp, max_docs=1200):
            for q, a in POP.parse_reddit_flashcards_doc(obj.get("text", "")):
                h = hashlib.blake2b(q[:180].lower().encode("utf-8", errors="ignore"), digest_size=8).digest()
                if h in rf_seen:
                    continue
                rec = POP._format_marked_turns([(q, a)])
                if not _keep_clean(rec, stat):
                    continue
                rf_seen.add(h)
                rf_docs.append(rec)
                if len(rf_docs) >= 3500:
                    break
            if len(rf_docs) >= 3500:
                break
    rng.shuffle(rf_docs)
    built.append(_write_mix22_part(
        "reddit_flashcards",
        "Olmicro Dolma3 Reddit-to-Flashcards HQ (orphan-filtered direct QA, N626)",
        repo_l, "data/reddit_to_flashcards-high_relevance", rf_docs, "qa", stat[0], stat[1], chat=True,
    ))

    # 7-11. Remaining clean subsets (Nemotron QA, TinyMath-MIND, MegaMath, STEM crawl, Stack-Edu v19 code)
    other_specs = [
        ("nemotron_synth_qa", "Olmicro Dolma3 Nemotron Synth-QA (passage + QA)", repo_d, ["data/nemotron-synth-qa"], 4, 3000, "qa", True, False, POP.fmt_nemotron_qa),
        ("tinymath_mind", "Olmicro Dolma3 TinyMath-MIND (Socratic math dialogues)", repo_d, ["data/tinymath-mind"], 4, 3000, "lesson", False, False, POP.fmt_tinymath_mind),
        ("megamatt", "Olmicro Dolma3 MegaMath (step-by-step math explanations)", repo_d, ["data/megamatt"], 3, 3000, "lesson", False, False, POP.fmt_prose),
        ("stem_heavy_crawl", "Olmicro Dolma3 STEM-Heavy Crawl", repo_d, ["data/stem-heavy-crawl"], 8, 3000, "page", False, False, POP.fmt_prose),
        ("stack_edu_v19_code", "Olmicro Dolma3 Stack-Edu Vigintile-19 Code (Py/Rs/TS/C/SQL)", repo_d, [
            "data/stack_edu-fim_vigintile_19_Python",
            "data/stack_edu-fim_vigintile_19_Rust",
            "data/stack_edu-fim_vigintile_19_TypeScript",
            "data/stack_edu-fim_vigintile_19_C",
            "data/stack_edu-fim_vigintile_19_SQL",
        ], 2, 3000, "code", False, True, POP.fmt_code),
    ]
    for slug, name, repo, folders, fpf, target, how, chat, pind, fmt_fn in other_specs:
        docs, seen = [], set()
        stat = [0, 0]
        per_folder = max(1, (target + len(folders) - 1) // len(folders))
        for folder in folders:
            fgot = 0
            for fp in POP.list_hf_files(repo, folder, max_files=fpf):
                if fgot >= per_folder or len(docs) >= target:
                    break
                for obj in POP.stream_jsonl_zst(repo, fp, max_docs=min(per_folder * 2, 1600)):
                    rec = fmt_fn(obj.get("text", ""))
                    if not rec:
                        continue
                    h = hashlib.blake2b(rec[:512].encode("utf-8", errors="ignore"), digest_size=8).digest()
                    if h in seen or not _keep_clean(rec, stat):
                        continue
                    seen.add(h)
                    docs.append(rec)
                    fgot += 1
                    if fgot >= per_folder or len(docs) >= target:
                        break
        built.append(_write_mix22_part(slug, name, repo, folders[0], docs, how, stat[0], stat[1], chat=chat, preserve_indent=pind))

    # Share maps for mix22-train (10.0%), mix22-anneal (11.5%), mix22-longctx-anneal (14.5%)
    train_shares = {
        "../mix22/train/olmicro_lc_synth_cwe_32k-train.txt": 2.0,
        "../mix22/train/olmicro_olmocr_pdfs_2e14-train.txt": 1.8,
        "../mix22/train/olmicro_verifiable_gpt41-train.txt": 1.2,
        "../mix22/train/olmicro_program_verifiable-train.txt": 1.0,
        "../mix22/train/olmicro_wiki_to_rcqa-train.txt": 0.6,
        "../mix22/train/olmicro_reddit_flashcards-train.txt": 0.3,
        "../mix22/train/olmicro_nemotron_synth_qa-train.txt": 0.6,
        "../mix22/train/olmicro_tinymath_mind-train.txt": 0.7,
        "../mix22/train/olmicro_megamatt-train.txt": 0.6,
        "../mix22/train/olmicro_stem_heavy_crawl-train.txt": 0.6,
        "../mix22/train/olmicro_stack_edu_v19_code-train.txt": 0.6,
    }
    anneal_shares = {
        "../mix22/train/olmicro_lc_synth_cwe_32k-train.txt": 2.4,
        "../mix22/train/olmicro_olmocr_pdfs_2e14-train.txt": 2.0,
        "../mix22/train/olmicro_verifiable_gpt41-train.txt": 1.6,
        "../mix22/train/olmicro_program_verifiable-train.txt": 1.3,
        "../mix22/train/olmicro_wiki_to_rcqa-train.txt": 0.8,
        "../mix22/train/olmicro_reddit_flashcards-train.txt": 0.3,
        "../mix22/train/olmicro_nemotron_synth_qa-train.txt": 0.7,
        "../mix22/train/olmicro_tinymath_mind-train.txt": 0.7,
        "../mix22/train/olmicro_megamatt-train.txt": 0.6,
        "../mix22/train/olmicro_stem_heavy_crawl-train.txt": 0.5,
        "../mix22/train/olmicro_stack_edu_v19_code-train.txt": 0.6,
    }
    longctx_shares = {
        "../mix22/train/olmicro_lc_synth_cwe_32k-train.txt": 4.2,
        "../mix22/train/olmicro_olmocr_pdfs_2e14-train.txt": 3.2,
        "../mix22/train/olmicro_verifiable_gpt41-train.txt": 1.8,
        "../mix22/train/olmicro_program_verifiable-train.txt": 1.4,
        "../mix22/train/olmicro_wiki_to_rcqa-train.txt": 0.8,
        "../mix22/train/olmicro_reddit_flashcards-train.txt": 0.3,
        "../mix22/train/olmicro_nemotron_synth_qa-train.txt": 0.7,
        "../mix22/train/olmicro_tinymath_mind-train.txt": 0.6,
        "../mix22/train/olmicro_megamatt-train.txt": 0.5,
        "../mix22/train/olmicro_stem_heavy_crawl-train.txt": 0.5,
        "../mix22/train/olmicro_stack_edu_v19_code-train.txt": 0.5,
    }

    fold_into_manifest(MIX_DIR / "mix22-train.json", built, train_shares)
    fold_into_manifest(MIX_DIR / "mix22-anneal.json", built, anneal_shares)
    fold_into_manifest(MIX_DIR / "mix22-longctx-anneal.json", built, longctx_shares)
    print("=== OLMICRO FOLD INTO MIX22 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
