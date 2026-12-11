#!/usr/bin/env python3
"""Build self-contained, unpruned, raw-UTF-8 `mix17` corpus (D296) into `data/mix17/` and
assemble `data/mix/mix17-{train,anneal,held}.json` + `data/mix/mix17-valid.txt` with ZERO
cross-references to old mixes (`mix1..mix16b`).

Key principles (D296):
  1. Restore dropped sources (SimpleStories, Simple English Wikipedia, FairytaleQA, SODA,
     SmolChat, SmolTalk2 chat & think, PersonaChat, Alpaca-Cleaned, R1-Distill CoT,
     STEM StackExchange sites) + pull bigger slices of large web/PDF/math/chat corpora.
  2. Drop legacy pruning filters:
     - NO `min_in_list` / `max_let_frac` vocab coverage gates.
     - NO Markdown bans, NO LaTeX bans (only skip `[asy]` drawing-only MATH items).
     - NO courtesy-phrase or AI-mention blacklists (only genuine hard refusals & web spam).
     - NO HelpSteer2 `verbosity <= 2` cap.
  3. Allow raw UTF-8 verbatim instead of ASCII-normalizing or dropping non-ASCII docs
     (only strip broken control chars and SLM protocol sentinels).
  4. Raise length & `<think>` caps for 4k/8k context & D290 `max_think=512`:
     - Prose: paragraph-boundary trimmed only above 24,000 chars (~6,000 tok), never dropped for length.
     - Chat / QA / Reading: up to 16,000 chars (~4,000 tok), up to 8 turns, reply up to 8,000 chars.
     - Plain-English `<think>` CoT: `<think>` up to 512 tokens (~2,200 chars), total up to 3,072 tokens.
  5. Strict two-phase holdout-first decontamination:
     - D105 8-gram decontamination against 100% of `data/bench/*` + `folio_v2_validation` + `rs_dev`.
     - 13-gram + exact-hash + prompt-hash decontamination against `valid-adult.txt` (copied into
       `data/mix17/held/valid-adult.txt`) and ALL `data/mix17/held/*.txt` splits.
  6. 100% self-contained: EVERY path in `data/mix/mix17-*.json` and `mix17-valid.txt` resolves
     strictly inside `data/mix17/`. Resumable per source via `.meta.json`.

Usage:
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= .venv/bin/python -u runs/diag/build_mix17.py [--jobs 3]
"""
import argparse
import concurrent.futures
import csv
import gc
import gzip
import hashlib
import html
import io
import json
import mmap
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path("/home/lucas/agents/slm")
WT_MAIN = Path(__file__).resolve().parents[2]
if str(WT_MAIN) not in sys.path:
    sys.path.insert(0, str(WT_MAIN))

from slm.stories import Corpus, END, WikiSheets  # noqa: E402
from slm.tok import Vocab  # noqa: E402

OUT_ROOT = ROOT / "data" / "mix17"
TRAIN_DIR = OUT_ROOT / "train"
HELD_DIR = OUT_ROOT / "held"
MIX_DIR = ROOT / "data" / "mix"
CACHE_DIR = ROOT / "build" / "mix17_cache"
COT_CACHE_DIR = ROOT / "build" / "hf_mix13_cot_cache"

WORDS_16K = WT_MAIN / "runs" / "diag" / "words" / "16384-mix10b.txt"
TOK = Vocab(WORDS_16K.read_text(encoding="utf-8").splitlines() + ["->"])

_TLS = threading.local()


def get_session():
    s = getattr(_TLS, "sess", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "slm-mix17-builder/1.0"})
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _TLS.sess = s
    return s


# ---------------------------------------------------------------------------
# Raw UTF-8 Cleaning & Minimal Hygiene (NO ASCII normalization, NO in-list, NO markdown/LaTeX bans!)
# ---------------------------------------------------------------------------
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff\u200b]")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MULTI_SP_RE = re.compile(r"[ \t]{2,}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[a-z0-9]+")
_CALC_MARK_RE = re.compile(r"<<[^<>]{1,64}>>")
_SENTINEL_RE = re.compile(r"<\|(?:endoftext|reply|user|think|/think)\|>|</?think>")

# Only genuine hard AI refusal boilerplate — NEVER ban mentions of OpenAI/ChatGPT/Claude or courtesy phrases!
_HARD_REFUSAL = re.compile(
    r"(?i)(?:"
    r"as an (?:ai|artificial intelligence)(?: language model)?,?\s+(?:i cannot|i can't|i am unable|i'm unable|i do not have)|"
    r"i cannot fulfill this request|"
    r"i(?:'m| am) sorry,?\s+but i (?:cannot|can't) (?:assist|help|fulfill|provide|comply|generate)|"
    r"i apologize,?\s+but i (?:cannot|can't) (?:assist|help|fulfill|provide|comply)"
    r")"
)
_WEB_SPAM = re.compile(
    r"(?i)(?:<script\b|<iframe\b|all rights reserved\s*\.\s*(?:privacy|cookie)|"
    r"accept all cookies|we use cookies to improve your experience)"
)
# Only reject heavy multi-line source-code dumps (D249: coding as dW), NOT formulas/LaTeX/inline technical prose!
_CODE_LINE_RE = re.compile(
    r"(?m)^\s*(?:def [a-zA-Z_]\w*\(|class [A-Z]\w*[\(:]|import [a-zA-Z_]|from [a-zA-Z_]\w* import |"
    r"#include\s*<|public static void |function\s+[a-zA-Z_]\w*\(|const\s+\w+\s*=\s*(?:async\s*)?\(|"
    r"package\s+[a-z_]\w*;|func\s+[A-Za-z_]\w*\()"
)
# Exclude ONLY pure programming-debugging / sysadmin / CMS StackExchange sites — KEEP STEM/stats/cs/ai/math/physics/quant!
_SE_PURE_CODE_SITES = frozenset({
    "stackoverflow", "codereview", "serverfault", "superuser", "askubuntu",
    "unix", "dba", "softwareengineering", "salesforce", "wordpress",
    "drupal", "magento", "sharepoint", "webmasters", "webapplications",
    "devops", "sqa", "civicrm", "craftcms", "expressionengine", "joomla",
    "sitecore", "tridion", "elementaryos", "softwarerecs", "meta", "stackapps", "area51",
})
_COT_PROMPT_STRIP = [
    re.compile(r"(?i)^(?:give a stream of consciousness and then the final answer\.?|let'?s think (?:now!|step by step\.?)|explain your reasoning first\.?|think step[- ]by[- ]step\.?)\s*"),
    re.compile(r"(?i)\s*(?:given the above question,?\s*)?(?:please\s+)?(?:your\s+)?(?:answer with reasoning first!?|give (?:a )?(?:stream of consciousness|chain of thought|explanation|rationale)[^.\n]*[.!:?]?|let'?s think[^.\n]*[.!:?]?|step[- ]by[- ]step reasoning:?|chain of thought(?: and solution)?[^:\n]*:?|chain[- ]of[- ]thought:?|answer should be[^.\n]*\.?)\s*$"),
]
_COMMON_EN = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "for", "on",
    "with", "that", "this", "it", "be", "and", "or", "not", "by", "from", "as",
    "at", "you", "i", "we", "he", "she", "they", "have", "has", "had", "can",
    "will", "would", "what", "which", "who", "how", "when", "where", "why", "if",
})


def norm_words(s: str):
    return _WORD_RE.findall(s.lower())


def _non_latin_script_frac(s: str) -> float:
    sample = s[:1200]
    if not sample:
        return 0.0
    bad = 0
    for ch in sample:
        cp = ord(ch)
        if (0x0400 <= cp <= 0x052F or   # Cyrillic
            0x0600 <= cp <= 0x06FF or   # Arabic
            0x0900 <= cp <= 0x097F or   # Devanagari
            0x3040 <= cp <= 0x30FF or   # Kana
            0x4E00 <= cp <= 0x9FFF or   # CJK
            0xAC00 <= cp <= 0xD7AF):    # Hangul
            bad += 1
    return bad / len(sample)


def looks_english(s: str) -> bool:
    if not s:
        return False
    if _non_latin_script_frac(s) > 0.20:
        return False
    ws = set(norm_words(s[:1000]))
    if len(ws) < 3:
        return len(s.strip()) <= 40 and bool(ws)
    need = 1 if len(ws) < 10 else 2
    return len(ws & _COMMON_EN) >= need


def is_heavy_code_dump(s: str) -> bool:
    if len(_CODE_LINE_RE.findall(s)) >= 3:
        return True
    if s.count("```") >= 2 and len(_CODE_LINE_RE.findall(s)) >= 1:
        return True
    return False


def clean_utf8(s: str, strip_html: bool = False) -> str | None:
    """Clean raw UTF-8 text WITHOUT ASCII normalization or non-ASCII rejection."""
    if not isinstance(s, str):
        return None
    if strip_html:
        s = re.sub(r"(?i)<br\s*/?>", "\n", s)
        s = re.sub(r"(?i)</p\s*>", "\n\n", s)
        s = _HTML_TAG_RE.sub(" ", html.unescape(s))
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CTRL_RE.sub("", s)
    s = _SENTINEL_RE.sub(" ", s)
    lines = [_MULTI_SP_RE.sub(" ", ln).strip() for ln in s.split("\n")]
    s = _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip()
    return s if s else None


def trim_prose_utf8(raw: str, min_chars: int = 250, max_chars: int = 24000,
                    reject_code: bool = True, reject_rpkg: bool = False) -> str | None:
    """Clean prose in raw UTF-8; trim cleanly on paragraph boundary only above max_chars."""
    s = clean_utf8(raw)
    if not s or len(s) < min_chars:
        return None
    if reject_rpkg and (s.startswith("Package '") or s.startswith('Package "') or ("CRAN" in s[:250] and "Depends " in s[:500])):
        return None
    if len(s) > max_chars:
        paras = [p.strip() for p in s.split("\n\n") if p.strip()]
        out_p, acc = [], 0
        for p in paras:
            add = len(p) + (2 if out_p else 0)
            if acc + add > max_chars:
                if not out_p:
                    cut = p[:max_chars]
                    dot = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
                    out_p.append(cut[:dot + 1] if dot >= min_chars else cut.rstrip())
                break
            out_p.append(p)
            acc += add
        s = "\n\n".join(out_p).strip()
    if len(s) < min_chars:
        return None
    if not looks_english(s):
        return None
    if _WEB_SPAM.search(s) or _HARD_REFUSAL.search(s):
        return None
    if reject_code and is_heavy_code_dump(s):
        return None
    # Drop pure URL/link-farm walls
    if s.count("http://") + s.count("https://") > max(10, len(s) // 400):
        return None
    return s


def format_dialogue(turns):
    parts = []
    for i, (u, a) in enumerate(turns):
        if i == 0:
            parts.append(f"{u}\n<|reply|>\n{a}")
        else:
            parts.append(f"<|user|>\n{u}\n<|reply|>\n{a}")
    return "\n".join(parts)


def clean_chat_turns(pairs, max_turns=8, max_u_chars=6000, max_a_chars=8000,
                     max_total_chars=16000, strip_html=False, reject_code=True):
    """Clean chat/QA turns in raw UTF-8 with raised caps and zero legacy in-list/markdown bans."""
    out = []
    tot = 0
    for u_raw, a_raw in pairs[:max_turns]:
        u = clean_utf8(u_raw, strip_html=strip_html)
        a = clean_utf8(a_raw, strip_html=strip_html)
        if not u or not a:
            break
        if len(u) > max_u_chars or len(a) > max_a_chars:
            break
        if _HARD_REFUSAL.search(a):
            return None
        if reject_code and (is_heavy_code_dump(u) or is_heavy_code_dump(a)):
            return None
        if tot + len(u) + len(a) > max_total_chars:
            break
        out.append((u, a))
        tot += len(u) + len(a)
    if not out:
        return None
    doc = format_dialogue(out)
    if len(doc) < 20 or not looks_english(doc):
        return None
    return doc


def strip_cot_prompt_meta(q: str) -> str:
    for pat in _COT_PROMPT_STRIP:
        q = pat.sub("", q).strip()
    return q


def format_cot_utf8(q_raw, th_raw, ans_raw, max_q_toks=1500, min_th_toks=6,
                    max_th_toks=512, max_ans_toks=1000, max_total_toks=3072,
                    reject_code=True):
    """Format single-turn `<|think|>` record in raw UTF-8 with D290 raised 512-tok think cap."""
    q = clean_utf8(q_raw)
    th = clean_utf8(th_raw)
    ans = clean_utf8(ans_raw)
    if not q or not th or not ans:
        return None
    if _HARD_REFUSAL.search(th) or _HARD_REFUSAL.search(ans):
        return None
    if reject_code and (is_heavy_code_dump(q) or is_heavy_code_dump(th) or is_heavy_code_dump(ans)):
        return None
    if not looks_english(q + " " + th):
        return None
    # Quick char pre-filter before exact tokenization
    if len(q) > max_q_toks * 6 or len(th) > max_th_toks * 6 or len(ans) > max_ans_toks * 6:
        return None
    qt = len(TOK.enc(q))
    tt = len(TOK.enc(th))
    at = len(TOK.enc(ans))
    if not (4 <= qt <= max_q_toks) or not (min_th_toks <= tt <= max_th_toks) or not (1 <= at <= max_ans_toks):
        return None
    if qt + tt + at + 16 > max_total_toks:
        return None
    return f"{q}\n<|reply|>\n<|think|>\n{th}\n<|/think|>\n{ans}"


def mc_prompt(q_raw, opts_raw, rng, passage_raw=None):
    """Format MC prompt in raw UTF-8; rejects duplicate options & handles ';' inside options."""
    q = clean_utf8(q_raw)
    opts = [clean_utf8(o) for o in opts_raw]
    if not q or len(opts) < 2 or any(not o for o in opts):
        return None
    normed = [" ".join(o.lower().split()) for o in opts]
    if len(set(normed)) != len(normed):
        return None
    if len(opts) == 4 and rng.random() < 0.35 and all(("," not in o and ";" not in o and len(o) <= 90) for o in opts):
        qline = f"{q} which one: {opts[0]}, {opts[1]}, {opts[2]} or {opts[3]}?"
    elif any(";" in o for o in opts):
        safe = [o.replace(" | ", " / ") for o in opts]
        qline = f"{q} Options: " + " | ".join(safe)
    else:
        qline = f"{q} Options: " + "; ".join(opts)
    if passage_raw is not None:
        p = clean_utf8(passage_raw)
        if not p:
            return None
        return f"{p}\n{qline}"
    return qline


# ---------------------------------------------------------------------------
# Fast Low-RAM 64-bit Rolling-Hash Decontamination Index (thread-safe read-only!)
# ---------------------------------------------------------------------------
_BASE_U64 = np.uint64(1315423911)
_WORD_H_CACHE: dict[str, int] = {}


def _words_to_u64(ws):
    c = _WORD_H_CACHE
    out = [0] * len(ws)
    for i, w in enumerate(ws):
        hv = c.get(w)
        if hv is None:
            b = w.encode("ascii", "ignore")
            hv = (zlib.crc32(b) << 32) | zlib.adler32(b) | 1
            if len(c) < 300_000:
                c[w] = hv
        out[i] = hv
    return np.fromiter(out, dtype=np.uint64, count=len(out))


def _ngram_hashes(ws, n: int):
    nw = len(ws)
    if nw < n:
        return np.empty(0, dtype=np.uint64)
    a = _words_to_u64(ws)
    with np.errstate(over="ignore"):
        h = a[:nw - n + 1].copy()
        for k in range(1, n):
            h = h * _BASE_U64 + a[k:nw - n + 1 + k]
    return h


def _any_in_sorted(needles: np.ndarray, haystack: np.ndarray) -> bool:
    if len(needles) == 0 or len(haystack) == 0:
        return False
    idx = np.searchsorted(haystack, needles)
    ok = idx < len(haystack)
    return bool(np.any(haystack[idx[ok]] == needles[ok]))


def build_or_load_bench8() -> np.ndarray:
    cache_p = CACHE_DIR / "bench_8.npy"
    if cache_p.exists():
        arr = np.load(cache_p)
        print(f"[D105] Loaded cached bench_8 ({len(arr):,} 8-grams, {arr.nbytes/1e6:.1f} MB)", flush=True)
        return arr
    t0 = time.time()
    chunks = []

    def add_text(txt: str):
        ws = norm_words(txt)
        if len(ws) >= 8:
            chunks.append(_ngram_hashes(ws, 8))

    bench_files = list((ROOT / "data" / "bench").rglob("*")) + [
        ROOT / "data" / "puzzles" / "raw" / "folio_v2_validation.jsonl",
        ROOT / "data" / "puzzles" / "raw" / "rs_dev.jsonl",
    ]
    n_files = 0
    for fp in sorted(bench_files):
        if not fp.is_file() or fp.suffix in (".npy", ".pt", ".gz"):
            continue
        n_files += 1
        if fp.suffix == ".zip":
            if "mctest" not in str(fp).lower():
                continue  # other benchmark zips (proofwriter 205MB, boxes 27MB) are already extracted alongside
            try:
                with zipfile.ZipFile(fp) as zf:
                    for nm in zf.namelist():
                        if nm.endswith((".tsv", ".txt", ".json", ".jsonl")):
                            add_text(zf.read(nm).decode("utf-8", errors="ignore").replace("\\newline", " ").replace("\\tab", " "))
            except Exception:
                pass
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if fp.suffix == ".jsonl":
            for ln in txt.splitlines():
                if not ln.strip():
                    continue
                try:
                    obj = json.loads(ln)
                    add_text(" ".join(str(v) for v in obj.values()))
                except Exception:
                    add_text(ln)
        else:
            add_text(txt)
        if len(chunks) > 4000:
            chunks = [np.unique(np.concatenate(chunks))]

    arr = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.uint64)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_p, arr)
    print(f"[D105] Built bench_8 from {n_files} files: {len(arr):,} 8-grams ({arr.nbytes/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return arr


def build_held13_from_dir(held_dir: Path) -> tuple[np.ndarray, set, set]:
    t0 = time.time()
    chunks = []
    exact = set()
    prompts = set()
    files = sorted(held_dir.glob("*.txt"))
    for fp in files:
        raw = fp.read_text(encoding="utf-8", errors="replace")
        for seg in raw.split("<|endoftext|>"):
            seg = seg.strip()
            if not seg:
                continue
            exact.add(hashlib.blake2b(seg.encode("utf-8"), digest_size=8).digest())
            ws = norm_words(seg)
            if len(ws) >= 13:
                chunks.append(_ngram_hashes(ws, 13))
            p0 = seg.partition("<|reply|>")[0] if "<|reply|>" in seg else seg[:400]
            pws = norm_words(p0)
            if len(pws) >= 6:
                prompts.add(hashlib.blake2b(" ".join(pws[:40]).encode("ascii", "ignore"), digest_size=8).digest())
        if len(chunks) > 4000:
            chunks = [np.unique(np.concatenate(chunks))]
    arr = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.uint64)
    print(f"[HELD] Indexed {len(files)} held files -> {len(arr):,} 13-grams ({arr.nbytes/1e6:.1f} MB), {len(exact):,} exact, {len(prompts):,} prompts in {time.time()-t0:.1f}s", flush=True)
    return arr, exact, prompts


def doc_dedup_keys(doc: str, how: str = "page"):
    ws = norm_words(doc)
    full = hashlib.blake2b(" ".join(ws).encode("ascii", "ignore"), digest_size=8).digest()
    if how == "qa" or len(ws) < 24:
        return (full,)
    k1 = hashlib.blake2b(" ".join(ws[:24]).encode("ascii", "ignore"), digest_size=8).digest()
    k2 = hashlib.blake2b(" ".join(ws[-24:]).encode("ascii", "ignore"), digest_size=8).digest()
    return (full, k1, k2)


def prompt_key(doc: str):
    p0 = doc.partition("<|reply|>")[0] if "<|reply|>" in doc else doc[:400]
    ws = norm_words(p0)
    if len(ws) < 6:
        return None
    return hashlib.blake2b(" ".join(ws[:40]).encode("ascii", "ignore"), digest_size=8).digest()


def build_idx(path: Path) -> int:
    idx_p = Path(str(path) + ".idx.npy")
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        cuts, at = [0], m.find(END)
        while at >= 0:
            nxt = at + len(END)
            if nxt < len(m) and m[nxt:nxt + 1] == b"\n":
                nxt += 1
            cuts.append(nxt)
            at = m.find(END, nxt)
        arr = np.array(cuts if cuts[-1] == len(m) else cuts + [len(m)], dtype=np.int64)
    np.save(idx_p, arr)
    return len(arr) - 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def measure_tok_stats(path: Path, n_docs: int, sample_n: int = 800):
    c = Corpus(str(path), raw_utf8=True)
    rng = random.Random(f"mix17-stats-{path.name}")
    idxs = rng.sample(range(n_docs), min(n_docs, sample_n))
    full_l, c4k_l, ans_l, th_l = [], [], [], []
    non_ascii_docs = 0
    for i in idxs:
        d = c[i]
        if not d.isascii():
            non_ascii_docs += 1
        tl = len(TOK.enc(d)) + 6
        full_l.append(tl)
        c4k_l.append(min(tl, 4096))
        if "<|reply|>" in d:
            a_sum = 0
            for part in d.split("<|user|>"):
                if "<|reply|>" in part:
                    a = part.partition("<|reply|>")[2]
                    if "<|think|>" in a and "<|/think|>" in a:
                        _, _, r1 = a.partition("<|think|>")
                        th, _, an = r1.partition("<|/think|>")
                        th_l.append(len(TOK.enc(th.strip())))
                        a_sum += len(TOK.enc(th.strip())) + len(TOK.enc(an.strip()))
                    else:
                        a_sum += len(TOK.enc(a.strip()))
            ans_l.append(max(1, a_sum))
        else:
            ans_l.append(max(1, min(tl, 4096) - 6))
    mean_full = float(np.mean(full_l)) if full_l else 1.0
    mean_4k = float(np.mean(c4k_l)) if c4k_l else 1.0
    mean_ans = float(np.mean(ans_l)) if ans_l else 1.0
    th_med = int(np.median(th_l)) if th_l else 0
    return {
        "tok_per_text": round(mean_4k, 1),
        "tok_per_text_full": round(mean_full, 1),
        "ans_tok_per_text": round(mean_ans, 1),
        "think_tok_med": th_med,
        "tokens_M": round(mean_full * n_docs / 1e6, 2),
        "utf8_non_ascii_pct": round(100.0 * non_ascii_docs / max(1, len(idxs)), 1),
    }


# ---------------------------------------------------------------------------
# Streaming HTTP Range Parquet / .jsonl.zst / File Download Helpers
# ---------------------------------------------------------------------------
class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.pos = 0
        sess = get_session()
        for attempt in range(5):
            try:
                h = sess.head(url, allow_redirects=True, timeout=25)
                h.raise_for_status()
                self.url = h.url
                self.size = int(h.headers["Content-Length"])
                return
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        elif whence == 2:
            self.pos = self.size + off
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        sess = get_session()
        for attempt in range(5):
            try:
                r = sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60)
                if r.status_code in (200, 206):
                    data = r.content
                    self.pos += len(data)
                    return data
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                r.raise_for_status()
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Range read failed: {self.url}")

    def readinto(self, b) -> int:
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def hf_parquet_urls(repo: str, cfg: str, split: str) -> list[str]:
    sess = get_session()
    for attempt in range(5):
        try:
            r = sess.get(f"https://huggingface.co/api/datasets/{repo}/parquet", timeout=25)
            if r.status_code == 200:
                return r.json()[cfg][split]
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"parquet list failed: {repo} {cfg} {split}")


def hf_list_ext(repo: str, sub: str, ext: str) -> list[str]:
    sess = get_session()
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main" + (f"/{sub}" if sub else "")
    for attempt in range(5):
        try:
            r = sess.get(url, timeout=25)
            if r.status_code == 200:
                return sorted(x["path"] for x in r.json() if x["type"] == "file" and x["path"].endswith(ext))
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def iter_parquet_range(url: str, columns: list[str], rg_indices=None, shuffle_rgs: int | None = None):
    rf = HTTPRangeFile(url)
    pf = pq.ParquetFile(rf)
    n_rg = pf.metadata.num_row_groups
    avail = set(pf.schema_arrow.names)
    cols = [c for c in columns if c in avail]
    rgs = list(range(n_rg)) if rg_indices is None else [i for i in rg_indices if 0 <= i < n_rg]
    if shuffle_rgs is not None:
        random.Random(shuffle_rgs).shuffle(rgs)
    for rgi in rgs:
        tbl = pf.read_row_group(rgi, columns=cols)
        data = [tbl.column(c).to_pylist() for c in cols]
        for row in zip(*data):
            yield dict(zip(cols, row))


def iter_local_parquet(fp: Path, columns: list[str]):
    pf = pq.ParquetFile(fp)
    avail = set(pf.schema_arrow.names)
    cols = [c for c in columns if c in avail]
    for batch in pf.iter_batches(batch_size=4096, columns=cols):
        data = [batch.column(i).to_pylist() for i in range(len(cols))]
        for row in zip(*data):
            yield dict(zip(cols, row))


def download_temp(url: str, name: str, reuse_cache: bool = False) -> Path:
    if reuse_cache and (COT_CACHE_DIR / name).exists():
        return COT_CACHE_DIR / name
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = CACHE_DIR / name
    if dst.exists() and dst.stat().st_size > 256:
        return dst
    tmp = dst.with_suffix(dst.suffix + f".{threading.get_ident()}.tmp")
    sess = get_session()
    for attempt in range(5):
        try:
            with sess.get(url, stream=True, timeout=90) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for ch in r.iter_content(chunk_size=1 << 20):
                        if ch:
                            f.write(ch)
            tmp.replace(dst)
            return dst
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))
    return dst


def iter_jsonl_zst_texts(repo: str, rel_path: str, max_dl_mb: float = 50.0):
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rel_path}"
    sess = get_session()
    for attempt in range(4):
        try:
            r = sess.get(url, stream=True, timeout=60)
            r.raise_for_status()
            proc = subprocess.Popen(
                ["zstd", "-dc", "--no-check"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=1 << 18,
            )
            stop = threading.Event()
            limit = int(max_dl_mb * 1024 * 1024)

            def _feed():
                got = 0
                try:
                    for ch in r.iter_content(chunk_size=131072):
                        if stop.is_set() or not ch:
                            break
                        got += len(ch)
                        try:
                            proc.stdin.write(ch)
                        except BrokenPipeError:
                            break
                        if got >= limit:
                            break
                finally:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                    r.close()

            th = threading.Thread(target=_feed, daemon=True)
            th.start()
            try:
                for raw_ln in proc.stdout:
                    if not raw_ln.endswith(b"\n"):
                        continue
                    try:
                        obj = json.loads(raw_ln.decode("utf-8", errors="ignore"))
                    except Exception:
                        continue
                    t = obj.get("text")
                    if isinstance(t, str):
                        yield t
            finally:
                stop.set()
                try:
                    proc.stdout.close()
                except Exception:
                    pass
                proc.terminate()
                proc.wait(timeout=5)
                th.join(timeout=2)
            return
        except Exception as e:
            if attempt == 3:
                print(f"  [warn] skip {rel_path}: {e}", flush=True)
                return
            time.sleep(2.0 * (attempt + 1))


# ---------------------------------------------------------------------------
# All 63 Source Generators (Raw UTF-8, Unpruned, Raised Length & Think Caps)
# Each returns an iterator of formatted raw-UTF-8 strings for (held_mode: bool).
# ---------------------------------------------------------------------------

DOLMA_REPO = "allenai/dolma3_dolmino_mix-100B-1025"
CC_TOPICS = [
    "science_math_and_technology", "history_and_geography", "literature",
    "education_and_jobs", "health", "finance_and_business", "crime_and_law",
    "art_and_design", "politics", "electronics_and_hardware",
    "food_and_dining", "home_and_hobbies", "industrial",
    "transportation", "travel_and_tourism",
]
PDF_TOPICS = [
    "science_math_and_technology", "history_and_geography", "literature",
    "education_and_jobs", "health", "finance_and_business", "crime_and_law",
    "art_and_design", "electronics_and_hardware", "industrial", "transportation",
]


def gen_climbmix(held: bool):
    shards = ["shard_00999.parquet"] if held else [f"shard_{i:05d}.parquet" for i in range(10)]
    for sh in shards:
        url = f"https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main/{sh}"
        rgs = range(0, 6) if held else None
        for row in iter_parquet_range(url, ["text"], rg_indices=rgs):
            doc = trim_prose_utf8(row["text"], min_chars=250, max_chars=24000, reject_code=True)
            if doc:
                yield doc


def gen_fineweb_edu(held: bool):
    urls = hf_parquet_urls("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train")
    sel = [urls[-1]] if held else urls[:6]
    for si, url in enumerate(sel):
        rgs = range(0, 4) if held else None
        for row in iter_parquet_range(url, ["text"], rg_indices=rgs, shuffle_rgs=None if held else 1700 + si):
            doc = trim_prose_utf8(row["text"], min_chars=250, max_chars=24000, reject_code=True)
            if doc:
                yield doc


def gen_fineweb_gen(held: bool):
    fs = hf_list_ext("HuggingFaceFW/fineweb", "sample/10BT", ".parquet")
    sel = [fs[-1]] if held else fs[:4]
    for si, f in enumerate(sel):
        url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/{f}"
        rgs = range(0, 4) if held else range(0, 500, 2)
        for row in iter_parquet_range(url, ["text"], rg_indices=rgs):
            doc = trim_prose_utf8(row["text"], min_chars=250, max_chars=24000, reject_code=True)
            if doc:
                yield doc


def gen_wikipedia_en(held: bool):
    urls = hf_parquet_urls("wikimedia/wikipedia", "20231101.en", "train")
    sel = [urls[-1]] if held else urls[:8]
    for si, url in enumerate(sel):
        rgs = range(0, 4) if held else None
        for row in iter_parquet_range(url, ["title", "text"], rg_indices=rgs, shuffle_rgs=None if held else 1710 + si):
            body = re.split(r"\n(?:See also|References|External links|Further reading|Notes)\n", row["text"] or "")[0]
            full = f"{row['title']}\n\n{body}".strip()
            doc = trim_prose_utf8(full, min_chars=250, max_chars=24000, reject_code=False)
            if doc:
                yield doc


def gen_cosmopedia_stem(held: bool):
    cfgs = ("stanford", "openstax", "auto_math_text", "khanacademy", "wikihow")
    for ci, cfg in enumerate(cfgs):
        urls = hf_parquet_urls("HuggingFaceTB/cosmopedia", cfg, "train")
        sel = [urls[-1]] if held else urls[:3]
        got_b = 0
        cap_b = 350_000 if held else 34_000_000
        for si, url in enumerate(sel):
            rgs = range(0, 3) if held else None
            for row in iter_parquet_range(url, ["text"], rg_indices=rgs, shuffle_rgs=None if held else 1720 + ci * 10 + si):
                raw = re.sub(r"^\s*(?:Title|Lesson Objective|Introduction):\s*", "", row["text"] or "", flags=re.I)
                doc = trim_prose_utf8(raw, min_chars=250, max_chars=24000, reject_code=True)
                if doc:
                    yield doc
                    got_b += len(doc.encode("utf-8"))
                    if got_b >= cap_b:
                        break
            if got_b >= cap_b:
                break


def gen_finepdfs_edu(held: bool):
    fs = hf_list_ext("HuggingFaceFW/finepdfs-edu", "data/eng_Latn/train", ".parquet")
    sel = [fs[-1]] if held else fs[:4]
    for f in sel:
        url = f"https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/{f}"
        rgs = range(0, 4) if held else range(0, 300, 2)
        for row in iter_parquet_range(url, ["text"], rg_indices=rgs):
            doc = trim_prose_utf8(row["text"], min_chars=400, max_chars=24000, reject_code=True)
            if doc:
                yield doc


def gen_finepdfs_long(held: bool):
    fs = hf_list_ext("HuggingFaceFW/finepdfs", "data/eng_Latn/train", ".parquet")
    sel = [fs[-1]] if held else fs[1:6]
    for f in sel:
        url = f"https://huggingface.co/datasets/HuggingFaceFW/finepdfs/resolve/main/{f}"
        rgs = range(0, 6) if held else range(0, 400, 3)
        for row in iter_parquet_range(url, ["text", "full_doc_lid_score"], rg_indices=rgs):
            if (row.get("full_doc_lid_score") or 1.0) < 0.85 or len(row["text"] or "") < 5000:
                continue
            doc = trim_prose_utf8(row["text"], min_chars=5000, max_chars=24000, reject_code=True)
            if doc:
                yield doc


def gen_dolmino_cc(held: bool):
    cc_files = {tp: hf_list_ext(DOLMA_REPO, f"data/common_crawl-high-quality_20_{tp}", ".jsonl.zst") for tp in CC_TOPICS}
    if held:
        for tp in CC_TOPICS:
            fs = cc_files.get(tp, [])
            if not fs:
                continue
            got = 0
            for t in iter_jsonl_zst_texts(DOLMA_REPO, fs[-1], max_dl_mb=3.0):
                doc = trim_prose_utf8(t, min_chars=250, max_chars=24000, reject_code=True)
                if doc:
                    yield doc
                    got += 1
                    if got >= 12:
                        break
        return
    for si in range(10):
        for tp in CC_TOPICS:
            fs = cc_files.get(tp, [])
            if si >= max(0, len(fs) - 1):
                continue
            got_b = 0
            for t in iter_jsonl_zst_texts(DOLMA_REPO, fs[si], max_dl_mb=8.0):
                doc = trim_prose_utf8(t, min_chars=250, max_chars=24000, reject_code=True)
                if doc:
                    yield doc
                    got_b += len(doc.encode("utf-8"))
                    if got_b >= 2_500_000:
                        break


def gen_dolmino_pdf(held: bool):
    pdf_files = {tp: hf_list_ext(DOLMA_REPO, f"data/olmocr_science_pdfs-high_quality-{tp}-2e13", ".jsonl.zst") for tp in PDF_TOPICS}
    if held:
        for tp in PDF_TOPICS:
            fs = pdf_files.get(tp, [])
            if not fs:
                continue
            got = 0
            for t in iter_jsonl_zst_texts(DOLMA_REPO, fs[-1], max_dl_mb=4.0):
                doc = trim_prose_utf8(t, min_chars=400, max_chars=24000, reject_code=True, reject_rpkg=True)
                if doc:
                    yield doc
                    got += 1
                    if got >= 14:
                        break
        return
    for si in range(10):
        for tp in PDF_TOPICS:
            fs = pdf_files.get(tp, [])
            if si >= max(0, len(fs) - 1):
                continue
            got_b = 0
            for t in iter_jsonl_zst_texts(DOLMA_REPO, fs[si], max_dl_mb=12.0):
                doc = trim_prose_utf8(t, min_chars=400, max_chars=24000, reject_code=True, reject_rpkg=True)
                if doc:
                    yield doc
                    got_b += len(doc.encode("utf-8"))
                    if got_b >= 2_500_000:
                        break


def gen_finemath4(held: bool):
    fs = hf_list_ext("HuggingFaceTB/finemath", "finemath-4plus", ".parquet")
    sel = [fs[-1]] if held else fs[:4]
    for f in sel:
        url = f"https://huggingface.co/datasets/HuggingFaceTB/finemath/resolve/main/{f}"
        rgs = range(0, 4) if held else None
        for row in iter_parquet_range(url, ["text"], rg_indices=rgs):
            doc = trim_prose_utf8(row["text"], min_chars=250, max_chars=24000, reject_code=True)
            if doc:
                yield doc


def gen_cranemath(held: bool):
    fs = hf_list_ext(DOLMA_REPO, "data/cranemath", ".jsonl.zst")
    if not fs:
        return
    sel = [fs[-1]] if held else fs[:-1][:16]
    for f in sel:
        for t in iter_jsonl_zst_texts(DOLMA_REPO, f, max_dl_mb=5.0 if held else 16.0):
            doc = trim_prose_utf8(t, min_chars=200, max_chars=24000, reject_code=True)
            if doc:
                yield doc


# --- Group B: Restored Dropped Sources (fresh unpruned UTF-8!) ---

def gen_simple_wiki(held: bool):
    urls = hf_parquet_urls("wikimedia/wikipedia", "20231101.simple", "train")
    pf = pq.ParquetFile(HTTPRangeFile(urls[0]))
    n_rg = pf.metadata.num_row_groups
    rgs = [n_rg - 1] if held else list(range(0, max(1, n_rg - 1)))
    if not held:
        random.Random(1730).shuffle(rgs)
    for row in iter_parquet_range(urls[0], ["title", "text"], rg_indices=rgs):
        body = re.split(r"\n(?:Related pages|References|Other websites|Notes)\n", row["text"] or "")[0]
        full = f"{row['title']}\n\n{body}".strip()
        doc = trim_prose_utf8(full, min_chars=180, max_chars=24000, reject_code=False)
        if doc:
            yield doc


def gen_simplestories(held: bool):
    urls = hf_parquet_urls("SimpleStories/SimpleStories", "default", "test" if held else "train")
    sel = urls[:1] if held else urls[:3]
    for si, url in enumerate(sel):
        for row in iter_parquet_range(url, ["story"], shuffle_rgs=None if held else 1731 + si):
            doc = trim_prose_utf8(row["story"], min_chars=180, max_chars=16000, reject_code=False)
            if doc:
                yield doc


def gen_fairytaleqa(held: bool):
    # Train CSV vs test CSV (WorkInTheDark/FairytaleQA has train.csv and test.csv on HF)
    fname = "test.csv" if held else "train.csv"
    url = f"https://huggingface.co/datasets/WorkInTheDark/FairytaleQA/resolve/main/{fname}"
    fp = download_temp(url, f"fairytaleqa_{fname}")
    by_sec = defaultdict(list)
    with fp.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sec = clean_utf8(row.get("story_section", ""))
            q = clean_utf8(row.get("question", ""))
            a = clean_utf8(row.get("answer1") or row.get("answer2") or "")
            if sec and q and a:
                by_sec[sec].append((q, a))
    items = list(by_sec.items())
    random.Random(1732 if not held else 7).shuffle(items)
    for sec, qas in items:
        for i in range(0, len(qas), 4):
            sub = qas[i:i + 4]
            pairs = [(f"{sec}\n{sub[0][0]}", sub[0][1])] + sub[1:]
            doc = clean_chat_turns(pairs, max_turns=6, max_total_chars=12000, reject_code=False)
            if doc:
                yield doc


def gen_soda(held: bool):
    urls = hf_parquet_urls("allenai/soda", "default", "validation" if held else "train")
    for row in iter_parquet_range(urls[0], ["dialogue"], shuffle_rgs=None if held else 1733):
        dlg = row.get("dialogue")
        if not dlg or len(dlg) < 2:
            continue
        pairs = []
        for i in range(0, len(dlg) - 1, 2):
            pairs.append((dlg[i], dlg[i + 1]))
        doc = clean_chat_turns(pairs, max_turns=8, max_total_chars=12000, reject_code=False)
        if doc:
            yield doc


def gen_smolchat(held: bool):
    urls = hf_parquet_urls("HuggingFaceTB/smol-smoltalk", "default", "test" if held else "train")
    for si, url in enumerate(urls):
        for row in iter_parquet_range(url, ["messages", "source"], shuffle_rgs=None if held else 1734 + si):
            src = (row.get("source") or "").lower()
            if "code" in src or "python" in src:
                continue
            msgs = row.get("messages") or []
            pairs, u = [], None
            for m in msgs:
                r, c = m.get("role"), m.get("content", "")
                if r == "user":
                    u = c
                elif r == "assistant" and u is not None:
                    pairs.append((u, c))
                    u = None
            doc = clean_chat_turns(pairs, max_turns=8, max_total_chars=14000, reject_code=True)
            if doc:
                yield doc


def gen_smoltalk2_chat(held: bool):
    splits = [
        ("smoltalk_smollm3_everyday_conversations_no_think", 20 if held else 10_000_000),
        ("smoltalk_smollm3_smol_rewrite_no_think", 20 if held else 10_000_000),
        ("smoltalk_smollm3_smol_summarize_no_think", 20 if held else 10_000_000),
        ("tulu_3_sft_personas_instruction_following_no_think", 20 if held else 10_000_000),
        ("smoltalk_smollm3_smol_magpie_ultra_no_think", 30 if held else 18_000_000),
    ]
    for sp, cap in splits:
        urls = hf_parquet_urls("HuggingFaceTB/smoltalk2", "SFT", sp)
        sel = [urls[-1]] if held else urls[:2]
        got = 0
        for url in sel:
            pf = pq.ParquetFile(HTTPRangeFile(url))
            n_rg = pf.metadata.num_row_groups
            if len(urls) == 1 and n_rg == 1:
                rgs = [0]
            elif len(urls) == 1:
                rgs = [n_rg - 1] if held else list(range(0, n_rg - 1))
            else:
                rgs = range(0, 2) if held else range(0, max(1, n_rg - (1 if url == urls[-1] else 0)))
            for row in iter_parquet_range(url, ["messages"], rg_indices=rgs):
                msgs = row.get("messages") or []
                pairs, u = [], None
                for m in msgs:
                    r, c = m.get("role"), m.get("content", "")
                    if r == "user":
                        u = c
                    elif r == "assistant" and u is not None:
                        pairs.append((u, c))
                        u = None
                doc = clean_chat_turns(pairs, max_turns=8, max_total_chars=14000, reject_code=True)
                if doc:
                    yield doc
                    got += 1 if held else len(doc.encode("utf-8"))
                    if got >= cap:
                        break
            if got >= cap:
                break


def gen_personachat(held: bool):
    urls = hf_parquet_urls("google/Synthetic-Persona-Chat", "default", "validation" if held else "train")
    sp_re = re.compile(r"^\s*User\s+[12]\s*:\s*", re.I)
    for url in urls:
        for row in iter_parquet_range(url, ["Best Generated Conversation"]):
            conv = (row.get("Best Generated Conversation") or "").strip()
            if not conv:
                continue
            lines = [sp_re.sub("", ln.strip()).strip() for ln in conv.splitlines() if ln.strip()]
            lines = [ln for ln in lines if ln]
            pairs = [(lines[i], lines[i + 1]) for i in range(0, len(lines) - 1, 2)]
            doc = clean_chat_turns(pairs, max_turns=8, max_total_chars=12000, reject_code=False)
            if doc:
                yield doc


def gen_alpaca_cleaned(held: bool):
    urls = hf_parquet_urls("yahma/alpaca-cleaned", "default", "train")
    pf = pq.ParquetFile(HTTPRangeFile(urls[0]))
    n_rg = pf.metadata.num_row_groups
    rgs = [n_rg - 1] if held else list(range(0, max(1, n_rg - 1)))
    if not held:
        random.Random(1735).shuffle(rgs)
    for row in iter_parquet_range(urls[0], ["instruction", "input", "output"], rg_indices=rgs):
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        u = f"{inst}\n{inp}" if inp else inst
        doc = clean_chat_turns([(u, out)], max_turns=1, max_total_chars=12000, reject_code=True)
        if doc:
            yield doc


def gen_r1_distill_cot(held: bool):
    urls = hf_parquet_urls("ServiceNow-AI/R1-Distill-SFT", "v0", "train")
    sel = [urls[-1]] if held else urls[:-1]
    for si, url in enumerate(sel):
        rgs = range(0, 3) if held else None
        for row in iter_parquet_range(url, ["problem", "reannotated_assistant_content"], rg_indices=rgs, shuffle_rgs=None if held else 1736 + si):
            prob, resp = row.get("problem"), row.get("reannotated_assistant_content")
            if not prob or not resp:
                continue
            m = re.search(r"<think>(.*?)</think>(.*)", resp, re.S)
            if not m:
                continue
            doc = format_cot_utf8(prob, m.group(1), m.group(2), max_q_toks=1200, min_th_toks=12, max_th_toks=512, max_ans_toks=1000)
            if doc:
                yield doc


def gen_smoltalk2_think(held: bool):
    splits = [
        ("smoltalk_everyday_convs_reasoning_Qwen3_32B_think", 40 if held else 15_000_000),
        ("multi_turn_reasoning_if_think", 40 if held else 22_000_000),
        ("LongAlign_64k_Qwen3_32B_yarn_131k_think", 40 if held else 22_000_000),
    ]
    for sp, cap in splits:
        urls = hf_parquet_urls("HuggingFaceTB/smoltalk2", "SFT", sp)
        sel = [urls[-1]] if held else urls
        got = 0
        for url in sel:
            pf = pq.ParquetFile(HTTPRangeFile(url))
            n_rg = pf.metadata.num_row_groups
            if len(urls) == 1 and n_rg == 1:
                rgs = [0]
            elif len(urls) == 1:
                rgs = [n_rg - 1] if held else list(range(0, n_rg - 1))
            else:
                rgs = range(0, 2) if held else (range(0, max(1, n_rg - 2)) if url == urls[-1] else None)
            for row in iter_parquet_range(url, ["messages"], rg_indices=rgs):
                msgs = row.get("messages") or []
                turns = []
                i = 0
                while i + 1 < len(msgs) and len(turns) < 5:
                    m0, m1 = msgs[i], msgs[i + 1]
                    if m0.get("role") == "user" and m1.get("role") == "assistant":
                        raw_a = m1.get("content") or ""
                        mt = re.search(r"<think>(.*?)</think>(.*)", raw_a, re.S)
                        if not mt:
                            break
                        u = clean_utf8(m0.get("content", ""))
                        th = clean_utf8(mt.group(1))
                        a = clean_utf8(mt.group(2))
                        if not u or not th or not a or _HARD_REFUSAL.search(a) or is_heavy_code_dump(u) or is_heavy_code_dump(a):
                            break
                        if len(u) > 6000 or len(th) > 2600 or len(a) > 4500:
                            break
                        if len(TOK.enc(th)) > 512:
                            break
                        turns.append((u, f"<|think|>\n{th}\n<|/think|>\n{a}"))
                        i += 2
                        continue
                    break
                if turns:
                    doc = format_dialogue(turns)
                    if len(doc) <= 15000 and looks_english(doc):
                        yield doc
                        got += 1 if held else len(doc.encode("utf-8"))
                        if got >= cap:
                            break
            if got >= cap:
                break


# --- Group C: Scaled-Up Human Chat & Q&A ---

def gen_wildchat(held: bool):
    urls = hf_parquet_urls("allenai/WildChat-1M", "default", "train")
    sel = [urls[-1]] if held else [urls[i] for i in range(0, min(len(urls) - 1, 10))]
    for si, url in enumerate(sel):
        rgs = range(0, 3) if held else None
        for row in iter_parquet_range(url, ["language", "toxic", "redacted", "conversation"], rg_indices=rgs, shuffle_rgs=None if held else 1740 + si):
            if row.get("language") != "English" or row.get("toxic") or row.get("redacted") or not row.get("conversation"):
                continue
            conv = row["conversation"]
            pairs, i = [], 0
            while i + 1 < len(conv) and len(pairs) < 8:
                if conv[i].get("role") == "user" and conv[i + 1].get("role") == "assistant":
                    pairs.append((conv[i].get("content", ""), conv[i + 1].get("content", "")))
                    i += 2
                else:
                    break
            doc = clean_chat_turns(pairs, max_turns=8, max_total_chars=16000, reject_code=True)
            if doc:
                yield doc


def gen_arena_pref(held: bool):
    urls = hf_parquet_urls("lmarena-ai/arena-human-preference-55k", "default", "train")
    pf = pq.ParquetFile(HTTPRangeFile(urls[0]))
    n_rg = pf.metadata.num_row_groups
    rgs = [n_rg - 1] if held else list(range(0, max(1, n_rg - 1)))
    for row in iter_parquet_range(urls[0], ["prompt", "response_a", "response_b", "winner_model_a", "winner_model_b"], rg_indices=rgs):
        win_s = row["response_a"] if row["winner_model_a"] == 1 else (row["response_b"] if row["winner_model_b"] == 1 else None)
        if not win_s:
            continue
        try:
            ps, rs = json.loads(row["prompt"]), json.loads(win_s)
        except Exception:
            continue
        if not isinstance(ps, list) or not isinstance(rs, list) or len(ps) != len(rs):
            continue
        doc = clean_chat_turns(list(zip(ps, rs)), max_turns=8, max_total_chars=16000, reject_code=True)
        if doc:
            yield doc


def gen_helpsteer3(held: bool):
    urls = hf_parquet_urls("nvidia/HelpSteer3", "preference", "validation" if held else "train")
    for url in urls:
        for row in iter_parquet_range(url, ["domain", "context", "response1", "response2", "overall_preference"]):
            if row.get("domain") not in ("general", "stem") or not row.get("context") or not row.get("overall_preference"):
                continue
            win = row["response1"] if row["overall_preference"] < 0 else row["response2"]
            ctx = row["context"]
            pairs, i = [], 0
            ok = True
            while i + 1 < len(ctx) and len(pairs) < 7:
                if ctx[i].get("role") == "user" and ctx[i + 1].get("role") == "assistant":
                    pairs.append((ctx[i].get("content", ""), ctx[i + 1].get("content", "")))
                    i += 2
                else:
                    ok = False
                    break
            if not ok or i != len(ctx) - 1 or ctx[-1].get("role") != "user":
                continue
            pairs.append((ctx[-1].get("content", ""), win))
            doc = clean_chat_turns(pairs, max_turns=8, max_total_chars=16000, reject_code=True)
            if doc:
                yield doc


def gen_helpsteer2(held: bool):
    # Dropped legacy `verbosity <= 2` cap, markdown ban, and 90% in-list gate!
    urls = hf_parquet_urls("nvidia/HelpSteer2", "default", "validation" if held else "train")
    by_prompt = {}
    for url in urls:
        for row in iter_parquet_range(url, ["prompt", "response", "helpfulness", "correctness", "coherence"]):
            h, cor, coh = int(row.get("helpfulness") or 0), int(row.get("correctness") or 0), int(row.get("coherence") or 0)
            if h < 3 or cor < 3 or coh < 3:
                continue
            pr, resp = (row.get("prompt") or "").strip(), (row.get("response") or "").strip()
            sc = h + cor + coh
            if pr not in by_prompt or sc > by_prompt[pr][0]:
                by_prompt[pr] = (sc, resp)
    items = list(by_prompt.items())
    random.Random(1741 if not held else 7).shuffle(items)
    for pr, (_, resp) in items:
        doc = clean_chat_turns([(pr, resp)], max_turns=1, max_total_chars=14000, reject_code=True)
        if doc:
            yield doc


def _gen_oasst(repo: str, held: bool):
    urls = hf_parquet_urls(repo, "default", "validation" if held else "train")
    by_id, children, roots = {}, defaultdict(list), []
    for url in urls:
        for row in iter_parquet_range(url, ["message_id", "parent_id", "text", "role", "lang", "deleted", "rank", "synthetic", "review_result"]):
            if row.get("lang") != "en" or row.get("deleted") or row.get("synthetic") or row.get("review_result") is False:
                continue
            rk = 999 if row.get("rank") is None else row["rank"]
            rec = (row["message_id"], row["parent_id"], row["text"], row["role"], rk)
            by_id[rec[0]] = rec
            if rec[1] is None:
                if rec[3] == "prompter":
                    roots.append(rec[0])
            else:
                children[rec[1]].append(rec)
    for rid in roots:
        pairs, cur = [], by_id[rid]
        while cur and len(pairs) < 8:
            ak = sorted([k for k in children.get(cur[0], []) if k[3] == "assistant"], key=lambda x: x[4])
            if not ak:
                break
            pairs.append((cur[2], ak[0][2]))
            uk = sorted([k for k in children.get(ak[0][0], []) if k[3] == "prompter"], key=lambda x: x[4])
            cur = uk[0] if uk else None
        doc = clean_chat_turns(pairs, max_turns=8, max_total_chars=16000, reject_code=True)
        if doc:
            yield doc


def gen_oasst1(held: bool):
    yield from _gen_oasst("OpenAssistant/oasst1", held)


def gen_oasst2(held: bool):
    yield from _gen_oasst("OpenAssistant/oasst2", held)


def gen_ultrachat(held: bool):
    urls = hf_parquet_urls("HuggingFaceH4/ultrachat_200k", "default", "test_sft" if held else "train_sft")
    for si, url in enumerate(urls):
        rgs = range(0, 3) if held else None
        for row in iter_parquet_range(url, ["messages"], rg_indices=rgs, shuffle_rgs=None if held else 1742 + si):
            msgs = row.get("messages") or []
            pairs, u = [], None
            for m in msgs:
                r, c = m.get("role"), m.get("content", "")
                if r == "user":
                    u = c
                elif r == "assistant" and u is not None:
                    pairs.append((u, c))
                    u = None
            doc = clean_chat_turns(pairs, max_turns=8, max_total_chars=16000, reject_code=True)
            if doc:
                yield doc


def gen_stackexchange(held: bool):
    urls = hf_parquet_urls("HuggingFaceH4/stack-exchange-preferences", "default", "train")
    if held:
        sel = [urls[-1], urls[-17], urls[-33]]
    else:
        step = max(1, (len(urls) - 40) // 48)
        sel = [urls[i] for i in range(0, len(urls) - 40, step)][:48]
    for url in sel:
        for row in iter_parquet_range(url, ["question", "answers", "metadata"]):
            ans_list, meta = row.get("answers"), row.get("metadata")
            if not ans_list or not meta:
                continue
            url0 = str(meta[0] if isinstance(meta, list) and meta else "")
            m_site = re.search(r"https?://([^./]+)(?:\.([^./]+))?\.", url0)
            if not m_site:
                continue
            sub1, sub2 = (m_site.group(1) or "").lower(), (m_site.group(2) or "").lower()
            if sub1 in _SE_PURE_CODE_SITES or sub2 == "meta":
                continue
            best = max(ans_list, key=lambda x: (1 if x.get("selected") else 0, x.get("pm_score") or 0))
            if (best.get("pm_score") or 0) < 2:
                continue
            doc = clean_chat_turns([(row["question"], best.get("text", ""))], max_turns=1, max_total_chars=14000, strip_html=True, reject_code=True)
            if doc:
                yield doc


def gen_dolly(held: bool):
    url = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
    fp = download_temp(url, "dolly_15k.jsonl")
    rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    random.Random(1743).shuffle(rows)
    sub = rows[:200] if held else rows[200:]
    for r in sub:
        inst, ctx, resp = (r.get("instruction") or "").strip(), (r.get("context") or "").strip(), (r.get("response") or "").strip()
        u = f"{ctx}\n{inst}" if ctx else inst
        doc = clean_chat_turns([(u, resp)], max_turns=1, max_total_chars=14000, reject_code=True)
        if doc:
            yield doc


def gen_norobots(held: bool):
    urls = hf_parquet_urls("HuggingFaceH4/no_robots", "default", "test" if held else "train")
    for url in urls:
        for row in iter_parquet_range(url, ["messages", "category"]):
            if row.get("category") == "Coding":
                continue
            msgs = row.get("messages") or []
            pairs, u = [], None
            for m in msgs:
                r, c = m.get("role"), m.get("content", "")
                if r == "user":
                    u = c
                elif r == "assistant" and u is not None:
                    pairs.append((u, c))
                    u = None
            doc = clean_chat_turns(pairs, max_turns=8, max_total_chars=14000, reject_code=True)
            if doc:
                yield doc


def gen_openhermes(held: bool):
    urls = hf_parquet_urls("teknium/OpenHermes-2.5", "default", "train")
    pf = pq.ParquetFile(HTTPRangeFile(urls[0]))
    n_rg = pf.metadata.num_row_groups
    rgs = [n_rg - 1] if held else list(range(0, max(1, n_rg - 1)))
    if not held:
        random.Random(1744).shuffle(rgs)
    for row in iter_parquet_range(urls[0], ["conversations", "category"], rg_indices=rgs):
        cat = (row.get("category") or "").lower()
        if "coding" in cat or "code" in cat:
            continue
        convs = row.get("conversations") or []
        pairs, u = [], None
        for m in convs:
            frm, val = m.get("from"), m.get("value", "")
            if frm in ("human", "user"):
                u = val
            elif frm in ("gpt", "assistant") and u is not None:
                pairs.append((u, val))
                u = None
        doc = clean_chat_turns(pairs, max_turns=6, max_total_chars=14000, reject_code=True)
        if doc:
            yield doc


def gen_eli5(held: bool):
    urls = hf_parquet_urls("Pavithree/eli5", "default", "validation" if held else "train")
    for si, url in enumerate(urls):
        for row in iter_parquet_range(url, ["title", "answers"], shuffle_rgs=None if held else 1745 + si):
            q = re.sub(r"^ELI5\s*[:\-]?\s*", "", (row.get("title") or "").strip(), flags=re.I).strip()
            ad = row.get("answers") or {}
            texts, scores = ad.get("text") or [], ad.get("score") or []
            if not q or not texts:
                continue
            bi = max(range(len(texts)), key=lambda k: scores[k] if k < len(scores) else 0)
            doc = clean_chat_turns([(q, texts[bi])], max_turns=1, max_total_chars=12000, reject_code=False)
            if doc:
                yield doc


# --- Group D: Reading Comprehension, NLI, Logic, Math & Puzzles (Unpruned UTF-8!) ---

def gen_race(held: bool):
    urls = hf_parquet_urls("ehovy/race", "all", "validation" if held else "train")
    by_art = defaultdict(list)
    amap = {"A": 0, "B": 1, "C": 2, "D": 3}
    for url in urls:
        for row in iter_parquet_range(url, ["article", "question", "options", "answer"]):
            art, q, opts, ans = row["article"], row["question"], row["options"], row["answer"]
            idx = amap.get(ans, -1)
            if art and q and opts and 0 <= idx < len(opts):
                by_art[art].append((q, list(opts), opts[idx]))
    rng = random.Random(1750 if not held else 7)
    items = list(by_art.items())
    rng.shuffle(items)
    for art, qas in items:
        for i in range(0, len(qas), 3):
            sub = qas[i:i + 3]
            pairs = []
            for j, (q, opts, gold) in enumerate(sub):
                os_ = list(opts)
                rng.shuffle(os_)
                u = mc_prompt(q, os_, rng, passage_raw=art if j == 0 else None)
                if u:
                    pairs.append((u, gold))
            doc = clean_chat_turns(pairs, max_turns=4, max_total_chars=14000, reject_code=False)
            if doc:
                yield doc


def gen_coqa(held: bool):
    urls = hf_parquet_urls("stanfordnlp/coqa", "default", "validation" if held else "train")
    for url in urls:
        for row in iter_parquet_range(url, ["source", "story", "questions", "answers"]):
            # D105 CRITICAL: NEVER include MCTest passages from CoQA!
            if (row.get("source") or "").lower() == "mctest":
                continue
            story = row.get("story")
            qs = row.get("questions") or []
            ans_d = row.get("answers") or {}
            ans_l = ans_d.get("input_text") or []
            if not story or len(qs) < 2 or len(qs) != len(ans_l):
                continue
            for i in range(0, len(qs), 6):
                sub_q, sub_a = qs[i:i + 6], ans_l[i:i + 6]
                pairs = []
                for j, (q, a) in enumerate(zip(sub_q, sub_a)):
                    a_s = "it does not say" if (a or "").strip().lower() in ("unknown", "unknown.") else a
                    pairs.append((f"{story}\n{q}" if j == 0 else q, a_s))
                doc = clean_chat_turns(pairs, max_turns=6, max_total_chars=14000, reject_code=False)
                if doc:
                    yield doc


def gen_newsqa(held: bool):
    urls = hf_parquet_urls("lucadiliello/newsqa", "default", "validation" if held else "train")
    by_ctx = defaultdict(list)
    for url in urls:
        for row in iter_parquet_range(url, ["context", "question", "answers"]):
            ctx, q, ans = row.get("context"), row.get("question"), row.get("answers") or []
            if ctx and q and ans and ans[0]:
                by_ctx[ctx].append((q, ans[0]))
    rng = random.Random(1751 if not held else 7)
    items = list(by_ctx.items())
    rng.shuffle(items)
    for ctx, qas in items:
        for i in range(0, len(qas), 4):
            sub = qas[i:i + 4]
            pairs = [(f"{ctx}\n{sub[0][0]}", sub[0][1])] + sub[1:]
            doc = clean_chat_turns(pairs, max_turns=4, max_total_chars=14000, reject_code=False)
            if doc:
                yield doc


def gen_drop(held: bool):
    urls = hf_parquet_urls("ucinlp/drop", "default", "validation" if held else "train")
    by_p = defaultdict(list)
    for url in urls:
        for row in iter_parquet_range(url, ["passage", "question", "answers_spans"]):
            p, q, asp = row.get("passage"), row.get("question"), row.get("answers_spans") or {}
            spans = asp.get("spans") or []
            if p and q and spans and spans[0]:
                by_p[p].append((q, ", ".join(str(x) for x in spans if x)))
    rng = random.Random(1752 if not held else 7)
    items = list(by_p.items())
    rng.shuffle(items)
    for p, qas in items:
        for i in range(0, len(qas), 4):
            sub = qas[i:i + 4]
            pairs = [(f"{p}\n{sub[0][0]}", sub[0][1])] + sub[1:]
            doc = clean_chat_turns(pairs, max_turns=4, max_total_chars=14000, reject_code=False)
            if doc:
                yield doc


def gen_squad_v2(held: bool):
    urls = hf_parquet_urls("rajpurkar/squad_v2", "squad_v2", "validation" if held else "train")
    by_ctx = defaultdict(list)
    for url in urls:
        for row in iter_parquet_range(url, ["context", "question", "answers"]):
            ctx, q, ans = row.get("context"), row.get("question"), row.get("answers") or {}
            texts = ans.get("text") or []
            a = texts[0] if texts else "it does not say"
            if ctx and q:
                by_ctx[ctx].append((q, a))
    rng = random.Random(1753 if not held else 7)
    items = list(by_ctx.items())
    rng.shuffle(items)
    for ctx, qas in items:
        rng.shuffle(qas)
        for i in range(0, len(qas), 4):
            sub = qas[i:i + 4]
            pairs = [(f"{ctx}\n{sub[0][0]}", sub[0][1])] + sub[1:]
            doc = clean_chat_turns(pairs, max_turns=4, max_total_chars=14000, reject_code=False)
            if doc:
                yield doc


def gen_boolq(held: bool):
    urls = hf_parquet_urls("google/boolq", "default", "validation" if held else "train")
    for url in urls:
        for row in iter_parquet_range(url, ["passage", "question", "answer"]):
            p, q = row.get("passage"), row.get("question")
            if p and q:
                q_s = q.strip() + ("" if q.strip().endswith("?") else "?")
                doc = clean_chat_turns([(f"{p}\n{q_s}", "Yes." if row.get("answer") else "No.")], max_turns=1, max_total_chars=12000, reject_code=False)
                if doc:
                    yield doc


def gen_cosmosqa(held: bool):
    urls = hf_parquet_urls("Samsoup/cosmos_qa", "default", "validation" if held else "train")
    by_ctx = defaultdict(list)
    for url in urls:
        for row in iter_parquet_range(url, ["context", "question", "answer0", "answer1", "answer2", "answer3", "label"]):
            lbl = row.get("label")
            if lbl not in (0, 1, 2, 3):
                continue
            opts = [row["answer0"], row["answer1"], row["answer2"], row["answer3"]]
            by_ctx[row["context"]].append((row["question"], opts, opts[lbl]))
    rng = random.Random(1754 if not held else 7)
    items = list(by_ctx.items())
    rng.shuffle(items)
    for ctx, qas in items:
        for i in range(0, len(qas), 3):
            sub = qas[i:i + 3]
            pairs = []
            for j, (q, opts, gold) in enumerate(sub):
                os_ = list(opts)
                rng.shuffle(os_)
                u = mc_prompt(q, os_, rng, passage_raw=ctx if j == 0 else None)
                if u:
                    pairs.append((u, gold))
            doc = clean_chat_turns(pairs, max_turns=3, max_total_chars=12000, reject_code=False)
            if doc:
                yield doc


def gen_quail(held: bool):
    urls = hf_parquet_urls("textmachinelab/quail", "quail", "validation" if held else "train")
    by_cid, ctx_map = defaultdict(list), {}
    for url in urls:
        for row in iter_parquet_range(url, ["context_id", "context", "question", "answers", "correct_answer_id"]):
            ans_l, lbl = row.get("answers") or [], row.get("correct_answer_id", -1)
            if not ans_l or not (0 <= lbl < len(ans_l)):
                continue
            ctx_map[row["context_id"]] = row["context"]
            by_cid[row["context_id"]].append((row["question"], list(ans_l), ans_l[lbl]))
    rng = random.Random(1755 if not held else 7)
    cids = list(by_cid.keys())
    rng.shuffle(cids)
    for cid in cids:
        ctx = ctx_map[cid]
        qas = by_cid[cid]
        for i in range(0, len(qas), 3):
            sub = qas[i:i + 3]
            pairs = []
            for j, (q, opts, gold) in enumerate(sub):
                os_ = list(opts)
                rng.shuffle(os_)
                u = mc_prompt(q, os_, rng, passage_raw=ctx if j == 0 else None)
                if u:
                    pairs.append((u, gold))
            doc = clean_chat_turns(pairs, max_turns=3, max_total_chars=14000, reject_code=False)
            if doc:
                yield doc


def gen_hotpotqa(held: bool):
    urls = hf_parquet_urls("hotpotqa/hotpot_qa", "distractor", "validation" if held else "train")
    rng = random.Random(1756 if not held else 7)
    for si, url in enumerate(urls):
        for row in iter_parquet_range(url, ["question", "answer", "supporting_facts", "context"], shuffle_rgs=None if held else 1756 + si):
            q, ans, sf, ctx = row.get("question"), row.get("answer"), row.get("supporting_facts"), row.get("context")
            if not q or not ans or not sf or not ctx:
                continue
            titles, sents_l = ctx.get("title") or [], ctx.get("sentences") or []
            pmap = {t: f"{t}: " + " ".join(s.strip() for s in ss) for t, ss in zip(titles, sents_l) if t and ss}
            gold_t = list(dict.fromkeys(t for t in (sf.get("title") or []) if t in pmap))
            if not gold_t:
                continue
            dists = [t for t in pmap if t not in gold_t]
            rng.shuffle(dists)
            chosen = gold_t + dists[:3]
            rng.shuffle(chosen)
            passage = "\n".join(pmap[t] for t in chosen)
            doc = clean_chat_turns([(f"{passage}\n{q}", ans)], max_turns=1, max_total_chars=14000, reject_code=False)
            if doc:
                yield doc


def gen_strategyqa(held: bool):
    urls = hf_parquet_urls("ChilleD/StrategyQA", "default", "test" if held else "train")
    rng = random.Random(1757 if not held else 7)
    for url in urls:
        for row in iter_parquet_range(url, ["question", "answer", "facts"]):
            q, facts = row.get("question"), row.get("facts")
            if not q or not facts:
                continue
            yn = "Yes" if bool(row.get("answer")) else "No"
            fl = [facts] if isinstance(facts, str) else list(facts)
            f_str = " ".join(str(x).strip() for x in fl if x and str(x).strip())
            if not f_str:
                continue
            u, a = (f"{f_str}\n{q}", f"{yn}.") if rng.random() < 0.5 else (q, f"{yn}. {f_str}")
            doc = clean_chat_turns([(u, a)], max_turns=1, max_total_chars=8000, reject_code=False)
            if doc:
                yield doc


def gen_esnli(held: bool):
    files = ["esnli_dev.csv"] if held else ["esnli_train_1.csv", "esnli_train_2.csv"]
    tpls = (
        "{p}\nDoes this mean that {h}?",
        "{p}\nIs it true that {h}?",
        "{p}\nFrom this, is the following statement true, false, or uncertain: {h}",
    )
    lmap = {"entailment": "Yes.", "contradiction": "No.", "neutral": "It does not say."}
    rng = random.Random(1758 if not held else 7)
    for fn in files:
        fp = download_temp(f"https://raw.githubusercontent.com/OanaMariaCamburu/e-SNLI/master/dataset/{fn}", fn)
        with fp.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                p, h = (row.get("Sentence1") or "").strip(), (row.get("Sentence2") or "").strip()
                lbl = lmap.get((row.get("gold_label") or "").strip())
                exp = (row.get("Explanation_1") or "").strip()
                if not p or not h or not lbl or not exp:
                    continue
                u = rng.choice(tpls).format(p=p, h=h.rstrip("."))
                doc = clean_chat_turns([(u, f"{lbl} {exp}")], max_turns=1, max_total_chars=4000, reject_code=False)
                if doc:
                    yield doc


def gen_qasc(held: bool):
    urls = hf_parquet_urls("allenai/qasc", "default", "validation" if held else "train")
    rng = random.Random(1759 if not held else 7)
    for url in urls:
        for row in iter_parquet_range(url, ["question", "choices", "answerKey", "fact1", "fact2"]):
            ch = row.get("choices") or {}
            labels, texts = ch.get("label") or [], ch.get("text") or []
            key = row.get("answerKey")
            if key not in labels or len(texts) < 2:
                continue
            gold = texts[labels.index(key)]
            os_ = list(texts)
            rng.shuffle(os_)
            facts = " ".join(x.strip() for x in (row.get("fact1"), row.get("fact2")) if x and x.strip())
            u = mc_prompt(row["question"], os_, rng, passage_raw=facts if facts and rng.random() < 0.6 else None)
            if u:
                doc = clean_chat_turns([(u, gold)], max_turns=1, max_total_chars=4000, reject_code=False)
                if doc:
                    yield doc


def gen_socialiqa(held: bool):
    zp = download_temp("https://storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip", "socialiqa.zip")
    rng = random.Random(1760 if not held else 7)
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        j_nm = next(n for n in names if n.endswith("dev.jsonl" if held else "train.jsonl"))
        l_nm = next(n for n in names if n.endswith("dev-labels.lst" if held else "train-labels.lst"))
        j_lines = zf.read(j_nm).decode("utf-8").splitlines()
        l_lines = zf.read(l_nm).decode("utf-8").splitlines()
    for jl, ll in zip(j_lines, l_lines):
        obj = json.loads(jl)
        idx = int(ll.strip()) - 1
        opts = [obj.get("answerA", ""), obj.get("answerB", ""), obj.get("answerC", "")]
        if not (0 <= idx < 3):
            continue
        gold = opts[idx]
        os_ = list(opts)
        rng.shuffle(os_)
        u = mc_prompt(obj.get("question", ""), os_, rng, passage_raw=obj.get("context", ""))
        if u:
            doc = clean_chat_turns([(u, gold)], max_turns=1, max_total_chars=4000, reject_code=False)
            if doc:
                yield doc


def gen_sciq(held: bool):
    urls = hf_parquet_urls("allenai/sciq", "default", "validation" if held else "train")
    rng = random.Random(1761 if not held else 7)
    for url in urls:
        for row in iter_parquet_range(url, ["question", "correct_answer", "support", "distractor1", "distractor2", "distractor3"]):
            q, gold, sup = row.get("question"), row.get("correct_answer"), (row.get("support") or "").strip()
            if not q or not gold:
                continue
            if rng.random() < 0.5:
                opts = [gold, row["distractor1"], row["distractor2"], row["distractor3"]]
                rng.shuffle(opts)
                u = mc_prompt(q, opts, rng, passage_raw=sup if sup else None)
                a = gold
            else:
                u = f"{sup}\n{q}" if sup else q
                a = f"{gold}. {sup}" if (sup and rng.random() < 0.4) else gold
            if u:
                doc = clean_chat_turns([(u, a)], max_turns=1, max_total_chars=6000, reject_code=False)
                if doc:
                    yield doc


def gen_arc_obqa(held: bool):
    rng = random.Random(1762 if not held else 7)
    sp = "validation" if held else "train"
    for repo, cfg, qcol in [
        ("allenai/ai2_arc", "ARC-Easy", "question"),
        ("allenai/ai2_arc", "ARC-Challenge", "question"),
        ("allenai/openbookqa", "main", "question_stem"),
    ]:
        for url in hf_parquet_urls(repo, cfg, sp):
            for row in iter_parquet_range(url, [qcol, "choices", "answerKey"]):
                ch = row.get("choices") or {}
                labels, texts = ch.get("label") or [], ch.get("text") or []
                key = row.get("answerKey")
                if key not in labels or len(texts) < 2:
                    continue
                gold = texts[labels.index(key)]
                os_ = list(texts)
                rng.shuffle(os_)
                u = mc_prompt(row[qcol], os_, rng)
                if u:
                    doc = clean_chat_turns([(u, gold)], max_turns=1, max_total_chars=4000, reject_code=False)
                    if doc:
                        yield doc


def gen_commonsenseqa(held: bool):
    urls = hf_parquet_urls("tau/commonsense_qa", "default", "validation" if held else "train")
    rng = random.Random(1763 if not held else 7)
    for url in urls:
        for row in iter_parquet_range(url, ["question", "choices", "answerKey"]):
            ch = row.get("choices") or {}
            labels, texts = ch.get("label") or [], ch.get("text") or []
            key = row.get("answerKey")
            if key not in labels or len(texts) < 2:
                continue
            gold = texts[labels.index(key)]
            os_ = list(texts)
            rng.shuffle(os_)
            u = mc_prompt(row["question"], os_, rng)
            if u:
                doc = clean_chat_turns([(u, gold)], max_turns=1, max_total_chars=4000, reject_code=False)
                if doc:
                    yield doc


def gen_logiqa2(held: bool):
    urls = hf_parquet_urls("datatune/LogiQA2.0", "default", "validation" if held else "train")
    rng = random.Random(1764 if not held else 7)
    for url in urls:
        for row in iter_parquet_range(url, ["text"]):
            try:
                obj = json.loads(row["text"])
            except Exception:
                continue
            ctx, q, opts, lbl = obj.get("text", ""), obj.get("question", ""), obj.get("options", []), obj.get("answer", -1)
            if not ctx or not q or not opts or not (0 <= lbl < len(opts)):
                continue
            if not looks_english(ctx + " " + q):
                continue
            gold = opts[lbl]
            os_ = list(opts)
            rng.shuffle(os_)
            u = mc_prompt(q, os_, rng, passage_raw=ctx)
            if u:
                doc = clean_chat_turns([(u, gold)], max_turns=1, max_total_chars=8000, reject_code=False)
                if doc:
                    yield doc


def gen_reclor(held: bool):
    urls = hf_parquet_urls("tasksource/reclor", "default", "validation" if held else "train")
    rng = random.Random(1765 if not held else 7)
    for url in urls:
        for row in iter_parquet_range(url, ["context", "question", "answers", "label"]):
            ctx, q, opts, lbl = row.get("context"), row.get("question"), row.get("answers"), row.get("label", -1)
            if not ctx or not q or not opts or not (0 <= lbl < len(opts)):
                continue
            gold = opts[lbl]
            os_ = list(opts)
            rng.shuffle(os_)
            u = mc_prompt(q, os_, rng, passage_raw=ctx)
            if u:
                doc = clean_chat_turns([(u, gold)], max_turns=1, max_total_chars=8000, reject_code=False)
                if doc:
                    yield doc


def gen_math_reasoning(held: bool):
    sp = "test" if held else "train"
    # 1. GSM8K
    for url in hf_parquet_urls("openai/gsm8k", "main", sp):
        for row in iter_parquet_range(url, ["question", "answer"]):
            a = _CALC_MARK_RE.sub("", row["answer"] or "")
            a = re.sub(r"\n?####\s*([^\n]+)\s*$", r"\nAnswer: \1.", a.strip())
            doc = clean_chat_turns([(row["question"], a)], max_turns=1, max_total_chars=8000, reject_code=False)
            if doc:
                yield doc
    # 2. SVAMP
    for url in hf_parquet_urls("ChilleD/SVAMP", "default", sp):
        for row in iter_parquet_range(url, ["Body", "Question", "Equation", "Answer"]):
            pr = f"{(row.get('Body') or '').strip()} {(row.get('Question') or '').strip()}".strip()
            ans_s = re.sub(r"\b(\d+)\.0\b", r"\1", str(row.get("Answer", "")).strip())
            eq_s = re.sub(r"\b(\d+)\.0\b", r"\1", str(row.get("Equation") or "").strip())
            rep = f"{eq_s} = {ans_s}. Answer: {ans_s}." if eq_s else f"Answer: {ans_s}."
            doc = clean_chat_turns([(pr, rep)], max_turns=1, max_total_chars=4000, reject_code=False)
            if doc:
                yield doc
    # 3. Hendrycks MATH (keep full LaTeX UTF-8; only skip pure Asymptote [asy] drawing figures)
    for cfg in ("algebra", "counting_and_probability", "geometry", "number_theory", "prealgebra", "precalculus", "intermediate_algebra"):
        for url in hf_parquet_urls("EleutherAI/hendrycks_math", cfg, sp):
            for row in iter_parquet_range(url, ["problem", "solution"]):
                prob, sol = row.get("problem") or "", row.get("solution") or ""
                if "[asy]" in prob or "[asy]" in sol:
                    continue
                doc = clean_chat_turns([(prob, sol)], max_turns=1, max_total_chars=12000, reject_code=False)
                if doc:
                    yield doc


def gen_riddlesense(held: bool):
    # Strictly train split only (rs_dev.jsonl is D105 benchmark!)
    fp = ROOT / "data" / "puzzles" / "raw" / "rs_train.jsonl"
    rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(1766)
    rng.shuffle(rows)
    sub = rows[:120] if held else rows[120:]
    for r in sub:
        qobj = r.get("question") or {}
        stem = qobj.get("stem", "")
        chs = qobj.get("choices") or []
        ak = r.get("answerKey")
        gold = next((c["text"] for c in chs if c.get("label") == ak), None)
        opts = [c["text"] for c in chs if c.get("text")]
        if not stem or not gold or len(opts) < 2:
            continue
        rng.shuffle(opts)
        u = mc_prompt(stem, opts, rng)
        if u:
            doc = clean_chat_turns([(u, gold)], max_turns=1, max_total_chars=4000, reject_code=False)
            if doc:
                yield doc


def gen_folio(held: bool):
    # Strictly folio_v2_train.jsonl only (folio_v2_validation.jsonl is D105 benchmark!)
    fp = ROOT / "data" / "puzzles" / "raw" / "folio_v2_train.jsonl"
    rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_lbl = defaultdict(list)
    for r in rows:
        lbl = (r.get("label") or "").strip()
        if lbl in ("True", "False", "Uncertain"):
            by_lbl[lbl].append(r)
    rng = random.Random(1767)
    for k in by_lbl:
        rng.shuffle(by_lbl[k])
    if held:
        sub = by_lbl["True"][:36] + by_lbl["False"][:36] + by_lbl["Uncertain"][:36]
    else:
        tr_b = {k: v[36:] for k, v in by_lbl.items()}
        mx = max(len(v) for v in tr_b.values())
        sub = []
        # Exact 33/33/33 balance
        for i in range(mx):
            for k in ("True", "False", "Uncertain"):
                sub.append(tr_b[k][i % len(tr_b[k])])
    for r in sub:
        prem, conc, lbl = (r.get("premises") or "").strip(), (r.get("conclusion") or "").strip(), r["label"]
        u = f"Premises:\n{prem}\n\nConclusion: {conc}\nIs the conclusion True, False, or Uncertain?"
        doc = clean_chat_turns([(u, lbl)], max_turns=1, max_total_chars=8000, reject_code=False)
        if doc:
            yield doc


# --- Group E: Plain-English `<think>` CoT (D290 raised 512-tok cap!) + Audited STaR/Chat-Think ---

def gen_hotpot_clues_cot(held: bool):
    urls = hf_parquet_urls("hotpotqa/hotpot_qa", "distractor", "validation" if held else "train")
    rng = random.Random(1770 if not held else 7)
    for si, url in enumerate(urls):
        cached = COT_CACHE_DIR / f"hotpot_tr_{si}.parquet"
        it = iter_local_parquet(cached, ["question", "answer", "supporting_facts", "context"]) if (not held and cached.exists()) else iter_parquet_range(url, ["question", "answer", "supporting_facts", "context"])
        for row in it:
            q_raw, ans_raw, sf, ctx = row.get("question"), row.get("answer"), row.get("supporting_facts"), row.get("context")
            if not q_raw or not ans_raw or not sf or not ctx:
                continue
            titles, sents_l = ctx.get("title") or [], ctx.get("sentences") or []
            t2s = {t: ss for t, ss in zip(titles, sents_l) if t and ss}
            gold_t, clues, seen_c = [], [], set()
            for t, sid in zip(sf.get("title") or [], sf.get("sent_id") or []):
                ss = t2s.get(t)
                if ss and 0 <= sid < len(ss):
                    st = ss[sid].strip()
                    if st and st not in seen_c:
                        seen_c.add(st)
                        clues.append(st)
                    if t not in gold_t:
                        gold_t.append(t)
            if not (2 <= len(clues) <= 6) or not gold_t:
                continue
            dists = [t for t in t2s if t not in gold_t]
            rng.shuffle(dists)
            pmap = {t: f"{t}: " + " ".join(s.strip() for s in t2s[t]) for t in t2s}
            chosen = list(gold_t)
            bc = sum(len(pmap[t]) for t in chosen)
            for dt in dists[:3]:
                if bc + len(pmap[dt]) <= 5200:
                    chosen.append(dt)
                    bc += len(pmap[dt])
            rng.shuffle(chosen)
            q_full = "\n".join(pmap[t] for t in chosen) + f"\nQuestion: {q_raw.strip()}"
            prefix = rng.choice(("Relevant clues: ", "Check the passage: ", "Key facts: ", "Look at what the text says: "))
            th = prefix + " ".join(clues) + f" So the answer is {ans_raw.strip()}."
            doc = format_cot_utf8(q_full, th, ans_raw.strip(), max_q_toks=1500, min_th_toks=10, max_th_toks=512, max_ans_toks=80, reject_code=False)
            if doc:
                yield doc


def gen_anli_reasons_cot(held: bool):
    rng = random.Random(1771 if not held else 7)
    by_lbl = {0: [], 1: [], 2: []}
    splits = ("dev_r1", "dev_r2", "dev_r3") if held else ("train_r1", "train_r2", "train_r3")
    for sp in splits:
        for si, url in enumerate(hf_parquet_urls("facebook/anli", "plain_text", sp)):
            cached = COT_CACHE_DIR / f"anli_{sp}_{si}.parquet"
            it = iter_local_parquet(cached, ["premise", "hypothesis", "label", "reason"]) if cached.exists() else iter_parquet_range(url, ["premise", "hypothesis", "label", "reason"])
            for row in it:
                prem, hyp, lbl, rsn = row.get("premise"), row.get("hypothesis"), row.get("label"), row.get("reason")
                if lbl not in (0, 1, 2) or not prem or not hyp or not rsn:
                    continue
                rsn_s = rsn.strip()
                if len(rsn_s) < 16 or any(b in rsn_s.lower() for b in ("the system", "the model", "the ai", "fool", "tricked", "bot ", "algorithm", "dataset", "annotator")):
                    continue
                by_lbl[lbl].append((prem.strip(), hyp.strip(), lbl, rsn_s))
    n_min = min(len(v) for v in by_lbl.values())
    for k in (0, 1, 2):
        rng.shuffle(by_lbl[k])
    styles = [
        ({0: "True", 1: "Uncertain", 2: "False"}, "Based on the passage above, is the following statement True, False, or Uncertain?\nStatement: {h}"),
        ({0: "Yes", 1: "It does not say", 2: "No"}, "Based on the text above, is it true that {h}"),
        ({0: "True", 1: "Uncertain", 2: "False"}, "Is this claim True, False, or Uncertain given the passage?\nClaim: {h}"),
    ]
    for idx in range(n_min):
        for lbl in (0, 1, 2):
            prem, hyp, _, rsn = by_lbl[lbl][idx]
            lmap, qtpl = rng.choice(styles)
            th = rsn if rsn.endswith((".", "!", "?")) else rsn + "."
            doc = format_cot_utf8(f"{prem}\n\n{qtpl.format(h=hyp)}", th, lmap[lbl], max_q_toks=1200, min_th_toks=6, max_th_toks=512, max_ans_toks=24, reject_code=False)
            if doc:
                yield doc


def gen_cot_coll_verified(held: bool):
    rng = random.Random(1772)
    rows = []
    for repo, tag in [("jeggers/CoT-Collection-Rationales", "ccr1"), ("jeggers/CoT-Collection-Rationales-new", "ccr2")]:
        for si, url in enumerate(hf_parquet_urls(repo, "default", "train")):
            cached = COT_CACHE_DIR / f"{tag}_{si}.parquet"
            cols = ["final_input", "question", "rationale", "answer", "final_target", "correct"]
            it = iter_local_parquet(cached, cols) if cached.exists() else iter_parquet_range(url, cols)
            for row in it:
                if "correct" in row and not row["correct"]:
                    continue
                q_raw = row.get("final_input") or row.get("question")
                a_raw = row.get("answer") or row.get("final_target")
                rat = row.get("rationale")
                if q_raw and rat and a_raw:
                    rows.append((strip_cot_prompt_meta(str(q_raw).strip()), str(rat).strip(), str(a_raw).strip()))
    rng.shuffle(rows)
    sub = rows[:250] if held else rows[250:]
    for q, rat, ans in sub:
        doc = format_cot_utf8(q, rat, ans, max_q_toks=1400, min_th_toks=8, max_th_toks=512, max_ans_toks=250)
        if doc:
            yield doc


def gen_flan_cot_general(held: bool):
    rng = random.Random(1773)
    rows = []
    for cfg in ("qed", "creak", "sensemaking", "strategyqa", "qasc", "ecqa", "aqua"):
        for si, url in enumerate(hf_parquet_urls("chiayewken/flan-cot", cfg, "train")):
            cached = COT_CACHE_DIR / f"flancot_{cfg}_{si}.parquet"
            it = iter_local_parquet(cached, ["question", "answer", "explanation"]) if cached.exists() else iter_parquet_range(url, ["question", "answer", "explanation"])
            for row in it:
                q_raw, a_raw, e_raw = row.get("question"), row.get("answer"), row.get("explanation")
                if not q_raw or not a_raw or not e_raw:
                    continue
                qs, as_, es = strip_cot_prompt_meta(q_raw.strip()), a_raw.strip(), e_raw.strip()
                if cfg == "aqua" and re.fullmatch(r"\([A-E]\)", as_):
                    m = re.search(rf"{re.escape(as_)}\s*([^\n]+)", qs)
                    if m:
                        as_ = m.group(1).strip()
                rows.append((qs, es, as_))
    rng.shuffle(rows)
    sub = rows[:250] if held else rows[250:]
    for q, e, a in sub:
        doc = format_cot_utf8(q, e, a, max_q_toks=1400, min_th_toks=8, max_th_toks=512, max_ans_toks=160)
        if doc:
            yield doc


def gen_gsm8k_socratic_cot(held: bool):
    sp = "test" if held else "train"
    for si, url in enumerate(hf_parquet_urls("openai/gsm8k", "socratic", sp)):
        cached = COT_CACHE_DIR / f"gsm8k_soc_{si}.parquet"
        it = iter_local_parquet(cached, ["question", "answer"]) if (not held and cached.exists()) else iter_parquet_range(url, ["question", "answer"])
        for row in it:
            q_raw, a_raw = row.get("question"), row.get("answer")
            if not q_raw or not a_raw or "####" not in a_raw:
                continue
            steps_raw, _, final_raw = a_raw.rpartition("####")
            lines = [_CALC_MARK_RE.sub("", ln).replace(" ** ", " ").replace("**", "").strip() for ln in steps_raw.strip().splitlines()]
            th = " ".join(ln for ln in lines if ln)
            doc = format_cot_utf8(q_raw.strip(), th, final_raw.strip(), max_q_toks=600, min_th_toks=10, max_th_toks=512, max_ans_toks=40, reject_code=False)
            if doc:
                yield doc


def gen_ecqa_human_cot(held: bool):
    sp = "validation" if held else "train"
    rng = random.Random(1774 if not held else 7)
    cols = ["q_text", "q_op1", "q_op2", "q_op3", "q_op4", "q_op5", "q_ans", "taskA_pos", "taskA_neg"]
    for si, url in enumerate(hf_parquet_urls("tasksource/ecqa", "default", sp)):
        cached = COT_CACHE_DIR / f"ecqa_tr_{si}.parquet"
        it = iter_local_parquet(cached, cols) if (not held and cached.exists()) else iter_parquet_range(url, cols)
        for row in it:
            qt, qa, pos, neg = row.get("q_text"), row.get("q_ans"), row.get("taskA_pos"), row.get("taskA_neg")
            if not qt or not qa or not pos:
                continue
            opts = [row.get(f"q_op{k}", "").strip() for k in range(1, 6) if row.get(f"q_op{k}") and row.get(f"q_op{k}").strip()]
            if len(opts) < 2:
                continue
            q_full = mc_prompt(qt, opts, rng)
            if not q_full:
                continue
            pos_s = " ".join(ln.strip() for ln in pos.strip().splitlines() if ln.strip())
            th = pos_s
            if neg and rng.random() < 0.50:
                nlines = [ln.strip() for ln in neg.strip().splitlines() if len(ln.strip()) >= 12]
                if nlines:
                    th = pos_s + " " + " ".join(nlines[:2])
            doc = format_cot_utf8(q_full, th, qa.strip(), max_q_toks=500, min_th_toks=8, max_th_toks=512, max_ans_toks=40, reject_code=False)
            if doc:
                yield doc


def gen_scienceqa_text_cot(held: bool):
    sp = "validation" if held else "train"
    cols = ["image", "question", "choices", "answer", "hint", "lecture", "solution"]
    for si, url in enumerate(hf_parquet_urls("derek-thomas/ScienceQA", "default", sp)):
        cached = COT_CACHE_DIR / f"scienceqa_tr_{si}.parquet"
        it = iter_local_parquet(cached, cols) if (not held and cached.exists()) else iter_parquet_range(url, cols)
        for row in it:
            if row.get("image") is not None:
                continue
            q_raw, chs, ans_i, hint, lect, sol = row.get("question"), row.get("choices"), row.get("answer"), row.get("hint"), row.get("lecture"), row.get("solution")
            if not q_raw or not chs or ans_i is None or not sol or not (0 <= ans_i < len(chs)):
                continue
            q_comb = ((hint.strip() + "\n") if hint and hint.strip() else "") + q_raw.strip()
            if any(w in q_comb.lower() for w in ("the image", "the picture", "the map", "the chart", "the graph", "the diagram", "shown below", "shown above", "look at the")):
                continue
            q_full = f"{q_comb}\nOptions: " + "; ".join(str(c).strip() for c in chs)
            th = (lect.strip() + " " + sol.strip()) if (lect and len(lect.strip()) <= 600) else sol.strip()
            doc = format_cot_utf8(q_full, th, str(chs[ans_i]).strip(), max_q_toks=800, min_th_toks=8, max_th_toks=512, max_ans_toks=100, reject_code=False)
            if doc:
                yield doc


def _gen_local_copy(src_path: Path, held: bool):
    if held:
        return
    if not src_path.exists():
        return
    raw = src_path.read_text(encoding="utf-8", errors="replace")
    for seg in raw.split("<|endoftext|>"):
        seg = seg.strip()
        if seg:
            yield seg


def gen_star_winners_clean(held: bool):
    yield from _gen_local_copy(ROOT / "data" / "mix16b-src" / "star_winners_clean-train.txt", held)


def gen_chat_think_natural(held: bool):
    yield from _gen_local_copy(ROOT / "data" / "mix16-src" / "chat_think_natural-train.txt", held)


# ---------------------------------------------------------------------------
# Master 63-Source Registry (exact shares sum to 100.0000 for train & anneal)
# ---------------------------------------------------------------------------
# (key, name, how, chat, target_mb, held_n, train_share, anneal_share, gen_fn, source_desc)
SPECS = [
    # Group A: Scaled-Up Adult Prose & Long-Context (42.8% train / 33.1% anneal)
    ("climbmix", "ClimbMix clustered HQ web", "page", False, 320.0, 96, 7.5, 3.5, gen_climbmix, "karpathy/climbmix-400b-shuffle"),
    ("fineweb_edu", "FineWeb-Edu adult educational prose", "page", False, 180.0, 96, 4.5, 2.5, gen_fineweb_edu, "HuggingFaceTB/smollm-corpus:fineweb-edu-dedup"),
    ("fineweb_gen", "FineWeb general English web", "page", False, 140.0, 96, 3.5, 1.5, gen_fineweb_gen, "HuggingFaceFW/fineweb:sample/10BT"),
    ("wikipedia_en", "Full English Wikipedia articles", "page", False, 180.0, 96, 4.5, 3.0, gen_wikipedia_en, "wikimedia/wikipedia:20231101.en"),
    ("cosmopedia_stem", "Cosmopedia Stanford/OpenStax/AutoMath/Khan/WikiHow", "lesson", False, 150.0, 96, 3.0, 2.0, gen_cosmopedia_stem, "HuggingFaceTB/cosmopedia"),
    ("finepdfs_edu", "FinePDFs-Edu structured English PDFs", "lesson", False, 150.0, 96, 4.0, 3.5, gen_finepdfs_edu, "HuggingFaceFW/finepdfs-edu:eng_Latn"),
    ("finepdfs_long", "FinePDFs-Long English docs >=5k chars", "page", False, 160.0, 96, 4.0, 4.5, gen_finepdfs_long, "HuggingFaceFW/finepdfs:eng_Latn"),
    ("dolmino_cc", "Dolma3 Dolmino-HQ CC v20 (15 topics)", "page", False, 140.0, 96, 4.0, 4.5, gen_dolmino_cc, "allenai/dolma3_dolmino_mix-100B-1025:cc_hq_20"),
    ("dolmino_pdf", "Dolma3 Dolmino-HQ olmOCR science PDFs", "lesson", False, 100.0, 96, 3.0, 3.8, gen_dolmino_pdf, "allenai/dolma3_dolmino_mix-100B-1025:olmocr_2e13"),
    ("finemath4", "FineMath-4+ step-by-step math prose", "lesson", False, 100.0, 96, 2.8, 2.5, gen_finemath4, "HuggingFaceTB/finemath:finemath-4plus"),
    ("cranemath", "Dolma3 CraneMath math explanations", "lesson", False, 80.0, 96, 2.0, 1.8, gen_cranemath, "allenai/dolma3_dolmino_mix-100B-1025:cranemath"),

    # Group B: Restored Dropped Sources (13.5% train / 11.9% anneal)
    ("simple_wiki", "Simple English Wikipedia", "page", False, 55.0, 96, 1.0, 0.5, gen_simple_wiki, "wikimedia/wikipedia:20231101.simple"),
    ("simplestories", "SimpleStories diverse narratives", "story", False, 90.0, 96, 1.0, 0.4, gen_simplestories, "SimpleStories/SimpleStories"),
    ("fairytaleqa", "FairytaleQA narrative reading QA", "qa", False, 20.0, 64, 0.5, 0.4, gen_fairytaleqa, "WorkInTheDark/FairytaleQA"),
    ("soda", "SODA everyday social dialogues", "qa", True, 80.0, 96, 1.5, 1.0, gen_soda, "allenai/soda"),
    ("smolchat", "SmolChat multi-turn assistant chat", "qa", True, 55.0, 96, 1.5, 1.2, gen_smolchat, "HuggingFaceTB/smol-smoltalk"),
    ("smoltalk2_chat", "SmolTalk2 everyday/rewrite/summarize/magpie chat", "qa", True, 50.0, 96, 1.5, 1.5, gen_smoltalk2_chat, "HuggingFaceTB/smoltalk2:SFT"),
    ("personachat", "PersonaChat friendly multi-turn chat", "qa", True, 25.0, 64, 0.8, 0.6, gen_personachat, "google/Synthetic-Persona-Chat"),
    ("alpaca_cleaned", "Alpaca-Cleaned helpful QA", "qa", True, 40.0, 96, 1.0, 0.8, gen_alpaca_cleaned, "yahma/alpaca-cleaned"),
    ("r1_distill_cot", "R1-Distill plain-English <think> (<=512 tok)", "qa", True, 60.0, 96, 2.2, 2.5, gen_r1_distill_cot, "ServiceNow-AI/R1-Distill-SFT:v0"),
    ("smoltalk2_think", "SmolTalk2 everyday/IF/LongAlign <think> (<=512 tok)", "qa", True, 55.0, 96, 2.5, 3.0, gen_smoltalk2_think, "HuggingFaceTB/smoltalk2:SFT-think"),

    # Group C: Scaled-Up Real Human Chat & Q&A (19.0% train / 18.7% anneal)
    ("wildchat", "WildChat-1M organic human chat", "qa", True, 120.0, 96, 3.0, 3.0, gen_wildchat, "allenai/WildChat-1M"),
    ("arena_pref", "Chatbot Arena human-preferred chat", "qa", True, 50.0, 96, 1.8, 1.8, gen_arena_pref, "lmarena-ai/arena-human-preference-55k"),
    ("helpsteer3", "HelpSteer3 human-preferred general/STEM", "qa", True, 35.0, 96, 1.2, 1.2, gen_helpsteer3, "nvidia/HelpSteer3"),
    ("helpsteer2", "HelpSteer2 helpful/correct/coherent QA (full verbosity)", "qa", True, 30.0, 64, 1.0, 1.0, gen_helpsteer2, "nvidia/HelpSteer2"),
    ("oasst1", "OASST1 100% human-written assistant", "qa", True, 20.0, 64, 0.7, 0.7, gen_oasst1, "OpenAssistant/oasst1"),
    ("oasst2", "OASST2 human-assistant multi-turn", "qa", True, 25.0, 64, 1.0, 1.0, gen_oasst2, "OpenAssistant/oasst2"),
    ("ultrachat", "UltraChat-200k multi-turn dialogues", "qa", True, 120.0, 96, 2.2, 2.0, gen_ultrachat, "HuggingFaceH4/ultrachat_200k"),
    ("stackexchange", "StackExchange human & STEM Q&A", "qa", True, 120.0, 96, 3.0, 3.0, gen_stackexchange, "HuggingFaceH4/stack-exchange-preferences"),
    ("dolly", "Dolly-15k human QA & instructions", "qa", True, 20.0, 64, 1.0, 1.0, gen_dolly, "databricks/databricks-dolly-15k"),
    ("norobots", "NoRobots human chat & QA", "qa", True, 20.0, 64, 1.0, 1.0, gen_norobots, "HuggingFaceH4/no_robots"),
    ("openhermes", "OpenHermes-2.5 helpful QA", "qa", True, 50.0, 96, 1.6, 1.5, gen_openhermes, "teknium/OpenHermes-2.5"),
    ("eli5", "ELI5 clear everyday explanations (unpruned)", "qa", True, 40.0, 96, 1.5, 1.5, gen_eli5, "Pavithree/eli5"),

    # Group D: Reading Comprehension, NLI, Logic, Math & Puzzles (17.0% train / 17.9% anneal)
    ("race", "RACE reading comprehension", "qa", False, 80.0, 96, 1.8, 2.0, gen_race, "ehovy/race:all"),
    ("coqa", "CoQA conversational reading QA (non-MCTest)", "qa", True, 30.0, 64, 0.6, 0.6, gen_coqa, "stanfordnlp/coqa"),
    ("newsqa", "NewsQA long-article reading QA", "qa", False, 45.0, 96, 0.7, 0.7, gen_newsqa, "lucadiliello/newsqa"),
    ("drop", "DROP numerical reading QA", "qa", False, 30.0, 64, 0.6, 0.6, gen_drop, "ucinlp/drop"),
    ("squad_v2", "SQuAD v2 reading comprehension", "qa", False, 40.0, 96, 1.4, 1.4, gen_squad_v2, "rajpurkar/squad_v2"),
    ("boolq", "BoolQ yes/no reading comprehension", "qa", False, 15.0, 64, 0.5, 0.5, gen_boolq, "google/boolq"),
    ("cosmosqa", "CosmosQA narrative reading MC", "qa", False, 30.0, 64, 1.2, 1.2, gen_cosmosqa, "Samsoup/cosmos_qa"),
    ("quail", "QuAIL diverse reading MC (full length)", "qa", False, 30.0, 64, 1.0, 1.0, gen_quail, "textmachinelab/quail"),
    ("hotpotqa", "HotpotQA 2-hop Wikipedia QA (unpruned)", "qa", False, 80.0, 96, 1.6, 1.6, gen_hotpotqa, "hotpotqa/hotpot_qa:distractor"),
    ("strategyqa", "StrategyQA multi-hop yes/no", "qa", True, 10.0, 64, 0.4, 0.5, gen_strategyqa, "ChilleD/StrategyQA"),
    ("e_snli", "e-SNLI natural language inference & reasons", "qa", False, 60.0, 96, 1.0, 0.9, gen_esnli, "OanaMariaCamburu/e-SNLI"),
    ("qasc", "QASC multi-hop science MC", "qa", False, 10.0, 64, 0.4, 0.4, gen_qasc, "allenai/qasc"),
    ("socialiqa", "SocialIQA social commonsense MC", "qa", False, 15.0, 64, 0.5, 0.5, gen_socialiqa, "allenai/social_i_qa"),
    ("sciq", "SciQ factual science QA", "qa", True, 15.0, 64, 0.6, 0.6, gen_sciq, "allenai/sciq"),
    ("arc_obqa", "ARC + OpenBookQA science MC", "qa", False, 15.0, 64, 0.6, 0.6, gen_arc_obqa, "allenai/ai2_arc+openbookqa"),
    ("commonsenseqa", "CommonsenseQA everyday MC", "qa", False, 15.0, 64, 0.5, 0.5, gen_commonsenseqa, "tau/commonsense_qa"),
    ("logiqa2", "LogiQA 2.0 logical reading MC (English UTF-8)", "qa", False, 35.0, 64, 0.8, 0.9, gen_logiqa2, "datatune/LogiQA2.0"),
    ("reclor", "ReClor GMAT/LSAT logical reasoning MC", "qa", False, 15.0, 64, 0.7, 0.8, gen_reclor, "tasksource/reclor"),
    ("math_reasoning", "GSM8K + SVAMP + Hendrycks MATH (full LaTeX UTF-8)", "qa", True, 40.0, 96, 1.6, 1.7, gen_math_reasoning, "gsm8k+svamp+hendrycks_math"),
    ("riddlesense", "RiddleSense human riddles (full complexity)", "qa", True, 10.0, 64, 0.25, 0.45, gen_riddlesense, "data/puzzles/raw/rs_train.jsonl"),
    ("folio", "FOLIO v2 first-order logic (balanced 33/33/33)", "qa", True, 10.0, 64, 0.25, 0.45, gen_folio, "data/puzzles/raw/folio_v2_train.jsonl"),

    # Group E: Plain-English `<think>` CoT (<=512 tok!) + Audited STaR/Chat-Think (7.7% train / 18.4% anneal)
    ("hotpot_clues_cot", "HotpotQA 2-hop clue-extraction <think> (<=512 tok)", "qa", True, 45.0, 96, 1.8, 3.5, gen_hotpot_clues_cot, "hotpotqa/hotpot_qa"),
    ("anli_reasons_cot", "ANLI adversarial human NLI balanced <think>", "qa", True, 20.0, 96, 1.2, 2.5, gen_anli_reasons_cot, "facebook/anli"),
    ("cot_coll_verified", "CoT-Collection verified rationales <think> (<=512 tok)", "qa", True, 25.0, 96, 1.2, 2.6, gen_cot_coll_verified, "jeggers/CoT-Collection-Rationales"),
    ("flan_cot_general", "FLAN-CoT general reasoning <think> (<=512 tok)", "qa", True, 30.0, 96, 1.5, 3.2, gen_flan_cot_general, "chiayewken/flan-cot"),
    ("gsm8k_socratic_cot", "GSM8K Socratic self-questioning math <think>", "qa", True, 15.0, 96, 0.8, 1.4, gen_gsm8k_socratic_cot, "openai/gsm8k:socratic"),
    ("ecqa_human_cot", "ECQA human contrastive commonsense MC <think>", "qa", True, 15.0, 96, 0.6, 1.4, gen_ecqa_human_cot, "tasksource/ecqa"),
    ("scienceqa_text_cot", "ScienceQA text-only human solution <think>", "qa", True, 15.0, 96, 0.6, 1.3, gen_scienceqa_text_cot, "derek-thomas/ScienceQA"),
    ("star_winners_clean", "Audited clean STaR plain-English <think> winners", "qa", True, 20.0, 0, 0.0, 1.5, gen_star_winners_clean, "slm-star-clean-v2"),
    ("chat_think_natural", "Natural everyday stereotypical chat <think>", "qa", True, 10.0, 0, 0.0, 1.0, gen_chat_think_natural, "slm-chat-think-v1"),
]


def run_held_source(spec, bench_8: np.ndarray, force: bool = False):
    key, name, how, chat, tgt_mb, held_n, sh_tr, sh_an, gen_fn, src = spec
    if held_n <= 0:
        return None
    meta_p = HELD_DIR / f"{key}.meta.json"
    out_p = HELD_DIR / f"{key}.txt"
    if not force and meta_p.exists() and out_p.exists():
        return json.loads(meta_p.read_text(encoding="utf-8"))
    t0 = time.time()
    docs, seen = [], set()
    f_bench = f_dup = 0
    for doc in gen_fn(True):
        dkeys = doc_dedup_keys(doc, how)
        if any(k in seen for k in dkeys):
            f_dup += 1
            continue
        ws = norm_words(doc)
        if len(ws) >= 8 and _any_in_sorted(_ngram_hashes(ws, 8), bench_8):
            f_bench += 1
            continue
        seen.update(dkeys)
        docs.append(doc)
        if len(docs) >= held_n:
            break
    if not docs:
        raise RuntimeError(f"HELD {key}: collected 0 docs!")
    with out_p.open("wb") as f:
        for d in docs:
            f.write(d.encode("utf-8") + b"\n<|endoftext|>\n")
    cnt = build_idx(out_p)
    meta = {
        "key": key, "name": name, "how": how, "file": f"../mix17/held/{key}.txt",
        "n_docs": cnt, "bytes": out_p.stat().st_size, "sha256": sha256_file(out_p),
        "filtered_bench": f_bench, "filtered_dup": f_dup, "source": src,
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[HELD]  {key:20s} n={cnt:3d} ({meta['bytes']/1e3:6.1f} KB) bench={f_bench} dup={f_dup} ({time.time()-t0:.1f}s)", flush=True)
    return meta


def run_train_source(spec, bench_8: np.ndarray, held_13: np.ndarray, held_exact: set, held_prompts: set,
                     force: bool = False):
    key, name, how, chat, tgt_mb, held_n, sh_tr, sh_an, gen_fn, src = spec
    meta_p = TRAIN_DIR / f"{key}-train.meta.json"
    out_p = TRAIN_DIR / f"{key}-train.txt"
    if not force and meta_p.exists() and out_p.exists():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        print(f"[SKIP]  {key:20s} already built: {m['n_docs']:,} docs, {m['bytes']/1e6:.1f} MB, {m['tokens_M']:.2f}M tok", flush=True)
        return m
    t0 = time.time()
    target_bytes = int(tgt_mb * 1_000_000)
    seen = set()
    n_docs = got_bytes = 0
    f_bench = f_held = f_dup = 0
    tmp_p = out_p.with_suffix(".txt.tmp")
    with tmp_p.open("wb") as tf:
        for doc in gen_fn(False):
            ex_h = hashlib.blake2b(doc.encode("utf-8"), digest_size=8).digest()
            if ex_h in held_exact:
                f_held += 1
                continue
            pk = prompt_key(doc)
            if pk is not None and pk in held_prompts:
                f_held += 1
                continue
            dkeys = doc_dedup_keys(doc, how)
            if any(k in seen for k in dkeys):
                f_dup += 1
                continue
            ws = norm_words(doc)
            if len(ws) >= 8 and _any_in_sorted(_ngram_hashes(ws, 8), bench_8):
                f_bench += 1
                continue
            if len(ws) >= 13 and _any_in_sorted(_ngram_hashes(ws, 13), held_13):
                f_held += 1
                continue
            seen.update(dkeys)
            blob = doc.encode("utf-8") + b"\n<|endoftext|>\n"
            tf.write(blob)
            got_bytes += len(blob)
            n_docs += 1
            if got_bytes >= target_bytes:
                break
    if n_docs == 0:
        tmp_p.unlink(missing_ok=True)
        raise RuntimeError(f"TRAIN {key}: collected 0 docs!")
    tmp_p.replace(out_p)
    cnt = build_idx(out_p)
    assert cnt == n_docs, f"{key}: idx {cnt} != {n_docs}"
    tstats = measure_tok_stats(out_p, n_docs)
    meta = {
        "key": key, "name": name, "how": how, "chat": chat,
        "file": f"../mix17/train/{key}-train.txt",
        "held_file": f"../mix17/held/{key}.txt" if held_n > 0 else None,
        "start": 0, "end": n_docs, "n_docs": n_docs, "bytes": got_bytes,
        "train_share": sh_tr, "anneal_share": sh_an,
        "sha256": sha256_file(out_p),
        "filtered_bench": f_bench, "filtered_held": f_held, "filtered_dup": f_dup,
        "source": src, **tstats,
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[TRAIN] {key:20s} docs={n_docs:7,d} {got_bytes/1e6:6.1f}MB {tstats['tokens_M']:6.2f}Mtok "
        f"tpt={tstats['tok_per_text']:6.1f} utf8={tstats['utf8_non_ascii_pct']:4.1f}% "
        f"drop(b8={f_bench},h13={f_held},dup={f_dup}) ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return meta


def assemble_manifests_and_audit(bench_8: np.ndarray, held_13: np.ndarray):
    print("\n=== Phase 3: Assembling self-contained mix17 manifests & running full audit ===", flush=True)
    metas = {}
    for spec in SPECS:
        key = spec[0]
        mp = TRAIN_DIR / f"{key}-train.meta.json"
        assert mp.exists(), f"Missing trained source meta: {mp}"
        metas[key] = json.loads(mp.read_text(encoding="utf-8"))

    def write_split(out_name: str, share_field: str, desc: str):
        parts = []
        for spec in SPECS:
            key = spec[0]
            m = metas[key]
            sh = float(m[share_field])
            if sh <= 0.0:
                continue
            p = {
                "name": m["name"],
                "file": m["file"],
                "start": 0,
                "end": m["n_docs"],
                "how": m["how"],
                "share": round(sh, 4),
                "tok_per_text": m["tok_per_text"],
                "tok_per_text_full": m["tok_per_text_full"],
                "ans_tok_per_text": m["ans_tok_per_text"],
                "tokens_M": m["tokens_M"],
                "sha256": m["sha256"],
                "filtered_bench": m["filtered_bench"],
                "filtered_held": m["filtered_held"],
                "source": m["source"],
            }
            if m["chat"]:
                p["chat"] = True
            if m.get("think_tok_med"):
                p["think_tok_med"] = m["think_tok_med"]
            parts.append(p)
        tot_sh = round(sum(p["share"] for p in parts), 4)
        diff = round(100.0 - tot_sh, 4)
        if abs(diff) > 1e-6:
            parts[0]["share"] = round(parts[0]["share"] + diff, 4)
            tot_sh = round(sum(p["share"] for p in parts), 4)
        assert abs(tot_sh - 100.0) < 1e-6, (out_name, tot_sh)
        obj = {
            "format": desc,
            "raw_utf8": True,
            "total_share": tot_sh,
            "tokenizer_words": "runs/diag/words/16384-mix10b.txt",
            "parts": parts,
        }
        out_p = MIX_DIR / out_name
        out_p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        return out_p, obj

    tr_p, tr_obj = write_split(
        "mix17-train.json", "train_share",
        "mix17 Stage-1/2a self-contained raw-UTF-8 corpus (D296): restored sources + scaled-up prose/chat/QA/CoT, legacy filters dropped, raised length & 512-tok <think> caps, zero cross-references to old mixes",
    )
    an_p, an_obj = write_split(
        "mix17-anneal.json", "anneal_share",
        "mix17 Stage-2c self-contained raw-UTF-8 anneal corpus (D296): HQ/long-context + plain-English <think> CoT (<=512 tok) + audited STaR/chat-think, zero cross-references to old mixes",
    )

    # Held manifest (ONLY ../mix17/held/... paths!)
    held_map = {
        "valid_adult": {"file": "../mix17/held/valid-adult.txt", "how": "page"},
    }
    for spec in SPECS:
        key, _, how, _, _, held_n, *_ = spec
        if held_n > 0:
            hp = HELD_DIR / f"{key}.txt"
            assert hp.exists(), f"Missing held file: {hp}"
            held_map[key] = {"file": f"../mix17/held/{key}.txt", "how": how}
    held_p = MIX_DIR / "mix17-held.json"
    held_p.write_text(json.dumps(held_map, indent=2) + "\n", encoding="utf-8")

    # Symlink data/mix/mix17-valid.txt -> ../mix17/held/valid-adult.txt (ZERO cross-ref to old mixes!)
    for suffix in ("", ".idx.npy"):
        link_p = MIX_DIR / f"mix17-valid.txt{suffix}"
        if link_p.is_symlink() or link_p.exists():
            link_p.unlink()
        os.symlink(f"../mix17/held/valid-adult.txt{suffix}", link_p)

    # Save master manifest inside data/mix17/manifest.json
    tot_bytes = sum(m["bytes"] for m in metas.values())
    tot_docs = sum(m["n_docs"] for m in metas.values())
    tot_mtok = round(sum(m["tokens_M"] for m in metas.values()), 2)
    master = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_utf8": True,
        "n_sources": len(metas),
        "total_docs": tot_docs,
        "total_gb": round(tot_bytes / (1024 ** 3), 3),
        "total_mb": round(tot_bytes / 1e6, 1),
        "total_tokens_M": tot_mtok,
        "bench_8grams": int(len(bench_8)),
        "held_13grams": int(len(held_13)),
        "sources": [metas[s[0]] for s in SPECS],
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")

    # --- MANDATORY SELF-CONTAINED + DECONTAM + CORPUS + WIKISHEETS AUDIT ---
    mix17_resolved = OUT_ROOT.resolve()
    old_ref_re = re.compile(r"mix(?:[1-9]|1[0-6])(?!\d)")
    for mp in (tr_p, an_p, held_p):
        txt = mp.read_text(encoding="utf-8")
        d = json.loads(txt)
        entries = d["parts"] if "parts" in d else d.values()
        for e in entries:
            rel_f = e["file"]
            assert not old_ref_re.search(rel_f), f"Old mix path reference in {mp}: {rel_f}"
            fp = (MIX_DIR / rel_f).resolve()
            assert fp.exists(), f"Missing referenced file {fp}"
            assert str(fp).startswith(str(mix17_resolved) + os.sep), f"File escapes data/mix17/: {fp}"
    assert str((MIX_DIR / "mix17-valid.txt").resolve()).startswith(str(mix17_resolved) + os.sep)

    c_tr = Corpus(str(tr_p))
    c_an = Corpus(str(an_p))
    assert c_tr.raw_utf8 and c_an.raw_utf8
    ws_obj = WikiSheets.from_corpus(c_tr, TOK)
    assert ws_obj is not None and len(ws_obj) > 1000, "WikiSheets failed to load from mix17!"

    # Random post-write D105 + held13 + raw-UTF-8 check across all 63 sources
    rng = random.Random(20261211)
    b8_hits = h13_hits = utf8_seen = checked = 0
    for spec in SPECS:
        key = spec[0]
        c = Corpus(str(TRAIN_DIR / f"{key}-train.txt"), raw_utf8=True)
        n = len(c)
        for i in rng.sample(range(n), min(n, 80)):
            d = c[i]
            checked += 1
            if not d.isascii():
                utf8_seen += 1
            ws = norm_words(d)
            if len(ws) >= 8 and _any_in_sorted(_ngram_hashes(ws, 8), bench_8):
                b8_hits += 1
            if len(ws) >= 13 and _any_in_sorted(_ngram_hashes(ws, 13), held_13):
                h13_hits += 1

    print(
        f"\n=== MIX17 COMPLETE & AUDITED ===\n"
        f"  Sources:     {len(metas)} (train={len(tr_obj['parts'])}, anneal={len(an_obj['parts'])}, held={len(held_map)})\n"
        f"  Total docs:  {tot_docs:,} | Raw size: {tot_bytes/1e6:.1f} MB ({tot_bytes/(1024**3):.2f} GB) | Unique tokens: {tot_mtok:.1f}M\n"
        f"  Corpus lens: mix17-train={len(c_tr):,} | mix17-anneal={len(c_an):,} | WikiSheets={len(ws_obj):,}\n"
        f"  Self-cont:   PASS (0 references outside data/mix17/)\n"
        f"  Post-audit:  checked={checked:,} docs | bench8={b8_hits} | held13={h13_hits} | raw_utf8_non_ascii={utf8_seen}/{checked} ({100*utf8_seen/max(1,checked):.1f}%)",
        flush=True,
    )
    assert b8_hits == 0 and h13_hits == 0, f"Post-audit leak! bench8={b8_hits}, held13={h13_hits}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("all", "held", "train", "manifest"), default="all")
    ap.add_argument("--jobs", type=int, default=3, help="Parallel worker threads for Phase 1/2 (keep <=4 for 15GB RAM)")
    ap.add_argument("--only", default="", help="Comma-separated subset of source keys to run")
    ap.add_argument("--force", action="store_true", help="Rebuild even if .meta.json already exists")
    args = ap.parse_args()

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    HELD_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Copy valid-adult.txt into data/mix17/held/valid-adult.txt so apples-to-apples valid bpc survives cleanup!
    va_dst = HELD_DIR / "valid-adult.txt"
    if not va_dst.exists():
        va_src = ROOT / "data" / "mix10b-src" / "held" / "valid-adult.txt"
        assert va_src.exists(), f"Missing {va_src}"
        shutil.copy2(va_src, va_dst)
        build_idx(va_dst)
        print(f"[HELD] Copied valid-adult.txt into {va_dst} ({va_dst.stat().st_size/1e3:.1f} KB)", flush=True)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    sel_specs = [s for s in SPECS if (not only_set or s[0] in only_set)]

    bench_8 = build_or_load_bench8()

    if args.phase in ("all", "held"):
        print(f"\n=== Phase 1: Building held-out splits ({len(sel_specs)} specs, jobs={args.jobs}) ===", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            futs = {ex.submit(run_held_source, sp, bench_8, args.force): sp[0] for sp in sel_specs}
            for fut in concurrent.futures.as_completed(futs):
                key = futs[fut]
                fut.result()

    held_13, held_exact, held_prompts = build_held13_from_dir(HELD_DIR)

    if args.phase in ("all", "train"):
        print(f"\n=== Phase 2: Building training splits ({len(sel_specs)} specs, jobs={args.jobs}) ===", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            futs = {
                ex.submit(run_train_source, sp, bench_8, held_13, held_exact, held_prompts, args.force): sp[0]
                for sp in sel_specs
            }
            for fut in concurrent.futures.as_completed(futs):
                key = futs[fut]
                fut.result()
        gc.collect()

    if args.phase in ("all", "manifest"):
        assemble_manifests_and_audit(bench_8, held_13)


if __name__ == "__main__":
    main()
