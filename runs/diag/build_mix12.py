#!/usr/bin/env python3
"""Pull, clean, and decontaminate real-human chat/QA + concise native-<think> CoT datasets
from HuggingFace into data/mix12-src/ for mix12-adult (D286).

Strict guarantees:
  - D105: ZERO 8-gram overlap with ALL data/bench/* + data/puzzles/raw/{folio_v2_validation,rs_dev}.jsonl.
  - ZERO 13-gram overlap with mix11-valid.txt and all mix11 held-out validation splits.
  - Clean ASCII normalization, English-only, non-code, non-refusal, non-boilerplate.
  - Exact SLM turn formatting (<|user|> / <|reply|> / <|endoftext|>) + explicit <|think|>...<|/think|>
    for native CoT sources (parsed directly by slm/stories.py).
"""
import hashlib
import html
import io
import json
import os
import random
import re
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path("/home/lucas/agents/slm")
OUT_DIR = ROOT / "data" / "mix12-src"
HELD_DIR = OUT_DIR / "held"
CACHE_DIR = ROOT / "build" / "hf_mix12_parquet_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HELD_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "build" / "wt-think-v12"))
from slm.tok import Vocab

WORDS_16K = ROOT / "runs" / "diag" / "words" / "16384-mix10b.txt"
TOK = Vocab(WORDS_16K.read_text().splitlines() + ["->"])

# --- Text normalization & quality filters ---
_ASCII_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2026": "...",
    "\u00a0": " ", "\u200b": "", "\ufeff": "", "\u2022": "-",
    "\u00d7": "x", "\u00f7": "/", "\u2264": "<=", "\u2265": ">=",
    "\u2260": "!=", "\u2248": "~=", "\u00b0": " degrees",
})

_WORD_RE = re.compile(r"[a-z0-9]+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MULTI_SP_RE = re.compile(r"[ \t]{2,}")

_BAD_BOILERPLATE = re.compile(
    r"(?i)\b("
    r"as an ai\b|as a large language model|as an artificial intelligence|"
    r"i cannot fulfill this request|i'm sorry,? (?:but )?i cannot|i apologize,? (?:but )?i cannot|"
    r"how can i help you today\?|how can i assist you today\?|"
    r"how may i assist you today\?|i don't have access to real-time|"
    r"my knowledge cutoff|openai|chatgpt|claude|anthropic"
    r")"
)

_CODE_HEAVY = re.compile(
    r"(```|</?(?:div|span|script|style|table|tr|td|pre|code)\b|"
    r"\b(?:def |class |import |from .+ import |function\s*\(|const |let |var |#include|public static void|SELECT .+ FROM)\b)"
)

_LATEX_HEAVY = re.compile(r"(\\begin\{|\\end\{|\\frac\{|\\sqrt\{|\\sum_|\\int_|\\mathbb|\\mathbf)")

_SE_CODE_SITES = frozenset({
    "stackoverflow", "codereview", "serverfault", "superuser", "askubuntu",
    "unix", "dba", "softwareengineering", "gamedev", "salesforce", "wordpress",
    "tex", "drupal", "magento", "sharepoint", "gis", "android", "apple",
    "webmasters", "webapplications", "security", "networkengineering",
    "reverseengineering", "datascience", "ai", "stats", "cs", "cstheory",
    "crypto", "ethereum", "bitcoin", "solana", "blender", "vi", "emacs",
    "raspberrypi", "arduino", "mathematica", "scicomp", "dsp", "quant",
    "devops", "sqa", "civicrm", "craftcms", "expressionengine", "joomla",
    "sitecore", "tridion", "elementaryos", "tor", "softwarerecs", "hardwarerecs",
    "meta", "stackapps", "area51",
})


def norm_words(s):
    return _WORD_RE.findall(s.lower())


def clean_text(s, strip_html=False, strip_latex=False):
    if not isinstance(s, str):
        return None
    if strip_html:
        if "<code>" in s or "<pre>" in s:
            return None
        s = _HTML_TAG_RE.sub(" ", html.unescape(s))
    s = s.translate(_ASCII_MAP)
    if not s.strip():
        return None
    # Reject non-English / heavy non-ASCII
    non_ascii = sum(1 for ch in s if ord(ch) > 126 and ch not in "\n\r\t")
    if non_ascii > max(3, int(0.012 * len(s))):
        return None
    s = "".join(ch if (32 <= ord(ch) <= 126 or ch == "\n") else " " for ch in s)
    if strip_latex:
        s = re.sub(r"\\boxed\{([^{}]+)\}", r"\1", s)
        s = s.replace("\\$", "$").replace("\\%", "%").replace("\\times", "x").replace("\\cdot", "*")
        s = re.sub(r"\$([^$\n]{1,40})\$", r"\1", s)
        if _LATEX_HEAVY.search(s):
            return None
    if _CODE_HEAVY.search(s):
        return None
    # Reject heavy URL dumps
    if s.count("http://") + s.count("https://") >= 2:
        return None
    s = s.replace("<|endoftext|>", "").replace("<|reply|>", "").replace("<|user|>", "")
    s = s.replace("<|think|>", "").replace("<|/think|>", "")
    s = "\n".join(_MULTI_SP_RE.sub(" ", ln).strip() for ln in s.splitlines())
    s = _MULTI_NL_RE.sub("\n\n", s).strip()
    if not s:
        return None
    # Reject docs that are mostly non-letters (tables, raw numbers)
    n_alpha = sum(1 for ch in s if ch.isalpha())
    if n_alpha < 0.45 * len(s):
        return None
    return s


def looks_english(s):
    ws = set(norm_words(s[:600]))
    if len(ws) < 4:
        return False
    common = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "for", "on", "with", "that", "this", "it", "be", "and", "or", "you", "i", "my", "we", "can", "how", "what", "why"}
    return len(ws & common) >= 2


# --- Memory-safe 64-bit rolling-hash decontamination index (< 200 MB RAM total!) ---
_BASE_U64 = np.uint64(1315423911)
_WORD_H_CACHE = {}


def _words_to_u64(ws):
    arr = np.empty(len(ws), dtype=np.uint64)
    c = _WORD_H_CACHE
    for i, w in enumerate(ws):
        hv = c.get(w)
        if hv is None:
            # Stable 64-bit word hash via two independent CRCs (zero Python blake2 overhead)
            b = w.encode("ascii", "ignore")
            hv = (zlib.crc32(b) << 32) | zlib.adler32(b) | 1
            if len(c) < 250_000:
                c[w] = hv
        arr[i] = hv
    return arr


def _ngram_hashes(ws, n):
    nw = len(ws)
    if nw < n:
        return np.empty(0, dtype=np.uint64)
    a = _words_to_u64(ws)
    # Vectorized rolling polynomial hash over window n using uint64 wraparound
    with np.errstate(over="ignore"):
        h = a[:nw - n + 1].copy()
        for k in range(1, n):
            h = h * _BASE_U64 + a[k:nw - n + 1 + k]
    return h


def build_decontam():
    t0 = time.time()
    b_chunks = []
    h_chunks = []

    def add_chunks(text, n, target):
        ws = norm_words(text)
        if len(ws) >= n:
            target.append(_ngram_hashes(ws, n))

    # 1. All D105 benchmark files + puzzle val/dev (8-gram)
    bench_files = list((ROOT / "data" / "bench").rglob("*"))
    bench_files += [
        ROOT / "data" / "puzzles" / "raw" / "folio_v2_validation.jsonl",
        ROOT / "data" / "puzzles" / "raw" / "rs_dev.jsonl",
    ]
    for fp in bench_files:
        if not fp.is_file() or fp.suffix in (".npy", ".pt", ".gz"):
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
                    add_chunks(" ".join(str(v) for v in obj.values()), 8, b_chunks)
                except Exception:
                    add_chunks(ln, 8, b_chunks)
        else:
            add_chunks(txt, 8, b_chunks)

    bench_8 = np.unique(np.concatenate(b_chunks)) if b_chunks else np.empty(0, dtype=np.uint64)
    del b_chunks

    # 2. Held-out validation files (13-gram)
    held_files = [ROOT / "data" / "mix" / "mix11-valid.txt"]
    held_files += list((ROOT / "data" / "mix11-src" / "held").glob("*.txt"))
    held_json = ROOT / "data" / "mix" / "mix11-held.json"
    if held_json.exists():
        hd = json.loads(held_json.read_text())
        for meta in hd.values():
            fp = (held_json.parent / meta["file"]).resolve()
            if fp.exists():
                held_files.append(fp)
    seen_hp = set()
    for fp in held_files:
        sp = str(fp.resolve())
        if sp in seen_hp or not fp.exists():
            continue
        seen_hp.add(sp)
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for doc in txt.split("<|endoftext|>"):
            add_chunks(doc, 13, h_chunks)
        if len(h_chunks) > 4000:
            h_chunks = [np.unique(np.concatenate(h_chunks))]

    held_13 = np.unique(np.concatenate(h_chunks)) if h_chunks else np.empty(0, dtype=np.uint64)
    del h_chunks
    mem_mb = (bench_8.nbytes + held_13.nbytes) / (1024 * 1024)
    print(f"[decontam] indexed {len(bench_8):,} bench 8-grams + {len(held_13):,} held 13-grams ({mem_mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return bench_8, held_13


def _any_in_sorted(needles, haystack):
    if len(needles) == 0 or len(haystack) == 0:
        return False
    idx = np.searchsorted(haystack, needles)
    ok = idx < len(haystack)
    return bool(np.any(haystack[idx[ok]] == needles[ok]))


def is_contaminated(text, bench_8, held_13):
    ws = norm_words(text)
    nw = len(ws)
    if nw >= 8 and _any_in_sorted(_ngram_hashes(ws, 8), bench_8):
        return "bench"
    if nw >= 13 and _any_in_sorted(_ngram_hashes(ws, 13), held_13):
        return "held"
    return None


def iter_parquet_rows(fp, columns, batch_size=4096):
    pf = pq.ParquetFile(fp)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        cols = [batch.column(i).to_pylist() for i in range(len(columns))]
        yield from zip(*cols)


def download_parquet(url, local_name):
    dst = CACHE_DIR / local_name
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    tmp = dst.with_suffix(".tmp")
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    with tmp.open("wb") as fh:
        for chunk in r.iter_content(chunk_size=1 << 20):
            if chunk:
                fh.write(chunk)
    tmp.replace(dst)
    return dst


def get_parquet_urls(repo, cfg, split):
    r = requests.get(f"https://huggingface.co/api/datasets/{repo}/parquet", timeout=20)
    r.raise_for_status()
    return r.json()[cfg][split]


def format_dialogue(turns):
    """turns: list of (user_str, asst_str) -> SLM multi-turn format."""
    parts = []
    for i, (u, a) in enumerate(turns):
        if i == 0:
            parts.append(f"{u}\n<|reply|>\n{a}")
        else:
            parts.append(f"<|user|>\n{u}\n<|reply|>\n{a}")
    return "\n".join(parts)


def collect_source(key, name, how, source_repo, gen_fn, target_bytes, bench_8, held_13, global_seen, n_held=96):
    t0 = time.time()
    stats = defaultdict(int)
    docs = []
    cur_bytes = 0
    # Reserve space for held docs too
    goal_bytes = target_bytes + n_held * 1200

    for raw_doc in gen_fn():
        stats["seen"] += 1
        if not raw_doc or len(raw_doc) < 60 or len(raw_doc) > 4500:
            stats["len"] += 1
            continue
        if _BAD_BOILERPLATE.search(raw_doc):
            stats["boilerplate"] += 1
            continue
        if not looks_english(raw_doc):
            stats["lang"] += 1
            continue
        h = hashlib.blake2b(norm_words(raw_doc[:400]).__repr__().encode(), digest_size=8).digest()
        if h in global_seen:
            stats["dup"] += 1
            continue
        c = is_contaminated(raw_doc, bench_8, held_13)
        if c:
            stats[f"filt_{c}"] += 1
            continue
        global_seen.add(h)
        docs.append(raw_doc)
        cur_bytes += len(raw_doc.encode("utf-8")) + 15
        if cur_bytes >= goal_bytes:
            break

    rng = random.Random(hashlib.sha256(key.encode()).hexdigest())
    rng.shuffle(docs)
    held_docs = docs[:min(n_held, max(16, len(docs) // 20))]
    train_docs = docs[len(held_docs):]

    train_path = OUT_DIR / f"{key}-train.txt"
    held_path = HELD_DIR / f"{key}.txt"
    train_txt = "".join(d + "\n<|endoftext|>\n" for d in train_docs)
    held_txt = "".join(d + "\n<|endoftext|>\n" for d in held_docs)
    train_path.write_text(train_txt, encoding="utf-8")
    held_path.write_text(held_txt, encoding="utf-8")

    # Estimate tokens_M accurately on a random sample of 400 docs
    samp = train_docs[:400] if len(train_docs) <= 400 else rng.sample(train_docs, 400)
    tok_per_doc = sum(len(TOK.enc(d)) for d in samp) / max(1, len(samp))
    tokens_m = round(len(train_docs) * tok_per_doc / 1e6, 2)
    n_bytes = train_path.stat().st_size
    sha = hashlib.sha256(train_path.read_bytes()).hexdigest()

    print(
        f"[{key:18s}] train={len(train_docs):6d} docs ({n_bytes/1e6:5.1f} MB, {tokens_m:5.2f}M tok, {tok_per_doc:5.1f} t/doc) "
        f"held={len(held_docs)} | filt bench={stats['filt_bench']} held={stats['filt_held']} dup={stats['dup']} boil={stats['boilerplate']} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "key": key,
        "name": name,
        "file": f"../mix12-src/{key}-train.txt",
        "held_file": f"../mix12-src/held/{key}.txt",
        "how": how,
        "source": source_repo,
        "start": 0,
        "end": len(train_docs),
        "held_docs": len(held_docs),
        "bytes": n_bytes,
        "tok_per_text": round(tok_per_doc, 1),
        "tokens_M": tokens_m,
        "sha256": sha,
        "filtered_bench": stats["filt_bench"],
        "filtered_held": stats["filt_held"],
        "filtered_dup": stats["dup"],
        "filtered_boilerplate": stats["boilerplate"],
    }


# --- Source generators (streaming via iter_parquet_rows for low peak RAM) ---
def gen_wildchat():
    urls = get_parquet_urls("allenai/WildChat-1M", "default", "train")
    for si in [0, 3, 6, 9]:
        if si >= len(urls):
            break
        fp = download_parquet(urls[si], f"wildchat_{si}.parquet")
        for lang, tox, red, conv in iter_parquet_rows(fp, ["language", "toxic", "redacted", "conversation"]):
            if lang != "English" or tox or red or not conv:
                continue
            turns = []
            i = 0
            while i + 1 < len(conv) and len(turns) < 4:
                m0, m1 = conv[i], conv[i + 1]
                if m0.get("role") == "user" and m1.get("role") == "assistant":
                    u = clean_text(m0.get("content", ""))
                    a = clean_text(m1.get("content", ""))
                    if u and a and 10 <= len(u) <= 1200 and 25 <= len(a) <= 2200:
                        turns.append((u, a))
                        i += 2
                        continue
                break
            if turns:
                yield format_dialogue(turns)


def gen_arena():
    urls = get_parquet_urls("lmarena-ai/arena-human-preference-55k", "default", "train")
    fp = download_parquet(urls[0], "arena_55k_0.parquet")
    for pr_s, ra_s, rb_s, wa, wb in iter_parquet_rows(fp, ["prompt", "response_a", "response_b", "winner_model_a", "winner_model_b"]):
        if wa == 1:
            win_s = ra_s
        elif wb == 1:
            win_s = rb_s
        else:
            continue
        try:
            ps = json.loads(pr_s)
            rs = json.loads(win_s)
        except Exception:
            continue
        if not isinstance(ps, list) or not isinstance(rs, list) or len(ps) != len(rs):
            continue
        turns = []
        ok = True
        for u_raw, a_raw in zip(ps[:4], rs[:4]):
            u = clean_text(u_raw)
            a = clean_text(a_raw)
            if not u or not a or not (8 <= len(u) <= 1200) or not (20 <= len(a) <= 2400):
                ok = False
                break
            turns.append((u, a))
        if ok and turns:
            yield format_dialogue(turns)


def gen_helpsteer3():
    urls = get_parquet_urls("nvidia/HelpSteer3", "preference", "train")
    fp = download_parquet(urls[0], "helpsteer3_pref_0.parquet")
    for dom, ctx, r1, r2, pref in iter_parquet_rows(fp, ["domain", "context", "response1", "response2", "overall_preference"]):
        if dom not in ("general", "stem") or not ctx or pref is None or pref == 0:
            continue
        win = r1 if pref < 0 else r2
        turns = []
        ok = True
        i = 0
        while i + 1 < len(ctx) and len(turns) < 3:
            if ctx[i].get("role") == "user" and ctx[i + 1].get("role") == "assistant":
                u = clean_text(ctx[i].get("content", ""))
                a = clean_text(ctx[i + 1].get("content", ""))
                if not u or not a or len(u) > 1200 or len(a) > 2000:
                    ok = False
                    break
                turns.append((u, a))
                i += 2
            else:
                ok = False
                break
        if not ok or i != len(ctx) - 1 or ctx[-1].get("role") != "user":
            continue
        u_last = clean_text(ctx[-1].get("content", ""))
        a_last = clean_text(win)
        if not u_last or not a_last or not (10 <= len(u_last) <= 1200) or not (25 <= len(a_last) <= 2400):
            continue
        turns.append((u_last, a_last))
        yield format_dialogue(turns)


def gen_oasst1():
    urls = get_parquet_urls("OpenAssistant/oasst1", "default", "train")
    fp = download_parquet(urls[0], "oasst1_0.parquet")
    by_id = {}
    children = defaultdict(list)
    roots = []
    for mid, pid, txt, role, lang, dele, rank, synth, rev in iter_parquet_rows(
        fp, ["message_id", "parent_id", "text", "role", "lang", "deleted", "rank", "synthetic", "review_result"]
    ):
        if lang != "en" or dele or synth or rev is False:
            continue
        rec = (mid, pid, txt, role, 999 if rank is None else rank)
        by_id[mid] = rec
        if pid is None:
            if role == "prompter":
                roots.append(mid)
        else:
            children[pid].append(rec)

    for rid in roots:
        turns = []
        cur = by_id[rid]
        while cur and len(turns) < 4:
            u_txt = clean_text(cur[2])
            if not u_txt or len(u_txt) > 1200:
                break
            asst_kids = [k for k in children.get(cur[0], []) if k[3] == "assistant"]
            if not asst_kids:
                break
            asst_kids.sort(key=lambda x: x[4])
            best_a = asst_kids[0]
            a_txt = clean_text(best_a[2])
            if not a_txt or not (20 <= len(a_txt) <= 2400):
                break
            turns.append((u_txt, a_txt))
            next_u = [k for k in children.get(best_a[0], []) if k[3] == "prompter"]
            if not next_u:
                break
            next_u.sort(key=lambda x: x[4])
            cur = next_u[0]
        if turns:
            yield format_dialogue(turns)


def gen_stackexchange():
    urls = get_parquet_urls("HuggingFaceH4/stack-exchange-preferences", "default", "train")
    step = max(1, len(urls) // 24)
    shard_idxs = list(range(0, len(urls), step))[:24]
    for si in shard_idxs:
        fp = download_parquet(urls[si], f"se_{si}.parquet")
        for q_raw, ans_list, meta in iter_parquet_rows(fp, ["question", "answers", "metadata"]):
            if not ans_list or not meta:
                continue
            url0 = str(meta[0] if isinstance(meta, list) and meta else "")
            m_site = re.search(r"https?://([^./]+)(?:\.([^./]+))?\.", url0)
            if not m_site:
                continue
            sub1 = (m_site.group(1) or "").lower()
            sub2 = (m_site.group(2) or "").lower()
            if sub1 in _SE_CODE_SITES or sub2 == "meta" or "stackoverflow" in url0 or "serverfault" in url0 or "superuser" in url0:
                continue
            q = clean_text(q_raw, strip_html=True)
            if not q or not (30 <= len(q) <= 1200):
                continue
            best = max(ans_list, key=lambda x: (1 if x.get("selected") else 0, x.get("pm_score") or 0))
            if (best.get("pm_score") or 0) < 2:
                continue
            a = clean_text(best.get("text", ""), strip_html=True)
            if not a or not (40 <= len(a) <= 2400):
                continue
            yield format_dialogue([(q, a)])


def gen_r1_distill_concise():
    urls = get_parquet_urls("ServiceNow-AI/R1-Distill-SFT", "v0", "train")
    for si, url in enumerate(urls):
        fp = download_parquet(url, f"r1_distill_v0_{si}.parquet")
        for prob, resp in iter_parquet_rows(fp, ["problem", "reannotated_assistant_content"]):
            if not prob or not resp:
                continue
            m = re.search(r"<think>(.*?)</think>(.*)", resp, re.S)
            if not m:
                continue
            q = clean_text(prob, strip_latex=True)
            th = clean_text(m.group(1), strip_latex=True)
            a = clean_text(m.group(2), strip_latex=True)
            if not q or not th or not a:
                continue
            if not (20 <= len(q) <= 900) or not (40 <= len(th) <= 750) or not (10 <= len(a) <= 1000):
                continue
            yield format_dialogue([(q, f"<|think|>\n{th}\n<|/think|>\n{a}")])


def gen_smoltalk2_if_think():
    urls = get_parquet_urls("HuggingFaceTB/smoltalk2", "SFT", "multi_turn_reasoning_if_think")
    for si, url in enumerate(urls):
        fp = download_parquet(url, f"st2_if_think_{si}.parquet")
        for (msgs,) in iter_parquet_rows(fp, ["messages"]):
            if not msgs:
                continue
            turns = []
            i = 0
            while i + 1 < len(msgs) and len(turns) < 3:
                m0, m1 = msgs[i], msgs[i + 1]
                if m0.get("role") == "user" and m1.get("role") == "assistant":
                    u = clean_text(m0.get("content", ""))
                    raw_a = m1.get("content", "")
                    mt = re.search(r"<think>(.*?)</think>(.*)", raw_a, re.S)
                    if not u or not mt or len(u) > 1200:
                        break
                    th = clean_text(mt.group(1))
                    a = clean_text(mt.group(2))
                    if not th or not a or not (40 <= len(th) <= 950) or not (25 <= len(a) <= 1800):
                        break
                    turns.append((u, f"<|think|>\n{th}\n<|/think|>\n{a}"))
                    i += 2
                    continue
                break
            if turns:
                yield format_dialogue(turns)


def main():
    t_all = time.time()
    bench_8, held_13 = build_decontam()
    global_seen = set()

    specs = [
        ("wildchat", "WildChat-1M organic human chat", "qa", "allenai/WildChat-1M", gen_wildchat, 35_000_000),
        ("arena_pref", "Chatbot Arena human-preferred chat", "qa", "lmarena-ai/arena-human-preference-55k", gen_arena, 20_000_000),
        ("helpsteer3", "HelpSteer3 human-preferred general/STEM", "qa", "nvidia/HelpSteer3", gen_helpsteer3, 18_000_000),
        ("oasst1", "OASST1 100% human-written assistant", "qa", "OpenAssistant/oasst1", gen_oasst1, 10_000_000),
        ("stackexchange", "StackExchange non-code human Q&A", "qa", "HuggingFaceH4/stack-exchange-preferences", gen_stackexchange, 35_000_000),
        ("r1_distill_cot", "R1-Distill concise <think> reasoning", "qa", "ServiceNow-AI/R1-Distill-SFT", gen_r1_distill_concise, 15_000_000),
        ("if_think_cot", "SmolTalk2 concise <think> instruction planning", "qa", "HuggingFaceTB/smoltalk2", gen_smoltalk2_if_think, 10_000_000),
    ]

    results = []
    for key, name, how, repo, fn, tgt_b in specs:
        res = collect_source(key, name, how, repo, fn, tgt_b, bench_8, held_13, global_seen)
        results.append(res)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_new_mb": round(sum(r["bytes"] for r in results) / 1e6, 2),
        "total_new_tokens_M": round(sum(r["tokens_M"] for r in results), 2),
        "bench_8grams_indexed": len(bench_8),
        "held_13grams_indexed": len(held_13),
        "sources": results,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== MIX12-SRC DONE in {time.time()-t_all:.1f}s: {manifest['total_new_mb']} MB, {manifest['total_new_tokens_M']}M tokens across {len(results)} sources ===", flush=True)


if __name__ == "__main__":
    main()
