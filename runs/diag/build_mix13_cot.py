#!/usr/bin/env python3
"""Pull, clean, and decontaminate compact plain-English <think> reasoning datasets
from HuggingFace into data/mix13-cot-src/ for general natural-language thinking (D288).

Design goals:
  - Unified, concise plain-English <think> style (15-115 tokens, ~45-480 chars): fits easily
    inside our 512-token KV window alongside 200-350 token reading/logic passages.
  - Zero prompt-template leakage: strips synthetic CoT prompt suffixes ("Let's think step by step",
    "Give a stream of consciousness", "Chain of thought:", etc.) so the model learns when to
    trigger <think> autonomously on real questions.
  - Crisp, non-duplicated final answers (no "**Solution:**" essay walls).
  - Strict D105 decontamination: ZERO 8-gram overlap with ALL data/bench/* (including MuSR,
    QuALITY, bAbI, Boxes, CLUTRR, MCTest, ProofWriter, StepGame) + folio_v2_validation + rs_dev,
    and ZERO 13-gram overlap with mix11/mix12 held-out validation splits.
"""
import hashlib
import html
import io
import json
import random
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path("/home/lucas/agents/slm")
OUT_DIR = ROOT / "data" / "mix13-cot-src"
HELD_DIR = OUT_DIR / "held"
CACHE_DIR = ROOT / "build" / "hf_mix13_cot_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HELD_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "build" / "wt-main"))
from slm.tok import Vocab

WORDS_16K = ROOT / "runs" / "diag" / "words" / "16384-mix10b.txt"
TOK = Vocab(WORDS_16K.read_text().splitlines() + ["->"])

# --- Text normalization & hygiene ---
_ASCII_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2026": "...",
    "\u00a0": " ", "\u200b": "", "\ufeff": "", "\u2022": "-",
    "\u00d7": "x", "\u00f7": "/", "\u2264": "<=", "\u2265": ">=",
    "\u2260": "!=", "\u2248": "~=", "\u00b0": " degrees",
})

_WORD_RE = re.compile(r"[a-z0-9]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MULTI_SP_RE = re.compile(r"[ \t]{2,}")
_CALC_MARK_RE = re.compile(r"<<[^<>]{1,64}>>")
_LATEX_HEAVY = re.compile(r"(\\begin\{|\\end\{|\\frac\{|\\sqrt\{|\\sum_|\\int_|\\mathbb|\\mathbf)")
_CODE_HEAVY = re.compile(
    r"(```|</?(?:div|span|script|style|table|tr|td|pre|code)\b|"
    r"\b(?:def |class |import |from .+ import |function\s*\(|#include|public static void|SELECT .+ FROM)\b)"
)
_BAD_BOILERPLATE = re.compile(
    r"(?i)\b(as an ai\b|as a large language model|as an artificial intelligence|"
    r"i cannot fulfill this request|how can i help you today\?|openai|chatgpt|claude|anthropic)\b"
)

# Strip FLAN/CoT-Collection meta-prompt boilerplate so prompts look like real user questions
_COT_PROMPT_STRIP = [
    re.compile(r"(?i)^(?:give a stream of consciousness and then the final answer\.?|let'?s think (?:now!|step by step\.?)|explain your reasoning first\.?|think step[- ]by[- ]step\.?)\s*"),
    re.compile(r"(?i)\s*(?:given the above question,?\s*)?(?:please\s+)?(?:your\s+)?(?:answer with reasoning first!?|give (?:a )?(?:stream of consciousness|chain of thought|explanation|rationale)[^.\n]*[.!:?]?|let'?s think[^.\n]*[.!:?]?|step[- ]by[- ]step reasoning:?|chain of thought(?: and solution)?[^:\n]*:?|chain[- ]of[- ]thought:?|answer should be[^.\n]*\.?)\s*$"),
]


def norm_words(s):
    return _WORD_RE.findall(s.lower())


def clean_text(s, strip_latex=True):
    if not isinstance(s, str):
        return None
    s = html.unescape(s).translate(_ASCII_MAP)
    s = re.sub(r"(?i)<br\s*/?>", "\n", s)
    s = s.replace("\\n", "\n")
    if not s.strip():
        return None
    non_ascii = sum(1 for ch in s if ord(ch) > 126 and ch not in "\n\r\t")
    if non_ascii > max(3, int(0.015 * len(s))):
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
    if s.count("http://") + s.count("https://") >= 2:
        return None
    for tok_s in ("<|endoftext|>", "<|reply|>", "<|user|>", "<|think|>", "<|/think|>", "<think>", "</think>"):
        s = s.replace(tok_s, "")
    s = "\n".join(_MULTI_SP_RE.sub(" ", ln).strip() for ln in s.splitlines())
    s = _MULTI_NL_RE.sub("\n\n", s).strip()
    if not s:
        return None
    return s


def strip_cot_prompt_meta(q):
    for pat in _COT_PROMPT_STRIP:
        q = pat.sub("", q).strip()
    return q


def looks_english(s):
    ws = set(norm_words(s[:600]))
    if len(ws) < 4:
        return False
    common = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "for", "on", "with", "that", "this", "it", "be", "and", "or", "not", "by", "from", "what", "which", "who", "how", "if", "does", "do", "can"}
    return len(ws & common) >= 2


# --- Fast 64-bit rolling-hash D105 decontamination index ---
_BASE_U64 = np.uint64(1315423911)
_WORD_H_CACHE = {}


def _words_to_u64(ws):
    arr = np.empty(len(ws), dtype=np.uint64)
    c = _WORD_H_CACHE
    for i, w in enumerate(ws):
        hv = c.get(w)
        if hv is None:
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

    # 1. ALL D105 benchmark files (incl. data/bench/musr, data/bench/quality, and all 6 held-v1) + puzzle val/dev
    bench_files = list((ROOT / "data" / "bench").rglob("*"))
    bench_files += [
        ROOT / "data" / "puzzles" / "raw" / "folio_v2_validation.jsonl",
        ROOT / "data" / "puzzles" / "raw" / "rs_dev.jsonl",
    ]
    n_bfiles = 0
    for fp in bench_files:
        if not fp.is_file() or fp.suffix in (".npy", ".pt", ".gz"):
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        n_bfiles += 1
        if fp.suffix == ".jsonl":
            for ln in txt.splitlines():
                if not ln.strip():
                    continue
                try:
                    obj = json.loads(ln)
                    add_chunks(" ".join(str(v) for v in obj.values()), 8, b_chunks)
                except Exception:
                    add_chunks(ln, 8, b_chunks)
        elif fp.suffix == ".json":
            try:
                obj = json.loads(txt)
                add_chunks(json.dumps(obj), 8, b_chunks)
            except Exception:
                add_chunks(txt, 8, b_chunks)
        else:
            add_chunks(txt, 8, b_chunks)

    bench_8 = np.unique(np.concatenate(b_chunks)) if b_chunks else np.empty(0, dtype=np.uint64)
    del b_chunks

    # 2. All held-out validation splits (mix11 + mix12)
    held_files = [ROOT / "data" / "mix" / "mix11-valid.txt"]
    held_files += list((ROOT / "data" / "mix11-src" / "held").glob("*.txt"))
    held_files += list((ROOT / "data" / "mix12-src" / "held").glob("*.txt"))
    for hj in (ROOT / "data" / "mix" / "mix11-held.json", ROOT / "data" / "mix" / "mix12-adult-held.json"):
        if hj.exists():
            hd = json.loads(hj.read_text())
            for meta in hd.values():
                if isinstance(meta, dict) and "file" in meta:
                    fp = (hj.parent / meta["file"]).resolve()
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
    print(f"[decontam] indexed {n_bfiles} bench files ({len(bench_8):,} 8-grams) + {len(held_13):,} held 13-grams ({mem_mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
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


def download_file(url, local_name):
    dst = CACHE_DIR / local_name
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    tmp = dst.with_suffix(".tmp")
    r = requests.get(url, stream=True, timeout=120)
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


def iter_parquet_rows(fp, columns, batch_size=4096):
    pf = pq.ParquetFile(fp)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        cols = [batch.column(i).to_pylist() for i in range(len(columns))]
        yield from zip(*cols)


def format_cot(q, th, ans, max_q_toks=460, min_th_toks=8, max_th_toks=115, max_ans_toks=90):
    """Validate token budgets and emit clean SLM `<|think|>` record."""
    q = clean_text(q)
    th = clean_text(th)
    ans = clean_text(ans)
    if not q or not th or not ans:
        return None
    if _BAD_BOILERPLATE.search(q) or _BAD_BOILERPLATE.search(th) or _BAD_BOILERPLATE.search(ans):
        return None
    qt = len(TOK.enc(q))
    tt = len(TOK.enc(th))
    at = len(TOK.enc(ans))
    if not (6 <= qt <= max_q_toks):
        return None
    if not (min_th_toks <= tt <= max_th_toks):
        return None
    if not (1 <= at <= max_ans_toks):
        return None
    if qt + tt + at + 12 > 760:
        return None
    if not looks_english(q + " " + th):
        return None
    return f"{q}\n<|reply|>\n<|think|>\n{th}\n<|/think|>\n{ans}"


# ---------------------------------------------------------------------------
# Compact Plain-English <think> Source Generators (ALL strictly train splits!)
# ---------------------------------------------------------------------------

def gen_hotpot_clues():
    """Real 2-hop multi-paragraph Wikipedia reading QA (`hotpotqa/hotpot_qa`, distractor train).
    Prompt includes the 2 gold paragraphs + 1-2 distractors (shuffled, <=440 tok);
    `<|think|>` extracts the exact 2-3 supporting clue sentences in plain English -> crisp answer!"""
    urls = get_parquet_urls("hotpotqa/hotpot_qa", "distractor", "train")
    rng = random.Random(1301)
    for si, url in enumerate(urls):
        fp = download_file(url, f"hotpot_tr_{si}.parquet")
        for q_raw, ans_raw, sf, ctx in iter_parquet_rows(fp, ["question", "answer", "supporting_facts", "context"]):
            if not q_raw or not ans_raw or not sf or not ctx:
                continue
            titles = ctx.get("title") or []
            sents_list = ctx.get("sentences") or []
            title_to_sents = {t: ss for t, ss in zip(titles, sents_list) if t and ss}
            sf_titles = sf.get("title") or []
            sf_sids = sf.get("sent_id") or []
            gold_titles = []
            clues = []
            seen_clue = set()
            for t, sid in zip(sf_titles, sf_sids):
                ss = title_to_sents.get(t)
                if ss and 0 <= sid < len(ss):
                    s_txt = ss[sid].strip()
                    if s_txt and s_txt not in seen_clue:
                        seen_clue.add(s_txt)
                        clues.append(s_txt)
                    if t not in gold_titles:
                        gold_titles.append(t)
            if not (2 <= len(clues) <= 4) or len(gold_titles) < 1:
                continue
            # Build compact multi-paragraph context: gold paragraphs + 1-2 short distractors, shuffled
            dist_titles = [t for t in titles if t not in gold_titles]
            rng.shuffle(dist_titles)
            chosen = list(gold_titles)
            para_map = {t: f"{t}: " + " ".join(s.strip() for s in title_to_sents[t]) for t in title_to_sents}
            base_chars = sum(len(para_map[t]) for t in chosen)
            if base_chars > 1450:
                continue
            for dt in dist_titles[:2]:
                if base_chars + len(para_map[dt]) <= 1650:
                    chosen.append(dt)
                    base_chars += len(para_map[dt])
            rng.shuffle(chosen)
            passage = "\n".join(para_map[t] for t in chosen)
            q_full = f"{passage}\nQuestion: {q_raw.strip()}"
            # Plain-English evidence-extraction <think> (varied natural phrasing, inquisitive/direct)
            prefix = rng.choice((
                "Relevant clues: ",
                "Check the passage: ",
                "Key facts: ",
                "Look at what the text says: ",
            ))
            th = prefix + " ".join(clues) + f" So the answer is {ans_raw.strip()}."
            doc = format_cot(q_full, th, ans_raw.strip(), max_q_toks=460, min_th_toks=12, max_th_toks=115, max_ans_toks=40)
            if doc:
                yield doc


def gen_anli_reasons():
    """Adversarial human NLI (`facebook/anli`, train_r1/r2/r3) with 1-sentence human reasons!
    Balanced 33/33/33 across True/False/Uncertain (and natural Yes/No/It does not say variants)."""
    rng = random.Random(1302)
    by_lbl = {0: [], 1: [], 2: []}
    for sp in ("train_r1", "train_r2", "train_r3"):
        urls = get_parquet_urls("facebook/anli", "plain_text", sp)
        for si, url in enumerate(urls):
            fp = download_file(url, f"anli_{sp}_{si}.parquet")
            for prem, hyp, lbl, rsn in iter_parquet_rows(fp, ["premise", "hypothesis", "label", "reason"]):
                if lbl not in (0, 1, 2) or not prem or not hyp or not rsn:
                    continue
                rsn_s = rsn.strip()
                if len(rsn_s) < 20 or len(rsn_s) > 420:
                    continue
                # Skip low-effort crowdworker meta-reasons ("the system was fooled", "the model failed")
                low_r = rsn_s.lower()
                if any(bad in low_r for bad in ("the system", "the model", "the ai", "fool", "tricked", "bot ", "algorithm", "dataset", "annotator")):
                    continue
                by_lbl[lbl].append((prem.strip(), hyp.strip(), lbl, rsn_s))

    # Balance across all 3 classes!
    n_min = min(len(v) for v in by_lbl.values())
    for k in (0, 1, 2):
        rng.shuffle(by_lbl[k])
    label_styles = [
        ({0: "True", 1: "Uncertain", 2: "False"},
         "Based on the passage above, is the following statement True, False, or Uncertain?\nStatement: {h}"),
        ({0: "Yes", 1: "It does not say", 2: "No"},
         "Based on the text above, is it true that {h}"),
        ({0: "True", 1: "Uncertain", 2: "False"},
         "Is this claim True, False, or Uncertain given the passage?\nClaim: {h}"),
    ]
    for idx in range(n_min):
        for lbl in (0, 1, 2):
            prem, hyp, _, rsn = by_lbl[lbl][idx]
            lmap, qtpl = rng.choice(label_styles)
            q = f"{prem}\n\n{qtpl.format(h=hyp)}"
            ans = lmap[lbl]
            th = rsn if rsn.endswith((".", "!", "?")) else rsn + "."
            doc = format_cot(q, th, ans, max_q_toks=380, min_th_toks=8, max_th_toks=105, max_ans_toks=12)
            if doc:
                yield doc


def gen_cot_collection_verified():
    """Verified correct=True compact rationales across 25+ adult reasoning benchmarks
    (`jeggers/CoT-Collection-Rationales` + `jeggers/CoT-Collection-Rationales-new`), strictly <=115 tok <think>."""
    rng = random.Random(1303)
    rows = []
    for repo, tag in [
        ("jeggers/CoT-Collection-Rationales", "ccr1"),
        ("jeggers/CoT-Collection-Rationales-new", "ccr2"),
    ]:
        urls = get_parquet_urls(repo, "default", "train")
        for si, url in enumerate(urls):
            fp = download_file(url, f"{tag}_{si}.parquet")
            pf = pq.ParquetFile(fp)
            cols = set(pf.schema_arrow.names)
            q_col = "final_input" if "final_input" in cols else "question"
            a_col = "answer" if "answer" in cols else "final_target"
            need = [q_col, "rationale", a_col]
            if "correct" in cols:
                need.append("correct")
            for rec in iter_parquet_rows(fp, need):
                q_raw, rat_raw, a_raw = rec[0], rec[1], rec[2]
                if len(rec) == 4 and not rec[3]:
                    continue
                if not q_raw or not rat_raw or not a_raw:
                    continue
                q_clean = strip_cot_prompt_meta(str(q_raw).strip())
                rows.append((q_clean, str(rat_raw).strip(), str(a_raw).strip()))
    rng.shuffle(rows)
    for q, rat, ans in rows:
        doc = format_cot(q, rat, ans, max_q_toks=420, min_th_toks=10, max_th_toks=115, max_ans_toks=60)
        if doc:
            yield doc


def gen_flan_cot_general():
    """Clean human/curated short CoTs from `chiayewken/flan-cot` across reading extraction (`qed`),
    fact checking (`creak`), commonsense (`sensemaking`), multi-hop (`strategyqa`), and short `aqua`."""
    rng = random.Random(1304)
    rows = []
    for cfg in ("qed", "creak", "sensemaking", "strategyqa", "qasc", "ecqa", "aqua"):
        urls = get_parquet_urls("chiayewken/flan-cot", cfg, "train")
        for si, url in enumerate(urls):
            fp = download_file(url, f"flancot_{cfg}_{si}.parquet")
            for q_raw, ans_raw, expl_raw in iter_parquet_rows(fp, ["question", "answer", "explanation"]):
                if not q_raw or not ans_raw or not expl_raw:
                    continue
                q_s = strip_cot_prompt_meta(q_raw.strip())
                a_s = ans_raw.strip()
                e_s = expl_raw.strip()
                # For aqua, resolve option letter like '(C)' to the actual option text if present
                if cfg == "aqua" and re.fullmatch(r"\([A-E]\)", a_s):
                    m = re.search(rf"{re.escape(a_s)}\s*([^\n]+)", q_s)
                    if m:
                        a_s = m.group(1).strip()
                rows.append((q_s, e_s, a_s))
    rng.shuffle(rows)
    for q, e, a in rows:
        doc = format_cot(q, e, a, max_q_toks=420, min_th_toks=8, max_th_toks=110, max_ans_toks=50)
        if doc:
            yield doc


def gen_gsm8k_socratic():
    """Inquisitive self-questioning math word problems (`openai/gsm8k`, socratic train, D276!)."""
    urls = get_parquet_urls("openai/gsm8k", "socratic", "train")
    for si, url in enumerate(urls):
        fp = download_file(url, f"gsm8k_soc_{si}.parquet")
        for q_raw, a_raw in iter_parquet_rows(fp, ["question", "answer"]):
            if not q_raw or not a_raw or "####" not in a_raw:
                continue
            steps_raw, _, final_raw = a_raw.rpartition("####")
            final_s = final_raw.strip()
            # Clean socratic lines: "How many ...? ** Natalia sold 48/2 = <<48/2=24>>24 clips."
            lines = []
            for ln in steps_raw.strip().splitlines():
                ln = _CALC_MARK_RE.sub("", ln).replace(" ** ", " ").replace("**", "").strip()
                if ln:
                    lines.append(ln)
            th = " ".join(lines)
            doc = format_cot(q_raw.strip(), th, final_s, max_q_toks=260, min_th_toks=12, max_th_toks=115, max_ans_toks=20)
            if doc:
                yield doc


def gen_ecqa_human():
    """Human-written contrastive commonsense MC rationales (`tasksource/ecqa`, train)."""
    urls = get_parquet_urls("tasksource/ecqa", "default", "train")
    rng = random.Random(1306)
    for si, url in enumerate(urls):
        fp = download_file(url, f"ecqa_tr_{si}.parquet")
        cols = ["q_text", "q_op1", "q_op2", "q_op3", "q_op4", "q_op5", "q_ans", "taskA_pos", "taskA_neg"]
        for qt, o1, o2, o3, o4, o5, qa, pos, neg in iter_parquet_rows(fp, cols):
            if not qt or not qa or not pos:
                continue
            opts = [o.strip() for o in (o1, o2, o3, o4, o5) if o and o.strip()]
            if len(opts) < 2:
                continue
            q_full = f"{qt.strip()}\nOptions: " + "; ".join(opts)
            pos_s = " ".join(ln.strip() for ln in pos.strip().splitlines() if ln.strip())
            # Optionally include 1 short negative sentence (40% of the time) for contrastive reasoning
            th = pos_s
            if neg and rng.random() < 0.40:
                neg_lines = [ln.strip() for ln in neg.strip().splitlines() if 15 <= len(ln.strip()) <= 120]
                if neg_lines:
                    th = pos_s + " " + neg_lines[0]
            doc = format_cot(q_full, th, qa.strip(), max_q_toks=200, min_th_toks=10, max_th_toks=105, max_ans_toks=25)
            if doc:
                yield doc


def gen_scienceqa_text():
    """Text-only (`image is None`) human concise solutions across science, social science & language arts."""
    urls = get_parquet_urls("derek-thomas/ScienceQA", "default", "train")
    for si, url in enumerate(urls):
        fp = download_file(url, f"scienceqa_tr_{si}.parquet")
        cols = ["image", "question", "choices", "answer", "hint", "lecture", "solution"]
        for img, q_raw, chs, ans_i, hint, lect, sol in iter_parquet_rows(fp, cols):
            if img is not None or not q_raw or not chs or ans_i is None or not sol:
                continue
            if not (0 <= ans_i < len(chs)):
                continue
            sol_s = sol.strip()
            if len(sol_s) < 20:
                continue
            # Skip questions referencing images/figures in text
            q_comb = ((hint.strip() + "\n") if hint and hint.strip() else "") + q_raw.strip()
            low_q = q_comb.lower()
            if any(w in low_q for w in ("the image", "the picture", "the map", "the chart", "the graph", "the diagram", "shown below", "shown above", "look at the")):
                continue
            opts_str = "; ".join(str(c).strip() for c in chs)
            q_full = f"{q_comb}\nOptions: {opts_str}"
            ans_txt = str(chs[ans_i]).strip()
            # Combine brief lecture (if short) + solution
            th = sol_s
            if lect and 15 <= len(lect.strip()) <= 160 and len(sol_s) <= 220:
                th = lect.strip().splitlines()[0] + " " + sol_s
            doc = format_cot(q_full, th, ans_txt, max_q_toks=280, min_th_toks=10, max_th_toks=110, max_ans_toks=50)
            if doc:
                yield doc


def collect_source(key, name, source_repo, gen_fn, target_bytes, bench_8, held_13, global_seen, n_held=96):
    t0 = time.time()
    stats = defaultdict(int)
    docs = []
    cur_bytes = 0
    goal_bytes = target_bytes + n_held * 900

    for raw_doc in gen_fn():
        stats["seen"] += 1
        h = hashlib.blake2b(norm_words(raw_doc[:320]).__repr__().encode(), digest_size=8).digest()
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
    held_docs = docs[:min(n_held, max(16, len(docs) // 25))]
    train_docs = docs[len(held_docs):]

    train_path = OUT_DIR / f"{key}-train.txt"
    held_path = HELD_DIR / f"{key}.txt"
    train_path.write_text("".join(d + "\n<|endoftext|>\n" for d in train_docs), encoding="utf-8")
    held_path.write_text("".join(d + "\n<|endoftext|>\n" for d in held_docs), encoding="utf-8")

    # Measure token stats accurately (overall + think block length!)
    samp = train_docs[:400] if len(train_docs) <= 400 else rng.sample(train_docs, 400)
    tok_tot = sum(len(TOK.enc(d)) for d in samp) / max(1, len(samp))
    th_lens = []
    ans_lens = []
    for d in samp:
        if "<|think|>" in d and "<|/think|>" in d:
            _, _, r1 = d.partition("<|think|>")
            th, _, an = r1.partition("<|/think|>")
            th_lens.append(len(TOK.enc(th.strip())))
            ans_lens.append(len(TOK.enc(an.strip())))
    th_lens.sort()
    th_med = th_lens[len(th_lens) // 2] if th_lens else 0
    ans_avg = sum(ans_lens) / max(1, len(ans_lens))
    tokens_m = round(len(train_docs) * tok_tot / 1e6, 2)
    n_bytes = train_path.stat().st_size
    sha = hashlib.sha256(train_path.read_bytes()).hexdigest()

    print(
        f"[{key:20s}] train={len(train_docs):6d} ({n_bytes/1e6:5.2f} MB, {tokens_m:5.2f}M tok, {tok_tot:5.1f} t/doc, "
        f"th_med={th_med:3d} tok, ans={ans_avg:4.1f} tok) held={len(held_docs)} | "
        f"filt bench={stats['filt_bench']} held={stats['filt_held']} dup={stats['dup']} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "key": key,
        "name": name,
        "file": f"../mix13-cot-src/{key}-train.txt",
        "held_file": f"../mix13-cot-src/held/{key}.txt",
        "how": "qa",
        "chat": True,
        "source": source_repo,
        "start": 0,
        "end": len(train_docs),
        "held_docs": len(held_docs),
        "bytes": n_bytes,
        "tok_per_text": round(tok_tot, 1),
        "ans_tok_per_text": round(ans_avg + th_med, 1),
        "think_tok_med": th_med,
        "tokens_M": tokens_m,
        "sha256": sha,
        "filtered_bench": stats["filt_bench"],
        "filtered_held": stats["filt_held"],
        "filtered_dup": stats["dup"],
    }


def main():
    t_all = time.time()
    bench_8, held_13 = build_decontam()
    global_seen = set()

    specs = [
        ("hotpot_clues_cot", "HotpotQA 2-hop grounded clue-extraction <think>", "hotpotqa/hotpot_qa", gen_hotpot_clues, 24_000_000),
        ("anli_reasons_cot", "ANLI adversarial human NLI balanced <think>", "facebook/anli", gen_anli_reasons, 14_000_000),
        ("cot_coll_verified", "CoT-Collection verified compact rationales (25+ tasks)", "jeggers/CoT-Collection-Rationales", gen_cot_collection_verified, 12_000_000),
        ("flan_cot_general", "FLAN-CoT QED/CREAK/Sensemaking/StrategyQA/QASC <think>", "chiayewken/flan-cot", gen_flan_cot_general, 12_000_000),
        ("gsm8k_socratic_cot", "GSM8K Socratic self-questioning math <think>", "openai/gsm8k:socratic", gen_gsm8k_socratic, 8_000_000),
        ("ecqa_human_cot", "ECQA human contrastive commonsense MC <think>", "tasksource/ecqa", gen_ecqa_human, 8_000_000),
        ("scienceqa_text_cot", "ScienceQA text-only human solution <think>", "derek-thomas/ScienceQA", gen_scienceqa_text, 8_000_000),
    ]

    results = []
    for key, name, repo, fn, tgt_b in specs:
        res = collect_source(key, name, repo, fn, tgt_b, bench_8, held_13, global_seen)
        results.append(res)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_mb": round(sum(r["bytes"] for r in results) / 1e6, 2),
        "total_tokens_M": round(sum(r["tokens_M"] for r in results), 2),
        "bench_8grams_indexed": len(bench_8),
        "held_13grams_indexed": len(held_13),
        "sources": results,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== MIX13-COT-SRC DONE in {time.time()-t_all:.1f}s: "
        f"{manifest['total_mb']} MB, {manifest['total_tokens_M']}M tokens across {len(results)} compact plain-English CoT sources ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
