#!/usr/bin/env python3
"""Pull, filter, decontaminate, and integrate 3 high-diversity conversational assistant `<|think|>`
corpora into `data/mix18/train/` and rebalance `data/mix/mix18-{train,anneal}.json` with exact
Unigram `tok_per_text`:

  1. `smoltalk2_think-train.txt` (expanded 4-split HuggingFaceTB/smoltalk2 Qwen3-32B `<think>`):
       - `SFT/smoltalk_everyday_convs_reasoning_Qwen3_32B_think` (multi-turn everyday chat)
       - `SFT/smoltalk_systemchats_Qwen3_32B_think` (everyday how-to / advice / travel / general chat)
       - `SFT/multi_turn_reasoning_if_think` (multi-turn instruction-following reasoning)
       - `Preference/tulu_3_8b_pref_mix_Qwen3_32B_Qwen3_0.6B_think` (`chosen`: broad general assistant)
  2. `nemotron_chat_think-train.txt`:
       - `nvidia/Llama-Nemotron-Post-Training-Dataset` (`SFT/chat`, `reasoning == "on"`)
  3. `dolci_wildchat_think-train.txt`:
       - `allenai/Dolci-Think-SFT-7B` (`tulu_v3.9_wildchat_100k_english` organic real-user prompts)

Quality & hygiene guarantees:
  - Exact 24k Unigram `<think>` cap `8 <= tok <= 512` (fits 100% inside inference `max_think=512`).
  - Preserves fast-path trivial greetings (strips `<|think|>` on `"hi"`/`"thanks"` turns while
    requiring >=1 substantive `<|think|>` turn per kept dialogue).
  - Properly skips `role == "system"` header turns instead of dropping conversations.
  - Strict refusal-slop, wrong-vendor self-ID, unrequested human-persona, heavy code dump, and
    non-English filtering.
  - Strict D105 8-gram decontamination against `data/bench/*` + `folio`/`riddlesense` held +
    `open_chat_probe`/`chat_probe` prompts, AND 13-gram + exact/prompt-hash decontamination
    against all `data/mix17/held/*.txt` (including `valid-adult.txt`) and `data/mix10b-src/held/*.txt`.
  - Global prompt-hash & exact-doc deduplication across all 3 sources.
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path("/home/lucas/agents/slm")
WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT))

from slm.stories import Corpus, END, NEXT, REPLY  # noqa: E402
from slm.tok import Vocab  # noqa: E402

OUT_DIR = ROOT / "data" / "mix18" / "train"
TRAIN_JSON = ROOT / "data" / "mix" / "mix18-train.json"
ANNEAL_JSON = ROOT / "data" / "mix" / "mix18-anneal.json"
UTOK_JSON = WT / "runs" / "diag" / "words" / "unigram24k-mix18.json"

_TLS = threading.local()


def get_session():
    s = getattr(_TLS, "sess", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "slm-mix18-asst-think/1.0"})
        _TLS.sess = s
    return s


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only HTTP Range wrapper for streaming Parquet row groups without downloading full files."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        self._size = None
        self._resolve_size()

    def _resolve_size(self):
        sess = get_session()
        for attempt in range(4):
            try:
                r = sess.head(self.url, allow_redirects=True, timeout=20)
                cl = r.headers.get("Content-Length")
                if cl and int(cl) > 0:
                    self._size = int(cl)
                    self.url = r.url
                    return
                r2 = sess.get(self.url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=20)
                cr = r2.headers.get("Content-Range", "")
                if "/" in cr:
                    self._size = int(cr.split("/")[-1])
                    self.url = r2.url
                    return
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Could not determine Content-Length for {self.url}")

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self._size + offset
        self.pos = max(0, min(self._size, self.pos))
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if self.pos >= self._size:
            return b""
        end = self._size - 1 if n is None or n < 0 else min(self._size - 1, self.pos + n - 1)
        sess = get_session()
        for attempt in range(5):
            try:
                r = sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=45)
                if r.status_code in (200, 206):
                    data = r.content
                    self.pos += len(data)
                    return data
            except Exception:
                pass
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Range read failed for {self.url} [{self.pos}-{end}]")

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def hf_parquet_urls(dataset: str, config: str, split: str):
    r = get_session().get(
        f"https://datasets-server.huggingface.co/parquet?dataset={dataset}&config={config}",
        timeout=25,
    )
    r.raise_for_status()
    return [f["url"] for f in r.json().get("parquet_files", []) if f.get("split") == split]


def iter_parquet_rows(url: str, columns: list, rg_indices=None, shuffle_seed=None):
    pf = pq.ParquetFile(HTTPRangeFile(url))
    n_rg = pf.metadata.num_row_groups
    rgs = list(range(n_rg)) if rg_indices is None else [i for i in rg_indices if 0 <= i < n_rg]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rgs)
    for rg in rgs:
        for attempt in range(3):
            try:
                tbl = pf.read_row_group(rg, columns=columns)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2.0 * (attempt + 1))
        cols = {c: tbl.column(c).to_pylist() for c in columns}
        n = tbl.num_rows
        for i in range(n):
            yield {c: cols[c][i] for c in columns}


# ---------------------------------------------------------------------------
# Hygiene, Cleaning, and Decontamination
# ---------------------------------------------------------------------------
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff\u200b]")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_SENTINEL_RE = re.compile(r"<\|(?:endoftext|reply|user|think|/think)\|>|</?think>")
_WORD_RE = re.compile(r"[a-z0-9]+")

_COMMON_EN = frozenset(
    "the a an is are was were to of in for on with that this it be and or not by from as at you i we he she they have has had can will would what which who how when where why if".split()
)

_REFUSAL_RE = re.compile(
    r"(?i)("
    r"\b(?:i'?m sorry|i apologize),?\s+but\s+(?:i\s+(?:can'?t|cannot|am\s+(?:not\s+able|unable))\s+(?:to\s+)?(?:provide|assist|help|fulfill|generate|create|write|answer|do|access|browse|give|comply)|as\s+an\s+ai)"
    r"|\bas an (?:ai|artificial intelligence)(?: language model| assistant| model)?\b"
    r"|\bi (?:cannot|can'?t) (?:provide you with|assist (?:you )?with|fulfill|comply with|generate|create) (?:that|this|such|any|a story|the requested|explicit|harmful|inappropriate)"
    r"|\bmy (?:knowledge cutoff|training data (?:only )?goes up to|last knowledge update)\b"
    r"|\bi am (?:a large language model|an ai(?: language)? model) (?:developed|created|trained|made) by (?:openai|anthropic|google|meta|mistral|microsoft|cohere|deepseek|alibaba|qwen|nvidia)\b"
    r"|\bi am (?:chatgpt|claude|gpt-?[34]|gemini|llama|bing chat|bard|qwen|deepseek)\b"
    r"|\bopenai'?s (?:use case |usage )?policy\b"
    r")"
)

_TH_BAN_RE = re.compile(
    r"(?i)("
    r"\bi am (?:chatgpt|claude|gpt-?[34]|gemini|llama|bing chat|bard|qwen|deepseek)\b"
    r"|\b(?:developed|created|trained|made) by (?:openai|anthropic|google|meta|mistral|microsoft|cohere|deepseek|alibaba|qwen|nvidia)\b"
    r"|\bi (?:cannot|can'?t) (?:assist|help|fulfill|comply|provide|generate) (?:with )?(?:this|that|such)\b"
    r"|\bopenai'?s (?:use case |usage )?policy\b"
    r")"
)
_PERSONA_CLAIM_RE = re.compile(
    r"(?i)\b(?:"
    r"i(?:'m| am) a (?:software engineer|web developer|data scientist|doctor|nurse|teacher|professor|lawyer|attorney|college student|high school student|grad student|chef|baker|musician|photographer|graphic designer|accountant|mechanic|carpenter|firefighter|police officer|mother of|father of|mom of|dad of|stay-at-home)"
    r"|my (?:wife|husband|kids|children|boyfriend|girlfriend|dog|cat) and i live in\b"
    r"|i live in (?:california|texas|new york|florida|london|chicago|seattle|austin|boston|canada|australia)\b"
    r"|i work (?:as a|at a|for a) (?:software|tech|hospital|school|restaurant|bank|firm|company)\b"
    r")"
)

_ROLEPLAY_USER_RE = re.compile(
    r"(?i)\b(roleplay|pretend|act as|imagine you are|write a|cover letter|resume|bio|biography|interview|character|dialogue|script|story|essay|email|introduce yourself as)\b"
)

_TRIVIAL_GREETING_RE = re.compile(
    r"(?i)^(?:"
    r"(?:hi|hey|hello|howdy|yo|sup|hiya|greetings|good morning|good afternoon|good evening|morning|evening)"
    r"(?:\s+(?:there|ai|assistant|bot|friend|everyone|guys))?"
    r"|(?:thanks|thank you|thx|ty|cheers|appreciate it|got it|makes sense|ok|okay|cool|nice|great|awesome|sounds good|bye|goodbye|see ya|later)"
    r")[!?. ,]*$"
)

_HEAVY_CODE_RE = re.compile(
    r"(?m)^\s*(?:def [a-zA-Z_]\w*\(|class [A-Z]\w*[\(:]|import [a-zA-Z_]|from [a-zA-Z_]\w* import |"
    r"#include\s*<|public static void |function\s+[a-zA-Z_]\w*\(|const\s+\w+\s*=\s*(?:async\s*)?\(|"
    r"package\s+[a-z_]\w*;|func\s+[A-Za-z_]\w*\()"
)

_PROBE_BAN_SUBSTRS = (
    "barnaby", "glorbinax", "flibberwock", "paisler", "zamborix", "quellorn",
)


def clean_utf8(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _SENTINEL_RE.sub("", s)
    s = _CTRL_RE.sub("", s)
    s = _MULTI_NL_RE.sub("\n\n", s)
    return s.strip()


def looks_english(text: str) -> bool:
    if not text or len(text) < 20:
        return False
    # Reject CJK / Cyrillic / Arabic / Hangul / Devanagari dominant docs
    non_latin = sum(1 for ch in text[:2000] if ord(ch) > 0x024F and not (0x2000 <= ord(ch) <= 0x22FF))
    if non_latin / max(min(len(text), 2000), 1) > 0.04:
        return False
    ws = _WORD_RE.findall(text[:3000].lower())
    if len(ws) < 8:
        return False
    en_hits = sum(1 for w in ws if w in _COMMON_EN)
    return (en_hits / len(ws)) >= 0.14


def is_heavy_code_dump(text: str) -> bool:
    if text.count("```") >= 2:
        return True
    return len(_HEAVY_CODE_RE.findall(text)) >= 3


def prompt_hash(u: str) -> str:
    norm = " ".join(_WORD_RE.findall(u.lower())[:48])
    return hashlib.sha1(norm.encode()).hexdigest()[:16]


def doc_hash(doc: str) -> str:
    return hashlib.sha1(" ".join(doc.lower().split()).encode()).hexdigest()[:16]


class DecontamIndex:
    def __init__(self):
        self.d105_8 = set()
        self.held_13 = set()
        self.held_doc_h = set()
        self.held_prompt_h = set()
        self._build()

    def _add_ngrams(self, text: str, n: int, dst: set):
        ws = _WORD_RE.findall(text.lower())
        for i in range(len(ws) - n + 1):
            dst.add(hash(" ".join(ws[i:i + n])))

    def _build(self):
        t0 = time.time()
        # 1. D105 benchmarks (all jsonl files across babi/boxes/clutrr/mctest/musr/proofwriter/quality/stepgame)
        bench_dir = ROOT / "data" / "bench"
        if bench_dir.exists():
            for fp in sorted(bench_dir.glob("*/*.jsonl")):
                for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    parts = [str(d.get("prompt", "")), str(d.get("question", "")), str(d.get("answer", "")),
                             str(d.get("article", "")), str(d.get("narrative", ""))]
                    ctx = d.get("context", "")
                    parts.append(" ".join(map(str, ctx)) if isinstance(ctx, list) else str(ctx))
                    self._add_ngrams(" ".join(parts), 8, self.d105_8)
        # Held folio & riddlesense into D105 8-gram
        for h_extra in (ROOT / "data/mix17/held/folio.txt", ROOT / "data/mix17/held/riddlesense.txt"):
            if h_extra.exists():
                for doc in h_extra.read_text(encoding="utf-8", errors="ignore").split("<|endoftext|>"):
                    if doc.strip():
                        self._add_ngrams(doc, 8, self.d105_8)

        # 2. All held splits (13-gram + exact doc hash + prompt hash)
        for hdir in (ROOT / "data/mix17/held", ROOT / "data/mix10b-src/held"):
            if not hdir.exists():
                continue
            for fp in sorted(hdir.glob("*.txt")):
                raw = fp.read_text(encoding="utf-8", errors="ignore")
                for doc in raw.split("<|endoftext|>"):
                    d = doc.strip()
                    if not d:
                        continue
                    self.held_doc_h.add(doc_hash(d))
                    if REPLY in d:
                        u0 = d.split(REPLY, 1)[0].strip()
                        if len(u0) >= 12:
                            self.held_prompt_h.add(prompt_hash(u0))
                    self._add_ngrams(d, 13, self.held_13)

        # 3. Also protect open_chat_probe & chat_probe prompts
        for probe_py in (WT / "runs/diag/open_chat_probe.py", WT / "runs/diag/chat_probe.py"):
            if probe_py.exists():
                for m in re.finditer(r'"([^"]{14,180})"', probe_py.read_text(encoding="utf-8", errors="ignore")):
                    s = m.group(1)
                    if " " in s:
                        self.held_prompt_h.add(prompt_hash(s))

        print(
            f"[decontam] built in {time.time()-t0:.1f}s: d105_8={len(self.d105_8):,} "
            f"held_13={len(self.held_13):,} held_doc_h={len(self.held_doc_h):,} held_prompt_h={len(self.held_prompt_h):,}",
            flush=True,
        )

    def is_contaminated(self, u0: str, doc: str) -> str:
        low = doc.lower()
        for sub in _PROBE_BAN_SUBSTRS:
            if sub in low:
                return "probe_ban"
        if doc_hash(doc) in self.held_doc_h:
            return "held_doc"
        if len(u0) >= 12 and prompt_hash(u0) in self.held_prompt_h:
            return "held_prompt"
        ws = _WORD_RE.findall(low)
        for i in range(len(ws) - 7):
            if hash(" ".join(ws[i:i + 8])) in self.d105_8:
                return "d105_8g"
        for i in range(len(ws) - 12):
            if hash(" ".join(ws[i:i + 13])) in self.held_13:
                return "held_13g"
        return ""


def format_dialogue(turns):
    blocks = []
    for i, (u, a) in enumerate(turns):
        if i == 0:
            blocks.append(f"{u}\n{REPLY}\n{a}")
        else:
            blocks.append(f"{NEXT}\n{u}\n{REPLY}\n{a}")
    return "\n".join(blocks)


def extract_turns_from_messages(msgs, tok, max_think_toks=512, max_ans_toks=1200, max_turns=6):
    """Extract clean (user, asst) turns from an OpenAI-style messages list with `<think>...</think>`.
    Skips leading/interleaved system turns cleanly, strips `<|think|>` on trivial greetings, and
    requires at least 1 substantive `<|think|>` turn."""
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None
    # Strip system messages cleanly
    ua = [m for m in msgs if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    turns = []
    n_substantive_think = 0
    i = 0
    while i + 1 < len(ua) and len(turns) < max_turns:
        m0, m1 = ua[i], ua[i + 1]
        if m0.get("role") != "user" or m1.get("role") != "assistant":
            break
        u = clean_utf8(m0.get("content") or "")
        raw_a = m1.get("content") or ""
        mt = re.search(r"<think>(.*?)</think>(.*)", raw_a, re.S)
        if not mt:
            break
        th = clean_utf8(mt.group(1))
        ans = clean_utf8(mt.group(2))
        if not u or not ans:
            break
        if _REFUSAL_RE.search(ans) or _TH_BAN_RE.search(th):
            return None
        if _PERSONA_CLAIM_RE.search(ans) and not _ROLEPLAY_USER_RE.search(u):
            return None
        if is_heavy_code_dump(u) or is_heavy_code_dump(ans):
            return None
        if len(u) > 6000 or len(ans) > 5500:
            break
        if _TRIVIAL_GREETING_RE.match(u):
            # Fast-path casual greeting without bloated <think>
            turns.append((u, ans))
            i += 2
            continue
        if not th or len(th) > 3200:
            break
        th_n = len(tok.enc(th))
        if not (8 <= th_n <= max_think_toks):
            break
        if len(tok.enc(ans)) > max_ans_toks:
            break
        turns.append((u, f"<|think|>\n{th}\n<|/think|>\n{ans}"))
        n_substantive_think += 1
        i += 2
    if not turns or n_substantive_think == 0:
        return None
    doc = format_dialogue(turns)
    if len(doc) < 40 or len(doc) > 15000 or not looks_english(doc):
        return None
    u_key = next((u for u, _ in turns if not _TRIVIAL_GREETING_RE.match(u) and len(u) >= 16), "")
    return u_key, doc


def _accept_doc(res, decontam, seen_prompt_h, seen_doc_h, stats):
    u0, doc = res
    ph = prompt_hash(u0) if len(u0) >= 16 else ""
    dh = doc_hash(doc)
    if (ph and ph in seen_prompt_h) or dh in seen_doc_h:
        stats["dup"] += 1
        return None
    bad = decontam.is_contaminated(u0, doc)
    if bad:
        stats[f"decontam:{bad}"] += 1
        return None
    if ph:
        seen_prompt_h.add(ph)
    seen_doc_h.add(dh)
    return doc


# ---------------------------------------------------------------------------
# Source Pullers
# ---------------------------------------------------------------------------
def pull_smoltalk2_think(tok, decontam, seen_prompt_h, seen_doc_h, max_think_toks=512):
    """Pull 4 general-assistant Qwen3-32B <think> splits from HuggingFaceTB/smoltalk2."""
    # Balanced target caps (bytes) across all 4 diverse assistant splits (~85 MB total)
    plan = [
        ("SFT", "smoltalk_everyday_convs_reasoning_Qwen3_32B_think", "messages", 10_000_000, None),
        ("SFT", "smoltalk_systemchats_Qwen3_32B_think", "messages", 28_000_000, None),
        ("SFT", "multi_turn_reasoning_if_think", "messages", 26_000_000, None),
        ("Preference", "tulu_3_8b_pref_mix_Qwen3_32B_Qwen3_0.6B_think", "chosen", 34_000_000, 6),
    ]
    docs = []
    stats = Counter()
    for cfg, sp, col, byte_cap, max_shards in plan:
        t0 = time.time()
        urls = hf_parquet_urls("HuggingFaceTB/smoltalk2", cfg, sp)
        if max_shards is not None:
            urls = urls[:max_shards]
        got_bytes = 0
        got_n = 0
        for si, url in enumerate(urls):
            for row in iter_parquet_rows(url, [col], shuffle_seed=1800 + si):
                stats[f"{sp}:seen"] += 1
                res = extract_turns_from_messages(row.get(col), tok, max_think_toks=max_think_toks)
                if res is None:
                    stats[f"{sp}:filt"] += 1
                    continue
                doc = _accept_doc(res, decontam, seen_prompt_h, seen_doc_h, stats)
                if doc is None:
                    continue
                docs.append(doc)
                got_bytes += len(doc.encode("utf-8"))
                got_n += 1
                if got_bytes >= byte_cap:
                    break
            if got_bytes >= byte_cap:
                break
        print(f"  [smoltalk2/{sp}] kept={got_n:,} docs ({got_bytes/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return docs, stats


def pull_nemotron_chat_think(tok, decontam, seen_prompt_h, seen_doc_h, chat_cap=16_000_000, sci_cap=26_000_000, max_think_toks=512):
    """Pull Llama-Nemotron SFT/chat (reasoning=='on') + concise <=512-tok SFT/science explanations."""
    t0 = time.time()
    docs = []
    stats = Counter()
    for sp, cap, max_shards in (("chat", chat_cap, None), ("science", sci_cap, 4)):
        t_sp = time.time()
        urls = hf_parquet_urls("nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT", sp)
        if max_shards is not None:
            urls = urls[:max_shards]
        got_bytes = 0
        got_n = 0
        for si, url in enumerate(urls):
            for row in iter_parquet_rows(url, ["input", "output", "reasoning"], shuffle_seed=1850 + si):
                stats[f"{sp}:seen"] += 1
                if row.get("reasoning") != "on":
                    continue
                inp = row.get("input")
                out = row.get("output") or ""
                if not isinstance(inp, list) or not inp or "<think>" not in out:
                    continue
                msgs = [
                    {"role": m["role"], "content": m.get("content") or ""}
                    for m in inp
                    if isinstance(m, dict) and m.get("role") in ("user", "assistant")
                ]
                if not msgs or msgs[-1]["role"] != "user":
                    continue
                if len(msgs) == 1:
                    msgs.append({"role": "assistant", "content": out})
                    res = extract_turns_from_messages(msgs, tok, max_think_toks=max_think_toks)
                else:
                    # Keep up to the last 3 context pairs + final <think> turn cleanly
                    hist = msgs[:-1]
                    if len(hist) > 6:
                        hist = hist[-6:]
                    if hist and hist[0]["role"] != "user":
                        hist = hist[1:]
                    turns = []
                    ok = True
                    i = 0
                    while i + 1 < len(hist):
                        m0, m1 = hist[i], hist[i + 1]
                        if m0["role"] != "user" or m1["role"] != "assistant":
                            ok = False
                            break
                        u = clean_utf8(m0["content"])
                        a = clean_utf8(m1["content"])
                        if not u or not a or _REFUSAL_RE.search(a) or is_heavy_code_dump(u) or is_heavy_code_dump(a):
                            ok = False
                            break
                        turns.append((u, a))
                        i += 2
                    last_res = extract_turns_from_messages(
                        [msgs[-1], {"role": "assistant", "content": out}], tok, max_think_toks=max_think_toks
                    ) if ok else None
                    if last_res is None:
                        res = None
                    else:
                        u_last = clean_utf8(msgs[-1]["content"])
                        mt = re.search(r"<think>(.*?)</think>(.*)", out, re.S)
                        th, ans = clean_utf8(mt.group(1)), clean_utf8(mt.group(2))
                        turns.append((u_last, f"<|think|>\n{th}\n<|/think|>\n{ans}"))
                        doc = format_dialogue(turns)
                        if len(doc) <= 15000 and looks_english(doc):
                            u_key = next((u for u, _ in turns if not _TRIVIAL_GREETING_RE.match(u) and len(u) >= 16), "")
                            res = (u_key, doc)
                        else:
                            res = None
                if res is None:
                    stats[f"{sp}:filt"] += 1
                    continue
                doc = _accept_doc(res, decontam, seen_prompt_h, seen_doc_h, stats)
                if doc is None:
                    continue
                docs.append(doc)
                got_bytes += len(doc.encode("utf-8"))
                got_n += 1
                if got_bytes >= cap:
                    break
            if got_bytes >= cap:
                break
        print(f"  [nemotron/{sp}] kept={got_n:,} docs ({got_bytes/1e6:.1f} MB) in {time.time()-t_sp:.1f}s", flush=True)
    print(f"  [nemotron_chat_think TOTAL] kept={len(docs):,} docs in {time.time()-t0:.1f}s", flush=True)
    return docs, stats


def pull_dolci_wildchat_think(tok, decontam, seen_prompt_h, seen_doc_h, byte_cap=65_000_000, max_think_toks=512):
    """Pull organic English WildChat assistant <think> conversations from allenai/Dolci-Think-SFT-7B."""
    t0 = time.time()
    urls = hf_parquet_urls("allenai/Dolci-Think-SFT-7B", "default", "train")
    docs = []
    stats = Counter()
    got_bytes = 0
    # Scan front shards (where wildchat_100k_english & general chat splits live; stop once wildchat ends)
    consecutive_non_wc = 0
    for si, url in enumerate(urls[:20]):
        wc_in_shard = 0
        for row in iter_parquet_rows(url, ["messages", "dataset_source"], shuffle_seed=1900 + si):
            src = str(row.get("dataset_source") or "").lower()
            if "wildchat" not in src:
                continue
            wc_in_shard += 1
            stats["seen_wc"] += 1
            res = extract_turns_from_messages(row.get("messages"), tok, max_think_toks=max_think_toks)
            if res is None:
                stats["filt"] += 1
                continue
            doc = _accept_doc(res, decontam, seen_prompt_h, seen_doc_h, stats)
            if doc is None:
                continue
            docs.append(doc)
            got_bytes += len(doc.encode("utf-8"))
            if got_bytes >= byte_cap:
                break
        print(f"    [dolci shard {si}] wc_seen={wc_in_shard:,} total_kept={len(docs):,} ({got_bytes/1e6:.1f} MB)", flush=True)
        if got_bytes >= byte_cap:
            break
        if wc_in_shard == 0:
            consecutive_non_wc += 1
            if consecutive_non_wc >= 2:
                break
        else:
            consecutive_non_wc = 0
    print(f"  [dolci_wildchat_think] kept={len(docs):,} docs ({got_bytes/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return docs, stats


def write_corpus_and_index(path: Path, docs: list, tok: Vocab):
    """Write `<|endoftext|>`-delimited file, rebuild `.idx.npy`, and compute exact Unigram tok_per_text."""
    tmp = path.with_suffix(".txt.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(d)
            f.write("\n<|endoftext|>\n")
    os.replace(tmp, path)
    idx_p = Path(str(path) + ".idx.npy")
    if idx_p.exists():
        idx_p.unlink()
    c = Corpus(str(path), raw_utf8=True)
    n_valid = len(c) - 1 if (len(c) > 0 and not c[len(c) - 1].strip()) else len(c)
    # Sample up to 600 docs for exact Unigram tok_per_text
    rng = random.Random(1818)
    k = min(600, n_valid)
    idxs = rng.sample(range(n_valid), k) if k < n_valid else list(range(n_valid))
    tot = sum(len(tok.enc(c[i])) for i in idxs)
    tpt = round(tot / max(k, 1), 1)
    # Also measure think-block stats & multi-turn %
    n_multi = sum(1 for d in docs if d.count(REPLY) >= 2)
    th_toks = []
    for d in docs[:2000]:
        for m in re.finditer(r"<\|think\|>(.*?)<\|/think\|>", d, re.S):
            th_toks.append(len(tok.enc(m.group(1).strip())))
    th_toks.sort()
    p50 = th_toks[len(th_toks) // 2] if th_toks else 0
    p90 = th_toks[int(len(th_toks) * 0.9)] if th_toks else 0
    print(
        f"[wrote] {path.name}: {n_valid:,} docs ({path.stat().st_size/1e6:.1f} MB), "
        f"tok/doc={tpt:.1f}, multi_turn={100*n_multi/max(len(docs),1):.1f}%, "
        f"think_toks[p50/p90/max]={p50}/{p90}/{max(th_toks) if th_toks else 0}",
        flush=True,
    )
    return n_valid, tpt


# ---------------------------------------------------------------------------
# Rebalance mix18-{train,anneal}.json
# ---------------------------------------------------------------------------
TRAIN_SHARE_UPDATES = {
    # Trim bloated plain no-<think> chat (-13.00% total, keeping high-signal concise human/STEM chat)
    "smolchat-train.txt": 0.40,        # was 1.20 (-0.80)
    "smoltalk2_chat-train.txt": 0.30,  # was 1.20 (-0.90)
    "alpaca_cleaned-train.txt": 0.20,  # was 0.80 (-0.60)
    "wildchat-train.txt": 0.60,        # was 2.20 (-1.60)
    "arena_pref-train.txt": 0.50,      # was 1.40 (-0.90)
    "helpsteer3-train.txt": 0.50,      # was 1.20 (-0.70)
    "helpsteer2-train.txt": 0.30,      # was 1.00 (-0.70)
    "oasst1-train.txt": 0.30,          # was 0.70 (-0.40)
    "oasst2-train.txt": 0.50,          # was 1.00 (-0.50)
    "ultrachat-train.txt": 0.40,       # was 1.60 (-1.20)
    "stackexchange-train.txt": 1.60,   # was 3.00 (-1.40)
    "dolly-train.txt": 0.30,           # was 1.00 (-0.70)
    "norobots-train.txt": 0.60,        # was 1.30 (-0.70)
    "openhermes-train.txt": 0.40,      # was 1.30 (-0.90)
    "eli5-train.txt": 1.00,            # was 2.00 (-1.00)
    # Trim small 756-doc chat_think_natural (avoid ~111-epoch repetition over 65k steps)
    "chat_think_natural-train.txt": 0.15,  # was 0.80 (-0.65)
    # Invest +13.65% into rich diverse conversational assistant <think>
    "smoltalk2_think-train.txt": 8.40,     # was 4.00 (+4.40)
}
TRAIN_NEW_PARTS = [
    ("dolci_wildchat_think-train.txt", "Dolci-Think organic WildChat assistant <think> (<=512 tok)", 5.75),
    ("nemotron_chat_think-train.txt", "Llama-Nemotron assistant chat & science <think> (<=512 tok)", 3.50),
]

ANNEAL_SHARE_UPDATES = {
    # Trim plain no-<think> chat (-13.50% total)
    "smolchat-train.txt": 0.30,        # was 1.00 (-0.70)
    "smoltalk2_chat-train.txt": 0.25,  # was 1.20 (-0.95)
    "alpaca_cleaned-train.txt": 0.15,  # was 0.60 (-0.45)
    "wildchat-train.txt": 0.50,        # was 2.20 (-1.70)
    "arena_pref-train.txt": 0.45,      # was 1.40 (-0.95)
    "helpsteer3-train.txt": 0.45,      # was 1.20 (-0.75)
    "helpsteer2-train.txt": 0.25,      # was 1.00 (-0.75)
    "oasst1-train.txt": 0.25,          # was 0.70 (-0.45)
    "oasst2-train.txt": 0.45,          # was 1.00 (-0.55)
    "ultrachat-train.txt": 0.35,       # was 1.50 (-1.15)
    "stackexchange-train.txt": 1.40,   # was 3.00 (-1.60)
    "dolly-train.txt": 0.25,           # was 1.00 (-0.75)
    "norobots-train.txt": 0.50,        # was 1.30 (-0.80)
    "openhermes-train.txt": 0.35,      # was 1.20 (-0.85)
    "eli5-train.txt": 0.90,            # was 2.00 (-1.10)
    # Trim small 756-doc chat_think_natural in anneal too
    "chat_think_natural-train.txt": 0.25,  # was 1.20 (-0.95)
    # Invest +14.45% into rich diverse conversational assistant <think>
    "smoltalk2_think-train.txt": 9.05,     # was 4.30 (+4.75)
}
ANNEAL_NEW_PARTS = [
    ("dolci_wildchat_think-train.txt", "Dolci-Think organic WildChat assistant <think> (<=512 tok)", 6.20),
    ("nemotron_chat_think-train.txt", "Llama-Nemotron assistant chat & science <think> (<=512 tok)", 3.50),
]


def update_manifest(json_path: Path, share_updates: dict, new_parts: list, meta_map: dict):
    spec = json.loads(json_path.read_text(encoding="utf-8"))
    parts = [p for p in spec["parts"] if Path(p["file"]).name not in {x[0] for x in new_parts}]
    for p in parts:
        fn = Path(p["file"]).name
        if fn in share_updates:
            p["share"] = share_updates[fn]
        if fn in meta_map:
            n_docs, tpt = meta_map[fn]
            p["start"] = 0
            p["end"] = n_docs
            p["tok_per_text"] = tpt
            if fn == "smoltalk2_think-train.txt":
                p["name"] = "SmolTalk2 everyday/systemchats/IF/tulu3 <think> (<=512 tok)"
    # Insert new conversational <think> parts right after smoltalk2_think
    ins_at = next((i + 1 for i, p in enumerate(parts) if Path(p["file"]).name == "smoltalk2_think-train.txt"), len(parts))
    for offset, (fn, title, sh) in enumerate(new_parts):
        n_docs, tpt = meta_map[fn]
        parts.insert(ins_at + offset, {
            "name": title,
            "file": f"../mix18/train/{fn}",
            "start": 0,
            "end": n_docs,
            "share": sh,
            "tok_per_text": tpt,
            "how": "qa",
            "chat": True,
            "raw_utf8": True,
        })
    tot_share = round(sum(p["share"] for p in parts), 4)
    assert abs(tot_share - 100.0) < 1e-3, f"{json_path.name} share sum = {tot_share}"
    spec["parts"] = parts
    spec["total_share"] = tot_share
    spec["total_docs"] = sum(p["end"] - p["start"] for p in parts)
    json_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    # Verify Corpus loads cleanly!
    c = Corpus(str(json_path))
    chat_sh = sum(p["share"] for p in parts if p.get("chat"))
    th_sh = sum(p["share"] for p in parts if "<think>" in p["name"] or "cot" in p["file"].lower() or "think" in p["file"].lower() or "star_winners" in p["file"].lower())
    print(
        f"[manifest] {json_path.name}: {len(parts)} parts, {len(c):,} docs, sum_share={tot_share:.2f}%, "
        f"chat_share={chat_sh:.2f}%, explicit_think_share={th_sh:.2f}% ({100*th_sh/chat_sh:.1f}% of chat)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-think-toks", type=int, default=512)
    args = ap.parse_args()

    t_start = time.time()
    tok = Vocab.from_dict(json.loads(UTOK_JSON.read_text(encoding="utf-8")))
    decontam = DecontamIndex()

    seen_prompt_h = set()
    seen_doc_h = set()

    # Seed prompt hashes from existing chat_think_natural & assistant_cot_chat (substantive prompts >=16 chars only)
    for exist_fn in ("chat_think_natural-train.txt", "assistant_cot_chat-train.txt"):
        ep = OUT_DIR / exist_fn
        if ep.exists():
            for d in ep.read_text(encoding="utf-8", errors="ignore").split("<|endoftext|>"):
                d = d.strip()
                if d and REPLY in d:
                    u0 = d.split(REPLY, 1)[0].strip()
                    if len(u0) >= 16 and not _TRIVIAL_GREETING_RE.match(u0):
                        seen_prompt_h.add(prompt_hash(u0))
                    seen_doc_h.add(doc_hash(d))

    print("\n=== 1/3 Pulling expanded SmolTalk2 conversational <think> (4 splits) ===", flush=True)
    smol_docs, smol_st = pull_smoltalk2_think(tok, decontam, seen_prompt_h, seen_doc_h, max_think_toks=args.max_think_toks)
    print("  stats:", dict(smol_st), flush=True)
    assert len(smol_docs) >= 5000, f"Too few smoltalk2_think docs: {len(smol_docs)}"
    meta_map = {}
    meta_map["smoltalk2_think-train.txt"] = write_corpus_and_index(OUT_DIR / "smoltalk2_think-train.txt", smol_docs, tok)

    print("\n=== 2/3 Pulling Llama-Nemotron SFT/chat + SFT/science (<think>) ===", flush=True)
    nemo_docs, nemo_st = pull_nemotron_chat_think(tok, decontam, seen_prompt_h, seen_doc_h, max_think_toks=args.max_think_toks)
    print("  stats:", dict(nemo_st), flush=True)
    assert len(nemo_docs) >= 3000, f"Too few nemotron_chat_think docs: {len(nemo_docs)}"
    meta_map["nemotron_chat_think-train.txt"] = write_corpus_and_index(OUT_DIR / "nemotron_chat_think-train.txt", nemo_docs, tok)

    print("\n=== 3/3 Pulling Dolci-Think-SFT-7B organic WildChat <think> ===", flush=True)
    dolci_docs, dolci_st = pull_dolci_wildchat_think(tok, decontam, seen_prompt_h, seen_doc_h, max_think_toks=args.max_think_toks)
    print("  stats:", dict(dolci_st), flush=True)
    assert len(dolci_docs) >= 5000, f"Too few dolci_wildchat_think docs: {len(dolci_docs)}"
    meta_map["dolci_wildchat_think-train.txt"] = write_corpus_and_index(OUT_DIR / "dolci_wildchat_think-train.txt", dolci_docs, tok)

    print("\n=== Updating mix18-train.json & mix18-anneal.json ===", flush=True)
    update_manifest(TRAIN_JSON, TRAIN_SHARE_UPDATES, TRAIN_NEW_PARTS, meta_map)
    update_manifest(ANNEAL_JSON, ANNEAL_SHARE_UPDATES, ANNEAL_NEW_PARTS, meta_map)
    print(f"\nALL DONE in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
