#!/usr/bin/env python3
"""Resumable local Qwen4-35B-A3B unified CoT distiller for slm.

Reads the user's gold exemplars from `data/cot_studio/annotations.json` and
`data/cot_studio/style_guide.json`, rewrites real `data/mix18/train/*.txt`
records through a local OpenAI-compatible `llama-server` (e.g. Qwen4-35B-A3B on
Windows `-np 4`), gates every output with `DataStudio.lint_cot()`, plain-text
hygiene checks, and exact numeric answer verification on math datasets, escalates
failures to `reasoning_effort="xhigh"` once, and streams native `marked` UTF-8
`.txt` + structured `.jsonl` outputs safely to disk.

Usage:
  .venv/bin/python tools/distill_cot.py --preview
  .venv/bin/python tools/distill_cot.py --preset overnight --workers 4
  .venv/bin/python tools/distill_cot.py --file r1_distill_cot-train.txt --n 100 --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.data_studio.catalog import DataStudio, iter_records, parse_record_turns  # noqa: E402

DATA_DIR = Path("/home/lucas/agents/slm/data")
MIX18_DIR = DATA_DIR / "mix18/train"
DEFAULT_OUT_DIR = DATA_DIR / "cot_distill"

# Overnight preset: 14,000 diverse unified-CoT records across the 5 core datasets
OVERNIGHT_PLAN: tuple[tuple[str, str, int, str], ...] = (
    # (filename, profile, target_records, base_effort)
    ("r1_distill_cot-train.txt", "math", 3500, "high"),
    ("smoltalk2_think-train.txt", "chat_think", 3500, "low"),
    ("smoltalk2_chat-train.txt", "chat_open", 2500, "low"),
    ("smolchat-train.txt", "smolchat", 2000, "low"),
    ("alpaca_cleaned-train.txt", "instruct", 2500, "low"),
)

PREVIEW_PLAN: tuple[tuple[str, str, int, str], ...] = (
    ("r1_distill_cot-train.txt", "math", 1, "high"),
    ("smoltalk2_think-train.txt", "chat_think", 1, "low"),
    ("smoltalk2_chat-train.txt", "chat_open", 1, "low"),
    ("smolchat-train.txt", "smolchat", 1, "low"),
    ("alpaca_cleaned-train.txt", "instruct", 1, "low"),
)

_LATEX_RE = re.compile(r"\\\(|\\\)|\\\[|\\\]|\\boxed\{|\\frac\{|\\times|\\div|\\text\{|\$\$")
_PROMPT_HEAVY_LATEX_RE = re.compile(r"\\(?:textbf|begin|frac|quad|left|right|sqrt|sum|int)\b|\$\$")
_MD_HEAD_RE = re.compile(r"(?:^|\n)\s*(?:#{1,4}\s|---\s*$|\*\*\d+\.|\-\s+\*\*|\*\s+\*\*)", re.M)
_BOLD_SPAM_RE = re.compile(r"\*\*[^*\n]{1,60}\*\*")
_TAG_LEAK_RE = re.compile(r"<\|(?:reply|user|think|/think|endoftext|call|res|err)[^>]*>|<(?:think|end|eot|user|asst)>", re.I)
_META_LEAK_RE = re.compile(
    r"\b(?:reference (?:answer|list|summary|solution|text|scratchpad|reply)|the reference|from the reference|"
    r"source is|source prompt|no markdown|plain[- ]text summary|avoid markdown|without markdown|"
    r"flagged before|previous draft|got rejected|was rejected|prior attempt|last attempt|"
    r"this assistant'?s job is|my (?:actual )?scope is|my job is (?:pizza|travel|booking|ordering)|only handle pizza|"
    r"same pattern as the .{1,40} examples?)\b",
    re.I,
)
_EN_PROOF_WORDS = frozenset({
    "the", "and", "for", "that", "with", "you", "this", "from", "have", "has", "was", "were",
    "are", "not", "but", "what", "how", "why", "who", "when", "where", "which", "can", "could",
    "would", "should", "will", "your", "their", "there", "about", "into", "please", "write",
    "explain", "tell", "help", "make", "find", "list", "show", "need", "want", "give", "create",
    "describe", "provide", "summarize", "summarise", "compare", "hello", "thanks", "thank", "yes",
    "they", "them", "these", "those", "some", "more", "most", "very", "just", "also", "then",
    "than", "only", "other", "such", "each", "many", "much", "over", "between", "through",
    "using", "include", "response", "sentence", "sentences", "paragraph", "words", "story",
    "question", "answer", "following", "below", "above", "true", "false", "given",
})
_NON_EN_HINT_RE = re.compile(
    r"[¿¡]|(?:\b(?:cual|cuál|cómo|qué|dónde|cuándo|por qué|para|pero|también|sobre|está|están|"
    r"una|los|las|del|qu'il|qu'y|est-ce|dans|avec|pour|sont|cette|être|nicht|und|oder|sind|eine|"
    r"einen|warum|welche|wieviele|maak|zijn|wordt|een|het|van|naar|apakah|maksud|tidak|yang|"
    r"dengan|untuk|adalah|inona|soomaaliya|olá|você|quali|quale|della|degli|sono|essere)\b)",
    re.I,
)
_ASK_FOREIGN_RE = re.compile(
    r"\b(?:translate|translation|practice\s+my|in\s+(?:spanish|french|german|italian|portuguese|dutch|swedish|japanese|chinese|korean|arabic|russian))\b",
    re.I,
)


def _looks_english(text: str) -> bool:
    """Reject non-English prompts (Hausa, Malagasy, Malay, Spanish, French, Dutch, CJK, Cyrillic, etc.)."""
    s = (text or "").strip()
    if not s:
        return False
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    if len(s) >= 12 and (non_ascii / len(s)) > 0.10:
        return False
    words = re.findall(r"[a-zA-Z]+", s.lower())
    if len(words) >= 3:
        en_hits = sum(1 for w in words if w in _EN_PROOF_WORDS)
        if en_hits == 0:
            return False
        foreign_hits = len(_NON_EN_HINT_RE.findall(s))
        if foreign_hits >= 2 and not _ASK_FOREIGN_RE.search(s) and (en_hits / len(words)) < 0.15:
            return False
    return True


_ORPHAN_EMAIL_START_RE = re.compile(
    r"^\s*(?:"
    r"Subject:\s*"
    r"|(?:Hi|Hello|Hey|Dear|Good\s+(?:morning|afternoon|evening))\s+"
    r"(?:(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+)?[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+)?\s*[,!]"
    r"|(?:(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+)[A-Z][a-zA-Z'\-]+\s*[,!]"
    r"|[A-Z][a-zA-Z'\-]+\s*[,!]\s*\n\s*\n"
    r")"
)
_ORPHAN_SIGNOFF_RE = re.compile(
    r"(?m)\n\s*(?:Best(?:\s+regards|\s+wishes)?|Warm(?:ly|\s+regards)?|Kind\s+regards|Sincerely|Regards|"
    r"Cheers|Thanks(?:\s+again)?|Thank\s+you|Take\s+care|Talk\s+soon|All\s+the\s+best|Yours(?:\s+\w+)?)[,!.\s]*\n"
    r"\s*(?:(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+)?[A-Z][a-zA-Z'\-]+",
    re.I,
)
_ORPHAN_SOCIAL_RE = re.compile(
    r"^\s*(?:[\U0001F300-\U0001FAFF\u2600-\u27BF]\s*)?(?:"
    r"I(?:'m| am)\s+(?:thrilled|excited|delighted|happy|proud|pleased)\s+to\s+(?:share|announce)"
    r"|Excited\s+to\s+(?:share|announce)"
    r"|Just\s+(?:attended|had|finished|got|returned|wrapped)\s+(?:an?\s+|from\s+)?"
    r"|(?:I\s+recently|Earlier\s+this\s+week|Last\s+(?:week|month|weekend)|This\s+(?:week|month|weekend)),?\s+"
    r"(?:I\s+)?(?:had\s+(?:the\s+privilege|a\s+fascinating|an?\s+)|attended|presented|visited|wrapped)"
    r")\b",
    re.I,
)
_EXPLICIT_LEAD_INSTR_RE = re.compile(
    r"\b(?:rewrite|summarize|summarise|edit|revise|proofread|improve|tighten|shorten|translate|"
    r"classify|extract|convert|explain|describe|list|write|create|draft|generate|provide|give|tell|help|"
    r"analyze|analyse|review|compare|suggest|recommend|identify|find|calculate|solve|design|make|outline|"
    r"please|can you|could you|would you|how (?:do|can|should)|what (?:is|are)|why (?:is|are))\b",
    re.I,
)
_HASHTAG_POST_RE = re.compile(r"(?:#[A-Z][a-zA-Z0-9]{2,}\s*){2,}")


def _is_orphan_prompt(p0: str) -> bool:
    """Reject stripped-system-prompt emails and social/LinkedIn posts with no user instruction."""
    s = (p0 or "").strip()
    if not s:
        return True
    first_line = s.splitlines()[0]
    if _EXPLICIT_LEAD_INSTR_RE.search(first_line[:160]):
        return False
    if _ORPHAN_EMAIL_START_RE.match(s):
        return True
    if _ORPHAN_SIGNOFF_RE.search(s) and len(s.splitlines()) >= 3:
        return True
    if _ORPHAN_SOCIAL_RE.match(s):
        return True
    if _HASHTAG_POST_RE.search(s) and not _EXPLICIT_LEAD_INSTR_RE.search(s[:220]):
        return True
    return False
_TRIVIAL_GREET_RE = re.compile(
    r"^(?:hi|hello|hey|yo|sup|howdy|good (?:morning|afternoon|evening)|thanks?|thank you|thx|ok(?:ay)?|cool|great|bye|goodbye)[!.,?\s]*$",
    re.I,
)
_PROMPT_WANTS_CODE_OR_MD_RE = re.compile(r"\b(?:markdown|bullet|table|json|html|code|python|javascript|sql|bash|yaml|csv|latex)\b", re.I)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}")
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def win_host_ip() -> str:
    try:
        with open("/proc/net/route") as f:
            for line in f:
                p = line.split()
                if len(p) > 2 and p[1] == "00000000":
                    g = int(p[2], 16)
                    return ".".join(str((g >> (8 * i)) & 255) for i in range(4))
    except OSError:
        pass
    return "127.0.0.1"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_latex_num(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace(",", "").strip()
    return s


def extract_gold_math(text: str) -> str | None:
    """Extract canonical numeric/fraction gold answer from R1-style math solution."""
    if not text:
        return None
    m_all = _BOXED_RE.findall(text)
    if m_all:
        cand = _clean_latex_num(m_all[-1])
        m = _NUM_RE.fullmatch(cand)
        if m:
            return m.group(0).replace(",", "")
        nums = _NUM_RE.findall(cand)
        if len(nums) == 1:
            return nums[0].replace(",", "")
    # Fallback: last line standalone number / "answer is X"
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    m = re.search(r"(?:answer|result|factor|cost|total|value)\s+(?:is|=)\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?)", tail, re.I)
    if m:
        return m.group(1).replace(",", "")
    return None


def _num_equiv(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return Fraction(a) == Fraction(b)
    except Exception:
        return False


def answer_preserves_gold(answer: str, gold: str | None) -> bool:
    if not gold:
        return True
    nums = [n.replace(",", "") for n in _NUM_RE.findall(answer)]
    if not nums:
        return False
    return any(_num_equiv(n, gold) for n in nums)


def _format_exemplar(ann: dict) -> str:
    turns = ann.get("turns") or [{
        "prompt": ann.get("prompt", ""),
        "unified_think": ann.get("unified_think", ""),
        "unified_answer": ann.get("unified_answer") or ann.get("original_answer", ""),
        "want_think": ann.get("want_think", "always"),
    }]
    lines = []
    for i, t in enumerate(turns):
        pr = (t.get("prompt") or "").strip()
        th = (t.get("unified_think") or "").strip()
        ans = (t.get("unified_answer") or t.get("original_answer") or "").strip()
        if len(ans) > 360:
            ans = ans[:357].rsplit(" ", 1)[0] + "..."
        lines.append(f"  Turn {i+1} User: {pr}")
        lines.append(f"  Turn {i+1} JSON: " + json.dumps({
            "want_think": bool(th),
            "think": th,
            "answer": ans,
        }, ensure_ascii=False))
    return "\n".join(lines)


def build_system_prompt(profile: str, anns: list[dict], style: dict) -> str:
    """Build a compact, cache-friendly per-profile system prompt seeded with user Studio exemplars."""
    by_fam: dict[str, list[dict]] = {}
    for a in anns:
        by_fam.setdefault(a.get("family_id", ""), []).append(a)

    picked: list[dict] = []
    if profile == "math":
        for fid in ("real:r1_distill_cot-train.txt", "synth:fractions", "synth:igsm", "synth:arith"):
            picked.extend(by_fam.get(fid, [])[:2])
        picked = picked[:4]
        task_rules = (
            "- Target model is a tiny 19M SLM. Convert verbose/LaTeX solutions into plain ASCII math.\n"
            "- STRICTLY NO LaTeX (no \\(, \\), \\[, \\], \\boxed, \\frac, $$) and NO Markdown (no **, ###, numbered headers).\n"
            "- Keep `think` between 25 and 100 tokens: brief varied goal opener (vary naturally—do not always start with the exact same words), step-by-step arithmetic, occasional brief check, concluding with the exact answer.\n"
            "- Keep `answer` crisp plain prose (1-2 sentences) preserving the EXACT final number/value from the reference solution.\n"
            "- For ~20% of multi-step problems, include an optional `followup` object: `{\"user\": \"Can you tell me how?\", \"think\": \"...\", \"answer\": \"...\"}` explaining the steps briefly in plain text; otherwise set `\"followup\": null`."
        )
    elif profile == "chat_think":
        for fid in ("real:smoltalk2_think-train.txt", "real:smoltalk2_chat-train.txt", "chat:transcript_fix"):
            picked.extend(by_fam.get(fid, [])[:2])
        picked = picked[:3]
        task_rules = (
            "- Replace bloated 300+ token Markdown essays and meta-preamble ('Okay, the user is asking...', 'Let me start by...', 'Avoid any markdown') with grounded, compact reasoning.\n"
            "- STRICTLY NO Markdown headings (###), horizontal rules (---), bold bullet lists, or emoji spam (unless the user explicitly asks for markdown/code).\n"
            "- If the prompt is a trivial greeting/thanks/ack ('Hi', 'Thanks'), set `want_think: false`, `think: \"\"`, and give a brief warm reply.\n"
            "- If the user asks for advice or local/personal info that is missing key constraints (e.g., budget, location, setup), reason about what is missing in `think` (30-95 tokens), ask 1 concise clarifying question in `answer`, and optionally provide a realistic 2nd turn in `followup` (`{\"user\": \"...\", \"think\": \"...\", \"answer\": \"...\"}`) showing how you answer once clarified.\n"
            "- Otherwise write a focused 25-95 token `think` (anchor user's goal/constraints, pick the clearest points) and a concise plain-prose `answer` (2-5 clean sentences, <=180 tokens)."
        )
    elif profile in ("chat_open", "smolchat"):
        for fid in ("real:smoltalk2_chat-train.txt", "real:smolchat-train.txt", "real:smoltalk2_think-train.txt"):
            picked.extend(by_fam.get(fid, [])[:2])
        picked = picked[:3]
        task_rules = (
            "- Rewrite the conversation turn(s) in our unified compact style for a 19M SLM.\n"
            "- STRICTLY NO Markdown headings (###), bold bullet walls (**1.**), or meta-preamble ('Okay, the user...').\n"
            "- Never hallucinate real-time info (weather, live prices, current location); spot the missing info in `think` and ask or explain honestly.\n"
            "- Route trivial greetings/acks/simple 1-fact replies to fast-path (`want_think: false`, `think: \"\"`).\n"
            "- For substantive turns, write a crisp 20-85 token `think` (varied natural phrasing, grounded in prompt entities/constraints) and tighten long essays into clean plain prose (2-6 sentences, <=180 tokens)."
        )
    else:  # instruct (alpaca_cleaned)
        for fid in ("real:alpaca_cleaned-train.txt", "real:r1_distill_cot-train.txt", "real:smolchat-train.txt"):
            picked.extend(by_fam.get(fid, [])[:1])
        picked = picked[:3]
        task_rules = (
            "- Rewrite instruction-response pairs into unified plain-text style for a 19M SLM.\n"
            "- STRICTLY NO LaTeX or Markdown bullet walls unless the user explicitly requested code/markdown/table.\n"
            "- Fast-path (~35%): for trivial 1-step facts, simple definitions, or direct rewrites, set `want_think: false`, `think: \"\"`, and give a crisp direct `answer`.\n"
            "- Reasoning/classification/multi-constraint tasks: set `want_think: true`, write a grounded 20-85 token `think` with varied natural openings, and give a clear concise `answer` (1-5 sentences, <=180 tokens)."
        )

    principles = "\n".join(f"- {p}" for p in style.get("principles", [])[:6])
    ex_block = "\n\n".join(f"Example {i+1}:\n{_format_exemplar(a)}" for i, a in enumerate(picked))
    return (
        "You are a precision data distiller creating clean training data for a 19M-parameter looped Small Language Model (slm).\n"
        "Follow the user's house style strictly:\n"
        f"{principles}\n\n"
        "Profile rules:\n"
        f"{task_rules}\n\n"
        "User's gold exemplars (match this voice, brevity, and plain-text clarity, while varying natural opening phrasing so traces don't sound robotic):\n"
        f"{ex_block}\n\n"
        "Output ONLY a valid JSON object matching the exact schema requested by the user message. "
        "Do not wrap JSON in markdown code fences. Do not include `<think>` or `<|reply|>` tags inside any string value. "
        "CRITICAL: NEVER mention 'the reference', 'reference list/answer/summary', 'source prompt', 'JSON', 'no markdown', 'plain text', or any prior draft/rejection inside `think` or `answer`. "
        "Always reply as a general helpful assistant — NEVER adopt an unstated narrow roleplay persona (like pizza ordering or travel-booking-only) even if the reference answer does."
    )


def format_marked_record(turns: list[dict]) -> str:
    out = []
    for i, t in enumerate(turns):
        head = t["prompt"].strip() if i == 0 else f"<|user|>\n{t['prompt'].strip()}"
        th = (t.get("think") or "").strip() if t.get("want_think", True) else ""
        ans = t["answer"].strip()
        body = f"<|think|>{th}<|/think|>{ans}" if th else ans
        out.append(f"{head}\n<|reply|>\n{body}")
    return "\n".join(out) + "\n<|endoftext|>\n"


def _call_qwen(
    api_base: str,
    system_prompt: str,
    user_msg: str,
    *,
    effort: str,
    max_tokens: int = 1024,
    temperature: float = 0.5,
    timeout: int = 180,
) -> tuple[dict, dict]:
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "reasoning_effort": effort,
        "response_format": {"type": "json_object"},
        "max_tokens": max_tokens,
        "temperature": temperature,
        "cache_prompt": True,
    }
    raw_body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"{api_base}/v1/chat/completions",
                data=raw_body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            content = (data["choices"][0]["message"].get("content") or "").strip()
            # Strip accidental code fences if any
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise ValueError("JSON root is not an object")
            return parsed, (data.get("timings") or {})
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = e
            time.sleep(min(2.0 * (2 ** attempt), 15.0))
        except Exception as e:
            raise ValueError(f"bad_json: {e}") from e
    raise RuntimeError(f"API unreachable after retries: {last_err}")


def validate_turns(
    turns: list[dict],
    studio: DataStudio,
    *,
    profile: str,
    gold_math: str | None = None,
    max_think_toks: int = 145,
    max_ans_toks: int = 260,
) -> tuple[bool, str, list[dict]]:
    if not turns:
        return False, "empty_turns", []
    lints = []
    for idx, t in enumerate(turns):
        pr = (t.get("prompt") or "").strip()
        ans = (t.get("answer") or "").strip()
        wt_bool = bool(t.get("want_think", False))
        th = (t.get("think") or "").strip() if wt_bool else ""
        if not pr or not ans:
            return False, f"turn_{idx}_empty_prompt_or_answer", []
        if wt_bool and not th:
            return False, f"turn_{idx}_want_think_true_but_empty_think", []
        if _TAG_LEAK_RE.search(th) or _TAG_LEAK_RE.search(ans):
            return False, f"turn_{idx}_protocol_tag_leak", []
        if _META_LEAK_RE.search(th) or _META_LEAK_RE.search(ans):
            return False, f"turn_{idx}_meta_or_reference_leak", []
        if _LATEX_RE.search(th) or _LATEX_RE.search(ans):
            return False, f"turn_{idx}_latex_detected", []
        wants_fmt = bool(_PROMPT_WANTS_CODE_OR_MD_RE.search(pr))
        if not wants_fmt:
            if _MD_HEAD_RE.search(th) or _MD_HEAD_RE.search(ans):
                return False, f"turn_{idx}_markdown_headings_or_bold_list", []
            if len(_BOLD_SPAM_RE.findall(ans)) >= 2 or "**" in th:
                return False, f"turn_{idx}_markdown_bold_slop", []
        wt = "never" if not th else "always"
        lint = studio.lint_cot(pr, th, ans, want_think=wt)
        if lint["status"] != "clean":
            codes = ",".join(i["code"] for i in lint["issues"])
            return False, f"turn_{idx}_lint_{lint['status']}:{codes}", []
        if lint["think_toks"] > max_think_toks:
            return False, f"turn_{idx}_think_too_long:{lint['think_toks']}>{max_think_toks}", []
        if lint["answer_toks"] > max_ans_toks and not wants_fmt:
            return False, f"turn_{idx}_answer_too_long:{lint['answer_toks']}>{max_ans_toks}", []
        if idx == 0 and profile == "math" and gold_math is not None:
            if not answer_preserves_gold(ans, gold_math):
                return False, f"math_gold_mismatch:expected_{gold_math}", []
        lints.append(lint)
    return True, "ok", lints


@dataclass
class WorkItem:
    src_file: str
    profile: str
    record_idx: int
    base_effort: str
    turns: list[dict]
    gold_math: str | None


def _build_user_message(item: WorkItem, want_followup: bool, retry_feedback: str = "") -> str:
    src_turns = item.turns[:3]
    if len(src_turns) == 1:
        t0 = src_turns[0]
        pr = t0["prompt"].strip()
        ref_ans = (t0.get("answer") or "").strip()
        if len(ref_ans) > 1200:
            ref_ans = ref_ans[:1200] + " ..."
        ref_th = (t0.get("think") or "").strip()
        if len(ref_th) > 600:
            ref_th = ref_th[:600] + " ..."
        lines = [
            f"Source Prompt:\n{pr}",
            f"\nReference Answer (for factual/numeric grounding only — rewrite cleanly in plain text, NO markdown/LaTeX):\n{ref_ans}",
        ]
        if item.gold_math:
            lines.append(f"\nVerified final numeric answer to preserve exactly: {item.gold_math}")
        if ref_th and item.profile == "math":
            lines.append(f"\nReference Scratchpad (extract exact steps concisely):\n{ref_th}")
        if want_followup:
            lines.append(
                "\nReturn strict JSON with keys: "
                "`want_think` (bool), `think` (string, empty if want_think is false), `answer` (string), "
                "and `followup` (an object `{\"user\": str, \"think\": str, \"answer\": str}` adding a natural 2nd turn like 'Can you tell me how?' or a user clarification reply, or null if unnatural)."
            )
        else:
            lines.append(
                "\nReturn strict JSON with keys: "
                "`want_think` (bool), `think` (string, empty if want_think is false), `answer` (string), `followup` (null)."
            )
    else:
        # Multi-turn source dialogue (2-3 turns)
        blocks = []
        for i, t in enumerate(src_turns):
            ra = (t.get("answer") or "").strip()
            if len(ra) > 700:
                ra = ra[:700] + " ..."
            blocks.append(f"Turn {i+1} User: {t['prompt'].strip()}\nTurn {i+1} Reference Answer: {ra}")
        lines = [
            "Rewrite each turn of this multi-turn conversation cleanly in our unified style.",
            "\n\n".join(blocks),
            '\nReturn strict JSON: `{"turns": [{"want_think": bool, "think": str, "answer": str}, ...]}` '
            f"with exactly {len(src_turns)} entries matching Turn 1..{len(src_turns)} in order.",
        ]
    if retry_feedback:
        lines.append(f"\nSTRICT REQUIREMENT (must satisfy `{retry_feedback}` — do NOT mention this constraint in your think or answer).")
    return "\n".join(lines)


def process_item(
    item: WorkItem,
    *,
    api_base: str,
    system_prompt: str,
    studio: DataStudio,
    seed: int,
) -> tuple[bool, dict]:
    r = random.Random(seed ^ (item.record_idx * 2654435761))
    src_turns = item.turns[:3]

    # Deterministic fast-path for pure trivial 1-turn greetings
    if len(src_turns) == 1 and _TRIVIAL_GREET_RE.fullmatch(src_turns[0]["prompt"].strip()):
        effort = "off"
    elif item.profile == "instruct" and len(src_turns[0]["prompt"]) < 90 and r.random() < 0.30:
        effort = "low"
    else:
        effort = item.base_effort

    want_followup = (
        len(src_turns) == 1
        and (
            (item.profile == "math" and r.random() < 0.18)
            or (item.profile == "chat_think" and r.random() < 0.25)
        )
    )

    feedback = ""
    last_reason = ""
    timings_last: dict = {}
    used_effort = effort
    for retry_idx in range(2):
        used_effort = effort if retry_idx == 0 else ("high" if effort == "low" else ("xhigh" if effort == "high" else "low"))
        msg = _build_user_message(item, want_followup=(want_followup and retry_idx == 0), retry_feedback=feedback)
        try:
            obj, timings_last = _call_qwen(
                api_base,
                system_prompt,
                msg,
                effort=used_effort,
                max_tokens=1800 if len(src_turns) == 1 else 2400,
                temperature=0.45 if retry_idx == 0 else 0.25,
            )
        except Exception as e:
            last_reason = str(e)[:120]
            feedback = last_reason
            continue

        out_turns: list[dict] = []
        if len(src_turns) == 1:
            wt = bool(obj.get("want_think", False))
            th = (obj.get("think") or "").strip() if wt else ""
            ans = (obj.get("answer") or "").strip()
            out_turns.append({"prompt": src_turns[0]["prompt"].strip(), "want_think": wt, "think": th, "answer": ans})
            fu = obj.get("followup")
            if isinstance(fu, dict) and fu.get("user") and fu.get("answer"):
                fu_th = (fu.get("think") or "").strip()
                out_turns.append({
                    "prompt": str(fu["user"]).strip(),
                    "want_think": bool(fu_th),
                    "think": fu_th,
                    "answer": str(fu["answer"]).strip(),
                })
        else:
            raw_list = obj.get("turns")
            if not isinstance(raw_list, list) or len(raw_list) != len(src_turns):
                last_reason = f"turn_count_mismatch:got_{type(raw_list).__name__}"
                feedback = last_reason
                continue
            for st, rt in zip(src_turns, raw_list):
                if not isinstance(rt, dict):
                    continue
                wt = bool(rt.get("want_think", False))
                th = (rt.get("think") or "").strip() if wt else ""
                ans = (rt.get("answer") or "").strip()
                out_turns.append({"prompt": st["prompt"].strip(), "want_think": wt, "think": th, "answer": ans})

        ok, reason, lints = validate_turns(
            out_turns,
            studio,
            profile=item.profile,
            gold_math=item.gold_math,
        )
        if ok:
            return True, {
                "src_file": item.src_file,
                "profile": item.profile,
                "record_idx": item.record_idx,
                "effort": used_effort,
                "retries": retry_idx,
                "gold_math": item.gold_math,
                "turns": out_turns,
                "lint": lints,
                "marked": format_marked_record(out_turns),
                "timings": {
                    k: round(v, 2) if isinstance(v, float) else v
                    for k, v in timings_last.items()
                    if k in ("prompt_per_second", "predicted_per_second", "predicted_n", "prompt_n", "draft_n", "draft_n_accepted")
                },
                "ts": _now_iso(),
            }
        last_reason = reason
        feedback = reason

    return False, {
        "src_file": item.src_file,
        "profile": item.profile,
        "record_idx": item.record_idx,
        "effort": used_effort,
        "reason": last_reason,
        "prompt_preview": src_turns[0]["prompt"][:160],
        "gold_math": item.gold_math,
        "ts": _now_iso(),
    }


def select_work_items(
    src_file: str,
    profile: str,
    target_n: int,
    base_effort: str,
    done_keys: set[tuple[str, int]],
    seed: int,
) -> list[WorkItem]:
    path = MIX18_DIR / src_file
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")
    # First pass: collect valid candidate records (streaming, keeping compact turn dicts)
    all_cands: list[tuple[int, list[dict], str | None]] = []
    for rec_idx, raw in iter_records(path):
        if (src_file, rec_idx) in done_keys:
            continue
        turns = parse_record_turns(raw, how="qa")
        if not turns or turns[0].get("is_prose"):
            continue
        p0 = turns[0]["prompt"].strip()
        a0 = turns[0]["answer"].strip()
        if len(p0) < 4 or len(p0) > 1500 or not a0:
            continue
        if not _looks_english(p0):
            continue
        if profile in ("chat_open", "smolchat", "chat_think") and _is_orphan_prompt(p0):
            continue
        if profile == "math" and _PROMPT_HEAVY_LATEX_RE.search(p0):
            continue
        gold_math = extract_gold_math(a0) if profile == "math" else None
        if profile == "math" and gold_math is None:
            continue  # only distill math rows where we have a verifiable gold number
        all_cands.append((rec_idx, turns, gold_math))

    r = random.Random(f"select:{src_file}:{seed}")
    r.shuffle(all_cands)
    picked = all_cands[:target_n]
    return [
        WorkItem(
            src_file=src_file,
            profile=profile,
            record_idx=rec_idx,
            base_effort=base_effort,
            turns=turns,
            gold_math=gold_math,
        )
        for rec_idx, turns, gold_math in picked
    ]


def load_done_keys(out_dir: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    for p in list(out_dir.glob("*.jsonl")):
        try:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if "src_file" in obj and "record_idx" in obj:
                        done.add((obj["src_file"], int(obj["record_idx"])))
        except Exception:
            continue
    return done


def run_plan(
    plan: tuple[tuple[str, str, int, str], ...],
    *,
    api_base: str,
    out_dir: Path,
    workers: int,
    seed: int,
    preview_print: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    studio = DataStudio(ROOT)
    anns = studio.get_annotations()
    style = studio.get_style_guide()

    # Check server health upfront
    with urllib.request.urlopen(f"{api_base}/health", timeout=10) as r:
        assert r.status == 200, f"Server health failed: {r.status}"

    done_keys = load_done_keys(out_dir)
    t_start = time.perf_counter()
    totals = {
        "started_at": _now_iso(),
        "api_base": api_base,
        "workers": workers,
        "accepted": 0,
        "rejected": 0,
        "fast_path_turns": 0,
        "think_turns": 0,
        "retries": 0,
        "gen_tokens": 0,
        "by_file": {},
    }
    lock = threading.Lock()
    rej_path = out_dir / "rejected.jsonl"
    status_path = out_dir / "status.json"

    for src_file, profile, target_n, base_effort in plan:
        stem = src_file.replace("-train.txt", "")
        jsonl_path = out_dir / f"{stem}-unified.jsonl"
        txt_path = out_dir / f"{stem}-unified.txt"
        already = sum(1 for (sf, _) in done_keys if sf == src_file)
        need = max(0, target_n - already)
        print(f"\n=== [{stem}] profile={profile} target={target_n} already={already} remaining={need} effort={base_effort} ===", flush=True)
        if need == 0:
            totals["by_file"][src_file] = {"accepted": already, "rejected": 0, "skipped_done": True}
            continue

        sys_prompt = build_system_prompt(profile, anns, style)
        items = select_work_items(src_file, profile, need, base_effort, done_keys, seed)
        print(f"Selected {len(items)} candidates (sys_prompt={studio.count_tokens(sys_prompt)} slm-toks). Dispatching {workers} workers...", flush=True)

        f_ok = 0
        f_rej = 0
        f_t0 = time.perf_counter()

        with jsonl_path.open("a", encoding="utf-8") as jf, \
             txt_path.open("a", encoding="utf-8") as tf, \
             rej_path.open("a", encoding="utf-8") as rf, \
             ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(process_item, it, api_base=api_base, system_prompt=sys_prompt, studio=studio, seed=seed)
                for it in items
            ]
            for done_i, fut in enumerate(as_completed(futs), 1):
                ok, rec = fut.result()
                with lock:
                    if ok:
                        jf.write(json.dumps({k: v for k, v in rec.items() if k != "marked"}, ensure_ascii=False) + "\n")
                        jf.flush()
                        tf.write(rec["marked"])
                        tf.flush()
                        f_ok += 1
                        totals["accepted"] += 1
                        totals["retries"] += int(rec.get("retries", 0))
                        totals["gen_tokens"] += int(rec.get("timings", {}).get("predicted_n", 0))
                        for t in rec["turns"]:
                            if t.get("want_think") and t.get("think"):
                                totals["think_turns"] += 1
                            else:
                                totals["fast_path_turns"] += 1
                        if preview_print:
                            print(f"\n--- PREVIEW [{src_file} #{rec['record_idx']}] effort={rec['effort']} retries={rec['retries']} timings={rec['timings']} ---")
                            print(rec["marked"].rstrip())
                    else:
                        rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        rf.flush()
                        f_rej += 1
                        totals["rejected"] += 1
                        if preview_print:
                            print(f"\n--- REJECTED [{src_file} #{rec['record_idx']}] reason={rec['reason']} ---")

                    if done_i % 25 == 0 or done_i == len(items):
                        dt_f = max(0.01, time.perf_counter() - f_t0)
                        dt_all = max(0.01, time.perf_counter() - t_start)
                        rate_hr = (done_i / dt_f) * 3600.0
                        acc_pct = 100.0 * f_ok / max(1, f_ok + f_rej)
                        agg_tps = totals["gen_tokens"] / dt_all
                        rem_hr = (len(items) - done_i) / max(1.0, rate_hr)
                        print(
                            f"[{stem}] {done_i}/{len(items)} | ok={f_ok} rej={f_rej} ({acc_pct:.1f}%) | "
                            f"{rate_hr:.0f} rec/hr | agg~{agg_tps:.1f} tok/s | rem~{rem_hr:.2f}h",
                            flush=True,
                        )
                        totals["by_file"][src_file] = {"accepted": f_ok, "rejected": f_rej, "done": done_i, "target": len(items)}
                        totals["updated_at"] = _now_iso()
                        totals["elapsed_s"] = round(dt_all, 1)
                        status_path.write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")

    # Build combined native marked .txt when running multi-file batch
    comb_path = out_dir / "unified_cot_all-train.txt"
    total_lines = 0
    with comb_path.open("w", encoding="utf-8") as cf:
        for p in sorted(out_dir.glob("*-unified.txt")):
            data = p.read_text(encoding="utf-8")
            cf.write(data)
            total_lines += data.count("<|endoftext|>")
    totals["combined_txt"] = str(comb_path)
    totals["combined_records"] = total_lines
    totals["finished_at"] = _now_iso()
    totals["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    status_path.write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE: accepted={totals['accepted']} rejected={totals['rejected']} combined={total_lines} recs -> {comb_path}", flush=True)
    return totals


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local Qwen4-35B-A3B unified CoT distiller for slm.")
    ap.add_argument("--api-base", default=None, help="OpenAI-compatible llama-server base URL (auto-detects WSL gateway).")
    ap.add_argument("--preset", choices=("preview", "overnight"), default=None)
    ap.add_argument("--preview", action="store_true", help="Shorthand for --preset preview with stdout printing.")
    ap.add_argument("--file", default=None, help="Single source file in data/mix18/train/ (e.g. r1_distill_cot-train.txt).")
    ap.add_argument("--profile", choices=("math", "chat_think", "chat_open", "smolchat", "instruct"), default="chat_open")
    ap.add_argument("--n", type=int, default=100, help="Target records for single-file mode.")
    ap.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default="high")
    ap.add_argument("--workers", type=int, default=4, help="Parallel request workers (match llama-server -np).")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    api_base = (args.api_base or f"http://{win_host_ip()}:8080").rstrip("/")
    if args.preview or args.preset == "preview":
        out_dir = args.out_dir or (DEFAULT_OUT_DIR / "preview")
        # Clear previous preview so fresh preview always runs
        if out_dir.exists() and args.out_dir is None:
            for p in out_dir.glob("*"):
                if p.is_file():
                    p.unlink()
        run_plan(PREVIEW_PLAN, api_base=api_base, out_dir=out_dir, workers=args.workers, seed=args.seed, preview_print=True)
        return 0
    if args.preset == "overnight":
        out_dir = args.out_dir or DEFAULT_OUT_DIR
        run_plan(OVERNIGHT_PLAN, api_base=api_base, out_dir=out_dir, workers=args.workers, seed=args.seed, preview_print=False)
        return 0
    if args.file:
        out_dir = args.out_dir or DEFAULT_OUT_DIR
        run_plan(((args.file, args.profile, args.n, args.effort),), api_base=api_base, out_dir=out_dir, workers=args.workers, seed=args.seed, preview_print=False)
        return 0
    ap.error("Specify --preview, --preset overnight, or --file <name>.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
