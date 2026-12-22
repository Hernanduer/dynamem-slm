"""Core backend for SLM Data & CoT Studio:
- Live synthetic task catalog & sampler (`slm.tasks`)
- Streaming real-corpus & mix-manifest navigator (`data/mix/*.json`, `data/mix18/train/*.txt`)
- Automated external-CoT & boilerplate audit
- Live CoT style linter with real model tokenizer counts
- Persistent family rules & prompt-family CoT exemplar store (`data/cot_studio/`)
- Chat transcript reader (`.slm/transcript/session_*.json`)
- Post-processing exporter for SFT training files & synthetic-generator blueprints
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import uuid


# ---------------------------------------------------------------------------
# Path & Tokenizer Setup
# ---------------------------------------------------------------------------

def resolve_roots(code_root: Path | None = None, repo_root: Path | None = None) -> tuple[Path, Path]:
    """Return `(code_root, repo_root)` where `code_root` holds `slm/tasks.py` and `repo_root` holds `data/`."""
    here = Path(__file__).resolve()
    c_root = Path(code_root).resolve() if code_root else here.parents[2]
    if repo_root is not None:
        r_root = Path(repo_root).resolve()
    else:
        # Handle worktree layout `<repo>/build/wt-main/tools/data_studio/catalog.py`
        cand = c_root
        if (cand / "data" / "mix").exists() and (cand / "runs" / "local").exists():
            r_root = cand
        elif len(cand.parents) >= 2 and (cand.parents[1] / "data" / "mix").exists():
            r_root = cand.parents[1]
        else:
            r_root = cand
    if str(c_root) not in sys.path:
        sys.path.insert(0, str(c_root))
    return c_root, r_root


_BOILERPLATE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("meta_preamble", re.compile(r"\bokay,?\s+the\s+user\s+(?:is\s+(?:a|asking)|wants|mentioned|just\s+asked)", re.I)),
    ("recall_filler", re.compile(r"\blet\s+me\s+start\s+by\s+(?:recalling|understanding|breaking|considering)", re.I)),
    ("meta_formatting", re.compile(r"\bavoid\s+(?:any\s+)?markdown\b|\bavoid\s+jargon\b|\bwithout\s+being\s+too\s+(?:technical|verbose)\b", re.I)),
    ("structure_filler", re.compile(r"\blet\s+me\s+structure\s+(?:this|each)\b|\bstructure\s+the\s+response\b", re.I)),
    ("generic_filler", re.compile(r"^\s*answer\s+the\s+user'?s\s+question\s+clearly\s+and\s+concisely\.?\s*$", re.I)),
    ("closing_filler", re.compile(r"\balright,?\s+that\s+should\s+cover\b|\blet\s+me\s+put\s+this\s+all\s+together\b", re.I)),
    ("wait_ramble", re.compile(r"\bwait,?\s+but\s+the\s+user\s+might\s+not\s+know\b", re.I)),
]

_BUILTIN_OPS = ("load", "read", "write", "append", "ls")
_PLANNED_OPS = ("web", "weather", "python", "calc")
_OP_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,23}$")
_MAX_TOOL_CALLS = 6
_MAX_TOOL_RESULT_CHARS = 280

_MARKDOWN_SLOP_RE = re.compile(r"(?:^|\n)\s*(?:#{1,4}\s|\*\*\d+\.|\-\s+\*\*)", re.M)
_COMPACT_LOOP_RE = re.compile(r"(.{1,6})\1{4,}")
_DSL_LEAK_RE = re.compile(r"<(?:load|read|write|append|ls|exists|think|end|user|asst|eot)>|\b(?:set_var|lookup_key|op_eval)\b", re.I)
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "into", "are", "was", "were", "have",
    "has", "had", "not", "but", "all", "can", "will", "then", "than", "what", "which", "who",
    "where", "when", "why", "how", "does", "did", "true", "false", "yes", "no", "about", "there",
    "their", "they", "them", "she", "her", "his", "him", "its", "our", "your", "you", "one",
    "two", "three", "only", "also", "some", "any", "each", "more", "most", "very", "just",
    "would", "could", "should", "being", "been", "say", "says", "said", "tell", "know",
    "answer", "question", "given", "so", "therefore", "thus", "first", "next", "step",
})

DEFAULT_STYLE_GUIDE = {
    "title": "SLM Unified Thinking Style Spec (v1 Draft)",
    "updated_at": "",
    "principles": [
        "Single house style across every task: direct, grounded, compact reasoning inside a single <think>...</end> block.",
        "Zero meta-planning preamble: never open with 'Okay, the user is asking...', 'Let me start by recalling...', or 'Avoid any markdown'.",
        "Zero markdown headers or numbered list bloat inside <think> or answers unless explicitly requested.",
        "Anchor every step in exact names, values, or constraints from the prompt (no invented stories or off-topic analogies).",
        "End <think> with a crisp, unambiguous conclusion that matches the final answer 1-to-1.",
        "Strict routing: fast-path greetings, trivial 1-step recall, and simple facts answer directly without <think>.",
    ],
    "target_tokens": {"short": 40, "medium": 90, "deep": 180},
    "skeletons": {
        "lookup_state": "Track state: [entity/container -> value]. Update: [change]. Result: [final state].",
        "multi_hop": "Goal: [target]. Step 1: [fact A -> B]. Step 2: [B -> C]. Conclusion: [answer].",
        "logic_deduction": "Premises: [key rules]. Check claim: [matches / contradicts / not stated]. So [True / False / Uncertain].",
        "math_carry": "Parse: [expression]. Compute: [step-by-step digits/ops]. Check: [verification]. Answer: [number].",
        "mc_reading": "Question asks: [target]. Evidence in text: [quote/fact]. Matching option: [option].",
        "chat_grounded": "User asks [core ask] with constraint [constraint]. Reply directly and concisely.",
    },
}

_SYNTH_GROUPS = {
    "Custom Generators": ("dm_load", "fractions", "spelling"),
    "Tasks v2 Procedural CoT": ("igsm", "clrs_algo", "pddl_plan", "causal_graph", "logic_puzzle"),
    "Tier-4 Multi-Hop & State": ("grid_steps", "rel_compose", "rules_branch", "world_track", "story_pick"),
    "Chat, Math & Memory": ("think", "word_math", "mem_math", "chat_mem", "remember", "recall", "recall_write", "lookup"),
    "File & Tool Harness": ("write", "read", "append", "ls", "exists", "copy", "xform", "fileq", "numq", "sum"),
}


def _synth_group(name: str) -> str:
    for grp, members in _SYNTH_GROUPS.items():
        if name in members:
            return grp
    return "Symbolic & Core"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Fast Streaming Real-Corpus Reader & CoT Parser
# ---------------------------------------------------------------------------

_INLINE_TAG_RE = re.compile(
    r"<\|think\|>(.*?)<\|/think\|>"
    r"|<\|load\|>(.*?)<\|(res|err)\|>(.*?)<\|/(?:res|err)\|>"
    r"|<\|sheet\|>(.*?)<\|/sheet\|>",
    re.S,
)


def parse_record_turns(raw_rec: str, how: str = "qa") -> list[dict]:
    """Parse one `<|endoftext|>`-delimited record into structured turns `(prompt, think, tool_calls, answer)`."""
    text = raw_rec.strip("\r\n") if how == "code" else raw_rec.strip()
    if not text or not text.strip():
        return []
    if "<|reply|>" not in text:
        lbl = f"[{how}] (code record)" if how == "code" else f"[{how}] (prose / document record)"
        return [{
            "turn_idx": 0,
            "prompt": lbl,
            "think": "",
            "tool_calls": [],
            "has_load": False,
            "answer": text,
            "is_prose": True,
        }]
    parts = text.split("<|user|>")
    turns = []
    t_idx = 0
    for part in parts:
        if "<|reply|>" not in part:
            continue
        u, _, a = part.partition("<|reply|>")
        u, a = u.strip(), a.strip()
        th = ""
        ans = a
        tool_calls: list[dict] = []
        if "<|load|>" in a:
            # Structured parse for `<|think|>`, `<|load|>slug<|res|err|>...<|/res|err|>`, `<|sheet|>...<|/sheet|>`
            pos = 0
            tail_chunks: list[str] = []
            for m in _INLINE_TAG_RE.finditer(a):
                if m.start() > pos:
                    gap = a[pos:m.start()].strip()
                    if gap:
                        tail_chunks.append(gap)
                if m.group(1) is not None:
                    tb = m.group(1).strip()
                    if not tool_calls:
                        th = (th + "\n" + tb).strip() if th else tb
                    else:
                        prev = tool_calls[-1]["post_think"]
                        tool_calls[-1]["post_think"] = (prev + "\n" + tb).strip() if prev else tb
                elif m.group(2) is not None:
                    tool_calls.append({
                        "call_idx": len(tool_calls),
                        "op": "load",
                        "args": m.group(2).strip(),
                        "body": "",
                        "ok": (m.group(3) == "res"),
                        "result": m.group(4).strip(),
                        "sheet": "",
                        "post_think": "",
                        "is_builtin": True,
                    })
                elif m.group(5) is not None and tool_calls:
                    tool_calls[-1]["sheet"] = m.group(5).strip()
                pos = m.end()
            if pos < len(a):
                rem = a[pos:].strip()
                if rem:
                    tail_chunks.append(rem)
            ans = "\n".join(tail_chunks).strip()
        elif "<|think|>" in a and "<|/think|>" in a:
            pre, _, rest = a.partition("<|think|>")
            th_body, _, after = rest.partition("<|/think|>")
            th = th_body.strip()
            ans = (pre + " " + after).strip() if pre.strip() else after.strip()
        turns.append({
            "turn_idx": t_idx,
            "prompt": u,
            "think": th,
            "tool_calls": tool_calls,
            "has_load": bool(tool_calls),
            "answer": ans,
            "is_prose": False,
        })
        t_idx += 1
    return turns


def iter_records(path: Path, max_records: int | None = None, chunk_bytes: int = 262_144):
    """Stream `<|endoftext|>`-separated records from a UTF-8 file with bounded memory."""
    delim = "<|endoftext|>"
    seen = 0
    buf = ""
    with path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            blk = f.read(chunk_bytes)
            if not blk:
                break
            buf += blk
            while delim in buf:
                rec, buf = buf.split(delim, 1)
                rec = rec.strip()
                if rec:
                    yield seen, rec
                    seen += 1
                    if max_records is not None and seen >= max_records:
                        return
        tail = buf.strip()
        if tail and (max_records is None or seen < max_records):
            yield seen, tail


def strip_boilerplate(text: str) -> str:
    """Heuristically remove distilled-chat meta-planning sentences so the user can start from concrete content."""
    if not text:
        return ""
    sents = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    kept = []
    for s in sents:
        ss = s.strip()
        if not ss:
            continue
        if any(pat.search(ss) for _, pat in _BOILERPLATE_RULES):
            continue
        if re.match(r"^(?:I need to make sure|I should (?:also )?(?:mention|consider)|Make sure (?:each|the)|Also,? check for)\b", ss, re.I):
            continue
        kept.append(ss)
    return " ".join(kept).strip()


# ---------------------------------------------------------------------------
# Main Studio Engine
# ---------------------------------------------------------------------------

class DataStudio:
    """Thread-safe backend powering the SLM Data & CoT Studio web app."""

    def __init__(self, code_root: Path | None = None, repo_root: Path | None = None, store_dir: Path | None = None):
        self.code_root, self.repo_root = resolve_roots(code_root, repo_root)
        self.data_root = self.repo_root / "data"
        self.mix_root = self.data_root / "mix"
        self.store_dir = Path(store_dir) if store_dir else (self.data_root / "cot_studio")
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._audit_cache: dict[str, dict] = {}
        self._tok = None
        self._tok_name = "byte-fallback"
        self._tasks = None
        self._task_idx: dict[str, int] = {}
        self._task_meta: list[dict] = []
        self._load_slm_runtime()
        self._load_audit_cache_disk()

    def _load_slm_runtime(self) -> None:
        from slm import tasks as T
        from slm.tok import Vocab

        self._tasks = T
        # Prefer active 24k Unigram vocab from latest checkpoint, fallback to 16k endings vocab
        vocab_candidates = [
            self.repo_root / "runs/colab/mix22-e328-4kv-ctx32k-60k/s2c/swa/vocab.pt",
            self.repo_root / "runs/colab/mix22-e328-4kv-ctx32k-60k/s12a/vocab.pt",
            self.repo_root / "runs/colab/mix21-e325-a7-anneal-v2/s2c/swa/vocab.pt",
            self.repo_root / "runs/colab/mix21-e323-a7-8x768-80k/s2c/swa/vocab.pt",
            self.repo_root / "runs/colab/mix20-e311-bundle-v2-80k/s2c/swa/vocab.pt",
            self.repo_root / "runs/local/mix18b-e302-tasks-v2-n569-13k-anneal/s2c/swa/vocab.pt",
            self.repo_root / "runs/local/mix18b-e303-rlvr-e302/vocab.pt",
            self.repo_root / "runs/local/mix18b-e297-a4-u24k-u256-63k/s12a/vocab.pt",
        ]
        for vp in vocab_candidates:
            if vp.exists():
                try:
                    import torch
                    vdict = torch.load(str(vp), map_location="cpu", weights_only=False)
                    self._tok = Vocab.from_dict(vdict)
                    v_sz = len(getattr(self._tok, "pieces", None) or getattr(self._tok, "words", ()))
                    self._tok_name = f"Unigram ({v_sz:,} tok)"
                    break
                except Exception:
                    pass
        if self._tok is None:
            words_p = self.code_root / "runs/diag/words/16384-endings.txt"
            if words_p.exists():
                self._tok = Vocab(words_p.read_text(encoding="utf-8").split())
                v_sz = len(getattr(self._tok, "words", ()))
                self._tok_name = f"16k words ({v_sz:,} tok)"
            else:
                from slm.tok import BYTES
                self._tok = BYTES
                self._tok_name = "BYTES (256)"

        train_w = dict(getattr(T, "TRAIN", {}))
        v2_set = set(getattr(T, "V2_NAMES", ()))
        self._task_idx = {}
        self._task_meta = []
        self._custom_synth: dict[str, dict] = {}
        self._spelling_bank = None
        self._wiki_sheets = None
        self._wiki_sheets_loaded = False
        for idx, entry in enumerate(T.TASKS):
            name, fn, base_w = entry[0], entry[1], entry[2]
            self._task_idx[name] = idx
            src_line = 0
            doc = ""
            try:
                _, src_line = inspect.getsourcelines(fn)
                doc = (inspect.getdoc(fn) or "").splitlines()[0] if inspect.getdoc(fn) else ""
            except Exception:
                pass
            self._task_meta.append({
                "name": name,
                "family_id": f"synth:{name}",
                "group": _synth_group(name),
                "fn": getattr(fn, "__name__", str(fn)),
                "source_file": "slm/tasks.py",
                "source_line": src_line,
                "doc": doc,
                "base_weight": base_w,
                "train_weight": int(train_w.get(name, 0)),
                "is_v2": name in v2_set,
            })
        self._register_custom_synthetics()

    def _register_custom_synthetics(self) -> None:
        """Register standalone procedural generators (`dm_load`, `fractions`, `spelling`) into the Studio navigator."""
        specs = (
            ("dm_load", "slm.sheet_loads", "sample_dm_load_conv", "slm/sheet_loads.py",
             "D321 grounded dM <load> + <think>: autonomous Wiki/SQuAD2, overview-then-dM, 2-hop HotpotQA/procedural chains, compute-over-dM, miss-retry & honest refusal."),
            ("fractions", "tools.gen_fractions", "sample_fraction", "tools/gen_fractions.py",
             "Procedural fractions curriculum: simplify, arithmetic, decimal<->fraction, compare, mixed, and pouring transfers."),
            ("spelling", "tools.gen_spelling", "sample_spelling", "tools/gen_spelling.py",
             "Unigram whole-word orthography: spell-out, letter counting, Nth letter, length, reverse, join, typo-fix, alpha/vowels."),
        )
        custom_meta = []
        for name, mod_name, fn_name, rel_file, doc in specs:
            if name in self._task_idx:
                continue
            try:
                mod = __import__(mod_name, fromlist=[fn_name])
                fn = getattr(mod, fn_name)
                src_line = 0
                try:
                    _, src_line = inspect.getsourcelines(fn)
                except Exception:
                    pass
                self._custom_synth[name] = {"module": mod, "fn": fn}
                custom_meta.append({
                    "name": name,
                    "family_id": f"synth:{name}",
                    "group": _synth_group(name),
                    "fn": fn_name,
                    "source_file": rel_file,
                    "source_line": src_line,
                    "doc": doc,
                    "base_weight": 0,
                    "train_weight": 0,
                    "is_v2": False,
                })
            except Exception:
                continue
        if custom_meta:
            self._task_meta = custom_meta + self._task_meta

    def _get_wiki_sheets(self):
        if self._wiki_sheets_loaded:
            return self._wiki_sheets
        self._wiki_sheets_loaded = True
        try:
            from slm.stories import Corpus, WikiSheets
            for name in ("mix22-train.json", "mix21-train.json", "mix20-train.json", "mix19-train.json", "mix18-train.json", "mix17-train.json"):
                p = self.mix_root / name
                if p.exists():
                    self._wiki_sheets = WikiSheets.from_corpus(Corpus(str(p)), self._tok)
                    break
        except Exception:
            self._wiki_sheets = None
        return self._wiki_sheets

    def _sample_custom_synthetic(self, task_name: str, n: int, seed: int, split: str) -> dict:
        entry = self._custom_synth[task_name]
        mod = entry["module"]
        sp = "held" if split == "held" else "train"
        samples = []
        if task_name == "dm_load":
            T = self._tasks
            ws = self._get_wiki_sheets()
            kinds = ("wiki", "hop2", "compute") if (ws is not None and len(ws) >= 2) else ("hop2", "compute")
            for k in range(n):
                s_seed = int(seed) * 1009 + k * 7919
                r = random.Random(s_seed)
                kind = kinds[k % len(kinds)]
                conv, subkind = mod.sample_dm_load_conv(
                    r, 512, 512, self._tok, ws,
                    T._LOOKUP_TID, T._LOOKUP_AGAIN_TID, T._LOOKUP_MISS_TID,
                    T.Turn, T.Conv, kind=kind,
                )
                sheet_setup = [
                    {"prompt": f"[dM sheet in store: {h}]", "think": "", "tool_calls": [], "answer": txt}
                    for h, txt in conv.sheets.items()
                ]
                # Feature Turn 0 (<load> turn) on 2/3 of cards and a rich follow-up (with <think>/<load>) on 1/3
                feat_idx = 0
                if len(conv.turns) >= 2 and k % 3 == 2:
                    rich = [ti for ti in range(1, len(conv.turns)) if any(tok_i in conv.turns[ti].toks for tok_i in (self._tasks.THINK, self._tasks.LOAD))]
                    feat_idx = rich[-1] if rich else (len(conv.turns) - 1)
                setup_turns = list(sheet_setup)
                for ti in range(feat_idx):
                    tr = conv.turns[ti]
                    th_s, tc_s = self._parse_synthetic_turn_events(tr.toks)
                    setup_turns.append({
                        "prompt": tr.prompt, "think": th_s, "tool_calls": tc_s, "answer": tr.answer,
                    })
                tr_f = conv.turns[feat_idx]
                th_txt, tool_calls = self._parse_synthetic_turn_events(tr_f.toks)
                # Append remaining follow-up turns into setup preview note when featuring Turn 0
                if feat_idx == 0 and len(conv.turns) > 1:
                    follow_lines = [f"Q: {t.prompt} -> A: {t.answer}" for t in conv.turns[1:]]
                    setup_turns.append({
                        "prompt": f"[Follow-up turns in same conv ({len(conv.turns)-1})]",
                        "think": "", "tool_calls": [], "answer": "\n".join(follow_lines),
                    })
                wt = "never" if (not th_txt and not any(c.get("post_think") for c in tool_calls)) else "always"
                all_th = "\n".join([x for x in [th_txt] + [c.get("post_think", "") for c in tool_calls] if x])
                lint = self.lint_cot(tr_f.prompt, all_th, tr_f.answer, want_think=wt, tool_calls=tool_calls)
                total_toks = 1 + sum(len(t.toks) for t in conv.turns)
                samples.append({
                    "sample_idx": k,
                    "seed": s_seed,
                    "split": sp,
                    "subkind": subkind,
                    "setup_turns": setup_turns,
                    "prompt": tr_f.prompt,
                    "think": th_txt,
                    "tool_calls": tool_calls,
                    "answer": tr_f.answer,
                    "has_think": bool(all_th),
                    "total_toks": total_toks,
                    "lint": lint,
                })
            meta = next(m for m in self._task_meta if m["name"] == task_name)
            return {
                "task": meta,
                "family_rule": self.get_families().get(meta["family_id"]),
                "annotations": self.get_annotations(meta["family_id"]),
                "samples": samples,
            }
        if task_name == "spelling" and self._spelling_bank is None:
            uni = self.code_root / "runs/diag/words/unigram24k-mix18.json"
            self._spelling_bank = mod.WordBank(uni if uni.exists() else None)
        for k in range(n):
            s_seed = int(seed) * 1009 + k * 7919
            r = random.Random(s_seed)
            if task_name == "fractions":
                rec = mod.sample_fraction(r, split=sp, stage=2, multi_turn_rate=0.20)
            else:
                rec = mod.sample_spelling(r, self._spelling_bank, split=sp, stage=2, multi_turn_rate=0.20)
            turns = rec["turns"]
            setup_turns = [
                {"prompt": t["prompt"], "think": t["think"], "tool_calls": [], "answer": t["answer"]}
                for t in turns[:-1]
            ]
            last = turns[-1]
            pr, th_txt, ans = last["prompt"], last["think"], last["answer"]
            wt = "never" if not th_txt else "always"
            lint = self.lint_cot(pr, th_txt, ans, want_think=wt, tool_calls=[])
            total_toks = sum(
                self.count_tokens(t["prompt"]) + self.count_tokens(t["think"]) + self.count_tokens(t["answer"]) + 6
                for t in turns
            )
            samples.append({
                "sample_idx": k,
                "seed": s_seed,
                "split": sp,
                "subkind": rec.get("subkind", ""),
                "setup_turns": setup_turns,
                "prompt": pr,
                "think": th_txt,
                "tool_calls": [],
                "answer": ans,
                "has_think": bool(th_txt),
                "total_toks": total_toks,
                "lint": lint,
            })
        meta = next(m for m in self._task_meta if m["name"] == task_name)
        return {
            "task": meta,
            "family_rule": self.get_families().get(meta["family_id"]),
            "annotations": self.get_annotations(meta["family_id"]),
            "samples": samples,
        }

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        try:
            return len(self._tok.enc(text))
        except Exception:
            return max(1, len(text) // 4)

    # -----------------------------------------------------------------------
    # CoT Style Linter
    # -----------------------------------------------------------------------

    def _normalize_tool_calls(self, raw_calls) -> list[dict]:
        if not isinstance(raw_calls, list):
            return []
        out = []
        for idx, tc in enumerate(raw_calls):
            if not isinstance(tc, dict):
                continue
            op = str(tc.get("op", "")).strip().lower()
            args = str(tc.get("args", "")).strip()
            body = str(tc.get("body", ""))
            ok = bool(tc.get("ok", True))
            result = str(tc.get("result", "")).strip()
            post_think = str(tc.get("post_think", "")).strip()
            out.append({
                "call_idx": idx,
                "op": op,
                "args": args,
                "body": body,
                "ok": ok,
                "result": result,
                "post_think": post_think,
                "is_builtin": op in _BUILTIN_OPS,
            })
        return out

    def format_turn_wire(self, turn: dict) -> str:
        """Render one turn into harness-faithful wire preview (`<think>...<end><op>...<end><res|err>...<end>...`)."""
        parts = []
        wt = turn.get("want_think", "conditional")
        th0 = (turn.get("unified_think") or "").strip()
        if wt != "never" and th0:
            parts.append(f"<think> {th0} <end>")
        for tc in turn.get("tool_calls") or []:
            op = (tc.get("op") or "tool").strip().lower()
            args = (tc.get("args") or "").strip()
            body = tc.get("body") or ""
            if body:
                parts.append(f"<{op}> {args} <sep> {body} <end>")
            elif args:
                parts.append(f"<{op}> {args} <end>")
            else:
                parts.append(f"<{op}><end>")
            res_tag = "<res>" if tc.get("ok", True) else "<err>"
            parts.append(f"{res_tag} {(tc.get('result') or '').strip()} <end>")
            pth = (tc.get("post_think") or "").strip()
            if wt != "never" and pth:
                parts.append(f"<think> {pth} <end>")
        ans = (turn.get("unified_answer") or turn.get("original_answer") or "").strip()
        if ans:
            parts.append(f"{ans} <eot>")
        return "\n".join(parts)

    def _lint_think_block(
        self,
        th: str,
        label: str,
        grounding_words: set[str],
        issues: list[dict],
        bp_hits: list[dict],
    ) -> int:
        toks = self.count_tokens(th)
        if not th:
            return 0
        for code, pat in _BOILERPLATE_RULES:
            m = pat.search(th)
            if m:
                bp_hits.append({"code": code, "match": m.group(0), "block": label})
                issues.append({"severity": "error", "code": f"boilerplate:{code}", "msg": f"{label}: distilled-chat boilerplate detected: '{m.group(0)}'"})
        if _MARKDOWN_SLOP_RE.search(th):
            issues.append({"severity": "warn", "code": "markdown_in_think", "msg": f"{label}: markdown heading or bold-list formatting inside <think>."})
        if _COMPACT_LOOP_RE.search(th):
            issues.append({"severity": "error", "code": "repeat_loop", "msg": f"{label}: degenerate repeating character/operator loop detected in <think>."})
        if _DSL_LEAK_RE.search(th):
            issues.append({"severity": "error", "code": "dsl_leak", "msg": f"{label}: protocol/DSL token leaked inside <think> (harness marks proto_bad=True)."})
        t_words = {w for w in re.findall(r"[a-z0-9]+", th.lower()) if (len(w) >= 3 or w.isdigit()) and w not in _STOPWORDS}
        if len(grounding_words) >= 3 and not (grounding_words & t_words):
            issues.append({"severity": "warn", "code": "ungrounded", "msg": f"{label}: shares no content words/numbers with prompt or tool output."})
        return toks

    def lint_cot(
        self,
        prompt: str,
        think_text: str,
        answer_text: str = "",
        want_think: str = "conditional",
        tool_calls: list[dict] | None = None,
    ) -> dict:
        th = (think_text or "").strip()
        ans = (answer_text or "").strip()
        pr = (prompt or "").strip()
        calls = self._normalize_tool_calls(tool_calls or [])
        ans_toks = self.count_tokens(ans)
        pr_toks = self.count_tokens(pr)
        issues = []
        bp_hits = []

        p_words = {w for w in re.findall(r"[a-z0-9]+", pr.lower()) if (len(w) >= 3 or w.isdigit()) and w not in _STOPWORDS}
        any_think = bool(th) or any(bool(tc["post_think"]) for tc in calls)

        if want_think == "never" and any_think:
            issues.append({"severity": "error", "code": "routing_mismatch", "msg": "Turn marked 'never <think>' (fast-path) but a <think> block is non-empty."})
        if want_think == "always" and not any_think:
            issues.append({"severity": "warn", "code": "missing_think", "msg": "Marked 'always <think>' but all <think> blocks are currently empty."})

        th_toks = self._lint_think_block(th, "<think>", p_words, issues, bp_hits)
        tool_toks = 0
        post_think_toks = []

        if len(calls) > _MAX_TOOL_CALLS:
            issues.append({"severity": "error", "code": "too_many_calls", "msg": f"{len(calls)} tool calls exceeds harness cap max_calls={_MAX_TOOL_CALLS}."})

        ctx_words = set(p_words)
        for ci, tc in enumerate(calls):
            tag = f"Tool #{ci + 1}"
            op = tc["op"]
            if not op:
                issues.append({"severity": "error", "code": "missing_tool_op", "msg": f"{tag}: tool/op name is empty."})
            elif not _OP_NAME_RE.match(op):
                issues.append({"severity": "warn", "code": "invalid_tool_op", "msg": f"{tag}: op '{op}' should be lowercase letters/digits/underscore."})
            elif op not in _BUILTIN_OPS:
                issues.append({"severity": "info", "code": "planned_tool_op", "msg": f"{tag}: '<{op}>' is a planned op (saved structurally for blueprints/future harness wiring)."})

            if op == "ls" and tc["args"]:
                issues.append({"severity": "warn", "code": "unexpected_ls_args", "msg": f"{tag}: <ls> takes no args in harness execute()."})
            elif op in ("read", "write", "append", "load") and not tc["args"]:
                issues.append({"severity": "warn", "code": "missing_tool_args", "msg": f"{tag}: <{op}> requires a file/set name in args."})
            if op in ("write", "append") and not tc["body"]:
                issues.append({"severity": "warn", "code": "missing_tool_body", "msg": f"{tag}: <{op}> requires <sep> body content in harness execute()."})
            if len(tc["result"]) > _MAX_TOOL_RESULT_CHARS:
                issues.append({"severity": "info", "code": "long_tool_result", "msg": f"{tag}: result is {len(tc['result'])} chars (harness truncates to {_MAX_TOOL_RESULT_CHARS})."})

            tool_toks += 4 + self.count_tokens(tc["args"]) + self.count_tokens(tc["body"]) + self.count_tokens(tc["result"])
            ctx_words |= {
                w for w in re.findall(r"[a-z0-9]+", f"{tc['args']} {tc['result']}".lower())
                if (len(w) >= 3 or w.isdigit()) and w not in _STOPWORDS
            }
            pt_tok = self._lint_think_block(tc["post_think"], f"Post-tool #{ci + 1} <think>", ctx_words, issues, bp_hits)
            post_think_toks.append(pt_tok)
            th_toks += pt_tok

        if th_toks > 260 and calls:
            issues.append({"severity": "warn", "code": "too_long", "msg": f"Combined <think> is {th_toks} tokens across {1 + sum(1 for x in post_think_toks if x)} blocks."})
        elif not calls and th_toks > 220:
            issues.append({"severity": "warn", "code": "too_long", "msg": f"<think> is {th_toks} tokens (>220t target for 12M model)."})
        elif not calls and th_toks > 130:
            issues.append({"severity": "info", "code": "long_think", "msg": f"<think> is {th_toks} tokens (compact target <=120t)."})

        if ans and _COMPACT_LOOP_RE.search(ans):
            issues.append({"severity": "error", "code": "answer_loop", "msg": "Repeating loop detected in answer."})

        status = "clean"
        if any(i["severity"] == "error" for i in issues):
            status = "error"
        elif any(i["severity"] == "warn" for i in issues):
            status = "warn"
        return {
            "status": status,
            "prompt_toks": pr_toks,
            "think_toks": th_toks,
            "tool_toks": tool_toks,
            "n_tool_calls": len(calls),
            "post_think_toks": post_think_toks,
            "answer_toks": ans_toks,
            "issues": issues,
            "boilerplate_hits": bp_hits,
        }

    # -----------------------------------------------------------------------
    # Persistent Store (Style Guide, Families, Exemplar Annotations)
    # -----------------------------------------------------------------------

    def _style_path(self) -> Path:
        return self.store_dir / "style_guide.json"

    def _families_path(self) -> Path:
        return self.store_dir / "families.json"

    def _ann_path(self) -> Path:
        return self.store_dir / "annotations.json"

    def _audit_cache_path(self) -> Path:
        return self.store_dir / "_audit_cache.json"

    def _load_audit_cache_disk(self) -> None:
        p = self._audit_cache_path()
        if p.exists():
            try:
                self._audit_cache = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                self._audit_cache = {}

    def _save_audit_cache_disk(self) -> None:
        try:
            _atomic_write_json(self._audit_cache_path(), self._audit_cache)
        except Exception:
            pass

    def get_style_guide(self) -> dict:
        with self._lock:
            p = self._style_path()
            if p.exists():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    pass
            guide = dict(DEFAULT_STYLE_GUIDE)
            guide["updated_at"] = _now_iso()
            _atomic_write_json(p, guide)
            return guide

    def save_style_guide(self, payload: dict) -> dict:
        with self._lock:
            cur = self.get_style_guide()
            for k in ("title", "principles", "target_tokens", "skeletons"):
                if k in payload:
                    cur[k] = payload[k]
            cur["updated_at"] = _now_iso()
            _atomic_write_json(self._style_path(), cur)
            return cur

    def get_families(self) -> dict[str, dict]:
        with self._lock:
            p = self._families_path()
            if p.exists():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    pass
            return {}

    def save_family(self, family_id: str, payload: dict) -> dict:
        with self._lock:
            fams = self.get_families()
            rec = dict(fams.get(family_id, {"family_id": family_id}))
            for k in ("label", "source_type", "cot_policy", "postprocess_mode", "pattern_template", "notes", "target_share"):
                if k in payload:
                    rec[k] = payload[k]
            rec["family_id"] = family_id
            rec["updated_at"] = _now_iso()
            fams[family_id] = rec
            _atomic_write_json(self._families_path(), fams)
            return rec

    def get_annotations(self, family_id: str | None = None) -> list[dict]:
        with self._lock:
            p = self._ann_path()
            items = []
            if p.exists():
                try:
                    items = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    items = []
            if family_id:
                items = [a for a in items if a.get("family_id") == family_id]
            return items

    def _normalize_turns(self, payload: dict) -> list[dict]:
        raw_turns = payload.get("turns")
        if isinstance(raw_turns, list) and raw_turns:
            src_list = raw_turns
        else:
            src_list = [{
                "prompt": payload.get("prompt", ""),
                "original_think": payload.get("original_think", ""),
                "original_answer": payload.get("original_answer", ""),
                "unified_think": payload.get("unified_think", ""),
                "unified_answer": payload.get("unified_answer", ""),
                "want_think": payload.get("want_think", ""),
                "tool_calls": payload.get("tool_calls", []),
            }]
        out = []
        for idx, t in enumerate(src_list):
            pr = str(t.get("prompt", ""))
            o_th = str(t.get("original_think", ""))
            o_ans = str(t.get("original_answer", "")).strip()
            u_th = str(t.get("unified_think", "")).strip()
            u_ans = str(t.get("unified_answer", "")).strip()
            calls = self._normalize_tool_calls(t.get("tool_calls", []))
            has_any_th = bool(u_th) or any(bool(c["post_think"]) for c in calls)
            wt = str(t.get("want_think") or ("always" if has_any_th else "never"))
            lint = self.lint_cot(pr, u_th, u_ans or o_ans, want_think=wt, tool_calls=calls)
            out.append({
                "turn_idx": idx,
                "prompt": pr,
                "original_think": o_th,
                "original_answer": o_ans,
                "unified_think": u_th,
                "unified_answer": u_ans,
                "want_think": wt,
                "tool_calls": calls,
                "lint": lint,
            })
        return out

    def upsert_annotation(self, payload: dict) -> dict:
        with self._lock:
            items = self.get_annotations()
            ann_id = (payload.get("id") or "").strip() or uuid.uuid4().hex[:12]
            now = _now_iso()
            turns = self._normalize_turns(payload)
            t0 = turns[0]
            # Aggregate lint across all turns (worst severity + summed token counts)
            all_issues = [iss for t in turns for iss in t["lint"].get("issues", [])]
            all_bp = [b for t in turns for b in t["lint"].get("boilerplate_hits", [])]
            agg_status = "clean"
            if any(i["severity"] == "error" for i in all_issues):
                agg_status = "error"
            elif any(i["severity"] == "warn" for i in all_issues):
                agg_status = "warn"
            n_tool_calls = sum(len(t.get("tool_calls") or []) for t in turns)
            agg_lint = {
                "status": agg_status,
                "prompt_toks": sum(t["lint"]["prompt_toks"] for t in turns),
                "think_toks": sum(t["lint"]["think_toks"] for t in turns),
                "tool_toks": sum(t["lint"].get("tool_toks", 0) for t in turns),
                "n_tool_calls": n_tool_calls,
                "answer_toks": sum(t["lint"]["answer_toks"] for t in turns),
                "issues": all_issues,
                "boilerplate_hits": all_bp,
            }
            existing = next((i for i, x in enumerate(items) if x.get("id") == ann_id), None)
            rec = {
                "id": ann_id,
                "family_id": str(payload.get("family_id", "custom")),
                "source_type": str(payload.get("source_type", "custom")),
                "source_ref": payload.get("source_ref", {}),
                "prompt": t0["prompt"],
                "original_think": t0["original_think"],
                "original_answer": t0["original_answer"],
                "unified_think": t0["unified_think"],
                "unified_answer": t0["unified_answer"],
                "want_think": t0["want_think"],
                "tool_calls": t0["tool_calls"],
                "turns": turns,
                "n_turns": len(turns),
                "n_tool_calls": n_tool_calls,
                "template_slots": str(payload.get("template_slots", "")),
                "tags": list(payload.get("tags", [])),
                "notes": str(payload.get("notes", "")),
                "lint": agg_lint,
                "created_at": items[existing]["created_at"] if existing is not None else now,
                "updated_at": now,
            }
            if existing is not None:
                items[existing] = rec
            else:
                items.insert(0, rec)
            _atomic_write_json(self._ann_path(), items)
            return rec

    def delete_annotation(self, ann_id: str) -> bool:
        with self._lock:
            items = self.get_annotations()
            new_items = [x for x in items if x.get("id") != ann_id]
            if len(new_items) == len(items):
                return False
            _atomic_write_json(self._ann_path(), new_items)
            return True

    # -----------------------------------------------------------------------
    # Synthetics Navigator & Live Sampler
    # -----------------------------------------------------------------------

    def list_synthetics(self) -> dict:
        anns = self.get_annotations()
        fams = self.get_families()
        ann_counts = Counter(a.get("family_id") for a in anns)
        out = []
        for m in self._task_meta:
            fid = m["family_id"]
            item = dict(m)
            item["ann_count"] = ann_counts.get(fid, 0)
            item["family_rule"] = fams.get(fid)
            out.append(item)
        return {
            "tokenizer": self._tok_name,
            "total": len(out),
            "tasks": out,
        }

    def _parse_synthetic_turn_events(self, toks: list[int]) -> tuple[str, list[dict]]:
        """Extract initial `<think>` and any interleaved `<op>...<end><res|err>...<end>[<think>...<end>]` tool steps."""
        from slm.tok import ASST, END, EOT, ERR, OPS, RES, SEP, SPECIAL, THINK

        if ASST in toks:
            pos = toks.index(ASST) + 1
        else:
            pos = 0
        end_pos = toks.index(EOT, pos) if EOT in toks[pos:] else len(toks)
        init_think = ""
        calls = []
        i = pos
        while i < end_pos:
            tok = toks[i]
            if tok == THINK:
                j = toks.index(END, i + 1) if END in toks[i + 1:end_pos] else end_pos
                txt = self._tok.dec(toks[i + 1:j]).strip()
                if not calls and not init_think:
                    init_think = txt
                elif calls:
                    calls[-1]["post_think"] = (calls[-1]["post_think"] + "\n" + txt).strip() if calls[-1]["post_think"] else txt
                i = j + 1
            elif tok in OPS:
                op_name = SPECIAL.get(tok, "").strip("<>").lower()
                j = toks.index(END, i + 1) if END in toks[i + 1:end_pos] else end_pos
                arg_toks = toks[i + 1:j]
                if SEP in arg_toks:
                    cut = arg_toks.index(SEP)
                    args_str = self._tok.dec(arg_toks[:cut]).strip()
                    body_str = self._tok.dec(arg_toks[cut + 1:])
                else:
                    args_str = self._tok.dec(arg_toks).strip()
                    body_str = ""
                i = j + 1
                ok = True
                res_str = ""
                if i < end_pos and toks[i] in (RES, ERR):
                    ok = (toks[i] == RES)
                    k = toks.index(END, i + 1) if END in toks[i + 1:end_pos] else end_pos
                    res_str = self._tok.dec(toks[i + 1:k]).strip()
                    i = k + 1
                calls.append({
                    "call_idx": len(calls),
                    "op": op_name,
                    "args": args_str,
                    "body": body_str,
                    "ok": ok,
                    "result": res_str,
                    "post_think": "",
                    "is_builtin": op_name in _BUILTIN_OPS,
                })
            else:
                i += 1
        return init_think, calls

    def sample_synthetic(self, task_name: str, n: int = 5, seed: int = 42, split: str = "train") -> dict:
        n = max(1, min(16, int(n)))
        if task_name in self._custom_synth:
            return self._sample_custom_synthetic(task_name, n=n, seed=seed, split=split)
        if task_name not in self._task_idx:
            raise KeyError(f"Unknown synthetic task: {task_name}")
        T = self._tasks

        idx = self._task_idx[task_name]
        old_split = getattr(T, "SPLIT", "train")
        old_reach = getattr(T, "REACH", 36)
        old_fit = getattr(T, "FIT", 36)
        samples = []
        try:
            T.SPLIT = "held" if split == "held" else "train"
            T.REACH = 36
            T.FIT = 36
            rem_idx = self._task_idx.get("remember")
            wr_idx = self._task_idx.get("write")
            for k in range(n):
                r = random.Random(int(seed) * 1009 + k * 7919)
                is_train = (split != "held")
                w = T.World(r, tok=self._tok, varied_body=(T.VARIED_BODY if is_train else 0.0))
                w.training = is_train
                w.at = (0, 512)
                w.left = 1024
                setup_turns = []
                # Pre-seed memory/file state so dependent tasks (recall, mem_math, read, fileq, etc.) always render cleanly
                if task_name in ("recall", "recall_write", "mem_math", "lookup") and rem_idx is not None:
                    for _ in range(2):
                        st = T.build_turn(w, rem_idx, 0, 512)
                        if st is not None:
                            st_th, st_calls = self._parse_synthetic_turn_events(st.toks)
                            setup_turns.append({"prompt": st.prompt, "think": st_th, "tool_calls": st_calls, "answer": st.answer})
                elif task_name in ("read", "append", "ls", "exists", "copy", "xform", "fileq", "numq", "sum") and wr_idx is not None:
                    for _ in range(2):
                        st = T.build_turn(w, wr_idx, 0, 512)
                        if st is not None:
                            st_th, st_calls = self._parse_synthetic_turn_events(st.toks)
                            setup_turns.append({"prompt": st.prompt, "think": st_th, "tool_calls": st_calls, "answer": st.answer})

                turn = None
                for _attempt in range(6):
                    try:
                        turn = T.build_turn(w, idx, 0, 512)
                        if turn is not None:
                            break
                    except Exception:
                        continue
                if turn is None:
                    samples.append({
                        "sample_idx": k,
                        "seed": int(seed) * 1009 + k * 7919,
                        "error": "Generator returned None on this seed (try another seed).",
                    })
                    continue

                th_txt, tool_calls = self._parse_synthetic_turn_events(turn.toks)
                lint = self.lint_cot(turn.prompt, th_txt, turn.answer, want_think="conditional", tool_calls=tool_calls)
                samples.append({
                    "sample_idx": k,
                    "seed": int(seed) * 1009 + k * 7919,
                    "split": T.SPLIT,
                    "setup_turns": setup_turns,
                    "prompt": turn.prompt,
                    "think": th_txt,
                    "tool_calls": tool_calls,
                    "answer": turn.answer,
                    "has_think": bool(th_txt) or any(bool(c["post_think"]) for c in tool_calls),
                    "total_toks": len(turn.toks),
                    "lint": lint,
                })
        finally:
            T.SPLIT = old_split
            T.REACH = old_reach
            T.FIT = old_fit

        meta = next(m for m in self._task_meta if m["name"] == task_name)
        return {
            "task": meta,
            "family_rule": self.get_families().get(meta["family_id"]),
            "annotations": self.get_annotations(meta["family_id"]),
            "samples": samples,
        }

    # -----------------------------------------------------------------------
    # RLVR Pool Weights Summary
    # -----------------------------------------------------------------------

    def get_rlvr_pools(self) -> dict:
        # Reflect current RLVR v3.1 (active target) vs v2 vs grounded pools
        return {
            "pools": {
                "v3 (RLVR v3.1 Frontier)": {
                    "grid_steps": 12, "rel_compose": 12, "rules_branch": 10, "world_track": 8,
                    "read_mc": 10, "logic_mc": 8, "folio_tr (balanced)": 8,
                    "igsm": 10, "logic_puzzle": 8, "pddl_plan": 6, "clrs_algo": 2, "causal_graph": 2,
                    "fast_path": 2, "chat_recall": 2,
                },
                "v2 (E303)": {
                    "igsm": 12, "clrs_algo": 11, "pddl_plan": 9, "causal_graph": 9, "logic_puzzle": 9,
                    "read_mc": 7, "hotpot_qa": 6, "logic_mc": 6, "folio_tr": 5,
                    "rel_compose": 4, "grid_steps": 4, "rules_branch": 4, "world_track": 4,
                    "chat_recall": 5, "chat_concise": 4, "fast_path": 4, "meta_reset": 2,
                },
                "grounded (E295)": {
                    "read_mc": 12, "hotpot_qa": 10, "logic_mc": 9, "folio_tr": 8, "anli_tr": 4,
                    "strategy_boolq": 4, "esnli": 2, "drop_num": 2, "gsm8k": 2,
                    "rel_compose": 8, "grid_steps": 8, "rules_branch": 8, "world_track": 7,
                    "compound_mc": 5, "chat_recall": 6, "chat_concise": 5, "fast_path": 3,
                    "meta_reset": 2, "word_math": 1,
                },
            }
        }

    # -----------------------------------------------------------------------
    # Real Data & Mix Manifests
    # -----------------------------------------------------------------------

    def list_mixes(self) -> list[dict]:
        out = []
        if not self.mix_root.exists():
            return out
        for p in sorted(self.mix_root.glob("*.json"), reverse=True):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                parts = d.get("parts")
                if not isinstance(parts, list) or not parts:
                    continue
                out.append({
                    "name": p.name,
                    "format": d.get("format", ""),
                    "n_parts": len(parts),
                    "total_share": d.get("total_share", round(sum(float(x.get("share", 0)) for x in parts), 2)),
                })
            except Exception:
                continue
        # Pin mix22-train.json first, then mix22 anneals, then older mixes
        def _mix_rank(item: dict) -> tuple[int, str]:
            nm = item["name"]
            if nm == "mix22-train.json":
                return (0, nm)
            if nm == "mix22-longctx-anneal.json":
                return (1, nm)
            if nm.startswith("mix22"):
                return (2, nm)
            if nm == "mix21-train.json":
                return (3, nm)
            if nm.startswith("mix21"):
                return (4, nm)
            if nm == "mix20-train.json":
                return (5, nm)
            if nm == "mix20-anneal.json":
                return (6, nm)
            if nm.startswith("mix20"):
                return (7, nm)
            if nm.startswith("mix19"):
                return (8, nm)
            if nm == "mix18b-anneal.json":
                return (9, nm)
            if nm.startswith("mix18b"):
                return (10, nm)
            return (11, nm)
        out.sort(key=_mix_rank)
        return out

    def _resolve_real_path(self, rel_path: str) -> Path:
        """Resolve a real data path strictly under `self.data_root` (blocks path traversal)."""
        cand = (self.data_root / rel_path).resolve()
        dr = self.data_root.resolve()
        if dr not in cand.parents and cand != dr:
            raise ValueError(f"Path outside data root: {rel_path}")
        if not cand.exists() or not cand.is_file():
            raise FileNotFoundError(f"Real data file not found: {rel_path}")
        return cand

    def audit_real_file(self, rel_path: str, how: str = "qa", sample_n: int = 60, force: bool = False) -> dict:
        p = self._resolve_real_path(rel_path)
        st = p.stat()
        cache_key = f"{rel_path}|{st.st_size}|{int(st.st_mtime)}|{sample_n}"
        with self._lock:
            if not force and cache_key in self._audit_cache:
                return self._audit_cache[cache_key]

        n_recs = 0
        n_turns = 0
        n_think = 0
        n_load = 0
        n_bp = 0
        n_md = 0
        n_multi = 0
        th_tok_sum = 0
        ans_tok_sum = 0
        bp_kinds = Counter()

        for _, raw_rec in iter_records(p, max_records=sample_n):
            n_recs += 1
            turns = parse_record_turns(raw_rec, how=how)
            if len(turns) > 1:
                n_multi += 1
            for t in turns:
                n_turns += 1
                th = t["think"]
                ans = t["answer"]
                if t.get("has_load"):
                    n_load += 1
                ans_tok_sum += self.count_tokens(ans[:2000])
                all_th = "\n".join([x for x in [th] + [c.get("post_think", "") for c in t.get("tool_calls", [])] if x]).strip()
                if all_th:
                    n_think += 1
                    th_tok_sum += self.count_tokens(all_th[:2000])
                    hit_any = False
                    for code, pat in _BOILERPLATE_RULES:
                        if pat.search(all_th):
                            bp_kinds[code] += 1
                            hit_any = True
                    if hit_any:
                        n_bp += 1
                    if _MARKDOWN_SLOP_RE.search(all_th):
                        n_md += 1

        cot_rate = round(100.0 * n_think / max(1, n_turns), 1)
        load_rate = round(100.0 * n_load / max(1, n_turns), 1)
        bp_rate = round(100.0 * n_bp / max(1, n_think), 1) if n_think else 0.0
        bp_overall = round(100.0 * n_bp / max(1, n_turns), 1)
        if how == "code" and cot_rate == 0.0:
            badge = "CODE"
        elif how in ("page", "lesson", "story") and cot_rate == 0.0:
            badge = "PROSE"
        elif n_think == 0:
            badge = "DIRECT"
        elif bp_rate >= 15.0:
            badge = "BOILERPLATE"
        elif cot_rate >= 80.0:
            badge = "EXT_COT"
        else:
            badge = "MIXED_COT"

        res = {
            "rel_path": rel_path,
            "file_mb": round(st.st_size / 1e6, 2),
            "sampled_records": n_recs,
            "sampled_turns": n_turns,
            "cot_rate": cot_rate,
            "load_rate": load_rate,
            "boilerplate_rate_in_cot": bp_rate,
            "boilerplate_rate_overall": bp_overall,
            "markdown_in_cot_rate": round(100.0 * n_md / max(1, n_think), 1) if n_think else 0.0,
            "multi_turn_rate": round(100.0 * n_multi / max(1, n_recs), 1),
            "avg_think_toks": round(th_tok_sum / max(1, n_think), 1) if n_think else 0.0,
            "avg_ans_toks": round(ans_tok_sum / max(1, n_turns), 1),
            "boilerplate_breakdown": dict(bp_kinds),
            "badge": badge,
        }
        with self._lock:
            self._audit_cache[cache_key] = res
            self._save_audit_cache_disk()
        return res

    def get_mix_detail(self, mix_name: str, run_audit: bool = True) -> dict:
        mix_p = (self.mix_root / Path(mix_name).name).resolve()
        if self.mix_root.resolve() not in mix_p.parents or not mix_p.exists():
            raise FileNotFoundError(f"Mix manifest not found: {mix_name}")
        d = json.loads(mix_p.read_text(encoding="utf-8"))
        anns = self.get_annotations()
        fams = self.get_families()
        ann_counts = Counter(a.get("family_id") for a in anns)
        parts_out = []
        for idx, part in enumerate(d.get("parts", [])):
            raw_f = part.get("file", "")
            # Resolve relative to data/mix/
            abs_f = (self.mix_root / raw_f).resolve()
            exists = abs_f.exists() and (self.data_root.resolve() in abs_f.parents)
            rel_path = str(abs_f.relative_to(self.data_root.resolve())) if exists else raw_f
            fid = f"real:{Path(rel_path).name}"
            audit = None
            if exists and run_audit:
                try:
                    audit = self.audit_real_file(rel_path, how=part.get("how", "qa"), sample_n=40)
                except Exception:
                    audit = None
            parts_out.append({
                "idx": idx,
                "name": part.get("name", Path(rel_path).name),
                "file": raw_f,
                "rel_path": rel_path,
                "family_id": fid,
                "exists": exists,
                "how": part.get("how", "qa"),
                "share": float(part.get("share", 0.0)),
                "tokens_M": float(part.get("tokens_M", 0.0)),
                "source": part.get("source", ""),
                "file_mb": round(abs_f.stat().st_size / 1e6, 2) if exists else 0.0,
                "audit": audit,
                "dm_loads": part.get("dm_loads"),
                "ann_count": ann_counts.get(fid, 0),
                "family_rule": fams.get(fid),
            })
        return {
            "name": mix_p.name,
            "format": d.get("format", ""),
            "total_share": d.get("total_share", 100.0),
            "parts": parts_out,
        }

    def read_real_items(
        self,
        rel_path: str,
        how: str = "qa",
        offset: int = 0,
        limit: int = 12,
        filter_mode: str = "all",
        query: str = "",
        max_scan: int = 1500,
    ) -> dict:
        p = self._resolve_real_path(rel_path)
        fid = f"real:{p.name}"
        offset = max(0, int(offset))
        limit = max(1, min(40, int(limit)))
        q_low = (query or "").strip().lower()
        anns = self.get_annotations(fid)
        ann_by_key = {}
        conv_ann_by_rec = {}
        for a in anns:
            sr = a.get("source_ref") or {}
            if sr.get("mode") == "conversation" and sr.get("record_idx") is not None:
                conv_ann_by_rec[sr.get("record_idx")] = a
            else:
                key = (sr.get("record_idx"), sr.get("turn_idx", 0))
                ann_by_key[key] = a

        eff_scan = max(max_scan, 10000) if filter_mode == "has_load" else max_scan
        matched = []
        skipped = 0
        scanned = 0
        has_more = False
        for rec_idx, raw_rec in iter_records(p, max_records=eff_scan):
            scanned += 1
            if filter_mode == "has_load" and "<|load|>" not in raw_rec:
                continue
            turns = parse_record_turns(raw_rec, how=how)
            rec_ann = conv_ann_by_rec.get(rec_idx)
            for t in turns:
                th = t["think"]
                pr = t["prompt"]
                ans = t["answer"]
                t_calls = t.get("tool_calls") or []
                has_load = bool(t.get("has_load"))
                ann = ann_by_key.get((rec_idx, t["turn_idx"]))
                all_th = "\n".join([x for x in [th] + [c.get("post_think", "") for c in t_calls] if x]).strip()
                bp_hits = [code for code, pat in _BOILERPLATE_RULES if all_th and pat.search(all_th)]
                if filter_mode == "has_load" and not has_load:
                    continue
                if filter_mode == "has_think" and not all_th:
                    continue
                if filter_mode == "no_think" and all_th:
                    continue
                if filter_mode == "boilerplate" and not bp_hits:
                    continue
                if filter_mode == "annotated" and ann is None and rec_ann is None:
                    continue
                if q_low:
                    tc_blob = " ".join(
                        f"{c.get('args', '')} {c.get('result', '')} {c.get('post_think', '')}" for c in t_calls
                    ).lower()
                    if q_low not in pr.lower() and q_low not in all_th.lower() and q_low not in ans.lower() and q_low not in tc_blob:
                        continue
                if skipped < offset:
                    skipped += 1
                    continue
                if len(matched) >= limit:
                    has_more = True
                    break
                lint = self.lint_cot(pr, th, ans, want_think="conditional", tool_calls=t_calls)
                matched.append({
                    "record_idx": rec_idx,
                    "turn_idx": t["turn_idx"],
                    "n_turns_in_record": len(turns),
                    "is_prose": t["is_prose"],
                    "prompt": pr[:4000],
                    "think": th[:4000],
                    "tool_calls": t_calls,
                    "has_load": has_load,
                    "answer": ans[:4000],
                    "boilerplate_hits": bp_hits,
                    "lint": lint,
                    "annotation": ann,
                    "record_annotation": rec_ann,
                })
            if has_more:
                break

        return {
            "rel_path": rel_path,
            "family_id": fid,
            "how": how,
            "offset": offset,
            "limit": limit,
            "scanned_records": scanned,
            "has_more": has_more,
            "family_rule": self.get_families().get(fid),
            "items": matched,
        }

    def read_real_record(self, rel_path: str, record_idx: int, how: str = "qa") -> dict:
        """Fetch all turns of a single `<|endoftext|>` record for full multi-turn editing/branching."""
        p = self._resolve_real_path(rel_path)
        fid = f"real:{p.name}"
        target_idx = max(0, int(record_idx))
        raw_found = None
        for idx, raw_rec in iter_records(p, max_records=target_idx + 1):
            if idx == target_idx:
                raw_found = raw_rec
                break
        if raw_found is None:
            raise FileNotFoundError(f"Record #{target_idx} not found in {rel_path}")
        turns = parse_record_turns(raw_found, how=how)
        anns = self.get_annotations(fid)
        conv_ann = next(
            (a for a in anns if (a.get("source_ref") or {}).get("mode") == "conversation" and (a.get("source_ref") or {}).get("record_idx") == target_idx),
            None,
        )
        per_turn = {}
        for a in anns:
            sr = a.get("source_ref") or {}
            if sr.get("mode") != "conversation" and sr.get("record_idx") == target_idx:
                per_turn[sr.get("turn_idx", 0)] = a
        enriched = []
        for t in turns:
            ann = per_turn.get(t["turn_idx"])
            enriched.append({
                "turn_idx": t["turn_idx"],
                "prompt": t["prompt"],
                "original_think": t["think"],
                "original_answer": t["answer"],
                "unified_think": (ann.get("unified_think", "") if ann else ""),
                "unified_answer": (ann.get("unified_answer", "") if ann else ""),
                "want_think": (ann.get("want_think", "always" if (t["think"] or t.get("tool_calls")) else "conditional") if ann else ("always" if (t["think"] or t.get("tool_calls")) else "conditional")),
                "tool_calls": (ann.get("tool_calls", []) if ann else (t.get("tool_calls") or [])),
            })
        return {
            "rel_path": rel_path,
            "family_id": fid,
            "record_idx": target_idx,
            "turns": enriched,
            "record_annotation": conv_ann,
        }

    # -----------------------------------------------------------------------
    # Chat Transcript Inspector
    # -----------------------------------------------------------------------

    def _transcript_files(self) -> dict[str, Path]:
        out = {}
        roots = [
            ("main", self.code_root / ".slm" / "transcript"),
            ("root", self.repo_root / ".slm" / "transcript"),
        ]
        seen_real = set()
        for prefix, d in roots:
            if not d.exists():
                continue
            rd = d.resolve()
            if rd in seen_real:
                continue
            seen_real.add(rd)
            for p in sorted(d.glob("session_*.json")):
                tid = f"{prefix}:{p.name}"
                out[tid] = p
        return out

    def list_transcripts(self) -> list[dict]:
        out = []
        for tid, p in self._transcript_files().items():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                turns = [t for t in d.get("turns", []) if t.get("type") == "turn"]
                n_bp = 0
                n_mth = 0
                for t in turns:
                    th_list = t.get("think") or []
                    if len(th_list) > 1:
                        n_mth += 1
                    if any(pat.search(b) for b in th_list for _, pat in _BOILERPLATE_RULES):
                        n_bp += 1
                out.append({
                    "id": tid,
                    "path": str(p),
                    "started": d.get("started", ""),
                    "ckpt": Path(d.get("ckpt", "")).parent.parent.name + "/" + Path(d.get("ckpt", "")).parent.name if d.get("ckpt") else "",
                    "ckpt_full": d.get("ckpt", ""),
                    "n_turns": len(turns),
                    "boilerplate_turns": n_bp,
                    "multi_think_turns": n_mth,
                    "mtime": p.stat().st_mtime,
                })
            except Exception:
                continue
        out.sort(key=lambda x: x["mtime"], reverse=True)
        return out

    def read_transcript(self, tid: str) -> dict:
        files = self._transcript_files()
        if tid not in files:
            raise FileNotFoundError(f"Transcript not found: {tid}")
        p = files[tid]
        d = json.loads(p.read_text(encoding="utf-8"))
        enriched = []
        for idx, t in enumerate(d.get("turns", [])):
            item = dict(t)
            item["idx"] = idx
            if t.get("type") == "turn":
                th_list = t.get("think") or []
                th_joined = "\n\n".join(th_list)
                item["lint"] = self.lint_cot(t.get("input", ""), th_joined, t.get("answer", ""), want_think="conditional")
                item["multi_think"] = len(th_list) > 1
            enriched.append(item)
        d["id"] = tid
        d["path"] = str(p)
        d["turns"] = enriched
        return d

    # -----------------------------------------------------------------------
    # Overview & Post-Processing Export
    # -----------------------------------------------------------------------

    def get_overview(self) -> dict:
        anns = self.get_annotations()
        fams = self.get_families()
        mixes = self.list_mixes()
        transcripts = self.list_transcripts()
        by_family = Counter(a.get("family_id") for a in anns)
        by_policy = Counter(f.get("cot_policy", "unset") for f in fams.values())
        return {
            "tokenizer": self._tok_name,
            "code_root": str(self.code_root),
            "repo_root": str(self.repo_root),
            "store_dir": str(self.store_dir),
            "n_synthetics": len(self._task_meta),
            "n_mixes": len(mixes),
            "default_mix": mixes[0]["name"] if mixes else None,
            "n_transcripts": len(transcripts),
            "n_annotations": len(anns),
            "n_families_configured": len(fams),
            "annotations_by_family": dict(by_family),
            "families_by_policy": dict(by_policy),
            "recent_annotations": anns[:8],
        }

    def export_bundle(self) -> dict:
        """Export all saved CoT exemplars & family rules into training-ready SFT + synthetic blueprint bundles."""
        exp_dir = self.store_dir / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        anns = self.get_annotations()
        fams = self.get_families()
        guide = self.get_style_guide()

        # 1. Native mix18 SFT format (supports single-turn, multi-turn, and interleaved <think> + tool calls!)
        sft_records = []
        for a in anns:
            t_list = a.get("turns") if (isinstance(a.get("turns"), list) and a.get("turns")) else [a]
            parts_sft = []
            for idx_t, t in enumerate(t_list):
                pr = (t.get("prompt") or "").strip()
                ans = (t.get("unified_answer") or t.get("original_answer") or "").strip()
                th = (t.get("unified_think") or "").strip()
                calls = self._normalize_tool_calls(t.get("tool_calls") or [])
                if not pr or (not ans and not calls):
                    continue
                body_chunks = []
                if t.get("want_think") != "never" and th:
                    body_chunks.append(f"<|think|>\n{th}\n<|/think|>")
                for tc in calls:
                    op = tc["op"] or "tool"
                    call_inner = f"{tc['args']}<|sep|>{tc['body']}" if tc["body"] else tc["args"]
                    body_chunks.append(f"<|call:{op}|>{call_inner}<|/call|>")
                    res_tag = "res" if tc["ok"] else "err"
                    body_chunks.append(f"<|{res_tag}|>{tc['result']}<|/{res_tag}|>")
                    if t.get("want_think") != "never" and tc["post_think"]:
                        body_chunks.append(f"<|think|>\n{tc['post_think']}\n<|/think|>")
                if ans:
                    body_chunks.append(ans)
                body = "\n".join(body_chunks)
                if idx_t == 0:
                    parts_sft.append(f"{pr}\n<|reply|>\n{body}\n")
                else:
                    parts_sft.append(f"<|user|>\n{pr}\n<|reply|>\n{body}\n")
            if parts_sft:
                sft_records.append("".join(parts_sft) + "<|endoftext|>\n")
        sft_path = exp_dir / "unified_cot_exemplars.txt"
        sft_path.write_text("".join(sft_records), encoding="utf-8")

        # 2. Synthetic generator blueprints grouped by family (ready for post-processing into full synthetics!)
        grouped: dict[str, dict] = {}
        for fid, rule in fams.items():
            grouped[fid] = {"rule": rule, "exemplars": []}
        for a in anns:
            fid = a.get("family_id", "custom")
            entry = grouped.setdefault(fid, {"rule": fams.get(fid, {"family_id": fid}), "exemplars": []})
            t_list = a.get("turns") if (isinstance(a.get("turns"), list) and a.get("turns")) else [{
                "turn_idx": 0,
                "prompt": a.get("prompt"),
                "unified_think": a.get("unified_think"),
                "unified_answer": a.get("unified_answer") or a.get("original_answer"),
                "want_think": a.get("want_think"),
                "tool_calls": a.get("tool_calls", []),
            }]
            bp_turns = []
            for idx_t, t in enumerate(t_list):
                calls = self._normalize_tool_calls(t.get("tool_calls") or [])
                t_norm = {
                    "turn_idx": idx_t,
                    "want_think": t.get("want_think"),
                    "prompt": t.get("prompt"),
                    "unified_think": t.get("unified_think"),
                    "tool_calls": calls,
                    "unified_answer": t.get("unified_answer") or t.get("original_answer"),
                }
                t_norm["wire_preview"] = self.format_turn_wire(t_norm)
                bp_turns.append(t_norm)
            entry["exemplars"].append({
                "id": a["id"],
                "source_type": a.get("source_type"),
                "source_ref": a.get("source_ref"),
                "n_turns": len(bp_turns),
                "n_tool_calls": sum(len(t["tool_calls"]) for t in bp_turns),
                "want_think": a.get("want_think"),
                "prompt": a.get("prompt"),
                "unified_think": a.get("unified_think"),
                "tool_calls": bp_turns[0]["tool_calls"] if bp_turns else [],
                "unified_answer": a.get("unified_answer") or a.get("original_answer"),
                "turns": bp_turns,
                "template_slots": a.get("template_slots", ""),
                "notes": a.get("notes", ""),
            })
        bp_path = exp_dir / "synthetic_blueprints.json"
        _atomic_write_json(bp_path, {
            "exported_at": _now_iso(),
            "style_guide": guide,
            "n_families": len(grouped),
            "n_exemplars": len(anns),
            "families": grouped,
        })

        # 3. Real-corpus mix overrides (strip_external / exclude / cot_rewrite)
        overrides = {
            fid: rule for fid, rule in fams.items()
            if fid.startswith("real:") and rule.get("postprocess_mode") in ("strip_external", "exclude", "cot_rewrite", "direct_only")
        }
        ov_path = exp_dir / "mix_overrides.json"
        _atomic_write_json(ov_path, {
            "exported_at": _now_iso(),
            "n_overrides": len(overrides),
            "overrides": overrides,
        })

        return {
            "exported_at": _now_iso(),
            "n_sft_records": len(sft_records),
            "n_families": len(grouped),
            "n_mix_overrides": len(overrides),
            "paths": {
                "sft_txt": str(sft_path),
                "blueprints_json": str(bp_path),
                "mix_overrides_json": str(ov_path),
            },
        }
