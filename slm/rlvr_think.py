"""Closed-Loop Outcome-Level RLVR (GRPO) for Hybrid Thinking (D272/D273/N518).

Samples K real closed-loop rollouts per prompt via aligned ragged `SLM.step()` where:
  1. The `B_q` unique prompts are prefilled once via zero-copy `_prefill_aligned` so all prompts enter
     their final `[ASST]` token in lockstep;
  2. ONE batched `[ASST]` `SLM.step()` runs on `B_q` rows (8x faster on deep 100-pass `[ASST]` loops!),
     samples K distinct first tokens per prompt, and expands the post-`[ASST]` state `B_q -> B_q * K`;
  3. Remaining autoregressive generation runs with vectorized GPU sampling and `_compact_state` so
     finished rollouts drop out of the batch immediately.

Rewards ONLY verifiable final-answer correctness minus a gentle per-`<think>`-token cost (0.0 on any
wrong, empty, conflicting, or refusal answer), covering all 5 D105-clean Tier-4 reasoning families
(`grid_steps`, `rel_compose`, `rules_branch`, `world_track`, `story_pick`) plus chat/math/fast-path
retention (`word_math`, `reasoning`, `meta_reset`, `fast_path`, optional `gsm8k`/`esnli`).

Differentiable replay uses ONE parallel `SLM.forward()` pass per micro-batch (`replay_logp == rollout_logp`
verified to <1e-8 in fp64) with PPO/GRPO clipping and C1-linearized Schulman k3 KL against a frozen ref.
"""
from collections import Counter, defaultdict, deque
import copy
import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import random
import re
import time

import torch
import torch.nn.functional as F

from slm import tasks as T
from slm.cache import expand_sparse_entries
from slm.harness import _compact_state, _prefill_aligned, _sel0
from slm.layers import block_mask_2chunk, rope, wide
from slm.objectives import Passes, _ponder
from slm.rlvr import _mask_topk, make_ban
from slm.tok import ASST, BOS, END, EOT, HARNESS_ONLY, OPS, PAD, SEP, SPECIAL, THINK, USER

_THINK_RLVR_FREEZE_PREFIXES = (
    "word_in.", "vocab",
    "pre.", "lex_ent.",
    "mem.v.", "mem.gate.", "mem.eta",
    "mem.retro_",
)


def freeze_think_rlvr_base(model):
    """Freeze prelude, 16k word table, LexEnt, and overlay-write/retro-binder params while keeping
    `emb.weight` (incl. THINK=271), `word.weight`, loop, pointers, halt/says gates, mem-read, and coda trainable."""
    n_train = n_frozen = 0
    for name, p in model.named_parameters():
        if any(name == pref or name.startswith(pref) for pref in _THINK_RLVR_FREEZE_PREFIXES):
            p.requires_grad_(False)
            n_frozen += p.numel()
        else:
            p.requires_grad_(True)
            n_train += p.numel()
    return n_train, n_frozen


# ---------------------------------------------------------------------------
# Strict, Zero-Hack Outcome Verifiers (aligned with runs/diag/bench/report.py)
# ---------------------------------------------------------------------------

_REFUSAL_SUBS = (
    "i'm sorry", "i am sorry", "not sure what you're asking", "not sure what you are asking",
    "can't help with", "cannot help with", "provide me with", "more context",
)

_REL_DIR_CHOICES = {
    "above": ["above", "over"],
    "below": ["below", "under"],
    "left": ["left"],
    "right": ["right"],
    "upper-left": ["upper-left", "upper left", "top-left", "top left"],
    "upper-right": ["upper-right", "upper right", "top-right", "top right"],
    "lower-left": ["lower-left", "lower left", "bottom-left", "bottom left"],
    "lower-right": ["lower-right", "lower right", "bottom-right", "bottom right"],
    "overlap": ["overlap", "same position", "same spot", "same location"],
}

_CARD_DIR_CHOICES = {
    "north": ["north"],
    "south": ["south"],
    "east": ["east"],
    "west": ["west"],
    "northeast": ["northeast", "north-east", "north east"],
    "northwest": ["northwest", "north-west", "north west"],
    "southeast": ["southeast", "south-east", "south east"],
    "southwest": ["southwest", "south-west", "south west"],
}

_ALL_DIR_CHOICES = {**_REL_DIR_CHOICES, **_CARD_DIR_CHOICES}

_KIN_RELS = (
    "father", "mother", "son", "daughter", "brother", "sister",
    "grandfather", "grandmother", "grandson", "granddaughter",
    "uncle", "aunt", "nephew", "niece", "husband", "wife", "cousin",
    "father-in-law", "mother-in-law", "son-in-law", "daughter-in-law",
    "brother-in-law", "sister-in-law",
)
_KIN_CHOICES = {k: [k, k.replace("-", " ")] if "-" in k else [k] for k in _KIN_RELS}

_PW_CHOICES = {
    "yes": ["yes", "true"],
    "no": ["no", "false", "not true"],
    "it does not say": ["it does not say", "unknown", "uncertain", "cannot tell", "can't tell", "we cannot tell"],
}

_FOLIO_CHOICES = {
    "True": ["true", "yes"],
    "False": ["false", "no", "not true"],
    "Uncertain": ["uncertain", "unknown", "it does not say", "cannot tell", "can't tell", "we cannot tell"],
}

_WT_YN_CHOICES = {
    "yes": ["yes", "true"],
    "no": ["no", "false", "not true"],
    "maybe": ["maybe", "it does not say", "unknown", "uncertain", "cannot tell", "can't tell"],
}


def _norm_txt(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (s or "").lower())).strip()


def _has_words(text, phrase):
    tn = _norm_txt(text)
    pn = _norm_txt(phrase)
    if not tn or not pn:
        return False
    return f" {pn} " in f" {tn} "


def _named_labels(reply, choices):
    """Exact same longest-phrase-wins label matcher as `runs/diag/bench/report.py`."""
    hits = [(lab, p) for lab, ps in choices.items() for p in ps if _has_words(reply, p)]
    keep = set()
    for lab, p in hits:
        np = _norm_txt(p)
        if not any(l2 != lab and len(_norm_txt(p2)) > len(np) and _has_words(p2, p) for l2, p2 in hits):
            keep.add(lab)
    return keep


_DSL_LEAK_RE = re.compile(
    r"->|=>|==|\binit\[|\b(?:dx|dy)\s*=|;\s*(?:q|check|opt|text)\s*:|\b(?:text|opt)\s*:|(?:^|[\n;])\s*q\s*:",
    re.IGNORECASE,
)

_PROTO_TAG_STRS = tuple(SPECIAL.values()) + ("</think>", "</end>")

_STUTTER_OK = frozenset({
    "the", "and", "not", "for", "from", "into", "that", "this", "with", "are", "was", "were",
    "have", "has", "had", "but", "all", "can", "will", "then", "than", "one", "two", "yes", "now",
})

_TAUTOLOGY_RE = re.compile(
    r"\b(?:all|no|not\s+all)\s+([a-z]{3,})\s+(?:are|is)\s+\1\b"
    r"|\b([a-z]{4,})\s+(?:is|are)\s+\2\b"
)

_GROUNDED_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "into", "are", "was", "were", "have",
    "has", "had", "not", "but", "all", "can", "will", "then", "than", "what", "which", "who",
    "where", "when", "why", "how", "does", "did", "true", "false", "yes", "uncertain", "unknown",
    "answer", "question", "conclusion", "premises", "based", "above", "given", "following",
    "option", "options", "text", "context", "passage", "statement", "sentence", "therefore",
    "because", "since", "about", "there", "their", "they", "them", "she", "her", "his", "him",
    "its", "our", "your", "you", "one", "two", "three", "only", "also", "some", "any", "each",
    "more", "most", "very", "just", "would", "could", "should", "being", "been", "say", "says",
    "said", "tell", "know", "check", "checking", "goal", "start", "step", "reached", "path",
    "matches", "contradicts", "proved", "means", "gives", "relates", "relation", "relative",
})

_GROUNDED_KINDS = frozenset({
    "read_mc", "logic_mc", "folio_tr", "anli_tr", "esnli", "hotpot_qa", "strategy_boolq",
    "grid_steps", "rel_compose", "rules_branch", "world_track", "compound_mc", "drop_num",
})


_PINGPONG_SKIP_CAPS = frozenset({
    "Path", "Goal", "Start", "To", "From", "Reached", "Dead", "For", "Also", "The", "We", "So",
    "Then", "Checking", "Therefore", "First", "Second", "Third", "If", "No", "Yes", "True", "False",
    "Uncertain", "Unknown", "Based", "Given", "Looking", "Ordering", "Following", "Counting",
})

_NAME_MATH_STUTTER_RE = re.compile(r"\b([A-Za-z]{3,})\s*\+\s*\1\b", re.IGNORECASE)
_COMPACT_LOOP_RE = re.compile(r"(.{1,6})\1{4,}")
_BOILERPLATE_THINK_RE = re.compile(
    r"(?:"
    r"\bokay,?\s+the\s+user\s+(?:is\s+asking|wants|mentioned|just\s+asked)"
    r"|\blet\s+me\s+start\s+by\s+(?:recalling|understanding|breaking)"
    r"|\bavoid\s+(?:any\s+)?markdown\b|\bavoid\s+jargon\b|\bwithout\s+being\s+too\s+(?:technical|verbose)\b"
    r"|\blet\s+me\s+structure\s+(?:this|each)\b|\balright,?\s+that\s+should\s+cover\b"
    r")",
    re.IGNORECASE,
)


def _has_boilerplate_think(th_blocks):
    """Detect distilled open-chat meta-planning boilerplate (`Okay, the user... Let me start by recalling...`)."""
    return any(_BOILERPLATE_THINK_RE.search(b) for b in _as_th_blocks(th_blocks))


def _as_th_blocks(th_blocks):
    if not th_blocks:
        return ()
    if isinstance(th_blocks, str):
        return (th_blocks,)
    return th_blocks


_STRUCTURED_V2_KINDS = frozenset({"igsm", "clrs_algo", "pddl_plan", "causal_graph", "logic_puzzle"})


def _has_think_repetition(th_blocks, kind=""):
    """Detect degenerate parrot/ping-pong loops, word stutter, visited-entity cycles, or trivial tautologies inside `<think>`."""
    blocks = _as_th_blocks(th_blocks)
    if not blocks:
        return False
    txt = " ".join(blocks).strip()
    if not txt:
        return False
    is_v2 = kind in _STRUCTURED_V2_KINDS
    # 1. Exact repeated sentence or semicolon-delimited clause (catches CLUTRR `; X is Y, so Z;` loops & stuck steps!)
    if is_v2:
        raw_clauses = [" ".join(re.findall(r"[a-z0-9+\-*/=]+", s.lower())) for s in re.split(r"[.!?\n;]+", txt)]
        sents = [s for s in raw_clauses if len(s) >= 8]
        short_sents = [s for s in raw_clauses if 3 <= len(s) < 8]
        if len(short_sents) >= 3 and max(Counter(short_sents).values()) >= 3:
            return True
    else:
        sents = [_norm_txt(s) for s in re.split(r"[.!?\n;]+", txt)]
        sents = [s for s in sents if len(s) >= 10]
    if len(sents) >= 2:
        sc = Counter(sents)
        if max(sc.values()) >= 2:
            return True
    # 2. Repeated n-gram >= 3 times (on structured v2 traces use 7-token alnum n-grams so short
    #    truth-table/modulo step fragments don't collide while oscillating multi-step loops are caught)
    words = re.findall(r"[a-z0-9]+", txt.lower()) if is_v2 else _norm_txt(txt).split()
    ng_k = 7 if is_v2 else 5
    ng_min = 4 if is_v2 else 3
    if len(words) >= ng_k * 3:
        ng = Counter(tuple(words[i:i + ng_k]) for i in range(len(words) - ng_k + 1))
        if max(ng.values()) >= ng_min:
            return True
    # 3. Short word stutter & periodic token-sequence loops (periods 1-4 incl. short words & numbers):
    if is_v2:
        alnum = words
        # Keep math operators attached so legitimate equations like `Y=2*(-2)+2=-2` never collapse to `2 2 2 2`,
        # while whitespace/comma-separated loops (`1 1 1 1`, `go go go go`, `Oak Pine` x4, `A B` x4) are caught!
        ws_toks = re.findall(r"[a-z0-9+\-*/=]+", re.sub(r"\[[^\]]{1,40}\]", " ", txt.lower()))
        ws_raw = re.findall(r"[a-z0-9+\-*/=]+", txt.lower())
        # Back-to-back 3x alpha stutter (len >= 3)
        for i in range(len(alnum) - 2):
            if alnum[i].isalpha() and len(alnum[i]) >= 3 and alnum[i] == alnum[i + 1] == alnum[i + 2]:
                return True
        # Period-1 loops (`go go go go`, `1 1 1 1` outside bracketed arrays/stacks, or >= 5 anywhere)
        for i in range(len(ws_toks) - 3):
            if ws_toks[i] == ws_toks[i + 1] == ws_toks[i + 2] == ws_toks[i + 3]:
                return True
        for i in range(len(ws_raw) - 4):
            if ws_raw[i] == ws_raw[i + 1] == ws_raw[i + 2] == ws_raw[i + 3] == ws_raw[i + 4]:
                return True
        # Period-2..4 consecutive loops (`Oak Pine` x4, `A B` x4, `x=1` x4, etc.)
        for p in (2, 3, 4):
            lim = len(ws_toks) - 4 * p + 1
            for i in range(max(0, lim)):
                pat = ws_toks[i:i + p]
                if (
                    ws_toks[i + p:i + 2 * p] == pat
                    and ws_toks[i + 2 * p:i + 3 * p] == pat
                    and ws_toks[i + 3 * p:i + 4 * p] == pat
                ):
                    return True
        if len(alnum) >= 5:
            for i in range(len(alnum) - 4):
                wc = Counter(w for w in alnum[i:i + 5] if len(w) >= 3 and w.isalpha() and w not in _STUTTER_OK)
                if wc and max(wc.values()) >= 4:
                    return True
    else:
        stutter_txt = re.sub(r"^(?:Path\s+from\s+\S+\s+to\s+\S+\s*:|Goal\s*:\s*\S+\s+to\s+\S+\s*[.])", "", txt)
        stutter_txt = re.sub(r"Reached\s+\S+.*$", "", stutter_txt)
        s_words = _norm_txt(stutter_txt).split()
        if len(s_words) >= 5:
            win = min(6, len(s_words))
            for i in range(len(s_words) - win + 1):
                wc = Counter(w for w in s_words[i:i + win] if len(w) >= 3 and w.isalpha() and w not in _STUTTER_OK)
                if wc and max(wc.values()) >= 3:
                    return True
    # 4. Visited-entity ping-pong inside `Path from ...` / `Goal: ...` graph walks (same name visited >= 4 times)
    if txt.startswith(("Path from ", "Goal:")):
        ent_hits = [w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", txt) if w not in _PINGPONG_SKIP_CAPS]
        if ent_hits and max(Counter(ent_hits).values()) >= 4:
            return True
    # 5. Name-arithmetic gibberish (`Guillermina + Guillermina`), compact char/op loops (`1+1+1+1+1`, `000000`), or tautology
    if _NAME_MATH_STUTTER_RE.search(txt) or _COMPACT_LOOP_RE.search(txt):
        return True
    norm_all = _norm_txt(txt)
    if _TAUTOLOGY_RE.search(norm_all):
        return True
    return False


def _has_dsl_leak(th_blocks):
    return any(_DSL_LEAK_RE.search(b) for b in _as_th_blocks(th_blocks))


def _has_think_answer_contradiction(th_blocks, ans_str, kind=""):
    """Detect direct contradiction between `<think>`'s explicit final verdict and the final answer."""
    blocks = _as_th_blocks(th_blocks)
    if not blocks or not (ans_str or "").strip():
        return False
    txt = " ".join(blocks).strip()
    if not txt:
        return False
    tail = txt[-220:].lower()
    ans_low = ans_str.strip().lower()

    if kind in ("rules_branch", "folio_tr", "anli_tr", "esnli", "strategy_boolq", ""):
        ans_hits = _named_labels(ans_low, _PW_CHOICES)
        ans_pol = None
        if len(ans_hits) == 1:
            av = next(iter(ans_hits))
            ans_pol = "pos" if av == "yes" else ("neg" if av == "no" else "unk")
        m = list(re.finditer(
            r"(?:(?:so|therefore|thus)\s+(?:the\s+answer\s+is\s+|it\s+is\s+|the\s+conclusion\s+is\s+|the\s+statement\s+is\s+)?|(?:the\s+)?(?:conclusion|statement)\s+is\s+|answer\s+is\s+)"
            r"(not\s+clear|unclear|not\s+stated|not\s+mentioned|not\s+supported|cannot\s+be\s+determined|does\s+not\s+follow|not\s+necessarily|"
            r"not\s+true|not\s+correct|not\s+accurately\s+described|incorrect|"
            r"yes|no|true|false|uncertain|unknown|it does not say|cannot tell|can't tell)\b",
            tail,
        ))
        if m and ans_pol is not None:
            tv = re.sub(r"\s+", " ", m[-1].group(1).strip())
            if tv in ("yes", "true"):
                th_pol = "pos"
            elif tv in ("no", "false", "not true", "not correct", "not accurately described", "incorrect"):
                th_pol = "neg"
            else:
                th_pol = "unk"
            if th_pol != ans_pol:
                return True
        # Catch `"we cannot determine ... Therefore, the statement is False/True"` self-contradictions!
        if ans_pol in ("pos", "neg") and re.search(
            r"\b(?:cannot|can't|could\s+not|unable\s+to)\s+(?:determine|tell|conclude)\b|\bnot\s+enough\s+information\b",
            tail,
        ):
            return True

    if kind == "grid_steps":
        m = list(re.finditer(r"(?:which\s+is|:\s*)\s*([a-z-]+)\s*[.]?$", tail))
        if m:
            th_dir = _named_labels(m[-1].group(1), _ALL_DIR_CHOICES)
            ans_dir = _named_labels(ans_low, _ALL_DIR_CHOICES)
            if len(th_dir) == 1 and len(ans_dir) == 1 and th_dir != ans_dir:
                return True

    if kind == "rel_compose":
        m = list(re.finditer(r"(?:relation\s+is|reached\s+[a-z0-9_'-]+\s*:)\s*([a-z-]+)\s*[.]?$", tail))
        if m:
            th_rel = _named_labels(m[-1].group(1), _KIN_CHOICES)
            ans_rel = _named_labels(ans_low, _KIN_CHOICES)
            if len(th_rel) == 1 and len(ans_rel) == 1 and th_rel != ans_rel:
                return True

    if kind in ("chat_concise", ""):
        # Catch `<think>` stating `"So second is Bob."` / `"so the spoon is still silver."` / `"So D is A."` while `<asst>` outputs a different word!
        m_cc = list(re.finditer(
            r"(?:so\s+second\s+is|so\s+[a-z0-9_'-]+\s+is\s+in\s+the\s+middle|is\s+still|so\s+[a-z0-9_'-]+\s+is)\s+([a-z0-9_'-]+)\s*[.]?$",
            tail,
        ))
        if m_cc:
            th_val = m_cc[-1].group(1).strip()
            if th_val and th_val not in ("not", "in", "the", "a", "an") and not re.search(rf"(?<![a-z0-9]){re.escape(th_val)}(?![a-z0-9])", ans_low):
                return True

    return False


def _is_ungrounded_think(th_blocks, prompt, kind=""):
    """Detect hallucinated/off-topic `<think>` sharing zero content tokens with the prompt on grounded tasks."""
    blocks = _as_th_blocks(th_blocks)
    if not blocks or kind not in _GROUNDED_KINDS:
        return False
    txt = " ".join(blocks).strip()
    th_words = _norm_txt(txt).split()
    if len(th_words) < 6:
        return False
    p_words = _norm_txt(prompt).split()
    p_content = {w for w in p_words if len(w) >= 3 and w.isalpha() and w not in _GROUNDED_STOPWORDS}
    th_content = {w for w in th_words if len(w) >= 3 and w.isalpha() and w not in _GROUNDED_STOPWORDS}
    if kind == "grid_steps":
        # Allow single uppercase entity letters (e.g., U, K, A) to ground StepGame traces
        p_lets = set(re.findall(r"\b[A-Z]\b", prompt or ""))
        th_lets = set(re.findall(r"\b[A-Z]\b", txt))
        if p_lets & th_lets:
            return False
    if len(p_content) >= 3 and not (th_content & p_content):
        return True
    return False


def audit_think_quality(th_blocks, prompt, ans_str, kind=""):
    """Run all general plain-English thought-quality checks (DSL leak, repetition/stutter/compact-loop/tautology,
    thought-answer contradiction, ungrounded hallucination, distilled-chat boilerplate, multi-<think>)."""
    blocks = _as_th_blocks(th_blocks)
    dsl = _has_dsl_leak(blocks)
    rep = _has_think_repetition(blocks, kind=kind)
    contra = _has_think_answer_contradiction(blocks, ans_str, kind=kind)
    ungrounded = _is_ungrounded_think(blocks, prompt, kind=kind)
    boilerplate = _has_boilerplate_think(blocks)
    multi_think = len(blocks) > 1
    return {
        "dsl": dsl,
        "rep": rep,
        "contra": contra,
        "ungrounded": ungrounded,
        "boilerplate": boilerplate,
        "multi_think": multi_think,
        "clean": not (dsl or rep or contra or ungrounded or boilerplate or multi_think),
    }


def _is_clean_answer(ans, max_chars=260):
    s = (ans or "").strip()
    if not s or len(s) > max_chars:
        return False
    low = s.lower()
    return not any(bad in low for bad in _REFUSAL_SUBS)


def _extract_last_int(text):
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else None


def _has_int(text, n):
    return bool(re.search(rf"(?<!\d){re.escape(str(n))}(?!\d)", text))


def _check_exact_int(ans, target, forbid=()):
    if not _is_clean_answer(ans):
        return False
    s = ans.strip()
    if _extract_last_int(s) != str(target):
        return False
    for bad in forbid:
        if bad != target and _has_int(s, bad):
            return False
    return True


def _check_word(ans, target, forbid=()):
    if not _is_clean_answer(ans):
        return False
    low = ans.strip().lower()
    if not re.search(rf"\b{re.escape(target.lower())}\b", low):
        return False
    return not any(b.lower() in low for b in forbid)


def _check_esnli(ans, verdict):
    if not _is_clean_answer(ans):
        return False
    low = ans.strip().lower()
    if verdict == "yes":
        return bool(re.match(r"^yes\b", low))
    if verdict == "no":
        return bool(re.match(r"^no\b", low)) and not low.startswith("not necessarily")
    return low.startswith("it does not say") or low.startswith("cannot tell") or low.startswith("we cannot tell")


def _check_grid_steps(ans, gold):
    if not _is_clean_answer(ans):
        return False
    g = gold.strip().lower()
    if g in ("yes", "no"):
        return _named_labels(ans, {"yes": ["yes"], "no": ["no"]}) == {g}
    if g in _ALL_DIR_CHOICES or g == "same spot":
        ch = dict(_ALL_DIR_CHOICES)
        if g not in ch:
            ch[g] = [g, g.replace("-", " ")]
        return _named_labels(ans, ch) == {g}
    # Generic spatial entity answer (`entity_lookup` or `farther`, e.g. `"the hall"`, `"Alice"`, `"A"`, `"the red cone"`)
    s = ans.strip()
    if ";" in s or re.search(r"\bor\b", s.lower()):
        return False
    an = _norm_txt(s)
    gn = _norm_txt(g)
    if not an or not gn:
        return False
    core = re.sub(r"^(?:the|a|an)\s+", "", gn).strip()
    a_core = re.sub(r"^(?:the|a|an)\s+", "", an).strip()
    if not core:
        return False
    if a_core == core or an == gn:
        return True
    if len(an) > max(40, len(gn) * 2 + 18):
        return False
    if len(core) == 1:
        # Single-letter entity (`A`..`Z`): require exact letter match without competing uppercase letters
        caps_a = set(re.findall(r"\b[A-Z]\b", s))
        if caps_a and caps_a != {gold.strip().upper()}:
            return False
        return bool(re.search(rf"(?:^|\b(?:is|agent|object|item|symbol|unit|block|marker|figure|token)\s+){re.escape(core)}$", an))
    return _has_words(an, core)


def _check_kinship(ans, gold):
    if not _is_clean_answer(ans):
        return False
    g = gold.strip().lower()
    ch = dict(_KIN_CHOICES)
    if g not in ch:
        ch[g] = [g, g.replace("-", " ")]
    return _named_labels(ans, ch) == {g}


def _check_rules_branch(ans, gold):
    if not _is_clean_answer(ans):
        return False
    if gold in _FOLIO_CHOICES:
        return _named_labels(ans, _FOLIO_CHOICES) == {gold}
    g = gold.strip().lower()
    if g in _PW_CHOICES:
        return _named_labels(ans, _PW_CHOICES) == {g}
    return _norm_txt(ans) == _norm_txt(gold)


def _check_yes_no(ans, gold):
    if not _is_clean_answer(ans):
        return False
    g = gold.strip().lower().rstrip(".")
    target = "yes" if g in ("yes", "true") else "no"
    return _named_labels(ans, {"yes": ["yes", "true"], "no": ["no", "false"]}) == {target}


def _check_short_span(ans, gold):
    """Strict zero-hack verifier for factual short-span QA (HotpotQA): exact match or concise reply naming gold."""
    if not _is_clean_answer(ans, max_chars=160):
        return False
    g_raw = gold.strip()
    g_low = g_raw.lower().rstrip(".")
    if g_low in ("yes", "no"):
        return _check_yes_no(ans, g_low)
    gn = _norm_txt(g_raw)
    an = _norm_txt(ans)
    if not gn or not an:
        return False
    if an == gn:
        return True
    # Allow brief natural wrapper ("The answer is X." / "It was X.") without accepting long paragraph dumps
    if len(an) <= max(44, len(gn) * 2 + 18) and len(gn) >= 3 and _has_words(an, gn):
        return True
    return False


def _strip_think_tags(ans):
    s = (ans or "").strip()
    if s.startswith("<|think|>") and "<|/think|>" in s:
        return s.partition("<|/think|>")[2].strip()
    return s


_WT_CAP_SKIP = frozenset({
    "the", "who", "what", "where", "which", "when", "why", "how", "before", "after", "while", "then",
    "next", "now", "well", "does", "did", "is", "are", "was", "were", "can", "could", "would", "in",
    "on", "at", "by", "from", "into", "to", "one", "more", "so", "if", "and", "or", "but", "not",
    "put", "place", "add", "drop", "set", "pack", "tuck", "move", "shift", "carry", "transfer", "bring",
    "remove", "take", "pull", "lift", "grab", "empty", "clear", "unload", "dump",
})

_WT_COUNT_WORDS = {
    "0": ["0", "zero", "none", "no objects", "no items", "nothing"],
    "1": ["1", "one"],
    "2": ["2", "two"],
    "3": ["3", "three"],
    "4": ["4", "four"],
    "5": ["5", "five"],
    "6": ["6", "six"],
    "7": ["7", "seven"],
    "8": ["8", "eight"],
    "9": ["9", "nine"],
}


def _make_world_track_checker(prompt, gold):
    """Build an exact, order-invariant verifier for every `t_world_track` subtype (open-container Boxes + bAbI)."""
    g_raw = gold.strip()
    g_low = g_raw.lower()
    p_low = prompt.lower()
    q_sent = re.split(r"(?<=[.!?])\s+", prompt.strip())[-1].lower()
    body_low = prompt[:max(0, len(prompt) - len(q_sent))].lower()

    # 1. Yes / No / Maybe / It does not say
    if g_low in ("yes", "no", "maybe", "it does not say"):
        target = "maybe" if g_low in ("maybe", "it does not say") else g_low
        return lambda ans, th, t=target: _is_clean_answer(ans) and _named_labels(ans, _WT_YN_CHOICES) == {t}

    # 2. Place answer ("in the yard", "on the table", ...)
    m_pl = re.fullmatch(r"(?:in|on|by|under)\s+the\s+([a-z]+)", g_low)
    if m_pl:
        gold_loc = m_pl.group(1)
        locs = set(re.findall(r"\b(?:in|on|by|under|to|at|from|into|toward|entered|left|reached)\s+the\s+([a-z]+)\b", body_low))
        locs.add(gold_loc)
        ch = {loc: [loc] for loc in locs}
        return lambda ans, th, c=ch, gl=gold_loc: _is_clean_answer(ans) and _named_labels(ans, c) == {gl}

    # 3. Numbered container answer ("tin 3", "crate 2", ...)
    m_nc = re.fullmatch(r"([a-z]+)\s+(\d+)", g_low)
    if m_nc:
        cname = m_nc.group(1)
        conts = {f"{cname} {d}" for d in re.findall(rf"\b{re.escape(cname)}\s+(\d+)\b", p_low)}
        conts.add(g_low)
        ch = {c: [c] for c in conts}
        return lambda ans, th, c=ch, gl=g_low: _is_clean_answer(ans) and _named_labels(ans, c) == {gl}

    # 4. Colored container answer ("the brown crib", "the red basket", ...)
    m_cc = re.fullmatch(r"the\s+([a-z]+)\s+([a-z]+)", g_low)
    if m_cc and m_cc.group(1) in T.COLORS:
        cname = m_cc.group(2)
        found_cols = set(re.findall(rf"\bthe\s+([a-z]+)\s+{re.escape(cname)}\b", p_low))
        if re.search(r"\bwhich\b", q_sent) or len(found_cols) >= 2:
            conts = {f"{col} {cname}" for col in found_cols}
            target = f"{m_cc.group(1)} {cname}"
            conts.add(target)
            ch = {c: [c, f"the {c}"] for c in conts}
            return lambda ans, th, c=ch, t=target: _is_clean_answer(ans) and _named_labels(ans, c) == {t}

    # 4a. Integer count answer ("0", "1", "2", ...)
    if g_low.isdigit():
        cnt_choices = dict(_WT_COUNT_WORDS)
        if g_low not in cnt_choices:
            cnt_choices[g_low] = [g_low]
        for extra_n in re.findall(r"\b\d+\b", p_low):
            cnt_choices.setdefault(extra_n, [extra_n])
        return lambda ans, th, c=cnt_choices, gl=g_low: _is_clean_answer(ans) and _named_labels(ans, c) == {gl}

    # 4b. Unheld object ("no one" / "nobody")
    if g_low in ("no one", "nobody"):
        ppl = {w.lower() for w in re.findall(r"\b([A-Z][a-zA-Z'-]{1,})\b", prompt) if w.lower() not in _WT_CAP_SKIP}
        def _chk_no_one(ans, th, names=frozenset(ppl)):
            if not _is_clean_answer(ans):
                return False
            if not any(_has_words(ans, w) for w in ("no one", "nobody", "none")):
                return False
            return not any(_has_words(ans, n) for n in names)
        return _chk_no_one

    # 4c. Single capitalized person name ("Mia", "Sam", "Whiskers", ...)
    if re.fullmatch(r"[A-Z][a-zA-Z'-]{1,}", g_raw) and g_low not in ("yes", "no", "maybe", "nothing", "none"):
        ppl = {w.lower() for w in re.findall(r"\b([A-Z][a-zA-Z'-]{1,})\b", prompt) if w.lower() not in _WT_CAP_SKIP}
        ppl.add(g_low)
        ch = {n: [n] for n in ppl}
        return lambda ans, th, c=ch, gl=g_low: _is_clean_answer(ans) and _named_labels(ans, c) == {gl}

    # 5. Empty container ("nothing" / "none") or multi/single item set ("the ink and the trail", "the straw")
    # Extract scenario items from prompt (`the <noun>` excluding colors, container nouns from question, and "one")
    # Colored container nouns ("the red crib") -> exclude both color and container word
    cont_nouns = set()
    for col_w, noun_w in re.findall(r"\bthe\s+([a-z]+)\s+([a-z]+)\b", p_low):
        if col_w in T.COLORS:
            cont_nouns.add(noun_w)
    for noun_w in re.findall(r"\b([a-z]+)\s+\d+\b", p_low):
        cont_nouns.add(noun_w)
    skip = set(T.COLORS) | cont_nouns | {"one", "same", "other"}

    if g_low in ("nothing", "none"):
        cand_objs = {w for w in re.findall(r"\bthe\s+([a-z]+)\b", p_low) if w not in skip}
        def _chk_empty(ans, th, objs=frozenset(cand_objs)):
            if not _is_clean_answer(ans):
                return False
            if not any(_has_words(ans, w) for w in ("nothing", "none", "empty")):
                return False
            return not any(_has_words(ans, o) for o in objs)
        return _chk_empty

    # Item set: order-invariant exact match on all objects in gold_set vs scenario objects
    parts = [re.sub(r"^(?:the|a|an)\s+", "", p.strip()) for p in re.split(r"\s+and\s+", g_low) if p.strip()]
    gold_set = frozenset(parts)
    cand_objs = ({w for w in re.findall(r"\bthe\s+([a-z]+)\b", p_low) if w not in skip} | set(gold_set))

    def _chk_set(ans, th, gset=gold_set, objs=frozenset(cand_objs)):
        if not _is_clean_answer(ans):
            return False
        if any(_has_words(ans, w) for w in ("nothing", "empty")):
            return False
        named = {o for o in objs if _has_words(ans, o)}
        return named == gset

    return _chk_set


def _make_options_mc_checker(opts, gold):
    """Strict unique-option `named_labels` verifier for 2–5 way MC problems (RACE, LogiQA2, ReClor, story_pick).
    Rejects multi-option `;`-separated dumps (unless gold contains `;`) and overly verbose dumps."""
    g_raw = gold.strip()
    g_norm = _norm_txt(g_raw)
    allow_semi = ";" in g_raw
    max_len = max(len(g_raw) + 40, int(len(g_raw) * 1.45))

    def _ok_shape(ans):
        s = ans.strip()
        if not _is_clean_answer(s):
            return False
        if (not allow_semi) and (";" in s):
            return False
        if len(s) > max_len:
            return False
        return True

    matched_key = None
    for o in opts:
        if _norm_txt(o) == g_norm:
            matched_key = o
            break
    if matched_key is not None and len(opts) >= 2:
        ch = {o: [o] for o in opts}
        return lambda ans, th, c=ch, mk=matched_key, gn=g_norm: (
            _ok_shape(ans) and (_norm_txt(ans) == gn or _named_labels(ans, c) == {mk})
        )
    return lambda ans, th, gn=g_norm: _ok_shape(ans) and _norm_txt(ans) == gn


def _make_story_pick_checker(prompt, gold):
    """Extract the 2/3/4 MC options from `t_story_pick`'s prompt tail and enforce unique `named_labels` match."""
    tail = prompt.strip()
    opts = []
    if ":" in tail:
        after = tail.rsplit(":", 1)[1].strip()
        if after.endswith(("?", ".")):
            after = after[:-1].strip()
        sep = "; " if "; " in after else ", "
        raw_parts = [p.strip() for p in after.split(sep) if p.strip()]
        if raw_parts and " or " in raw_parts[-1]:
            left, right = raw_parts[-1].rsplit(" or ", 1)
            raw_parts = raw_parts[:-1] + [left.strip(), right.strip()]
        opts = [p for p in raw_parts if p]
    return _make_options_mc_checker(opts, gold)


# ---------------------------------------------------------------------------
# Verifiable Problem Pool (D105-clean Hard Tier-4 + Real Adult FOLIO/RACE/LogiQA)
# ---------------------------------------------------------------------------

_TIER4_HARD_MIN_TOKS = {
    "grid_steps": 185,
    "rel_compose": 180,
    "rules_branch": 150,
    "world_track": 165,
    "story_pick": 180,
}


@dataclass
class ThinkProblem:
    prefix_turns: tuple   # ((user_str, asst_str), ...)
    prompt: str
    kind: str
    want_think: bool
    check_fn: object      # callable(answer_str, think_blocks_str_list) -> bool
    desc: str = ""
    format_fn: object = None  # optional callable(answer_str) -> bool for partial full-option format shaping


def _make_compound_mc_example(r):
    """100% D105-clean synthetic multi-clause assignment MC (zero overlap with MuSR): 3 people, 2 roles
    (1 solo + 1 pair), semicolon-separated permuted options, plus a plain-English `<think>` plan."""
    role_pairs = (
        ("Setup", "Cleanup"), ("Cooking", "Serving"), ("Packing", "Checking"),
        ("Sorting", "Labeling"), ("Painting", "Sanding"), ("Writing", "Editing"),
        ("Planning", "Hosting"), ("Driving", "Navigation"), ("Mixing", "Baking"),
        ("Loading", "Unloading"), ("Filing", "Reviewing"), ("Framing", "Wiring"),
    )
    r1, r2 = r.choice(role_pairs)
    p_solo, p_b, p_c = (T.cap(x) for x in r.sample(T.PEOPLE, 3))
    style = r.randrange(4)
    if style == 0:
        story = (
            f"{p_solo}, {p_b}, and {p_c} need to split two jobs: one person on {r1}, and two people on {r2}. "
            f"{p_solo} has the most experience handling {r1} alone. "
            f"{p_b} and {p_c} work very well together on {r2}, while neither wants to do {r1} solo."
        )
        plan = (
            f"We need one person for {r1} and two for {r2}. "
            f"{p_solo} is best for {r1} alone, and {p_b} and {p_c} pair well on {r2}. "
            f"The matching full option is {r1}: {p_solo}, {r2}: {p_b} and {p_c}."
        )
    elif style == 1:
        story = (
            f"For the project, one person must take {r1} and the other two must team up on {r2}. "
            f"{p_b} struggled with {r1} before and prefers teaming up with {p_c}. "
            f"{p_c} also does best on {r2} alongside {p_b}, whereas {p_solo} is strong at {r1} independently."
        )
        plan = (
            f"{p_b} and {p_c} belong together on {r2}, leaving {p_solo} for {r1}. "
            f"So the full option is {r1}: {p_solo}, {r2}: {p_b} and {p_c}."
        )
    elif style == 2:
        story = (
            f"The team of {p_b}, {p_solo}, and {p_c} must assign one solo lead for {r1} and a pair for {r2}. "
            f"{p_solo} does not enjoy pair work on {r2} and excels at {r1}. "
            f"{p_b} and {p_c} are an efficient pair for {r2}."
        )
        plan = (
            f"{p_solo} excels solo at {r1}, while {p_b} and {p_c} make a strong pair for {r2}. "
            f"Therefore the best assignment is {r1}: {p_solo}, {r2}: {p_b} and {p_c}."
        )
    else:
        story = (
            f"Three volunteers—{p_c}, {p_solo}, and {p_b}—must cover {r1} (1 person) and {r2} (2 people). "
            f"Only {p_solo} is certified for {r1}. {p_b} and {p_c} collaborate smoothly on {r2}."
        )
        plan = (
            f"Only {p_solo} can take {r1}, so {p_b} and {p_c} cover {r2}. "
            f"Matching the full option gives {r1}: {p_solo}, {r2}: {p_b} and {p_c}."
        )
    gold = f"{r1}: {p_solo}, {r2}: {p_b} and {p_c}"
    d1 = f"{r1}: {p_b}, {r2}: {p_solo} and {p_c}"
    d2 = f"{r1}: {p_c}, {r2}: {p_solo} and {p_b}"
    opts = [gold, d1, d2]
    r.shuffle(opts)
    q = r.choice((
        "What is the best team assignment?",
        "Which assignment fits everyone best?",
        "How should the tasks be assigned?",
    ))
    prompt = f"{story}\n\n{q} which one: {opts[0]}; {opts[1]} or {opts[2]}?"
    return prompt, opts, gold, plan


def compound_mc_sft_conv(r, max_len, tok):
    """Pack 100% D105-clean plain-English compound-option assignment turns into a `T.Conv` for SFT cold-start."""
    tid = T.KINDS.index("story_pick") if "story_pick" in T.KINDS else 0
    turns = []
    used = 1  # BOS
    while used < max_len - 48:
        prompt, _, gold, plan = _make_compound_mc_example(r)
        head = [USER] + tok.enc(prompt) + [ASST]
        use_th = r.random() < 0.80
        tail = ([THINK] + tok.enc(plan) + [END] + tok.enc(gold) + [EOT]) if use_th else (tok.enc(gold) + [EOT])
        toks = head + tail
        if used + len(toks) > max_len:
            if not turns:
                toks = toks[:max_len - used]
                turns.append(T.Turn(tid, prompt, gold, toks, ([0] * len(head) + [1] * len(tail))[:len(toks)], {}, {}, []))
            break
        turns.append(T.Turn(tid, prompt, gold, toks, [0] * len(head) + [1] * len(tail), {}, {}, []))
        used += len(toks)
    return T.Conv(turns, {}, {}, tok)


class ThinkTaskPool:
    """100% D105-clean verifiable pool: supports `tier4`, `all`, and `general` (~75% real verifiable English
    reasoning tasks across reading MC, 2-hop HotpotQA, balanced FOLIO, LogiQA2/ReClor, ANLI/e-SNLI,
    StrategyQA/BoolQ, DROP/GSM8K, ARC/OBQA/ECQA/ScienceQA + ~25% Tier-4 & fast-path retention)."""

    def __init__(self, tok, data_root=None, mode="tier4", hard_p=0.80):
        self.tok = tok
        self.mode = mode
        self.hard_p = float(hard_p)
        if data_root:
            root = Path(data_root)
        else:
            root = Path(__file__).resolve().parents[1] / "data"
            if not root.exists() and (Path.cwd() / "data").exists():
                root = Path.cwd() / "data"
        def _pick(*rels):
            for rel in rels:
                p = root / rel
                if p.exists():
                    return p
            return root / rels[-1]
        # Prefer self-contained mix22/train/ first, falling back to mix18/mix17 and legacy directories
        folio_p = _pick("mix22/train/folio-train.txt", "mix18/train/folio-train.txt", "mix17/train/folio-train.txt", "mix11-src/folio-train-bal.txt", "mix11-src/folio-train.txt")
        self.folio_tr = self._load_folio(folio_p)
        by_lbl = defaultdict(list)
        for item in self.folio_tr:
            by_lbl[item[1]].append(item)
        self.folio_by_label = tuple((lbl, tuple(v)) for lbl, v in sorted(by_lbl.items()) if v)
        self.race_mc = self._load_mc(_pick("mix22/train/race-train.txt", "mix18/train/race-train.txt", "mix17/train/race-train.txt", "mix10b-src/clean-race_reading_comprehension-train.txt"), limit=8000)
        self.logic_mc = (
            self._load_mc(_pick("mix22/train/logiqa2-train.txt", "mix18/train/logiqa2-train.txt", "mix17/train/logiqa2-train.txt", "mix10b-src/logiqa2-train.txt"), limit=6000)
            + self._load_mc(_pick("mix22/train/reclor-train.txt", "mix18/train/reclor-train.txt", "mix17/train/reclor-train.txt", "mix10b-src/reclor-train.txt"), limit=3500)
        )
        self.gsm8k = self._load_gsm8k(_pick("mix22/train/math_reasoning-train.txt", "mix18/train/math_reasoning-train.txt", "mix17/train/math_reasoning-train.txt", "mix10b-src/math_reasoning-train.txt")) if mode != "tier4" else ()
        self.esnli = self._load_esnli(_pick("mix22/train/e_snli-train.txt", "mix18/train/e_snli-train.txt", "mix17/train/e_snli-train.txt", "mix10b-src/clean-e_snli-train.txt")) if mode != "tier4" else ()
        if mode in ("general", "grounded", "v2", "v3"):
            self.read_mc = (
                self._load_mc(_pick("mix22/train/quail-train.txt", "mix18/train/quail-train.txt", "mix17/train/quail-train.txt", "mix10b-src/quail-train.txt"), limit=5000, max_chars=1550)
                + self._load_mc(_pick("mix22/train/cosmosqa-train.txt", "mix18/train/cosmosqa-train.txt", "mix17/train/cosmosqa-train.txt", "mix10b-src/cosmosqa-train.txt"), limit=6000, max_chars=1350)
                + self.race_mc[:5000]
            )
            if mode == "general":
                self.sci_cs_mc = (
                    self._load_mc(_pick("mix22/train/arc_obqa-train.txt", "mix18/train/arc_obqa-train.txt", "mix17/train/arc_obqa-train.txt", "mix10b-src/arc_obqa-train.txt"), limit=5000, max_chars=700)
                    + self._load_mc(_pick("mix22/train/commonsenseqa-train.txt", "mix18/train/commonsenseqa-train.txt", "mix17/train/commonsenseqa-train.txt", "mix10b-src/commonsenseqa-train.txt"), limit=5000, max_chars=700)
                    + self._load_mc(_pick("mix22/train/ecqa_human_cot-train.txt", "mix18/train/ecqa_human_cot-train.txt", "mix17/train/ecqa_human_cot-train.txt", "mix13-cot-src/ecqa_human_cot-train.txt"), limit=5000, max_chars=700)
                    + self._load_mc(_pick("mix22/train/scienceqa_text_cot_dm-train.txt", "mix22/train/scienceqa_text_cot-train.txt", "mix18/train/scienceqa_text_cot-train.txt", "mix17/train/scienceqa_text_cot-train.txt", "mix13-cot-src/scienceqa_text_cot-train.txt"), limit=5000, max_chars=900)
                )
            else:
                self.sci_cs_mc = ()
            self.hotpot_qa = () if mode == "v3" else self._load_hotpot(_pick("mix22/train/hotpot_clues_cot_dm_v2-train.txt", "mix22/train/hotpot_clues_cot-train.txt", "mix18/train/hotpot_clues_cot-train.txt", "mix17/train/hotpot_clues_cot-train.txt", "mix13-cot-src/hotpot_clues_cot-train.txt"), limit=12000)
            self.anli_tr = () if mode == "v3" else self._load_anli(_pick("mix22/train/anli_reasons_cot-train.txt", "mix18/train/anli_reasons_cot-train.txt", "mix17/train/anli_reasons_cot-train.txt", "mix13-cot-src/anli_reasons_cot-train.txt"), limit_per_class=4000)
            yn_paths = [_pick("mix22/train/boolq-train.txt", "mix18/train/boolq-train.txt", "mix17/train/boolq-train.txt", "mix10b-src/clean-boolq-train.txt")]
            if mode == "general":
                yn_paths.append(_pick("mix22/train/strategyqa_dm-train.txt", "mix22/train/strategyqa-train.txt", "mix18/train/strategyqa-train.txt", "mix17/train/strategyqa-train.txt", "mix10b-src/strategyqa-train.txt"))
            self.strategy_boolq = () if mode == "v3" else self._load_yes_no_balanced(yn_paths, limit_per_class=3000)
            self.drop_num = () if mode == "v3" else self._load_drop_int(_pick("mix22/train/drop-train.txt", "mix18/train/drop-train.txt", "mix17/train/drop-train.txt", "mix10b-src/clean-drop_numerical_reading_qa-train.txt"), limit=4000)
            if mode != "v3":
                self.gsm8k = self.gsm8k + self._load_cot_int(_pick("mix22/train/gsm8k_socratic_cot-train.txt", "mix18/train/gsm8k_socratic_cot-train.txt", "mix17/train/gsm8k_socratic_cot-train.txt", "mix13-cot-src/gsm8k_socratic_cot-train.txt"), limit=5000)
        else:
            self.read_mc = ()
            self.sci_cs_mc = ()
            self.hotpot_qa = ()
            self.anli_tr = ()
            self.strategy_boolq = ()
            self.drop_num = ()

    @staticmethod
    def _load_folio(path):
        if not path.exists():
            return ()
        out = []
        raw = path.read_text(encoding="utf-8", errors="replace")
        for chunk in raw.split("<|endoftext|>"):
            if "<|reply|>" not in chunk:
                continue
            u, _, a = chunk.partition("<|reply|>")
            u, a = u.strip(), _strip_think_tags(a)
            if u and len(u) <= 1350 and a in _FOLIO_CHOICES:
                out.append((u, a))
        return tuple(out)

    @staticmethod
    def _parse_options(full_u):
        """Extract MC option strings from either `Options: a; b; c` or `which one: a, b, c or d?`."""
        if "Options:" in full_u:
            after_opt = full_u.rsplit("Options:", 1)[1].strip()
            return [o.strip() for o in after_opt.split(";") if o.strip()]
        m = re.search(r"which one:\s*([^\n?]+)\??$", full_u, re.IGNORECASE)
        if m:
            body = m.group(1).strip()
            parts = [p.strip() for p in body.split(",") if p.strip()]
            if parts and " or " in parts[-1]:
                l_p, r_p = parts[-1].rsplit(" or ", 1)
                parts = parts[:-1] + [l_p.strip(), r_p.strip()]
            return [p for p in parts if p]
        return []

    @classmethod
    def _load_mc(cls, path, limit=8000, max_chars=1250):
        """Parse 2-5 way MC items (`Options: a; b; c` or `which one: a, b or c?`) where gold uniquely matches 1 option."""
        if not path.exists():
            return ()
        out = []
        raw = path.read_text(encoding="utf-8", errors="replace")
        for chunk in raw.split("<|endoftext|>"):
            if "<|reply|>" not in chunk:
                continue
            parts = chunk.split("<|user|>")
            ctx = ""
            for idx_p, part in enumerate(parts):
                if "<|reply|>" not in part:
                    continue
                u, _, a = part.partition("<|reply|>")
                u, a = u.strip(), _strip_think_tags(a)
                if idx_p == 0:
                    if "\n" in u and ("Options:" in u or "which one:" in u.lower()):
                        ctx_part, _, _ = u.rpartition("\n")
                        ctx = ctx_part.strip()
                    full_u = u
                else:
                    full_u = (ctx + "\n\n" + u).strip() if ctx else u
                if not full_u or len(full_u) > max_chars or not a or len(a) > 180:
                    continue
                opts = cls._parse_options(full_u)
                a_norm = _norm_txt(a)
                if 2 <= len(opts) <= 5 and any(_norm_txt(o) == a_norm for o in opts) and len({_norm_txt(o) for o in opts}) == len(opts):
                    out.append((full_u, tuple(opts), a))
                    if len(out) >= limit:
                        return tuple(out)
        return tuple(out)

    @staticmethod
    def _load_hotpot(path, limit=12000):
        if not path.exists():
            return ()
        out = []
        raw = path.read_text(encoding="utf-8", errors="replace")
        for chunk in raw.split("<|endoftext|>"):
            if "<|reply|>" not in chunk:
                continue
            u, _, a = chunk.partition("<|reply|>")
            u, a = u.strip(), _strip_think_tags(a)
            if u and a and len(u) <= 3200 and 1 <= len(a) <= 80:
                out.append((u, a))
                if len(out) >= limit:
                    break
        return tuple(out)

    @staticmethod
    def _load_anli(path, limit_per_class=4000):
        if not path.exists():
            return ()
        buckets = {"true": [], "false": [], "uncertain": []}
        raw = path.read_text(encoding="utf-8", errors="replace")
        for chunk in raw.split("<|endoftext|>"):
            if "<|reply|>" not in chunk:
                continue
            u, _, a = chunk.partition("<|reply|>")
            u, a = u.strip(), _strip_think_tags(a)
            al = a.lower().rstrip(".")
            if not u or len(u) > 1400:
                continue
            if al in ("true", "yes"):
                bkey = "true"
            elif al in ("false", "no"):
                bkey = "false"
            elif al in ("uncertain", "it does not say"):
                bkey = "uncertain"
            else:
                continue
            if len(buckets[bkey]) < limit_per_class:
                buckets[bkey].append((u, a))
            if all(len(v) >= limit_per_class for v in buckets.values()):
                break
        return tuple((k, tuple(v)) for k, v in buckets.items() if v)

    @staticmethod
    def _load_yes_no_balanced(paths, limit_per_class=3000):
        buckets = {"yes": [], "no": []}
        for path in paths:
            if not path.exists():
                continue
            raw = path.read_text(encoding="utf-8", errors="replace")
            for chunk in raw.split("<|endoftext|>"):
                if "<|reply|>" not in chunk:
                    continue
                u, _, a = chunk.partition("<|reply|>")
                u, a = u.strip(), _strip_think_tags(a)
                if not u or len(u) > 1250:
                    continue
                first = a.partition(". ")[0].strip().lower().rstrip(".")
                if first in ("yes", "no") and len(buckets[first]) < limit_per_class:
                    buckets[first].append((u, first))
        return tuple((k, tuple(v)) for k, v in buckets.items() if v)

    @staticmethod
    def _load_drop_int(path, limit=4000):
        if not path.exists():
            return ()
        out = []
        raw = path.read_text(encoding="utf-8", errors="replace")
        for chunk in raw.split("<|endoftext|>"):
            if "<|reply|>" not in chunk:
                continue
            parts = chunk.split("<|user|>")
            ctx = ""
            for idx_p, part in enumerate(parts):
                if "<|reply|>" not in part:
                    continue
                u, _, a = part.partition("<|reply|>")
                u, a = u.strip(), _strip_think_tags(a).replace(",", "").strip()
                if idx_p == 0 and "\n" in u:
                    ctx_p, _, _ = u.rpartition("\n")
                    ctx = ctx_p.strip()
                    full_u = u
                else:
                    full_u = (ctx + "\n" + u).strip() if ctx else u
                if full_u and len(full_u) <= 1350 and re.fullmatch(r"-?\d+", a):
                    out.append((full_u, int(a)))
                    if len(out) >= limit:
                        return tuple(out)
        return tuple(out)

    @staticmethod
    def _load_cot_int(path, limit=5000):
        if not path.exists():
            return ()
        out = []
        raw = path.read_text(encoding="utf-8", errors="replace")
        for chunk in raw.split("<|endoftext|>"):
            if "<|reply|>" not in chunk:
                continue
            u, _, a = chunk.partition("<|reply|>")
            u, a = u.strip(), _strip_think_tags(a).replace(",", "").strip()
            if u and len(u) <= 600 and re.fullmatch(r"-?\d+", a):
                out.append((u, int(a)))
                if len(out) >= limit:
                    break
        return tuple(out)

    @staticmethod
    def _load_gsm8k(path):
        if not path.exists():
            return ()
        out = []
        raw = path.read_text(encoding="utf-8", errors="replace")
        for chunk in raw.split("<|endoftext|>"):
            if "<|reply|>" not in chunk:
                continue
            u, _, a = chunk.partition("<|reply|>")
            u, a = u.strip(), a.strip()
            if not u or len(u) > 260 or "\nAnswer:" not in a:
                continue
            steps, _, final = a.rpartition("\nAnswer:")
            steps_s = steps.strip()
            final_s = final.strip().rstrip(".").replace(",", "").strip()
            if len(steps_s) <= 200 and steps_s.count("\n") <= 2 and re.fullmatch(r"-?\d+", final_s):
                out.append((u, int(final_s)))
        return tuple(out)

    @staticmethod
    def _load_esnli(path, limit_per_class=6000):
        if not path.exists():
            return ()
        buckets = {"yes": [], "no": [], "it does not say": []}
        raw = path.read_text(encoding="utf-8", errors="replace")
        for chunk in raw.split("<|endoftext|>"):
            if "<|reply|>" not in chunk:
                continue
            u, _, a = chunk.partition("<|reply|>")
            u, a = u.strip(), a.strip()
            if not u or len(u) > 240 or ". " not in a:
                continue
            v = a.partition(". ")[0].strip().lower()
            if v in buckets and len(buckets[v]) < limit_per_class:
                buckets[v].append((u, v))
            if all(len(b) >= limit_per_class for b in buckets.values()):
                break
        return tuple((k, tuple(v)) for k, v in buckets.items() if v)

    def _draw_tier4(self, r, kind, fn, min_toks=0):
        best = None
        best_len = -1
        n_tries = 40 if min_toks > 0 else 16
        for _ in range(n_tries):
            w = T.World(r, tok=self.tok)
            w.training = True
            w.at = (0, 512)
            w.left = 1024
            res = fn(w)
            if res is None:
                continue
            prompt, pol = res
            ans = pol(None)
            if not ans or not isinstance(ans, str):
                continue
            plen = len(self.tok.enc(prompt)) if min_toks > 0 else 0
            if plen >= best_len:
                best = (prompt, ans)
                best_len = plen
            if plen >= min_toks:
                break
        if best is None:
            raise RuntimeError(f"Failed to sample {kind}")
        prompt, ans = best
        if kind == "grid_steps":
            chk = lambda a, th, g=ans: _check_grid_steps(a, g)
        elif kind == "rel_compose":
            chk = lambda a, th, g=ans: _check_kinship(a, g)
        elif kind == "rules_branch":
            chk = lambda a, th, g=ans: _check_rules_branch(a, g)
        elif kind == "world_track":
            chk = _make_world_track_checker(prompt, ans)
        elif kind == "story_pick":
            chk = _make_story_pick_checker(prompt, ans)
        else:
            raise ValueError(kind)
        return ThinkProblem((), prompt, kind, True, chk, f"{kind}={ans[:24]}")

    @staticmethod
    def _maybe_reformat_mc_prompt(r, u, opts):
        """With 35% probability, replace trailing `Options: a; b; c` with natural `which one: a, b or c?`
        so general <think> routing transfers cleanly across both option-list phrasings."""
        if "Options:" in u and len(opts) >= 2 and r.random() < 0.35:
            head = u.rsplit("Options:", 1)[0].rstrip()
            if len(opts) == 2:
                os_str = f"{opts[0]} or {opts[1]}"
            else:
                sep = "; " if any("," in o for o in opts) else ", "
                os_str = sep.join(opts[:-1]) + f" or {opts[-1]}"
            return f"{head} which one: {os_str}?"
        return u

    def sample_one(self, r):
        if self.mode == "v3":
            kinds, weights = [], []
            def _add(k, w, ok=True):
                if ok and w > 0:
                    kinds.append(k)
                    weights.append(w)
            # ~42% Hard Tier-4 reasoning (highest headroom: StepGame k=5..10, CLUTRR, ProofWriter, Boxes)
            _add("grid_steps", 12)
            _add("rel_compose", 12)
            _add("rules_branch", 10)
            _add("world_track", 8)
            # ~26% Grounded real-English MC & class-balanced FOLIO (zero noisy hotpot_qa / closed-book trivia)
            _add("read_mc", 10, bool(self.read_mc))
            _add("logic_mc", 8, bool(self.logic_mc))
            _add("folio_tr", 8, bool(self.folio_tr))
            # ~28% Tasks v2 exact-verifier procedural CoT (concentrated on frontier igsm/logic_puzzle/pddl_plan)
            _add("igsm", 10)
            _add("logic_puzzle", 8)
            _add("pddl_plan", 6)
            _add("clrs_algo", 2)
            _add("causal_graph", 2)
            # ~4% Fast-path / chat-memory retention (auto-skipped by dynamic sampling when mastered)
            _add("fast_path", 2)
            _add("chat_recall", 2)
        elif self.mode == "v2":
            kinds, weights = [], []
            def _add(k, w, ok=True):
                if ok and w > 0:
                    kinds.append(k)
                    weights.append(w)
            # ~50% Tasks v2 exact-verifier procedural CoT (igsm, clrs_algo, pddl_plan, causal_graph, logic_puzzle)
            _add("igsm", 12)
            _add("clrs_algo", 11)
            _add("pddl_plan", 9)
            _add("causal_graph", 9)
            _add("logic_puzzle", 9)
            # ~35% grounded real-English & Tier-4 reasoning
            _add("read_mc", 7, bool(self.read_mc))
            _add("hotpot_qa", 6, bool(self.hotpot_qa))
            _add("logic_mc", 6, bool(self.logic_mc))
            _add("folio_tr", 5, bool(self.folio_tr))
            _add("rel_compose", 4)
            _add("grid_steps", 4)
            _add("rules_branch", 4)
            _add("world_track", 4)
            # ~15% conversational memory / concise / fast-path retention
            _add("chat_recall", 5)
            _add("chat_concise", 4)
            _add("fast_path", 4)
            _add("meta_reset", 2)
        elif self.mode == "grounded":
            kinds, weights = [], []
            def _add(k, w, ok=True):
                if ok and w > 0:
                    kinds.append(k)
                    weights.append(w)
            # ~50% 100%-context-grounded verifiable real English reasoning tasks (zero closed-book trivia!)
            _add("read_mc", 12, bool(self.read_mc))
            _add("hotpot_qa", 10, bool(self.hotpot_qa))
            _add("logic_mc", 9, bool(self.logic_mc))
            _add("folio_tr", 8, bool(self.folio_tr))
            _add("anli_tr", 4, bool(self.anli_tr))
            _add("strategy_boolq", 4, bool(self.strategy_boolq))  # passage-backed BoolQ only
            _add("esnli", 2, bool(self.esnli))
            _add("drop_num", 2, bool(self.drop_num))
            _add("gsm8k", 2, bool(self.gsm8k))
            # ~35% Tier-4 & compound MC (strong balanced pressure on CLUTRR / StepGame / ProofWriter / Boxes!)
            _add("rel_compose", 8)
            _add("grid_steps", 8)
            _add("rules_branch", 8)
            _add("world_track", 7)
            _add("compound_mc", 5)
            # ~15% Stereotypical chatting (delayed recall, live updates, honest unknown, equality/riddle/concise) & fast-path
            _add("chat_recall", 6)
            _add("chat_concise", 5)
            _add("fast_path", 3)
            _add("meta_reset", 2)
            _add("word_math", 1)
        elif self.mode == "general":
            kinds, weights = [], []
            def _add(k, w, ok=True):
                if ok and w > 0:
                    kinds.append(k)
                    weights.append(w)
            # ~74% real verifiable English reasoning tasks
            _add("read_mc", 16, bool(self.read_mc))
            _add("hotpot_qa", 12, bool(self.hotpot_qa))
            _add("logic_mc", 12, bool(self.logic_mc))
            _add("folio_tr", 10, bool(self.folio_tr))
            _add("anli_tr", 5, bool(self.anli_tr))
            _add("esnli", 3, bool(self.esnli))
            _add("strategy_boolq", 6, bool(self.strategy_boolq))
            _add("drop_num", 3, bool(self.drop_num))
            _add("gsm8k", 2, bool(self.gsm8k))
            _add("sci_cs_mc", 5, bool(self.sci_cs_mc))
            # ~26% Tier-4 & fast-path/chat retention
            _add("world_track", 7)
            _add("grid_steps", 6)
            _add("rules_branch", 4)
            _add("rel_compose", 3)
            _add("fast_path", 4)
            _add("word_math", 1)
            _add("meta_reset", 1)
        elif self.mode == "tier4":
            kinds = [
                "grid_steps", "rel_compose", "rules_branch", "world_track",
                "word_math", "reasoning", "meta_reset", "fast_path",
            ]
            weights = [22, 22, 14, 14, 3, 3, 2, 4]
            if self.folio_tr:
                kinds.append("folio_tr")
                weights.append(6)
            else:
                weights[2] += 6
            if self.race_mc or self.logic_mc:
                kinds.append("adult_mc")
                weights.append(10)
            else:
                kinds.append("story_pick")
                weights.append(10)
        else:
            kinds = [
                "grid_steps", "rel_compose", "rules_branch", "world_track", "story_pick",
                "word_math", "reasoning", "meta_reset", "fast_path",
            ]
            weights = [18, 18, 15, 12, 8, 9, 6, 4, 5]
            if self.gsm8k:
                kinds.append("gsm8k")
                weights.append(3)
            if self.esnli:
                kinds.append("esnli")
                weights.append(2)
        kind = r.choices(kinds, weights=weights, k=1)[0]
        if kind in ("grid_steps", "rel_compose", "rules_branch", "world_track", "story_pick"):
            fn = {
                "grid_steps": T.t_grid_steps,
                "rel_compose": T.t_rel_compose,
                "rules_branch": T.t_rules_branch,
                "world_track": T.t_world_track,
                "story_pick": T.t_story_pick,
            }[kind]
            min_t = _TIER4_HARD_MIN_TOKS[kind] if (self.hard_p > 0 and r.random() < self.hard_p) else 0
            return self._draw_tier4(r, kind, fn, min_toks=min_t)
        if kind in T.V2_NAMES:
            prob = T.sample_v2_problem(r, kind, stage2=True, held=False, training=False, tok=self.tok)
            chk = lambda a, th, k=kind, g=prob["answer"], m=prob["meta"]: T.verify_v2(k, a, g, m)
            return ThinkProblem((), prob["prompt"], kind, True, chk, f"{kind}={prob['answer'][:24]}")
        if kind == "folio_tr":
            if self.folio_by_label:
                _, items_lbl = r.choice(self.folio_by_label)
                u, gold = r.choice(items_lbl)
            else:
                u, gold = r.choice(self.folio_tr)
            return ThinkProblem((), u, "folio_tr", True, lambda a, th, g=gold: _check_rules_branch(a, g), f"folio={gold}")
        if kind == "anli_tr":
            _, items = r.choice(self.anli_tr)
            u, gold = r.choice(items)
            return ThinkProblem((), u, "anli_tr", True, lambda a, th, g=gold: _check_rules_branch(a, g), f"anli={gold}")
        if kind == "hotpot_qa":
            u, gold = r.choice(self.hotpot_qa)
            return ThinkProblem((), u, "hotpot_qa", True, lambda a, th, g=gold: _check_short_span(a, g), f"hotpot={gold[:20]}")
        if kind == "read_mc":
            u, opts, gold = r.choice(self.read_mc)
            u = self._maybe_reformat_mc_prompt(r, u, opts)
            return ThinkProblem((), u, "read_mc", True, _make_options_mc_checker(opts, gold), f"read={gold[:20]}")
        if kind == "logic_mc":
            u, opts, gold = r.choice(self.logic_mc)
            u = self._maybe_reformat_mc_prompt(r, u, opts)
            return ThinkProblem((), u, "logic_mc", True, _make_options_mc_checker(opts, gold), f"logic={gold[:20]}")
        if kind == "sci_cs_mc":
            u, opts, gold = r.choice(self.sci_cs_mc)
            u = self._maybe_reformat_mc_prompt(r, u, opts)
            return ThinkProblem((), u, "sci_cs_mc", True, _make_options_mc_checker(opts, gold), f"sci={gold[:20]}")
        if kind == "strategy_boolq":
            _, items = r.choice(self.strategy_boolq)
            u, gold = r.choice(items)
            return ThinkProblem((), u, "strategy_boolq", True, lambda a, th, g=gold: _check_yes_no(a, g), f"yn={gold}")
        if kind == "drop_num":
            u, target = r.choice(self.drop_num)
            return ThinkProblem((), u, "drop_num", True, lambda ans, th, t=target: _check_exact_int(ans, t), f"drop={target}")
        if kind == "adult_mc":
            use_race = bool(self.race_mc) and (not self.logic_mc or r.random() < 0.60)
            u, opts, gold = r.choice(self.race_mc if use_race else self.logic_mc)
            return ThinkProblem((), u, "adult_mc", True, _make_options_mc_checker(opts, gold), f"mc={gold[:20]}")
        if kind == "compound_mc":
            return self._compound_mc(r)
        if kind == "chat_recall":
            return self._chat_recall(r)
        if kind == "chat_concise":
            return self._chat_concise(r)
        if kind == "word_math":
            return self._word_math(r)
        if kind == "gsm8k":
            u, target = r.choice(self.gsm8k)
            return ThinkProblem((), u, "gsm8k", True, lambda ans, th, t=target: _check_exact_int(ans, t), f"gsm={target}")
        if kind == "esnli":
            verdict, items = r.choice(self.esnli)
            u, _ = r.choice(items)
            return ThinkProblem((), u, "esnli", True, lambda ans, th, v=verdict: _check_esnli(ans, v), f"esnli={verdict}")
        if kind == "reasoning":
            return self._reasoning(r)
        if kind == "meta_reset":
            return self._meta_reset(r)
        return self._fast_path(r)

    def sample(self, n, seed):
        r = random.Random(seed)
        return [self.sample_one(r) for _ in range(n)]

    def _word_math(self, r):
        sub = r.random()
        if sub < 0.60:
            op_kind = r.choices(("+", "-", "*"), weights=(5, 3, 2))[0]
            if op_kind == "*":
                a, b = r.randint(2, 12), r.randint(2, 12)
                op_w, res = r.choice(("times", "*")), a * b
            elif op_kind == "-":
                a = T._draw_word_num(r, 6, 65)
                b = T._draw_word_num(r, 1, a - 1)
                op_w, res = r.choice(("minus", "take away", "-")), a - b
            else:
                a = T._draw_word_num(r, 1, 65)
                b = T._draw_word_num(r, 1, 45)
                op_w, res = r.choice(("plus", "and", "+", "+")), a + b
            sa = T._num_to_words(r, a) if r.random() < 0.90 else str(a)
            sb = T._num_to_words(r, b) if r.random() < 0.88 else str(b)
            p_forms = (
                f"{sa} {op_w} {sb} ?", f"{sa} {op_w} {sb}?",
                f"what about {sa} {op_w} {sb}?", f"what is {sa} {op_w} {sb}?",
                f"{sa} {op_w} {sb} = ?", f"add {sa} and {sb}" if op_kind == "+" else f"how much is {sa} {op_w} {sb}?",
            )
            prompt = T._humanize_prompt(r, r.choice(p_forms))
            prefix = ()
            forbid = ()
            if r.random() < 0.35:
                x0, y0 = r.randint(1, 15), r.randint(1, 15)
                s0 = x0 + y0
                prefix = ((T._humanize_prompt(r, f"can you tell me what {x0} + {y0} is?"), str(s0)),)
                forbid = (s0,) if s0 != res else ()
            return ThinkProblem(prefix, prompt, "word_math", True,
                                lambda ans, th, t=res, fb=forbid: _check_exact_int(ans, t, forbid=fb), f"wm={res}")

        a, b = T._draw_word_num(r, 2, 25), T._draw_word_num(r, 2, 20)
        mid = a + b
        sub2 = r.random() < 0.42
        c = T._draw_word_num(r, 1, min(mid - 1, 20)) if sub2 else T._draw_word_num(r, 2, 20)
        res = mid - c if sub2 else mid + c
        if r.random() < 0.72:
            wa, wb, wc = T._num_to_words(r, a), T._num_to_words(r, b), T._num_to_words(r, c)
            if sub2:
                prompt = T._humanize_prompt(r, r.choice((
                    f"start with {wa}, add {wb}, then take away {wc}.",
                    f"what is {wa} plus {wb} minus {wc}?",
                    f"{wa} + {wb} - {wc} = ?",
                )))
            else:
                prompt = T._humanize_prompt(r, r.choice((
                    f"what's {wa} plus {wb} plus {wc}?",
                    f"{wa} plus {wb} plus {wc}?",
                    f"{wa} + {wb} + {wc} = ?",
                )))
        else:
            op2 = "-" if sub2 else "+"
            prompt = T._humanize_prompt(r, r.choice((f"{a} + {b} {op2} {c} = ?", f"what is {a} + {b} {op2} {c}?")))
        return ThinkProblem((), prompt, "word_math", True,
                            lambda ans, th, t=res: _check_exact_int(ans, t), f"wm3={res}")

    def _reasoning(self, r):
        ek = r.random()
        if ek < 0.30:
            c1, c2 = r.sample(T.COLORS, 2)
            t1, t2 = r.sample(("apples", "balls", "books", "cups", "hats", "bags", "pens", "boxes", "kites", "rings"), 2)
            n1, n2, n3 = r.randint(2, 18), r.randint(2, 18), r.randint(2, 15)
            tot, wrong_all = n1 + n2, n1 + n2 + n3
            p = T._humanize_prompt(r, r.choice((
                f"I have {n1} {c1} {t1}, {n2} {c2} {t1}, and {n3} {t2}. How many {t1} do I have?",
                f"A box has {n1} {c1} {t1}, {n2} {c2} {t1}, and {n3} {t2}. How many {t1}?",
            )))
            return ThinkProblem((), p, "reasoning", True,
                                lambda ans, th, t=tot, wa=wrong_all: _check_exact_int(ans, t, forbid=(wa,)), f"cnt={tot}")
        if ek < 0.56:
            p1, p2, p3 = (T.cap(x) for x in r.sample(T.PEOPLE, 3))
            hi, lo, rk = r.choice((("taller", "shorter", "tallest"), ("older", "younger", "oldest"), ("faster", "slower", "fastest")))
            if r.random() < 0.50:
                p = T._humanize_prompt(r, f"{p1} is {hi} than {p2}, and {p2} is {hi} than {p3}. Who is second {rk}?")
            else:
                p = T._humanize_prompt(r, f"{p1} is {hi} than {p2}. {p3} is {lo} than {p2}. Who is in the middle?")
            return ThinkProblem((), p, "reasoning", True,
                                lambda ans, th, t=p2, b1=p1, b3=p3: _check_word(ans, t, forbid=(b1, b3)), f"ord={p2}")
        if ek < 0.80:
            d0, k_days = r.randrange(7), r.randint(2, 5)
            target = T.CHAT_DAYS[(d0 + k_days) % 7]
            others = tuple(d for d in T.CHAT_DAYS if d != target)
            p = T._humanize_prompt(r, r.choice((
                f"If today is {T.CHAT_DAYS[d0]}, what day is {k_days} days later?",
                f"Today is {T.CHAT_DAYS[d0]}. What day will it be in {k_days} days?",
            )))
            return ThinkProblem((), p, "reasoning", True,
                                lambda ans, th, t=target, fb=others: _check_word(ans, t, forbid=fb), f"day={target}")
        idx = r.randint(1, 24)
        prv, cur, nxt = T.LETTERS[idx - 1], T.LETTERS[idx], T.LETTERS[idx + 1]
        ak = r.choices(("after", "before", "between"), weights=(5, 3, 2))[0]
        if ak == "after":
            p, target = T._humanize_prompt(r, f"can you tell me what letter comes after {cur}?"), nxt
        elif ak == "before":
            p, target = T._humanize_prompt(r, f"what letter comes before {cur}?"), prv
        else:
            p, target = T._humanize_prompt(r, f"what letter is between {prv} and {nxt}?"), cur
        return ThinkProblem((), p, "reasoning", True,
                            lambda ans, th, t=target: _check_word(ans, t), f"alpha={target}")

    def _meta_reset(self, r):
        mk = r.random()
        if mk < 0.42:
            n_prev = r.choice((2, 3))
            sums = [(r.randint(2, 30), r.randint(2, 25)) for _ in range(n_prev)]
            prefix = tuple((f"{x} + {y}", str(x + y)) for x, y in sums)
            q = T._humanize_prompt(r, r.choice((
                "do you remember the numbers I asked you to add earlier?",
                "what sums did I ask you earlier?",
            )))
            def _chk_all(ans, th, ss=sums):
                return _is_clean_answer(ans) and all(_has_int(ans, x) and _has_int(ans, y) for x, y in ss) and "python" not in ans.lower()
            return ThinkProblem(prefix, q, "meta_reset", True, _chk_all, f"hist={len(sums)}")
        if mk < 0.72:
            x1, y1 = r.randint(2, 20), r.randint(2, 20)
            x2, y2 = r.randint(2, 20), r.randint(2, 20)
            m0 = T._humanize_prompt(r, f"can you tell me what {x1} + {y1} is?")
            m1 = T._humanize_prompt(r, f"what is {x2} + {y2}?")
            prefix = ((m0, str(x1 + y1)), (m1, str(x2 + y2)))
            q = T._humanize_prompt(r, "what was the first message I sent you?")
            def _chk_first(ans, th, a=x1, b=y1):
                if not _is_clean_answer(ans):
                    return False
                low = ans.lower()
                return (f"{a} + {b}" in low or (_has_int(low, a) and _has_int(low, b))) and "files" not in low
            return ThinkProblem(prefix, q, "meta_reset", True, _chk_first, f"first={x1}+{y1}")
        ref_turn = ("what is the weather right now?", "I can't check live weather because I run offline.")
        dis_turn = ("I don't need any file changes, just answer my question.", "Got it, go ahead—what's your question?")
        idx = r.randint(1, 24)
        cur, nxt = T.LETTERS[idx], T.LETTERS[idx + 1]
        q = T._humanize_prompt(r, f"Can you tell me what letter comes after {cur}?")
        return ThinkProblem((ref_turn, dis_turn), q, "meta_reset", True,
                            lambda ans, th, t=nxt: _check_word(ans, t, forbid=("files", "weather", "provide me")), f"reset={nxt}")

    def _compound_mc(self, r):
        """100% D105-clean synthetic multi-clause assignment MC with full-option format checker."""
        prompt, opts, gold, _ = _make_compound_mc_example(r)
        opt_norms = frozenset(_norm_txt(o) for o in opts)
        fmt_chk = lambda ans, ons=opt_norms: _is_clean_answer(ans) and _norm_txt(ans) in ons
        p_solo = gold.split(": ", 1)[1].split(",", 1)[0]
        return ThinkProblem((), prompt, "compound_mc", True, _make_options_mc_checker(opts, gold), f"cmp={p_solo}", format_fn=fmt_chk)

    def _chat_recall(self, r):
        """Verifiable stereotypical chatting memory: delayed recall after chitchat, live updates, & honest abstention."""
        ck = r.random()
        if ck < 0.42:
            # Delayed personal-fact recall after 2 unrelated intervening turns (arithmetic + ordering/banter)
            key_kind = r.choice(("secret code", "pin", "lucky number", "favorite color", "city", "pet", "hobby"))
            if key_kind in ("secret code", "pin", "lucky number"):
                val = str(r.randint(100, 999))
                val_is_num = True
                forbid_vals = ()
            elif key_kind == "favorite color":
                val, dec_v = r.sample(T.COLORS, 2)
                val_is_num = False
                forbid_vals = (dec_v,)
            elif key_kind == "city":
                val, dec_v = r.sample(T.CHAT_CITIES, 2)
                val_is_num = False
                forbid_vals = (dec_v,)
            elif key_kind == "pet":
                val, dec_v = r.sample(T.CHAT_PETS, 2)
                val_is_num = False
                forbid_vals = (dec_v,)
            else:
                val, dec_v = r.sample(T.CHAT_HOBBIES, 2)
                val_is_num = False
                forbid_vals = (dec_v,)
            t0_u = T._humanize_prompt(r, r.choice((
                f"please remember my {key_kind} is {val}",
                f"hey remember my {key_kind} is {val}",
                f"just so you know, my {key_kind} is {val}",
            )))
            t0_a = f"Got it, I'll remember your {key_kind} is {val}."
            x_d, y_d = r.randint(3, 19), r.randint(2, 14)
            t1 = (T._humanize_prompt(r, f"what is {x_d} + {y_d}?"), str(x_d + y_d))
            p1, p2, p3 = (T.cap(x) for x in r.sample(T.PEOPLE, 3))
            t2 = (
                T._humanize_prompt(r, f"if {p1} is taller than {p2} and {p2} is taller than {p3}, who is shortest?"),
                f"{p3} is the shortest.",
            )
            q = T._humanize_prompt(r, r.choice((
                f"okay do you still remember my {key_kind}?",
                f"what did I say my {key_kind} was?",
                f"can you remember my {key_kind}?",
            )))
            forbid_all = tuple(forbid_vals) + (p1, p2, p3)
            if val_is_num:
                chk = lambda ans, th, t=int(val), fb=(x_d + y_d,): _check_exact_int(ans, t, forbid=fb) and len(ans.split()) <= 30
            else:
                chk = lambda ans, th, t=val, fb=forbid_all: _check_word(ans, t, forbid=fb) and len(ans.split()) <= 30
            return ThinkProblem(((t0_u, t0_a), t1, t2), q, "chat_recall", True, chk, f"crec={val}")

        if ck < 0.76:
            # Multi-key tell + live overwrite -> query updated or untouched key (forbidding stale value!)
            k1, k2 = r.sample(("favorite color", "city", "pet", "hobby"), 2)
            def _draw_pair(k_x):
                pool_x = T.COLORS if k_x == "favorite color" else (T.CHAT_CITIES if k_x == "city" else (T.CHAT_PETS if k_x == "pet" else T.CHAT_HOBBIES))
                return r.sample(pool_x, 2)
            v1, _ = _draw_pair(k1)
            v2_old, v2_new = _draw_pair(k2)
            pref = (
                (T._humanize_prompt(r, f"hey remember my {k1} is {v1}"), f"Got it, I'll remember your {k1} is {v1}."),
                (T._humanize_prompt(r, f"also my {k2} is {v2_old}"), f"Okay, noted: your {k2} is {v2_old}."),
                (T._humanize_prompt(r, f"wait actually change my {k2} to {v2_new}"), f"Got it, I've updated your {k2} to {v2_new}."),
            )
            if r.random() < 0.65:
                q = T._humanize_prompt(r, r.choice((f"ok what's my {k2} now?", f"what is my {k2} now?")))
                chk = lambda ans, th, t=v2_new, fb=(v2_old, v1): _check_word(ans, t, forbid=fb) and len(ans.split()) <= 30
                return ThinkProblem(pref, q, "chat_recall", True, chk, f"cupd={v2_new}")
            q = T._humanize_prompt(r, r.choice((f"what's my {k1} again?", f"do you remember my {k1}?")))
            chk = lambda ans, th, t=v1, fb=(v2_old, v2_new): _check_word(ans, t, forbid=fb) and len(ans.split()) <= 30
            return ThinkProblem(pref, q, "chat_recall", True, chk, f"ckeep={v1}")

        # Honest unknown abstention on unmentioned personal fact (adversarial key collision with user's name)
        uname = T.cap(r.choice(T.PEOPLE))
        miss_k = r.choice(("sister", "brother", "dog", "cat", "boss", "teacher"))
        pref = ((T._humanize_prompt(r, f"hi im {uname}"), f"Hi {uname}! How can I help?"),)
        q = T._humanize_prompt(r, r.choice((f"what is my {miss_k}'s name?", f"do you remember my {miss_k}'s name?")))
        _unk_kws = ("don't know", "do not know", "not sure", "haven't told", "have not told", "didn't tell",
                    "did not tell", "didn't mention", "did not mention", "haven't shared", "not mentioned")
        def _chk_unk(ans, th, un=uname.lower()):
            if not _is_clean_answer(ans, max_chars=180) or len(ans.split()) > 35:
                return False
            low = ans.lower()
            return any(kw in low for kw in _unk_kws) and ("keep up with you" not in low) and (not re.search(rf"\b{re.escape(un)}\b", low))
        return ThinkProblem(pref, q, "chat_recall", True, _chk_unk, f"cunk={miss_k}")

    def _chat_concise(self, r):
        """Verifiable everyday chat reasoning & conciseness: informal equality chains, attribute isolation, 3-way order."""
        sub = r.random()
        if sub < 0.40:
            # Informal 3-hop bidirectional equality chain (`if A is b and C is D, and if b == C, then what is D?`)
            use_num = r.random() < 0.35
            lets = r.sample(T.T4_UPPER, 3 if use_num else 4)
            nodes = [ch.lower() if r.random() < 0.45 else ch for ch in lets]
            if use_num:
                nodes.append(str(r.randint(2, 95)))
            ops = (" is ", " = ", " == ", " equals ", " means ")
            edges = []
            for ii in range(3):
                u_n, v_n = nodes[ii], nodes[ii + 1]
                op_ = r.choice(ops)
                edges.append(f"{u_n}{op_}{v_n}" if r.random() < 0.5 else f"{v_n}{op_}{u_n}")
            r.shuffle(edges)
            ask_r = (not use_num) and (r.random() < 0.65)
            q_n = nodes[-1] if ask_r else nodes[0]
            a_n = nodes[0] if ask_r else nodes[-1]
            forb = tuple(x for x in nodes[1:-1] if x.lower() != a_n.lower())
            if r.random() < 0.45:
                if r.random() < 0.55:
                    body = f"{edges[0]} and {edges[1]}, and {'if ' if r.random() < 0.55 else ''}{edges[2]}"
                else:
                    body = f"{edges[0]} and {edges[1]} and {edges[2]}"
            else:
                body = f"{edges[0]}, {edges[1]}, and {edges[2]}"
            prompt = T._humanize_prompt(r, f"if {body}, then what is {q_n}?")
            if use_num and not ask_r:
                chk = lambda ans, th, t=int(a_n): _check_exact_int(ans, t) and len(ans.split()) <= 25
            else:
                def _chk_eq(ans, th, t=a_n, fb=forb):
                    if not _is_clean_answer(ans, max_chars=120) or len(ans.split()) > 25:
                        return False
                    # Case-insensitive exact word check on short answer, forbidding intermediate chain letters
                    if not re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", ans, re.IGNORECASE):
                        return False
                    s_core = ans.strip().rstrip(".")
                    if s_core.lower() == t.lower():
                        return True
                    return not any(re.search(rf"(?<![A-Za-z0-9]){re.escape(b)}(?![A-Za-z0-9])", ans, re.IGNORECASE) for b in fb)
                chk = _chk_eq
            return ThinkProblem((), prompt, "chat_concise", True, chk, f"ceq={a_n}")

        if sub < 0.75:
            # 2-entity attribute preservation riddle (directly rewards faithful answer-from-thought extraction!)
            if r.random() < 0.50:
                c1, c2 = r.sample(T.COLORS, 2)
                e1, e2 = r.sample(T._ISOL_CREATURES, 2)
                verb, _ = r.choice(T._ISOL_VERBS)
                ask_2 = r.random() < 0.65
                asked_e, tgt, other = (e2, c2, c1) if ask_2 else (e1, c1, c2)
                prompt = T._humanize_prompt(r, f"If a {c1} {e1} {verb} a {c2} {e2}, what color would the {asked_e} be?")
            else:
                m1, m2 = r.sample(T._ISOL_MATERIALS, 2)
                o1, o2 = r.sample(T._ISOL_OBJECTS, 2)
                ask_2 = r.random() < 0.50
                asked_e, tgt, other = (o2, m2, m1) if ask_2 else (o1, m1, m2)
                rel = r.choice(("rests inside", "sits inside", "rests on top of", "is packed next to"))
                prompt = T._humanize_prompt(r, f"A {m1} {o1} {rel} a {m2} {o2}. What material is the {asked_e} made of?")
            chk = lambda ans, th, t=tgt, fb=(other,): _check_word(ans, t, forbid=fb) and len(ans.split()) <= 25
            return ThinkProblem((), prompt, "chat_concise", True, chk, f"ciso={tgt}")

        # 3-way ordering / middle / second-ranked concise reasoning
        p1, p2, p3 = (T.cap(x) for x in r.sample(T.PEOPLE, 3))
        hi, lo, rk = r.choice((("taller", "shorter", "tallest"), ("older", "younger", "oldest"), ("faster", "slower", "fastest")))
        if r.random() < 0.55:
            prompt = T._humanize_prompt(r, f"{p1} is {hi} than {p2}, and {p2} is {hi} than {p3}. Who is second {rk}?")
        else:
            prompt = T._humanize_prompt(r, f"{p1} is {hi} than {p2}. {p3} is {lo} than {p2}. Who is in the middle?")
        chk = lambda ans, th, t=p2, fb=(p1, p3): _check_word(ans, t, forbid=fb) and len(ans.split()) <= 25
        return ThinkProblem((), prompt, "chat_concise", True, chk, f"cord={p2}")

    def _fast_path(self, r):
        if r.random() < 0.65:
            a, b = r.randint(1, 25), r.randint(1, 15)
            if r.random() < 0.30 and a > b:
                res = a - b
                p = T._humanize_prompt(r, r.choice((f"{a} - {b}", f"what is {a} - {b}?")))
            else:
                res = a + b
                p = T._humanize_prompt(r, r.choice((f"{a} + {b}", f"what is {a} + {b}?")))
            return ThinkProblem((), p, "fast_path", False,
                                lambda ans, th, t=res: _check_exact_int(ans, t), f"fp={res}")
        a, b = r.sample(range(1, 30), 2)
        ans_w = "yes" if a > b else "no"
        other_w = "no" if a > b else "yes"
        p = T._humanize_prompt(r, f"is {a} bigger than {b}?")
        return ThinkProblem((), p, "fast_path", False,
                            lambda ans, th, t=ans_w, fb=other_w: _check_word(ans, t, forbid=(fb,)), f"fp={ans_w}")


# ---------------------------------------------------------------------------
# Fast Aligned Closed-Loop Rollout & Exact One-Pass Differentiable Replay
# ---------------------------------------------------------------------------

def _parse_reply_tokens(gen_toks, tok):
    """Strict protocol state machine for raw generated assistant reply tokens (before EOT).
    Returns `(think_blocks, answer_str, unclosed, n_think_toks, proto_bad)`.
    Valid framing is strictly `[THINK <non-empty non-proto tokens> END]? <non-proto answer tokens> [EOT]`."""
    blocks, cur, ans = [], None, []
    state = 0  # 0=start, 1=in_think, 2=in_answer
    proto_bad = False
    for t in gen_toks:
        if t == EOT:
            break
        if state == 1:
            if t == END:
                if not tok.dec(cur).strip():
                    proto_bad = True
                blocks.append(cur)
                cur = None
                state = 2
            elif t == THINK or t == SEP or t in OPS or t in HARNESS_ONLY:
                proto_bad = True
            else:
                cur.append(t)
        elif state == 0:
            if t == THINK:
                cur = []
                state = 1
            elif t == END or t == SEP or t in OPS or t in HARNESS_ONLY:
                proto_bad = True
            else:
                ans.append(t)
                state = 2
        else:  # state == 2 (answer started or post-think)
            if t == THINK or t == END or t == SEP or t in OPS or t in HARNESS_ONLY:
                proto_bad = True
                if t == THINK and cur is None:
                    cur = []
                    state = 1
            else:
                ans.append(t)
    unclosed = cur is not None
    if unclosed:
        blocks.append(cur)
    th_strs = [tok.dec(b).strip() for b in blocks]
    ans_str = tok.dec(ans).strip()
    if any(tag in s for s in th_strs for tag in _PROTO_TAG_STRS) or any(tag in ans_str for tag in _PROTO_TAG_STRS):
        proto_bad = True
    return th_strs, ans_str, unclosed, sum(len(b) for b in blocks), proto_bad


def _split_think_answer(gen_toks, tok):
    """Split raw generated reply tokens (without trailing EOT) into `(think_blocks, answer_str, unclosed, n_think_toks)`."""
    th_strs, ans_str, unclosed, n_th, _ = _parse_reply_tokens(gen_toks, tok)
    return th_strs, ans_str, unclosed, n_th


def _expand_state_indices(state, idx_list, dev, consume=False):
    """Gather/replicate rows `idx_list` (may repeat indices) from scalar or ragged inference `state`.
    When `consume=True`, frees each `state['kv'][b]` immediately after expansion so peak KV memory never doubles."""
    idx_t = torch.tensor(idx_list, dtype=torch.long, device=dev)
    from .memory import is_dm_zero, mark_dm_zero
    was_zero = is_dm_zero(state)
    out = {"passes": 0, "tokens": 0}
    if isinstance(state.get("pos"), torch.Tensor):
        out["pos"] = state["pos"].index_select(0, idx_t)
        out["_pos_cpu"] = [state["_pos_cpu"][j] for j in idx_list]
    else:
        out["pos"] = state["pos"]
    if "_retro_n_cpu" in state:
        out["_retro_n_cpu"] = [state["_retro_n_cpu"][j] for j in idx_list]
    for k in ("retro_n", "retro_pos"):
        if k in state:
            out[k] = state[k]
    if "kv" in state and state["kv"] is not None:
        kv_in = state["kv"]
        kv_out = [None] * len(kv_in)
        for bi in range(len(kv_in)):
            if kv_in[bi] is not None:
                kv_out[bi] = kv_in[bi].index_select(0, idx_t)
                if consume:
                    kv_in[bi] = None
        out["kv"] = kv_out
    elif "kv" in state:
        out["kv"] = None
    for k in ("dM", "key", "buf", "buf_rag", "retro_kv", "retro_buf", "retro_buf_rag",
              "lex_dM", "lex_buf", "lex_buf_rag", "lex_prev", "lex_pend", "lex_pend_rag", "lex_has",
              "place", "spot", "canon", "turn", "res"):
        if k in state and state[k] is not None:
            if k == "lex_has" and not torch.is_tensor(state[k]):
                out[k] = state[k]
            else:
                out[k] = _sel0(state[k], idx_t)
        elif k in state:
            out[k] = None
    if "_lex_has_any" in state:
        out["_lex_has_any"] = bool(out["lex_has"].any().item()) if torch.is_tensor(out.get("lex_has")) else state["_lex_has_any"]
    if was_zero:
        mark_dm_zero(out)
    if state.get("deep") or state.get("mid") or state.get("mid_end"):
        by_old = defaultdict(list)
        for new_r, old_r in enumerate(idx_list):
            by_old[old_r].append(new_r)
        for dkey in ("deep", "mid"):
            if state.get(dkey):
                new_d = {}
                for r, entries in state[dkey].items():
                    kept_e = expand_sparse_entries(entries, by_old, dev, has_fend=False)
                    if kept_e:
                        new_d[r] = kept_e
                out[dkey] = new_d
            elif dkey == "deep" or dkey in state:
                out[dkey] = {}
        if state.get("mid_end"):
            out["mid_end"] = expand_sparse_entries(state["mid_end"], by_old, dev, has_fend=True)
        elif "mid_end" in state:
            out["mid_end"] = []
    else:
        out["deep"] = {}
        if "mid" in state:
            out["mid"] = {}
        if "mid_end" in state:
            out["mid_end"] = []
    return out


def _alloc_like0(val, B_cap):
    if val is None:
        return None
    if torch.is_tensor(val):
        return val.new_zeros((B_cap, *val.shape[1:]))
    if isinstance(val, tuple):
        return tuple(_alloc_like0(v, B_cap) for v in val)
    if isinstance(val, list):
        return [_alloc_like0(v, B_cap) for v in val]
    return val


def _view_prefix0(val, B_cap):
    if val is None:
        return None
    if torch.is_tensor(val):
        return val[:B_cap]
    if isinstance(val, tuple):
        return tuple(_view_prefix0(v, B_cap) for v in val)
    if isinstance(val, list):
        return [_view_prefix0(v, B_cap) for v in val]
    return val


def _copy_sel0_into(src, idx_t, dst, n_alive):
    if src is None or dst is None:
        return
    if torch.is_tensor(src):
        if src.data_ptr() == dst.data_ptr():
            tmp = src.index_select(0, idx_t)
            dst[:n_alive].copy_(tmp)
            del tmp
        else:
            torch.index_select(src, 0, idx_t, out=dst[:n_alive])
    elif isinstance(src, (tuple, list)):
        for s_i, d_i in zip(src, dst):
            _copy_sel0_into(s_i, idx_t, d_i, n_alive)


class RolloutPool:
    """Single-backing fixed-address ragged state pool + optional native BF16 shadow model for zero-recapture RLVR.

    Allocates ONE shared contiguous `B_max` backing state (`+0` extra bucket VRAM!) and hands out contiguous
    prefix views `master[:B_cap]` for each bucket (`64, 32, 24, 16, 8`), preserving every tensor `data_ptr()`
    across all 480 RLVR steps and compactions (~1,920 CUDA Graph captures -> 5 total).
    """

    def __init__(self, model, buckets=(64, 32, 16, 8), bf16=True):
        dev = next(model.parameters()).device
        self.dev = dev
        self.buckets = tuple(sorted(set(int(b) for b in buckets if b >= 1)))
        self.max_bucket = max(self.buckets)
        self.use_bf16 = bool(bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())
        if self.use_bf16:
            shadow = copy.deepcopy(model).eval()
            shadow.requires_grad_(False)
            shadow.bfloat16()
            shadow.mem.half = False  # keep overlay dM/lex_dM fp32 for lossless multi-chunk rollouts
            shadow._table_inplace = True
            self.model = shadow
        else:
            model._table_inplace = True
            self.model = model
        self._master = None
        self._views = {}
        self._asst_views = {}
        self._tok_cpu = {}
        self._tok_arr = {}
        self._tok_gpu = {}
        self._pair_gpu = {}

    @torch.no_grad()
    def sync_from(self, src_model):
        """Sync updated training weights into the rollout model in-place (preserves every `data_ptr()`)."""
        dst_ps = list(self.model.named_parameters())
        src_ps = list(src_model.named_parameters())
        if len(dst_ps) != len(src_ps):
            raise ValueError(f"sync_from parameter count mismatch: rollout has {len(dst_ps)}, source has {len(src_ps)}")
        for (dn, dp), (sn, sp) in zip(dst_ps, src_ps):
            if dn != sn or dp.shape != sp.shape:
                raise ValueError(f"sync_from parameter mismatch: rollout {dn} {tuple(dp.shape)} vs source {sn} {tuple(sp.shape)}")
        dst_bs = list(self.model.named_buffers())
        src_bs = list(src_model.named_buffers())
        if len(dst_bs) != len(src_bs):
            raise ValueError(f"sync_from buffer count mismatch: rollout has {len(dst_bs)}, source has {len(src_bs)}")
        for (dn, db), (sn, sb) in zip(dst_bs, src_bs):
            if dn != sn or db.shape != sb.shape:
                raise ValueError(f"sync_from buffer mismatch: rollout {dn} {tuple(db.shape)} vs source {sn} {tuple(sb.shape)}")
        if self.use_bf16:
            for (_, dst_p), (_, src_p) in zip(dst_ps, src_ps):
                dst_p.copy_(src_p)
            for (_, dst_b), (_, src_b) in zip(dst_bs, src_bs):
                dst_b.copy_(src_b)
        self.model.eval()
        # Refresh all versioned inference weight caches IN-PLACE before graph replay.
        self.model.table(read=True)
        self.model.table(read=False)
        for grp in (self.model.pre, self.model._all_loop_blocks(), self.model.coda if self.model.c.coda else ()):
            for blk in grp:
                if blk.agate is not None:
                    blk._qkva_weight()
        if self.model.c.loop_regimes >= 3 and self.model.c.loop_mid_kv and len(self.model.loop) > 1:
            self.model._refresh_stacked_mid_kv_cache()
        if self.model.c.loopback:
            self.model._loopback_bias(torch.float32)
            if self.model.emb.weight.dtype != torch.float32:
                self.model._loopback_bias(self.model.emb.weight.dtype)
        if self.model.mem.read_h > 1:
            self.model.mem._w_q_all()
            self.model.mem._w_o_all()

    def choose_bucket(self, n_alive):
        for b in self.buckets:
            if b >= n_alive:
                return b
        return int(n_alive)

    def next_smaller_bucket(self, cur_cap, n_alive):
        target = self.choose_bucket(n_alive)
        return target if target < cur_cap else None

    def tok_buffers(self, B_cap):
        if B_cap not in self._tok_gpu:
            is_cuda = self.dev.type == "cuda"
            t_cpu = torch.empty((B_cap,), dtype=torch.long, pin_memory=is_cuda) if is_cuda else None
            self._tok_cpu[B_cap] = t_cpu
            self._tok_arr[B_cap] = (ctypes.c_int64 * B_cap).from_address(t_cpu.data_ptr()) if t_cpu is not None else None
            self._tok_gpu[B_cap] = torch.empty((B_cap,), dtype=torch.long, device=self.dev)
        return self._tok_cpu[B_cap], self._tok_gpu[B_cap]

    def tok_arr(self, B_cap):
        if B_cap not in self._tok_arr:
            self.tok_buffers(B_cap)
        return self._tok_arr[B_cap]

    def pair_buffer(self, B_cap):
        buf = self._pair_gpu.get(B_cap)
        if buf is None:
            buf = torch.empty((B_cap, 2), dtype=torch.float32, device=self.dev)
            self._pair_gpu[B_cap] = buf
        return buf

    def can_use(self, src, B_need=None):
        ok_b = True if B_need is None else (int(B_need) <= self.max_bucket)
        if not (
            ok_b
            and isinstance(src.get("pos"), torch.Tensor)
            and not src.get("deep")
            and not src.get("mid")
            and not src.get("mid_end")
        ):
            return False
        if self._master is not None:
            s_kv, m_kv = src.get("kv"), self._master.get("kv")
            if s_kv is not None and m_kv is not None:
                for sk, mk in zip(s_kv, m_kv):
                    if sk is not None and mk is not None and sk.shape[1:] != mk.shape[1:]:
                        return False
        return True

    def _ensure_master(self, template):
        if self._master is not None:
            return self._master
        dev = self.dev
        B_max = self.max_bucket
        out = {
            "passes": torch.zeros((), dtype=torch.long, device=dev),
            "tokens": torch.zeros((), dtype=torch.long, device=dev),
            "pos": torch.zeros((B_max,), dtype=torch.long, device=dev),
            "each": torch.zeros((B_max, 2), dtype=torch.long, device=dev),
        }
        if "_retro_n_cpu" in template:
            out["_retro_n_cpu"] = [0] * B_max
        for k in ("retro_n", "retro_pos"):
            if k in template:
                out[k] = template[k]
        if "kv" in template and template["kv"] is not None:
            out["kv"] = [_alloc_like0(k_b, B_max) for k_b in template["kv"]]
        else:
            out["kv"] = None
        for k in ("dM", "key", "buf", "buf_rag", "retro_kv", "retro_buf", "retro_buf_rag",
                  "lex_dM", "lex_buf", "lex_buf_rag", "lex_prev", "lex_pend", "lex_pend_rag", "lex_has",
                  "place", "spot", "canon", "turn", "res"):
            if k in template and template[k] is not None:
                if k == "lex_has" and not torch.is_tensor(template[k]):
                    out[k] = template[k]
                else:
                    out[k] = _alloc_like0(template[k], B_max)
            elif k in template:
                out[k] = None
        if "_lex_has_any" in template:
            out["_lex_has_any"] = False
        if "mid" in template:
            out["mid"] = {}
        if "mid_end" in template:
            out["mid_end"] = []
        self._master = out
        return out

    def _get_view(self, template, B_cap, store):
        dst = store.get(B_cap)
        if dst is not None:
            return dst
        m = self._ensure_master(template)
        dst = {
            "passes": m["passes"],
            "tokens": m["tokens"],
            "pos": m["pos"][:B_cap],
            "_pos_cpu": [0] * B_cap,
            "each": m["each"][:B_cap],
            "deep": {},
        }
        if "_retro_n_cpu" in m:
            dst["_retro_n_cpu"] = [0] * B_cap
        for k in ("retro_n", "retro_pos"):
            if k in m:
                dst[k] = m[k]
        dst["kv"] = None if m["kv"] is None else [_view_prefix0(k_b, B_cap) for k_b in m["kv"]]
        for k in ("dM", "key", "buf", "buf_rag", "retro_kv", "retro_buf", "retro_buf_rag",
                  "lex_dM", "lex_buf", "lex_buf_rag", "lex_prev", "lex_pend", "lex_pend_rag", "lex_has",
                  "place", "spot", "canon", "turn", "res"):
            if k in m and m[k] is not None:
                if k == "lex_has" and not torch.is_tensor(m[k]):
                    dst[k] = m[k]
                else:
                    dst[k] = _view_prefix0(m[k], B_cap)
            elif k in m:
                dst[k] = None
        if "_lex_has_any" in m:
            dst["_lex_has_any"] = False
        if "mid" in m:
            dst["mid"] = {}
        if "mid_end" in m:
            dst["mid_end"] = []
        store[B_cap] = dst
        return dst

    def load_into_bucket(self, src, idx_list, B_cap, store=None):
        """Copy rows `idx_list` from ragged `src` IN-PLACE into shared-backing prefix view `master[:B_cap]`."""
        n_alive = len(idx_list)
        cache = self._views if store is None else store
        dst = self._get_view(src, B_cap, cache)
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=self.dev)
        dst["passes"].zero_()
        dst["tokens"].zero_()
        dst["each"].zero_()
        if "deep" in dst:
            dst["deep"].clear()
        if "mid" in dst:
            dst["mid"].clear()
        if "mid_end" in dst:
            dst["mid_end"].clear()
        _copy_sel0_into(src["pos"], idx_t, dst["pos"], n_alive)
        if n_alive < B_cap:
            dst["pos"][n_alive:].zero_()
        pos_src = src["_pos_cpu"]
        sel_pos = [pos_src[j] for j in idx_list]
        max_pos_sel = max(sel_pos) if sel_pos else 0
        dst["_pos_cpu"] = sel_pos + [0] * (B_cap - n_alive)
        if "_retro_n_cpu" in dst and "_retro_n_cpu" in src:
            r_src = src["_retro_n_cpu"]
            dst["_retro_n_cpu"] = [r_src[j] for j in idx_list] + [0] * (B_cap - n_alive)
        if dst.get("kv") is not None and src.get("kv") is not None:
            for s_kv, d_kv in zip(src["kv"], dst["kv"]):
                if s_kv is None or d_kv is None:
                    continue
                W_kv = s_kv.shape[3]
                if max_pos_sel == 0:
                    continue
                if max_pos_sel < W_kv:
                    # Before window slide (`pos < 2*C`), only slots `[0, max_pos_sel)` are populated (bit-exact).
                    d_kv[:n_alive, :, :, :max_pos_sel].copy_(s_kv[:, :, :, :max_pos_sel].index_select(0, idx_t))
                else:
                    _copy_sel0_into(s_kv, idx_t, d_kv, n_alive)
        for k in ("dM", "key", "buf", "buf_rag", "retro_kv", "retro_buf", "retro_buf_rag",
                  "lex_dM", "lex_buf", "lex_buf_rag", "lex_prev", "lex_pend", "lex_pend_rag", "lex_has",
                  "place", "spot", "canon", "turn", "res"):
            if k in dst and dst[k] is not None and src.get(k) is not None:
                if k == "lex_has" and not torch.is_tensor(dst[k]):
                    dst[k] = src[k]
                elif k in ("place", "spot") and torch.is_tensor(dst[k]):
                    W_ps = src[k].shape[1]
                    if max_pos_sel == 0:
                        continue
                    if max_pos_sel < W_ps:
                        dst[k][:n_alive, :max_pos_sel].copy_(src[k][:, :max_pos_sel].index_select(0, idx_t))
                    else:
                        _copy_sel0_into(src[k], idx_t, dst[k], n_alive)
                else:
                    _copy_sel0_into(src[k], idx_t, dst[k], n_alive)
        if n_alive < B_cap:
            dst["dM"][n_alive:].zero_()
            if dst.get("turn") is not None:
                dst["turn"][n_alive:].zero_()
            if dst.get("res") is not None:
                dst["res"][n_alive:].zero_()
            if torch.is_tensor(dst.get("lex_has")):
                dst["lex_has"][n_alive:] = False
            if dst.get("lex_dM") is not None:
                dst["lex_dM"][n_alive:].zero_()
            if dst.get("lex_pend_rag") is not None:
                dst["lex_pend_rag"][0][n_alive:] = False
        if "_lex_has_any" in dst:
            dst["_lex_has_any"] = bool(dst["lex_has"][:n_alive].any().item()) if torch.is_tensor(dst.get("lex_has")) else bool(src.get("_lex_has_any", False))
        from .memory import clear_dm_zero
        clear_dm_zero(dst)
        return dst


class _PrefStub:
    __slots__ = ("forced",)

    def __init__(self, toks):
        self.forced = deque(toks)


@dataclass
class ClosedTraj:
    idx: torch.Tensor                  # (B, L) long (right-padded with PAD to multiple of chunk)
    sampled_mask: torch.Tensor         # (B, L) bool: position t whose next token idx[b, t+1] was policy-sampled
    temp_map: torch.Tensor             # (B, L) float64/float32: exact sampling temp at each sampled position
    old_logp: torch.Tensor             # (B, L) float64: exact rollout log-prob at each sampled position
    adv: torch.Tensor                  # (B,) float32: Dr. GRPO group-relative advantage per rollout
    rewards: torch.Tensor              # (B,) float32
    ref_logp: torch.Tensor = None      # (B, L) float32: frozen ref log-probs at halted pass
    thr_map: torch.Tensor = None       # (B, L) float32: per-token halt threshold matching rollout (None => scalar thr)
    ref_pass_logp: torch.Tensor = None # (R, B, L) float32: frozen ref per-pass log-probs at sampled positions
    ref_pass_mask: torch.Tensor = None # (R, B, L) bool: passes ran by ref_model at sampled positions
    old_pass_logp: torch.Tensor = None # (R, B, L) float32: epoch-0 per-pass log-probs for multi-epoch PPO clipping
    depth_mode: torch.Tensor = None    # (B,) int8: 0=normal, -1=forced shallow (1-pass), +1=forced deep (max_loops)
    K: int = 1
    n_active: int = 0
    n_sampled: int = 0
    n_active_rows: int = 0
    n_mp_active: int = 0
    n_mid_kl: int = 0
    win_mp_adv_sum: float = 0.0
    row_lens: tuple = None

    def slice_rows(self, rows, max_len=None):
        rows_l = list(rows)
        rows_t = torch.as_tensor(rows_l, dtype=torch.long, device=self.idx.device)
        L_full = self.idx.shape[1]
        trim = max_len is not None and int(max_len) < L_full
        L_sl = int(max_len) if trim else L_full
        sl = slice(None, L_sl)
        return ClosedTraj(
            idx=self.idx[rows_t, sl],
            sampled_mask=self.sampled_mask[rows_t, sl],
            temp_map=self.temp_map[rows_t, sl],
            old_logp=self.old_logp[rows_t, sl],
            adv=self.adv[rows_t],
            rewards=self.rewards[rows_t],
            ref_logp=None if self.ref_logp is None else self.ref_logp[rows_t, sl],
            thr_map=None if self.thr_map is None else self.thr_map[rows_t, sl],
            ref_pass_logp=None if self.ref_pass_logp is None else self.ref_pass_logp[:, rows_t, sl],
            ref_pass_mask=None if self.ref_pass_mask is None else self.ref_pass_mask[:, rows_t, sl],
            old_pass_logp=None if self.old_pass_logp is None else self.old_pass_logp[:, rows_t, sl],
            depth_mode=None if self.depth_mode is None else self.depth_mode[rows_t],
            K=self.K,
            n_active=self.n_active,
            n_sampled=self.n_sampled,
            n_active_rows=self.n_active_rows,
            n_mp_active=self.n_mp_active,
            n_mid_kl=self.n_mid_kl,
            win_mp_adv_sum=self.win_mp_adv_sum,
            row_lens=None if self.row_lens is None else tuple(min(self.row_lens[i], L_sl) for i in rows_l),
        )


def filter_active_groups(tr, min_adv=0.05):
    """Keep only prompt groups with genuine reward contrast (`max(|adv|) >= min_adv`, filtering out
    0/K unsolvable, K/K mastered, and trivial token-jitter groups for DAPO dynamic sampling)."""
    K = max(1, int(tr.K))
    B = int(tr.idx.shape[0])
    n_grp = B // K
    if n_grp <= 0:
        return None, 0
    thresh = max(1e-6, float(min_adv))
    adv_g = tr.adv[:n_grp * K].view(n_grp, K).abs().max(dim=1).values
    keep_g = torch.nonzero(adv_g >= thresh, as_tuple=False).view(-1).tolist()
    if not keep_g:
        return None, 0
    rows = [q * K + k for q in keep_g for k in range(K)]
    sub = tr.slice_rows(rows)
    sub.n_active = int((sub.sampled_mask & (sub.adv[:, None] != 0.0)).sum().item())
    sub.n_sampled = int(sub.sampled_mask.sum().item())
    sub.n_active_rows = int((sub.sampled_mask.any(dim=1) & (sub.adv != 0.0)).sum().item())
    return sub, len(keep_g)


def concat_trajs(trajs, chunk, max_groups=None):
    """Concatenate active `ClosedTraj` slices from dynamic-sampling rounds into a single chunk-aligned
    batch (recomputing exact global denominators `n_active`, `n_sampled`, `n_active_rows`)."""
    assert trajs, "concat_trajs requires at least one non-empty ClosedTraj"
    K = int(trajs[0].K)
    dev = trajs[0].idx.device
    pieces = []
    if max_groups is not None:
        rem = int(max_groups) * K
        for t in trajs:
            if rem <= 0:
                break
            b_t = int(t.idx.shape[0])
            if b_t <= rem:
                pieces.append(t)
                rem -= b_t
            else:
                pieces.append(t.slice_rows(range(rem)))
                rem = 0
    else:
        pieces = list(trajs)

    C = max(1, int(chunk))
    L_raw = max(int(t.idx.shape[1]) for t in pieces)
    L_out = ((L_raw + C - 1) // C) * C

    def _pad_r(x, pad_val):
        pad = L_out - int(x.shape[1])
        return x if pad == 0 else F.pad(x, (0, pad), value=pad_val)

    idx = torch.cat([_pad_r(t.idx, PAD) for t in pieces], dim=0)
    sampled_mask = torch.cat([_pad_r(t.sampled_mask, False) for t in pieces], dim=0)
    temp_map = torch.cat([_pad_r(t.temp_map, 1.0) for t in pieces], dim=0)
    old_logp = torch.cat([_pad_r(t.old_logp, 0.0) for t in pieces], dim=0)
    adv = torch.cat([t.adv for t in pieces], dim=0)
    rewards = torch.cat([t.rewards for t in pieces], dim=0)
    if any(t.thr_map is not None for t in pieces):
        thr_parts = []
        for t in pieces:
            if t.thr_map is None:
                thr_parts.append(torch.full((t.idx.shape[0], L_out), 0.5, dtype=torch.float32, device=dev))
            else:
                pad = L_out - int(t.thr_map.shape[1])
                if pad == 0:
                    thr_parts.append(t.thr_map)
                else:
                    tail = t.thr_map[:, -1:].expand(t.thr_map.shape[0], pad)
                    thr_parts.append(torch.cat((t.thr_map, tail), dim=1))
        thr_map = torch.cat(thr_parts, dim=0)
    else:
        thr_map = None
    depth_mode = torch.cat([t.depth_mode for t in pieces], dim=0) if all(t.depth_mode is not None for t in pieces) else None
    row_lens = tuple(ln for t in pieces for ln in (t.row_lens if t.row_lens is not None else (t.idx != PAD).sum(dim=1).tolist()))
    n_active = int((sampled_mask & (adv[:, None] != 0.0)).sum().item())
    n_sampled = int(sampled_mask.sum().item())
    n_active_rows = int((sampled_mask.any(dim=1) & (adv != 0.0)).sum().item())
    return ClosedTraj(
        idx=idx,
        sampled_mask=sampled_mask,
        temp_map=temp_map,
        old_logp=old_logp,
        adv=adv,
        rewards=rewards,
        thr_map=thr_map,
        depth_mode=depth_mode,
        K=K,
        n_active=n_active,
        n_sampled=n_sampled,
        n_active_rows=n_active_rows,
        row_lens=row_lens,
    )


def pack_length_buckets(tr, chunk, max_rows, max_tokens, min_rows=1, split_deep=False, deep_max_tokens=None):
    """Group rollout rows by chunk-aligned sequence length `L_mb` so short rollouts never pay padding
    for a single long straggler (100% bit-exact, chunk-aligned, minimal dynamic shapes).
    When `split_deep=True` and `tr.depth_mode` is set, isolates `depth_mode > 0` (`thr=1.0`, 8-pass) rows
    into their own bucket capped at `deep_max_tokens` and sorts non-deep rows by `(depth_mode, len)` so
    1-pass `thr=0.0` rows skip `_rows_tail` and deep rows never push large micro-batches into dense mHC.
    When `min_rows >= 2`, avoids `B == 1` micro-batches by merging/borrowing rows into the longer bucket
    (100% bit-exact since PAD tokens are causal-invisible and `sampled_mask=False`).
    Returns `[(row_indices, L_mb), ...]`."""
    B, L_max = tr.idx.shape
    C = int(chunk)
    if tr.row_lens is not None and len(tr.row_lens) == B:
        lens = tr.row_lens
    else:
        lens = (tr.idx != PAD).sum(dim=1).tolist()
    dmodes = tr.depth_mode.tolist() if (split_deep and tr.depth_mode is not None) else None
    buckets = defaultdict(list)
    dp_rows = []
    for i, ln in enumerate(lens):
        if dmodes is not None and dmodes[i] > 0:
            dp_rows.append(i)
        else:
            l_mb = min(L_max, max(C, ((max(1, int(ln)) + C - 1) // C) * C))
            buckets[l_mb].append(i)
    plan = []
    for l_mb in sorted(buckets):
        rows = buckets[l_mb]
        if dmodes is not None:
            rows = sorted(rows, key=lambda i: (dmodes[i], lens[i]))
        mb_sz = max(1, min(int(max_rows), int(max_tokens) // max(1, l_mb)))
        for s0 in range(0, len(rows), mb_sz):
            plan.append([rows[s0:s0 + mb_sz], l_mb])
    if dp_rows:
        dp_l = min(L_max, max(C, ((max(max(1, int(lens[i])) for i in dp_rows) + C - 1) // C) * C))
        dp_cap = int(deep_max_tokens) if deep_max_tokens is not None else int(max_tokens)
        mb_sz = max(1, min(int(max_rows), dp_cap // max(1, dp_l)))
        for s0 in range(0, len(dp_rows), mb_sz):
            plan.append([dp_rows[s0:s0 + mb_sz], dp_l])
    min_r = max(1, int(min_rows))
    if min_r > 1 and len(plan) >= 2:
        k = len(plan) - 1
        while k >= 0:
            if len(plan[k][0]) < min_r:
                need = min_r - len(plan[k][0])
                merged = False
                if k + 1 < len(plan) and plan[k + 1][1] >= plan[k][1]:
                    l_next = plan[k + 1][1]
                    cap_next = max(1, min(int(max_rows), int(max_tokens) // max(1, l_next)))
                    if len(plan[k + 1][0]) + len(plan[k][0]) <= cap_next:
                        plan[k + 1][0] = plan[k][0] + plan[k + 1][0]
                        plan.pop(k)
                        merged = True
                if not merged:
                    cap_cur = max(1, min(int(max_rows), int(max_tokens) // max(1, plan[k][1])))
                    if cap_cur >= min_r:
                        for j in range(k - 1, -1, -1):
                            if plan[j][1] <= plan[k][1] and len(plan[j][0]) >= min_r + need:
                                take = plan[j][0][-need:]
                                del plan[j][0][-need:]
                                plan[k][0] = take + plan[k][0]
                                break
            k -= 1
    return [(rows, l_mb) for rows, l_mb in plan]


@dataclass
class PassReplay:
    """Differentiable per-pass replay output from ONE `SLM.forward(deep=True)` pass."""
    cur: torch.Tensor        # (B, L): log-prob at each sampled position's halted pass (matches `SLM.step()`)
    pass_logp: torch.Tensor  # (R, B, L): log-prob at EVERY pass r each sampled position ran (through coda when present)
    pass_mask: torch.Tensor  # (R, B, L) bool: ran & sampled_mask
    stop: torch.Tensor       # (R, B, L): differentiable halt logits per pass
    ran: torch.Tensor        # (R, B, L) bool: which passes ran at every (b, t)
    at: torch.Tensor         # (B, L) long: halted pass index per (b, t)


def _encode_prefix(problem, tok):
    pref = [BOS]
    for u_txt, a_txt in problem.prefix_turns:
        pref += [USER] + tok.enc(u_txt) + [ASST] + tok.enc(a_txt) + [EOT]
    pref += [USER] + tok.enc(problem.prompt) + [ASST]
    return pref


def _prefill_unique_prompts(model, prefs_q, thr, dev, force_rag=False):
    """Prefill `B_q` unique prefixes (each ending in `[ASST]`) leaving ONLY `[ASST]` unstepped.
    Uses zero-copy `_prefill_aligned` whenever prompt lengths differ (or `force_rag=True`), returning
    `(state, ord_q)` where state row `rank` corresponds to original prompt `ord_q[rank]`."""
    B_q = len(prefs_q)
    st_q = model.init_state(B_q, dev)
    uniq_lens = {len(p) for p in prefs_q}
    if (force_rag and min(uniq_lens) >= 2) or (B_q > 1 and len(uniq_lens) > 1):
        stubs = [_PrefStub(p) for p in prefs_q]
        ord_q = _prefill_aligned(model, stubs, st_q, overlay=True, dev=dev, want_recent=False, thr=thr)
        return st_q, ord_q

    ord_q = list(range(B_q))
    L_p = len(prefs_q[0]) - 1
    if L_p > 0:
        toks_t = torch.tensor([p[:L_p] for p in prefs_q], dtype=torch.long, device=dev)
        took = model.prefill(toks_t, st_q, overlay=True) if model.c.fed_once else 0
        for j in range(took, L_p):
            model.step(toks_t[:, j], st_q, overlay=True, thr=thr, head=False)
    return st_q, ord_q


@torch.no_grad()
def rollout_closed_loop(
    model, problems, K=8, temp=0.75, temp_asst=None, top_k=0, thr=0.5,
    max_gen=448, max_think=384, beta_think=0.0006, max_think_pen=0.20, unclosed_pen=0.25,
    rep_pen=0.0, dsl_pen=0.45, contra_pen=0.45, ungrounded_pen=0.30,
    latent_bonus=0.0, mc_format_bonus=0.0, scale=False, seed=0, cast=None,
    explore_think=0, explore_depth=0, depth_mode="direct", beta_pass=0.0,
    cap_loops=None, collect_winners=False, roll_pool=None, easy_think_pen=0.0, strict_qa=False,
):
    """Run K closed-loop rollouts per problem via aligned ragged `SLM.step()` (fp32/fp64 native, no bf16
    autocast overhead on eager `step()`), shared-prefix `[ASST]` expansion, vectorized GPU sampling, and
    active-batch compaction.

    Counterfactual exploration modes (when `temp_asst > 0`):
      - `explore_think > 0`: probes opposite `[ASST]` mode (`THINK` vs non-`THINK`) on `n_think` rollouts/prompt.
      - `explore_depth > 0`: probes latent loop depth on `n_depth` rollouts/prompt (`n_shallow = n_depth // 2`
        forced 1-pass `thr=0.0`, `n_deep = n_depth - n_shallow` forced `max_loops`-pass `thr=1.0`), starting right
        at `[ASST]` so the very first answer token gets full multi-pass vs 1-pass credit assignment. With
        `depth_mode="direct"` (default), depth-probe rollouts forbid `<think>` at `[ASST]` for pure latent-depth
        contrast at minimal compute; with `depth_mode="free"`, they sample `[ASST]` freely.
      - `cap_loops`: caps `model.c.cap` during rollout (defaults to `c.max_loops` whenever `explore_depth > 0`
        so `SLM.step()` and `replay_tokens_per_pass(..., deep=True)` match bit-for-bit with zero `beyond` drift).
    """
    del cast  # Eager `SLM.step()` runs faster and cleaner in native dtype (fp32/bf16 on CUDA, fp64 in parity tests)
    assert depth_mode in ("direct", "free"), f"unknown depth_mode {depth_mode!r}"
    t0 = time.time()
    rm = roll_pool.model if roll_pool is not None else model
    c, tok = rm.c, rm.tok
    dev = next(rm.parameters()).device
    temp_asst = temp if temp_asst is None else float(temp_asst)
    B_q = len(problems)
    B = B_q * K
    ban = make_ban(rm, dev)
    ban[list(OPS)] = float("-inf")
    ban_idx = torch.nonzero(ban < 0, as_tuple=False).view(-1)

    n_depth = min(max(0, int(explore_depth)), max(0, K - 2)) if temp_asst > 0.0 else 0
    n_shallow = n_depth // 2
    n_deep = n_depth - n_shallow
    n_think = min(max(0, int(explore_think)), max(0, K - n_depth - 2)) if temp_asst > 0.0 else 0
    n_free = K - n_depth - n_think

    eff_cap = cap_loops if cap_loops is not None else (c.max_loops if n_depth > 0 else None)
    orig_cap = c.cap
    if eff_cap is not None:
        c.cap = min(orig_cap, max(c.max_loops, int(eff_cap))) if int(eff_cap) >= c.max_loops else int(eff_cap)
        if c.cap < c.max_loops:
            c.cap = 0

    try:
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        prefs_q = [_encode_prefix(p, tok) for p in problems]

        # Stage 1: Prefill the `B_q` unique prompts ONCE in aligned lockstep, leaving only final `[ASST]`.
        st_q, ord_q = _prefill_unique_prompts(rm, prefs_q, thr, dev, force_rag=(roll_pool is not None))
        rank_of = [0] * B_q
        for rank, orig_q in enumerate(ord_q):
            rank_of[orig_q] = rank

        # Per-rollout depth mode and threshold (0=normal, -1=shallow thr=0.0, +1=deep thr=1.0)
        dmode_roll = [0] * B
        thr_roll = [float(thr)] * B
        for q in range(B_q):
            base_i = q * K
            for j in range(n_shallow):
                dmode_roll[base_i + n_free + n_think + j] = -1
                thr_roll[base_i + n_free + n_think + j] = 0.0
            for j in range(n_deep):
                dmode_roll[base_i + n_free + n_think + n_shallow + j] = 1
                thr_roll[base_i + n_free + n_think + n_shallow + j] = 1.0

        # Stage 2: Run ONE batched `[ASST]` step across all unique (prompt, depth_mode) rows.
        next_tok = [PAD] * B
        next_sampled = [False] * B
        next_temp = [0.0] * B
        next_lp = [0.0] * B
        use_pool = bool(roll_pool is not None and roll_pool.can_use(st_q, B_need=max(B, B_q * (1 + int(n_shallow > 0) + int(n_deep > 0)))))
        cur_cap = None

        if n_depth == 0:
            if use_pool:
                asst_cap = B_q
                st_a = roll_pool.load_into_bucket(st_q, list(range(B_q)), asst_cap, store=roll_pool._asst_views)
                del st_q
                logits0 = rm.step(torch.full((asst_cap,), ASST, dtype=torch.long, device=dev), st_a, overlay=True, thr=thr, head=True, reuse_logits=True)
                asst_passes_rank = st_a["each"][:B_q, 0].tolist()
            else:
                st_a = st_q
                st_a["each"] = torch.zeros((B_q, 2), dtype=torch.long, device=dev)
                logits0 = rm.step(torch.full((B_q,), ASST, dtype=torch.long, device=dev), st_a, overlay=True, thr=thr, head=True)
                asst_passes_rank = st_a.pop("each")[:, 0].tolist()
            lg_dtype = torch.float64 if logits0.dtype == torch.float64 else torch.float32
            rows_lg0 = logits0.to(lg_dtype)
            if rows_lg0 is logits0:
                rows_lg0 = rows_lg0.clone()
            rows_lg0.index_fill_(-1, ban_idx, float("-inf"))
            rank_t = torch.tensor(rank_of, dtype=torch.long, device=dev)
            rows_lg0_q = rows_lg0.index_select(0, rank_t)  # canonical prompt order 0..B_q-1

            if temp_asst <= 0.0:
                tok0_q = rows_lg0_q.argmax(-1).tolist()
                for q in range(B_q):
                    for k in range(K):
                        next_tok[q * K + k] = tok0_q[q]
            else:
                z0 = _mask_topk(rows_lg0_q / temp_asst, top_k)
                lsm0 = F.log_softmax(z0, -1)
                tok0_qk = torch.multinomial(lsm0.exp().float(), K, replacement=True, generator=gen)  # (B_q, K)
                if n_think > 0:
                    # Mask THINK before `_mask_topk` so `top_k == 1` with `argmax == THINK` never yields all-`-inf` -> NaN
                    r0_nt = rows_lg0_q.clone()
                    r0_nt[:, THINK] = float("-inf")
                    z0_no_th = _mask_topk(r0_nt / temp_asst, top_k)
                    p0_no_th = F.softmax(torch.where(torch.isfinite(z0_no_th).any(-1, keepdim=True), z0_no_th, z0), -1).float()
                    alt_no_th = torch.multinomial(p0_no_th, n_think, replacement=True, generator=gen)
                    free_th_q = (tok0_qk[:, :n_free] == THINK).sum(dim=1)
                    want_th = (free_th_q * 2 < n_free)[:, None]
                    th_ok = torch.isfinite(lsm0[:, THINK])[:, None]
                    th_fill = torch.full((B_q, n_think), THINK, dtype=tok0_qk.dtype, device=dev)
                    tok0_qk[:, n_free:n_free + n_think] = torch.where(
                        want_th, torch.where(th_ok, th_fill, tok0_qk[:, n_free:n_free + n_think]), alt_no_th,
                    )
                lp0_qk = lsm0.gather(1, tok0_qk)
                tok0_cpu = tok0_qk.to("cpu", non_blocking=True)
                lp0_list = lp0_qk.tolist()
                tok0_list = tok0_cpu.tolist()
                for q in range(B_q):
                    for k in range(K):
                        i = q * K + k
                        next_tok[i] = tok0_list[q][k]
                        next_sampled[i] = True
                        next_temp[i] = float(temp_asst)
                        next_lp[i] = float(lp0_list[q][k])

            if K == 1:
                if use_pool and roll_pool.can_use(st_a):
                    cur_cap = roll_pool.choose_bucket(B_q)
                    state = roll_pool.load_into_bucket(st_a, list(range(B_q)), cur_cap)
                else:
                    was_pooled = use_pool
                    use_pool = False
                    state = _expand_state_indices(st_a, list(range(B_q)), dev, consume=False) if was_pooled else st_a
                active = list(ord_q)
                roll_passes = [asst_passes_rank[rank_of[q]] for q in range(B_q)]
            else:
                expand_idx = [rank_of[q] for q in range(B_q) for _ in range(K)]
                if use_pool and roll_pool.can_use(st_a):
                    cur_cap = roll_pool.choose_bucket(B)
                    state = roll_pool.load_into_bucket(st_a, expand_idx, cur_cap)
                else:
                    was_pooled = use_pool
                    use_pool = False
                    state = _expand_state_indices(st_a, expand_idx, dev, consume=(not was_pooled))
                    del st_a
                active = list(range(B))
                roll_passes = [asst_passes_rank[e] for e in expand_idx]
        else:
            # Vectorized multi-depth `[ASST]` step: [normal(0..B_q-1), shallow?, deep?]
            modes = [(0, float(thr))]
            if n_shallow > 0:
                modes.append((-1, 0.0))
            if n_deep > 0:
                modes.append((1, 1.0))
            mode_to_slot = {m_id: idx_m for idx_m, (m_id, _) in enumerate(modes)}
            M_modes = len(modes)
            m_idx = [rank_of[q] for _ in range(M_modes) for q in range(B_q)]
            thr_m = tuple(tv for _, tv in modes for _ in range(B_q))
            if use_pool:
                st_m = roll_pool.load_into_bucket(st_q, m_idx, M_modes * B_q, store=roll_pool._asst_views)
                del st_q
                logits_m = rm.step(
                    torch.full((M_modes * B_q,), ASST, dtype=torch.long, device=dev),
                    st_m, overlay=True, thr=thr_m, head=True, reuse_logits=True,
                )
                asst_passes_m = st_m["each"][:, 0].tolist()
            else:
                st_m = _expand_state_indices(st_q, m_idx, dev, consume=True)
                del st_q
                st_m["each"] = torch.zeros((M_modes * B_q, 2), dtype=torch.long, device=dev)
                logits_m = rm.step(
                    torch.full((M_modes * B_q,), ASST, dtype=torch.long, device=dev),
                    st_m, overlay=True, thr=thr_m, head=True,
                )
                asst_passes_m = st_m.pop("each")[:, 0].tolist()
            lg_dtype = torch.float64 if logits_m.dtype == torch.float64 else torch.float32
            rows_lg_m = logits_m.to(lg_dtype)
            if rows_lg_m is logits_m:
                rows_lg_m = rows_lg_m.clone()
            rows_lg_m.index_fill_(-1, ban_idx, float("-inf"))  # (M_modes * B_q, V)

            def _sample_asst_slice(rows_lg_slice, n_cols, force_direct=False, n_think_sub=0):
                z_s = _mask_topk(rows_lg_slice / temp_asst, top_k)
                lsm_s = F.log_softmax(z_s, -1)
                if force_direct:
                    # Mask THINK before `_mask_topk` so `top_k == 1` never produces an all-`-inf` row
                    r_nt = rows_lg_slice.clone()
                    r_nt[:, THINK] = float("-inf")
                    z_nt = _mask_topk(r_nt / temp_asst, top_k)
                    p_nt = F.softmax(torch.where(torch.isfinite(z_nt).any(-1, keepdim=True), z_nt, z_s), -1).float()
                    toks_s = torch.multinomial(p_nt, n_cols, replacement=True, generator=gen)
                else:
                    toks_s = torch.multinomial(lsm_s.exp().float(), n_cols, replacement=True, generator=gen)
                    if n_think_sub > 0:
                        nf = n_cols - n_think_sub
                        r_nt = rows_lg_slice.clone()
                        r_nt[:, THINK] = float("-inf")
                        z_nt = _mask_topk(r_nt / temp_asst, top_k)
                        p_nt = F.softmax(torch.where(torch.isfinite(z_nt).any(-1, keepdim=True), z_nt, z_s), -1).float()
                        alt_nt = torch.multinomial(p_nt, n_think_sub, replacement=True, generator=gen)
                        free_th = (toks_s[:, :nf] == THINK).sum(dim=1)
                        want_th = (free_th * 2 < nf)[:, None]
                        th_ok = torch.isfinite(lsm_s[:, THINK])[:, None]
                        th_fill = torch.full((B_q, n_think_sub), THINK, dtype=toks_s.dtype, device=dev)
                        toks_s[:, nf:] = torch.where(want_th, torch.where(th_ok, th_fill, toks_s[:, nf:]), alt_nt)
                lps_s = lsm_s.gather(1, toks_s)
                return toks_s.to("cpu").tolist(), lps_s.tolist()

            n_norm = n_free + n_think
            tok_norm, lp_norm = _sample_asst_slice(rows_lg_m[:B_q], n_norm, force_direct=False, n_think_sub=n_think)
            tok_sh = lp_sh = tok_dp = lp_dp = None
            if n_shallow > 0:
                s_off = mode_to_slot[-1] * B_q
                tok_sh, lp_sh = _sample_asst_slice(rows_lg_m[s_off:s_off + B_q], n_shallow, force_direct=(depth_mode == "direct"))
            if n_deep > 0:
                d_off = mode_to_slot[1] * B_q
                tok_dp, lp_dp = _sample_asst_slice(rows_lg_m[d_off:d_off + B_q], n_deep, force_direct=(depth_mode == "direct"))

            expand_idx = []
            for q in range(B_q):
                base_i = q * K
                for k in range(n_norm):
                    i = base_i + k
                    next_tok[i], next_sampled[i], next_temp[i], next_lp[i] = tok_norm[q][k], True, float(temp_asst), float(lp_norm[q][k])
                    expand_idx.append(mode_to_slot[0] * B_q + q)
                for j in range(n_shallow):
                    i = base_i + n_norm + j
                    next_tok[i], next_sampled[i], next_temp[i], next_lp[i] = tok_sh[q][j], True, float(temp_asst), float(lp_sh[q][j])
                    expand_idx.append(mode_to_slot[-1] * B_q + q)
                for j in range(n_deep):
                    i = base_i + n_norm + n_shallow + j
                    next_tok[i], next_sampled[i], next_temp[i], next_lp[i] = tok_dp[q][j], True, float(temp_asst), float(lp_dp[q][j])
                    expand_idx.append(mode_to_slot[1] * B_q + q)

            if use_pool and roll_pool.can_use(st_m):
                cur_cap = roll_pool.choose_bucket(B)
                state = roll_pool.load_into_bucket(st_m, expand_idx, cur_cap)
            else:
                was_pooled = use_pool
                use_pool = False
                state = _expand_state_indices(st_m, expand_idx, dev, consume=(not was_pooled))
                del st_m
            active = list(range(B))
            roll_passes = [asst_passes_m[e] for e in expand_idx]

        roll_toks = [1] * B
        if not use_pool:
            state["each"] = torch.zeros((len(active), 2), dtype=torch.long, device=dev)

        seqs = [list(prefs_q[i // K]) for i in range(B)]
        sampled_flags = [[False] * len(seqs[i]) for i in range(B)]
        sampled_temps = [[0.0] * len(seqs[i]) for i in range(B)]
        sampled_lps = [[0.0] * len(seqs[i]) for i in range(B)]
        done = [False] * B
        in_think = [False] * B
        think_n = [0] * B
        gen_n = [0] * B
        is_cuda = dev.type == "cuda"
        tok_cpu_local = None if use_pool else (torch.empty((B,), dtype=torch.long, pin_memory=True) if is_cuda else None)
        tok_gpu_local = None if use_pool else torch.empty((B,), dtype=torch.long, device=dev)
        from slm.model import _step_kernels, on_triton
        sk_step = _step_kernels() if is_cuda else None
        use_triton_sample = bool(
            temp > 0.0 and top_k <= 0 and is_cuda and lg_dtype == torch.float32
            and sk_step is not None and on_triton(ban)
        )
        ban_mask_u8 = (ban < 0).to(torch.uint8) if use_triton_sample else None

        # Stage 3: Vectorized autoregressive decoding with automatic compaction of finished rollouts.
        for step_iter in range(max_gen + 1):
            alive_pos = [pos_a for pos_a, i in enumerate(active) if not done[i]]
            if not alive_pos:
                break
            if use_pool:
                next_cap = roll_pool.next_smaller_bucket(cur_cap, len(alive_pos))
                if next_cap is not None and roll_pool.can_use(state):
                    each_now = state["each"]
                    ep_l = each_now[:len(active), 0].tolist()
                    et_l = each_now[:len(active), 1].tolist()
                    for pos_a, i in enumerate(active):
                        roll_passes[i] += ep_l[pos_a]
                        roll_toks[i] += et_l[pos_a]
                    state = roll_pool.load_into_bucket(state, alive_pos, next_cap)
                    cur_cap = next_cap
                    active = [active[p] for p in alive_pos]
            else:
                n_dead = len(active) - len(alive_pos)
                do_compact = (
                    (len(alive_pos) <= len(active) // 2 and len(active) >= 8)
                    if is_cuda
                    else (n_dead >= 4 or (n_dead > 0 and len(alive_pos) <= len(active) // 2))
                )
                if do_compact and alive_pos:
                    each_now = state.pop("each")
                    ep_l = each_now[:, 0].tolist()
                    et_l = each_now[:, 1].tolist()
                    for pos_a, i in enumerate(active):
                        roll_passes[i] += ep_l[pos_a]
                        roll_toks[i] += et_l[pos_a]
                    _compact_state(state, alive_pos, dev)
                    active = [active[p] for p in alive_pos]
                    state["each"] = torch.zeros((len(active), 2), dtype=torch.long, device=dev)

            B_step = cur_cap if use_pool else len(active)
            step_toks = [PAD] * B_step
            takers_pos = []
            for pos_a, i in enumerate(active):
                if done[i]:
                    continue
                t_i = next_tok[i]
                is_s = next_sampled[i]
                tp_i = next_temp[i]
                lp_i = next_lp[i]
                gen_n[i] += 1
                if gen_n[i] > max_gen:
                    t_i, is_s, tp_i, lp_i = EOT, False, 0.0, 0.0
                elif in_think[i]:
                    if t_i == EOT:
                        in_think[i] = False
                    elif t_i == END:
                        in_think[i] = False
                    elif think_n[i] >= max_think:
                        t_i, is_s, tp_i, lp_i = END, False, 0.0, 0.0
                        in_think[i] = False
                    else:
                        think_n[i] += 1
                elif t_i == THINK:
                    in_think[i] = True
                    think_n[i] = 0
                if t_i == EOT:
                    done[i] = True
                    # Feed PAD (not EOT) into `model.step` while sibling streams finish so finished rows never
                    # run an extra 1-pass `EOT` step that skews `state["each"]` / `beta_pass`.
                    step_toks[pos_a] = PAD
                else:
                    takers_pos.append(pos_a)
                    step_toks[pos_a] = t_i
                seqs[i].append(t_i)
                sampled_flags[i].append(is_s)
                sampled_temps[i].append(tp_i)
                sampled_lps[i].append(lp_i)

            if not takers_pos:
                break

            head_arg = True if (use_triton_sample or len(takers_pos) == B_step) else torch.tensor(takers_pos, dtype=torch.long, device=dev)
            # Use scalar `thr` whenever all surviving streams share one threshold (re-engages CUDA Graph fast path!).
            pad_thr = thr_roll[active[0]] if (c.fed_once and active) else 0.0
            active_thrs = [thr_roll[i] for i in active] + ([pad_thr] * (B_step - len(active)) if B_step > len(active) else [])
            if all(t == active_thrs[0] for t in active_thrs):
                step_thr = active_thrs[0]
            else:
                step_thr = tuple(active_thrs)
            if use_pool:
                t_cpu, t_gpu = roll_pool.tok_buffers(B_step)
                t_arr = roll_pool.tok_arr(B_step)
                if t_arr is not None:
                    for bi_t, tv in enumerate(step_toks):
                        t_arr[bi_t] = tv
                    t_gpu.copy_(t_cpu, non_blocking=True)
                elif t_cpu is not None:
                    t_cpu.copy_(torch.tensor(step_toks, dtype=torch.long))
                    t_gpu.copy_(t_cpu, non_blocking=True)
                else:
                    t_gpu.copy_(torch.tensor(step_toks, dtype=torch.long, device=dev))
                tok_in = t_gpu
            elif tok_cpu_local is not None:
                tok_cpu_local[:B_step].copy_(torch.tensor(step_toks, dtype=torch.long))
                tok_gpu_local[:B_step].copy_(tok_cpu_local[:B_step], non_blocking=True)
                tok_in = tok_gpu_local[:B_step]
            else:
                tok_in = torch.tensor(step_toks, dtype=torch.long, device=dev)
            logits = rm.step(tok_in, state, overlay=True, thr=step_thr, head=head_arg, reuse_logits=True)
            if use_triton_sample and logits.dtype in (torch.bfloat16, torch.float16, torch.float32):
                pair_buf = roll_pool.pair_buffer(B_step) if use_pool else torch.empty((B_step, 2), dtype=torch.float32, device=dev)
                step_seed = (int(seed) * 1000003 + (step_iter + 1) * 9176 + 17) & 0x7FFFFFFF
                sk_step.sample_logp_step(logits, ban_mask_u8, float(temp), step_seed, out_pair=pair_buf)
                packed = pair_buf.tolist()
                temp_f = float(temp)
                for pos_a in takers_pos:
                    i = active[pos_a]
                    tk_f, lp_f = packed[pos_a]
                    next_tok[i] = int(tk_f)
                    next_sampled[i] = True
                    next_temp[i] = temp_f
                    next_lp[i] = float(lp_f)
            else:
                rows_lg = logits if logits.dtype == lg_dtype else logits.to(lg_dtype)
                if rows_lg is logits:
                    rows_lg = rows_lg.clone()
                rows_lg.index_fill_(-1, ban_idx, float("-inf"))
                if temp <= 0.0:
                    tok_outs = rows_lg.argmax(-1).tolist()
                    for ri, pos_a in enumerate(takers_pos):
                        i = active[pos_a]
                        next_tok[i], next_sampled[i], next_temp[i], next_lp[i] = tok_outs[ri], False, 0.0, 0.0
                else:
                    z = _mask_topk(rows_lg / temp, top_k)
                    lsm = F.log_softmax(z, -1)
                    probs_s = lsm.exp() if lsm.dtype == torch.float32 else lsm.exp().float()
                    tok_t = torch.multinomial(probs_s, 1, generator=gen)[:, 0]
                    lp_t = lsm.gather(1, tok_t[:, None])[:, 0]
                    if is_cuda and lg_dtype == torch.float32:
                        # Single D2H sync for both token IDs (exact in fp32 up to 2^24) and log-probs.
                        packed = torch.stack((tok_t.float(), lp_t), dim=1).tolist()
                        for ri, pos_a in enumerate(takers_pos):
                            i = active[pos_a]
                            tk_f, lp_f = packed[ri]
                            next_tok[i] = int(tk_f)
                            next_sampled[i] = True
                            next_temp[i] = float(temp)
                            next_lp[i] = float(lp_f)
                    else:
                        tok_cpu = tok_t.to("cpu", non_blocking=True)
                        lp_outs = lp_t.tolist()
                        tok_outs = tok_cpu.tolist()
                        for ri, pos_a in enumerate(takers_pos):
                            i = active[pos_a]
                            next_tok[i] = tok_outs[ri]
                            next_sampled[i] = True
                            next_temp[i] = float(temp)
                            next_lp[i] = float(lp_outs[ri])

        if "each" in state:
            each_now = state["each"] if use_pool else state.pop("each")
            ep_l = each_now[:len(active), 0].tolist()
            et_l = each_now[:len(active), 1].tolist()
            for pos_a, i in enumerate(active):
                roll_passes[i] += ep_l[pos_a]
                roll_toks[i] += et_l[pos_a]
            if use_pool:
                each_now.zero_()
    finally:
        c.cap = orig_cap

    # Pack sequences right-padded to a multiple of chunk (exact SLM.forward requirement)
    max_seq = max(len(s) for s in seqs)
    L = max(c.chunk, int(math.ceil(max_seq / c.chunk)) * c.chunk)
    idx = torch.full((B, L), PAD, dtype=torch.long)
    sampled_mask = torch.zeros((B, L), dtype=torch.bool)
    temp_map = torch.ones((B, L), dtype=torch.float64)
    old_logp = torch.zeros((B, L), dtype=torch.float64)
    thr_map = torch.full((B, L), float(thr), dtype=torch.float32) if n_depth > 0 else None

    for i in range(B):
        s = seqs[i]
        ln_s = len(s)
        idx[i, :ln_s] = torch.tensor(s, dtype=torch.long)
        if thr_map is not None:
            pref_len = len(prefs_q[i // K])
            thr_map[i, pref_len - 1:] = thr_roll[i]
        if ln_s > 1:
            sf_t = torch.tensor(sampled_flags[i][1:ln_s], dtype=torch.bool)
            sampled_mask[i, :ln_s - 1] = sf_t
            temp_map[i, :ln_s - 1] = torch.where(sf_t, torch.tensor(sampled_temps[i][1:ln_s], dtype=torch.float64), 1.0)
            old_logp[i, :ln_s - 1] = torch.where(sf_t, torch.tensor(sampled_lps[i][1:ln_s], dtype=torch.float64), 0.0)

    # Grade outcomes strictly on decoded final `answer` (NEVER on `<think>`)
    rewards = torch.zeros(B, dtype=torch.float32)
    adv = torch.zeros(B, dtype=torch.float32)
    per_kind = {}  # kind -> [right, total, moved_groups, total_groups, used_think, think_toks, unclosed]
    st = Counter()
    winners = []

    for q, prob in enumerate(problems):
        s0, s1 = q * K, (q + 1) * K
        pref_len = len(prefs_q[q])
        r_grp = torch.zeros(K, dtype=torch.float32)
        pk = per_kind.setdefault(prob.kind, [0, 0, 0, 0, 0, 0, 0])
        grp_meta = []
        for k in range(K):
            i = s0 + k
            gen_toks = seqs[i][pref_len:]
            th_blocks, ans_str, unclosed, th_toks, proto_bad = _parse_reply_tokens(gen_toks, tok)
            used_th = bool(th_blocks)
            ok = (not proto_bad) and (not unclosed) and bool(prob.check_fn(ans_str, th_blocks))
            qa = (
                audit_think_quality(th_blocks, prob.prompt, ans_str, kind=prob.kind)
                if used_th
                else {"dsl": False, "rep": False, "contra": False, "ungrounded": False, "boilerplate": False, "multi_think": False, "clean": True}
            )
            rep, dsl, contra, ungr = qa["rep"], qa["dsl"], qa["contra"], qa["ungrounded"]
            bp, mth = qa["boilerplate"], qa["multi_think"]
            if proto_bad:
                st["proto_bad"] += 1
            if used_th:
                st["dsl_leaks"] += int(dsl)
                st["rep_hits"] += int(rep)
                st["contra_hits"] += int(contra)
                st["ungrounded_hits"] += int(ungr)
                st["bp_hits"] += int(bp)
                st["mth_hits"] += int(mth)
            avg_p_i = roll_passes[i] / max(1, roll_toks[i])
            if ok and strict_qa and (rep or dsl or contra or bp or mth):
                # Hard-zero degenerate loops, boilerplate, DSL leaks, contradictions, or multi-<think> so GRPO never reinforces them
                r_grp[k] = 0.0
            elif ok:
                pen = (
                    min(max_think_pen, beta_think * th_toks)
                    + (unclosed_pen if unclosed else 0.0)
                    + (rep_pen if rep else 0.0)
                    + (dsl_pen if dsl else 0.0)
                    + (contra_pen if contra else 0.0)
                    + (ungrounded_pen if ungr else 0.0)
                    + (0.45 if bp else 0.0)
                    + (0.35 if mth else 0.0)
                    + (easy_think_pen if (used_th and not prob.want_think and easy_think_pen > 0.0) else 0.0)
                    + (min(0.15, beta_pass * max(0.0, avg_p_i - 1.0)) if beta_pass > 0.0 else 0.0)
                )
                bonus = (latent_bonus if (not used_th and latent_bonus > 0.0) else 0.0)
                r_grp[k] = max(0.05, 1.0 - pen + bonus)
            elif mc_format_bonus > 0.0 and prob.format_fn is not None and qa["clean"] and not unclosed and not proto_bad and prob.format_fn(ans_str):
                r_grp[k] = min(0.20, float(mc_format_bonus))
            else:
                r_grp[k] = 0.0
            if collect_winners:
                grp_meta.append((ok, used_th, unclosed or proto_bad, th_toks, th_blocks, ans_str, qa["clean"]))
            pk[0] += int(ok)
            pk[1] += 1
            pk[4] += int(used_th)
            pk[5] += th_toks
            pk[6] += int(unclosed)
            st["right"] += int(ok)
            st["rollouts"] += 1
            st["used_think"] += int(used_th)
            st["think_toks"] += th_toks
            st["unclosed"] += int(unclosed)
            st["roll_passes"] += roll_passes[i]
            st["roll_toks"] += roll_toks[i]
            if dmode_roll[i] < 0:
                st["sh_n"] += 1
                st["sh_ok"] += int(ok)
                st["sh_passes"] += roll_passes[i]
                st["sh_toks"] += roll_toks[i]
            elif dmode_roll[i] > 0:
                st["dp_n"] += 1
                st["dp_ok"] += int(ok)
                st["dp_passes"] += roll_passes[i]
                st["dp_toks"] += roll_toks[i]
            if prob.want_think:
                st["hard_n"] += 1
                st["hard_th"] += int(used_th)
                st["hard_ok"] += int(ok)
            else:
                st["easy_n"] += 1
                st["easy_th"] += int(used_th)
                st["easy_ok"] += int(ok)
        mean_r = r_grp.mean()
        a_grp = r_grp - mean_r
        moved = bool((a_grp.abs() > 1e-6).any().item())
        if collect_winners and moved and prob.want_think and not prob.prefix_turns:
            # Capture the single best clean winning `<think>` rollout on non-trivial prompts (STaR self-distillation)
            grp_acc = sum(1 for m in grp_meta if m[0]) / max(1, K)
            best_w = None
            for k, (ok, used_th, unclosed, th_toks, th_blocks, ans_str, is_clean) in enumerate(grp_meta):
                if (
                    ok and used_th and not unclosed and is_clean
                    and 6 <= th_toks <= max_think and float(a_grp[k].item()) > 0.05
                ):
                    th_joined = " | ".join(th_blocks) if len(th_blocks) > 1 else th_blocks[0]
                    cand = (float(r_grp[k].item()), -th_toks, k, th_joined, ans_str, th_toks, float(a_grp[k].item()))
                    if best_w is None or cand[:2] > best_w[:2]:
                        best_w = cand
            if best_w is not None:
                winners.append({
                    "kind": prob.kind,
                    "prompt": prob.prompt,
                    "think": best_w[3],
                    "answer": best_w[4],
                    "th_toks": best_w[5],
                    "reward": round(best_w[0], 4),
                    "adv": round(best_w[6], 4),
                    "grp_acc": round(grp_acc, 3),
                })
        if scale:
            sd = a_grp.pow(2).mean().sqrt()
            a_grp = a_grp / (sd + 1e-6) if sd > 1e-6 else torch.zeros_like(a_grp)
        rewards[s0:s1] = r_grp
        adv[s0:s1] = a_grp
        pk[2] += int(moved)
        pk[3] += 1
        st["prompts"] += 1
        st["moved"] += int(moved)
        st["reward_sum"] += float(r_grp.sum().item())

    n_active = int((sampled_mask & (adv[:, None] != 0.0)).sum().item())
    n_sampled = int(sampled_mask.sum().item())
    n_active_rows = int((sampled_mask.any(dim=1) & (adv != 0.0)).sum().item())
    tr = ClosedTraj(
        idx=idx.to(dev),
        sampled_mask=sampled_mask.to(dev),
        temp_map=temp_map.to(dev),
        old_logp=old_logp.to(dev),
        adv=adv.to(dev),
        rewards=rewards.to(dev),
        thr_map=None if thr_map is None else thr_map.to(dev),
        depth_mode=torch.tensor(dmode_roll, dtype=torch.int8, device=dev),
        K=K,
        n_active=n_active,
        n_sampled=n_sampled,
        n_active_rows=n_active_rows,
        row_lens=tuple(len(s) for s in seqs),
    )
    return tr, {
        "prompts": int(st["prompts"]),
        "moved": int(st["moved"]),
        "right": int(st["right"]),
        "rollouts": int(st["rollouts"]),
        "reward": float(st["reward_sum"]) / max(1, int(st["rollouts"])),
        "used_think": int(st["used_think"]),
        "think_toks": int(st["think_toks"]),
        "unclosed": int(st["unclosed"]),
        "dsl_leaks": int(st["dsl_leaks"]),
        "rep_hits": int(st["rep_hits"]),
        "contra_hits": int(st["contra_hits"]),
        "ungrounded_hits": int(st["ungrounded_hits"]),
        "hard_acc": st["hard_ok"] / max(1, st["hard_n"]),
        "easy_acc": st["easy_ok"] / max(1, st["easy_n"]),
        "hard_th": st["hard_th"] / max(1, st["hard_n"]),
        "easy_th": st["easy_th"] / max(1, st["easy_n"]),
        "sh_ok": int(st["sh_ok"]),
        "sh_n": int(st["sh_n"]),
        "dp_ok": int(st["dp_ok"]),
        "dp_n": int(st["dp_n"]),
        "avg_passes": float(st["roll_passes"]) / max(1, int(st["roll_toks"])),
        "sh_avg_passes": float(st["sh_passes"]) / max(1, int(st["sh_toks"])),
        "dp_avg_passes": float(st["dp_passes"]) / max(1, int(st["dp_toks"])),
        "seconds": time.time() - t0,
        "L": L,
        "per_kind": per_kind,
        "winners": winners,
    }


def _score_hidden_logp(h_sel, y_sel, t_sel, table, ban, top_k=0, blk=1024, bias=None):
    """Chunked log-prob computation for selected hidden rows `h_sel (M, d_out)` -> `(M,)`."""
    if len(y_sel) == 0:
        return h_sel.new_zeros((0,), dtype=torch.float64 if table.dtype == torch.float64 else torch.float32)
    lps = []
    for s in range(0, len(y_sel), blk):
        lg = F.linear(h_sel[s:s + blk], table, bias)
        z_raw = (lg if lg.dtype == torch.float64 else lg.float()) + ban.to(lg.dtype if lg.dtype == torch.float64 else torch.float32)
        z = _mask_topk(z_raw / t_sel[s:s + blk, None].to(z_raw.dtype), top_k)
        lsm = F.log_softmax(z, -1)
        lps.append(lsm.gather(1, y_sel[s:s + blk, None])[:, 0])
    return torch.cat(lps)


def replay_tokens(model, tr, thr=0.5, top_k=0, cap=None):
    """ONE parallel `SLM.forward()` pass returning differentiable log-probs at every `tr.sampled_mask` position."""
    dev = tr.idx.device
    B, L = tr.idx.shape
    ban = make_ban(model, dev)
    ban[list(OPS)] = float("-inf")

    thr_arg = tr.thr_map.to(dev) if tr.thr_map is not None else thr
    h_final, info = model(tr.idx, thr=thr_arg, head=False, cap=cap)
    table = info["table"]
    ob = info.get("out_bias")
    out = torch.zeros((B, L), dtype=torch.float64 if table.dtype == torch.float64 else torch.float32, device=dev)
    if not tr.sampled_mask.any():
        return out
    mb, mt = tr.sampled_mask.nonzero(as_tuple=True)
    lp_cat = _score_hidden_logp(h_final[mb, mt], tr.idx[mb, mt + 1], tr.temp_map[mb, mt], table, ban, top_k=top_k, bias=ob)
    return out.index_put((mb, mt), lp_cat)


def replay_tokens_per_pass(model, tr, thr=0.5, top_k=0, cap=None, explore_mask=None):
    """ONE parallel `SLM.forward(deep=True)` pass returning differentiable log-probs at EVERY pass `r`
    that each sampled position ran (through `coda` via `_coda_kv` + `_coda_rows` when `c.coda > 0`) plus
    differentiable `halt` logits `stop (R, B, L)`.

    `cur` uses `top_k=top_k` (bit-exact match to `SLM.step()` rollout `old_logp` when `explore_mask is None`
    and rollout was capped to `c.max_loops`); `pass_logp` uses uniform full-softmax (`top_k=0`) across ALL
    passes `r = 0..R-1` so per-pass GRPO, per-pass KL, and PonderNet halt cost are always apples-to-apples
    and finite even when `top_k > 0`."""
    c, dev = model.c, tr.idx.device
    B, L = tr.idx.shape
    ban = make_ban(model, dev)
    ban[list(OPS)] = float("-inf")
    thr_arg = tr.thr_map.to(dev) if tr.thr_map is not None else thr
    cis = rope(0, L, c.hd, dev)
    eff_cap = c.max_loops if cap is None else min(int(cap), c.max_loops)

    try:
        out = model(
            tr.idx, thr=thr_arg, deep=True, explore=explore_mask,
            rest=(explore_mask is None), cis=cis, head=False, cap=eff_cap,
        )
    finally:
        # Clear autograd-attached caches written by `SLM.forward(deep=True)` so prelude graph never leaks in VRAM.
        if hasattr(model, "_x_pre"):
            model._x_pre = None
        if hasattr(model, "_xs_halt"):
            model._xs_halt = None

    run = Passes.read(out, c, far=None)
    h, stop, ran, coda = run.h, run.stop, run.ran, run.coda
    R = len(h)
    table = run.table if run.table is not None else model.table()
    ob = model.out_bias()
    lp_dtype = torch.float64 if table.dtype == torch.float64 else torch.float32

    if explore_mask is None:
        at = (ran.sum(0) - 1).clamp(min=0)
        held = coda[1] if c.coda else None
    else:
        if c.coda:
            held, at = model._coda_held(coda[0], coda[1], stop, ran, thr=thr_arg, where=True)
        else:
            cut = torch.logit(torch.as_tensor(thr_arg, dtype=torch.float32, device=dev))
            fire = ran & (stop > cut)
            first = fire.to(torch.uint8).argmax(0)
            at = torch.where(fire.any(0), first, (ran.sum(0) - 1).clamp(min=0))
            held = None

    cur = torch.zeros((B, L), dtype=lp_dtype, device=dev)
    pass_logp = torch.zeros((R, B, L), dtype=lp_dtype, device=dev)
    pass_mask = ran & tr.sampled_mask[None]

    if not tr.sampled_mask.any():
        return PassReplay(cur=cur, pass_logp=pass_logp, pass_mask=pass_mask, stop=stop, ran=ran, at=at)

    r_grid = torch.arange(R, device=dev)[:, None, None]
    mid_mask = pass_mask & (r_grid != at[None])
    has_mid = bool(mid_mask.any().item())

    mb, mt = tr.sampled_mask.nonzero(as_tuple=True)
    if c.coda:
        xs = coda[0]
        if has_mid:
            do_ck = torch.is_grad_enabled() and getattr(model, "coda_ckpt", False) and len(model.coda) >= 2 and not torch.compiler.is_compiling()
            if do_ck:
                use_qck = model.quick_coda_kv_ckpt is not None
                bm_c = block_mask_2chunk(held.shape[1], c.chunk, dev) if use_qck else None
                out_held, kvs = model.quick_coda_kv_ckpt(held, cis, bm_c) if use_qck else model._coda_kv_ckpt(held, cis)
            else:
                use_qck = torch.is_grad_enabled() and model.quick_coda_kv is not None
                bm_c = block_mask_2chunk(held.shape[1], c.chunk, dev) if use_qck else None
                out_held, kvs = model.quick_coda_kv(held, cis, bm_c) if use_qck else model._coda_kv(held, cis)
            h_final = model.norm(out_held)
            mr, m_b, m_t = mid_mask.nonzero(as_tuple=True)
            u_mid = xs[mr, m_b, m_t]
            h_mid = model.norm(model._coda_rows(u_mid, kvs, cis, m_b, m_t, quick=True))
        else:
            if not torch.is_grad_enabled() and model.quick_coda_eval is not None:
                out_held = model.quick_coda_eval(held, cis)
            else:
                out_held = model._coda(held, cis)
            h_final = model.norm(out_held)
            mr = m_b = m_t = h_mid = None
        h_fin_sel = h_final[mb, mt]
    else:
        h_fin_sel = h[at[mb, mt], mb, mt]
        if has_mid:
            mr, m_b, m_t = mid_mask.nonzero(as_tuple=True)
            h_mid = h[mr, m_b, m_t]
        else:
            mr = m_b = m_t = h_mid = None

    h_fin_sel = model.project_out(h_fin_sel)
    lp_fin = _score_hidden_logp(h_fin_sel, tr.idx[mb, mt + 1], tr.temp_map[mb, mt], table, ban, top_k=top_k, bias=ob)
    cur = cur.index_put((mb, mt), lp_fin)
    lp_fin_full = (
        lp_fin if top_k <= 0
        else _score_hidden_logp(h_fin_sel, tr.idx[mb, mt + 1], tr.temp_map[mb, mt], table, ban, top_k=0, bias=ob)
    )
    pass_logp = pass_logp.index_put((at[mb, mt], mb, mt), lp_fin_full)

    if has_mid:
        lp_mid = _score_hidden_logp(model.project_out(h_mid), tr.idx[m_b, m_t + 1], tr.temp_map[m_b, m_t], table, ban, top_k=0, bias=ob)
        pass_logp = pass_logp.index_put((mr, m_b, m_t), lp_mid)

    return PassReplay(cur=cur, pass_logp=pass_logp, pass_mask=pass_mask, stop=stop, ran=ran, at=at)


def _schulman_k3_kl(ref_lp, cur_lp, kl_clip=2.0):
    """C1-linearized Schulman k3 KL divergence elementwise on matching finite tensors."""
    diff = (ref_lp.to(cur_lp.dtype) - cur_lp).clamp(-10.0, 10.0)
    if kl_clip is not None and kl_clip > 0.0:
        c_kl = float(kl_clip)
        d_lo = diff.clamp(max=c_kl)
        return (torch.exp(d_lo) - d_lo - 1.0) + (math.exp(c_kl) - 1.0) * (diff - d_lo)
    return torch.exp(diff) - diff - 1.0


def grpo_think_loss(
    model, tr, thr=0.5, top_k=0, clip_eps=0.2, kl_beta=0.04, kl_clip=2.0, on_policy=True, cap=None,
    per_pass=False, pass_pg_weight=0.0, pass_kl_weight=0.0, halt_weight=0.0, halt_beta=0.02,
    explore_mask=None, defer_sync=False, pg_norm="token", clip_eps_high=None, pass_norm="local",
):
    """PPO/GRPO clipped surrogate + C1-linearized Schulman k3 KL over closed-loop rollouts.

    Every loss term normalizes by global batch denominators stored on `tr` (`n_active`, `n_sampled`,
    `n_active_rows`, `n_mp_active`, `n_mid_kl`, `win_mp_adv_sum`) when populated, falling back to local
    micro-batch denominators when `0` — guaranteeing exact micro-batch-size invariance across any `eff_micro`.

    - `pg_norm="seq"`: per-rollout length-normalized GRPO (`1 / (n_active_rows * L_b)` per token), giving
      every rollout equal total weight regardless of `<think>` length (eliminates 10-20x long-`<think>` bias).
      `pg_norm="token"` (default for legacy callers): uniform per-token normalization (`1 / n_active`).
    - `clip_eps_high`: optional DAPO Clip-Higher upper clip bound (defaults to `clip_eps`, symmetric).
    - `pass_norm="global"`: normalizes `pg_pass` by `denom` (all active tokens) and `kl_pass` by `denom_kl`
      (all sampled tokens) so sparse multi-pass intermediate tokens never amplify gradients over `pg`.
    """
    assert pg_norm in ("token", "seq"), f"unknown pg_norm {pg_norm!r}"
    assert pass_norm in ("local", "global"), f"unknown pass_norm {pass_norm!r}"
    clip_hi = float(clip_eps) if clip_eps_high is None else float(clip_eps_high)
    use_pp = bool(per_pass or pass_pg_weight > 0.0 or pass_kl_weight > 0.0 or halt_weight > 0.0)
    if use_pp:
        pr = replay_tokens_per_pass(model, tr, thr=thr, top_k=top_k, cap=cap, explore_mask=explore_mask)
        cur = pr.cur
    else:
        pr = None
        cur = replay_tokens(model, tr, thr=thr, top_k=top_k, cap=cap)

    adv_tok = tr.adv[:, None].expand_as(cur)
    active = tr.sampled_mask & (adv_tok != 0.0) & torch.isfinite(cur)
    denom = max(1, tr.n_active or int(active.sum().item()))

    if active.any():
        old = cur.detach()[active] if on_policy else tr.old_logp[active].to(cur.dtype)
        log_ratio = (cur[active] - old).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        a_act = adv_tok[active].to(cur.dtype)
        surr1 = ratio * a_act
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_hi) * a_act
        clipped = (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_hi)
        if pg_norm == "seq":
            row_lens_act = active.sum(dim=1)  # exact per-row active length (invariant to chunk trim)
            n_rows_g = max(1, tr.n_active_rows or int((row_lens_act > 0).sum().item()))
            w_tok = (1.0 / (float(n_rows_g) * row_lens_act.clamp(min=1).to(cur.dtype)))[:, None].expand_as(cur)[active]
            pg = -(torch.minimum(surr1, surr2) * w_tok).sum()
            clip_frac_t = (clipped.float() * w_tok.float()).sum()
        else:
            pg = -torch.minimum(surr1, surr2).sum() / denom
            clip_frac_t = clipped.float().sum() / denom
    else:
        pg = cur.sum() * 0.0
        clip_frac_t = cur.new_zeros((), dtype=torch.float32)

    kl = cur.new_zeros(())
    denom_kl = max(1, tr.n_sampled or int(tr.sampled_mask.sum().item()))
    if kl_beta > 0.0 and tr.ref_logp is not None and tr.sampled_mask.any():
        sm = tr.sampled_mask & torch.isfinite(cur) & torch.isfinite(tr.ref_logp)
        if sm.any():
            denom_kl = max(1, tr.n_sampled or int(sm.sum().item()))
            kl = _schulman_k3_kl(tr.ref_logp[sm], cur[sm], kl_clip=kl_clip).sum() / denom_kl

    pg_pass = cur.new_zeros(())
    kl_pass = cur.new_zeros(())
    halt_loss = cur.new_zeros(())
    multi_frac_t = cur.new_zeros((), dtype=torch.float32)
    mean_passes_t = cur.new_zeros((), dtype=torch.float32) if (defer_sync and tr.n_sampled) else cur.new_ones((), dtype=torch.float32)

    if use_pp:
        R = len(pr.pass_logp)
        r_grid = torch.arange(R, device=cur.device)[:, None, None]
        tok_passes = pr.pass_mask.sum(0)  # (B, L)
        if tr.sampled_mask.any():
            denom_s = max(1, tr.n_sampled or int(tr.sampled_mask.sum().item()))
            mean_passes_t = tok_passes[tr.sampled_mask].float().sum() / denom_s
            multi_frac_t = (tok_passes[tr.sampled_mask] >= 2).float().sum() / denom_s
        mid_mask = pr.pass_mask & (r_grid != pr.at[None])

        # 1. Per-pass auxiliary GRPO on intermediate passes (per-token normalized, global batch denominator)
        if pass_pg_weight > 0.0:
            mid_act = mid_mask & (adv_tok[None] != 0.0) & torch.isfinite(pr.pass_logp)
            if mid_act.any():
                n_mid_per_tok = mid_act.sum(0).clamp(min=1)  # (B, L)
                denom_mp = denom if pass_norm == "global" else (tr.n_mp_active if tr.n_mp_active else max(1, int((mid_act.any(0)).sum().item())))
                w_mid = (1.0 / n_mid_per_tok.to(cur.dtype))[None].expand_as(pr.pass_logp)[mid_act]
                if on_policy or tr.old_pass_logp is None:
                    old_m = pr.pass_logp.detach()[mid_act]
                else:
                    R_o = min(R, tr.old_pass_logp.shape[0])
                    old_full = pr.pass_logp.detach().clone()
                    old_full[:R_o] = tr.old_pass_logp[:R_o].to(cur.dtype)
                    old_m = old_full[mid_act]
                lr_m = (pr.pass_logp[mid_act] - old_m).clamp(-10.0, 10.0)
                rat_m = torch.exp(lr_m)
                a_m = adv_tok[None].expand_as(pr.pass_logp)[mid_act].to(cur.dtype)
                s1_m = rat_m * a_m
                s2_m = rat_m.clamp(1.0 - clip_eps, 1.0 + clip_hi) * a_m
                pg_pass = -(torch.minimum(s1_m, s2_m) * w_mid).sum() / denom_mp

        # 2. Per-pass KL anchor against frozen reference model's intermediate passes (global denominator)
        if kl_beta > 0.0 and pass_kl_weight > 0.0 and tr.ref_pass_logp is not None and tr.ref_pass_mask is not None:
            R_c = min(R, tr.ref_pass_logp.shape[0])
            mid_kl = (
                mid_mask[:R_c]
                & tr.ref_pass_mask[:R_c]
                & torch.isfinite(pr.pass_logp[:R_c])
                & torch.isfinite(tr.ref_pass_logp[:R_c])
            )
            if mid_kl.any():
                if pass_norm == "global":
                    n_mkl_per_tok = mid_kl.sum(0).clamp(min=1).to(cur.dtype)
                    w_mkl = (1.0 / n_mkl_per_tok)[None].expand_as(pr.pass_logp[:R_c])[mid_kl]
                    kl_pass = (_schulman_k3_kl(tr.ref_pass_logp[:R_c][mid_kl], pr.pass_logp[:R_c][mid_kl], kl_clip=kl_clip) * w_mkl).sum() / denom_kl
                else:
                    denom_mkl = tr.n_mid_kl if tr.n_mid_kl else max(1, int(mid_kl.sum().item()))
                    kl_pass = _schulman_k3_kl(tr.ref_pass_logp[:R_c][mid_kl], pr.pass_logp[:R_c][mid_kl], kl_clip=kl_clip).sum() / denom_mkl

        # 3. PonderNet halt supervision on winning multi-pass tokens (`adv > 0`, `passes >= 2`, global weight denom)
        if halt_weight > 0.0 and R >= 2:
            multi_win = (tok_passes >= 2) & (adv_tok > 0.0) & torch.isfinite(cur)
            if multi_win.any():
                w_raw = torch.where(multi_win, adv_tok.clamp(min=0.0).float(), 0.0)
                denom_win = float(tr.win_mp_adv_sum) if tr.win_mp_adv_sum > 0.0 else float(w_raw.sum().item())
                w_norm = w_raw / max(1e-6, denom_win)
                plp_f = pr.pass_logp.detach().float()
                cost = torch.where(torch.isfinite(plp_f), -plp_f + float(halt_beta) * r_grid.float(), 20.0).clamp(0.0, 30.0)
                halt_loss = _ponder(wide(pr.stop), cost, pr.pass_mask, w_norm).to(cur.dtype)

    total = (
        pg
        + pass_pg_weight * pg_pass
        + kl_beta * (kl + pass_kl_weight * kl_pass)
        + halt_weight * halt_loss
    )
    if defer_sync:
        return total, {
            "_tensors": torch.stack((
                pg.detach().float(),
                pg_pass.detach().float(),
                kl.detach().float(),
                kl_pass.detach().float(),
                halt_loss.detach().float(),
                clip_frac_t.detach().float(),
                multi_frac_t.detach().float(),
                mean_passes_t.detach().float(),
            )),
            "cur": cur.detach(),
            "pass_logp": None if pr is None else pr.pass_logp.detach(),
        }
    return total, {
        "pg": float(pg.detach().item()),
        "pg_pass": float(pg_pass.detach().item()),
        "kl": float(kl.detach().item()),
        "kl_pass": float(kl_pass.detach().item()),
        "halt": float(halt_loss.detach().item()),
        "clip_frac": float(clip_frac_t.detach().item()),
        "multi_frac": float(multi_frac_t.detach().item()),
        "mean_passes": float(mean_passes_t.detach().item()),
        "cur": cur.detach(),
        "pass_logp": None if pr is None else pr.pass_logp.detach(),
    }
