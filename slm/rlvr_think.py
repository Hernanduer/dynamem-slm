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
from dataclasses import dataclass
import math
from pathlib import Path
import random
import re
import time

import torch
import torch.nn.functional as F

from slm import tasks as T
from slm.harness import _compact_state, _prefill_aligned, _sel0
from slm.rlvr import _mask_topk, make_ban
from slm.tok import ASST, BOS, END, EOT, OPS, PAD, THINK, USER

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
    ch = dict(_ALL_DIR_CHOICES)
    if g not in ch:
        ch[g] = [g, g.replace("-", " ")]
    return _named_labels(ans, ch) == {g}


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


def _make_world_track_checker(prompt, gold):
    """Build an exact, order-invariant verifier for every `t_world_track` subtype (open-container Boxes + bAbI)."""
    g_raw = gold.strip()
    g_low = g_raw.lower()
    p_low = prompt.lower()
    q_sent = re.split(r"(?<=[.!?])\s+", prompt.strip())[-1].lower()

    # 1. Yes / No / Maybe / It does not say
    if g_low in ("yes", "no", "maybe", "it does not say"):
        target = "maybe" if g_low in ("maybe", "it does not say") else g_low
        return lambda ans, th, t=target: _is_clean_answer(ans) and _named_labels(ans, _WT_YN_CHOICES) == {t}

    # 2. Place answer ("in the yard", "on the table", ...)
    m_pl = re.fullmatch(r"(?:in|on|by|under)\s+the\s+([a-z]+)", g_low)
    if m_pl:
        gold_loc = m_pl.group(1)
        locs = set(re.findall(r"\b(?:in|on|by|under|to|at|from|into)\s+the\s+([a-z]+)\b", p_low))
        locs.add(gold_loc)
        # Drop any non-location object mentioned in the question itself (e.g., "where the one with the teddy is")
        q_objs = set(re.findall(r"\bthe\s+([a-z]+)\b", q_sent)) - {gold_loc}
        locs -= q_objs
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

    # 4. Colored container answer ("the brown crib", "the red basket", ...) when asked "which <container>..."
    m_cc = re.fullmatch(r"the\s+([a-z]+)\s+([a-z]+)", g_low)
    if m_cc and m_cc.group(1) in T.COLORS and re.search(r"\bwhich\b", q_sent):
        cname = m_cc.group(2)
        conts = {f"{col} {cname}" for col in re.findall(rf"\bthe\s+([a-z]+)\s+{re.escape(cname)}\b", p_low)}
        target = f"{m_cc.group(1)} {cname}"
        conts.add(target)
        ch = {c: [c, f"the {c}"] for c in conts}
        return lambda ans, th, c=ch, t=target: _is_clean_answer(ans) and _named_labels(ans, c) == {t}

    # 5. Empty container ("nothing" / "none") or multi/single item set ("the ink and the trail", "the straw")
    # Extract scenario items from prompt (`the <noun>` excluding colors, container nouns from question, and "one")
    q_words = set(re.findall(r"[a-z]+", q_sent))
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
        if after.endswith("?"):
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
    "grid_steps": 155,
    "rel_compose": 165,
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


class ThinkTaskPool:
    """100% D105-clean verifiable pool: supports `tier4`, `all`, and `general` (~75% real verifiable English
    reasoning tasks across reading MC, 2-hop HotpotQA, balanced FOLIO, LogiQA2/ReClor, ANLI/e-SNLI,
    StrategyQA/BoolQ, DROP/GSM8K, ARC/OBQA/ECQA/ScienceQA + ~25% Tier-4 & fast-path retention)."""

    def __init__(self, tok, data_root=None, mode="tier4", hard_p=0.80):
        self.tok = tok
        self.mode = mode
        self.hard_p = float(hard_p)
        root = Path(data_root) if data_root else (Path(__file__).resolve().parents[1] / "data")
        # Prefer balanced 33/33/33 FOLIO train (`folio-train-bal.txt`), fall back to `folio-train.txt`
        folio_p = root / "mix11-src" / "folio-train-bal.txt"
        if not folio_p.exists():
            folio_p = root / "mix11-src" / "folio-train.txt"
        self.folio_tr = self._load_folio(folio_p)
        self.race_mc = self._load_mc(root / "mix10b-src" / "clean-race_reading_comprehension-train.txt", limit=8000)
        self.logic_mc = (
            self._load_mc(root / "mix10b-src" / "logiqa2-train.txt", limit=6000)
            + self._load_mc(root / "mix10b-src" / "reclor-train.txt", limit=3500)
        )
        self.gsm8k = self._load_gsm8k(root / "mix10b-src" / "math_reasoning-train.txt") if mode != "tier4" else ()
        self.esnli = self._load_esnli(root / "mix10b-src" / "clean-e_snli-train.txt") if mode != "tier4" else ()
        if mode in ("general", "grounded"):
            self.read_mc = (
                self._load_mc(root / "mix10b-src" / "quail-train.txt", limit=5000, max_chars=1550)
                + self._load_mc(root / "mix10b-src" / "cosmosqa-train.txt", limit=6000, max_chars=1350)
                + self.race_mc[:5000]
            )
            if mode == "general":
                self.sci_cs_mc = (
                    self._load_mc(root / "mix10b-src" / "arc_obqa-train.txt", limit=5000, max_chars=700)
                    + self._load_mc(root / "mix10b-src" / "commonsenseqa-train.txt", limit=5000, max_chars=700)
                    + self._load_mc(root / "mix13-cot-src" / "ecqa_human_cot-train.txt", limit=5000, max_chars=700)
                    + self._load_mc(root / "mix13-cot-src" / "scienceqa_text_cot-train.txt", limit=5000, max_chars=900)
                )
            else:
                self.sci_cs_mc = ()
            self.hotpot_qa = self._load_hotpot(root / "mix13-cot-src" / "hotpot_clues_cot-train.txt", limit=12000)
            self.anli_tr = self._load_anli(root / "mix13-cot-src" / "anli_reasons_cot-train.txt", limit_per_class=4000)
            yn_paths = [root / "mix10b-src" / "clean-boolq-train.txt"]
            if mode == "general":
                yn_paths.append(root / "mix10b-src" / "strategyqa-train.txt")
            self.strategy_boolq = self._load_yes_no_balanced(yn_paths, limit_per_class=3000)
            self.drop_num = self._load_drop_int(root / "mix10b-src" / "clean-drop_numerical_reading_qa-train.txt", limit=4000)
            self.gsm8k = self.gsm8k + self._load_cot_int(root / "mix13-cot-src" / "gsm8k_socratic_cot-train.txt", limit=5000)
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
            if u and a and len(u) <= 1700 and 1 <= len(a) <= 80:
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
        if self.mode == "grounded":
            kinds, weights = [], []
            def _add(k, w, ok=True):
                if ok and w > 0:
                    kinds.append(k)
                    weights.append(w)
            # ~78% 100%-context-grounded verifiable real English reasoning tasks (zero closed-book trivia!)
            _add("read_mc", 18, bool(self.read_mc))
            _add("hotpot_qa", 16, bool(self.hotpot_qa))
            _add("logic_mc", 14, bool(self.logic_mc))
            _add("folio_tr", 11, bool(self.folio_tr))
            _add("anli_tr", 6, bool(self.anli_tr))
            _add("strategy_boolq", 6, bool(self.strategy_boolq))  # passage-backed BoolQ only
            _add("esnli", 4, bool(self.esnli))
            _add("drop_num", 4, bool(self.drop_num))
            _add("gsm8k", 3, bool(self.gsm8k))
            # ~22% Tier-4 & fast-path/chat retention
            _add("world_track", 6)
            _add("grid_steps", 5)
            _add("rules_branch", 4)
            _add("rel_compose", 3)
            _add("fast_path", 3)
            _add("word_math", 1)
            _add("meta_reset", 1)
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
        if kind == "folio_tr":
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

def _split_think_answer(gen_toks, tok):
    """Split raw generated reply tokens (without trailing EOT) into `(think_blocks, answer_str, unclosed, n_think_toks)`."""
    blocks, cur, ans = [], None, []
    for t in gen_toks:
        if t == EOT:
            break
        if cur is not None:
            if t == END:
                blocks.append(cur)
                cur = None
            elif t != THINK:
                cur.append(t)
        elif t == THINK:
            cur = []
        elif t != END and t not in OPS:
            ans.append(t)
    unclosed = cur is not None
    if unclosed:
        blocks.append(cur)
    return [tok.dec(b).strip() for b in blocks], tok.dec(ans).strip(), unclosed, sum(len(b) for b in blocks)


def _expand_state_indices(state, idx_list, dev):
    """Gather/replicate rows `idx_list` (may repeat indices) from scalar or ragged inference `state`."""
    idx_t = torch.tensor(idx_list, dtype=torch.long, device=dev)
    was_zero = (state.get("_dM_zero_ref") is state["dM"] and state["dM"]._version == 0)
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
    for k in ("kv", "dM", "key", "buf", "buf_rag", "retro_kv", "retro_buf", "retro_buf_rag",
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
        out["_dM_zero_ref"] = out["dM"]
    if state.get("near") is not None:
        nr = state["near"]
        out["near"] = [_sel0(nr[i], idx_t) for i in range(5)] + [nr[5]]
    else:
        out["near"] = None
    if state.get("deep"):
        by_old = defaultdict(list)
        for new_r, old_r in enumerate(idx_list):
            by_old[old_r].append(new_r)
        new_deep = {}
        for r, entries in state["deep"].items():
            kept_e = []
            for rows, slot, mine in entries:
                rows_l = rows.tolist()
                new_rows, src_k = [], []
                for k_i, old_r in enumerate(rows_l):
                    for nr in by_old.get(old_r, ()):
                        new_rows.append(nr)
                        src_k.append(k_i)
                if new_rows:
                    nr_t = torch.tensor(new_rows, dtype=torch.long, device=dev)
                    sk_t = torch.tensor(src_k, dtype=torch.long, device=dev)
                    s_new = slot.index_select(0, sk_t) if torch.is_tensor(slot) else slot
                    kept_e.append((nr_t, s_new, [m.index_select(0, sk_t) for m in mine]))
            if kept_e:
                new_deep[r] = kept_e
        out["deep"] = new_deep
    else:
        out["deep"] = {}
    return out


class _PrefStub:
    __slots__ = ("forced",)

    def __init__(self, toks):
        self.forced = deque(toks)


@dataclass
class ClosedTraj:
    idx: torch.Tensor           # (B, L) long (right-padded with PAD to multiple of chunk)
    sampled_mask: torch.Tensor  # (B, L) bool: position t whose next token idx[b, t+1] was policy-sampled
    temp_map: torch.Tensor      # (B, L) float32: exact sampling temp at each sampled position
    old_logp: torch.Tensor      # (B, L) float64: exact rollout log-prob at each sampled position
    adv: torch.Tensor           # (B,) float32: Dr. GRPO group-relative advantage per rollout
    rewards: torch.Tensor       # (B,) float32
    ref_logp: torch.Tensor = None  # (B, L) float32: frozen ref log-probs at sampled positions
    K: int = 1
    n_active: int = 0

    def slice_rows(self, rows):
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.idx.device)
        return ClosedTraj(
            idx=self.idx[rows],
            sampled_mask=self.sampled_mask[rows],
            temp_map=self.temp_map[rows],
            old_logp=self.old_logp[rows],
            adv=self.adv[rows],
            rewards=self.rewards[rows],
            ref_logp=None if self.ref_logp is None else self.ref_logp[rows],
            K=self.K,
            n_active=self.n_active,
        )


def _encode_prefix(problem, tok):
    pref = [BOS]
    for u_txt, a_txt in problem.prefix_turns:
        pref += [USER] + tok.enc(u_txt) + [ASST] + tok.enc(a_txt) + [EOT]
    pref += [USER] + tok.enc(problem.prompt) + [ASST]
    return pref


def _prefill_unique_prompts(model, prefs_q, thr, dev):
    """Prefill `B_q` unique prefixes (each ending in `[ASST]`) leaving ONLY `[ASST]` unstepped.
    Uses zero-copy `_prefill_aligned` whenever prompt lengths differ (and `thr == 0.5`), returning
    `(state, ord_q)` where state row `rank` corresponds to original prompt `ord_q[rank]`."""
    B_q = len(prefs_q)
    st_q = model.init_state(B_q, dev)
    uniq_lens = {len(p) for p in prefs_q}
    if B_q > 1 and len(uniq_lens) > 1 and thr == 0.5:
        stubs = [_PrefStub(p) for p in prefs_q]
        ord_q = _prefill_aligned(model, stubs, st_q, overlay=True, dev=dev, want_recent=False)
        return st_q, ord_q

    ord_q = list(range(B_q))
    if len(uniq_lens) == 1:
        L_p = len(prefs_q[0]) - 1
        if L_p > 0:
            toks_t = torch.tensor([p[:L_p] for p in prefs_q], dtype=torch.long, device=dev)
            took = model.prefill(toks_t, st_q, overlay=True) if model.c.fed_once else 0
            for j in range(took, L_p):
                model.step(toks_t[:, j], st_q, overlay=True, thr=thr, head=False)
        return st_q, ord_q

    # Rare fallback: mixed prompt lengths with non-default `thr != 0.5`
    max_p = max(len(p) for p in prefs_q) - 1
    for j in range(max_p):
        toks_j = [p[j] if j < len(p) - 1 else PAD for p in prefs_q]
        model.step(torch.tensor(toks_j, dtype=torch.long, device=dev), st_q, overlay=True, thr=thr, head=False)
    return st_q, ord_q


@torch.no_grad()
def rollout_closed_loop(
    model, problems, K=8, temp=0.75, temp_asst=None, top_k=0, thr=0.5,
    max_gen=448, max_think=384, beta_think=0.0006, max_think_pen=0.20, unclosed_pen=0.25,
    scale=False, seed=0, cast=None, explore_think=0, collect_winners=False,
):
    """Run K closed-loop rollouts per problem via aligned ragged `SLM.step()` (fp32/fp64 native, no bf16
    autocast overhead on eager `step()`), shared-prefix `[ASST]` expansion, vectorized GPU sampling, and
    active-batch compaction. When `explore_think > 0` (with `temp_asst > 0` and `K >= explore_think + 2`),
    the last `explore_think` rollouts of each prompt probe the opposite `[ASST]` mode (`THINK` if the free
    rollouts mostly skipped `<think>`, or non-`THINK` if they mostly entered `<think>`), recording the exact
    unmasked `log p_theta(t0)` so GRPO discovers both `<think>` rescue and direct latent-loop fast paths."""
    del cast  # Eager `SLM.step()` runs faster and cleaner in native dtype (fp32 on CUDA, fp64 in parity tests)
    t0 = time.time()
    c, tok = model.c, model.tok
    dev = next(model.parameters()).device
    temp_asst = temp if temp_asst is None else float(temp_asst)
    B_q = len(problems)
    B = B_q * K
    ban = make_ban(model, dev)
    ban[list(OPS)] = float("-inf")

    gen = torch.Generator(device=dev).manual_seed(int(seed))
    prefs_q = [_encode_prefix(p, tok) for p in problems]

    # Stage 1: Prefill the `B_q` unique prompts ONCE in aligned lockstep, leaving only final `[ASST]`.
    st_q, ord_q = _prefill_unique_prompts(model, prefs_q, thr, dev)
    rank_of = [0] * B_q
    for rank, orig_q in enumerate(ord_q):
        rank_of[orig_q] = rank

    # Stage 2: Run ONE batched `[ASST]` step on `B_q` rows (8x fewer deep-loop passes!), sample K first tokens.
    logits0 = model.step(torch.full((B_q,), ASST, dtype=torch.long, device=dev), st_q, overlay=True, thr=thr, head=True)
    lg_dtype = torch.float64 if logits0.dtype == torch.float64 else torch.float32
    ban_lg = ban.to(lg_dtype)
    rows_lg0 = logits0.to(lg_dtype) + ban_lg
    rank_t = torch.tensor(rank_of, dtype=torch.long, device=dev)
    rows_lg0_q = rows_lg0.index_select(0, rank_t)  # canonical prompt order 0..B_q-1

    next_tok = [PAD] * B
    next_sampled = [False] * B
    next_temp = [0.0] * B
    next_lp = [0.0] * B
    if temp_asst <= 0.0:
        tok0_q = rows_lg0_q.argmax(-1).tolist()
        for q in range(B_q):
            for k in range(K):
                next_tok[q * K + k] = tok0_q[q]
    else:
        z0 = _mask_topk(rows_lg0_q / temp_asst, top_k)
        lsm0 = F.log_softmax(z0, -1)
        tok0_qk = torch.multinomial(lsm0.exp().float(), K, replacement=True, generator=gen)  # (B_q, K)
        # Optional counterfactual `[ASST]` mode exploration on the last `n_exp` rollouts of each prompt (vectorized, 0 syncs):
        n_exp = min(max(0, int(explore_think)), max(0, K - 2))
        if n_exp > 0:
            n_free = K - n_exp
            z0_no_th = z0.clone()
            z0_no_th[:, THINK] = float("-inf")
            p0_no_th = F.softmax(z0_no_th, -1).float()
            alt_no_th = torch.multinomial(p0_no_th, n_exp, replacement=True, generator=gen)  # (B_q, n_exp)
            free_th_q = (tok0_qk[:, :n_free] == THINK).sum(dim=1)  # (B_q,)
            want_th = (free_th_q * 2 < n_free)[:, None]            # (B_q, 1)
            th_ok = torch.isfinite(lsm0[:, THINK])[:, None]        # (B_q, 1)
            th_fill = torch.full((B_q, n_exp), THINK, dtype=tok0_qk.dtype, device=dev)
            tok0_qk[:, n_free:] = torch.where(want_th, torch.where(th_ok, th_fill, tok0_qk[:, n_free:]), alt_no_th)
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

    # Expand post-`[ASST]` state from `B_q` -> `B_q * K` (zero copy when K == 1!)
    if K == 1:
        state = st_q
        active = list(ord_q)
    else:
        expand_idx = [rank_of[q] for q in range(B_q) for _ in range(K)]
        state = _expand_state_indices(st_q, expand_idx, dev)
        del st_q
        active = list(range(B))

    seqs = [list(prefs_q[i // K]) for i in range(B)]
    sampled_flags = [[False] * len(seqs[i]) for i in range(B)]
    sampled_temps = [[0.0] * len(seqs[i]) for i in range(B)]
    sampled_lps = [[0.0] * len(seqs[i]) for i in range(B)]
    done = [False] * B
    in_think = [False] * B
    think_n = [0] * B
    gen_n = [0] * B

    # Stage 3: Vectorized autoregressive decoding with automatic compaction of finished rollouts.
    for _ in range(max_gen + 1):
        alive_pos = [pos_a for pos_a, i in enumerate(active) if not done[i]]
        if not alive_pos:
            break
        n_dead = len(active) - len(alive_pos)
        do_compact = (
            (len(alive_pos) <= len(active) // 2 and len(active) >= 8)
            if dev.type == "cuda"
            else (n_dead >= 4 or (n_dead > 0 and len(alive_pos) <= len(active) // 2))
        )
        if do_compact and alive_pos:
            _compact_state(state, alive_pos, dev)
            active = [active[p] for p in alive_pos]

        step_toks = [PAD] * len(active)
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
            else:
                takers_pos.append(pos_a)
            step_toks[pos_a] = t_i
            seqs[i].append(t_i)
            sampled_flags[i].append(is_s)
            sampled_temps[i].append(tp_i)
            sampled_lps[i].append(lp_i)

        if not takers_pos:
            break

        head_arg = torch.tensor(takers_pos, dtype=torch.long, device=dev) if len(takers_pos) < len(active) else True
        logits = model.step(torch.tensor(step_toks, dtype=torch.long, device=dev), state, overlay=True, thr=thr, head=head_arg)
        rows_lg = logits.to(lg_dtype) + ban_lg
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
            tok_cpu = tok_t.to("cpu", non_blocking=True)
            lp_outs = lp_t.tolist()
            tok_outs = tok_cpu.tolist()
            for ri, pos_a in enumerate(takers_pos):
                i = active[pos_a]
                next_tok[i] = tok_outs[ri]
                next_sampled[i] = True
                next_temp[i] = float(temp)
                next_lp[i] = float(lp_outs[ri])

    # Pack sequences right-padded to a multiple of chunk (exact SLM.forward requirement)
    max_seq = max(len(s) for s in seqs)
    L = max(c.chunk, int(math.ceil(max_seq / c.chunk)) * c.chunk)
    idx = torch.full((B, L), PAD, dtype=torch.long)
    sampled_mask = torch.zeros((B, L), dtype=torch.bool)
    temp_map = torch.ones((B, L), dtype=torch.float64)
    old_logp = torch.zeros((B, L), dtype=torch.float64)

    for i in range(B):
        s = seqs[i]
        idx[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        for pos_y in range(1, len(s)):
            if sampled_flags[i][pos_y]:
                sampled_mask[i, pos_y - 1] = True
                temp_map[i, pos_y - 1] = sampled_temps[i][pos_y]
                old_logp[i, pos_y - 1] = sampled_lps[i][pos_y]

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
            th_blocks, ans_str, unclosed, th_toks = _split_think_answer(gen_toks, tok)
            used_th = bool(th_blocks)
            ok = bool(prob.check_fn(ans_str, th_blocks))
            if ok:
                pen = min(max_think_pen, beta_think * th_toks) + (unclosed_pen if unclosed else 0.0)
                r_grp[k] = max(0.05, 1.0 - pen)
            else:
                r_grp[k] = 0.0
            if collect_winners:
                grp_meta.append((ok, used_th, unclosed, th_toks, th_blocks, ans_str))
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
            for k, (ok, used_th, unclosed, th_toks, th_blocks, ans_str) in enumerate(grp_meta):
                if ok and used_th and not unclosed and 6 <= th_toks <= max_think and float(a_grp[k].item()) > 0.05:
                    cand = (float(r_grp[k].item()), -th_toks, k, th_blocks[0], ans_str, th_toks, float(a_grp[k].item()))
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
    tr = ClosedTraj(
        idx=idx.to(dev),
        sampled_mask=sampled_mask.to(dev),
        temp_map=temp_map.to(dev),
        old_logp=old_logp.to(dev),
        adv=adv.to(dev),
        rewards=rewards.to(dev),
        K=K,
        n_active=n_active,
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
        "hard_acc": st["hard_ok"] / max(1, st["hard_n"]),
        "easy_acc": st["easy_ok"] / max(1, st["easy_n"]),
        "hard_th": st["hard_th"] / max(1, st["hard_n"]),
        "easy_th": st["easy_th"] / max(1, st["easy_n"]),
        "seconds": time.time() - t0,
        "L": L,
        "per_kind": per_kind,
        "winners": winners,
    }


def replay_tokens(model, tr, thr=0.5, top_k=0, cap=None):
    """ONE parallel `SLM.forward()` pass returning differentiable log-probs at every `tr.sampled_mask` position."""
    dev = tr.idx.device
    B, L = tr.idx.shape
    ban = make_ban(model, dev)
    ban[list(OPS)] = float("-inf")

    h_final, info = model(tr.idx, thr=thr, head=False, cap=cap)
    table = info["table"]
    out = torch.zeros((B, L), dtype=torch.float32, device=dev)
    if not tr.sampled_mask.any():
        return out
    mb, mt = tr.sampled_mask.nonzero(as_tuple=True)
    y = tr.idx[mb, mt + 1]
    t_sel = tr.temp_map[mb, mt]
    h_sel = h_final[mb, mt]

    lps = []
    blk = 1024
    for s in range(0, len(mb), blk):
        lg = F.linear(h_sel[s:s + blk], table)
        z_raw = (lg if lg.dtype == torch.float64 else lg.float()) + ban.to(lg.dtype if lg.dtype == torch.float64 else torch.float32)
        z = _mask_topk(z_raw / t_sel[s:s + blk, None].to(z_raw.dtype), top_k)
        lsm = F.log_softmax(z, -1)
        lps.append(lsm.gather(1, y[s:s + blk, None])[:, 0])
    lp_cat = torch.cat(lps)
    if lp_cat.dtype == torch.float64:
        out = out.double()
    return out.index_put((mb, mt), lp_cat)


def grpo_think_loss(
    model, tr, thr=0.5, top_k=0, clip_eps=0.2, kl_beta=0.04, kl_clip=2.0, on_policy=True, cap=None,
):
    """PPO/GRPO clipped surrogate + C1-linearized Schulman k3 KL penalty over closed-loop sampled tokens."""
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
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a_act
        pg = -torch.minimum(surr1, surr2).sum() / denom
        clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
    else:
        pg = cur.sum() * 0.0
        clip_frac = 0.0

    kl = cur.new_zeros(())
    if kl_beta > 0.0 and tr.ref_logp is not None and tr.sampled_mask.any():
        sm = tr.sampled_mask & torch.isfinite(cur) & torch.isfinite(tr.ref_logp)
        if sm.any():
            diff = (tr.ref_logp[sm].to(cur.dtype) - cur[sm]).clamp(-10.0, 10.0)
            if kl_clip is not None and kl_clip > 0.0:
                c_kl = float(kl_clip)
                d_lo = diff.clamp(max=c_kl)
                k3 = (torch.exp(d_lo) - d_lo - 1.0) + (math.exp(c_kl) - 1.0) * (diff - d_lo)
            else:
                k3 = torch.exp(diff) - diff - 1.0
            kl = k3.mean()

    total = pg + kl_beta * kl
    return total, {
        "pg": float(pg.detach().item()),
        "kl": float(kl.detach().item()),
        "clip_frac": clip_frac,
        "cur": cur.detach(),
    }
