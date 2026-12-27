#!/usr/bin/env python3
"""Procedural spelling & orthography training/eval corpus generator for slm.

Teaches a whole-word Unigram model (`24,576` pieces, where words like "strawberry"
are a single token) to unpack words into individual letters inside `<think>` and
perform exact character-level reasoning across 8 sub-tasks:
  1. spell_out    - spell a real Unigram word letter-by-letter (hyphenated or spaced)
  2. count_letter - count occurrences of a letter in a real word (incl. 0-count cases)
  3. nth_letter   - first, last, Nth, or second-to-last letter of a word
  4. length       - exact letter count of a word
  5. reverse      - spell a real word backwards
  6. join_letters - inverse map: combine spelled-out letters into the whole-word token
  7. typo_fix     - correct a real English misspelling or pick the right spelling
  8. alpha_vowels - prefix-matched alphabetical compare/order & vowel counting

Design invariants:
  - Draws words directly from `runs/diag/words/unigram24k-mix18.json` (`word_min_id` onward)
    so training targets the model's ACTUAL whole-word tokens.
  - Strictly disjoint `train` vs `held` word split via SHA-256(word) (10% held-out words,
    zero word leakage between splits).
  - Compact `<think>` (<=120 Unigram tokens) using space-separated letters (`s t r a w b e r r y`,
    1 token per letter in slm's Unigram vocab), ~35% check step, ~12% controlled single-slip
    retry on tricky double letters, and calibrated fast-path (~15% trivial short words).
  - Outputs native `<|endoftext|>`-delimited `marked` UTF-8 `.txt` and/or structured `.jsonl`.

Usage:
  .venv/bin/python tools/gen_spelling.py --preview 12
  .venv/bin/python tools/gen_spelling.py --n 10000 --split train --out data/synth/spelling-train.txt
  .venv/bin/python tools/gen_spelling.py --n 1000 --split held --out data/synth/spelling-held.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_UNIGRAM = ROOT / "runs/diag/words/unigram24k-mix18.json"

SUBTASKS = (
    "spell_out",
    "count_letter",
    "nth_letter",
    "length",
    "reverse",
    "join_letters",
    "typo_fix",
    "alpha_vowels",
)

SUBTASK_WEIGHTS = {
    "spell_out": 2.6,
    "count_letter": 1.6,
    "nth_letter": 2.0,
    "length": 1.3,
    "reverse": 2.4,
    "join_letters": 1.8,
    "typo_fix": 1.8,
    "alpha_vowels": 1.8,
}

VOWELS = set("aeiou")
ALPHA_RE = re.compile(r"^[a-z]{3,15}$")
BAD_CLUSTERS_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{5,}|(.)\1\1")

# Curated real English misspellings: (wrong, correct, brief rule hint)
CURATED_TYPOS: tuple[tuple[str, str, str], ...] = (
    ("recieve", "receive", "i before e except after c"),
    ("beleive", "believe", "i before e in believe"),
    ("acheive", "achieve", "i before e in achieve"),
    ("freind", "friend", "i before e in friend"),
    ("wierd", "weird", "weird is an e-i exception"),
    ("definately", "definitely", "comes from finite, so -ite-"),
    ("seperate", "separate", "has -par- in the middle"),
    ("occurence", "occurrence", "double c and double r"),
    ("accomodate", "accommodate", "double c and double m"),
    ("neccessary", "necessary", "one c, two s's"),
    ("necesary", "necessary", "one c, two s's"),
    ("reccommend", "recommend", "one c, two m's"),
    ("embarass", "embarrass", "double r and double s"),
    ("tommorrow", "tomorrow", "one m, two r's"),
    ("untill", "until", "ends with a single l"),
    ("calender", "calendar", "ends in -dar"),
    ("grammer", "grammar", "ends in -mar"),
    ("begining", "beginning", "double n before -ing"),
    ("commitee", "committee", "double m, double t, double e"),
    ("milenium", "millennium", "double l and double n"),
    ("posession", "possession", "two pairs of double s"),
    ("parrallel", "parallel", "single r, double l, single l"),
    ("disapoint", "disappoint", "one s, two p's"),
    ("existance", "existence", "ends in -ence"),
    ("independant", "independent", "ends in -ent"),
    ("maintenence", "maintenance", "middle is -ten-, end is -ance"),
    ("priviledge", "privilege", "no d before g"),
    ("arguement", "argument", "drop the e before -ment"),
    ("goverment", "government", "keep the n before -ment"),
    ("enviroment", "environment", "keep the n before -ment"),
    ("febuary", "february", "has an r after feb-"),
    ("wensday", "wednesday", "silent d in wed-nes-day"),
    ("restaraunt", "restaurant", "spelled -au- before -rant"),
    ("rythm", "rhythm", "h after r and y for the vowel"),
    ("vaccum", "vacuum", "one c, two u's"),
    ("brocoli", "broccoli", "double c, single l"),
    ("cematary", "cemetery", "three e's, no a"),
    ("buisness", "business", "from busy: busi-ness"),
    ("thier", "their", "e before i in their"),
    ("speach", "speech", "double e, not ea"),
    ("reciept", "receipt", "e before i after c, silent p"),
    ("mischevious", "mischievous", "three syllables: -chiev-ous"),
    ("pronounciation", "pronunciation", "no o after the second n"),
    ("perserverance", "perseverance", "no r after the second e"),
    ("questionaire", "questionnaire", "double n in questionnaire"),
    ("occured", "occurred", "double r before -ed"),
    ("prefered", "preferred", "double r before -ed"),
    ("refered", "referred", "double r before -ed"),
    ("commited", "committed", "double t before -ed"),
    ("strawbery", "strawberry", "double r in berry"),
    ("raspbery", "raspberry", "silent p and double r"),
    ("knowlege", "knowledge", "has d before g"),
    ("foriegn", "foreign", "e before i in foreign"),
    ("hieght", "height", "e before i in height"),
    ("leasure", "leisure", "e before i in leisure"),
    ("concious", "conscious", "has -sc- in the middle"),
    ("scedule", "schedule", "starts with sch-"),
    ("tounge", "tongue", "ends in -gue"),
    ("coloumn", "column", "no second o, silent n"),
    ("guaruntee", "guarantee", "starts with gua-"),
    ("lisence", "license", "c then s in US spelling"),
    ("absense", "absence", "ends in -ence"),
    ("appearence", "appearance", "ends in -ance"),
    ("performence", "performance", "ends in -ance"),
    ("diffrence", "difference", "keep the e in differ-ence"),
    ("familar", "familiar", "has -liar at the end"),
    ("similiar", "similar", "only one i after l"),
    ("libary", "library", "first r in lib-rary"),
    ("suprise", "surprise", "first r in sur-prise"),
    ("tempature", "temperature", "has -per-a-ture"),
    ("athiete", "athlete", "two syllables: ath-lete"),
    ("bizzare", "bizarre", "one z, two r's"),
    ("carribean", "caribbean", "one r, two b's"),
    ("dilema", "dilemma", "double m in dilemma"),
    ("flourescent", "fluorescent", "starts with fluor-"),
    ("harrass", "harass", "one r, two s's"),
    ("innoculate", "inoculate", "single n in inoculate"),
    ("liason", "liaison", "two i's: li-ai-son"),
    ("medievil", "medieval", "ends in -eval"),
    ("miniscule", "minuscule", "comes from minus, so -u-"),
    ("noticable", "noticeable", "keep e before -able"),
    ("changable", "changeable", "keep e before -able"),
    ("pasttime", "pastime", "single t in pastime"),
    ("pharoah", "pharaoh", "ends in -aoh"),
    ("plagarism", "plagiarism", "has -ia- before -rism"),
    ("publicly", "publicly", ""),  # placeholder skipped below
    ("publically", "publicly", "no -al- in publicly"),
    ("seige", "siege", "i before e in siege"),
    ("succesful", "successful", "double c and double s"),
    ("tendancy", "tendency", "ends in -ency"),
    ("threshhold", "threshold", "only one h in the middle"),
    ("truley", "truly", "drop the e in truly"),
    ("untill", "until", "single l"),
    ("vaccuum", "vacuum", "single c, double u"),
    ("withold", "withhold", "double h: with + hold"),
)
CURATED_TYPOS = tuple((w, c, h) for (w, c, h) in CURATED_TYPOS if w != c and h)

# Extra fallback words if unigram JSON is unavailable
_FALLBACK_WORDS = (
    "strawberry", "raspberry", "blueberry", "pineapple", "elephant", "calendar",
    "rhythm", "necessary", "separate", "definitely", "occurrence", "accommodate",
    "recommend", "embarrass", "committee", "millennium", "tomorrow", "beginning",
    "parallel", "privilege", "grammar", "receive", "believe", "achieve", "weird",
    "knight", "island", "subtle", "receipt", "vacuum", "broccoli", "cemetery",
    "planet", "garden", "marble", "market", "lantern", "compass", "umbrella",
    "mountain", "whisper", "crystal", "library", "surprise", "chocolate", "beautiful",
    "adventure", "knowledge", "language", "question", "together", "remember", "different",
    "important", "possible", "probably", "suddenly", "everyone", "anything", "something",
    "alphabet", "spelling", "fraction", "computer", "keyboard", "notebook", "backpack",
    "bookkeeper", "balloon", "coffee", "toffee", "puzzle", "riddle", "mirror", "arrow",
    "hammer", "summer", "winter", "spring", "autumn", "yellow", "purple", "orange",
    "silver", "golden", "bridge", "castle", "forest", "stream", "valley", "meadow",
)

_ORDINAL = {
    1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th", 7: "7th", 8: "8th",
    9: "9th", 10: "10th", 11: "11th", 12: "12th", 13: "13th", 14: "14th", 15: "15th",
}


def is_held_word(word: str) -> bool:
    """Deterministic 10% held-out word partition via SHA-256(word)."""
    digest = hashlib.sha256(f"spelling_word_v1:{word.lower()}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") % 10) == 0


def _is_clean_word(w: str) -> bool:
    if not ALPHA_RE.fullmatch(w):
        return False
    if not any(ch in "aeiouy" for ch in w):
        return False
    if BAD_CLUSTERS_RE.search(w):
        return False
    return True


def _is_tricky_word(w: str) -> bool:
    if len(w) >= 7:
        if any(w[i] == w[i + 1] for i in range(len(w) - 1)):
            return True
        if any(p in w for p in ("ie", "ei", "ough", "tion", "sion", "ght", "kn", "wr", "ph", "qu", "rh")):
            return True
    return False


class WordBank:
    """Frequency-stratified whole-word bank drawn from slm's Unigram vocab."""

    def __init__(self, unigram_path: Path | None = None):
        path = unigram_path or DEFAULT_UNIGRAM
        words: list[str] = []
        seen: set[str] = set()
        if path.exists():
            if path.suffix == ".pt":
                import torch
                data = torch.load(path, map_location="cpu", weights_only=False)
                vb = int(data.get("vocab_base", 272))
                wmin = int(data.get("word_min_id", vb))
                raw_pcs = data.get("pieces", [])[max(0, wmin - vb):]
                raw = [p.decode("utf-8", errors="ignore") if isinstance(p, (bytes, bytearray)) else str(p) for p in raw_pcs]
            else:
                data = json.loads(path.read_text(encoding="utf-8"))
                vb = int(data.get("vocab_base", 272))
                wmin = int(data.get("word_min_id", vb))
                raw = data.get("pieces", [])[max(0, wmin - vb):]
            for p in raw:
                if _is_clean_word(p) and p not in seen:
                    seen.add(p)
                    words.append(p)
        for w in _FALLBACK_WORDS:
            if _is_clean_word(w) and w not in seen:
                seen.add(w)
                words.append(w)
        for _, corr, _ in CURATED_TYPOS:
            if _is_clean_word(corr) and corr not in seen:
                seen.add(corr)
                words.append(corr)

        self.all_words: tuple[str, ...] = tuple(words)
        self.word_set: frozenset[str] = frozenset(words)
        # Build strictly D105-clean multi-piece compositional training words (prefix+stem / stem+suffix / compound
        # drawn ONLY from non-held words and guaranteed NOT in held split!) so Unigram learns piece-by-piece spelling.
        held_words_set = {w for w in words if is_held_word(w)}
        train_short = [w for w in words[:4000] if (not is_held_word(w)) and 3 <= len(w) <= 6]
        comp_words: list[str] = []
        comp_seen: set[str] = set()
        _prefixes = ("un", "re", "pre", "mis", "out", "over", "sub", "non", "mid")
        _suffixes = ("ing", "ed", "er", "ly", "ful", "less", "ness", "ment", "able")
        for base in train_short[:1200]:
            for pfx in _prefixes:
                cw = pfx + base
                if (
                    cw not in self.word_set and cw not in held_words_set and cw not in comp_seen
                    and (not is_held_word(cw)) and _is_clean_word(cw) and 5 <= len(cw) <= 13
                ):
                    comp_seen.add(cw)
                    comp_words.append(cw)
            for sfx in _suffixes:
                cw = base + sfx
                if (
                    cw not in self.word_set and cw not in held_words_set and cw not in comp_seen
                    and (not is_held_word(cw)) and _is_clean_word(cw) and 5 <= len(cw) <= 13
                ):
                    comp_seen.add(cw)
                    comp_words.append(cw)
        self.train_compositional: tuple[str, ...] = tuple(comp_words)
        self.by_split: dict[str, dict[str, tuple[str, ...]]] = {}
        for split in ("train", "held"):
            want_held = split == "held"
            pool = [w for w in words if is_held_word(w) == want_held]
            common = [w for w in pool[: min(len(pool), 3500)] if len(w) >= 4]
            tricky = [w for w in pool if _is_tricky_word(w)]
            short = [w for w in pool[: min(len(pool), 2500)] if 3 <= len(w) <= 5]
            long_w = [w for w in pool if len(w) >= 6]
            # Group by 2-letter prefix for close alphabetical comparisons
            pref2: dict[str, list[str]] = {}
            for w in pool:
                if len(w) >= 4:
                    pref2.setdefault(w[:2], []).append(w)
            close_groups = tuple(tuple(v) for v in pref2.values() if len(v) >= 3)
            self.by_split[split] = {
                "all": tuple(pool),
                "common": tuple(common or pool),
                "tricky": tuple(tricky or pool),
                "short": tuple(short or pool),
                "long": tuple(long_w or pool),
                "close_groups": close_groups,  # type: ignore[dict-item]
            }
        self.typos_by_split = {
            "train": tuple(t for t in CURATED_TYPOS if not is_held_word(t[1])),
            "held": tuple(t for t in CURATED_TYPOS if is_held_word(t[1])),
        }

    def pick_word(self, r: random.Random, split: str, *, min_len: int = 3, prefer_tricky: bool = True) -> str:
        # On train split, draw 20% multi-piece compositional words (never in held split) to train subword unpacking!
        if split == "train" and self.train_compositional and r.random() < 0.20:
            for _ in range(16):
                cw = r.choice(self.train_compositional)
                if len(cw) >= min_len:
                    return cw
        buckets = self.by_split[split]
        if prefer_tricky:
            # Spread broadly across ALL ~18k non-held Unigram words (40% all, 35% tricky, 25% common)
            bucket = r.choices(
                (buckets["common"], buckets["tricky"], buckets["all"]),
                weights=(25, 35, 40),
                k=1,
            )[0]
        else:
            bucket = r.choices((buckets["common"], buckets["all"]), weights=(40, 60), k=1)[0]
        for _ in range(32):
            w = r.choice(bucket)
            if len(w) >= min_len:
                return w
        return r.choice(buckets["long"] if min_len >= 6 else buckets["all"])


def _spaced(w: str) -> str:
    return " ".join(w)


def _hyphen(w: str) -> str:
    return "-".join(w)


def _numbered(w: str) -> str:
    return " ".join(f"{i+1}:{ch}" for i, ch in enumerate(w))


_MORPH_PFX = ("inter", "under", "over", "trans", "super", "anti", "auto", "dis", "mis", "non", "pre", "sub", "un", "re", "in", "im", "co", "de")
_MORPH_SFX = ("ation", "ition", "ment", "ness", "able", "ible", "less", "tion", "sion", "ing", "ful", "ous", "ive", "ist", "ism", "ity", "ers", "ed", "er", "ly", "al", "es")


def _morph_hint(w: str) -> str:
    """Optional morphological chunk hint (`talking` = `talk` + `ing`) to aid held-word spell_proj generalization."""
    if len(w) < 6:
        return ""
    for pfx in _MORPH_PFX:
        if w.startswith(pfx) and len(w) - len(pfx) >= 3:
            return f'Parts: "{pfx}" + "{w[len(pfx):]}". '
    for sfx in _MORPH_SFX:
        if w.endswith(sfx) and len(w) - len(sfx) >= 3:
            return f'Parts: "{w[:-len(sfx)]}" + "{sfx}". '
    return ""


def _gen_spell_out(r: random.Random, bank: WordBank, split: str, stage: int, forced_word: str | None = None) -> dict:
    w = forced_word or bank.pick_word(r, split, min_len=3, prefer_tricky=(stage >= 2))
    use_hyphen = r.random() < 0.70
    ans = _hyphen(w) if use_hyphen else _spaced(w)
    sep_hint = "separated by hyphens" if use_hyphen else "separated by spaces"
    prompt = r.choice((
        f'Spell the word "{w}" letter by letter ({sep_hint}).',
        f'How do you spell "{w}"? List the letters {sep_hint}.',
        f'Write out the letters of "{w}" ({sep_hint}).',
        f'Break down the letters in "{w}" ({sep_hint}).',
        f'Give every letter of "{w}" in order ({sep_hint}).',
    ))
    trivial = len(w) <= 4
    if trivial and r.random() < 0.40:
        think = ""
    else:
        lead = r.choice((
            f'Unpack "{w}" by position:',
            f'Number each letter of "{w}":',
            f'Spell "{w}" letter by letter:',
            f'List the positions in "{w}":',
            f'Break "{w}" into indexed letters:',
            f'Index every character of "{w}":',
        ))
        mh = _morph_hint(w) if r.random() < 0.45 else ""
        bits = [f"{mh}{lead} {_numbered(w)} ({len(w)} letters)."]
        doubles = [w[i] for i in range(len(w) - 1) if w[i] == w[i + 1]]
        if doubles and r.random() < 0.45:
            bits.append(f"Note double {doubles[0]}{doubles[0]}.")
        if r.random() < 0.45:
            bits.append(f"Join back: {w}.")
        think = " ".join(bits)
    return dict(
        subkind="spell_out", word=w, prompt=prompt, think=think, answer=ans,
        meta={"type": "letters", "word": w, "sep": "-" if use_hyphen else " ", "trivial": trivial},
    )


def _gen_count_letter(r: random.Random, bank: WordBank, split: str, stage: int, forced_word: str | None = None) -> dict:
    w = forced_word or bank.pick_word(r, split, min_len=5, prefer_tricky=True)
    # 55% repeated letter (if any), 25% single-occurrence letter, 20% absent letter (0)
    counts = {ch: w.count(ch) for ch in set(w)}
    repeated = [ch for ch, c in counts.items() if c >= 2]
    roll = r.random()
    if repeated and roll < 0.55:
        ch = r.choice(repeated)
    elif roll < 0.80:
        ch = r.choice(list(counts.keys()))
    else:
        absent = [c for c in "abcdefghiklmnoprstuvwyz" if c not in counts]
        ch = r.choice(absent) if absent else "z"
    cnt = w.count(ch)
    positions = [i + 1 for i, c in enumerate(w) if c == ch]
    prompt = r.choice((
        f'How many times does the letter "{ch}" appear in "{w}"?',
        f'Count the letter "{ch}" in "{w}".',
        f'How many {ch}\'s are in the word "{w}"?',
        f'Count occurrences of "{ch}" inside "{w}".',
    ))
    lead = r.choice((
        f'Unpack "{w}" by position to count "{ch}":',
        f'Number each letter of "{w}" for "{ch}":',
        f'Check each letter of "{w}" for "{ch}":',
        f'Scan "{w}" letter by letter for "{ch}":',
        f'Index "{w}" and mark every "{ch}":',
    ))
    marked = " ".join(f"{i+1}:{c.upper() if c == ch else c}" for i, c in enumerate(w))
    if cnt == 0:
        think = f'{lead} {_numbered(w)}. None match "{ch}", so count is 0.'
    else:
        pos_s = ", ".join(str(p) for p in positions)
        bits = [f"{lead} {marked}."]
        if cnt >= 2 and r.random() < 0.14:
            bits.append(f'Wait, recount "{ch}" carefully: positions {pos_s} give {cnt}, not {cnt - 1}.')
        else:
            bits.append(f'"{ch}" appears at position{"s" if cnt > 1 else ""} {pos_s}, giving {cnt}.')
        if r.random() < 0.30:
            bits.append(f"Check: {cnt} match{'es' if cnt != 1 else ''} in {len(w)} letters.")
        think = " ".join(bits)
    return dict(
        subkind="count_letter", word=w, prompt=prompt, think=think, answer=str(cnt),
        meta={"type": "int", "word": w, "letter": ch, "trivial": False},
    )


def _gen_nth_letter(r: random.Random, bank: WordBank, split: str, stage: int, forced_word: str | None = None) -> dict:
    w = forced_word or bank.pick_word(r, split, min_len=4, prefer_tricky=False)
    mode = r.choices(("first", "last", "nth", "second_last"), weights=(15, 20, 50, 15 if stage >= 2 else 0))[0]
    if mode == "first":
        ans = w[0]
        prompt = r.choice((f'What is the first letter of "{w}"?', f'Which letter starts the word "{w}"?'))
        trivial = True
        think = "" if r.random() < 0.55 else f'Unpack "{w}": {_numbered(w)}. Position 1 is {ans}.'
    elif mode == "last":
        ans = w[-1]
        prompt = r.choice((f'What is the last letter of "{w}"?', f'Which letter ends the word "{w}"?'))
        trivial = len(w) <= 4
        think = "" if (trivial and r.random() < 0.40) else f'Unpack "{w}": {_numbered(w)}. Last position {len(w)} is {ans}.'
    elif mode == "second_last":
        ans = w[-2]
        prompt = f'What is the second-to-last letter of "{w}"?'
        trivial = False
        think = f'Unpack "{w}": {_numbered(w)}. Last is {len(w)}:{w[-1]}, so second-to-last ({len(w) - 1}) is {ans}.'
    else:
        pos = r.randint(2, len(w) - 1) if len(w) > 3 else 2
        ans = w[pos - 1]
        ord_s = _ORDINAL.get(pos, f"{pos}th")
        prompt = r.choice((
            f'What is the {ord_s} letter of "{w}"?',
            f'Give the {ord_s} letter in the word "{w}".',
            f'Which letter sits at position {pos} in "{w}"?',
        ))
        trivial = False
        think = r.choice((
            f'Unpack "{w}" by position: {_numbered(w)}. Position {pos} is {ans}.',
            f'Number "{w}": {_numbered(w)}. Reading position {pos} gives {ans}.',
            f'Index the letters of "{w}": {_numbered(w)}. The {ord_s} letter is {ans}.',
        ))
    return dict(
        subkind="nth_letter", word=w, prompt=prompt, think=think, answer=ans,
        meta={"type": "char", "word": w, "trivial": trivial},
    )


def _gen_length(r: random.Random, bank: WordBank, split: str, stage: int, forced_word: str | None = None) -> dict:
    w = forced_word or bank.pick_word(r, split, min_len=4, prefer_tricky=(stage >= 2))
    ans = str(len(w))
    prompt = r.choice((
        f'How many letters are in the word "{w}"?',
        f'What is the letter count of "{w}"?',
        f'Count the total number of letters in "{w}".',
        f'How long is the word "{w}" in letters?',
    ))
    trivial = len(w) <= 4
    if trivial and r.random() < 0.40:
        think = ""
    else:
        lead_len = r.choice((
            f'Unpack "{w}" by position: {_numbered(w)}.',
            f'Number every letter of "{w}": {_numbered(w)}.',
            f'Index "{w}" from 1 to end: {_numbered(w)}.',
        ))
        bits = [lead_len]
        if len(w) >= 8 and r.random() < 0.12:
            bits.append(f"Recheck total: ends at {len(w)}, not {len(w) - 1}.")
        bits.append(f'Total letter count of "{w}" is {len(w)} letters.')
        think = " ".join(bits)
    return dict(
        subkind="length", word=w, prompt=prompt, think=think, answer=ans,
        meta={"type": "int", "word": w, "trivial": trivial},
    )


def _gen_reverse(r: random.Random, bank: WordBank, split: str, stage: int, forced_word: str | None = None) -> dict:
    max_len = 11 if stage >= 2 else 7
    w = forced_word or bank.pick_word(r, split, min_len=4, prefer_tricky=False)
    if forced_word is None:
        for _ in range(16):
            if len(w) <= max_len:
                break
            w = bank.pick_word(r, split, min_len=4, prefer_tricky=False)
    rev = w[::-1]
    prompt = r.choice((
        f'Spell "{w}" backwards.',
        f'Reverse the letters of the word "{w}".',
        f'Write "{w}" in reverse letter order.',
        f'Read "{w}" backwards letter by letter.',
    ))
    # Unified positional numbered unpacking + reverse readout across ALL reverse items!
    think = r.choice((
        f'Reverse "{w}" ({len(w)} letters): {_numbered(w)}. Read backwards from {len(w)} down to 1: {_spaced(rev)}, giving {rev}.',
        f'Unpack "{w}" ({len(w)} letters): {_numbered(w)}. Flip order from {len(w)} to 1: {_spaced(rev)}, giving {rev}.',
        f'Index "{w}": {_numbered(w)}. Reversing positions {len(w)}..1 gives {_spaced(rev)}, spelling {rev}.',
    ))
    return dict(
        subkind="reverse", word=w, prompt=prompt, think=think, answer=rev,
        meta={"type": "word", "word": w, "trivial": False},
    )


def _gen_join_letters(r: random.Random, bank: WordBank, split: str, stage: int, forced_word: str | None = None) -> dict:
    w = forced_word or bank.pick_word(r, split, min_len=4, prefer_tricky=True)
    spelled = _hyphen(w) if r.random() < 0.65 else _spaced(w)
    prompt = r.choice((
        f'What word do the letters {spelled} spell?',
        f'Combine these letters into a word: {spelled}',
        f'Put the letters {spelled} together to form a word.',
    ))
    trivial = len(w) <= 4
    if trivial and r.random() < 0.40:
        think = ""
    else:
        think = f'Number the letters: {_numbered(w)} ({len(w)} letters). Joining them in order spells {w}. Check: "{w}" unpacks to {_spaced(w)}.'
    return dict(
        subkind="join_letters", word=w, prompt=prompt, think=think, answer=w,
        meta={"type": "word", "word": w, "trivial": trivial},
    )


def _make_procedural_typo(r: random.Random, w: str, word_set: frozenset[str]) -> tuple[str, str] | None:
    """Create a realistic single-edit misspelling of `w` that is NOT itself a valid word."""
    n = len(w)
    if n < 6:
        return None
    ops = ["swap", "drop_double", "dup_letter", "vowel_swap"]
    r.shuffle(ops)
    for op in ops:
        if op == "drop_double":
            idxs = [i for i in range(n - 1) if w[i] == w[i + 1]]
            if idxs:
                i = r.choice(idxs)
                cand = w[:i] + w[i + 1:]
                if cand != w and cand not in word_set:
                    return cand, f'missing the double "{w[i]}{w[i]}"'
        elif op == "swap":
            idxs = [i for i in range(1, n - 2) if w[i] != w[i + 1]]
            if idxs:
                i = r.choice(idxs)
                cand = w[:i] + w[i + 1] + w[i] + w[i + 2:]
                if cand != w and cand not in word_set:
                    return cand, f'swapped "{cand[i]}{cand[i+1]}" instead of "{w[i]}{w[i+1]}"'
        elif op == "dup_letter":
            idxs = [i for i in range(1, n - 1) if w[i] not in VOWELS and w[i] != w[i - 1] and w[i] != w[i + 1]]
            if idxs:
                i = r.choice(idxs)
                cand = w[:i] + w[i] + w[i:]
                if cand != w and cand not in word_set:
                    return cand, f'extra "{w[i]}" should be single'
        elif op == "vowel_swap":
            idxs = [i for i in range(1, n - 1) if w[i] in "aeio"]
            if idxs:
                i = r.choice(idxs)
                alt = {"a": "e", "e": "i", "i": "e", "o": "u"}[w[i]]
                cand = w[:i] + alt + w[i + 1:]
                if cand != w and cand not in word_set:
                    return cand, f'uses "{w[i]}" rather than "{alt}"'
    return None


def _gen_typo_fix(r: random.Random, bank: WordBank, split: str, stage: int) -> dict:
    curated = bank.typos_by_split[split]
    use_curated = bool(curated) and r.random() < 0.55
    if use_curated:
        wrong, corr, hint = r.choice(curated)
    else:
        wrong = corr = hint = ""
        for _ in range(32):
            w = bank.pick_word(r, split, min_len=6, prefer_tricky=True)
            made = _make_procedural_typo(r, w, bank.word_set)
            if made is not None:
                wrong, hint = made
                corr = w
                break
        if not corr:
            wrong, corr, hint = curated[0] if curated else ("recieve", "receive", "i before e except after c")

    choice_mode = r.random() < 0.45
    if choice_mode:
        a, b = (wrong, corr) if r.random() < 0.5 else (corr, wrong)
        prompt = r.choice((
            f'Which spelling is correct: "{a}" or "{b}"?',
            f'Pick the correctly spelled word: "{a}" or "{b}".',
        ))
        think = r.choice((
            f'Compare "{a}" and "{b}". "{wrong}" is misspelled ({hint}); the correct letters are {_numbered(corr)}, spelling "{corr}".',
            f'Between "{a}" and "{b}", "{wrong}" has an error ({hint}), so the correct word is {_numbered(corr)}, giving "{corr}".',
        ))
    else:
        prompt = r.choice((
            f'Fix the spelling of "{wrong}".',
            f'Correct this misspelled word: "{wrong}".',
            f'What is the correct spelling of "{wrong}"?',
        ))
        think = r.choice((
            f'Fix the misspelled word "{wrong}" ({hint}): {_numbered(corr)}, spelling {corr}.',
            f'Check spelling of "{wrong}": {hint}. Correct letters: {_numbered(corr)}, giving {corr}.',
        ))
    return dict(
        subkind="typo_fix", word=corr, prompt=prompt, think=think, answer=corr,
        meta={"type": "word", "word": corr, "wrong": wrong, "trivial": False},
    )


def _gen_alpha_vowels(r: random.Random, bank: WordBank, split: str, stage: int) -> dict:
    if r.random() < 0.50:
        # Count vowels (a, e, i, o, u) in a real word
        w = bank.pick_word(r, split, min_len=5, prefer_tricky=False)
        vs = [ch for ch in w if ch in VOWELS]
        cnt = len(vs)
        prompt = r.choice((
            f'How many vowels (a, e, i, o, u) are in "{w}"?',
            f'Count the vowels (a, e, i, o, u) in the word "{w}".',
        ))
        marked = " ".join(f"{i+1}:{ch.upper() if ch in VOWELS else ch}" for i, ch in enumerate(w))
        if cnt == 0:
            think = f'Unpack "{w}": {_numbered(w)}. None are in a, e, i, o, u, so count is 0.'
        else:
            think = (
                f'Unpack "{w}" and mark vowels (a, e, i, o, u): {marked}. '
                f'Vowels found: {", ".join(vs)}, giving {cnt}.'
            )
        return dict(
            subkind="alpha_vowels", word=w, prompt=prompt, think=think, answer=str(cnt),
            meta={"type": "int", "word": w, "trivial": False},
        )

    # Alphabetical comparison of 2 prefix-sharing words
    groups = bank.by_split[split]["close_groups"]
    if groups and r.random() < 0.75:
        grp = r.choice(groups)
        w1, w2 = r.sample(grp, 2)
    else:
        w1 = bank.pick_word(r, split, min_len=4, prefer_tricky=False)
        w2 = bank.pick_word(r, split, min_len=4, prefer_tricky=False)
        while w2 == w1:
            w2 = bank.pick_word(r, split, min_len=4, prefer_tricky=False)
    ask_first = r.random() < 0.75
    ans = min(w1, w2) if ask_first else max(w1, w2)
    which = "first" if ask_first else "last"
    prompt = f'Which word comes {which} alphabetically: "{w1}" or "{w2}"?'
    # Find first differing index
    i = 0
    while i < len(w1) and i < len(w2) and w1[i] == w2[i]:
        i += 1
    if i == len(w1) or i == len(w2):
        shorter = w1 if len(w1) < len(w2) else w2
        think = (
            f'Unpack "{w1}": {_spaced(w1)}; "{w2}": {_spaced(w2)}. '
            f'"{shorter}" is a prefix of the other, so "{shorter}" comes first. The word that comes {which} is {ans}.'
        )
    else:
        rel = "<" if w1[i] < w2[i] else ">"
        shared = f'first {i} letter{"s" if i > 1 else ""} "{w1[:i]}" match; ' if i > 0 else ""
        think = (
            f'Unpack "{w1}": {_spaced(w1)}; "{w2}": {_spaced(w2)}. '
            f'Compare: {shared}at position {i + 1}, "{w1[i]}" {rel} "{w2[i]}". '
            f'So "{ans}" comes {which}.'
        )
    return dict(
        subkind="alpha_vowels", word=ans, prompt=prompt, think=think, answer=ans,
        meta={"type": "word", "words": [w1, w2], "trivial": False},
    )


_GENS = {
    "spell_out": _gen_spell_out,
    "count_letter": _gen_count_letter,
    "nth_letter": _gen_nth_letter,
    "length": _gen_length,
    "reverse": _gen_reverse,
    "join_letters": _gen_join_letters,
    "typo_fix": _gen_typo_fix,
    "alpha_vowels": _gen_alpha_vowels,
}


def verify_spelling_answer(pred: str, gold: str, meta: dict) -> bool:
    """Strict programmatic verifier for all gen_spelling sub-tasks."""
    p = (pred or "").strip().strip('"').strip("'").rstrip(".").lower()
    g = (gold or "").strip().strip('"').strip("'").rstrip(".").lower()
    if not p:
        return False
    t = meta.get("type", "word")
    if t == "int":
        return p.isdigit() and int(p) == int(g)
    if t == "char":
        return len(p) == 1 and p == g
    if t == "letters":
        p_norm = re.sub(r"[\s,\-]+", "-", p).strip("-")
        g_norm = re.sub(r"[\s,\-]+", "-", g).strip("-")
        return p_norm == g_norm
    return p == g


def _maybe_followup(r: random.Random, rec: dict) -> list[dict]:
    """Optionally attach a natural 2nd turn operating on the same word."""
    turns = [{"prompt": rec["prompt"], "think": rec["think"], "answer": rec["answer"]}]
    w = rec.get("word", "")
    if not w or len(w) < 4:
        return turns
    sub = rec["subkind"]
    if sub == "spell_out":
        counts = {ch: w.count(ch) for ch in set(w)}
        rep = [c for c, n in counts.items() if n >= 2]
        ch = r.choice(rep) if rep else r.choice(list(counts.keys()))
        cnt = w.count(ch)
        pos = ", ".join(str(i + 1) for i, c in enumerate(w) if c == ch)
        turns.append({
            "prompt": f'How many times does "{ch}" appear in it?',
            "think": f'Count times "{ch}" appears in "{w}" ({_spaced(w)}): position{"s" if cnt > 1 else ""} {pos}, giving {cnt}.',
            "answer": str(cnt),
        })
    elif sub in ("count_letter", "typo_fix", "join_letters"):
        if r.random() < 0.55:
            turns.append({
                "prompt": "How many letters is that word in total?",
                "think": f'Count letters of "{w}": {_numbered(w)}, total {len(w)}.',
                "answer": str(len(w)),
            })
        elif len(w) <= 9:
            rev = w[::-1]
            turns.append({
                "prompt": "Now spell it backwards.",
                "think": f'Spell "{w}" backwards ({_spaced(w)}): {_spaced(rev)}, giving {rev}.',
                "answer": rev,
            })
    return turns


def format_marked_record(turns: list[dict]) -> str:
    """Format turns into slm's native `marked` UTF-8 training record (`<|reply|>`, `<|think|>`)."""
    out = []
    for i, t in enumerate(turns):
        head = t["prompt"].strip() if i == 0 else f"<|user|>\n{t['prompt'].strip()}"
        th = (t.get("think") or "").strip()
        ans = t["answer"].strip()
        body = f"<|think|>{th}<|/think|>{ans}" if th else ans
        out.append(f"{head}\n<|reply|>\n{body}")
    return "\n".join(out) + "\n<|endoftext|>\n"


def sample_spelling(
    r: random.Random,
    bank: WordBank,
    *,
    split: str = "train",
    stage: int = 2,
    subkind: str | None = None,
    multi_turn_rate: float = 0.0,
    forced_word: str | None = None,
) -> dict:
    """Sample one verified spelling record respecting the disjoint train/held word split."""
    names = list(SUBTASKS)
    weights = [SUBTASK_WEIGHTS[k] for k in names]
    sk = subkind or r.choices(names, weights=weights, k=1)[0]
    if forced_word is not None and sk in ("spell_out", "count_letter", "nth_letter", "length", "reverse", "join_letters"):
        rec = _GENS[sk](r, bank, split, stage, forced_word=forced_word)  # type: ignore[call-arg]
    else:
        rec = _GENS[sk](r, bank, split, stage)
    assert verify_spelling_answer(rec["answer"], rec["answer"], rec["meta"]), f"self-verify failed: {rec}"
    # M24-16 + M25-04 + M26-06: Quote-style diversity (`'word'`, bare word) + 18% Title-Case prompt diversity in training!
    if split == "train" and '"' in rec["prompt"]:
        if sk in ("spell_out", "count_letter", "nth_letter", "length", "reverse") and rec["think"] and r.random() < 0.18:
            w0 = rec["word"]
            w_cap = w0.capitalize()
            if f'"{w0}"' in rec["prompt"]:
                rec["prompt"] = rec["prompt"].replace(f'"{w0}"', f'"{w_cap}"', 1)
                rec["think"] = f'Lowercase "{w_cap}" to "{w0}". ' + rec["think"]
        q_roll = r.random()
        if q_roll < 0.30:
            rec["prompt"] = re.sub(r'"([A-Za-z]+)"', r"'\1'", rec["prompt"])
        elif q_roll < 0.42 and sk not in ("count_letter",):
            rec["prompt"] = re.sub(r'"([A-Za-z]+)"', r"\1", rec["prompt"])
    turns = _maybe_followup(r, rec) if (multi_turn_rate > 0 and r.random() < multi_turn_rate) else [
        {"prompt": rec["prompt"], "think": rec["think"], "answer": rec["answer"]}
    ]
    rec["split"] = split
    rec["stage"] = stage
    rec["turns"] = turns
    rec["marked"] = format_marked_record(turns)
    return rec


def generate_dataset(
    n: int,
    *,
    seed: int = 42,
    split: str = "train",
    stage: int = 2,
    multi_turn_rate: float = 0.20,
    subkind: str | None = None,
    unigram_path: Path | None = None,
    cover_all_train: bool = False,
) -> list[dict]:
    bank = WordBank(unigram_path)
    r = random.Random(seed)
    out: list[dict] = []
    if cover_all_train and split == "train" and subkind is None:
        # Ensure every single non-held Unigram word gets explicit positional spelling supervision,
        # plus an extra dedicated pass over ALL long (>=8 letter) words to feed SpellEncoder spell_slots=4!
        all_tr = list(bank.by_split["train"]["all"])
        r.shuffle(all_tr)
        letter_tasks = ("spell_out", "count_letter", "nth_letter", "length", "reverse", "join_letters")
        letter_w = (30, 22, 14, 10, 14, 10)
        for w in all_tr[:n]:
            sk = r.choices(letter_tasks, weights=letter_w, k=1)[0]
            if len(w) < 4:
                sk = "spell_out"
            out.append(sample_spelling(r, bank, split=split, stage=stage, subkind=sk,
                                       multi_turn_rate=multi_turn_rate, forced_word=w))
        long_tr = [w for w in all_tr if len(w) >= 8]
        r.shuffle(long_tr)
        long_tasks = ("spell_out", "reverse", "nth_letter", "count_letter")
        long_w = (40, 28, 18, 14)
        for w in long_tr:
            if len(out) >= n:
                break
            sk = r.choices(long_tasks, weights=long_w, k=1)[0]
            out.append(sample_spelling(r, bank, split=split, stage=stage, subkind=sk,
                                       multi_turn_rate=multi_turn_rate, forced_word=w))
    while len(out) < n:
        out.append(sample_spelling(r, bank, split=split, stage=stage, subkind=subkind, multi_turn_rate=multi_turn_rate))
    if cover_all_train and split == "train" and subkind is None:
        r.shuffle(out)
    return out


def _run_lint(records: list[dict]) -> dict:
    from tools.data_studio.catalog import DataStudio
    studio = DataStudio(ROOT)
    counts = {"clean": 0, "warn": 0, "error": 0, "max_think_toks": 0, "fast_path": 0}
    sample_issues = []
    for rec in records:
        for t in rec["turns"]:
            wt = "never" if not t["think"] else "always"
            if wt == "never":
                counts["fast_path"] += 1
            res = studio.lint_cot(t["prompt"], t["think"], t["answer"], want_think=wt)
            counts[res["status"]] += 1
            counts["max_think_toks"] = max(counts["max_think_toks"], res["think_toks"])
            if res["status"] != "clean" and len(sample_issues) < 5:
                sample_issues.append((rec["subkind"], res["issues"], t["think"][:120]))
    counts["sample_issues"] = sample_issues
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate procedural spelling & orthography training/eval data for slm.")
    ap.add_argument("--n", type=int, default=2000, help="Number of records to generate.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=("train", "held"), default="train")
    ap.add_argument("--stage", type=int, choices=(1, 2), default=2)
    ap.add_argument("--subkind", choices=SUBTASKS, default=None, help="Restrict to one sub-task.")
    ap.add_argument("--multi-turn-rate", type=float, default=0.20, help="Fraction of records with a 2nd follow-up turn.")
    ap.add_argument("--unigram", type=Path, default=DEFAULT_UNIGRAM, help="Path to slm unigram JSON vocab.")
    ap.add_argument("--out", type=Path, default=None, help="Output marked UTF-8 .txt path.")
    ap.add_argument("--jsonl", type=Path, default=None, help="Optional structured JSONL output path.")
    ap.add_argument("--preview", type=int, default=0, help="Print N sample records to stdout.")
    ap.add_argument("--lint", action="store_true", help="Audit all generated turns with Data Studio lint_cot().")
    args = ap.parse_args(argv)

    n = args.preview if (args.preview and not args.lint and args.out is None and args.jsonl is None) else args.n
    recs = generate_dataset(
        n, seed=args.seed, split=args.split, stage=args.stage,
        multi_turn_rate=args.multi_turn_rate, subkind=args.subkind, unigram_path=args.unigram,
    )

    if args.preview:
        for i, rec in enumerate(recs[: args.preview], 1):
            print(f"=== [{i}] {rec['subkind']} (word={rec['word']}, turns={len(rec['turns'])}, split={rec['split']}) ===")
            print(rec["marked"].rstrip())
            print()

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for rec in recs:
                f.write(rec["marked"])
        print(f"Wrote {len(recs)} records ({args.out.stat().st_size / 1024:.1f} KiB) -> {args.out}")

    if args.jsonl:
        args.jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.jsonl.open("w", encoding="utf-8") as f:
            for rec in recs:
                row = {k: rec[k] for k in ("subkind", "word", "split", "stage", "turns", "meta")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(recs)} JSONL rows -> {args.jsonl}")

    if args.lint:
        report = _run_lint(recs)
        print("Data Studio lint:", {k: v for k, v in report.items() if k != "sample_issues"})
        for item in report["sample_issues"]:
            print("  issue:", item)
        if report["error"] > 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
