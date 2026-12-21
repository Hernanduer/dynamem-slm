#!/usr/bin/env python3
"""Deterministic, zero-LLM injector adding grounded `<|load|>` + `<|sheet|>` (real `dM` loading) to QA/chat corpora.

Rewrites closed-book factual QA turns (e.g., StrategyQA, Alpaca, SmolChat, Dolly, OASST1/2, SciQ, QASC, ScienceQA,
Arena, NoRobots) AND optionally passage-in-prompt QA (HotpotQA / Hotpot-clues / passaged Dolly & SciQ) into:

  <|think|>Need facts on X -> load x_slug.<|/think|>
  <|load|>x_slug<|res|>ok[: short lead]<|/res|><|sheet|>grounded article body<|/sheet|>
  <|think|>After loading x_slug, [existing clean rationale or compact note]<|/think|>
  <original gold answer>

Key safeguards:
  - ZERO LLM calls: reuses existing `<|think|>` / rationale text (stripping "Okay, the user is asking..." fluff).
  - Strict grounding verification: closed-book Wiki hits are accepted ONLY when the retrieved Wikipedia article
    from `data/wiki/local_wiki.sqlite` genuinely overlaps with the gold answer/rationale (`>= 2` rare content words
    or an exact answer number/proper noun), eliminating false-positive `<load>` calls.
  - Anti-shortcut `<|res|>`: uses `ok: <lead>` only when the gold answer is NOT already verbatim in `<lead>` (or for
    multi-sentence explanatory answers where the body adds the real detail); otherwise bare `ok` so `dM` must be read.
  - Non-factual / creative / coding / conversational turns pass through 100% untouched.

Usage:
    # Preview conversions without writing any file:
    .venv/bin/python tools/inject_dm_loads.py data/mix18/train/strategyqa-train.txt --dry-run --preview 5

    # Convert a file into data/mix21/train/:
    .venv/bin/python tools/inject_dm_loads.py data/mix19/train/alpaca_cleaned_unified-train.txt \
        --out data/mix21/train/alpaca_dm_loaded-train.txt
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

from slm.sheet_loads import clean_slug
from slm.wiki import LocalWikiIndex, clean_ascii, extract_lead, is_stopword_query


_STOP = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "into", "are", "was", "were", "have", "has", "had",
    "not", "but", "all", "can", "will", "then", "than", "what", "which", "who", "whom", "whose", "where",
    "when", "why", "how", "does", "did", "done", "true", "false", "yes", "no", "about", "there", "their",
    "they", "them", "she", "her", "his", "him", "its", "our", "your", "you", "one", "two", "three", "four",
    "five", "only", "also", "some", "any", "each", "more", "most", "very", "just", "would", "could", "should",
    "being", "been", "say", "says", "said", "tell", "know", "give", "make", "made", "take", "took", "used",
    "using", "use", "like", "many", "much", "such", "other", "another", "between", "through", "during", "after",
    "before", "under", "over", "above", "below", "because", "while", "since", "until", "both", "either", "neither",
    "first", "second", "third", "new", "old", "good", "best", "well", "part", "time", "year", "years", "people",
    "world", "country", "city", "state", "place", "thing", "things", "way", "ways", "fact", "facts", "question",
    "answer", "explain", "describe", "short", "brief", "simple", "example", "examples", "write", "list",
    "important", "main", "major", "different", "similar", "common", "known", "called", "named", "often",
    "usually", "however", "therefore", "although", "including", "include", "includes", "based", "related",
    "format", "formats", "prediction", "predictions", "author", "authors", "simulation", "simulations",
    "purpose", "role", "roles", "effect", "effects", "difference", "differences", "reason", "reasons",
    "benefit", "benefits", "method", "methods", "process", "processes", "system", "systems", "model",
    "models", "type", "types", "kind", "kinds", "step", "steps", "idea", "ideas", "history", "overview",
    "summary", "introduction", "meaning", "definition", "problem", "problems", "solution", "solutions",
    "change", "changes", "trend", "trends", "future", "result", "results", "impact", "data", "information",
    "concept", "theory", "function", "feature", "features", "factor", "factors", "value", "values",
    "potential", "possible", "specific", "general", "current", "modern", "various", "certain", "natural",
    "human", "person", "group", "number", "level", "point", "order", "form", "case", "work", "life",
    "book", "song", "film", "movie", "lyrics", "verse", "word", "words", "term", "name", "title", "line",
    "sentence", "sentences", "paragraph", "paragraphs", "clause", "phrase", "phrases", "essay", "article", "story", "stories",
    "environment", "employee", "employees", "employer", "company", "companies", "business", "customer", "customers",
    "student", "students", "teacher", "teachers", "worker", "workers", "manager", "leader", "leaders", "team",
    "society", "culture", "community", "family", "friend", "friends", "health", "language", "education",
    "communication", "management", "marketing", "service", "services", "product", "products", "project", "projects",
    "skill", "skills", "experience", "success", "challenge", "challenges", "strategy", "decision", "decisions",
    "opinion", "advice", "activity", "activities", "habit", "habits", "goal", "goals", "task", "tasks",
    "option", "options", "choice", "choices", "list", "table", "chart", "item", "items", "object", "objects",
    "person", "individual", "member", "user", "client", "reader", "writer", "speaker", "audience",
    "morning", "evening", "night", "today", "tomorrow", "yesterday", "month", "week", "hour", "minute", "second",
})
_GENERIC_SLUGS = frozenset({
    "population", "algorithm", "pronoun", "noun", "verb", "adjective", "adverb", "conjunction",
    "preposition", "grammar", "punctuation", "sentence", "paragraph", "set", "number", "integer",
    "cooking", "food", "music", "musical_instrument", "instrument", "color", "shape", "size",
    "time", "date", "money", "profession", "job", "work", "exercise", "diet", "sleep",
    "happiness", "love", "friendship", "education", "business", "marketing", "leadership",
    "management", "technology", "internet", "computer", "software", "language", "writing",
    "reading", "story", "poem", "art", "sport", "game", "weather", "climate", "nature",
    "animal", "plant", "tree", "flower", "fruit", "vegetable", "human", "person", "child",
    "family", "school", "government", "law", "economy", "bank", "market", "country", "city",
    "town", "village", "building", "house", "room", "car", "road", "book", "film", "movie",
    "song", "letter", "word", "text", "string", "list", "table", "chart", "graph", "data",
    "information", "system", "process", "method", "model", "theory", "concept", "science",
    "science", "history", "geography", "mathematics", "math", "english", "question", "answer",
    "problem", "solution", "example", "idea", "fact", "truth", "reason", "effect", "cause",
    "change", "energy", "force", "power", "life", "death", "health", "medicine", "disease",
    "body", "holiday", "light", "sound", "space", "world", "earth", "fire", "air", "bubble",
    "head", "tail", "hand", "foot", "eye", "face", "coin", "dice", "card", "season", "literacy",
})
_DISAMBIG_LEAD_RE = re.compile(r"\b(?:may refer to|all have many meanings|can refer to|is the name of several)\b", re.I)

_FACT_Q_CI_RE = re.compile(
    r"(?:^|\b)(?:who\s+(?:is|was|were|wrote|invented|discovered|founded|painted|directed|created|won|led|built|composed|developed)|"
    r"what\s+(?:is|was|are|were)\s+(?:the\s+)?(?:capital|population|currency|largest|tallest|longest|highest|deepest|oldest|smallest|fastest|meaning|definition|chemical|symbol|formula|history|origin|function|purpose|cause|boiling|melting|atomic|speed|difference\s+between|relevance\s+of|role\s+of|living\s+conditions|main\s+cause|significance\s+of|primary\s+function|benefits\s+of|causes\s+of|effects\s+of|properties\s+of|characteristics\s+of|types\s+of)|"
    r"what\s+(?:caused|causes|happened\s+(?:in|at|during|to))|"
    r"what\s+year\s+(?:was|did|were)|in\s+what\s+year|when\s+(?:was|did|were)|"
    r"where\s+(?:is|was|are|were)\s+(?:the\s+)?[a-z]+|"
    r"which\s+(?:country|city|planet|element|river|mountain|ocean|continent|scientist|author|president|king|queen|war|year|organ|part|process|gas|metal|african|european|asian|american)|"
    r"tell\s+me\s+about\s+|"
    r"compare\s+(?:and\s+contrast\s+)?(?:the\s+)?[a-z]+|"
    r"explain\s+(?:how\s+|what\s+|why\s+|the\s+(?:history|concept|theory|process|law|science|meaning|origin|mechanism|principle|difference|role|significance)\s+of\b)|"
    r"describe\s+(?:the\s+)?(?:history|process|life|origin|structure|function|anatomy|habitat|significance|characteristics|role)\s+of\b|"
    r"how\s+(?:does|do|did)\s+(?:a\s+|an\s+|the\s+)?[a-z]{4,}\s+(?:work|form|occur|happen|affect|cause|produce|function|reproduce|evolve|differ)|"
    r"can\s+(?:a|an|the)?\s*[a-z]+\s+(?:live|survive|eat|fly|grow|cause))",
    re.I,
)
# Case-sensitive proper-noun factual questions (NO re.I, so lowercase "is a / are the" never false-triggers!)
_FACT_Q_CS_RE = re.compile(
    r"(?:^|[.?!]\s+)(?:(?:What|Who|Where|When)\s+(?:is|was|are|were)\s+(?:a\s+|an\s+|the\s+)?[A-Z][a-z]+|"
    r"(?:Is|Are|Was|Were|Did|Does)\s+(?:the\s+)?[A-Z][a-z]{2,})"
)

# Prompts that should NEVER fire `<load>` (creative writing, coding, pure formatting/translation/roleplay/advice/grammar/puzzles)
_NON_FACT_RE = re.compile(
    r"\b(?:write\s+a\s+(?:poem|story|song|haiku|essay|email|letter|script|code|function|python|sql|javascript|paragraph|dialogue|blog|tweet|review|speech|cover\s+letter)|"
    r"imagine\s+you|pretend\s+you|act\s+as\s+a|roleplay|rewrite\s+the\s+following|paraphrase|"
    r"translate\s+(?:this|the\s+following)|summarize\s+the\s+following|fix\s+the\s+grammar|"
    r"edit\s+the\s+(?:sentence|paragraph|text|following)|proofread|grammatically\s+correct|"
    r"brainstorm|create\s+a\s+(?:menu|slogan|tagline|story|joke|riddle|dialogue|list\s+of\s+ideas|workout|schedule|plan|recipe|dataset|data\s+set|table)|"
    r"write\s+a\s+fictional\s+|design\s+a\s+(?:product|logo|poster|campaign|app|website|game)|"
    r"(?:must|should|need\s+to)\s+(?:include|contain|use)\s+(?:the\s+)?(?:word|words|phrase|phrases|keyword)|"
    r"your\s+(?:response|answer|explanation|output|reply)\s+(?:must|should)|in\s+no\s+more\s+than\s+\d+\s+sentences|"
    r"without\s+using\s+the\s+(?:word|words|phrase|phrases)|include\s+keywords?\s+from|format\s+your\s+response|"
    r"each\s+(?:sentence|paragraph|section)\s+(?:must|should)\s+(?:contain|be\s+no\s+more)|"
    r"includes?\s+(?:the\s+)?(?:word|words|phrase|phrases)\s+[\"'\u201c]|at\s+least\s+\d+\s+times|"
    r"use\s+metaphors\s+to|grow\s+an\s+audience|fair\s+coin|probability\s+of\s+a\s+(?:fair\s+)?(?:coin|die|dice)|"
    r"explain\s+why\s+it\s+is\s+important|why\s+is\s+it\s+important\s+to|tips\s+for|how\s+can\s+(?:i|you)\s+(?:improve|be\s+a\s+better|stay|manage|reduce|increase|grow|build)|"
    r"give\s+(?:me\s+)?(?:some\s+)?(?:advice|tips|suggestions|ideas)\s+(?:on|for)|"
    r"(?:subordinating|coordinating)\s+conjunction|part\s+of\s+speech|passive\s+voice|active\s+voice|correct\s+the\s+(?:sentence|grammar)|"
    r"least\s+like\s+the\s+others|odd\s+one\s+out|divisible\s+by|inverse\s+question|"
    r"(?:sort|arrange|reverse|classify|categorize|convert|rank|order)\s+the\s+following|"
    r"given\s+(?:a\s+list|an\s+array|the\s+following\s+(?:list|set|numbers|sentence|text|data))|"
    r"count\s+the\s+number\s+of|calculate\s+the\s+(?:sum|average|mean|median|area|perimeter|volume|total|percentage))\b",
    re.I,
)

_META_OPENER_RE = re.compile(
    r"^(?:okay,?\s*)?(?:(?:the\s+)?user\s+(?:is\s+(?:asking|wanting)|wants|asks|asked)|"
    r"the\s+(?:question|task|prompt)\s+(?:asks|wants|is\s+asking)|"
    r"this\s+(?:question|task|prompt)\s+(?:asks|is\s+asking))\s+(?:(?![.?!](?:\s|$)).){0,160}[.?!](?:\s+|$)",
    re.I,
)

_PROPER_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9'-]+(?:\s+(?:(?:of|the|and|in|for|de|von)\s+)*[A-Z][A-Za-z0-9'-]+){0,3})\b"
)
# Allow American English punctuation inside closing quotes, e.g. `"market failure," "externalities,"`
_QUOTED_RE = re.compile(r'["\'\u201c\u2018]([A-Za-z0-9][A-Za-z0-9 \'-]{2,42}?)[,.;:!?]?["\'\u201d\u2019]')
_LIST_INTRO_RE = re.compile(
    r"(?:(?:terms|concepts|topics|ideas|words|principles|phenomena|processes|methods|types)\s+(?:like|such\s+as|including)\s+|"
    r"(?:explain|define|describe|compare(?:\s+and\s+contrast)?|what\s+(?:are|is\s+meant\s+by))\s+(?:the\s+(?:concepts|terms|differences\s+between|meaning)\s+of\s+)?)"
    r"([^?.!\n]{8,180})",
    re.I,
)
_TAIL_TOPIC_RE = re.compile(
    r"(?:what\s+(?:is|was|are|were)\s+(?:the\s+)?(?:purpose\s+of\s+|history\s+of\s+|capital\s+of\s+|meaning\s+of\s+|definition\s+of\s+|relevance\s+of\s+(?:the\s+term\s+)?)?(?:a\s+|an\s+|the\s+)?|"
    r"tell\s+me\s+about\s+(?:the\s+)?|who\s+(?:is|was)\s+(?:the\s+)?|"
    r"explain\s+(?:the\s+)?(?:concept\s+of\s+|theory\s+of\s+|process\s+of\s+)?(?:a\s+|an\s+|the\s+)?|"
    r"about\s+(?:the\s+)?)"
    r"([A-Za-z0-9][A-Za-z0-9' -]{2,38}?)(?:\?|\.|\s+in\s+|\s+from\s+|\s+and\s+|\s+or\s+|\s+to\s+|\s+for\s+|,|$)",
    re.I,
)
_CONTENT_WORD_RE = re.compile(r"[a-zA-Z]{4,}|\d{3,4}")


def _has_inline_passage(u: str) -> bool:
    lines = [ln.strip() for ln in u.splitlines() if ln.strip()]
    if len(lines) >= 2 and sum(len(x) for x in lines[:-1]) >= 180:
        return True
    if len(u) >= 360 and ("\n" in u or u.count(".") >= 3):
        return True
    return False


def _content_tokens(text: str) -> set[str]:
    return {w.lower() for w in _CONTENT_WORD_RE.findall(text) if w.lower() not in _STOP}


_COMPOUND_HEADS = frozenset({
    "theory", "law", "effect", "system", "war", "tower", "city", "ocean", "sea", "river",
    "mountain", "island", "empire", "revolution", "recession", "depression", "algorithm",
    "sort", "search", "tree", "graph", "model", "learning", "network", "protocol", "engine",
    "cycle", "chain", "wave", "ray", "field", "force", "cell", "acid", "gas", "metal",
    "syndrome", "disease", "disorder", "virus", "vaccine", "treaty", "act", "code", "rule",
    "principle", "paradox", "theorem", "equation", "formula", "constant", "unit", "scale",
    "test", "index", "method", "process", "reaction", "bond", "layer", "zone", "belt",
    "stream", "current", "drift", "shift", "era", "age", "period", "dynasty", "kingdom",
    "republic", "union", "league", "organization", "agency", "court", "bank", "party",
    "change", "warming", "pollution", "energy", "computing", "intelligence", "networks",
    "regression", "selection", "immunity", "diversity", "capitalism", "socialism", "democracy",
})


def _extract_list_items(prompt: str) -> list[str]:
    """Detect explicit multi-term lists in a prompt (2..5 items), e.g.:
      - quoted lists: `"market failure," "externalities," "welfare loss," and "allocative efficiency."`
      - comma+and lists: `Define inflation, deflation, and stagflation.`
    Returns clean ordered items (empty list if prompt is not a multi-term list)."""
    # 1) Explicit quoted list (>= 2 distinct non-stop quoted phrases)
    q_items: list[str] = []
    q_seen: set[str] = set()
    for m in _QUOTED_RE.finditer(prompt[:320]):
        s = m.group(1).strip(" ?!.,;:\"'()[]")
        s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I).strip()
        k = s.lower()
        if 3 <= len(s) <= 42 and len(s.split()) <= 5 and k not in q_seen and k not in _STOP and not is_stopword_query(s):
            q_seen.add(k)
            q_items.append(s)
    if len(q_items) >= 2:
        return q_items[:4]

    # 2) Unquoted comma+and list after a list-introducing verb/phrase (at least 3 items, e.g. "A, B, and C")
    m_in = _LIST_INTRO_RE.search(prompt[:260])
    if m_in:
        seg = m_in.group(1)
        if "," in seg and re.search(r",\s*(?:and|or)\s+", seg, re.I):
            raw_parts = re.split(r",\s*(?:and|or)\s+|,\s*", seg, flags=re.I)
            items, seen = [], set()
            for rp in raw_parts:
                s = rp.strip(" ?!.,;:\"'()[]")
                s = re.sub(r"^(?:the|a|an|and|or)\s+", "", s, flags=re.I).strip()
                k = s.lower()
                if 3 <= len(s) <= 36 and 1 <= len(s.split()) <= 4 and k not in seen and k not in _STOP and k not in _GENERIC_SLUGS:
                    if not all(w.lower() in _STOP for w in re.findall(r"[A-Za-z]+", s)):
                        seen.add(k)
                        items.append(s)
            if len(items) >= 3:
                return items[:4]
    return []


def _extract_candidates(prompt: str) -> list[str]:
    """Extract ordered candidate entity/topic phrases from a closed-book factual prompt."""
    # Alpaca `Instruction\nInput` pattern: when line 2 is a short concrete entity (e.g. "Marimba"),
    # NEVER drift to generic category nouns in line 1 ("musical instrument").
    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    search_text = prompt
    if len(lines) == 2 and 2 <= len(lines[1]) <= 44 and len(lines[1].split()) <= 5:
        if re.match(r"^(?:given\s+(?:a|an|the)\b|for\s+the\s+following\b|identify\b|describe\b|explain\b|compare\b)", lines[0], re.I):
            if not re.match(r"^(?:[A-Da-d1-4][).:]|choices:|options:|set:|input:)", lines[1], re.I):
                search_text = lines[1]

    cands: list[str] = []
    seen: set[str] = set()

    def _add(raw: str):
        s = raw.strip(" ?!.,;:\"'()[]")
        s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I).strip()
        if not (3 <= len(s) <= 44):
            return
        k = s.lower()
        if k in seen or k in _STOP or is_stopword_query(s):
            return
        if all(w.lower() in _STOP for w in re.findall(r"[A-Za-z]+", s)):
            return
        seen.add(k)
        cands.append(s)

    if search_text != prompt:
        _add(search_text)

    # 1) Quoted terms (e.g. "monopsony")
    for m in _QUOTED_RE.finditer(search_text):
        _add(m.group(1))
    # 2) Explicit "what is X" / "explain the concept of X" / "tell me about X" tail phrases FIRST
    for m in _TAIL_TOPIC_RE.finditer(search_text):
        _add(m.group(1))
    # 3) Multi-word proper nouns & mixed-case phrases (e.g. "Great Recession", "Jet stream", "Roman Colosseum")
    propers = []
    for m in _PROPER_RE.finditer(search_text):
        cand = m.group(1).strip()
        parts = cand.split()
        while parts and parts[0].lower() in _STOP:
            parts.pop(0)
        while parts and parts[-1].lower() in _STOP and parts[-1].lower() not in _COMPOUND_HEADS:
            parts.pop()
        if not parts:
            continue
        cand = " ".join(parts)
        if len(parts) == 1 and m.start() == 0 and search_text == prompt:
            continue
        propers.append(cand)
    for p in sorted(propers, key=lambda x: (len(x.split()) >= 2, len(x)), reverse=True):
        _add(p)
    # Mixed-case noun bigrams like "Jet stream" or "String theory" or "Flesch Reading"
    for m in re.finditer(r"\b([A-Z][a-z]{2,}\s+[a-z]{3,}(?:\s+[a-z]{3,})?)\b", search_text):
        parts = m.group(1).split()
        if parts[0].lower() not in _STOP and (parts[1].lower() not in _STOP or parts[1].lower() in _COMPOUND_HEADS):
            _add(m.group(1))
    # 4) Distinctive lowercase bigrams (including `<noun> + _COMPOUND_HEADS` like "string theory", "bubble sort")
    raw_words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", search_text)]
    for i in range(len(raw_words) - 1):
        w1, w2 = raw_words[i], raw_words[i + 1]
        if w1 not in _STOP and (w2 not in _STOP or w2 in _COMPOUND_HEADS):
            if len(w1) >= 4 and len(w2) >= 4:
                _add(f"{w1} {w2}")
    # 5) Rare single nouns (length >= 5) last
    low_words = [w for w in raw_words if len(w) >= 5 and w not in _STOP and w not in _GENERIC_SLUGS]
    for w in sorted(set(low_words), key=len, reverse=True)[:4]:
        _add(w)
    return cands[:12]


_SPECIFIC_Q_RE = re.compile(
    r"(?:^|\b)(?:who\s+(?:is|was|were|wrote|invented|discovered|founded|painted|directed|created|won|led|built|composed|developed)|"
    r"which\s+(?:country|city|planet|element|river|mountain|ocean|continent|scientist|author|president|king|queen|war|african|european|asian|american)|"
    r"what\s+(?:is|was)\s+the\s+(?:capital|currency|largest|tallest|longest|highest|deepest|oldest|smallest|fastest))\b",
    re.I,
)


def _article_ground_score(prompt: str, answer: str, title: str, slug: str, body: str) -> int:
    """Strict grounding score (>0 iff Wikipedia sheet genuinely supports the answer/rationale; 0 = reject)."""
    if not body or len(body) < 160 or _DISAMBIG_LEAD_RE.search(body[:240]):
        return 0
    if slug in _GENERIC_SLUGS:
        return 0
    pl = prompt.lower()
    tl = title.lower().strip()
    all_t_words = re.findall(r"[a-z]{2,}", tl)
    t_content = [w for w in all_t_words if len(w) >= 3 and w not in _STOP]
    if not t_content:
        return 0
    # Require EVERY distinctive content word of the article title to appear in the prompt
    # (with stem prefix tolerance for plural/morphological inflections like engine/engines, computer/computing).
    # This eliminates FTS drift such as "largest living organism" -> "World's Largest Buffalo"!
    def _word_in_text(w: str, txt: str) -> bool:
        if re.search(rf"\b{re.escape(w)}", txt):
            return True
        if len(w) >= 6 and re.search(rf"\b{re.escape(w[:-1])}", txt):
            return True
        return False
    if not all(_word_in_text(tw, pl) for tw in t_content):
        return 0
    # Reject truncated single-word hits when that capitalized word only appears inside a longer Proper Noun
    # in the prompt (e.g., reject "Charlotte" for "Charlotte Bronte", or "Revenge" for "Revenge of the Sith").
    if len(all_t_words) == 1:
        tw0 = all_t_words[0]
        cap_hits = list(re.finditer(rf"\b{re.escape(tw0)}\b", prompt, re.I))
        if cap_hits:
            all_inside_longer_proper = True
            for hm in cap_hits:
                w_orig = hm.group(0)
                if not w_orig[0].isupper():
                    all_inside_longer_proper = False
                    break
                after_tok = re.match(r"\s+(?:(?:of|the|de|von)\s+)*[A-Z][a-z]{2,}\b", prompt[hm.end():])
                before_tok = re.search(r"\b[A-Z][a-z]{2,}\s+$", prompt[:hm.start()])
                if not (after_tok or before_tok):
                    all_inside_longer_proper = False
                    break
            if all_inside_longer_proper:
                return 0

    # If the prompt asks a specific named-entity question ("Which African country...", "Who invented..."),
    # require the answer's lead proper noun / key short entity to actually appear in the retrieved sheet!
    if _SPECIFIC_Q_RE.search(prompt[:220]):
        _, final_ans = _split_existing_think(answer, "general")
        first_sent = final_ans.split(".")[0][:180]
        lead_propers = [
            m.group(1).lower()
            for m in re.finditer(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b", first_sent)
            if m.group(1).lower() not in _STOP and m.group(1).lower() not in pl
        ]
        bl = body.lower()
        if lead_propers and not any(lp in bl for lp in lead_propers):
            return 0

    # If prompt names an explicit topic phrase ("explain the concept of bubble sort"),
    # require ALL distinctive words of that phrase to appear in the sheet body (kills "bubble" for "bubble sort").
    m_top = _TAIL_TOPIC_RE.search(prompt)
    if m_top:
        top_words = [
            w.lower() for w in re.findall(r"[A-Za-z]{4,}", m_top.group(1))
            if w.lower() not in _STOP and w.lower() not in _GENERIC_SLUGS
        ]
        bl = body.lower()
        if top_words and not all(_word_in_text(tw, bl) for tw in top_words[:3]):
            return 0

    p_toks = _content_tokens(prompt)
    a_toks = _content_tokens(answer) - p_toks
    b_toks = _content_tokens(body)
    if not a_toks:
        a_clean = re.sub(r"[^a-z0-9 ]+", "", answer.lower()).strip()
        return 3 if (len(a_clean) >= 3 and a_clean in body.lower()) else 0
    overlap = a_toks & b_toks
    score = len(overlap)
    has_year = any(tok.isdigit() and len(tok) == 4 for tok in overlap)
    if score >= 2 or has_year:
        exact_phrase = bool(len(all_t_words) >= 2 and re.search(rf"\b{re.escape(tl)}\b", pl))
        bonus = (8 if exact_phrase else (3 if len(all_t_words) >= 2 else 0)) + (2 if has_year else 0)
        return score + bonus
    if len(a_toks) <= 2 and score == 1 and any(len(tok) >= 6 for tok in overlap):
        return 2
    return 0


def _split_existing_think(ans: str, source_hint: str) -> tuple[str, str]:
    """Extract existing `<|think|>...<|/think|>` or StrategyQA/SciQ/QASC rationale without calling any LLM."""
    s = ans.strip()
    if s.startswith("<|think|>") and "<|/think|>" in s:
        th, _, final = s[len("<|think|>"):].partition("<|/think|>")
        th = _META_OPENER_RE.sub("", th.strip()).strip()
        return th, final.strip()
    # Rationale-bearing datasets (`Yes. Explanation...` / `short. Explanation...`)
    if source_hint in ("strategyqa", "sciq", "qasc") and ". " in s:
        head, _, expl = s.partition(". ")
        head, expl = head.strip(), expl.strip()
        if "\n" not in head and 1 <= len(head) <= 44 and 18 <= len(expl) <= 420:
            return expl, head + "."
    return "", s


def _make_sheet_snippet(body: str, answer: str, max_chars: int = 1200) -> str:
    """Keep the clean ASCII Wikipedia body (<= max_chars), preferring paragraphs that overlap with the answer."""
    body = clean_ascii(body)
    if len(body) <= max_chars:
        return body
    paras = [p.strip() for p in body.split("\n") if p.strip()]
    if len(paras) <= 1:
        return body[:max_chars].rsplit(" ", 1)[0]
    a_toks = _content_tokens(answer)
    # Always keep opening paragraph, then append highest-overlap body paragraphs up to max_chars
    chosen = [paras[0]]
    used = len(paras[0])
    rest = sorted(paras[1:], key=lambda p: len(_content_tokens(p) & a_toks), reverse=True)
    for p in rest:
        if used + len(p) + 1 > max_chars:
            continue
        chosen.append(p)
        used += len(p) + 1
    out = "\n".join(chosen)
    return out[:max_chars]


def _rewrite_closed_book_turn(
    r: random.Random,
    prompt: str,
    ans: str,
    idx: LocalWikiIndex,
    source_hint: str,
    max_loads: int = 2,
) -> tuple[str, list[str]] | None:
    """Try to ground a closed-book factual turn with 1-2 verified Wikipedia `<|load|>` + `<|sheet|>` calls."""
    if "<|load|>" in ans or _has_inline_passage(prompt) or _NON_FACT_RE.search(prompt):
        return None
    list_items = _extract_list_items(prompt)
    is_compare = bool(re.search(r"\b(?:compare|contrast|difference\s+between|versus|vs\.?)\b", prompt[:180], re.I))
    is_explain_list = bool(list_items and re.search(
        r"\b(?:explain|define|describe|what\s+(?:is\s+meant\s+by|are\s+(?:the\s+)?(?:terms|concepts|differences))|terms\s+like|concepts\s+(?:like|such\s+as)|compare|contrast)\b",
        prompt[:180], re.I,
    ))
    force_check = source_hint in ("strategyqa", "sciq", "qasc", "scienceqa") or is_explain_list
    if not force_check and not (_FACT_Q_CI_RE.search(prompt[:260]) or _FACT_Q_CS_RE.search(prompt[:260])):
        return None
    if not is_explain_list:
        list_items = []

    # Branch A: Explicit multi-term list prompt (e.g. `"market failure," "externalities," "welfare loss," and "allocative efficiency."`)
    # Chain loads in prompt order across all listed terms; require EVERY listed term to have a grounded Wiki hit
    # (never emit `<|err|>no set` before a stock answer that still defines the missing term!).
    if len(list_items) >= 2:
        chain_steps: list[tuple[str, str, str, str, str]] = []  # (label, slug, title, lead, body)
        seen_slugs: set[str] = set()
        for item in list_items:
            h = idx.lookup(item)
            if h is None or str(h.get("slug") or "").startswith("dict_") or h.get("source") == "wiktionary":
                return None
            sl = clean_slug(str(h.get("slug") or h["title"]))
            if not sl or sl in seen_slugs or sl in _STOP or sl in _GENERIC_SLUGS:
                return None
            body = _make_sheet_snippet(h["body"], ans, max_chars=900)
            sc = _article_ground_score(prompt, ans, h["title"], sl, body)
            if sc <= 0:
                return None
            seen_slugs.add(sl)
            chain_steps.append((item, sl, h["title"], h.get("res_lead") or extract_lead(body, 190), body))

        existing_th, final_ans = _split_existing_think(ans, source_hint)
        all_slugs = [st[1] for st in chain_steps]
        labels = [st[0] for st in chain_steps]

        def _fmt_list(xs: list[str]) -> str:
            if len(xs) <= 1:
                return xs[0] if xs else ""
            if len(xs) == 2:
                return f"{xs[0]} and {xs[1]}"
            return ", ".join(xs[:-1]) + f", and {xs[-1]}"

        pre = r.choice((
            f"Prompt covers multiple terms ({_fmt_list(labels)}) -> chain loads for {_fmt_list(all_slugs)}.",
            f"Need facts on {_fmt_list(labels)} -> load {_fmt_list(all_slugs)} in sequence.",
        ))
        parts: list[str] = [f"<|think|>{pre}<|/think|>"]
        for _lbl, sl, _title, lead, body in chain_steps:
            lead_c = clean_ascii(lead or "")[:190]
            use_lead = bool(lead_c and r.random() < 0.45)
            res_txt = f"ok: {lead_c}" if use_lead else "ok"
            parts.append(f"<|load|>{sl}<|res|>{res_txt}<|/res|><|sheet|>{body}<|/sheet|>")

        post_head = f"After dynamic fact loading across {_fmt_list(all_slugs)}, synthesize each term from the loaded facts."
        post_th = f"{post_head} {existing_th}" if existing_th else post_head
        parts.append(f"<|think|>{post_th}<|/think|>{final_ans}")
        return "".join(parts), all_slugs

    cands = _extract_candidates(prompt)
    if not cands:
        return None

    scored = []
    seen_slugs: set[str] = set()
    for c in cands:
        h = idx.lookup(c)
        if h is None:
            continue
        raw_sl = str(h.get("slug") or "")
        # Never inject Wiktionary dictionary stubs (`dict_*`) for encyclopedic lookups
        if raw_sl.startswith("dict_") or h.get("source") == "wiktionary":
            continue
        sl = clean_slug(raw_sl or h["title"])
        if not sl or sl in seen_slugs or sl in _STOP or sl in _GENERIC_SLUGS:
            continue
        body = _make_sheet_snippet(h["body"], ans, max_chars=1200)
        sc = _article_ground_score(prompt, ans, h["title"], sl, body)
        if sc > 0:
            seen_slugs.add(sl)
            scored.append((sc, h["title"], sl, h.get("res_lead") or extract_lead(body, 210), body))

    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    # Drop strict sub-title duplicates (e.g., drop "string" when "string theory" scored)
    deduped = []
    for item in scored:
        tl = item[1].lower()
        if any(tl != prev[1].lower() and tl in prev[1].lower().split() for prev in deduped):
            continue
        deduped.append(item)
    scored = deduped
    if is_compare and len(scored) < 2:
        return None
    keep_n = min(max_loads, len(scored)) if (source_hint == "strategyqa" or is_compare) else 1
    hits = [(t, sl, lead, body) for _, t, sl, lead, body in scored[:keep_n]]

    existing_th, final_ans = _split_existing_think(ans, source_hint)
    short_ans = final_ans.strip().rstrip(".").lower()

    parts: list[str] = []
    slugs = [sl for _, sl, _, _ in hits]
    titles = [t for t, _, _, _ in hits]

    # Pre-load concise anchor (no "User is asking..." boilerplate!)
    if len(hits) == 1:
        pre = r.choice((
            f"Need facts on {titles[0]} -> load {slugs[0]}.",
            f"Look up {titles[0]}: load {slugs[0]}.",
            f"Check reference set {slugs[0]} for {titles[0]}.",
        ))
    else:
        pre = f"Need facts on {titles[0]} and {titles[1]} -> load {slugs[0]} and {slugs[1]}."
    parts.append(f"<|think|>{pre}<|/think|>")

    # Emit `<|load|>slug<|res|>...<|/res|><|sheet|>...<|/sheet|>` with anti-shortcut `<|res|>` discipline
    p_toks_ans = _content_tokens(prompt)
    ans_new_toks = _content_tokens(final_ans) - p_toks_ans
    short_norm = re.sub(r"[^a-z0-9]+", "", short_ans)
    for title, sl, lead, body in hits:
        lead_c = clean_ascii(lead)[:210]
        lead_norm = re.sub(r"[^a-z0-9]+", "", lead_c.lower())
        lead_toks = _content_tokens(lead_c)
        # Never leak the answer directly inside `<res>ok: <lead>` (short exact match OR >=50% of short-answer novel tokens)
        leaks_short = bool(
            lead_c and (
                (2 <= len(short_norm) <= 45 and short_norm in lead_norm)
                or (len(final_ans) <= 110 and ans_new_toks and len(ans_new_toks & lead_toks) / len(ans_new_toks) >= 0.5)
            )
        )
        use_lead = bool(lead_c and (not leaks_short) and r.random() < 0.55)
        res_txt = f"ok: {lead_c}" if use_lead else "ok"
        parts.append(f"<|load|>{sl}<|res|>{res_txt}<|/res|><|sheet|>{body}<|/sheet|>")

    # Post-load `<|think|>` reusing existing rationale/CoT cleanly (zero LLM!)
    prefix = r.choice((
        f"After dynamic fact loading, found in {slugs[0]}:",
        f"After loading {', '.join(slugs)}:",
        f"From the loaded {', '.join(slugs)} facts:",
    ))
    if existing_th:
        post_th = f"{prefix} {existing_th}"
    else:
        post_th = r.choice((
            f"After loading {', '.join(slugs)}, answer from the loaded facts.",
            f"After dynamic fact loading, pull the answer from {', '.join(slugs)}.",
        ))
    parts.append(f"<|think|>{post_th}<|/think|>{final_ans}")
    return "".join(parts), slugs


def _rewrite_hotpot_doc(r: random.Random, doc: str) -> tuple[str, list[str]] | None:
    """Convert a passage-in-prompt HotpotQA (or Hotpot-clues `<|think|>`) doc into a 2-hop `<|load|>` doc!"""
    if "<|reply|>" not in doc or "<|load|>" in doc:
        return None
    head, ans = doc.split("<|reply|>", 1)
    head, ans = head.strip(), ans.strip()
    lines = [ln.strip() for ln in head.splitlines() if ln.strip()]
    if len(lines) < 3:
        return None
    q = re.sub(r"^Question:\s*", "", clean_ascii(lines[-1]).strip(), flags=re.I)
    if not (15 <= len(q) <= 240):
        return None
    existing_th, final_ans = _split_existing_think(ans, "hotpot")
    al = final_ans.lower().strip(".")
    paras = []
    for ln in lines[:-1]:
        if ": " not in ln:
            continue
        t, body = ln.split(": ", 1)
        t = re.sub(r"\s*\([^)]*\)\s*$", "", clean_ascii(t)).strip()
        body = clean_ascii(body).strip()
        sl = clean_slug(t)
        if 3 <= len(t) <= 55 and 50 <= len(body) <= 1350 and sl and len(sl) >= 3:
            paras.append((t, sl, body))
    if len(paras) < 2:
        return None
    ql = q.lower()
    in_q = []
    used = set()
    for t, sl, b in sorted(paras, key=lambda x: len(x[0]), reverse=True):
        if t.lower() in ql and sl not in used:
            in_q.append((t, sl, b))
            used.add(sl)

    if len(in_q) >= 2:
        (t1, s1, b1), (t2, s2, b2) = in_q[0], in_q[1]
        pre = f"No passage given; need facts on both {t1} and {t2} -> load {s1} and {s2}."
        post = f"After loading {s1} and {s2}: {existing_th}" if existing_th else f"After dynamic fact loading, compare {s1} and {s2}."
        reply = (
            f"<|think|>{pre}<|/think|>"
            f"<|load|>{s1}<|res|>ok<|/res|><|sheet|>{b1}<|/sheet|>"
            f"<|load|>{s2}<|res|>ok<|/res|><|sheet|>{b2}<|/sheet|>"
            f"<|think|>{post}<|/think|>{final_ans}"
        )
        return f"{q}\n<|reply|>\n{reply}", [s1, s2]

    if len(in_q) == 1 and len(al) >= 2 and al not in ("yes", "no"):
        t1, s1, b1 = in_q[0]
        if al in b1.lower():
            return None
        for t2, s2, b2 in paras:
            if s2 != s1 and t2.lower() != t1.lower() and t2.lower() in b1.lower() and al in b2.lower():
                post = f"After loading {s2}: {existing_th}" if existing_th else f"After dynamic fact loading, check {s2} for the answer."
                reply = (
                    f"<|think|>No passage given; need Wikipedia facts on {t1} -> load {s1}.<|/think|>"
                    f"<|load|>{s1}<|res|>ok<|/res|><|sheet|>{b1}<|/sheet|>"
                    f"<|think|>After loading {s1}, found mention of {t2}; load {s2}.<|/think|>"
                    f"<|load|>{s2}<|res|>ok<|/res|><|sheet|>{b2}<|/sheet|>"
                    f"<|think|>{post}<|/think|>{final_ans}"
                )
                return f"{q}\n<|reply|>\n{reply}", [s1, s2]
    return None


def _detect_source_hint(path: Path) -> str:
    nm = path.name.lower()
    for key in ("hotpot", "strategyqa", "sciq", "qasc", "scienceqa", "alpaca", "dolly", "smolchat", "oasst", "arena"):
        if key in nm:
            return key
    return "general"


def process_file(
    src: Path,
    out: Path | None,
    idx: LocalWikiIndex,
    limit: int = 0,
    convert_passaged: bool = False,
    passaged_rate: float = 0.50,
    preview: int = 0,
    seed: int = 2026,
) -> dict:
    hint = _detect_source_hint(src)
    r = random.Random(seed)
    n_docs = n_turns = n_rewritten = n_kept = 0
    previews: list[tuple[str, str, list[str]]] = []

    out_f = open(out, "w", encoding="utf-8") if out is not None else None
    try:
        sep = "<|endoftext|>"
        buf = ""
        with open(src, encoding="utf-8", errors="replace") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    parts = [buf] if buf.strip() else []
                else:
                    buf += chunk
                    parts = buf.split(sep)
                    buf = parts.pop()
                for raw_doc in parts:
                    doc = raw_doc.strip()
                    if not doc:
                        continue
                    n_docs += 1
                    new_doc = doc
                    if convert_passaged and hint == "hotpot" and r.random() < passaged_rate:
                        got = _rewrite_hotpot_doc(r, doc)
                        if got is not None:
                            new_doc, slugs = got
                            n_rewritten += 1
                            n_turns += 1
                            if len(previews) < preview:
                                previews.append((doc[:240], new_doc, slugs))
                        else:
                            n_kept += 1
                            n_turns += 1
                    elif "<|reply|>" in doc:
                        # Process turn-by-turn (supports single- and multi-turn `<|user|>...<|reply|>...`)
                        raw_turns = doc.split("<|user|>")
                        rebuilt = []
                        doc_changed = False
                        for ti, seg in enumerate(raw_turns):
                            seg_s = seg.strip()
                            if not seg_s or "<|reply|>" not in seg_s:
                                if seg_s:
                                    rebuilt.append(seg_s)
                                continue
                            u_txt, a_txt = seg_s.split("<|reply|>", 1)
                            u_txt, a_txt = u_txt.strip(), a_txt.strip()
                            n_turns += 1
                            got = _rewrite_closed_book_turn(r, u_txt, a_txt, idx, hint)
                            if got is not None:
                                new_a, slugs = got
                                rebuilt.append(f"{u_txt}\n<|reply|>\n{new_a}")
                                n_rewritten += 1
                                doc_changed = True
                                if len(previews) < preview:
                                    previews.append((f"Q: {u_txt}\nOLD A: {a_txt[:180]}", new_a, slugs))
                            else:
                                rebuilt.append(f"{u_txt}\n<|reply|>\n{a_txt}")
                                n_kept += 1
                        if doc_changed:
                            new_doc = "\n<|user|>\n".join(rebuilt)
                    if out_f is not None:
                        out_f.write(new_doc + "\n<|endoftext|>\n")
                    if limit and n_docs >= limit:
                        break
                if not chunk or (limit and n_docs >= limit):
                    break
    finally:
        if out_f is not None:
            out_f.close()
    return {
        "file": str(src),
        "hint": hint,
        "docs": n_docs,
        "turns": n_turns,
        "rewritten": n_rewritten,
        "kept": n_kept,
        "rate_pct": round(100.0 * n_rewritten / max(1, n_turns), 1),
        "previews": previews,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic zero-LLM dM `<|load|>` + `<|sheet|>` corpus injector")
    ap.add_argument("src", type=Path, help="Input `<|endoftext|>`-delimited QA/chat file")
    ap.add_argument("--out", type=Path, default=None, help="Output file path (omit with --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="Measure hit rate and print previews without writing")
    ap.add_argument("--limit", type=int, default=0, help="Max documents to process (0 = all)")
    ap.add_argument("--preview", type=int, default=3, help="Number of rewritten samples to print")
    ap.add_argument("--convert-passaged", action="store_true", help="Also convert passage-in-prompt HotpotQA docs into 2-hop `<|load|>`")
    ap.add_argument("--passaged-rate", type=float, default=0.50, help="Share of eligible HotpotQA docs to convert when --convert-passaged is set")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)

    if not a.dry_run and a.out is None:
        ap.error("provide --out PATH or pass --dry-run")

    idx = LocalWikiIndex()
    stats = process_file(
        a.src, None if a.dry_run else a.out, idx,
        limit=a.limit, convert_passaged=a.convert_passaged,
        passaged_rate=a.passaged_rate, preview=a.preview, seed=a.seed,
    )
    print(f"[{stats['hint']}] {Path(stats['file']).name}: docs={stats['docs']} turns={stats['turns']} "
          f"rewritten={stats['rewritten']} ({stats['rate_pct']}%) kept={stats['kept']}")
    for k, (before, after, slugs) in enumerate(stats["previews"], 1):
        # Hide giant sheet text in preview print for readability
        shown_after = re.sub(r"<\|sheet\|>(.*?)<\|/sheet\|>", lambda m: f"<|sheet|>[{len(m.group(1))} chars]<|/sheet|>", after, flags=re.S)
        print(f"\n  --- Preview {k} (slugs={slugs}) ---")
        print(f"  BEFORE: {before.replace(chr(10), ' // ')[:240]}")
        print(f"  AFTER : {shown_after.replace(chr(10), ' // ')[:420]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
