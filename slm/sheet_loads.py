"""D321: Grounded `dM` `<load>` + `<think>` conversation generators & real-Wikipedia/HotpotQA sheet builders.

Teaches the model to treat `dM` (`<load>slug<end>`) as an active external working memory rather than memorizing
world knowledge in base weights or waiting for spoon-fed `"load X:"` instructions:

  1. Autonomous natural-prompt `<load>` + `<think>` over Wikipedia/SQuAD v2 & procedural dossiers, with strict
     anti-shortcut discipline (~75% bare `<res>ok<end>` or `<res>ok: <lead><end>` where gold answer is verified
     ABSENT from the lead preview, forcing genuine `dM` reads).
  2. Overview-then-body-`dM` trajectories: Turn 1 gives a concise overview from `<res>ok: <lead><end>`, and
     Turns 2+ query body-only facts residing exclusively in `dM` plus unanswerables.
  3. True 2-hop chained `<load>` + `<think>`: real HotpotQA bridge (`load A -> read bridge B from dM -> load B -> ans`)
     & comparison (`load A + load B -> compare in dM`), plus infinite procedural 2-hop dossier chains.
  4. Compute-over-`dM`: retrieve 2-3 numeric values from loaded `dM` and add/subtract/compare them inside `<think>`.
  5. Error recovery & restraint: `<load>narrow_slug<end><err>no set<end>` -> retry broader slug OR honest refusal
     without guessing, plus in-conversation no-load turns so `<load>` does not over-trigger on casual turns.

All emitted `Conv` objects preserve every `sheet_conv` / `Scan` / `as_tensor` / `fed_next` invariant:
  - `1 <= len(c.loads) <= 2`, every `(slug, pos)` in `c.loads` has `slug in c.sheets` and `ids[pos]==END, ids[pos+1]==RES`.
  - Failed `<load>...<end><err>no set<end>` calls are NEVER inserted into `c.loads` or `c.sheets`.
  - Every turn uses `lookup` / `lookup/again` / `lookup/miss` task IDs so `Scan.sheet` stays True.
"""
from __future__ import annotations

import re

from .tok import ASST, BYTES, END, EOT, ERR, LOAD, RES, THINK, USER
from .wiki import clean_ascii, slugify, split_sentences


# ---------------------------------------------------------------------------
# Multi-step grounded turn builder
# ---------------------------------------------------------------------------

def build_grounded_turn(tok, tid, prompt, steps, answer, turn_cls):
    """Build a `Turn` with arbitrary interleaved `think`, `load_ok`, and `load_err` steps before `answer`.

    `steps` is a sequence of tuples:
      - `("think", text)`              -> `<think>text<end>` (mask=1)
      - `("load_ok", slug, lead)`      -> `<load>slug<end>` (mask=1, recorded in `turn.loads`)
                                          + `<res>ok<end>` or `<res>ok: lead<end>` (mask=0)
      - `("load_err", slug, err_text)` -> `<load>slug<end>` (mask=1, NOT in `turn.loads`)
                                          + `<err>err_text<end>` (mask=0)

    Guarantees exact alignment with `SLM.fed_next`: every `<res>`/`<err>` payload has mask=0 and every
    `<think>`, `<load>`, and final answer token has mask=1.
    """
    toks = [USER] + tok.enc(prompt) + [ASST]
    mask = [0] * len(toks)
    turn_loads = []
    for step in steps:
        kind = step[0]
        if kind == "think":
            th = step[1].strip()
            if th:
                body = [THINK] + tok.enc(th) + [END]
                toks.extend(body)
                mask.extend([1] * len(body))
        elif kind == "load_ok":
            slug, lead = step[1], (step[2] if len(step) > 2 else None)
            args = tok.enc(slug)
            load_end_off = len(toks) + 1 + len(args)
            call = [LOAD] + args + [END]
            toks.extend(call)
            mask.extend([1] * len(call))
            turn_loads.append((slug, load_end_off))
            res_txt = f"ok: {lead}"[:240] if lead else "ok"
            res = [RES] + tok.enc(res_txt) + [END]
            toks.extend(res)
            mask.extend([0] * len(res))
        elif kind == "load_err":
            slug = step[1]
            err_txt = step[2] if len(step) > 2 and step[2] else "no set"
            args = tok.enc(slug)
            call = [LOAD] + args + [END]
            toks.extend(call)
            mask.extend([1] * len(call))
            err = [ERR] + tok.enc(err_txt) + [END]
            toks.extend(err)
            mask.extend([0] * len(err))
        else:
            raise ValueError(f"unknown grounded step kind: {kind!r}")
    start = len(toks)
    tail = tok.enc(answer) + [EOT]
    toks.extend(tail)
    mask.extend([1] * len(tail))
    return turn_cls(tid, prompt, answer, toks, mask, {}, {}, turn_loads, {}, {}, start, prompt)


# ---------------------------------------------------------------------------
# Corpus parsers for HotpotQA 2-hop pairs & SQuAD2 topic titles
# ---------------------------------------------------------------------------

_BAD_HOTPOT_ANS = frozenset({"yes", "no"})
_COMPARE_CUE_RE = re.compile(
    r"\b(?:both|same|neither|either|which|older|younger|earlier|later|first|more|less|"
    r"higher|lower|longer|shorter|larger|smaller|before|after|between|common|similar|different|or)\b",
    re.I,
)
_DANGLING_Q_RE = re.compile(r"\b(?:on|in|at|by|of|for|to|from|with|as)\s*\?\s*$", re.I)
_TOPIC_RE = re.compile(r"\b([A-Z][A-Za-z0-9'-]+(?:\s+(?:(?:of|the|and|in|for|de|von|la|le)\s+)*[A-Z][A-Za-z0-9'-]+){0,3})\b")
_STOP_TOPICS = frozenset({
    "the", "this", "that", "these", "those", "there", "here", "when", "where", "what", "which",
    "who", "whom", "whose", "while", "after", "before", "during", "since", "until", "however",
    "although", "because", "in", "on", "at", "by", "for", "from", "with", "into", "over", "under",
    "also", "some", "many", "most", "other", "another", "each", "every", "both", "several", "not",
    "first", "second", "third", "new", "one", "two", "three", "four", "five", "all", "its", "his", "her",
    "strong", "weak", "early", "late", "high", "low", "large", "small", "great", "major", "minor",
    "modern", "ancient", "following", "according", "despite", "between", "among", "within", "without",
    "such", "only", "even", "still", "just", "very", "more", "less", "much", "well", "then", "thus",
    "hence", "therefore", "meanwhile", "furthermore", "moreover", "instead", "rather", "usually",
    "often", "sometimes", "always", "never", "recently", "currently", "previously", "originally",
    "initially", "finally", "eventually", "today", "yesterday", "tomorrow", "later", "soon", "again",
    "now", "yet", "about", "around", "near", "nearer", "through", "throughout", "across", "along",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "spring", "summer", "autumn", "winter", "north", "south", "east", "west",
    "northern", "southern", "eastern", "western", "central", "upper", "lower", "inner", "outer",
    "public", "private", "local", "national", "federal", "general", "special", "various", "certain",
    "similar", "different", "common", "popular", "famous", "known", "called", "named",
    "and", "or", "of", "to", "a", "an", "as", "de", "von", "la", "le", "is", "was", "are", "were",
})
_SLUG_DROP = frozenset({"the", "of", "and", "in", "a", "an", "for", "to", "on", "at", "by"})


def clean_slug(topic, max_len=28):
    """Word-boundary-preserving lowercase slug (never chops a word mid-syllable)."""
    sl = slugify(topic)
    if len(sl) <= max_len:
        return sl
    parts = [p for p in sl.split("_") if p]
    # First try dropping short filler words if needed
    compact = [p for i, p in enumerate(parts) if i == 0 or p not in _SLUG_DROP]
    cand = "_".join(compact)
    if len(cand) <= max_len:
        return cand
    out = []
    used = 0
    for p in compact:
        add = len(p) + (1 if out else 0)
        if out and used + add > max_len:
            break
        if not out and len(p) > max_len:
            return p[:max_len]
        out.append(p)
        used += add
    return "_".join(out)


def _is_good_topic(cand):
    parts = [p.strip("'-") for p in cand.split() if p.strip("'-")]
    if not parts:
        return False
    lows = [p.lower() for p in parts]
    # Reject single stopword/month/adjective or all-stopword phrases
    if all(w in _STOP_TOPICS or w.isdigit() for w in lows):
        return False
    if len(parts) == 1 and (lows[0] in _STOP_TOPICS or len(lows[0]) < 4 or lows[0].isdigit()):
        return False
    # Reject dates like "May 25" or "October 9"
    if lows[0] in _STOP_TOPICS and all(w.isdigit() or w in _STOP_TOPICS for w in lows[1:]):
        return False
    return True


def extract_topic_from_para(para, pos_qas=(), fallback_head=None):
    """Extract a genuine named topic `(title, slug)` from a Wikipedia paragraph (anchored to `pos_qas` when possible).
    Returns `(None, None)` if no clean named topic is found and `fallback_head` is None."""
    s0 = para.split("\n", 1)[0].strip()
    sents = split_sentences(s0)
    first = sents[0] if sents else s0[:220]
    q_blob = " ".join(q for q, _ in pos_qas).lower() if pos_qas else ""

    # 1) Prefer a proper noun appearing in BOTH the paragraph AND its questions (guarantees real article subject!)
    if q_blob:
        best = None
        for m in _TOPIC_RE.finditer(para[:600]):
            cand = m.group(1).strip()
            parts = cand.split()
            while parts and parts[0].lower() in _STOP_TOPICS:
                parts.pop(0)
            while parts and parts[-1].lower() in _STOP_TOPICS:
                parts.pop()
            if not parts:
                continue
            cand = " ".join(parts)
            # Reject single-word candidates that also appear lowercase in `para` (common nouns like "criminal", not proper nouns!)
            if len(parts) == 1 and re.search(rf"\b{re.escape(cand.lower())}\b", para):
                continue
            if not _is_good_topic(cand):
                continue
            if cand.lower() in q_blob:
                sl = clean_slug(cand)
                if sl and len(sl) >= 4 and sl not in _STOP_TOPICS:
                    score = (len(parts) >= 2, len(cand))
                    if best is None or score > best[0]:
                        best = (score, cand, sl)
        if best is not None:
            return best[1], best[2]

    # 2) Explicit "X is/was/are/were ..." subject in opening sentence
    m_sub = re.match(
        r"^(?:The\s+)?([A-Z][A-Za-z0-9'&-]+(?:\s+[A-Z0-9][A-Za-z0-9'&-]+){0,3})\s+"
        r"(?:is|was|are|were|has|had|refers|consists|became|founded|built|located)\b",
        first,
    )
    if m_sub:
        cand = m_sub.group(1).strip()
        if _is_good_topic(cand):
            sl = clean_slug(cand)
            if sl and len(sl) >= 4 and sl not in _STOP_TOPICS:
                return cand, sl

    # 3) Non-sentence-initial proper noun in opening sentence (avoids capitalized sentence-starter adjectives!)
    for m in _TOPIC_RE.finditer(first):
        if m.start() == 0:
            continue
        cand = m.group(1).strip()
        parts = cand.split()
        while parts and parts[0].lower() in _STOP_TOPICS:
            parts.pop(0)
        while parts and parts[-1].lower() in _STOP_TOPICS:
            parts.pop()
        if not parts:
            continue
        cand = " ".join(parts)
        if len(parts) == 1 and re.search(rf"\b{re.escape(cand.lower())}\b", para):
            continue
        if _is_good_topic(cand):
            sl = clean_slug(cand)
            if sl and len(sl) >= 4 and sl not in _STOP_TOPICS:
                return cand, sl

    if fallback_head:
        sl = clean_slug(fallback_head) or "wiki"
        return fallback_head, sl
    return None, None


def extract_hotpot_pairs(corpus, lo, hi, max_items=8000):
    """Parse verified 2-hop `(kind, t1, slug1, b1, t2, slug2, b2, q, ans)` tuples from a HotpotQA corpus slice.

    - `bridge`: `t1` appears in `q`; `b1` mentions `t2`; `ans` is in `b2` and NOT in `b1` (strictly 2-hop!).
    - `compare`: both `t1` and `t2` appear in `q`; `slug1 != slug2`.
    """
    n_total = max(0, hi - lo)
    if n_total == 0:
        return []
    # Uniform stride when slice is huge so parent-process startup stays <1.5s while spanning the whole corpus
    step = max(1, n_total // (max_items * 3))
    out = []
    seen_q = set()
    for idx in range(lo, hi, step):
        if len(out) >= max_items:
            break
        raw = corpus[idx]
        if "<|reply|>" not in raw:
            continue
        head, ans = raw.split("<|reply|>", 1)
        ans = clean_ascii(ans).strip()
        if not ans or len(ans) > 80 or "\n" in ans:
            continue
        lines = [ln.strip() for ln in head.strip().splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        q = clean_ascii(lines[-1]).strip()
        if not (15 <= len(q) <= 220) or q.lower() in seen_q or _DANGLING_Q_RE.search(q):
            continue
        paras = []
        for ln in lines[:-1]:
            if ": " not in ln:
                continue
            t, body = ln.split(": ", 1)
            t = re.sub(r"\s*\([^)]*\)\s*$", "", clean_ascii(t)).strip()
            body = clean_ascii(body).strip()
            if not (3 <= len(t) <= 55) or not (50 <= len(body) <= 1350):
                continue
            sl = clean_slug(t)
            if not sl or len(sl) < 3:
                continue
            paras.append((t, sl, body))
        if len(paras) < 2:
            continue
        ql = q.lower()
        al = ans.lower()
        # Match titles appearing in the question (prefer longer, non-overlapping titles)
        in_q = []
        used_sl = set()
        for t, sl, b in sorted(paras, key=lambda x: len(x[0]), reverse=True):
            # Strip parenthetical disambiguator for matching e.g. "Femina (India)" -> "Femina"
            base_t = re.sub(r"\s*\([^)]*\)\s*$", "", t).strip()
            if len(base_t) >= 3 and base_t.lower() in ql and sl not in used_sl:
                in_q.append((base_t, sl, b))
                used_sl.add(sl)
        if len(in_q) >= 2 and _COMPARE_CUE_RE.search(q):
            (t1, s1, b1), (t2, s2, b2) = in_q[0], in_q[1]
            if s1 != s2 and (al in _BAD_HOTPOT_ANS or al in b1.lower() or al in b2.lower()):
                seen_q.add(ql)
                out.append(("compare", t1, s1, b1, t2, s2, b2, q, ans))
                continue
        if len(in_q) == 1 and al not in _BAD_HOTPOT_ANS and len(al) >= 2:
            t1, s1, b1 = in_q[0]
            b1l = b1.lower()
            # Strictly 2-hop: answer must NOT already sit inside sheet 1!
            if al in b1l:
                continue
            for t2_raw, s2, b2 in paras:
                if s2 == s1:
                    continue
                t2 = re.sub(r"\s*\([^)]*\)\s*$", "", t2_raw).strip()
                if len(t2) < 3 or t2.lower() == t1.lower():
                    continue
                if t2.lower() in b1l and al in b2.lower():
                    seen_q.add(ql)
                    out.append(("bridge", t1, s1, b1, t2, s2, b2, q, ans))
                    break
    return out


# ---------------------------------------------------------------------------
# Natural framing, varied concise <think>, and negative no-load turns
# ---------------------------------------------------------------------------

def _auto_prompt(r, topic, q):
    """Natural user question mentioning `topic` without spoon-feeding `'load X:'`."""
    tl = topic.lower()
    if tl in q.lower():
        if r.random() < 0.55:
            return q
        prefixes = (
            f"Quick question about {topic}: {q}",
            f"I'm reading up on {topic}. {q}",
            f"I'm learning about {topic}. {q}",
            f"Looking into {topic}: {q}",
        )
        return r.choice(prefixes)
    prefixes = (
        f"I'm learning about {topic}. {q}",
        f"About {topic}: {q}",
        f"Quick question on {topic}: {q}",
        f"I'm studying {topic}. {q}",
        f"Regarding {topic}, {q[0].lower() + q[1:] if len(q) > 1 and not q[:2].isupper() else q}",
    )
    return r.choice(prefixes)


def _find_supp_sent(sheet_txt, ans, q=""):
    """Find the most relevant supporting sentence inside `sheet_txt` quoting `ans` (clipped <=175 chars)."""
    sents = split_sentences(clean_ascii(sheet_txt or ""))
    if not sents:
        return ""
    al = (ans or "").strip().lower()
    q_toks = {
        w for w in re.findall(r"[a-z0-9]{4,}", (q or "").lower())
        if w not in ("what", "which", "where", "when", "does", "were", "that", "this", "with", "from", "have", "about")
    }
    if al and al not in ("it does not say", "unknown", "yes", "no"):
        hits = [s for s in sents if al in s.lower() and 12 <= len(s) <= 210]
        if hits:
            best = max(hits, key=lambda s: sum(1 for qt in q_toks if qt in s.lower()))
            return best[:175]
    cands = [s for s in sents if 12 <= len(s) <= 210]
    if not cands:
        return sents[0][:175]
    return max(cands, key=lambda s: sum(1 for qt in q_toks if qt in s.lower()))[:175]


def _preload_think(r, goal, slug):
    if "_" in slug:
        forms = (
            f"Need {goal} -> keep full slug {slug} -> load {slug}.",
            f"Look up {goal}: load full slug {slug}.",
            f"Check reference set {slug} for {goal}.",
            f"No local details on {goal}; load {slug}.",
            f"Closed-book factual query on {goal}; load {slug}.",
            f"Retrieve notes for {goal} using full slug {slug}.",
        )
    else:
        forms = (
            f"Need {goal} -> load {slug}.",
            f"Look up {goal}: load {slug}.",
            f"Check reference set {slug} for {goal}.",
            f"No local details on {goal}; load {slug}.",
            f"Closed-book query on {goal}; retrieve {slug}.",
            f"Goal: {goal}. Load {slug}.",
        )
    return r.choice(forms)


def _found_prefix(r, slug=None):
    """Natural English phrasing after a `<load>` or when recalling from loaded memory sets (zero 'dM' jargon)."""
    if slug:
        forms = (
            f"After dynamic fact loading, found in {slug}:",
            f"After loading {slug}, found:",
            f"From the loaded {slug} facts:",
            f"Checked the loaded {slug} set:",
        )
    else:
        forms = (
            "After dynamic fact loading, found:",
            "From the loaded facts:",
            "Checked the loaded memory sets:",
        )
    return r.choice(forms)


def _postload_think(r, slug, goal, has_lead=False, supp_sent=None, ans=None):
    """M25-06: Quote exact supporting sentence from loaded `sheet_txt` before extracting `ans` across 8+ diverse styles."""
    if supp_sent and ans and ans.strip().lower() != "it does not say":
        s_q = supp_sent.strip()
        a_q = ans.strip()
        if has_lead:
            forms = (
                f'Not in the preview lead; loaded {slug} states: "{s_q}" Extracting the answer: {a_q}.',
                f'Lead lacks this detail; from loaded {slug}: "{s_q}" That gives {a_q}.',
                f'Checking full loaded {slug} facts beyond lead: "{s_q}" So the answer is {a_q}.',
                f'Loaded {slug} body says: "{s_q}" Matching the question gives {a_q}.',
            )
        else:
            forms = (
                f'From loaded {slug}: "{s_q}" That directly gives {a_q}.',
                f'Loaded {slug} states: "{s_q}" Extracting the exact detail: {a_q}.',
                f'Checked loaded {slug} facts: "{s_q}" So the answer is {a_q}.',
                f'In the loaded {slug} notes: "{s_q}" Answering the question gives {a_q}.',
                f'Supporting sentence in {slug}: "{s_q}" Verified answer: {a_q}.',
                f'Read loaded {slug}: "{s_q}" Pulling out what is asked gives {a_q}.',
            )
        return r.choice(forms)
    if has_lead:
        forms = (
            f"Lead lacks the detail; after dynamic fact loading, check the full {slug} facts for {goal}.",
            f"Not in the preview lead; read {goal} from the loaded {slug} facts.",
            f"After loading {slug}, check the full facts for {goal}.",
        )
    else:
        forms = (
            f"After dynamic fact loading, check {slug} for {goal}.",
            f"After loading {slug}, read {goal} from the loaded facts.",
            f"Check the loaded {slug} facts for {goal}.",
        )
    return r.choice(forms)


def _followup_think(r, slug, is_miss=False, supp_sent=None, ans=None):
    if is_miss:
        if supp_sent:
            forms = (
                f'Checked loaded {slug} facts ("{supp_sent}"); the asked detail is not stated.',
                f'{slug} is already loaded; closest line ("{supp_sent}") does not answer this.',
                f'Searched loaded {slug} notes: not mentioned there.',
            )
        else:
            forms = (
                f"Checked the loaded {slug} facts; not stated there.",
                f"{slug} is already loaded; no matching fact found.",
                f"Searched the loaded {slug} set: not mentioned.",
            )
        return r.choice(forms)
    if supp_sent and ans:
        s_q = supp_sent.strip()
        a_q = ans.strip()
        forms = (
            f'{slug} is already loaded; matching sentence: "{s_q}" -> {a_q}.',
            f'Already loaded {slug}. Notes state: "{s_q}" So the answer is {a_q}.',
            f'From already-loaded {slug}: "{s_q}" Exact answer: {a_q}.',
        )
        return r.choice(forms)
    forms = (
        f"{slug} is already loaded; read the fact directly.",
        f"Already loaded {slug}; check the loaded facts.",
        f"Check the loaded {slug} facts.",
    )
    return r.choice(forms)


def _no_load_turn(r, tok, tid, turn_cls):
    """Short in-conversation turn requiring NO `<load>` (prevents reflexive `<load>` over-triggering on math, chat, everyday knowledge, and in-context stories)."""
    u = r.random()
    if u < 0.22:
        a, b = r.randint(4, 29), r.randint(3, 24)
        if r.random() < 0.5:
            q = r.choice((f"Quick side math: what is {a} + {b}?", f"Wait, what is {a}+{b}?"))
            ans = str(a + b)
            steps = (("think", f"{a}+{b}={a+b}; no load needed."),) if r.random() < 0.45 else ()
        else:
            hi, lo = max(a, b), min(a, b)
            q = r.choice((f"Quick side math: what is {hi} - {lo}?", f"Wait, what is {hi}-{lo}?"))
            ans = str(hi - lo)
            steps = (("think", f"{hi}-{lo}={hi-lo}; no load needed."),) if r.random() < 0.45 else ()
        return build_grounded_turn(tok, tid, q, steps, ans, turn_cls)
    if u < 0.64:
        # In-context mini-story / kinship / room-tracking question -> ALL facts sit in the prompt; NEVER fire `<load>` on story characters!
        names = r.sample(("Clara", "Owen", "Nora", "Miles", "Tessa", "Gavin", "Elena", "Peter", "Ruby", "Caleb", "Hector", "Priya"), 3)
        a, b, c = names
        flavor = r.choice((" They had a wonderful time.", " It was a lovely afternoon.", " Everyone laughed together.", ""))
        # M25-06: Diverse natural no-load story openings (breaks single robotic boilerplate bleed into bAbI qa1!)
        nl_open = r.choice((
            "All facts are in the story; no load needed.",
            "The story gives everything needed here.",
            "Trace the relationships directly from the prompt.",
            "Read the stated events carefully; everything is in context.",
            "No lookup required; follow the people and events given above.",
            "Follow the facts stated in the passage directly.",
        ))
        story_cases = (
            (
                f"{b} is {a}'s father. {c} is {b}'s mother.{flavor} who is {c} to {a}?",
                f"{nl_open} {b} is {a}'s father and {c} is {b}'s mother, so {c} is {a}'s grandmother.",
                "grandmother",
            ),
            (
                f"{b} is {a}'s mother. {c} is {b}'s brother.{flavor} How is {c} related to {a}?",
                f"{nl_open} {b} is {a}'s mother and {c} is {b}'s brother, so {c} is {a}'s uncle.",
                "uncle",
            ),
            (
                f"{a} and his wife {b} went to the park.{flavor} {a} baked a cake for {c}, his daughter. who is {c} to {b}?",
                f"{nl_open} {a} is {b}'s husband and {c} is {a}'s daughter, so {c} is {b}'s daughter.",
                "daughter",
            ),
            (
                f"{b} is {a}'s sister. {c} is {b}'s daughter.{flavor} who is {c} to {a}?",
                f"{nl_open} {b} is {a}'s sister and {c} is {b}'s daughter, so {c} is {a}'s niece.",
                "niece",
            ),
            (
                f"{b} is {a}'s brother. {c} is {b}'s son.{flavor} How is {c} related to {a}?",
                f"{nl_open} {b} is {a}'s brother and {c} is {b}'s son, so {c} is {a}'s nephew.",
                "nephew",
            ),
            (
                f"{a} invited his grandson {b} skating. {b} brought his brother {c}.{flavor} who is {c} to {a}?",
                f"{nl_open} {b} is {a}'s grandson and {c} is {b}'s brother, so {c} is {a}'s grandson.",
                "grandson",
            ),
            (
                f"{a} handed the red key to {b}. Later, {b} gave the red key to {c}. Who has the red key now?",
                f"{nl_open} The red key moved from {a} to {b} to {c}, so {c} has it.",
                c,
            ),
            (
                f"{a} went to the kitchen. {b} moved to the hallway. {a} then walked to the garden. Is {a} in the garden?",
                f"{nl_open} {a} started in the kitchen and moved to the garden, so yes.",
                "yes",
            ),
            (
                f"{a} picked up the brass coin in the attic. {b} stayed in the study. {a} dropped the brass coin in the attic and walked to the porch. Who is holding the brass coin now?",
                f"{nl_open} {a} dropped the brass coin in the attic and nobody else picked it up, so no one.",
                "no one",
            ),
            (
                f"{b} is {a}'s husband. {c} is {b}'s mother.{flavor} who is {c} to {a}?",
                f"{nl_open} {b} is {a}'s husband and {c} is {b}'s mother, so {c} is {a}'s mother-in-law.",
                "mother-in-law",
            ),
        )
        q, th, ans = r.choice(story_cases)
        return build_grounded_turn(tok, tid, q, (("think", th),), ans, turn_cls)
    if u < 0.80:
        # Everyday general-knowledge question -> answer directly with 0 loads!
        _, q, ans = r.choice(_GENERAL_FALLBACK_QAS)
        steps = (("think", "I can answer this general question directly without loading a set."),) if r.random() < 0.45 else ()
        return build_grounded_turn(tok, tid, q, steps, ans, turn_cls)
    pairs = (
        ("Thanks, that helps.", "You're welcome! Let me know if you have another question."),
        ("Got it, thanks.", "Happy to help. Ask whenever you want to check another detail."),
        ("Okay, good to know.", "Sure thing. Anything else you want to check?"),
        ("Thanks!", "You're welcome."),
    )
    q, ans = r.choice(pairs)
    return build_grounded_turn(tok, tid, q, (), ans, turn_cls)


def _alt_retry_slugs(r, slug, suf=None):
    """Build 1 or 2 plausible alternate/narrower/ambiguous slugs for persistent retry in `<think>` before hitting `slug`.
    Longer multi-word slugs (`'_' in slug`) frequently exercise 2-step persistence (try specific -> try variant -> hit canonical)."""
    parts = [p for p in slug.split("_") if p]
    cands = []
    if suf and len(slug) + 1 + len(suf) <= 30:
        cands.append((f"{slug}_{suf}", "drop the extra qualifier"))
    if len(parts) >= 3:
        short1 = f"{parts[0]}_{parts[-1]}"
        short2 = f"{parts[0]}_{parts[1]}"
        if short1 != slug and len(short1) >= 4:
            cands.append((short1, "try the full multi-word title"))
        if short2 != slug and short2 != short1 and len(short2) >= 4:
            cands.append((short2, "use the complete name"))
    elif len(parts) == 2:
        swapped = f"{parts[1]}_{parts[0]}"
        head0 = parts[0]
        if len(head0) >= 4 and head0 not in _STOP_TOPICS and head0 != slug:
            cands.append((head0, "include both words of the name"))
        if swapped != slug and len(swapped) <= 28:
            cands.append((swapped, "try the standard word order"))
    if not cands:
        alt_suf = suf or r.choice(_RETRY_SUFFIXES)
        if len(slug) + 1 + len(alt_suf) <= 30:
            cands.append((f"{slug}_{alt_suf}", "broaden to the main topic"))
        else:
            cands.append((f"{slug[:24]}_info", "drop the extra tag"))
    # Cap retries to at most 1 distinct alternate slug (`bad_s != slug`, never duplicate `x_x`) so
    # `<err>no set<end>` never trains infinite retry looping.
    cands = [(s, h) for s, h in cands if s and s != slug and s != f"{slug}_{slug}"]
    return cands[:1]


def _retry_steps(r, topic, slug, lead_arg, post_th, suf=None):
    """Build bounded 1-retry `<think> -> <load_err> -> <think> -> <load_ok> -> <think>` steps."""
    tries = _alt_retry_slugs(r, slug, suf=suf)
    if not tries:
        steps = [("think", _preload_think(r, f"{topic} facts", slug)), ("load_ok", slug, lead_arg)]
        if post_th:
            steps.append(("think", post_th))
        return tuple(steps)
    bad_s, last_hint = tries[0]
    th_try = r.choice((
        f"Need facts on {topic}; try {bad_s} first.",
        f"Look up {topic}: start with {bad_s}.",
        f"Check if {bad_s} has the details on {topic}.",
    ))
    th_final = r.choice((
        f"{bad_s} not found; {last_hint} -> try {slug} once.",
        f"No set for {bad_s}; try alternate slug {slug}.",
    ))
    steps = [
        ("think", th_try),
        ("load_err", bad_s, "no set"),
        ("think", th_final),
        ("load_ok", slug, lead_arg),
    ]
    if post_th:
        steps.append(("think", post_th))
    return tuple(steps)


def _miss_refusal_turn(r, tok, tid, topic, bad_slug, turn_cls):
    """Attempt `<load>bad_slug<end><err>no set<end>` -> stop -> honest refusal ONLY for explicit note/reference lookup."""
    is_single = "_" not in bad_slug
    if is_single:
        attr = r.choice(("code", "value", "status", "record", "details"))
        q = r.choice((
            f"Also, load {bad_slug} and check its {attr}.",
            f"Do you have a reference set for {topic} too?",
            f"Can you check your notes for {topic} as well?",
        ))
    else:
        q = r.choice((
            f"Also, what can you tell me about {topic}?",
            f"Do you have notes on {topic} too?",
            f"Can you check {topic} for me as well?",
            f"What happened with {topic}?",
        ))
    th1 = r.choice((
        f"{topic} is not in the loaded set -> try load {bad_slug}.",
        f"Need facts on {topic}; try loading {bad_slug}.",
        f"Check if {bad_slug} is available.",
    ))
    ans = r.choice((
        f"I don't have a reference set for {topic}.",
        f"I don't have notes loaded for {topic}, so I can't check that.",
        f"No reference set is available for {topic}.",
    ))
    parts = [p for p in bad_slug.split("_") if p]
    broader = parts[0] if (len(parts) >= 2 and len(parts[0]) >= 4 and parts[0] not in _STOP_TOPICS and parts[0] != bad_slug) else None
    if broader and r.random() < 0.30:
        th_retry = r.choice((
            f"No set for {bad_slug}. Try one broader slug -> load {broader}.",
            f"{bad_slug} returned no set; try {broader} once before stopping.",
        ))
        th2 = r.choice((
            f"Neither {bad_slug} nor {broader} exists. Stop loading and answer honestly instead of retrying.",
            f"Both {bad_slug} and {broader} returned no set; stop retrying and do not guess.",
        ))
        steps = (
            ("think", th1),
            ("load_err", bad_slug, "no set"),
            ("think", th_retry),
            ("load_err", broader, "no set"),
            ("think", th2),
        )
    else:
        th2 = r.choice((
            f"No reference set for {bad_slug}; stop loading and answer honestly instead of retrying.",
            f"{bad_slug} returned no set; do not retry the same slug or fabricate details.",
            f"Missing set {bad_slug}; stop loading and answer honestly.",
        ))
        steps = (
            ("think", th1),
            ("load_err", bad_slug, "no set"),
            ("think", th2),
        )
    return build_grounded_turn(tok, tid, q, steps, ans, turn_cls)


_RETRY_SUFFIXES = (
    "history", "notes", "details", "facts", "info", "bio", "summary",
    "river", "planet", "mission", "desert", "star", "tower", "book",
    "war", "island", "city", "country", "mountain", "sea", "2024", "2025", "overview",
)
_MISSING_TOPICS = (
    ("Alder Harbor", "alder_harbor"),
    ("Bramble Observatory", "bramble_observatory"),
    ("Kestrel Ridge", "kestrel_ridge"),
    ("Saffron Canal", "saffron_canal"),
    ("Linden Archive", "linden_archive"),
    ("Copper Mill", "copper_mill"),
    ("Vesper Station", "vesper_station"),
    ("Granite Beacon", "granite_beacon"),
    ("Halcyon Dock", "halcyon_dock"),
    ("Orchard Foundry", "orchard_foundry"),
    ("Vornix", "vornix"),
    ("Blimpet", "blimpet"),
    ("Kestrin", "kestrin"),
    ("Dravel", "dravel"),
    ("Thalor", "thalor"),
    ("Nuvra", "nuvra"),
    ("Quoril", "quoril"),
    ("Zentrix", "zentrix"),
    ("Brelin", "brelin"),
    ("Tovak", "tovak"),
)
_NOVEL_INVENTED_WORDS = (
    "Vornix", "Blimpet", "Kestrin", "Dravel", "Thalor", "Nuvra", "Quoril", "Zentrix",
    "Brelin", "Tovak", "Melnor", "Plintak", "Sornel", "Grivex", "Wemble", "Faldor",
    "Trundlewick", "Crenshaw", "Snorble", "Klavern", "Drixel", "Yorvick", "Belstrix", "Pelnor",
)

# Everyday general-knowledge / definition QA pairs for Turn-0 miss->fallback and 0-load restraint:
# teaches the model to STOP retrying `<load>` on `no set` and answer cleanly from parametric knowledge
# (or skip `<load>` altogether on basic general questions).
_GENERAL_FALLBACK_QAS = (
    ("rainbow", "How do rainbows form?", "Rainbows form when sunlight enters water droplets in the air, bends (refracts), reflects off the back of each droplet, and spreads into a spectrum of colors."),
    ("photosynthesis", "What is photosynthesis?", "Photosynthesis is the process plants use to convert sunlight, water, and carbon dioxide into glucose and oxygen."),
    ("gravity", "What is gravity?", "Gravity is the attractive force between objects with mass that keeps planets in orbit and pulls objects toward Earth."),
    ("divide", "Give me a definition for divide.", "To divide means to split or separate something into equal parts or groups, or in math to find how many times one number fits into another."),
    ("multiply", "Give me a definition for multiply.", "To multiply means to add a number to itself a given number of times, or to increase greatly in number."),
    ("evaporation", "What is evaporation?", "Evaporation is the process by which liquid water warms up and turns into water vapor in the air."),
    ("condensation", "What is condensation?", "Condensation is the process by which water vapor cools down and turns back into liquid droplets, forming clouds or dew."),
    ("mars", "What is Mars?", "Mars is the fourth planet from the Sun, known as the Red Planet because of iron oxide dust on its surface."),
    ("venus", "What is Venus?", "Venus is the second planet from the Sun and the hottest planet in the solar system due to its thick carbon dioxide atmosphere."),
    ("jupiter", "What is Jupiter?", "Jupiter is the fifth and largest planet in our solar system, a gas giant known for its Great Red Spot."),
    ("saturn", "What is Saturn?", "Saturn is the sixth planet from the Sun, a gas giant famous for its bright icy ring system."),
    ("volcano", "How does a volcano erupt?", "A volcano erupts when pressure builds up inside molten rock (magma) beneath Earth's crust and forces lava, ash, and gas through a vent."),
    ("earthquake", "What causes earthquakes?", "Earthquakes occur when stress along tectonic plate boundaries or faults releases suddenly, sending seismic waves through the ground."),
    ("magnet", "How does a magnet work?", "A magnet creates a magnetic field that attracts materials like iron, nickel, and cobalt, with opposite poles attracting and like poles repelling."),
    ("oxygen", "Why do humans need oxygen?", "Human cells use oxygen during cellular respiration to break down nutrients and release energy needed to stay alive."),
    ("seasons", "Why does Earth have seasons?", "Earth has seasons because its axis is tilted as it orbits the Sun, changing how directly sunlight hits each hemisphere during the year."),
    ("water_cycle", "What is the water cycle?", "The water cycle is the continuous movement of water through evaporation, condensation into clouds, precipitation as rain or snow, and collection on Earth."),
    ("electricity", "What is electric current?", "Electric current is the flow of electric charge, usually electrons, moving through a conductor such as a wire."),
    ("sound", "How does sound travel?", "Sound travels as vibrations moving in waves through a medium like air, water, or solid materials."),
    ("eclipse", "What is a solar eclipse?", "A solar eclipse happens when the Moon passes directly between Earth and the Sun, casting a shadow on part of Earth."),
    ("chlorophyll", "Why are most plant leaves green?", "Plant leaves look green because chlorophyll absorbs red and blue light for photosynthesis and reflects green light."),
    ("mammal", "What defines a mammal?", "A mammal is a warm-blooded vertebrate with hair or fur that feeds its young with milk."),
    ("compass", "How does a compass work?", "A compass uses a lightweight magnetized needle that aligns with Earth's magnetic field so one end points toward magnetic north."),
    ("fraction", "Give me a definition for fraction.", "A fraction represents a part of a whole, written as a numerator over a denominator."),
    ("island", "Give me a definition for island.", "An island is a piece of land completely surrounded by water."),
    ("glacier", "What is a glacier?", "A glacier is a slow-moving mass of dense ice formed from compacted snow over many years."),
    ("orbit", "Give me a definition for orbit.", "An orbit is the curved path an object follows around a star, planet, or moon under the pull of gravity."),
    ("friction", "What is friction?", "Friction is the force that resists motion when two surfaces slide or rub against each other."),
    ("fossil", "What is a fossil?", "A fossil is the preserved remains, impression, or trace of an ancient organism found in rock."),
    ("boiling", "At what temperature does water boil at sea level?", "At standard sea-level pressure, pure water boils at 100 degrees Celsius (212 degrees Fahrenheit)."),
    ("tides", "What causes ocean tides?", "Ocean tides are caused mainly by the gravitational pull of the Moon and, to a lesser extent, the Sun on Earth's oceans."),
    ("lightning", "What causes lightning?", "Lightning is a sudden discharge of static electricity that builds up between regions of a thundercloud or between a cloud and the ground."),
)


# ---------------------------------------------------------------------------
# Generator 1: Autonomous Grounded Wiki `<load>` + `<think>` (SQuAD v2)
# ---------------------------------------------------------------------------

def gen_wiki_grounded_conv(r, max_len, chunk, tok, wiki_sheets, tid_load, tid_again, tid_miss, turn_cls, conv_cls):
    """Natural-prompt Wikipedia `<load>` + `<think>` over SQuAD v2 sections with anti-shortcut `<res>ok: <lead>`."""
    max_sheet_toks = 4 * chunk - 1
    n_ws = len(wiki_sheets)
    # Pick a paragraph with a genuine named topic (anchored to its questions or opening subject; avoids "Strong"/"October")
    i1 = r.randrange(n_ws)
    topic = slug = None
    for _ in range(16):
        cand_i = r.randrange(n_ws)
        p_c, _, pos_c, _ = wiki_sheets[cand_i]
        t_c, s_c = extract_topic_from_para(p_c, pos_qas=pos_c, fallback_head=None)
        if t_c and s_c:
            i1, topic, slug = cand_i, t_c, s_c
            break
    para, h_auto, pos_t, neg_t = wiki_sheets[i1]
    sheet_txt = para if len(tok.enc(para)) <= max_sheet_toks else tok.dec(tok.enc(para)[:max_sheet_toks], specials=False)
    if not topic or not slug:
        topic, slug = extract_topic_from_para(sheet_txt, pos_qas=pos_t, fallback_head=h_auto)

    sents = split_sentences(clean_ascii(sheet_txt))
    sent1 = sents[0][:210] if sents else ""
    pos_all = list(pos_t)
    neg_all = list(neg_t)
    # Add cross-section unanswerable if section has few native ones
    if len(neg_all) < 2 and n_ws >= 3:
        for _ in range(2 - len(neg_all)):
            j = r.randrange(n_ws)
            if j != i1 and wiki_sheets[j][2]:
                neg_all.append((r.choice(wiki_sheets[j][2])[0], "it does not say"))
    r.shuffle(pos_all)
    r.shuffle(neg_all)

    # Strictly body-only QAs (answer NOT in sent1 -> forces genuine dM read even when `<res>ok: sent1` is shown!)
    s1_low = sent1.lower()
    body_only = [(q, a) for q, a in pos_all if sent1 and len(a) >= 2 and a.lower() not in s1_low]

    turns, loads, n = [], {}, 1
    sub_u = r.random()

    # Submode A (28%): Overview-then-body-dM ONLY when sent1 genuinely defines `topic` ("<Topic> is/was ...")
    # AND we have >= 1 verified body-only QA (ans absent from sent1 -> forces dM read on Turn 2+)!
    is_def_lead = bool(
        len(sents) >= 2 and body_only and len(sent1) >= 35
        and re.match(rf"^(?:The\s+)?{re.escape(topic)}(?!'s\b)\b[^.?!]{{0,65}}\b(?:is|was|are|were)\b", sent1, re.I)
    )
    if sub_u < 0.28 and is_def_lead:
        q_ov = r.choice((
            f"I'm learning about {topic}. What is {topic}?",
            f"Give me a quick overview of {topic}.",
            f"What can you tell me about {topic}?",
            f"I'm reading up on {topic}. Give me a brief summary.",
        ))
        steps0 = (
            ("think", _preload_think(r, f"overview of {topic}", slug)),
            ("load_ok", slug, sent1),
            ("think", f"Summarize {topic} from loaded lead."),
        )
        t0 = build_grounded_turn(tok, tid_load, q_ov, steps0, sent1, turn_cls)
        if n + len(t0.toks) <= max_len:
            turns.append(t0)
            loads[slug] = n + t0.loads[0][1]
            n += len(t0.toks)
        # Follow-ups strictly from body_only first (MUST read dM, not Turn 1 lead!)
        used_q = set()
        follow_pos = body_only + [qa for qa in pos_all if qa not in body_only]
        pi, ni = 0, 0
        # Roll optional extra turn ONCE per conversation (not per loop iteration!)
        want_refuse = r.random() < 0.22
        want_noload = (not want_refuse) and (r.random() < 0.20)
        extra_at = r.randint(2, 3)
        did_extra = False
        while n < max_len - 20 and (pi < len(follow_pos) or ni < len(neg_all)):
            if not did_extra and (want_refuse or want_noload) and len(turns) >= extra_at:
                did_extra = True
                if want_refuse:
                    mt, ms = r.choice(_MISSING_TOPICS)
                    t_ex = _miss_refusal_turn(r, tok, tid_miss, mt, ms, turn_cls) if ms != slug else _no_load_turn(r, tok, tid_again, turn_cls)
                else:
                    t_ex = _no_load_turn(r, tok, tid_again, turn_cls)
                if n + len(t_ex.toks) <= max_len:
                    turns.append(t_ex)
                    n += len(t_ex.toks)
                    continue
            if ni < len(neg_all) and (pi >= len(follow_pos) or r.random() < 0.34):
                q, a = neg_all[ni]
                ni += 1
                tid = tid_miss
                is_miss = True
            elif pi < len(follow_pos):
                q, a = follow_pos[pi]
                pi += 1
                if q.lower() in used_q:
                    continue
                used_q.add(q.lower())
                tid = tid_again
                is_miss = False
            else:
                break
            supp_fu = _find_supp_sent(sheet_txt, a, q)
            steps = (("think", _followup_think(r, slug, is_miss=is_miss, supp_sent=supp_fu, ans=(None if is_miss else a))),) if r.random() < 0.65 else ()
            t = build_grounded_turn(tok, tid, q, steps, a, turn_cls)
            if n + len(t.toks) > max_len:
                break
            turns.append(t)
            n += len(t.toks)
        if turns and loads:
            return conv_cls(turns, {slug: sheet_txt}, loads, tok), "wiki_overview_dm"

    # Submode B (~7%): Bounded 1-miss -> retry in <think>
    is_retry = (0.28 <= sub_u < 0.35) and len(slug) <= 24
    q0, a0 = body_only[0] if body_only else pos_all[0]
    rest_pos = [qa for qa in pos_all if qa != (q0, a0)]
    use_lead = bool(body_only and (q0, a0) == body_only[0] and r.random() < 0.45)
    lead_arg = sent1 if use_lead else None

    supp_q0 = _find_supp_sent(sheet_txt, a0, q0)
    post_q0 = _postload_think(r, slug, "the answer", has_lead=use_lead, supp_sent=supp_q0, ans=a0)
    if is_retry:
        suf = r.choice(_RETRY_SUFFIXES)
        p0 = r.choice((
            f"Check the {topic} {suf}: {q0}",
            f"I'm looking at {topic} {suf}. {q0}",
            f"From {topic} {suf}, {q0[0].lower() + q0[1:] if len(q0) > 1 and not q0[:2].isupper() else q0}",
        ))
        steps0 = _retry_steps(r, topic, slug, lead_arg, post_q0, suf=suf)
        subkind = "wiki_miss_retry"
    else:
        p0 = _auto_prompt(r, topic, q0)
        steps0 = (
            ("think", _preload_think(r, f"{topic} facts", slug)),
            ("load_ok", slug, lead_arg),
            ("think", post_q0),
        )
        subkind = "wiki_auto_load"

    t0 = build_grounded_turn(tok, tid_load, p0, steps0, a0, turn_cls)
    if n + len(t0.toks) > max_len:
        # Compact fallback if prompt + retry slightly overflowed 512
        steps0 = (("think", f"Load {slug}."), ("load_ok", slug, None))
        t0 = build_grounded_turn(tok, tid_load, _auto_prompt(r, topic, q0), steps0, a0, turn_cls)
    turns.append(t0)
    loads[slug] = n + t0.loads[0][1]
    n += len(t0.toks)

    pi, ni = 0, 0
    want_refuse = (not is_retry) and (r.random() < 0.22)
    want_noload = (not want_refuse) and (r.random() < 0.20)
    extra_at = r.randint(2, 3)
    did_extra = False
    while n < max_len - 20 and (pi < len(rest_pos) or ni < len(neg_all)):
        if not did_extra and (want_refuse or want_noload) and len(turns) >= extra_at:
            did_extra = True
            if want_refuse:
                mt, ms = r.choice(_MISSING_TOPICS)
                t_ex = _miss_refusal_turn(r, tok, tid_miss, mt, ms, turn_cls) if ms != slug else _no_load_turn(r, tok, tid_again, turn_cls)
            else:
                t_ex = _no_load_turn(r, tok, tid_again, turn_cls)
            if n + len(t_ex.toks) <= max_len:
                turns.append(t_ex)
                n += len(t_ex.toks)
                continue
        if ni < len(neg_all) and (pi >= len(rest_pos) or r.random() < 0.35):
            q, a = neg_all[ni]
            ni += 1
            tid = tid_miss
            is_miss = True
        elif pi < len(rest_pos):
            q, a = rest_pos[pi]
            pi += 1
            tid = tid_again
            is_miss = False
        else:
            break
        supp_fu2 = _find_supp_sent(sheet_txt, a, q)
        steps = (("think", _followup_think(r, slug, is_miss=is_miss, supp_sent=supp_fu2, ans=(None if is_miss else a))),) if r.random() < 0.60 else ()
        t = build_grounded_turn(tok, tid, q, steps, a, turn_cls)
        if n + len(t.toks) > max_len:
            break
        turns.append(t)
        n += len(t.toks)
    return conv_cls(turns, {slug: sheet_txt}, loads, tok), subkind


# ---------------------------------------------------------------------------
# Generator 2: True 2-Hop Chained `<load>` + `<think>` (HotpotQA + Procedural)
# ---------------------------------------------------------------------------

_PROC_PROJECTS = (
    "Cobalt", "Lantern", "Kestrel", "Bramble", "Vesper", "Meridian", "Cedar", "Granite",
    "Solstice", "Harbor", "Beacon", "Orchard", "Atlas", "Summit", "Tundra", "Quarry",
)
_PROC_ROLES = ("project", "guild", "studio", "expedition", "archive", "lab", "vessel", "clinic")
_PROC_PEOPLE = (
    "Nadia", "Owen", "Mara", "Caleb", "Tessa", "Darius", "Sonia", "Gavin",
    "Elena", "Hector", "Priya", "Lukas", "Keiko", "Mateo", "Freya", "Ronan",
    "Amina", "Devon", "Clara", "Isaac", "Nora", "Felix", "Zara", "Simon",
)
_PROC_CITIES = (
    "Oslo", "Bergen", "Lisbon", "Prague", "Kyoto", "Halifax", "Zurich", "Bremen",
    "Ghent", "Verona", "Tampere", "Cordoba", "Dunedin", "Galway", "Graz", "Pisa",
)
_PROC_CRAFTS = (
    "botanist", "cartographer", "clockmaker", "astronomer", "geologist", "archivist",
    "glassblower", "navigator", "weaver", "metallurgist", "acoustic engineer", "surveyor",
)
_PROC_TOOLS = (
    "brass sextant", "quartz prism", "copper compass", "silver caliper",
    "slate ledger", "cedar astrolabe", "iron barometer", "amber lens",
)
_PROC_AWARDS = (
    "Polaris", "Meridian", "Northstar", "Crown", "Vanguard", "Horizon", "Crest", "Summit",
)


def gen_proc_hop2_conv(r, max_len, chunk, tok, tid_load, tid_again, tid_miss, turn_cls, conv_cls):
    """Infinite synthetic 2-hop chained `<load>` + `<think>` over two linked dossiers (0 external data needed)."""
    proj_base = r.choice(_PROC_PROJECTS)
    role = r.choice(_PROC_ROLES)
    proj_name = f"{proj_base} {role}"
    slug1 = slugify(f"{proj_base}_{role}")

    lead_p, partner_p, dec_p = r.sample(_PROC_PEOPLE, 3)
    slug2 = slugify(lead_p)
    c1, c2, c3 = r.sample(_PROC_CITIES, 3)
    yr1 = r.randint(1974, 2018)
    yr2 = r.randint(1952, 1994)
    staff1 = r.randint(14, 85)
    bud1 = r.randint(12, 65) * 100
    bud2 = r.randint(15, 78) * 100
    craft = r.choice(_PROC_CRAFTS)
    tool = r.choice(_PROC_TOOLS)
    award = r.choice(_PROC_AWARDS)
    rel_label = r.choice(("director", "founder", "chief lead", "head"))

    s1 = (
        f"The {proj_name} was founded in {yr1} in {c1}. "
        f"Its {rel_label} is {lead_p}, working alongside deputy {partner_p}. "
        f"The group employs {staff1} members and runs on an annual grant of {bud1}."
    )
    s2 = (
        f"{lead_p} was born in {c2} in {yr2} and trained as a {craft}. "
        f"{lead_p} later worked in {c3}, won the {award} medal, and built a {tool}. "
        f"{lead_p}'s personal research fund totals {bud2}."
    )

    # Pick a genuine 2-hop Turn-1 question (cannot be solved from Sheet 1 alone!)
    q_kind = r.randrange(4)
    if q_kind == 0:
        q0 = f"Where was the {rel_label} of the {proj_name} born?"
        mid_th = f"{_found_prefix(r, slug1)} {rel_label} is {lead_p}; need birthplace -> load {slug2}."
        post_th = f"{_found_prefix(r, slug2)} born in {c2}."
        a0 = c2
    elif q_kind == 1:
        q0 = f"What profession did the {rel_label} of the {proj_name} train in?"
        mid_th = f"{_found_prefix(r, slug1)} {rel_label} is {lead_p}; need profession -> load {slug2}."
        post_th = f"{_found_prefix(r, slug2)} trained as a {craft}."
        a0 = craft
    elif q_kind == 2:
        q0 = f"What award did the {rel_label} of the {proj_name} win?"
        mid_th = f"{_found_prefix(r, slug1)} {rel_label} is {lead_p}; check awards -> load {slug2}."
        post_th = f"{_found_prefix(r, slug2)} won the {award} medal."
        a0 = f"{award} medal"
    else:
        tot = bud1 + bud2
        q0 = f"What is the combined total of the {proj_name} annual grant and its {rel_label}'s personal research fund?"
        mid_th = f"{_found_prefix(r, slug1)} grant={bud1}, {rel_label}={lead_p} -> load {slug2} for personal fund."
        post_th = f"{_found_prefix(r, slug2)} fund={bud2}; {bud1}+{bud2}={tot}."
        a0 = str(tot)

    retry_first = r.random() < 0.06
    if retry_first:
        short_bad = slugify(proj_base)
        steps0 = (
            ("think", f"Need {rel_label} of {proj_name}; try {short_bad} first."),
            ("load_err", short_bad, "no set"),
            ("think", f"{short_bad} not found; include the full name and load {slug1}."),
            ("load_ok", slug1, None),
            ("think", mid_th),
            ("load_ok", slug2, None),
            ("think", post_th),
        )
    else:
        steps0 = (
            ("think", f"Need {rel_label} of {proj_name} -> load {slug1}."),
            ("load_ok", slug1, None),
            ("think", mid_th),
            ("load_ok", slug2, None),
            ("think", post_th),
        )
    t0 = build_grounded_turn(tok, tid_load, q0, steps0, a0, turn_cls)
    turns = [t0]
    loads = {slug1: 1 + t0.loads[0][1], slug2: 1 + t0.loads[1][1]}
    n = 1 + len(t0.toks)

    # Follow-up turns spanning BOTH loaded sets + unanswerable + occasional miss-refusal (rolled ONCE per conv)
    follow_pos = [
        (f"What year was the {proj_name} founded?", str(yr1), slug1),
        (f"How many members does the {proj_name} employ?", str(staff1), slug1),
        (f"Who serves as deputy of the {proj_name}?", partner_p, slug1),
        (f"What year was {lead_p} born?", str(yr2), slug2),
        (f"What instrument did {lead_p} build?", tool, slug2),
        (f"Which city did {lead_p} later work in?", c3, slug2),
        (f"How many years after {lead_p} was born was the {proj_name} founded?",
         str(yr1 - yr2), f"{slug1}+{slug2}") if yr1 > yr2 else (f"What is {proj_name}'s home city?", c1, slug1),
    ]
    follow_neg = [
        (f"What university did {lead_p} attend?", "it does not say"),
        (f"What language did {partner_p} publish in?", "it does not say"),
        (f"What street is the {proj_name} headquartered on?", "it does not say"),
    ]
    r.shuffle(follow_pos)
    r.shuffle(follow_neg)
    pi = ni = 0
    want_refuse = (not retry_first) and (r.random() < 0.22)
    refuse_at = r.randint(2, 3)
    did_refuse = False
    while n < max_len - 20 and (pi < len(follow_pos) or ni < len(follow_neg)):
        if want_refuse and not did_refuse and len(turns) >= refuse_at:
            did_refuse = True
            mt, ms = r.choice(_MISSING_TOPICS)
            t_ref = _miss_refusal_turn(r, tok, tid_miss, mt, ms, turn_cls)
            if n + len(t_ref.toks) <= max_len:
                turns.append(t_ref)
                n += len(t_ref.toks)
                continue
        if ni < len(follow_neg) and (pi >= len(follow_pos) or r.random() < 0.34):
            q, a = follow_neg[ni]
            ni += 1
            steps = (("think", _followup_think(r, slug2, is_miss=True)),) if r.random() < 0.55 else ()
            t = build_grounded_turn(tok, tid_miss, q, steps, a, turn_cls)
        elif pi < len(follow_pos):
            q, a, src_s = follow_pos[pi]
            pi += 1
            if "+" in src_s:
                steps = (("think", f"{_found_prefix(r)} founded={yr1}, born={yr2}; {yr1}-{yr2}={yr1-yr2}."),)
            else:
                steps = (("think", _followup_think(r, src_s, is_miss=False)),) if r.random() < 0.45 else ()
            t = build_grounded_turn(tok, tid_again, q, steps, a, turn_cls)
        else:
            break
        if n + len(t.toks) > max_len:
            break
        turns.append(t)
        n += len(t.toks)
    return conv_cls(turns, {slug1: s1, slug2: s2}, loads, tok), "proc_hop2"


def gen_hop2_load_conv(r, max_len, chunk, tok, wiki_sheets, tid_load, tid_again, tid_miss, turn_cls, conv_cls):
    """2-hop chained `<load>` + `<think>`: real HotpotQA bridge/comparison (65% when available) or procedural 2-hop."""
    hotpot = getattr(wiki_sheets, "hotpot_items", ()) if wiki_sheets is not None else ()
    if hotpot and r.random() < 0.65:
        max_per = min(2 * chunk - 1, 4 * chunk - 1)
        kind, t1, s1, b1, t2, s2, b2, q0, a0 = r.choice(hotpot)
        sh1 = b1 if len(tok.enc(b1)) <= max_per else tok.dec(tok.enc(b1)[:max_per], specials=False)
        sh2 = b2 if len(tok.enc(b2)) <= max_per else tok.dec(tok.enc(b2)[:max_per], specials=False)
        supp_h2 = _find_supp_sent(sh2, a0, q0)
        post_h2 = _postload_think(r, s2, "the answer", has_lead=False, supp_sent=supp_h2, ans=a0)
        if kind == "bridge":
            retry_s1 = ("_" in s1) and (r.random() < 0.07)
            if retry_s1:
                first_part = _retry_steps(r, t1, s1, None, None)
                steps0 = first_part + (
                    ("think", f"{_found_prefix(r, s1)} mentions {t2}; load {s2} for the answer."),
                    ("load_ok", s2, None),
                    ("think", post_h2),
                )
            else:
                pre_b = r.choice((
                    f"No passage given; need Wikipedia facts on {t1} -> load {s1}.",
                    f"Closed-book factual question; look up {t1} -> load {s1}.",
                    f"No story context provided; load {s1} for facts on {t1}.",
                ))
                steps0 = (
                    ("think", pre_b),
                    ("load_ok", s1, None),
                    ("think", f"{_found_prefix(r, s1)} mentions {t2}; load {s2} for the answer."),
                    ("load_ok", s2, None),
                    ("think", post_h2),
                )
            subkind = "hotpot_bridge"
        else:
            retry_s1 = False
            steps0 = (
                ("think", f"No passage given; need facts on both {t1} and {t2} -> load {s1} and {s2}."),
                ("load_ok", s1, None),
                ("load_ok", s2, None),
                ("think", r.choice((
                    f"After dynamic fact loading, compare {s1} and {s2}.",
                    f"Compare the loaded facts for {s1} and {s2}.",
                    f"After loading both sets, check {s1} and {s2} to compare.",
                ))),
            )
            subkind = "hotpot_compare"
        t0 = build_grounded_turn(tok, tid_load, q0, steps0, a0, turn_cls)
        if 1 + len(t0.toks) <= max_len:
            turns = [t0]
            loads = {s1: 1 + t0.loads[0][1], s2: 1 + t0.loads[1][1]}
            n = 1 + len(t0.toks)
            # Add 1-2 short grounding follow-ups: an unanswerable miss + optional no-load / miss-refusal
            miss_q = r.choice((
                f"What street address is listed for {t1}?",
                f"What phone number is given for {t2}?",
                f"What email address is mentioned in the {t1} article?",
            ))
            t_m = build_grounded_turn(
                tok, tid_miss, miss_q,
                (("think", _followup_think(r, s1, is_miss=True)),) if r.random() < 0.6 else (),
                "it does not say", turn_cls,
            )
            if n + len(t_m.toks) <= max_len:
                turns.append(t_m)
                n += len(t_m.toks)
            if n < max_len - 48:
                u_ex = r.random()
                if (not retry_s1) and u_ex < 0.22:
                    mt, ms = r.choice(_MISSING_TOPICS)
                    if ms not in (s1, s2):
                        t_ex = _miss_refusal_turn(r, tok, tid_miss, mt, ms, turn_cls)
                        if n + len(t_ex.toks) <= max_len:
                            turns.append(t_ex)
                            n += len(t_ex.toks)
                elif u_ex < 0.28:
                    t_ex = _no_load_turn(r, tok, tid_again, turn_cls)
                    if n + len(t_ex.toks) <= max_len:
                        turns.append(t_ex)
                        n += len(t_ex.toks)
            return conv_cls(turns, {s1: sh1, s2: sh2}, loads, tok), subkind

    return gen_proc_hop2_conv(r, max_len, chunk, tok, tid_load, tid_again, tid_miss, turn_cls, conv_cls)


# ---------------------------------------------------------------------------
# Generator 3: Compute-Over-`dM` Ledger/Catalog (`<load>` + arithmetic/compare in `<think>`)
# ---------------------------------------------------------------------------

_CATALOG_ITEMS = (
    "lantern", "compass", "kettle", "satchel", "blanket", "bucket", "shovel", "mallet",
    "basket", "mirror", "padlock", "whistle", "canteen", "funnel", "chisel", "pulley",
    "anchor", "trowel", "bellows", "beaker", "tripod", "burner", "goggles", "caliper",
)
_LEDGER_DOMAINS = (
    ("camp_gear", "camp gear", "cost", "dollars", "weight", "kg"),
    ("workshop_tools", "workshop tools", "price", "dollars", "mass", "grams"),
    ("harbor_cargo", "harbor cargo", "fee", "coins", "weight", "kg"),
    ("supply_list", "supply list", "cost", "dollars", "stock", "units"),
    ("field_kit", "field kit", "cost", "dollars", "stock", "units"),
)


def gen_dm_compute_conv(r, max_len, chunk, tok, tid_load, tid_again, tid_miss, turn_cls, conv_cls):
    """Load a structured numeric ledger into `dM`, then answer multi-fact sums/diffs/comparisons in `<think>`."""
    slug, domain, attr1, unit1, attr2, unit2 = r.choice(_LEDGER_DOMAINS)
    n_items = r.randint(10, 18)
    chosen = r.sample(_CATALOG_ITEMS, n_items)
    unseen = [it for it in _CATALOG_ITEMS if it not in chosen]

    rows = []
    vals = {}
    for it in chosen:
        v1 = r.randint(6, 75)
        v2 = r.randint(4, 60)
        vals[it] = (v1, v2)
        rows.append(f"{it}: {attr1}={v1} {unit1}, {attr2}={v2} {unit2}")
    sheet_txt = f"{domain.title()} ledger:\n" + "\n".join(rows)

    def _make_compute_qa():
        kind = r.randrange(4)
        a, b = r.sample(chosen, 2)
        va1, va2 = vals[a]
        vb1, vb2 = vals[b]
        if kind == 0:  # sum of 2
            tot = va1 + vb1
            q = f"What is the combined {attr1} of the {a} and the {b}?"
            th = f"{_found_prefix(r, slug)} {a}={va1}, {b}={vb1}; {va1}+{vb1}={tot}."
            return q, th, str(tot)
        if kind == 1:  # difference of 2
            diff = abs(va1 - vb1)
            hi, lo = (va1, vb1) if va1 >= vb1 else (vb1, va1)
            q = f"What is the difference in {attr1} between the {a} and the {b}?"
            th = f"{_found_prefix(r, slug)} {a}={va1}, {b}={vb1}; {hi}-{lo}={diff}."
            return q, th, str(diff)
        if kind == 2:  # compare on attr2 (ensure distinct)
            for _ in range(10):
                if va2 != vb2:
                    break
                a, b = r.sample(chosen, 2)
                va1, va2 = vals[a]
                vb1, vb2 = vals[b]
            if va2 == vb2:
                tot = va2 + vb2
                q = f"What is the total {attr2} of the {a} and the {b}?"
                th = f"{_found_prefix(r, slug)} {a}={va2}, {b}={vb2}; {va2}+{vb2}={tot}."
                return q, th, str(tot)
            winner = a if va2 > vb2 else b
            cmp_s = f"{va2}>{vb2}" if va2 > vb2 else f"{vb2}>{va2}"
            q = f"Which has a higher {attr2}, the {a} or the {b}?"
            th = f"{_found_prefix(r, slug)} {a}={va2}, {b}={vb2}; {cmp_s} -> {winner}."
            return q, th, winner
        # sum of 3 items
        x, y, z = r.sample(chosen, 3)
        vx, vy, vz = vals[x][0], vals[y][0], vals[z][0]
        tot = vx + vy + vz
        q = f"What is the total {attr1} of the {x}, the {y}, and the {z}?"
        th = f"{_found_prefix(r, slug)} {x}={vx}, {y}={vy}, {z}={vz}; {vx}+{vy}={vx+vy}, {vx+vy}+{vz}={tot}."
        return q, th, str(tot)

    q0, th0, a0 = _make_compute_qa()
    is_retry = r.random() < 0.07
    if is_retry:
        p0 = f"Using the latest {domain} sheet, {q0[0].lower() + q0[1:]}"
        steps0 = _retry_steps(r, domain, slug, None, th0, suf=r.choice(("new", "latest", "2025")))
        subkind = "dm_compute_retry"
    else:
        p0 = r.choice((
            f"For the {domain}, {q0[0].lower() + q0[1:]}",
            f"Looking at the {domain}: {q0}",
            f"From the {domain} ledger, {q0[0].lower() + q0[1:]}",
        ))
        steps0 = (
            ("think", _preload_think(r, f"{domain} numbers", slug)),
            ("load_ok", slug, None),
            ("think", th0),
        )
        subkind = "dm_compute"

    t0 = build_grounded_turn(tok, tid_load, p0, steps0, a0, turn_cls)
    turns = [t0]
    loads = {slug: 1 + t0.loads[0][1]}
    n = 1 + len(t0.toks)

    # Roll optional refusal / no-load ONCE per conversation (not every follow-up step!)
    want_refuse = (not is_retry) and (r.random() < 0.22)
    want_noload = (not want_refuse) and (r.random() < 0.20)
    extra_step = r.randint(1, 3)
    did_extra = False
    for step_i in range(6):
        if n >= max_len - 24:
            break
        u = r.random()
        if not did_extra and (want_refuse or want_noload) and step_i == extra_step:
            did_extra = True
            if want_refuse:
                mt, ms = r.choice(_MISSING_TOPICS)
                t = _miss_refusal_turn(r, tok, tid_miss, mt, ms, turn_cls)
            else:
                t = _no_load_turn(r, tok, tid_again, turn_cls)
        elif unseen and u < 0.28:
            bad_it = r.choice(unseen)
            q_m = f"What is the {attr1} of the {bad_it}?"
            steps = (("think", f"Checked the loaded {slug} facts for {bad_it}; not listed."),) if r.random() < 0.6 else ()
            t = build_grounded_turn(tok, tid_miss, q_m, steps, "unknown", turn_cls)
        elif u < 0.72:
            it = r.choice(chosen)
            v1, v2 = vals[it]
            if r.random() < 0.5:
                q_s, a_s = f"What is the {attr1} of the {it}?", str(v1)
            else:
                q_s, a_s = f"What is the {attr2} of the {it}?", str(v2)
            steps = (("think", _followup_think(r, slug, is_miss=False)),) if r.random() < 0.35 else ()
            t = build_grounded_turn(tok, tid_again, q_s, steps, a_s, turn_cls)
        else:
            qc, thc, ac = _make_compute_qa()
            t = build_grounded_turn(tok, tid_again, qc, (("think", thc),), ac, turn_cls)
        if n + len(t.toks) > max_len:
            break
        turns.append(t)
        n += len(t.toks)

    return conv_cls(turns, {slug: sheet_txt}, loads, tok), subkind


# ---------------------------------------------------------------------------
# Generator 4: Turn-0 Miss -> Stop & General-Knowledge Fallback (cures infinite <load> loops)
# ---------------------------------------------------------------------------

def gen_turn0_miss_stop_conv(r, max_len, chunk, tok, wiki_sheets, tid_load, tid_again, tid_miss, turn_cls, conv_cls):
    """Turn 0 directly trains stopping after 1-2 `<load>...<err>no set<end>` misses on explicit load/archive
    prompts while keeping 0-load restraint on everyday general knowledge and capitalized invented/unknown words,
    followed on Turn 1+ by one real loaded sheet so `1 <= len(c.loads) <= 2` always holds."""
    u0 = r.random()
    if u0 < 0.34:
        # Explicit imperative `load <slug>` OR 2-word named place/archive -> 1 miss -> honest refusal!
        topic, slug = r.choice(_MISSING_TOPICS)
        is_single = "_" not in slug
        if is_single:
            imp_attr = r.choice(("code", "value", "status", "summary", "record", "details"))
            q0 = r.choice((
                f"load {slug} and tell me its {imp_attr}.",
                f"Load {slug} and check its {imp_attr}.",
                f"load {slug} and check its {imp_attr}.",
                f"Check your memory set for {slug} {imp_attr}.",
            ))
            ans0 = r.choice((
                f"I don't have a memory set named {slug}, so I can't look up its {imp_attr}.",
                f"There is no memory set for {slug} available.",
                f"No set named {slug} exists, so I cannot retrieve its {imp_attr}.",
            ))
            steps0 = (
                ("think", f"Check if memory set {slug} is available."),
                ("load_err", slug, "no set"),
                ("think", f"No memory set for {slug}; stop loading and answer honestly instead of retrying."),
            )
        else:
            q0 = r.choice((
                f"What can you tell me about {topic}?",
                f"Do you have notes on {topic}?",
                f"Check your notes for {topic}.",
            ))
            ans0 = r.choice((
                f"I don't have a reference set for {topic}.",
                f"No reference notes are available for {topic}, so I can't answer that.",
            ))
            parts = slug.split("_")
            broader = parts[0] if len(parts[0]) >= 4 and parts[0] != slug else None
            if broader and r.random() < 0.35:
                steps0 = (
                    ("think", f"Check if {slug} is in the store."),
                    ("load_err", slug, "no set"),
                    ("think", f"No set for {slug}; try broader name {broader} once."),
                    ("load_err", broader, "no set"),
                    ("think", f"Neither {slug} nor {broader} exists; stop loading and answer honestly."),
                )
            else:
                steps0 = (
                    ("think", f"Check if {slug} is available."),
                    ("load_err", slug, "no set"),
                    ("think", f"No reference set for {slug}; stop loading and answer honestly."),
                )
        t0 = build_grounded_turn(tok, tid_miss, q0, steps0, ans0, turn_cls)
        subkind = "turn0_miss_refuse"
    elif u0 < 0.56:
        # FF-02: Capitalized novel/invented word -> ZERO `<load>` tokens, honest unknown response!
        word = r.choice(_NOVEL_INVENTED_WORDS)
        q0 = r.choice((
            f"What is a {word}?",
            f"What does {word} mean?",
            f"Can you define {word}?",
            f"Do you know what a {word} is?",
            f"Tell me what {word} means.",
        ))
        ans0 = r.choice((
            f"I don't know what a {word} is — it's not a word I recognize. It might be a made-up word or a niche term; feel free to tell me what it means!",
            f"I don't recognize '{word}' and I'm not familiar with that word. If you invented it or have a definition in mind, let me know.",
            f"I'm not familiar with '{word}' — it isn't a word I recognize. Could it be a typo or an invented term?",
        ))
        steps0 = (
            ("think", f"'{word}' is not a word I recognize and no memory set was requested; answer honestly without loading."),
        )
        t0 = build_grounded_turn(tok, tid_again, q0, steps0, ans0, turn_cls)
        subkind = "turn0_unknown_word_noload"
    elif u0 < 0.72:
        # FF-02: Everyday general knowledge -> ZERO `<load>` tokens! (Never fire `<load>rainbow` on "How do rainbows form?")
        _, q0, ans0 = r.choice(_GENERAL_FALLBACK_QAS)
        steps0 = (("think", "I can answer this general question directly without loading a set."),) if r.random() < 0.45 else ()
        t0 = build_grounded_turn(tok, tid_again, q0, steps0, ans0, turn_cls)
        subkind = "turn0_direct_noload"
    else:
        # Explicit definition-lookup miss -> 1 miss -> stop and answer directly from general knowledge!
        def_qas = [qa for qa in _GENERAL_FALLBACK_QAS if "definition" in qa[1].lower()]
        slug, q0, ans0 = r.choice(def_qas or list(_GENERAL_FALLBACK_QAS))
        alt = f"dict_{slug}"
        steps0 = (
            ("think", f"Try loading {alt} for a definition."),
            ("load_err", alt, "no set"),
            ("think", f"No set for {alt}; stop loading and answer directly from general knowledge."),
        )
        t0 = build_grounded_turn(tok, tid_again, q0, steps0, ans0, turn_cls)
        subkind = "turn0_miss_fallback"

    # Follow with a real sheet conversation on Turn 1+ so `1 <= len(c.loads) <= 2` always holds cleanly
    rem = max_len - (1 + len(t0.toks))
    if rem >= 96:
        if wiki_sheets is not None and len(wiki_sheets) >= 2 and r.random() < 0.65:
            base_c, _ = gen_wiki_grounded_conv(r, rem, chunk, tok, wiki_sheets, tid_load, tid_again, tid_miss, turn_cls, conv_cls)
        else:
            base_c, _ = gen_dm_compute_conv(r, rem, chunk, tok, tid_load, tid_again, tid_miss, turn_cls, conv_cls)
        # Rebase base_c's load offsets by len(t0.toks)
        off = len(t0.toks)
        turns = [t0] + list(base_c.turns)
        loads = {k: v + off for k, v in base_c.loads.items()}
        if 1 + sum(len(t.toks) for t in turns) <= max_len and loads:
            return conv_cls(turns, base_c.sheets, loads, tok), subkind

    # Fallback if max_len was very tight: keep a normal wiki/compute conv with miss_refusal attached
    if wiki_sheets is not None and len(wiki_sheets) >= 2:
        return gen_wiki_grounded_conv(r, max_len, chunk, tok, wiki_sheets, tid_load, tid_again, tid_miss, turn_cls, conv_cls)
    return gen_dm_compute_conv(r, max_len, chunk, tok, tid_load, tid_again, tid_miss, turn_cls, conv_cls)


# ---------------------------------------------------------------------------
# Data Studio live sampler helper
# ---------------------------------------------------------------------------

def sample_dm_load_conv(r, max_len, chunk, tok, wiki_sheets, tid_load, tid_again, tid_miss, turn_cls, conv_cls, kind=None):
    """Sample one grounded `dM` `<load>` + `<think>` conversation across all D321 sub-families (used by Data Studio & tests)."""
    has_wiki = wiki_sheets is not None and len(wiki_sheets) >= 2
    if kind is None:
        pool = ["wiki", "hop2", "compute", "miss_stop"] if has_wiki else ["hop2", "compute", "miss_stop"]
        kind = r.choice(pool)
    if kind == "miss_stop":
        return gen_turn0_miss_stop_conv(r, max_len, chunk, tok, wiki_sheets, tid_load, tid_again, tid_miss, turn_cls, conv_cls)
    if kind == "wiki" and has_wiki:
        return gen_wiki_grounded_conv(r, max_len, chunk, tok, wiki_sheets, tid_load, tid_again, tid_miss, turn_cls, conv_cls)
    if kind == "hop2":
        return gen_hop2_load_conv(r, max_len, chunk, tok, wiki_sheets, tid_load, tid_again, tid_miss, turn_cls, conv_cls)
    return gen_dm_compute_conv(r, max_len, chunk, tok, tid_load, tid_again, tid_miss, turn_cls, conv_cls)
