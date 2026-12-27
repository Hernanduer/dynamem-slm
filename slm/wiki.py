"""Grounded Wikipedia lookup for SLM's `<load>` harness (D274, +0 base weights).

Provides:
  - Deterministic sentence splitting & short-lead extraction (`extract_brief_and_lead`, `extract_lead`)
  - Offline SQLite index (`LocalWikiIndex`) built from the local Simple + Full English Wikipedia corpora
    already on disk (`data/mix10b-src/`), with FTS5 fallback (~2-5 ms per lookup)
  - Opt-in live Wikipedia REST + MediaWiki TextExtracts fetcher (`fetch_live_wikipedia`) for `chat.py --wiki-live`
"""
import json
import os
import re
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .tok import BYTES

TIDY = str.maketrans({
    "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
})

_ABBREV = frozenset({
    "mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "inc", "ltd", "co", "corp",
    "vs", "etc", "eg", "ie", "no", "fig", "vol", "al", "approx", "est",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "u.s", "u.k", "e.g", "i.e", "a.m", "p.m", "b.c", "a.d", "ph.d",
})
_BAD_TITLE_SUFFIX = re.compile(
    r"\((song|album|film|movie|band|ep|single|tv series|video game|novel|magazine|disambiguation)\)\s*$",
    re.I,
)
_DISAMBIG_RE = re.compile(r"\b(may refer to|can refer to|most commonly refers to|is the name of several)\b", re.I)
_MEDIA_BRIEF_RE = re.compile(r'^(?:"|.{1,50}\bis (?:a |the )?(?:\w+ )?(?:song|album|single|film|movie|ep|novel|video game)\b)', re.I)
_PAREN_CLUTTER = re.compile(r"\s*\([^)]{0,120}(?:;|listen|pronounced|IPA|/|born\s+\d|died\s+\d)[^)]{0,120}\)")
_NON_ASCII_PAREN = re.compile(r"\s*\([^)]*[^\x00-\x7f][^)]*\)")
_SLUG_STRIP = re.compile(r"[^a-z0-9_.-]+")
_USER_AGENT = "slm-local-harness/1.0 (https://localhost; local research model)"

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DATA_ROOT = _REPO_ROOT / "data" if (_REPO_ROOT / "data").exists() else Path("/home/lucas/agents/slm/data")
DEFAULT_WIKI_DB = _DATA_ROOT / "wiki/local_wiki.sqlite"
DEFAULT_SIMPLE_WIKI = next(
    (p for p in (
        _DATA_ROOT / "mix18/train/simple_wiki-train.txt",
        _DATA_ROOT / "mix17/train/simple_wiki-train.txt",
        _DATA_ROOT / "mix10b-src/clean-simple_english_wikipedia-train.txt",
    ) if p.exists()),
    _DATA_ROOT / "mix18/train/simple_wiki-train.txt",
)
DEFAULT_FULL_WIKI = next(
    (p for p in (
        _DATA_ROOT / "mix18/train/wikipedia_en-train.txt",
        _DATA_ROOT / "mix17/train/wikipedia_en-train.txt",
        _DATA_ROOT / "mix10b-src/wikipedia_en-train.txt",
    ) if p.exists()),
    _DATA_ROOT / "mix18/train/wikipedia_en-train.txt",
)
DEFAULT_WIKTIONARY = _DATA_ROOT / "dict/simplewiktionary/defs.tsv"
_BAD_DICT_DEF = re.compile(
    r"^(plural|past|present|comparative|superlative|alternative|misspelling|abbreviation|short|diminutive|"
    r"feminine|masculine|form|variant|obsolete|archaic)\s+(of|for|spelling|tense|participle)\b",
    re.I,
)


def slugify(topic):
    """Normalize a topic or page title to a clean `NAME_RE`-compatible lowercase slug (`<= 32` chars)."""
    s = str(topic or "").strip().translate(TIDY).lower()
    s = re.sub(r"^(?:the|a|an)\s+", "", s)
    s = re.sub(r"[\s/:-]+", "_", s)
    s = _SLUG_STRIP.sub("", s).strip("_.-")
    s = re.sub(r"_+", "_", s)
    if not s:
        return ""
    if not s[0].isalnum():
        s = "t_" + s
    return s[:32].rstrip("_.-")


def clean_ascii(text):
    """Sanitize Wikipedia text to clean plain ASCII while preserving paragraph newlines."""
    if not text:
        return ""
    s = text.translate(TIDY)
    s = _NON_ASCII_PAREN.sub("", s)
    s = _PAREN_CLUTTER.sub("", s)
    s = re.sub(r"\[\d+\]", "", s)
    s = s.encode("ascii", "ignore").decode("ascii")
    lines = []
    for raw in s.replace("\r\n", "\n").split("\n"):
        ln = " ".join(raw.split()).strip()
        if ln:
            lines.append(ln)
    return "\n".join(lines)


def split_sentences(text):
    """Abbreviation-aware plain-text sentence splitter returning complete sentences."""
    if not text:
        return []
    out = []
    for para in text.split("\n"):
        p = para.strip()
        # Skip short bare section headings (e.g. "History", "Geography", "References")
        if len(p) < 20 and not p.endswith((".", "!", "?")):
            continue
        start = 0
        n = len(p)
        i = 0
        while i < n:
            ch = p[i]
            if ch in ".!?" and (i + 1 == n or p[i + 1] == " "):
                # Decimal number (e.g. "4.5")
                if ch == "." and i > 0 and i + 1 < n and p[i - 1].isdigit() and p[i + 1].isdigit():
                    i += 1
                    continue
                # Extract token immediately before period
                j = i - 1
                while j >= start and (p[j].isalnum() or p[j] == "."):
                    j -= 1
                tok = p[j + 1:i].lower().rstrip(".")
                # Guard single-letter initials ("J. K.") and known abbreviations ("Aug.", "e.g.", "U.S.")
                is_abbr = ch == "." and (
                    tok in _ABBREV
                    or (len(tok) == 1 and tok.isalpha())
                    or ("." in tok and all(len(part) <= 2 for part in tok.split(".") if part))
                )
                if not is_abbr:
                    sent = p[start:i + 1].strip()
                    if len(sent) >= 12:
                        out.append(sent)
                    start = i + 1
                    while start < n and p[start] == " ":
                        start += 1
                    i = start
                    continue
            i += 1
        rem = p[start:].strip()
        if len(rem) >= 20 and rem.endswith((".", "!", "?")):
            out.append(rem)
    return out


def _pack_sentences(sents, max_chars):
    """Pack complete sentences up to `max_chars`; if even the first sentence exceeds `max_chars`, trim cleanly."""
    if not sents:
        return ""
    chosen = []
    used = 0
    for s in sents:
        add = len(s) + (1 if chosen else 0)
        if chosen and used + add > max_chars:
            break
        if not chosen and len(s) > max_chars:
            cut = s[:max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:- ")
            return (cut + ".") if cut else s[:max_chars]
        chosen.append(s)
        used += add
    return " ".join(chosen)


def extract_lead(text, max_chars=260, skip_first=False):
    """Extract a clean 1-3 sentence grounded lead (`<= max_chars`) from plain Wikipedia text."""
    sents = split_sentences(clean_ascii(text))
    if not sents:
        return ""
    pool = sents[1:] if (skip_first and len(sents) >= 2) else sents
    return _pack_sentences(pool, max_chars)


def extract_brief_and_lead(text, brief_max=150, lead_max=260):
    """Split cleaned Wikipedia text into `(brief_sent1, expanded_lead)` for 2-turn offer-then-load.
    `brief` is Sentence 1 (`<= brief_max`); `lead` packs Sentences 1..3 (`<= lead_max`) for `<res>ok: <lead><end>`
    (and `extra_lead` packs Sentences 2..4 when Turn 1 already gave Sentence 1)."""
    sents = split_sentences(clean_ascii(text))
    if len(sents) < 2:
        return "", ""
    brief = _pack_sentences(sents[:1], brief_max)
    lead = _pack_sentences(sents[1:], lead_max)
    if not lead:
        lead = _pack_sentences(sents, lead_max)
    return brief, lead


def _parse_simple_wiki_doc(raw):
    """Parse one `clean-simple_english_wikipedia-train.txt` entry -> `(title, body)` or `None`."""
    if "<|reply|>" not in raw:
        return None
    head, _, body = raw.partition("<|reply|>")
    head = head.strip()
    m = re.match(r"^Tell me about\s+(.+?)[.?!]?\s*$", head, re.I)
    if not m:
        return None
    return m.group(1).strip(), body.strip()


def _parse_full_wiki_doc(raw):
    """Parse one `wikipedia_en-train.txt` entry (`Title\\nBody...`) -> `(title, body)` or `None`."""
    lines = raw.strip().split("\n", 1)
    if len(lines) < 2:
        return None
    title, body = lines[0].strip(), lines[1].strip()
    if not (1 <= len(title) <= 80) or not body:
        return None
    return title, body


def _iter_eos_docs(path):
    """Stream `<|endoftext|>`-separated documents from a plain text corpus file."""
    sep = "<|endoftext|>"
    buf = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(sep)
            buf = parts.pop()
            for p in parts:
                if p.strip():
                    yield p
    if buf.strip():
        yield buf


def _rank_candidate(title, source, body_len, brief=""):
    """Higher tuple wins on slug collision: prefer clean non-media titles, SimpleWiki when substantial, longer bodies."""
    is_media_disamb = 1 if (_BAD_TITLE_SUFFIX.search(title) or _MEDIA_BRIEF_RE.search(brief)) else 0
    has_paren = 1 if "(" in title else 0
    # Prefer Simple English Wikipedia when it has a solid multi-paragraph article (>= 500 chars), else longest body
    prefer_simple = 1 if (source == "simple" and body_len >= 500) else 0
    return (-is_media_disamb, -has_paren, prefer_simple, body_len)


def _load_wiktionary_rows(dict_path):
    """Parse Simple English Wiktionary `defs.tsv` into clean grouped `(slug, word, brief, lead, body)` rows."""
    if not dict_path or not Path(dict_path).exists():
        return []
    grouped = {}  # slug -> (word, [(pos, clean_def), ...])
    for raw in Path(dict_path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.split("\t")
        if len(parts) < 3:
            continue
        word, pos, defn = parts[0].strip(), parts[1].strip().lower(), parts[2].strip()
        if not (2 <= len(word) <= 24) or not re.fullmatch(r"[A-Za-z][A-Za-z -]*", word):
            continue
        sl = slugify(word)
        if not sl or len(sl) < 2:
            continue
        d = clean_ascii(defn)
        d = re.sub(r"\s+([.,;:!?])", r"\1", d).strip()
        if len(d) < 16 or _BAD_DICT_DEF.search(d):
            continue
        if not d.endswith((".", "!", "?")):
            d += "."
        rec = grouped.setdefault(sl, [word.lower(), []])
        if d not in [x[1] for x in rec[1]] and len(rec[1]) < 6:
            rec[1].append((pos, d))
    rows = []
    for sl, (word, senses) in sorted(grouped.items()):
        if not senses:
            continue
        brief = _pack_sentences([senses[0][1]], 150)
        lead = _pack_sentences([d for _, d in senses], 260)
        body = "\n".join(f"{word} ({pos}): {d}" for pos, d in senses)[:1500]
        if len(brief) >= 16 and len(lead) >= 16:
            rows.append((sl, word, brief, lead, body))
    return rows


def build_index(out_db=DEFAULT_WIKI_DB, simple_path=DEFAULT_SIMPLE_WIKI, full_path=DEFAULT_FULL_WIKI,
                dict_path=DEFAULT_WIKTIONARY, max_body_chars=2400):
    """Build the offline SQLite + FTS5 Wikipedia & SimpleWiktionary index from local corpora."""
    out_db = Path(out_db)
    out_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = out_db.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    best = {}  # slug -> (rank_tuple, title, source, brief, lead, res_lead, body, body_len)
    sources = []
    if simple_path and Path(simple_path).exists():
        sources.append(("simple", Path(simple_path), _parse_simple_wiki_doc))
    if full_path and Path(full_path).exists():
        sources.append(("enwiki", Path(full_path), _parse_full_wiki_doc))

    for src_name, path, parser in sources:
        for raw in _iter_eos_docs(path):
            parsed = parser(raw)
            if not parsed:
                continue
            title, body_raw = parsed
            if title.lower().startswith("list of ") or len(title) > 70:
                continue
            slug = slugify(title)
            if not slug or len(slug) < 2:
                continue
            body_clean = clean_ascii(body_raw)
            if len(body_clean) < 160 or _DISAMBIG_RE.search(body_clean[:260]) or len(re.findall(r"\([^)]{2,30}\),", body_clean[:450])) >= 2:
                continue
            brief, lead = extract_brief_and_lead(body_clean, brief_max=150, lead_max=260)
            if len(brief) < 20 or len(lead) < 30:
                continue
            # Also store a self-contained lead (starts from sent 1, <= 260 chars) for live `<res>ok: <lead><end>`
            res_lead = extract_lead(body_clean, max_chars=260, skip_first=False)
            if len(res_lead) < 30:
                res_lead = lead
            body_trim = body_clean[:max_body_chars]
            # Keep clean sentence/line boundary when truncating body
            if len(body_clean) > max_body_chars:
                cut = body_trim.rfind(".")
                if cut >= max_body_chars // 2:
                    body_trim = body_trim[:cut + 1]
            rank = _rank_candidate(title, src_name, len(body_clean), brief)
            prev = best.get(slug)
            if prev is None or rank > prev[0]:
                best[slug] = (rank, title, src_name, brief, lead, res_lead, body_trim, len(body_clean))

    dict_rows = _load_wiktionary_rows(dict_path)

    con = sqlite3.connect(str(tmp_db))
    try:
        con.executescript("""
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            CREATE TABLE articles (
                slug TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                brief TEXT NOT NULL,
                lead TEXT NOT NULL,
                res_lead TEXT NOT NULL,
                body TEXT NOT NULL,
                body_len INTEGER NOT NULL
            );
            CREATE TABLE dictionary (
                slug TEXT PRIMARY KEY,
                word TEXT NOT NULL,
                brief TEXT NOT NULL,
                lead TEXT NOT NULL,
                body TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE articles_fts USING fts5(slug UNINDEXED, title, content='articles', content_rowid='rowid');
        """)
        rows = [
            (slug, title, src, brief, lead, res_lead, body, blen)
            for slug, (_, title, src, brief, lead, res_lead, body, blen) in sorted(best.items())
        ]
        con.executemany(
            "INSERT INTO articles(slug, title, source, brief, lead, res_lead, body, body_len) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        if dict_rows:
            con.executemany(
                "INSERT INTO dictionary(slug, word, brief, lead, body) VALUES (?, ?, ?, ?, ?)",
                dict_rows,
            )
        con.execute("INSERT INTO articles_fts(articles_fts) VALUES('rebuild')")
        con.commit()
    finally:
        con.close()
    os.replace(tmp_db, out_db)
    return len(best)


_LOAD_STOPWORDS = frozenset(
    "what who whom whose which where when why how "
    "the a an is are was were be been being am "
    "do does did have has had can could will would shall should may might must "
    "it its this that these those i me my mine you your yours he him his she her hers "
    "we us our ours they them their theirs "
    "yes no not ok okay sure thanks thank hi hey hello bye please sorry "
    "well just very really so too also here there now then "
    "and or but if of in on at to for with by from about into out up down over under "
    "again more some any all none both each other such only same than".split()
)


def is_stopword_query(query):
    """True when `query` is a bare conversational stopword / interrogative (without an explicit `dict_`/`def_` prefix)."""
    sl = slugify(query)
    if not sl:
        return True
    if any(sl.startswith(p) and len(sl) > len(p) for p in ("dict_", "def_", "define_")):
        return False
    return len(sl) <= 1 or sl in _LOAD_STOPWORDS


class LocalWikiIndex:
    """Fast read-only SQLite lookup over local Wikipedia articles (`< 5 ms` per query)."""

    def __init__(self, db_path=DEFAULT_WIKI_DB):
        self.db_path = Path(db_path)
        self._con = None

    def _conn(self):
        if self._con is None:
            self._con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
            self._con.row_factory = sqlite3.Row
        return self._con

    def close(self):
        if self._con is not None:
            self._con.close()
            self._con = None

    def __len__(self):
        if not self.db_path.exists():
            return 0
        return int(self._conn().execute("SELECT COUNT(*) FROM articles").fetchone()[0])

    def _lookup_dict(self, con, sl):
        cands = [sl]
        if sl.endswith("ies") and len(sl) > 4:
            cands.append(sl[:-3] + "y")
        if sl.endswith("ing") and len(sl) > 5:
            stem = sl[:-3]
            cands.extend((stem, stem + "e"))
            if len(stem) >= 3 and stem[-1] == stem[-2]:
                cands.append(stem[:-1])
        if sl.endswith("ed") and len(sl) > 4:
            cands.extend((sl[:-2], sl[:-1]))
            if sl.endswith("ied"):
                cands.append(sl[:-3] + "y")
        if sl.endswith("es") and len(sl) > 3:
            cands.append(sl[:-2])
        if sl.endswith("s") and len(sl) > 3:
            cands.append(sl[:-1])
        row = None
        try:
            for cand in dict.fromkeys(cands):
                row = con.execute("SELECT slug, word, brief, lead, body FROM dictionary WHERE slug = ?", (cand,)).fetchone()
                if row is not None:
                    break
        except sqlite3.OperationalError:
            return None
        if row is None:
            return None
        return {
            "slug": f"dict_{row['slug']}"[:32],
            "title": row["word"],
            "source": "wiktionary",
            "brief": row["brief"],
            "lead": row["lead"],
            "res_lead": row["lead"],
            "body": row["body"],
            "body_len": len(row["body"]),
        }

    def lookup(self, query):
        """Resolve `query` (slug, `dict_<word>` / `def_<word>`, or natural topic phrase) -> dict or None."""
        if not self.db_path.exists():
            return None
        sl = slugify(query)
        if not sl:
            return None
        con = self._conn()
        # 0) Explicit dictionary prefix (`dict_divide`, `def_divide`, or `define_divide`) -> Wiktionary first, else articles
        explicit_dict = False
        for pref in ("dict_", "def_", "define_"):
            if sl.startswith(pref) and len(sl) > len(pref):
                explicit_dict = True
                bare = sl[len(pref):]
                hit_d = self._lookup_dict(con, bare)
                if hit_d is not None:
                    return hit_d
                sl = bare
                break
        if not explicit_dict and (len(sl) <= 1 or sl in _LOAD_STOPWORDS):
            return None
        # 1) Exact slug + simple singular/plural/compact variants in Wikipedia articles
        cands = [sl]
        if sl.endswith("ies") and len(sl) > 4:
            cands.append(sl[:-3] + "y")
        if sl.endswith("es") and len(sl) > 3:
            cands.append(sl[:-2])
        if sl.endswith("s") and len(sl) > 3:
            cands.append(sl[:-1])
        else:
            cands.append(sl + "s")
        if "_" in sl:
            cands.append(sl.replace("_", ""))
        for cand in dict.fromkeys(cands):
            row = con.execute(
                "SELECT slug, title, source, brief, lead, res_lead, body, body_len FROM articles WHERE slug = ?",
                (cand,),
            ).fetchone()
            if row is not None:
                return dict(row)
        # 2) Exact SimpleWiktionary match before loose FTS5 (grounds verbs/adjectives like 'divide')
        for cand in dict.fromkeys(cands):
            hit_d = self._lookup_dict(con, cand)
            if hit_d is not None:
                return hit_d
        # 3) FTS5 title search (all content tokens must match; reject pure-stopword phrases like "who_are_you")
        words = [w for w in re.findall(r"[a-z0-9]+", sl.replace("_", " ")) if len(w) >= 2]
        content_words = [w for w in words if w not in _LOAD_STOPWORDS]
        if not content_words:
            return None
        fts_q = " AND ".join(f'"{w}"' for w in content_words[:4])
        try:
            rows = con.execute(
                """
                SELECT a.slug, a.title, a.source, a.brief, a.lead, a.res_lead, a.body, a.body_len
                FROM articles_fts f
                JOIN articles a ON a.rowid = f.rowid
                WHERE articles_fts MATCH ?
                ORDER BY length(a.title) ASC, a.body_len DESC
                LIMIT 5
                """,
                (fts_q,),
            ).fetchall()
            if rows:
                return dict(rows[0])
        except sqlite3.OperationalError:
            pass
        # 3b) M24-15 suffix-strip fallback (`nile_river` -> `nile`, `penicillin_notes` -> `penicillin`, `sahara_desert` -> `sahara`)
        # Only fires AFTER exact slug + exact dict + full FTS5 all-token match miss!
        _STRIP_SFX = (
            "_notes", "_facts", "_info", "_summary", "_article", "_bio", "_page", "_history",
            "_guide", "_details", "_overview", "_river", "_desert", "_planet", "_mountain",
            "_island", "_city", "_country", "_ocean", "_continent", "_element", "_star", "_mission",
        )
        for sfx in _STRIP_SFX:
            if sl.endswith(sfx) and len(sl) - len(sfx) >= 3:
                stem_sl = sl[:-len(sfx)].rstrip("_")
                if stem_sl and stem_sl not in _LOAD_STOPWORDS:
                    row = con.execute(
                        "SELECT slug, title, source, brief, lead, res_lead, body, body_len FROM articles WHERE slug = ?",
                        (stem_sl,),
                    ).fetchone()
                    if row is not None:
                        return dict(row)
                    hit_d = self._lookup_dict(con, stem_sl)
                    if hit_d is not None:
                        return hit_d
        return None

    def sample_dict_pool(self, max_items=25000):
        """Return deterministic `(slug, word, brief, lead, body)` SimpleWiktionary entries (`dict_<slug>` prefix,
        avoiding Python `def_` keyword collisions) for definition training."""
        if not self.db_path.exists():
            return ()
        try:
            rows = self._conn().execute(
                "SELECT slug, word, brief, lead, body FROM dictionary WHERE length(slug) <= 20 AND length(brief) >= 20 ORDER BY slug LIMIT ?",
                (int(max_items),),
            ).fetchall()
            return tuple((f"dict_{r['slug']}"[:32], r["word"], r["brief"], r["lead"], r["body"]) for r in rows)
        except sqlite3.OperationalError:
            return ()

    def sample_pool(self, min_body=320, max_items=20000):
        """Return a deterministic list of clean encyclopedic `(slug, title, brief, lead, res_lead, body)` tuples for
        training (de-biasing pop-media stubs like 'X is a 2000 song by...' so 'tell me about music' stays grounded)."""
        if not self.db_path.exists():
            return ()
        rows = self._conn().execute(
            """
            SELECT slug, title, brief, lead, res_lead, body
            FROM articles
            WHERE body_len >= ? AND length(slug) <= 24 AND title NOT LIKE '%(%'
            ORDER BY CASE WHEN source = 'simple' THEN 0 ELSE 1 END, body_len DESC
            LIMIT ?
            """,
            (int(min_body), int(max_items) * 2),
        ).fetchall()
        media_skip = re.compile(
            r"\bis (?:a|an|the) (?:\d{4} )?(?:[\w-]+\s+){0,3}"
            r"(?:song|album|single|film|movie|band|television|tv series|video game|episode|novel|footballer|soccer player)\b",
            re.I,
        )
        out = []
        for r in rows:
            if media_skip.search(r["brief"]):
                continue
            out.append((r["slug"], r["title"], r["brief"], r["lead"], r["res_lead"], r["body"]))
            if len(out) >= int(max_items):
                break
        return tuple(out)


def _http_json(url, timeout=3.5):
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def fetch_live_wikipedia(query, timeout=3.5, max_body_chars=2400):
    """Opt-in live Wikipedia lookup via REST summary + MediaWiki TextExtracts (only called when `--wiki-live` is set).
    Returns `{slug, title, source, brief, lead, res_lead, body}` or None on miss/error."""
    raw_q = str(query or "").strip().replace("_", " ")
    if not raw_q:
        return None

    def _get_summary(title_str):
        enc = urllib.parse.quote(title_str.replace(" ", "_"), safe="")
        try:
            data = _http_json(f"https://en.wikipedia.org/api/rest_v1/page/summary/{enc}", timeout=timeout)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None
        if not isinstance(data, dict) or data.get("type") == "disambiguation" or not data.get("extract"):
            return None
        return data

    summary = _get_summary(raw_q)
    if summary is None:
        # Single opensearch fallback to resolve canonical Wikipedia title (e.g. "space ships" -> "Spacecraft")
        try:
            q_enc = urllib.parse.quote(raw_q, safe="")
            os_res = _http_json(
                f"https://en.wikipedia.org/w/api.php?action=opensearch&search={q_enc}&limit=3&format=json",
                timeout=timeout,
            )
            titles = os_res[1] if isinstance(os_res, list) and len(os_res) >= 2 else []
            for cand in titles:
                summary = _get_summary(cand)
                if summary is not None:
                    break
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None
    if summary is None:
        return None

    canon_title = str(summary.get("title") or raw_q).strip()
    extract_clean = clean_ascii(summary.get("extract", ""))
    if len(extract_clean) < 25:
        return None

    # Fetch fuller plain-text body for dM/LexEnt ingestion
    body_clean = extract_clean
    try:
        t_enc = urllib.parse.quote(canon_title, safe="")
        mw = _http_json(
            f"https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&exchars={max_body_chars + 400}&titles={t_enc}&format=json",
            timeout=timeout,
        )
        pages = mw.get("query", {}).get("pages", {})
        for pg in pages.values():
            ext = clean_ascii(pg.get("extract", ""))
            if len(ext) > len(body_clean):
                body_clean = ext[:max_body_chars]
                if len(ext) > max_body_chars:
                    cut = body_clean.rfind(".")
                    if cut >= max_body_chars // 2:
                        body_clean = body_clean[:cut + 1]
                break
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        pass

    brief, lead = extract_brief_and_lead(body_clean, brief_max=150, lead_max=260)
    res_lead = extract_lead(extract_clean, max_chars=260, skip_first=False) or lead
    if not brief:
        brief = extract_lead(extract_clean, max_chars=150, skip_first=False)
    return {
        "slug": slugify(query) or slugify(canon_title),
        "title": canon_title,
        "source": "wiki-live",
        "brief": brief,
        "lead": lead or res_lead,
        "res_lead": res_lead,
        "body": body_clean,
    }


if __name__ == "__main__":
    n = build_index()
    idx = LocalWikiIndex()
    print(f"Built {DEFAULT_WIKI_DB} with {n:,} clean Wikipedia articles ({DEFAULT_WIKI_DB.stat().st_size / 2**20:.1f} MB)")
    for q in ("space", "space ships", "music", "gravity", "australia", "mars", "magnifying glass", "dinosaurs"):
        hit = idx.lookup(q)
        if hit:
            print(f"  {q:18s} -> [{hit['source']}] {hit['title']!r} (slug={hit['slug']!r}, {len(hit['body'])}c)")
            print(f"      brief   : {hit['brief']}")
            print(f"      res_lead: {hit['res_lead']}")
        else:
            print(f"  {q:18s} -> MISS")
