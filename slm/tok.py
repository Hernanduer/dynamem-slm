"""Byte-level vocabulary plus protocol tokens, with either a legacy word list or a 3-band UTF-8 Unigram model on top.

Ids 0-255 are raw UTF-8 bytes. Protocol tokens sit above that range (256-271), so prompts and file content
never need escaping and the model cannot forge a tool result by typing text. Learned tokens, when a `Vocab`
has any, follow from id 272 (`VOCAB`).

Two modes:
1. Legacy word list (`Vocab(words)`): ASCII lowercase words + optional `ENDINGS` + `SYMBOLS`, `<cap>` for TitleCase.
2. UTF-8 Byte-Fallback Unigram (`Vocab.unigram(pieces, scores, lex_min_id, word_min_id)`):
   Three contiguous ID bands above `VOCAB = 272`:
   - Band 0 `[VOCAB .. lex_min_id)`: non-lexical gap pieces (whitespace, multi-char punct/ops, clitics, non-Latin UTF-8).
     Never inserts a space on decode; excluded from `LexEntOverlay` and swap training.
   - Band 1 `[lex_min_id .. word_min_id)`: continuation subwords (word interior/suffixes).
     Never inserts a space on decode; included in `LexEntOverlay`; excluded from swap training.
   - Band 2 `[word_min_id .. VOCAB + W)`: word-start (`▁`) pieces (whole words & word-start prefixes, incl. all 52 ASCII letters).
     On decode, inserts a single space `0x20` iff preceded by a `SPACED` byte (so start-of-turn `"Marcus"` and mid-sentence
     `" Marcus"` share the EXACT same token ID for `LexEntOverlay`, `place()`, and `swap.py`, with zero duplicate slots).
     Included in `LexEntOverlay` and swappable in `swap.py`.
   Digits `0-9` always stay raw single-byte tokens `48..57`. `<cap>` is never emitted. Roundtrip `dec(enc(s)) == s`
   is 100% bijective for all valid UTF-8 strings.
"""
import array
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import threading

PAD, BOS, USER, ASST, EOT, READ, WRITE, APPEND, LS, SEP, END, RES, ERR, LOAD, CAP, THINK = range(256, 272)
VOCAB = 272  # the base vocabulary: bytes and protocol tokens

SPECIAL = {
    PAD: "<pad>", BOS: "<bos>", USER: "<user>", ASST: "<asst>", EOT: "<eot>",
    READ: "<read>", WRITE: "<write>", APPEND: "<append>", LS: "<ls>",
    SEP: "<sep>", END: "<end>", RES: "<res>", ERR: "<err>", LOAD: "<load>", CAP: "<cap>",
    THINK: "<think>",
}
OPS = (READ, WRITE, APPEND, LS, LOAD)
HARNESS_ONLY = (PAD, BOS, USER, ASST, RES, ERR)  # only the harness may put these in the stream

LETTERS = re.compile(rb"[A-Za-z]+")
# Regular endings that a word list may hold as entries of their own, after its words (21 November, D173; the user: "build the
# middle path along with a 16k table"): "dogs" is "dog" and "-s", "walked" "walk" and "-ed". A form that the list holds whole
# stays one token; an irregular form (went, children) is a word of its own or is spelled in bytes.
ENDINGS = ("-s", "-ed", "-ing", "-er", "-est", "-ly")
# Multi-byte logical/math symbols that a word list may hold as bare single tokens (D278: "->").
# Symbols never contain ASCII letters, spaces, or `SPACED` bytes, guaranteeing exact bijective roundtrip.
SYMBOLS = ("->",)
DOUBLE = re.compile(r"[^aeiouy]*[aeiou][^aeiouwxy]")  # one vowel and a final consonant: its consonant doubles (stop, stopped)

# After one of these a word token reads with a space in front; after anything else it reads bare.
SPACED = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:)]}%")
UNK_BYTE_SCORE = -18.0
_NEG_INF = -1e300
_ASCII_ALPHA = frozenset(range(65, 91)) | frozenset(range(97, 123))
_WS_BYTES = frozenset((32, 9, 10, 13))
_CLITIC_2 = frozenset((b"re", b"ve", b"ll"))
_CLITIC_1 = frozenset((ord("s"), ord("t"), ord("d"), ord("m")))

_CPP_LIB = None
_CPP_TRIED = False
_CPP_LOCK = threading.Lock()


def _load_unigram_lib():
    """Load (compiling on-demand with g++ if available) the C++ Viterbi/EM shared library, or return None."""
    global _CPP_LIB, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_LIB
    with _CPP_LOCK:
        if _CPP_TRIED:
            return _CPP_LIB
        _CPP_TRIED = True
        here = Path(__file__).resolve().parent
        src = here / "_unigram_fast.cpp"
        if not src.exists():
            return None
        build_dir = here.parent / "build"
        so_path = build_dir / "libunigram_fast.so"
        try:
            need_build = (not so_path.exists()) or (so_path.stat().st_mtime < src.stat().st_mtime)
            if need_build:
                build_dir.mkdir(parents=True, exist_ok=True)
                tmp = build_dir / f".libunigram_fast.{os.getpid()}.so"
                res = subprocess.run(
                    ["g++", "-O3", "-shared", "-fPIC", "-std=c++17", str(src), "-o", str(tmp)],
                    capture_output=True,
                    timeout=60,
                )
                if res.returncode != 0:
                    tmp.unlink(missing_ok=True)
                    return None
                os.replace(tmp, so_path)
            lib = ctypes.CDLL(str(so_path))
            lib.utok_create.argtypes = [
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            lib.utok_create.restype = ctypes.c_void_p
            lib.utok_free.argtypes = [ctypes.c_void_p]
            lib.utok_free.restype = None
            lib.utok_encode.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.utok_encode.restype = ctypes.c_int32
            lib.utok_train_em.argtypes = [
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_double,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            lib.utok_train_em.restype = ctypes.c_int32
            _CPP_LIB = lib
        except Exception:
            _CPP_LIB = None
        return _CPP_LIB


def _word_char_len(data, pos, n):
    if pos >= n:
        return 0
    b = data[pos]
    if b in _ASCII_ALPHA:
        return 1
    if b == 0xC3 and pos + 1 < n:
        b1 = data[pos + 1]
        if (0x80 <= b1 <= 0x96) or (0x98 <= b1 <= 0xB6) or (0xB8 <= b1 <= 0xBF):
            return 2
    return 0


def _clitic_len_at(data, pos, n):
    b = data[pos]
    if b == 0x27:
        ap = 1
    elif b == 0xE2 and pos + 2 < n and data[pos + 1] == 0x80 and data[pos + 2] == 0x99:
        ap = 3
    else:
        return 0
    q = pos + ap
    if q >= n:
        return 0
    if q + 1 < n and data[q:q + 2] in _CLITIC_2:
        return (ap + 2) if _word_char_len(data, q + 2, n) == 0 else 0
    if data[q] in _CLITIC_1:
        return (ap + 1) if _word_char_len(data, q + 1, n) == 0 else 0
    return 0


def _build_py_trie(items):
    """Build nested dict trie {byte: node, None: (tid, score)} for pure-Python Viterbi parity."""
    root = {}
    for bs, tid, sc in items:
        cur = root
        for b in bs:
            nxt = cur.get(b)
            if nxt is None:
                nxt = {}
                cur[b] = nxt
            cur = nxt
        cur[None] = (tid, sc)
    return root


def _py_trie_has_prefix(root, data, start, end):
    cur = root
    for i in range(start, end):
        cur = cur.get(data[i])
        if cur is None:
            return False
        if None in cur:
            return True
    return False


def _viterbi_py(data, start, end, first_trie, rest_trie, out):
    L = end - start
    dp = [_NEG_INF] * (L + 1)
    prev_pos = [-1] * (L + 1)
    prev_tok = [-1] * (L + 1)
    dp[0] = 0.0
    for i in range(L):
        base = dp[i]
        if base <= _NEG_INF * 0.5:
            continue
        if i == 0 and first_trie is not None:
            cur = first_trie
            for j in range(L):
                cur = cur.get(data[start + j])
                if cur is None:
                    break
                hit = cur.get(None)
                if hit is not None:
                    cand = base + hit[1]
                    if cand > dp[j + 1]:
                        dp[j + 1] = cand
                        prev_pos[j + 1] = 0
                        prev_tok[j + 1] = hit[0]
        else:
            fb = base + UNK_BYTE_SCORE
            if fb > dp[i + 1]:
                dp[i + 1] = fb
                prev_pos[i + 1] = i
                prev_tok[i + 1] = data[start + i]
            cur = rest_trie
            for j in range(i, L):
                cur = cur.get(data[start + j])
                if cur is None:
                    break
                hit = cur.get(None)
                if hit is not None:
                    cand = base + hit[1]
                    if cand > dp[j + 1]:
                        dp[j + 1] = cand
                        prev_pos[j + 1] = i
                        prev_tok[j + 1] = hit[0]
    rev = []
    p = L
    while p > 0:
        rev.append(prev_tok[p])
        p = prev_pos[p]
    rev.reverse()
    out.extend(rev)


def pretokenize_utf8(data):
    """Exact pre-tokenizer shared with C++ encoder and Unigram trainer.
    Yields `(kind, chunk_bytes)` where `kind` is `'word'`, `'gap'`, or `'digit'`.
    Note: spaces absorbed by Band 2 (`SPACED + ' ' + word`) are NOT stripped here (trainer treats each
    chunk independently; length-1 space runs are never added as Band 0 pieces)."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    n, pos = len(data), 0
    while pos < n:
        wcl = _word_char_len(data, pos, n)
        if wcl > 0:
            start = pos
            pos += wcl
            while pos < n:
                sl = _word_char_len(data, pos, n)
                if sl == 0:
                    break
                pos += sl
            yield "word", data[start:pos]
            continue
        b = data[pos]
        if 48 <= b <= 57:
            yield "digit", data[pos:pos + 1]
            pos += 1
            continue
        if b in _WS_BYTES:
            start = pos
            pos += 1
            while pos < n and data[pos] in _WS_BYTES:
                pos += 1
            if pos - start > 1:
                yield "gap", data[start:pos]
            continue
        cl = _clitic_len_at(data, pos, n)
        if cl > 0:
            yield "gap", data[pos:pos + cl]
            pos += cl
            continue
        start = pos
        pos += 1
        while pos < n:
            if _word_char_len(data, pos, n) > 0:
                break
            nb = data[pos]
            if (48 <= nb <= 57) or (nb in _WS_BYTES):
                break
            if _clitic_len_at(data, pos, n) > 0:
                break
            pos += 1
        if pos - start > 1:
            yield "gap", data[start:pos]


def inflect(stem, end):
    """The form of `stem` (a lowercase word) with `end` (one of ENDINGS), by the plain rules of English spelling: an -e is
    taken off before -ed, -ing, -er, -est (made, making, nicer), a -y after a consonant becomes -i (cried, happier), a short
    word's last consonant doubles (stopped, bigger), -es after s, x, z, ch and sh. A form these rules do not make (went,
    admitted, truly) is not this stem with this ending."""
    cy = len(stem) > 1 and stem[-1] == "y" and stem[-2] not in "aeiou"
    if end == "-s":
        return stem + "es" if stem.endswith(("s", "x", "z", "ch", "sh")) else stem[:-1] + "ies" if cy else stem + "s"
    if end == "-ly":
        return stem[:-1] + "ily" if cy else stem[:-1] + "y" if len(stem) > 2 and stem.endswith("le") and stem[-3] not in "aeiou" else stem + "ly"
    if end == "-ing":
        if stem.endswith("ie"):
            return stem[:-2] + "ying"
        if len(stem) > 2 and stem.endswith("e") and not stem.endswith(("ee", "ye", "oe")):
            return stem[:-1] + "ing"
        return stem + stem[-1] + "ing" if DOUBLE.fullmatch(stem) else stem + "ing"
    suffix = end[1:]  # -ed, -er, -est
    if stem.endswith("e"):
        return stem + suffix[1:]
    if cy:
        return stem[:-1] + "i" + suffix
    return stem + stem[-1] + suffix if DOUBLE.fullmatch(stem) else stem + suffix


class Vocab:
    """A vocabulary layered above raw UTF-8 bytes (0..255) and protocol tokens (256..271).

    Legacy mode (`Vocab(words)`): ASCII lowercase word list + optional `ENDINGS` + `SYMBOLS`, using `<cap>`.
    Unigram mode (`Vocab.unigram(pieces, scores, lex_min_id, word_min_id)`): 3-band UTF-8 Byte-Fallback Unigram
    with contextual space absorption on Band 2 word-start pieces, 1-digit splitting, and zero `<cap>` tokens.
    """

    def __init__(self, words=()):
        self.is_unigram = False
        self.lex_min_id = VOCAB
        self.word_min_id = VOCAB
        self.pieces = None
        self.scores = None
        self._cpp_handle = None
        self._use_cpp = False
        self._gap_trie = self._cont_trie = self._word_trie = None
        self._word_ids = None
        self._plain_rank = None

        self.words = list(words)
        ends = [w for w in self.words if w in ENDINGS]
        syms = [w for w in self.words if w in SYMBOLS]
        self.plain = [w for w in self.words if w not in ENDINGS and w not in SYMBOLS] if (ends or syms) else self.words
        assert all(w.isascii() and w.isalpha() and w.islower() for w in self.plain), "words must be lowercase a-z"
        assert all(not any(b in SPACED or b == 32 for b in s.encode()) for s in syms), "symbols must not contain SPACED or space bytes"
        self.ids = {w.encode(): VOCAB + i for i, w in enumerate(self.words)}
        assert len(self.ids) == len(self.words), "duplicate words"
        self.ending = {self.ids[e.encode()]: e for e in ends}  # id -> ending (a list grown later, `slm.model.grow`, has words after them)
        self.symbol = {self.ids[s.encode()]: s for s in syms}  # id -> bare symbol token (e.g. "->", never swapped)
        if len(syms) == 1:
            sb = syms[0].encode()
            self._sym_one = (sb, self.ids[sb])
            self._sym_re = self._sym_map = None
        elif syms:
            self._sym_one = None
            ordered = sorted((s.encode() for s in syms), key=len, reverse=True)
            self._sym_re = re.compile(b"|".join(re.escape(b) for b in ordered))
            self._sym_map = {b: self.ids[b] for b in ordered}
        else:
            self._sym_one = self._sym_re = self._sym_map = None
        # What `enc` writes for a run of letters that is a listed word, in either of the two spellings it takes: lowercase,
        # or with a capital first letter (<cap> and the word). Any other run of letters is spelled in bytes.
        self.spelt = {**{w.encode(): (self.ids[w.encode()],) for w in self.plain},
                      **{w.capitalize().encode(): (CAP, self.ids[w.encode()]) for w in self.plain}}
        for e in ends:  # a listed word with an ending: two tokens (three with <cap>); a form listed whole stays one
            for w in self.plain:
                form, i = inflect(w, e).encode(), self.ids[w.encode()]
                if form not in self.spelt:
                    self.spelt[form] = (i, self.ids[e.encode()])
                    self.spelt[form.capitalize()] = (CAP, i, self.ids[e.encode()])

    @classmethod
    def unigram(cls, pieces, scores, lex_min_id, word_min_id, use_cpp=True):
        """Construct a 3-band UTF-8 Byte-Fallback Unigram `Vocab`."""
        obj = cls.__new__(cls)
        obj._init_unigram(pieces, scores, lex_min_id, word_min_id, use_cpp=use_cpp)
        return obj

    def _init_unigram(self, pieces, scores, lex_min_id, word_min_id, use_cpp=True):
        self.is_unigram = True
        self.pieces = [p.encode("utf-8") if isinstance(p, str) else bytes(p) for p in pieces]
        self.scores = [float(s) for s in scores]
        n = len(self.pieces)
        assert len(self.scores) == n, "pieces and scores length mismatch"
        self.lex_min_id = int(lex_min_id)
        self.word_min_id = int(word_min_id)
        assert VOCAB <= self.lex_min_id <= self.word_min_id <= VOCAB + n, (
            f"invalid band bounds: VOCAB={VOCAB}, lex={self.lex_min_id}, word={self.word_min_id}, total={VOCAB + n}"
        )
        # Validate no empty pieces, no digits in Band 0, and no duplicates within a band
        seen_gap, seen_cont, seen_word = set(), set(), set()
        gap_items, cont_items, word_items = [], [], []
        self.words = []
        self.ending = {}
        self.symbol = {}
        self.spelt = {}
        self._sym_one = self._sym_re = self._sym_map = None
        self._word_ids = {}
        plain_scored = []

        for i, (pb, sc) in enumerate(zip(self.pieces, self.scores)):
            assert pb, f"empty piece at index {i}"
            tid = VOCAB + i
            txt = pb.decode("utf-8", "replace")
            if tid < self.lex_min_id:
                assert not any(48 <= b <= 57 for b in pb), f"Band 0 piece {pb!r} contains an ASCII digit"
                assert pb not in seen_gap, f"duplicate Band 0 piece {pb!r}"
                seen_gap.add(pb)
                gap_items.append((pb, tid, sc))
                self.words.append(txt)
                if txt in SYMBOLS:
                    self.symbol[tid] = txt
            elif tid < self.word_min_id:
                assert pb not in seen_cont, f"duplicate Band 1 piece {pb!r}"
                seen_cont.add(pb)
                cont_items.append((pb, tid, sc))
                self.words.append(txt)
            else:
                assert pb not in seen_word, f"duplicate Band 2 piece {pb!r}"
                seen_word.add(pb)
                word_items.append((pb, tid, sc))
                self._word_ids[pb] = tid
                self.words.append("\u2581" + txt)
                if pb.isascii() and txt.isalpha() and txt.islower():
                    plain_scored.append((sc, txt))

        self.ids = self._word_ids
        # Order `plain` from highest score (most frequent) to lowest score (rarest) so SPAN & COMMON match legacy semantics
        plain_scored.sort(key=lambda kv: (-kv[0], kv[1]))
        self.plain = [w for _, w in plain_scored]
        self._plain_rank = {w: r for r, w in enumerate(self.plain)}

        # Pure-Python tries (always tiny and fast to build, needed if C++ disabled/unavailable)
        self._gap_trie = _build_py_trie(gap_items)
        self._cont_trie = _build_py_trie(cont_items)
        self._word_trie = _build_py_trie(word_items)

        self._use_cpp = bool(use_cpp)
        self._cpp_handle = None
        self._cpp_tls = threading.local()
        if self._use_cpp:
            self._init_cpp_handle()

    def _init_cpp_handle(self):
        if self._cpp_handle is not None or not self.is_unigram:
            return
        lib = _load_unigram_lib()
        if lib is None:
            return
        n = len(self.pieces)
        blob = b"".join(self.pieces)
        offs = array.array("i")
        cur = 0
        for p in self.pieces:
            offs.append(cur)
            cur += len(p)
        offs.append(cur)
        sc_arr = array.array("d", self.scores)
        blob_arr = array.array("B", blob if blob else b"\x00")
        self._cpp_handle = lib.utok_create(
            n,
            blob_arr.buffer_info()[0],
            offs.buffer_info()[0],
            sc_arr.buffer_info()[0],
            VOCAB,
            self.lex_min_id,
            self.word_min_id,
        )

    def __del__(self):
        h = getattr(self, "_cpp_handle", None)
        if h is not None:
            self._cpp_handle = None
            lib = _CPP_LIB
            if lib is not None:
                try:
                    lib.utok_free(h)
                except Exception:
                    pass

    def __getstate__(self):
        if not self.is_unigram:
            return {"mode": "legacy", "words": self.words}
        return {
            "mode": "unigram",
            "pieces": self.pieces,
            "scores": self.scores,
            "lex_min_id": self.lex_min_id,
            "word_min_id": self.word_min_id,
            "use_cpp": self._use_cpp,
        }

    def __setstate__(self, state):
        if state.get("mode") == "unigram":
            self._init_unigram(
                state["pieces"],
                state["scores"],
                state["lex_min_id"],
                state["word_min_id"],
                use_cpp=state.get("use_cpp", True),
            )
        else:
            self.__init__(state["words"])

    def to_dict(self):
        """Serializable dict for `vocab.pt` checkpoints (backward compatible with legacy `{"words": ...}`)."""
        if not self.is_unigram:
            return {"words": self.words}
        return {
            "mode": "unigram",
            "pieces": self.pieces,
            "scores": self.scores,
            "lex_min_id": self.lex_min_id,
            "word_min_id": self.word_min_id,
        }

    @classmethod
    def from_dict(cls, d):
        """Reconstruct a legacy or Unigram `Vocab` from a `vocab.pt` dict."""
        if d.get("mode") == "unigram":
            return cls.unigram(d["pieces"], d["scores"], d["lex_min_id"], d["word_min_id"])
        return cls(d["words"])

    def save_file(self, path):
        """Save Unigram vocabulary to a standalone JSON file (hex-free UTF-8 strings + scores + band bounds)."""
        assert self.is_unigram, "save_file is for Unigram vocabs (legacy word lists are plain text)"
        payload = {
            "mode": "unigram",
            "version": 1,
            "vocab_base": VOCAB,
            "lex_min_id": self.lex_min_id,
            "word_min_id": self.word_min_id,
            "pieces": [p.decode("utf-8") for p in self.pieces],
            "scores": [round(s, 7) for s in self.scores],
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    @classmethod
    def load_file(cls, path, use_cpp=True):
        """Load a standalone Unigram `.json` file (or a legacy whitespace-separated word list if not JSON)."""
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        if raw.lstrip().startswith("{"):
            d = json.loads(raw)
            assert d.get("mode") == "unigram", f"unrecognized vocab JSON mode in {path}"
            return cls.unigram(
                [s.encode("utf-8") for s in d["pieces"]],
                d["scores"],
                d["lex_min_id"],
                d["word_min_id"],
                use_cpp=use_cpp,
            )
        return cls(raw.split())

    def hash_key(self, idx):
        """Exact spelling key passed to `slm.model.hash_id` for table row `idx` (0..len(self)-1).
        Band 2 word-start pieces are prefixed with UTF-8 `▁` so Band 1 `in` and Band 2 `▁in` never collide."""
        if not self.is_unigram:
            return self.words[idx]
        if VOCAB + idx >= self.word_min_id:
            return b"\xe2\x96\x81" + self.pieces[idx]
        return self.pieces[idx]

    def fixed_ids(self):
        """Token IDs that swap training must leave unswapped (legacy: endings & symbols; Unigram: Band 0 & Band 1)."""
        if not self.is_unigram:
            return tuple((*self.ending, *self.symbol))
        return range(VOCAB, self.word_min_id)

    def is_topic_word(self, word, common=500):
        """Whether lowercase `word` is a known content word rarer than the `common` most frequent words."""
        if not self.is_unigram:
            return self.ids.get(word.encode(), 0) >= VOCAB + common
        return self._plain_rank.get(word, -1) >= common

    def __len__(self):
        return len(self.pieces) if self.is_unigram else len(self.words)

    def __contains__(self, word):
        return word.encode("utf-8") in (self._word_ids if self.is_unigram else self.ids)

    def bare(self, s):
        """Whether a run of letters is multi-token / non-word (legacy: spelled in bytes; Unigram: not a single Band 2 word)."""
        if self.is_unigram:
            b = s.encode("utf-8")
            return b not in self._word_ids and len(self.enc(s)) > 1
        return s.encode() not in self.spelt if self.ending else s not in self

    def _emit_gap(self, out, chunk):
        if self._sym_one is not None:
            pat, sid = self._sym_one
            if pat not in chunk:
                out.extend(chunk)
                return
            pos, step = 0, len(pat)
            while True:
                hit = chunk.find(pat, pos)
                if hit < 0:
                    if pos < len(chunk):
                        out.extend(chunk[pos:])
                    return
                if hit > pos:
                    out.extend(chunk[pos:hit])
                out.append(sid)
                pos = hit + step
        else:
            pos, smap = 0, self._sym_map
            for sm in self._sym_re.finditer(chunk):
                a, b = sm.span()
                if a > pos:
                    out.extend(chunk[pos:a])
                out.append(smap[sm.group()])
                pos = b
            if pos < len(chunk):
                out.extend(chunk[pos:])

    def _enc_unigram_py(self, data):
        """Bit-exact pure-Python reference implementation of 3-band UTF-8 Unigram Viterbi encoding."""
        n = len(data)
        if not n:
            return []
        out = []
        pos = 0
        gap_t, cont_t, word_t = self._gap_trie, self._cont_trie, self._word_trie
        while pos < n:
            wcl = _word_char_len(data, pos, n)
            if wcl > 0:
                start = pos
                pos += wcl
                while pos < n:
                    sl = _word_char_len(data, pos, n)
                    if sl == 0:
                        break
                    pos += sl
                has_b2 = _py_trie_has_prefix(word_t, data, start, pos)
                if has_b2 and start >= 2 and data[start - 1] == 32 and data[start - 2] in SPACED:
                    out.pop()
                    _viterbi_py(data, start, pos, word_t, cont_t, out)
                elif has_b2 and (start == 0 or data[start - 1] not in SPACED):
                    _viterbi_py(data, start, pos, word_t, cont_t, out)
                else:
                    _viterbi_py(data, start, pos, None, cont_t, out)
                continue

            b = data[pos]
            if 48 <= b <= 57:
                out.append(b)
                pos += 1
                continue

            if b in _WS_BYTES:
                start = pos
                pos += 1
                while pos < n and data[pos] in _WS_BYTES:
                    pos += 1
                if pos - start == 1:
                    out.append(b)
                else:
                    _viterbi_py(data, start, pos, None, gap_t, out)
                continue

            cl = _clitic_len_at(data, pos, n)
            if cl > 0:
                _viterbi_py(data, pos, pos + cl, None, gap_t, out)
                pos += cl
                continue

            start = pos
            pos += 1
            while pos < n:
                if _word_char_len(data, pos, n) > 0:
                    break
                nb = data[pos]
                if (48 <= nb <= 57) or (nb in _WS_BYTES):
                    break
                if _clitic_len_at(data, pos, n) > 0:
                    break
                pos += 1
            if pos - start == 1:
                out.append(data[start])
            else:
                _viterbi_py(data, start, pos, None, gap_t, out)
        return out

    def _enc_unigram_cpp(self, data):
        n = len(data)
        if not n:
            return []
        buf = getattr(self._cpp_tls, "out", None)
        if buf is None or len(buf) < n:
            cap = 1024
            while cap < n:
                cap <<= 1
            buf = array.array("i", [0]) * cap
            self._cpp_tls.out = buf
        out_ptr, _ = buf.buffer_info()
        in_arr = array.array("B", data)
        in_ptr, _ = in_arr.buffer_info()
        k = _CPP_LIB.utok_encode(self._cpp_handle, in_ptr, n, out_ptr)
        return buf[:k].tolist()

    def enc(self, text):
        """Encode UTF-8 `text` into token IDs (exact bijective roundtrip `dec(enc(text)) == text`)."""
        data = text.encode("utf-8")
        if self.is_unigram:
            if self._cpp_handle is not None and _CPP_LIB is not None:
                return self._enc_unigram_cpp(data)
            return self._enc_unigram_py(data)
        if not self.ids:
            return list(data)
        out, last, spelt, has_sym = [], 0, self.spelt, bool(self.symbol)
        for m in LETTERS.finditer(data):
            at, end = m.span()
            if at > last:
                if has_sym:
                    self._emit_gap(out, data[last:at])
                else:
                    out.extend(data[last:at])
            last = end
            got = spelt.get(m.group())
            if got is not None and at:
                if data[at - 1] == 32 and at >= 2 and data[at - 2] in SPACED:
                    out.pop()  # the space is implied by the word token
                elif data[at - 1] in SPACED:
                    got = None  # a word token here would read with a space that is not there
            out.extend(m.group() if got is None else got)
        if last < len(data):
            if has_sym:
                self._emit_gap(out, data[last:])
            else:
                out.extend(data[last:])
        return out

    def dec(self, ids, specials=True):
        if self.is_unigram:
            out, buf = [], bytearray()
            pieces, w_lo, hi = self.pieces, self.word_min_id, VOCAB + len(self.pieces)
            for i in ids:
                if i < 256:
                    buf.append(i)
                elif VOCAB <= i < w_lo:
                    buf += pieces[i - VOCAB]
                elif w_lo <= i < hi:
                    if buf and buf[-1] in SPACED:
                        buf.append(32)
                    buf += pieces[i - VOCAB]
                else:
                    out.append(buf.decode("utf-8", "replace"))
                    buf = bytearray()
                    if specials:
                        out.append(SPECIAL.get(i, f"<{i}>"))
            out.append(buf.decode("utf-8", "replace"))
            return "".join(out)

        out, buf, cap, stem = [], bytearray(), False, None  # stem: (the word just written, where it starts, capitalised)
        for i in ids:
            if i in self.ending:  # an ending: the word just written takes it; after anything else, its letters bare
                if stem is not None:
                    word, at, capd = stem
                    form = inflect(word, self.ending[i]).encode()
                    buf[at:] = form.capitalize() if capd else form
                else:
                    buf += self.ending[i][1:].encode()
                stem = None
            elif i in self.symbol:
                buf += self.symbol[i].encode()
                stem = None
            elif i < 256:
                buf.append(i)
                stem = None
            elif VOCAB <= i < VOCAB + len(self.words):
                word = self.words[i - VOCAB]
                if buf and buf[-1] in SPACED:
                    buf.append(32)
                stem = (word, len(buf), cap)
                buf += word.capitalize().encode() if cap else word.encode()
            elif i != CAP or not self.words:  # a protocol token ends the segment
                out.append(buf.decode("utf-8", "replace"))
                buf = bytearray()
                stem = None
                if specials:
                    out.append(SPECIAL.get(i, f"<{i}>"))
            cap = i == CAP
        out.append(buf.decode("utf-8", "replace"))
        return "".join(out)


BYTES = Vocab()
enc, dec = BYTES.enc, BYTES.dec  # plain bytes, for models without a word list
