"""Byte-level vocabulary plus protocol tokens, and optionally a word list on top.

Ids 0-255 are raw bytes. Protocol tokens sit above that range, so prompts and file content
never need escaping and the model cannot forge a tool result by typing text. Word tokens, when
a `Vocab` has any, follow from id 272.
"""
import re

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
# After one of these a word token reads with a space in front; after anything else it reads bare.
SPACED = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:)]}%")


class Vocab:
    """A list of lowercase words that get one token each; all other text stays bytes.

    A word token stands for the word plus the single space before it when it follows a letter,
    digit or closing punctuation ("the cat." is three tokens), and for the bare word anywhere
    else: at the start of a segment, after a newline, a quote, a bracket or an explicit space.
    <cap> in front capitalises it. A listed word that directly follows a letter-like byte with no
    space ("a.txt", "x2cat") is spelled in bytes instead. Every text therefore has exactly one
    encoding and decodes back to itself.

    A list may end with endings (`ENDINGS`, entries such as "-s"): then a run of letters that is no listed word but is a
    listed word with an ending (`inflect`) is the word's token and the ending's ("dogs": dog -s; "Walked": <cap> walk -ed),
    the first word of the list that makes it where two do. `words` is every entry, in the table's order; `plain` the words
    without the endings, which tasks draw from; `ending` the endings' ids (swap training leaves them as they are).
    """

    def __init__(self, words=()):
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

    def __len__(self):
        return len(self.words)

    def __contains__(self, word):
        return word.encode() in self.ids

    def bare(self, s):
        """Whether a run of letters is spelled in bytes: no listed word, and no listed word with an ending."""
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

    def enc(self, text):
        """Every run of letters is looked up once (`spelt`); the bytes between runs are copied as they are (with any
        registered `SYMBOLS` collapsed to single tokens). (Until 19 November every byte that is not a letter was a match
        of its own, and a run was lowered and capitalised to be looked up: three quarters of the time the loader's workers
        spent making a batch. The same ids for every text: build/es1, the check of the exact speed rewrites.)"""
        data = text.encode("utf-8")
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
