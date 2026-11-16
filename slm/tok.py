"""Byte-level vocabulary plus protocol tokens, and optionally a word list on top.

Ids 0-255 are raw bytes. Protocol tokens sit above that range, so prompts and file content
never need escaping and the model cannot forge a tool result by typing text. Word tokens, when
a `Vocab` has any, follow from id 272.
"""
import re

PAD, BOS, USER, ASST, EOT, READ, WRITE, APPEND, LS, SEP, END, RES, ERR, LOAD, CAP = range(256, 271)
VOCAB = 272  # the base vocabulary: bytes and protocol tokens, one id spare

SPECIAL = {
    PAD: "<pad>", BOS: "<bos>", USER: "<user>", ASST: "<asst>", EOT: "<eot>",
    READ: "<read>", WRITE: "<write>", APPEND: "<append>", LS: "<ls>",
    SEP: "<sep>", END: "<end>", RES: "<res>", ERR: "<err>", LOAD: "<load>", CAP: "<cap>",
}
OPS = (READ, WRITE, APPEND, LS, LOAD)
HARNESS_ONLY = (PAD, BOS, USER, ASST, RES, ERR)  # only the harness may put these in the stream


PIECE = re.compile(rb"[A-Za-z]+|[^A-Za-z]", re.S)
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
    """

    def __init__(self, words=()):
        self.words = list(words)
        assert all(w.isascii() and w.isalpha() and w.islower() for w in self.words), "words must be lowercase a-z"
        self.ids = {w.encode(): VOCAB + i for i, w in enumerate(self.words)}
        assert len(self.ids) == len(self.words), "duplicate words"

    def __len__(self):
        return len(self.words)

    def __contains__(self, word):
        return word.encode() in self.ids

    def enc(self, text):
        data, out = text.encode("utf-8"), []
        if not self.ids:
            return list(data)
        for m in PIECE.finditer(data):
            t, at = m.group(), m.start()
            wid = self.ids.get(t.lower()) if t in (t.lower(), t.capitalize()) else None
            if wid is not None and at:
                if data[at - 1] == 32 and at >= 2 and data[at - 2] in SPACED:
                    out.pop()  # the space is implied by the word token
                elif data[at - 1] in SPACED:
                    wid = None  # a word token here would read with a space that is not there
            if wid is None:
                out.extend(t)
            else:
                out.extend([wid] if t == t.lower() else [CAP, wid])
        return out

    def dec(self, ids, specials=True):
        out, buf, cap = [], bytearray(), False
        for i in ids:
            if i < 256:
                buf.append(i)
            elif VOCAB <= i < VOCAB + len(self.words):
                word = self.words[i - VOCAB].encode()
                if buf and buf[-1] in SPACED:
                    buf.append(32)
                buf += word.capitalize() if cap else word
            elif i != CAP or not self.words:  # a protocol token ends the segment
                out.append(buf.decode("utf-8", "replace"))
                buf = bytearray()
                if specials:
                    out.append(SPECIAL.get(i, f"<{i}>"))
            cap = i == CAP
        out.append(buf.decode("utf-8", "replace"))
        return "".join(out)


BYTES = Vocab()
enc, dec = BYTES.enc, BYTES.dec  # plain bytes, for models without a word list
