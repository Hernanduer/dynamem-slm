"""Simple English as training data: stories from a text corpus, wrapped as conversation turns.

    <user>tell a story about dog and ball<asst>Once upon a time ...<eot>

The corpus is one text file of stories separated by <|endoftext|> (the TinyStories layout).
"""
import mmap
import os
import re

import numpy as np

from .tasks import KINDS, Conv, Turn
from .tok import ASST, EOT, USER, VOCAB

END = b"<|endoftext|>"
STORY = KINDS.index("story")
TIDY = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "…": "..."})
COMMON = 400  # words listed before this rank are too common to make a topic


class Corpus:
    """Random access to the stories of one file. The index of story offsets is built on first use
    and kept next to the file."""

    def __init__(self, path):
        self.path, self._map = path, None
        if not os.path.exists(path + ".idx.npy"):
            with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                cuts, at = [0], m.find(END)
                while at >= 0:
                    cuts.append(at + len(END))
                    at = m.find(END, cuts[-1])
                np.save(path + ".idx.npy", np.array(cuts + [len(m)], np.int64))
        self.cuts = np.load(path + ".idx.npy")

    def __getstate__(self):  # each data worker opens its own map
        return {**self.__dict__, "_map": None}

    def __len__(self):
        return len(self.cuts) - 1

    def __getitem__(self, i):
        if self._map is None:
            with open(self.path, "rb") as f:
                self._map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        text = self._map[self.cuts[i]:self.cuts[i + 1]].decode("utf-8", "replace").replace(END.decode(), "")
        return "\n".join(filter(None, (" ".join(line.split()) for line in text.translate(TIDY).split("\n"))))


def request(r, text, tok):
    """What the user asked for: a story, half the time about up to three of its less common words."""
    if r.random() < 0.5:
        return r.choice(("tell a story", "write a story", "story"))
    topics = sorted({w for w in re.findall(r"[a-z]+", text.lower()) if tok.ids.get(w.encode(), 0) >= VOCAB + COMMON})
    if not topics:
        return "tell a story"
    return "tell a story about " + " and ".join(r.sample(topics, min(len(topics), r.randint(1, 3))))


def story_conv(r, corpus, max_len, tok):
    """Stories, one per turn, filling max_len tokens; the last one is cut off where the room ends."""
    turns, n = [], 1
    while n < max_len - 8:
        text = ""
        while not text:
            text = corpus[r.randrange(len(corpus))]
        prompt = request(r, text, tok)
        head, tail = [USER] + tok.enc(prompt) + [ASST], tok.enc(text) + [EOT]
        toks = (head + tail)[:max_len - n]
        turns.append(Turn(STORY, prompt, text, toks, ([0] * len(head) + [1] * len(tail))[:len(toks)], {}, {}, []))
        n += len(toks)
    return Conv(turns, {}, {}, tok)
