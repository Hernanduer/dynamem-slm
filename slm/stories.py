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

# The mixed text's dialogues and instructions are given as the turns they are, where every text used to be a story asked for
# (the night of 18 November; a review's idea, docs/reviews/2026-11-18-model-performance-gemini-neon.md, I4; adopted on the
# user's "adopt the improvements as they come in"):
#     <user>Mom: Sweetie, that box looks too heavy for you. Let me help.<asst>Child: No, I can do it! I'm strong!<eot>
#     <user>Tell what drink goes well with a certain food.\nChicken with cheese<asst>A good drink to have with ...<eot>
# Why. Wrapped as "tell a story ...", open text taught the model English and nothing about being asked: what a user says in
# training was the tasks' own wordings. From scratch on the mixed text (docs/RESULTS.md, "Two reviews of the model's cost"):
# questions in the two wordings never trained are answered 87.2% and 77.7% of the time against 73.0% and 66.6%, the test
# sets and the stories level, at no cost in speed.
# data/mix/mix1-train.txt holds its sources one after another (mix1.manifest.json), so a text's number says its source:
# the number of texts in the file -> (the first text after a part, how the part's texts are given). A corpus that is not
# listed here is stories, as before.
PARTS = {700181: ((449980, "story"), (560005, "talk"), (611463, "ask"), (700181, "story"))}  # TinyStories and SimpleStories; TinyDialogues; TinyHelen's instructions; the rest (the file's last text is empty: 700,180 texts)


def given(corpus, i):
    """How text i of the corpus is given: "story", "talk" (lines said in turn) or "ask" (an instruction and what it gets)."""
    for end, how in PARTS.get(len(corpus), ()):
        if i < end:
            return how
    return "story"


def pairs(r, text, how, tok):
    """What the user says and what is answered, for a text given as `how`: one pair for a story or an instruction, a pair
    for every two lines of a dialogue (from its first line or its second, drawn: either speaker is answered)."""
    lines = text.split("\n")
    if how == "ask" and len(lines) > 1:  # the instruction, with what it is to be done to when a short line of that follows
        cut = 2 if len(lines) > 2 and len(lines[1]) <= 60 else 1
        return [("\n".join(lines[:cut]), "\n".join(lines[cut:]))]
    if how == "talk" and len(lines) > 2:
        return [(lines[k], lines[k + 1]) for k in range(r.randrange(2), len(lines) - 1, 2)]
    return [(request(r, text, tok), text)]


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
    """Open text as turns, filling max_len tokens; the last one is cut off where the room ends. A story is one turn;
    a dialogue is a turn for every two of its lines and an instruction a turn of its own (`pairs`)."""
    turns, n = [], 1
    while n < max_len - 8:
        text = ""
        while not text:
            i = r.randrange(len(corpus))
            text = corpus[i]
        for prompt, text in pairs(r, text, given(corpus, i), tok):
            if n >= max_len - 8:
                break
            head, tail = [USER] + tok.enc(prompt) + [ASST], tok.enc(text) + [EOT]
            toks = (head + tail)[:max_len - n]
            turns.append(Turn(STORY, prompt, text, toks, ([0] * len(head) + [1] * len(tail))[:len(toks)], {}, {}, []))
            n += len(toks)
    return Conv(turns, {}, {}, tok)
