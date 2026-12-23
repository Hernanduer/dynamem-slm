"""Simple English as training data: stories from a text corpus, wrapped as conversation turns.

    <user>tell a story about dog and ball<asst>Once upon a time ...<eot>

The corpus is one text file of stories separated by <|endoftext|> (the TinyStories layout).
"""
import bisect
import hashlib
import json
import mmap
import os
import re
from pathlib import Path

import numpy as np

from .tasks import KINDS, Conv, Turn
from .tok import ASST, END as END_TOK, EOT, ERR, LOAD, RES, THINK, USER, VOCAB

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
# What is no story is no longer asked for as one, and the turns are cleaned (19 November; a review's item 5,
# docs/reviews/2026-11-19-data-gemini-neon.md; measured on the file by runs/diag/g5_checks.py):
#     <user>Sweetie, that box looks too heavy for you. Let me help.<asst>No, I can do it! I'm strong!<eot>
#     <user>explain boxes and circles<asst>Lesson: Learning about Boxes and Circles\n## Chapter 1: What is a Box? ...<eot>
#     <user>write some lines about grocery<asst>I feel like going to sleep.\nCan you lend me your lighter? ...<eot>
# Why. "Mom:" and "Child:" and the quotes around a whole line were a fifth of the dialogues' tokens (16.9% and 2.5%), and
# the names (sibling, babysitter, grandparent) the most frequent words spelled in bytes of the whole text. The line after
# an instruction was taken for its input by length alone, which gave the user the reply's first line or the reply the
# input in 23.0% of the 51,458 instructions (`reply`: 10.1%). And "tell a story" was also asked of 17,111 pieces of
# textbooks, of 60,000 texts of 12 sentences that have nothing to do with each other and of 11,606 pieces of books and
# of film talk, so that it did not ask for a story only. (The manifest counts the last three together: the first textbook,
# text 623,069, was found by reading the texts around it.)
PARTS = {700181: ((299980, "story"), (449980, "story"), (560005, "talk"), (611463, "ask"), (623069, "page"), (640180, "lesson"), (700181, "lines")),
         652632: ((299980, "story"), (449980, "story"), (560005, "talk"), (610434, "ask"), (622040, "page"), (639151, "lesson"), (649151, "lines"), (652632, "qa")),
         986231: ((299980, "story"), (449980, "story"), (560005, "talk"), (610434, "ask"), (622040, "page"), (639151, "lesson"), (642631, "qa"), (842631, "qa"), (843611, "qa"), (861674, "qa"), (867364, "page"), (869541, "page"), (886754, "lesson"), (986231, "story")),
         1109135: ((299980, "story"), (449980, "story"), (560005, "talk"), (610434, "ask"), (622040, "page"), (639151, "lesson"), (642631, "qa"), (842631, "qa"), (849550, "qa"), (882485, "qa"), (891573, "qa"), (895590, "qa"), (903818, "page"), (969807, "page"), (1009701, "lesson"), (1109135, "story")),
         1098350: ((299980, "story"), (449980, "story"), (560005, "talk"), (610434, "ask"), (622040, "page"), (639151, "lesson"), (642631, "qa"), (842631, "qa"), (849550, "qa"), (882485, "qa"), (891573, "qa"), (895590, "qa"), (959626, "page"), (998916, "lesson"), (1098350, "story"))}  # TinyStories; SimpleStories; TinyDialogues; TinyHelen's instructions, its film talk and books in pieces, its textbooks in pieces; Tatoeba's sentences, 12 a text (the file's last text is empty: 700,180 texts)
# Each part's share of the open text's tokens, and its tokens a text as `story_conv` lays a text out (21 November, D167; the
# user: "Rebalance bucket sampling ... e.g., ~25% TinyStories, 20% SimpleStories, 25% TinyDialogues, 18-20% TinyHelen
# instructions, 8% lessons/pages, <=2% Tatoeba"). A text is drawn from a part drawn by share / tokens a text, then evenly
# within it (`pick`). Until then texts were drawn evenly over the file, so a part's share of the tokens was its share of
# the texts times its length: 37.6, 27.7, 19.1, 4.8, 2.9, 3.3 and 4.6% (build/mixw/shares-mix1.txt, 2,000 texts a part;
# its tokens a text below). Pages and lessons share their 8% as they shared their tokens before.
SHARES = {700181: ((25.0, 232.4), (20.0, 342.7), (25.0, 322.0), (20.0, 174.1), (3.75, 471.7), (4.25, 358.7), (2.0, 142.0)),
          # mix2 (D167): the same, less a point from each kind of story and one from Tatoeba, now 10,000 texts, for 3% of
          # FairytaleQA, 3,480 texts of a passage and its questions (only 32.8 of a text's 433 tokens are answered: the rest is
          # read); its tokens a text from build/mixw/shares-mix2.txt. Proposed by main, adopted by the user (D168).
          652632: ((24.0, 232.4), (19.0, 342.7), (25.0, 322.0), (20.0, 172.1), (3.75, 471.4), (4.25, 358.8), (1.0, 141.5), (3.0, 432.9)),
          # mix3 (D170, D171): mix2 less Tatoeba, with e-SNLI, QASC, SocialIQA, TinyHelen's wiki, Simple English Wikipedia,
          # Cosmopedia's young_children (openstax, stanford) and TinyStories-Instruct; tokens a text from build/mixw/shares-mix3.txt.
          # Gemini's groups where the data allows (stories 30, dialogues 20, instructions 14); a small source at about 5 passes in
          # 26,000 steps at most (FairytaleQA kept at its adopted 3%); what SQuAD v2, BoolQ and the small QA sets cannot fill
          # goes to e-SNLI (to 14%) and the explanations (to 17.5%). Proposed by main, to be adopted by the user.
          986231: ((9.0, 232.4), (15.0, 342.7), (20.0, 322.0), (14.0, 172.1), (2.6, 471.4), (3.5, 358.8), (3.0, 428.2), (14.0, 54.9), (0.2, 120.8), (1.2, 41.7), (1.5, 248.3), (1.0, 300.2), (9.0, 784.5), (6.0, 273.0)),
          # mix4 (D174): mix3's sources gated again with the list they are trained with (runs/diag/words/16384-endings.txt, D173),
          # SQuAD v2 and BoolQ in; tokens a text with that list (build/mixw/shares-mix4.txt). Gemini's groups where the data allows
          # (stories 30, dialogues 20, instructions 14, SQuAD v2 + BoolQ 6), a small source at about 5 passes at most (FairytaleQA
          # at 2%); QA 22.9%, the rest to the explanations. Proposed by main and adopted by the user, FairytaleQA at 2 (D175: "Drop
          # fairytale to 2%, adopt the rest"): the shares are weights, so the 99 they sum to are drawn as a whole.
          1109135: ((9.0, 242.0), (15.0, 356.9), (20.0, 297.3), (14.0, 165.8), (2.0, 444.4), (2.5, 335.4), (2.0, 361.2), (12.0, 54.3), (1.0, 104.6), (1.9, 37.1), (5.0, 386.8), (1.0, 173.2), (1.1, 231.0), (2.5, 365.7), (4.0, 710.7), (6.0, 282.4)),
          # mix5 (21 November): mix4 less TinyHelen wiki (61% upstream 2-letter ALLCAPS entity redactions; its 1.1 shifted
          # to e-SNLI +0.5 -> 12.5 and Simple English Wikipedia +0.6 -> 3.1), with SimpleWiki rebuilt to repair missing
          # leading subjects and convert to standard ASCII, and Cosmopedia converted to standard ASCII (build/mixw/shares-mix5.txt).
          1098350: ((9.0, 242.0), (15.0, 356.9), (20.0, 297.3), (14.0, 165.8), (2.0, 444.4), (2.5, 335.4), (2.0, 361.2), (12.5, 54.3), (1.0, 104.6), (1.9, 37.1), (5.0, 386.8), (1.0, 173.2), (3.1, 356.2), (4.0, 710.1), (6.0, 287.5))}
DRAW = {n: [sum(s / t for s, t in shares[:k + 1]) for k in range(len(shares))] for n, shares in SHARES.items()}  # cumulative
# A text that marks its turns (mix2, 21 November: the instructions with their reply apart, FairytaleQA's questions over a
# passage): a line `<|reply|>` ends what the user says, a line `<|user|>` begins the user's next turn (`marked`).
REPLY, NEXT = "<|reply|>", "<|user|>"
# How a text that is no exchange is asked for: three plain ways, and the ways that name words of it. The words are words
# of the 4,096-word list ("sentences" is in no list: nine bytes a request, so they are "lines").
ASKED = {"story": (("tell a story", "write a story", "story"), ("tell a story about ",)),
         "page": (("write a page", "a page of a book", "page"), ("write a page about ",)),
         "lesson": (("teach me something", "give a lesson", "lesson"), ("explain ", "teach me about ")),
         "lines": (("write some lines", "give some lines", "lines"), ("write some lines about ", "give some lines about ")),
         "code": (("write code", "write a program", "code"), ("write code for ", "write a program about "))}
NAME = re.compile(r"^[^:]{1,30}:\s*")  # who says a line of a dialogue: "Mom: ", "Older Sibling: "
ASIDE = re.compile(r"\*[^*]*\*|\([^)]*\)")  # what is done and not said: *giggles*, (Dad enters the room)
ITEM = re.compile(r"\d+[.)]|[-*•] ")  # a line of a list


def given(corpus, i):
    """How text i of the corpus is given: "talk" (lines said in turn), "ask" (an instruction and what it gets), "qa"
    (questions over a passage, marked), or as what is asked for: "story", "page" (a piece of a book), "lesson", "lines"
    (sentences, each for itself). A corpus made with `how` (a held-out file of one source, train.py --held) gives every text so."""
    if getattr(corpus, "how", None):
        return corpus.how
    if getattr(corpus, "_parts", None) is not None:
        k = bisect.bisect_right(corpus._ends, i)
        return corpus._parts[k]["how"]
    for end, how in PARTS.get(len(corpus), ()):
        if i < end:
            return how
    return "story"


def said(line):
    """What a line of a dialogue says: without the speaker's name, without what is done and not said, without the quotes
    around the whole of it. Nothing for a line that no speaker is named for (what happens in between, a row of dashes,
    the rest of a line the file cut) and for one in which nothing is said."""
    line, named = NAME.subn("", ASIDE.sub(" ", line).strip())
    line = " ".join(line.split())
    if line[:1] == line[-1:] == '"' and line.count('"') == 2:
        line = line[1:-1].strip()
    return line if named and re.search(r"\w", line) else ""


def reply(lines):
    """The line of an instruction's text at which the reply starts. The file has the instruction, in a third of the texts
    a line that it is to be done to, and the reply, one below the other with nothing to tell them apart
    (runs/colab/mix_text.py). So the second line is the reply's when nothing follows it, when it is a line of a list or
    ends in a colon ("Here are some ways:"), or when, in a text of more than three lines, it takes up more than three in
    ten of the instruction's longer words, as a reply does. (In a text of three lines the second is the input 13 times
    in 14. An input of several lines, 3.8% of the texts, is cut after its first.)"""
    if len(lines) == 2 or ITEM.match(lines[1]) or lines[1].endswith(":"):
        return 1
    asked, taken = (set(re.findall(r"[a-z]{4,}", line.lower())) for line in lines[:2])
    return 1 if len(lines) > 3 and 10 * len(asked & taken) > 3 * len(asked) else 2


def marked(text):
    """The turns of a text that marks them (`REPLY`, `NEXT`): [(what the user says, what is answered)], a turn without either
    left out; None for a text that marks none."""
    lines = text.split("\n")
    if REPLY not in lines:
        return None
    turns, user, said, answer = [], [], [], False
    for line in lines + [NEXT]:
        if line == NEXT:
            if user and said:
                turns.append(("\n".join(user), "\n".join(said)))
            user, said, answer = [], [], False
        elif line == REPLY:
            answer = True
        else:
            (said if answer else user).append(line)
    return turns


def pairs(r, text, how, tok):
    """What the user says and what is answered, for a text given as `how`: the turns a text marks (`marked`); one pair for
    an instruction and for a text that is asked for, a pair for every two lines of a dialogue that are said one after the
    other (from its first line or its second, drawn: either speaker is answered)."""
    turns = marked(text)
    if turns is not None:
        return turns
    lines = text.split("\n")
    if how == "ask" and len(lines) > 1:
        cut = reply(lines)
        return [("\n".join(lines[:cut]), "\n".join(lines[cut:]))]
    if how == "talk" and len(lines) > 2:
        lines = [said(line) for line in lines]
        return [(lines[k], lines[k + 1]) for k in range(r.randrange(2), len(lines) - 1, 2) if lines[k] and lines[k + 1]]
    return [(request(r, text, tok, how), text)]


class Corpus:
    """Random access to the stories of one file, or a zero-copy JSON composite manifest of multiple files/ranges.
    The index of story offsets is built on first use and kept next to each `.txt` file."""

    def __init__(self, path, how=None, preserve_indent=False, raw_utf8=False):
        self.path, self._map, self.how = path, None, how  # how: every text given so (`given`), else by its part
        self.preserve_indent = bool(preserve_indent or how == "code")
        self.raw_utf8 = bool(raw_utf8)
        self._parts = self._ends = self._draw = self._files = None
        self._chat_idx = self._chat_draw = None
        if str(path).endswith(".json"):
            base = os.path.dirname(os.path.abspath(path))
            spec = json.loads(open(path, encoding="utf-8").read())
            spec_utf8 = bool(raw_utf8 or spec.get("raw_utf8"))
            self.raw_utf8 = spec_utf8
            parts, ends, draw, acc, n = [], [], [], 0.0, 0
            chat_idx, chat_draw, c_acc = [], [], 0.0
            files = {}
            any_chat_tag = any(p.get("chat") for p in spec["parts"])
            for k_i, p in enumerate(spec["parts"]):
                fp = p["file"] if os.path.isabs(p["file"]) else os.path.normpath(os.path.join(base, p["file"]))
                keep_ind = bool(p.get("preserve_indent") or p.get("how") == "code")
                part_utf8 = bool(p.get("raw_utf8", spec_utf8))
                fkey = (fp, keep_ind, part_utf8) if (keep_ind or part_utf8) else fp
                if fkey not in files:
                    files[fkey] = Corpus(fp, preserve_indent=keep_ind, raw_utf8=part_utf8)
                c = files[fkey]
                lo = int(p.get("start", 0))
                hi = int(p.get("end", len(c) - 1))
                assert 0 <= lo < hi <= len(c), (fp, lo, hi, len(c))
                n += hi - lo
                ends.append(n)
                w_p = float(p["share"]) / float(p["tok_per_text"])
                acc += w_p
                draw.append(acc)
                parts.append({
                    "name": p.get("name", ""), "file": fp, "fkey": fkey, "start": lo, "len": hi - lo,
                    "how": p["how"], "chat": bool(p.get("chat")), "preserve_indent": keep_ind, "raw_utf8": part_utf8,
                })
                if p.get("chat") if any_chat_tag else (p["how"] in ("qa", "ask", "talk", "code")):
                    c_acc += w_p
                    chat_idx.append(k_i)
                    chat_draw.append(c_acc)
            self._parts, self._ends, self._draw, self._files = parts, ends, draw, files
            if chat_idx:
                self._chat_idx, self._chat_draw = chat_idx, chat_draw
            self.cuts = None
            return
        idx_path = path + ".idx.npy"
        if not os.path.exists(idx_path) or os.path.getmtime(idx_path) < os.path.getmtime(path):
            with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                cuts, at = [0], m.find(END)
                while at >= 0:
                    cuts.append(at + len(END))
                    at = m.find(END, cuts[-1])
                np.save(idx_path, np.array(cuts + [len(m)], np.int64))
        self.cuts = np.load(idx_path)

    def __getstate__(self):  # each data worker opens its own map
        return {**self.__dict__, "_map": None}

    def __len__(self):
        return self._ends[-1] if self._ends is not None else len(self.cuts) - 1

    def __getitem__(self, i):
        if self._parts is not None:
            k = bisect.bisect_right(self._ends, i)
            base = self._ends[k - 1] if k else 0
            p = self._parts[k]
            return self._files[p["fkey"]][p["start"] + (i - base)]
        if self._map is None:
            with open(self.path, "rb") as f:
                self._map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        text = self._map[self.cuts[i]:self.cuts[i + 1]].decode("utf-8", "replace").replace(END.decode(), "")
        if not self.raw_utf8:
            text = text.translate(TIDY)
        if self.preserve_indent:
            lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
            while lines and not lines[0]:
                lines.pop(0)
            while lines and not lines[-1]:
                lines.pop()
            return "\n".join(lines)
        return "\n".join(filter(None, (" ".join(line.split()) for line in text.split("\n"))))


def request(r, text, tok, how="story"):
    """What the user asked for: a story (or a page, a lesson, some lines), half the time about up to three of its less
    common words. Where there are two ways to name the words, the number already drawn says which: no number more is
    drawn than for a story, so a seed gives the same texts and the same stories as before."""
    plain, about = ASKED.get(how, ASKED["story"])
    x = r.random()
    if x < 0.5:
        return r.choice(plain)
    topics = sorted({w for w in re.findall(r"[a-z]+", text.lower()) if tok.is_topic_word(w, COMMON)})
    if not topics:
        return plain[0]
    return about[int(4 * x) % len(about)] + " and ".join(r.sample(topics, min(len(topics), r.randint(1, 3))))


def pick(r, corpus):
    """The number of a text to draw: of a part drawn by its share of the tokens (`SHARES`), then evenly within it; evenly
    over the file for a corpus whose parts have no shares."""
    if getattr(corpus, "_draw", None) is not None and not getattr(corpus, "how", None):
        k = bisect.bisect(corpus._draw, r.random() * corpus._draw[-1])
        lo = corpus._ends[k - 1] if k else 0
        return r.randrange(lo, corpus._ends[k])
    draw = DRAW.get(len(corpus))
    if draw is None or getattr(corpus, "how", None):
        return r.randrange(len(corpus))
    k = bisect.bisect(draw, r.random() * draw[-1])
    ends = PARTS[len(corpus)]
    return r.randrange(ends[k - 1][0] if k else 0, ends[k][0])


def pick_chat(r, corpus):
    """Draw a text index from real chat/QA parts of `corpus` (tagged `chat: true` in JSON, or `qa/ask/talk`),
    falling back to `pick(r, corpus)` for plain corpora."""
    if getattr(corpus, "_chat_draw", None):
        j = bisect.bisect(corpus._chat_draw, r.random() * corpus._chat_draw[-1])
        k = corpus._chat_idx[min(j, len(corpus._chat_idx) - 1)]
        lo = corpus._ends[k - 1] if k else 0
        return r.randrange(lo, corpus._ends[k])
    return pick(r, corpus)


def part_name(corpus, i):
    """Name of the manifest part holding text `i`, or "" for plain single-file corpora."""
    if getattr(corpus, "_parts", None) is not None:
        k = bisect.bisect_right(corpus._ends, i)
        return corpus._parts[k]["name"]
    return ""


def _split_rationale(pname, ans):
    """Split a natural rationale-bearing answer from mix11 into `(think_text, final_answer)`, or None.
    Covers GSM8K/SVAMP/MATH (`steps\\nAnswer: X`), e-SNLI (`yes/no/it does not say. expl`), QASC (`ans. fact`),
    SciQ (`short_ans. explanation`), and StrategyQA (`Yes/No. explanation`). Never fabricates rationales;
    only reorders existing text."""
    s = ans.strip()
    if not s:
        return None
    if "\nAnswer:" in s:
        steps, _, final = s.rpartition("\nAnswer:")
        steps, final = steps.strip(), final.strip()
        if 12 <= len(steps) <= 1800 and 1 <= len(final) <= 64:
            return steps, final
        return None
    if pname.startswith("e-SNLI") and ". " in s:
        verdict, _, expl = s.partition(". ")
        verdict, expl = verdict.strip(), expl.strip()
        if verdict.lower() in ("yes", "no", "it does not say") and 12 <= len(expl) <= 260:
            return expl, verdict + "."
        return None
    if pname.startswith("StrategyQA") and ". " in s:
        verdict, _, expl = s.partition(". ")
        verdict, expl = verdict.strip(), expl.strip()
        if verdict.lower() in ("yes", "no") and 12 <= len(expl) <= 320:
            return expl, verdict + "."
        return None
    if pname.startswith("QASC") and ". " in s:
        short, _, fact = s.partition(". ")
        short, fact = short.strip(), fact.strip()
        if "\n" not in short and 1 <= len(short) <= 40 and 15 <= len(fact) <= 260:
            return fact, short + "."
        return None
    if pname.startswith("SciQ") and ". " in s:
        short, _, expl = s.partition(". ")
        short, expl = short.strip(), expl.strip()
        if "\n" not in short and 1 <= len(short) <= 36 and 20 <= len(expl) <= 300:
            return expl, short + "."
        return None
    return None


_COT_MATH_SP = re.compile(r"(?<=[\d)\]])\s*([+\-*/=<>]|!=|<=|>=|==)\s*(?=[\d(\[-])")
_COT_ARROW_SP = re.compile(r"\s*->\s*")


def _compact_cot(plan):
    """D278: strip redundant spaces around math/logic operators inside `<think>` rationales without altering prose."""
    s = _COT_ARROW_SP.sub("->", plan)
    s = _COT_MATH_SP.sub(r"\1", s)
    return s.replace("—", "-")


_INLINE_TAG_RE = re.compile(
    r"<\|think\|>(.*?)<\|/think\|>"
    r"|<\|load\|>([A-Za-z0-9_.-]{1,32})<\|res\|>(.*?)<\|/res\|>(?:<\|sheet\|>(.*?)<\|/sheet\|>)?"
    r"|<\|load\|>([A-Za-z0-9_.-]{1,32})<\|err\|>(.*?)<\|/err\|>",
    re.S,
)


def _encode_reply(r, pname, ans, tok, think_story=0.0, allow_loads=False):
    """Encode an assistant reply, optionally wrapping `<|think|>...<|/think|>` or rationale splits, and
    when `allow_loads=True` parsing inline `<|load|>slug<|res|>...<|/res|>[<|sheet|>...<|/sheet|>]` into real
    special tokens + per-token mask (`0` on `<res>`/`<err>`) + `dM` sheets/load offsets.
    Returns `(toks, mask, final_ans, turn_loads, sheet_map)` when `allow_loads=True`, else `(toks, final_ans)`."""
    s = ans.strip()
    if "<|load|>" in s:
        toks, mask, turn_loads, sheet_map = [], [], [], {}
        pos = 0
        final_parts = []
        for m in _INLINE_TAG_RE.finditer(s):
            gap = s[pos:m.start()].strip()
            if gap:
                gt = tok.enc(gap)
                toks.extend(gt)
                mask.extend([1] * len(gt))
                final_parts.append(gap)
            th_txt, ld_ok, res_txt, sh_txt, ld_err, err_txt = m.groups()
            if th_txt is not None:
                th_clean = _compact_cot(th_txt.strip())
                if th_clean and (think_story > 0 or allow_loads):
                    bt = [THINK] + tok.enc(th_clean) + [END_TOK]
                    toks.extend(bt)
                    mask.extend([1] * len(bt))
            elif ld_ok is not None:
                if allow_loads:
                    a_toks = tok.enc(ld_ok)
                    end_off = len(toks) + 1 + len(a_toks)
                    call = [LOAD] + a_toks + [END_TOK]
                    toks.extend(call)
                    mask.extend([1] * len(call))
                    r_toks = [RES] + tok.enc((res_txt or "ok").strip()[:240]) + [END_TOK]
                    toks.extend(r_toks)
                    mask.extend([0] * len(r_toks))
                    if sh_txt and sh_txt.strip():
                        turn_loads.append((ld_ok, end_off))
                        sheet_map[ld_ok] = sh_txt.strip()
            elif ld_err is not None:
                if allow_loads:
                    a_toks = tok.enc(ld_err)
                    call = [LOAD] + a_toks + [END_TOK]
                    toks.extend(call)
                    mask.extend([1] * len(call))
                    e_toks = [ERR] + tok.enc((err_txt or "no set").strip()[:120]) + [END_TOK]
                    toks.extend(e_toks)
                    mask.extend([0] * len(e_toks))
            pos = m.end()
        rem = s[pos:].strip()
        if rem:
            rt = tok.enc(rem)
            toks.extend(rt)
            mask.extend([1] * len(rt))
            final_parts.append(rem)
        toks.append(EOT)
        mask.append(1)
        final_ans = " ".join(final_parts).strip() or rem
        return (toks, mask, final_ans, turn_loads, sheet_map) if allow_loads else (toks, final_ans)
    if s.startswith("<|think|>") and "<|/think|>" in s:
        plan, _, final = s[len("<|think|>"):].partition("<|/think|>")
        plan, final = plan.strip(), final.strip()
        if plan and final:
            if think_story > 0 and r.random() < think_story:
                out = [THINK] + tok.enc(_compact_cot(plan)) + [END_TOK] + tok.enc(final) + [EOT]
                return (out, [1] * len(out), final, [], {}) if allow_loads else (out, final)
            out = tok.enc(final) + [EOT]
            return (out, [1] * len(out), final, [], {}) if allow_loads else (out, final)
    if think_story > 0 and r.random() < think_story:
        got = _split_rationale(pname, ans)
        if got is not None:
            plan, final = got
            out = [THINK] + tok.enc(_compact_cot(plan)) + [END_TOK] + tok.enc(final) + [EOT]
            return (out, [1] * len(out), final, [], {}) if allow_loads else (out, final)
    out = tok.enc(ans) + [EOT]
    return (out, [1] * len(out), ans, [], {}) if allow_loads else (out, ans)


def chat_turns(r, corpus, max_toks, tok, max_turns=3, think_story=0.0):
    """Draw 1..max_turns complete `(user, assistant)` Turn(STORY, ...) exchanges from `corpus` that fit
    strictly inside `max_toks` tokens (never truncating mid-answer), for interleaving real human chat into
    mixed chat+reasoning training conversations."""
    if max_toks < 24:
        return []
    for _ in range(8):
        i = pick_chat(r, corpus)
        text = corpus[i]
        if not text:
            continue
        ps = pairs(r, text, given(corpus, i), tok)
        if not ps:
            continue
        pname = part_name(corpus, i)
        out, used = [], 0
        for prompt, ans in ps[:max_turns]:
            head = [USER] + tok.enc(prompt) + [ASST]
            tail, final_ans = _encode_reply(r, pname, ans, tok, think_story)
            toks = head + tail
            if used + len(toks) > max_toks:
                break
            out.append(Turn(STORY, prompt, final_ans, toks, [0] * len(head) + [1] * len(tail), {}, {}, []))
            used += len(toks)
        if out:
            return out
    return []


def _encode_doc_turns(r, text, how, pname, tok, think_story):
    """Encode all `(user, asst)` turns of one corpus document into unclipped turn tuples."""
    is_qa = how in ("qa", "ask", "talk", "code")
    raw_turns = []
    for prompt, ans in pairs(r, text, how, tok):
        head = [USER] + tok.enc(prompt) + [ASST]
        tail, tail_mask, final_ans, t_loads, t_sheets = _encode_reply(r, pname, ans, tok, think_story, allow_loads=True)
        raw_turns.append((prompt, final_ans, head, tail, tail_mask, t_loads, t_sheets))
    return raw_turns, is_qa


def _fit_doc_to_cap(raw_turns, is_qa, cap, max_sheets):
    """Fit one encoded document into at most `cap` tokens and `max_sheets` sheets.
    Preserves whole turns for QA/code/load docs (prefix-clipping only when turn 0 alone exceeds `cap`);
    prefix-clips prose only when the doc itself exceeds `cap`."""
    out_turns, sh_map, used = [], {}, 0
    for prompt, final_ans, head, tail, tail_mask, t_loads, t_sheets in raw_turns:
        room = cap - used
        if room <= 8:
            break
        new_keys = [k for k in t_sheets if k not in sh_map]
        if len(sh_map) + len(new_keys) > max_sheets:
            if out_turns:
                break
            continue
        full = head + tail
        full_mask = [0] * len(head) + tail_mask
        if (is_qa or t_loads) and len(full) > room:
            if out_turns:
                break
            if len(head) >= room:
                break
            if t_loads:
                # Keep only load directives strictly inside the kept prefix
                toks = full[:room]
                m_tok = full_mask[:len(toks)]
            else:
                toks = full[:room]
                m_tok = full_mask[:len(toks)]
        else:
            toks = full[:room]
            m_tok = full_mask[:len(toks)]
        kept_loads = []
        turn_sh = {}
        for h_ld, off_ld in t_loads:
            abs_off = len(head) + off_ld
            if abs_off + 1 < len(toks) and h_ld in t_sheets:
                kept_loads.append((h_ld, abs_off))
                if h_ld not in sh_map:
                    sh_map[h_ld] = t_sheets[h_ld]
                    turn_sh[h_ld] = t_sheets[h_ld]
        out_turns.append((prompt, final_ans, toks, m_tok, kept_loads, turn_sh))
        used += len(toks)
    return out_turns, sh_map, used


def story_conv(r, corpus, max_len, tok, think_story=0.0, whole_docs=True):
    """Open text as turns, filling max_len tokens.
    When `whole_docs=True` (training default), uses renewal-unbiased whole-doc packing: documents that fit
    in `max_len - 1` are never mid-row prefix-clipped or length-biased dropped; on the first overflow of a
    row's remaining `room`, the overflowing doc is promoted whole to slot 0 with exact probability `room / eff_len`
    (repacking earlier short docs around it) or skipped to finish filling the gap with shorter docs.
    When `whole_docs=False` (used by `fixed_stories` for apples-to-apples held bpc), keeps legacy prefix packing.
    Also parses inline `<|load|>slug<|res|>...<|/res|><|sheet|>...<|/sheet|>` directives into real `dM` sheets."""
    max_sheets = min(32, max(2, max_len // 256))
    if not whole_docs:
        turns, sheets, loads, n = [], {}, {}, 1
        misses, fallback, doc_idx = 0, None, 0
        while n < max_len - 8 and misses < 16:
            text = ""
            while not text:
                i = pick(r, corpus)
                text = corpus[i]
            how = given(corpus, i)
            pname = part_name(corpus, i)
            is_qa = how in ("qa", "ask", "talk", "code")
            added = False
            for prompt, ans in pairs(r, text, how, tok):
                if n >= max_len - 8:
                    break
                head = [USER] + tok.enc(prompt) + [ASST]
                tail, tail_mask, final_ans, t_loads, t_sheets = _encode_reply(r, pname, ans, tok, think_story, allow_loads=True)
                new_keys = [k for k in t_sheets if k not in sheets]
                if len(sheets) + len(new_keys) > max_sheets:
                    if turns:
                        break
                    continue
                full = head + tail
                full_mask = [0] * len(head) + tail_mask
                room = max_len - n
                if (is_qa or t_loads) and len(full) > room:
                    if turns:
                        break
                    if fallback is None and not t_loads:
                        fallback = (prompt, final_ans, head, tail, tail_mask)
                    if len(head) >= room or misses < 6:
                        break
                toks = full[:room]
                m_tok = full_mask[:len(toks)]
                kept_loads = []
                for h_ld, off_ld in t_loads:
                    abs_off = len(head) + off_ld
                    if abs_off + 1 < len(toks) and h_ld in t_sheets:
                        kept_loads.append((h_ld, abs_off))
                        if h_ld not in loads:
                            sheets[h_ld] = t_sheets[h_ld]
                            loads[h_ld] = n + abs_off
                turns.append(Turn(STORY, prompt, final_ans, toks, m_tok, {}, {}, kept_loads, doc=doc_idx))
                n += len(toks)
                added = True
            if added:
                doc_idx += 1
                misses = 0
            else:
                misses += 1
                if turns and misses >= 4:
                    break
        if not turns and fallback is not None:
            prompt, ans, head, tail, tail_mask = fallback
            toks = (head + tail)[:max_len - 1]
            m_tok = ([0] * len(head) + tail_mask)[:len(toks)]
            turns.append(Turn(STORY, prompt, ans, toks, m_tok, {}, {}, [], doc=0))
        return Conv(turns, sheets, loads, tok)

    cap = max_len - 1
    docs = []          # list of (doc_turns, sh_map, doc_len)
    used_sheets = {}   # slug -> sheet_text across currently kept docs
    used = 0
    misses = 0
    promoted = False
    while used < cap - 8 and misses < 12:
        text = ""
        while not text:
            i = pick(r, corpus)
            text = corpus[i]
        how = given(corpus, i)
        pname = part_name(corpus, i)
        raw_turns, is_qa = _encode_doc_turns(r, text, how, pname, tok, think_story)
        if not raw_turns:
            misses += 1
            continue
        raw_len = sum(len(h) + len(tl) for _, _, h, tl, _, _, _ in raw_turns)
        room = cap - used
        if raw_len <= room:
            d_turns, d_sh, d_len = _fit_doc_to_cap(raw_turns, is_qa, room, max_sheets)
            new_keys = [k for k in d_sh if k not in used_sheets]
            if d_turns and len(used_sheets) + len(new_keys) <= max_sheets:
                docs.append((d_turns, d_sh, d_len))
                used_sheets.update(d_sh)
                used += d_len
                misses = 0
                continue
            misses += 1
            if docs and misses >= 6:
                break
            continue

        # Overflow: either empty row (must fit up to `cap`), or renewal-unbiased whole-doc promotion
        if not docs:
            d_turns, d_sh, d_len = _fit_doc_to_cap(raw_turns, is_qa, cap, max_sheets)
            if d_turns:
                docs.append((d_turns, d_sh, d_len))
                used_sheets.update(d_sh)
                used += d_len
                misses = 0
                continue
            misses += 1
            continue

        eff_len = min(raw_len, cap)
        if not promoted and r.random() < (room / float(eff_len)):
            d_turns, d_sh, d_len = _fit_doc_to_cap(raw_turns, is_qa, cap, max_sheets)
            if d_turns and len(d_sh) <= max_sheets:
                promoted = True
                new_docs = [(d_turns, d_sh, d_len)]
                new_sh = dict(d_sh)
                new_used = d_len
                for old_t, old_sh, old_l in docs:
                    if new_used + old_l > cap:
                        continue
                    extra_k = [k for k in old_sh if k not in new_sh]
                    if len(new_sh) + len(extra_k) > max_sheets:
                        continue
                    new_docs.append((old_t, old_sh, old_l))
                    new_sh.update(old_sh)
                    new_used += old_l
                docs, used_sheets, used = new_docs, new_sh, new_used
                misses = 0
                if cap - used < 64:
                    break
                continue
        misses += 1
        if misses >= 6:
            break

    # Flatten finalized docs into Turn list with exact doc IDs and absolute dM load offsets
    turns, sheets, loads, n = [], {}, {}, 1
    for doc_idx, (d_turns, _d_sh, _d_len) in enumerate(docs):
        for prompt, final_ans, toks, m_tok, kept_loads, turn_sh in d_turns:
            turn_loads_clean = []
            for h_ld, abs_off in kept_loads:
                if h_ld in turn_sh and h_ld not in loads:
                    sheets[h_ld] = turn_sh[h_ld]
                    loads[h_ld] = n + abs_off
                    turn_loads_clean.append((h_ld, abs_off))
            turns.append(Turn(STORY, prompt, final_ans, toks, m_tok, {}, {}, turn_loads_clean, doc=doc_idx))
            n += len(toks)
    return Conv(turns, sheets, loads, tok)


_WIKI_STOP = frozenset({
    "the", "and", "for", "are", "was", "were", "has", "had", "not", "but", "his", "her", "its", "she", "one", "two",
    "this", "that", "these", "those", "from", "with", "during", "after", "before", "into", "over", "under", "between",
    "many", "most", "some", "there", "their", "where", "when", "while", "which", "about", "through", "such", "also",
    "other", "first", "second", "third", "new", "all", "can", "may", "out", "now", "own", "way", "who", "how", "sir",
})


_OOV_BAD_DEF = re.compile(
    r"^(plural|past|present|comparative|superlative|alternative|misspelling|abbreviation|short|diminutive|"
    r"feminine|masculine|form|variant|obsolete|archaic)\s+(of|for|spelling|tense|participle)\b",
    re.I,
)
_OOV_SHORT_OK = frozenset(("a", "i", "s", "t", "d", "m", "re", "ve", "ll"))


class WikiSheets:
    """Read-only index of realistic Wikipedia section sheets + verified positive/unanswerable QAs
    (extracted once in the parent process from the SQuAD v2 training slice, plus optional FairytaleQA/CoQA
    prose reading passages, HotpotQA 2-hop bridge/comparison pairs for D321, and byte-spelled OOV
    SimpleWiktionary definitions for D231, for COW sharing across workers)."""

    def __init__(self, items, extra_items=(), oov_defs=(), hotpot_items=()):
        self.items = tuple(items)              # SQuAD v2 Wikipedia: (para, head, pos_tuple, neg_tuple)
        self.extra_items = tuple(extra_items)  # FairytaleQA / CoQA: (para, head, pos_tuple, neg_tuple, ordered)
        self.oov_defs = tuple(oov_defs)        # Clean byte-spelled OOV words w/ 100% in-vocab defs: (word, pos, defn)
        self.hotpot_items = tuple(hotpot_items)  # HotpotQA 2-hop pairs: (kind, t1, s1, b1, t2, s2, b2, q, ans)

    @classmethod
    def load_oov_defs(cls, tok, split="train", path=None, allow_self=True):
        """Load clean non-inflection OOV words (strictly byte-spelled by `tok`, no stem+ending split) with
        in-vocabulary definitions from SimpleWiktionary (`data/dict/simplewiktionary/defs.tsv`), deterministically
        split 85% train / 15% held.

        Contract:
          - Every non-headword alphabetic run in the definition must encode with ZERO raw letter bytes under
            `tok.enc()` (accepting valid stem+ending inflections while rejecting all other OOV words).
          - When `allow_self=True` (default, since ~95% of SimpleWiktionary definitions begin `"A <word> is..."`),
            self-mentions of the headword `w` itself inside its definition are explicitly allowed; set
            `allow_self=False` to require 0 raw letter bytes across the entire definition including self-mentions."""
        if not len(tok):
            return ()
        cands = ([Path(path)] if path else [
            Path(__file__).resolve().parents[1] / "data/dict/simplewiktionary/defs.tsv",
            Path("/home/lucas/agents/slm/data/dict/simplewiktionary/defs.tsv"),
        ])
        src = next((p for p in cands if p.exists()), None)
        if src is None:
            return ()
        is_ug = bool(getattr(tok, "is_unigram", False))
        vset = set(tok.plain) if is_ug else set(tok.words)
        ok_cache = {}

        def _def_word_ok(wd):
            hit = ok_cache.get(wd)
            if hit is not None:
                return hit
            if wd in _OOV_SHORT_OK:
                ok_cache[wd] = True
                return True
            if is_ug:
                if wd in tok:
                    ok_cache[wd] = True
                    return True
                ids = tok.enc(wd)
                ok = bool(ids) and len(ids) <= 2 and all(t >= tok.lex_min_id for t in ids)
            else:
                ids = tok.enc(wd)
                ok = bool(ids) and all(t >= VOCAB for t in ids)
            ok_cache[wd] = ok
            return ok

        seen = set()
        out = []
        for line in src.read_text(errors="ignore").splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            w, pos, d = parts[0].strip().lower(), parts[1].strip().lower(), parts[2].strip()
            if w in seen or not (w.isalpha() and 5 <= len(w) <= 13) or w in vset:
                continue
            # Require genuinely OOV headwords (legacy: byte-spelled letter-by-letter; Unigram: multi-token, not a single piece)
            w_ids = tok.enc(w)
            if is_ug:
                if len(w_ids) < 2:
                    continue
            elif len(w_ids) != len(w) or any(t >= VOCAB for t in w_ids):
                continue
            if not d.isascii() or _OOV_BAD_DEF.search(d) or "etc." in d.lower() or "e.g." in d.lower():
                continue
            d1 = re.split(r"(?<=[.!?])\s+", d)[0].strip().strip('" ')
            if not (18 <= len(d1) <= 105) or not d1.endswith("."):
                continue
            words_d = re.findall(r"[A-Za-z]+", d1)
            if len(words_d) < 4:
                continue
            if not allow_self and any(wd.lower() == w for wd in words_d):
                continue
            if not all((allow_self and wd.lower() == w) or _def_word_ok(wd.lower()) for wd in words_d):
                continue
            seen.add(w)
            h = int.from_bytes(hashlib.blake2b(b"slm-oovdef-v1:" + w.encode(), digest_size=4).digest(), "big") % 100
            if (split == "train" and h < 85) or (split == "held" and h >= 85) or split == "all":
                out.append((w, pos, d1))
        return tuple(out)

    @classmethod
    def load_common_oov_defs(cls, tok, ref_tok, split="held", path=None, allow_self=True):
        """Return the fixed intersection of held/train OOV definitions valid under BOTH `tok` and `ref_tok`
        so cross-vocabulary comparisons can score an identical cohort alongside vocab-specific coverage."""
        a = cls.load_oov_defs(tok, split=split, path=path, allow_self=allow_self)
        b_words = {w for w, _, _ in cls.load_oov_defs(ref_tok, split=split, path=path, allow_self=allow_self)}
        return tuple(x for x in a if x[0] in b_words)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    @classmethod
    def _extract_head(cls, para, tok, has_words, default="wiki"):
        for cand in re.findall(r"[A-Za-z]{3,14}", para)[:8]:
            lw = cand.lower()
            if lw not in _WIKI_STOP and (not has_words or len(tok.enc(lw)) == 1):
                return lw
        return default

    @classmethod
    def _build_from_range(cls, corpus, lo, hi, tok, max_chars=1500, ordered=False):
        has_words = bool(len(tok))
        if ordered:
            # Ordered conversational passages (e.g., CoQA): keep each conversation's turns in exact order
            out = []
            for idx in range(lo, hi):
                turns = marked(corpus[idx])
                if not turns or len(turns) < 2 or "\n" not in turns[0][0]:
                    continue
                para, q0 = turns[0][0].rsplit("\n", 1)
                para = para.strip()
                if not (120 <= len(para) <= max_chars):
                    continue
                qas = []
                for u, a in [(q0.strip(), turns[0][1].strip())] + [(x.strip(), y.strip()) for x, y in turns[1:]]:
                    if u and a:
                        qas.append((u, "it does not say" if a.lower() in ("unknown", "unknown.", "it does not say", "it does not say.") else a))
                if len(qas) >= 2:
                    head = cls._extract_head(para, tok, has_words, default="story")
                    out.append((para, head, tuple(qas), (), True))
            return out
        by_para = {}
        for idx in range(lo, hi):
            turns = marked(corpus[idx])
            if not turns or "\n" not in turns[0][0]:
                continue
            para, q0 = turns[0][0].rsplit("\n", 1)
            para = para.strip()
            if not (120 <= len(para) <= max_chars):
                continue
            rec = by_para.setdefault(para, ([], [], set()))
            pos_l, neg_l, seen_q = rec
            for u, a in [(q0.strip(), turns[0][1].strip())] + [(x.strip(), y.strip()) for x, y in turns[1:]]:
                if not u or not a:
                    continue
                qk = u.lower()
                if qk in seen_q:
                    continue
                seen_q.add(qk)
                if a.lower() in ("it does not say", "it does not say."):
                    neg_l.append((u, "it does not say"))
                else:
                    pos_l.append((u, a))
        items = []
        for para, (pos_l, neg_l, _) in by_para.items():
            if not pos_l:
                continue
            head = cls._extract_head(para, tok, has_words, default="wiki")
            items.append((para, head, tuple(pos_l), tuple(neg_l)))
        return items

    @classmethod
    def from_file(cls, path, tok, lo=0, hi=None):
        c = Corpus(str(path))
        hi = len(c) - 1 if hi is None else min(hi, len(c))
        return cls(cls._build_from_range(c, lo, hi, tok), oov_defs=cls.load_oov_defs(tok, "train"))

    @classmethod
    def from_corpus(cls, corpus, tok):
        """Extract SQuAD v2 Wikipedia sections (plus FairytaleQA & CoQA prose passages and OOV defs) from a mix Corpus."""
        if corpus is None:
            return None
        oov = cls.load_oov_defs(tok, "train")
        parts = getattr(corpus, "_parts", None)
        if parts:
            from .sheet_loads import extract_hotpot_pairs
            wiki_items = []
            extra_items = []
            hotpot_items = []
            for p in parts:
                nm = p.get("name", "").lower()
                c = corpus._files[p.get("fkey", p["file"])]
                lo, hi = p["start"], p["start"] + p["len"]
                if "squad" in nm:
                    wiki_items.extend(cls._build_from_range(c, lo, hi, tok, max_chars=1500, ordered=False))
                elif "fairytaleqa" in nm:
                    for para, head, pos_t, neg_t in cls._build_from_range(c, lo, hi, tok, max_chars=1800, ordered=False):
                        extra_items.append((para, head, pos_t, neg_t, False))
                elif "coqa" in nm:
                    extra_items.extend(cls._build_from_range(c, lo, hi, tok, max_chars=1900, ordered=True))
                elif "hotpotqa" in nm and "clues" not in nm and len(hotpot_items) < 8000:
                    hotpot_items.extend(extract_hotpot_pairs(c, lo, hi, max_items=8000 - len(hotpot_items)))
            if wiki_items:
                return cls(wiki_items, extra_items, oov, hotpot_items)
        # Fallback for raw mix4/mix5 text corpora
        if len(corpus) in (1098350, 1109135):
            return cls(cls._build_from_range(corpus, 882485, 891573, tok), oov_defs=oov)
        return None
