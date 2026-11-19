"""Checks of the data copy runs/diag/code-g5 against code-t1, the copy it was made from (19 November; item 5 of
docs/reviews/2026-11-19-data-gemini-neon.md: the mixed text's open-text turns cleaned, in slm/stories.py only).

    cd runs/diag/code-g5 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 ../../../.venv/bin/python -I -B ../g5_checks.py [PART ...]

The parts, all of them when none is named (CPU, no model, about 15 seconds):
    same      400 conversations of 512 tokens of the mixed text from both copies, seed for seed: the same texts are drawn in
              the same order, and a story's turn is the same turn (a hash of both); how the other kinds changed; the share
              of the turns and of the tokens by kind, and the share of the tokens that are speakers' names
    other     a corpus that is not the mixed text (the held-out stories, the held-out dialogues): every turn the same
    split     the instructions: the user's lines as each copy cuts them, against the raw records laid out as
              runs/colab/mix_text.py laid them out (all 51,458)
    talk      3,000 dialogues: the lines that are not said, the tokens that were names and quotes, the pairs kept
    parts     the file's parts as `PARTS` has them, where TinyHelen's film talk ends and its textbooks start, and the
              words outside the word list that are most frequent
    examples  seven texts as turns, before and after

Both copies' slm/stories.py are loaded into one process beside code-g5's other modules, which are the same files in both
(checked). -I because `split` reads downloaded records (as JSON, nothing else)."""
import hashlib
import importlib.util
import itertools
import json
import os
import random
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "code-g5"))

from slm import stories as new  # noqa: E402
from slm.tok import Vocab  # noqa: E402

MIX = os.path.join(ROOT, "data/mix/mix1-train.txt")
RAW = os.path.join(ROOT, "data/samples-2026-11-18/tinyhelen/instruction0000.jsonl")
WORDS = os.path.join(HERE, "code-next2/slm/words.txt")  # the 4,096 words of the test runs
ROOM, CONVS = 512, 400
KINDS = ("story", "talk", "ask", "page", "lesson", "lines")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old = load("slm.stories_t1", os.path.join(HERE, "code-t1/slm/stories.py"))  # its `.tasks` and `.tok` are code-g5's: the same files


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


class Seen:
    """A corpus that notes which texts are drawn from it."""

    def __init__(self, corpus):
        self.corpus, self.at = corpus, []

    def __len__(self):
        return len(self.corpus)

    def __getitem__(self, i):
        text = self.corpus[i]
        if text:
            self.at.append(i)
        return text


def convs(mod, corpus, tok, n, seed):
    """n conversations as `mod` makes them, each as its draws: (the text's number, the turns it gave)."""
    inner, out = mod.pairs, []
    for k in range(n):
        seen, counts = Seen(corpus), []

        def pairs(*a):
            got = inner(*a)
            counts.append(len(got))
            return got
        mod.pairs = pairs
        turns = iter(mod.story_conv(random.Random(f"{seed}-{k}"), seen, ROOM, tok).turns)
        mod.pairs = inner
        out.append([(i, list(itertools.islice(turns, c))) for i, c in zip(seen.at, counts)])
    return out


def names(tok, turn, known=None):
    """Tokens of a turn that are a speaker's name before the user's line or the answer (`known`: the names that count)."""
    n, head = 0, 2 + len(tok.enc(turn.prompt))
    for line, start in ((turn.prompt, 1), (turn.answer, head)):
        m = new.NAME.match(line)
        if m and (known is None or m.group().rstrip(": ") in known):
            size = len(tok.enc(line)) - len(tok.enc(line[m.end():]))
            n += size if start + size <= len(turn.toks) else 0
    return n


def same(tok):
    corpus = new.Corpus(MIX)
    a, b = convs(old, corpus, tok, CONVS, "g5"), convs(new, corpus, tok, CONVS, "g5")
    kind = lambda i: new.given(corpus, i)
    order = sum([i for i, _ in x[:min(len(x), len(y))]] == [i for i, _ in y[:min(len(x), len(y))]] for x, y in zip(a, b))
    print(f"mixed text, {CONVS} conversations of {ROOM} tokens from each copy, seed for seed")
    print(f"   the same texts in the same order, as far as both go: {order} of {CONVS} conversations"
          f" (code-g5 draws more texts in {sum(len(y) > len(x) for x, y in zip(a, b))}, fewer in {sum(len(y) < len(x) for x, y in zip(a, b))}:"
          f" {sum(map(len, a))} and {sum(map(len, b))} texts)")
    ha, hb, n = hashlib.md5(), hashlib.md5(), Counter()
    for x, y in zip(a, b):
        m = min(len(x), len(y))
        for j, ((i, ta), (_, tb)) in enumerate(zip(x, y)):
            k, last = kind(i), j == m - 1  # the last text of a conversation is cut where the room ends, which is not the same place
            n[k, "texts"] += 1
            said = lambda ts: [(t.prompt, t.answer) for t in ts]
            n[k, "same"] += said(ta) == said(tb)
            n[k, "old turns"] += len(ta)
            n[k, "new turns"] += len(tb)
            if k == "story":
                ha.update(repr((i, said(ta))).encode())
                hb.update(repr((i, said(tb))).encode())
                short = min(len(ta[0].toks), len(tb[0].toks))
                n["story", "tokens same"] += ta == tb if not last else (ta[0].toks[:short], ta[0].mask[:short]) == (tb[0].toks[:short], tb[0].mask[:short])
    print(f"   stories drawn by both: {n['story', 'texts']}; the same request and text: {n['story', 'same']}; the same tokens and loss mask"
          f" (to the end of the shorter where the room cuts): {n['story', 'tokens same']}")
    print(f"   md5 of the stories' turns: code-t1 {ha.hexdigest()}, code-g5 {hb.hexdigest()}: {'the same' if ha.digest() == hb.digest() else 'DIFFERENT'}")
    for k in KINDS[1:]:
        print(f"   {k:7s} texts drawn by both: {n[k, 'texts']:4d}; turns the same in {n[k, 'same']:4d}; turns {n[k, 'old turns']} -> {n[k, 'new turns']}")
    r, texts = random.Random(0), 0
    for i in r.sample(range(449980), 3000):  # and without the conversation around it: a story's pair, for the same numbers
        texts += old.pairs(random.Random(i), corpus[i], old.given(corpus, i), tok) == new.pairs(random.Random(i), corpus[i], kind(i), tok)
    print(f"   3,000 stories given to `pairs` of both copies with the same seed: {texts} the same")

    print("   share of the turns and of the tokens by kind (every turn of the 400 conversations), code-t1 -> code-g5")
    known = {m.group().rstrip(": ") for x in a for i, ts in x if kind(i) == "talk" for t in ts for m in map(new.NAME.match, (t.prompt, t.answer)) if m}  # the names of code-t1's turns
    for label, sets in (("code-t1", a), ("code-g5", b)):
        turns, toks, name = Counter(), Counter(), 0
        for x in sets:
            for i, ts in x:
                turns[kind(i)] += len(ts)
                toks[kind(i)] += sum(len(t.toks) for t in ts)
                name += sum(names(tok, t, known) for t in ts) if kind(i) == "talk" else 0
        print(f"   {label}: {sum(turns.values())} turns, {sum(toks.values())} tokens | " + " | ".join(f"{k} {100 * turns[k] / sum(turns.values()):.1f}% of turns, {100 * toks[k] / sum(toks.values()):.1f}% of tokens" for k in KINDS))
        print(f"   {label}: speakers' names {name} tokens = {100 * name / sum(toks.values()):.2f}% of the open-text tokens, {100 * name / toks['talk']:.2f}% of the dialogues'"
              f" | tokens a dialogue turn {toks['talk'] / turns['talk']:.1f}")


def other(tok):
    for path in ("data/mix/mix1-valid.txt", "data/samples-2026-11-18/held/tinydialogues.txt"):
        corpus = new.Corpus(os.path.join(ROOT, path))
        a = [old.story_conv(random.Random(f"eval-{i}"), corpus, ROOM, tok).turns for i in range(256)]  # the rows of `fixed_stories`
        b = [new.story_conv(random.Random(f"eval-{i}"), corpus, ROOM, tok).turns for i in range(256)]
        print(f"{path} ({len(corpus):,} texts), 256 conversations of {ROOM} tokens: {sum(map(len, a))} and {sum(map(len, b))} turns,"
              f" md5 {hashlib.md5(repr(a).encode()).hexdigest()} and {hashlib.md5(repr(b).encode()).hexdigest()}: {'the same' if a == b else 'DIFFERENT'}")


def truth():
    """The mixed text's instructions from the raw records -> (the text, how many of its lines are the user's)."""
    mix = load("mix_text", os.path.join(ROOT, "runs/colab/mix_text.py"))
    out = []
    for line in open(RAW, encoding="utf-8", errors="replace"):
        d = json.loads(line)
        user = mix.tidy("\n".join(str(d.get(k, "")) for k in ("instruction", "input")))
        text = mix.tidy("\n".join(str(d.get(k, "")) for k in ("instruction", "input", "output")))
        at = 0
        for piece in mix.pieces(text, 2 * mix.PIECE) if len(text) > 40 else ():
            at = text.index(piece, at)
            ends = itertools.accumulate((len(x) + 1 for x in piece.split("\n")), initial=at)
            out.append(("\n".join(filter(None, (" ".join(x.split()) for x in piece.translate(new.TIDY).split("\n")))),
                        sum(end - 1 <= len(user) for end in itertools.islice(ends, 1, None))))
            at += len(piece)
    return out


def split(tok):
    corpus, texts = new.Corpus(MIX), truth()
    first = next(end for end, how in new.PARTS[len(corpus)] if how == "talk")
    print(f"instructions: {len(texts)} texts from the raw records, {sum(corpus[first + k] == t for k, (t, _) in enumerate(texts))} of them the corpus's texts {first}..{first + len(texts) - 1}")
    lines = Counter(min(n, 3) for _, n in texts)
    print(f"   the user's lines in truth: one {lines[1]}, two {lines[2]}, more {lines[3]}, none {lines[0]}")
    marks = ("1.", "- ", "Here ", "Sure", "Yes", "No", "The ", "A ")  # the review's guard on the rule of code-t1: a short second line is no input when it starts so or ends in a colon
    guard = lambda x: 2 if len(x) > 2 and len(x[1]) <= 60 and not x[1].startswith(marks) and not x[1].endswith(":") else 1
    for label, cut in (("code-t1", lambda x: old.pairs(None, "\n".join(x), "ask", tok)[0][0].count("\n") + 1), ("the review's guard", guard),
                       ("code-g5", lambda x: new.pairs(None, "\n".join(x), "ask", tok)[0][0].count("\n") + 1)):
        got = Counter("right" if cut(text.split("\n")) == n else f"{min(n, 3)} cut as {cut(text.split(chr(10)))}" for text, n in texts)
        wrong = len(texts) - got["right"]
        print(f"   {label}: wrong {wrong} = {100 * wrong / len(texts):.1f}% | " + ", ".join(f"{k}: {v}" for k, v in sorted(got.items()) if k != "right"))


def talk(tok):
    corpus, r, n = new.Corpus(MIX), random.Random(5), Counter()
    for i in r.sample(range(449980, 560005), 3000):
        lines = corpus[i].split("\n")
        said = [new.said(line) for line in lines]
        for line, now in zip(lines, said):
            bare = new.NAME.sub("", line)
            n["lines"] += 1
            n["no speaker named"] += not new.NAME.match(new.ASIDE.sub(" ", line).strip())
            n["not said"] += not now
            n["tokens"] += len(tok.enc(line)) + 1
            n["tokens of names"] += len(tok.enc(line)) - len(tok.enc(bare))
            n["tokens of quotes"] += 2 * (bare[:1] == bare[-1:] == '"' and bare.count('"') == 2)
            n["tokens now"] += len(tok.enc(now)) + 1 if now else 0
            n["names now"] += bool(now) and bool(re.match(r"(Child|Mom|Dad|Babysitter|Older Sibling|Younger Sibling|Teacher|Neighbor|Grandparent|Friend|Classmate)\b[^:]{0,20}:", now))
        for start in (0, 1):
            for k in range(start, len(lines) - 1, 2):
                n["pairs"] += 1
                n["pairs kept"] += bool(said[k] and said[k + 1])
    pc = lambda a, b: f"{n[a]} = {100 * n[a] / n[b]:.2f}%"
    print(f"dialogues: 3,000 texts, {n['lines']} lines | no speaker named: {pc('no speaker named', 'lines')} | not said (those, and lines that are a direction only): {pc('not said', 'lines')}")
    print(f"   tokens of the lines {n['tokens']}: speakers' names {pc('tokens of names', 'tokens')}, quotes around a whole line {pc('tokens of quotes', 'tokens')}"
          f" | as said {pc('tokens now', 'tokens')} of them, lines that still start with a speaker's name: {n['names now']}")
    print(f"   pairs of lines one after the other (both ways of pairing): {n['pairs']}, kept {pc('pairs kept', 'pairs')}")


def parts(tok):
    corpus, r = new.Corpus(MIX), random.Random(11)
    ends = [end for end, _ in new.PARTS[len(corpus)]]
    print("the mixed text's parts: " + ", ".join(f"{how} {a}..{b - 1 - (b == len(corpus))} ({b - a - (b == len(corpus)):,} texts)" for a, b, (_, how) in zip([0] + ends, ends, new.PARTS[len(corpus)])))
    mix, film = load("mix_text", os.path.join(ROOT, "runs/colab/mix_text.py")), []
    for line in open(os.path.join(ROOT, "data/samples-2026-11-18/tinyhelen/train-conversation0000.jsonl"), encoding="utf-8", errors="replace"):
        film += ["\n".join(filter(None, (" ".join(x.split()) for x in p.translate(new.TIDY).split("\n")))) for p in mix.pieces(json.loads(line).get("text", ""))]
    print(f"   TinyHelen's film talk: {len(film)} pieces of the raw file, {sum(corpus[611463 + k] == t for k, t in enumerate(film))} of them the corpus's texts 611463..{611463 + len(film) - 1}; its books follow")
    for i in range(623066, 623072):
        print(f"   text {i}: {corpus[i][:110]!r}")
    out, named = Counter(), Counter()
    for a, b in zip([0, 299980] + ends, [299980] + ends[:-1] + [len(corpus) - 1]):
        for i in r.sample(range(a, b), 1000):
            out.update(w for w in re.findall(r"[a-z]+", corpus[i].lower()) if len(w) > 1 and w not in tok)
            if new.given(corpus, i) == "talk":
                named.update(w for line in corpus[i].split("\n") for m in [new.NAME.match(line)] if m for w in re.findall(r"[a-z]+", m.group().lower()) if w not in tok)
    print("   words outside the 4,096 most frequent in 1,000 texts of each of the 7 parts (of them in a speaker's name): " + ", ".join(f"{w} {n} ({named[w]})" for w, n in out.most_common(8)))


def examples(tok):
    corpus = new.Corpus(MIX)
    show = lambda s: s.replace("\n", "\\n") if len(s) <= 150 else s[:150].replace("\n", "\\n") + " ..."
    for i, part in ((449980, ""), (458251, "float"), (467591, "*starts"), (560008, ""), (566958, ""), (637751, ""), (640180, "")):
        how = new.given(corpus, i)
        was = next(p for p in old.pairs(random.Random(0), corpus[i], old.given(corpus, i), tok) if part in p[0] + p[1])
        now = tuple(map(new.said, was)) if how == "talk" else new.pairs(random.Random(0), corpus[i], how, tok)[0]  # a dialogue: the same two lines
        print(f"text {i} ({how})\n   was <user>{show(was[0])}<asst>{show(was[1])}<eot>")
        print(f"   is  <user>{show(now[0])}<asst>{show(now[1])}<eot>" if all(now) else "   is  no turn (one of the two lines is not said)")


def main():
    tok = Vocab(open(WORDS).read().split())
    files = sorted(f for f in os.listdir(os.path.join(HERE, "code-g5/slm")) if os.path.isfile(os.path.join(HERE, "code-g5/slm", f)))
    differ = [f for f in files if md5(os.path.join(HERE, "code-g5/slm", f)) != md5(os.path.join(HERE, "code-t1/slm", f))]
    print(f"code-g5/slm and code-t1/slm differ in {differ}; code-g5/slm/stories.py md5 {md5(os.path.join(HERE, 'code-g5/slm/stories.py'))}")
    for part in sys.argv[1:] or ("same", "other", "split", "talk", "parts", "examples"):
        {"same": same, "other": other, "split": split, "talk": talk, "parts": parts, "examples": examples}[part](tok)


if __name__ == "__main__":
    main()
