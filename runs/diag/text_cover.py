"""How well does the project's word list cover a sample of each candidate text, and how question-rich is it?
    python -I runs/diag/text_cover.py slm/words.txt NAME=PATH ...      (18 November, D088: the samples are in data/samples-2026-11-18)
Words are runs of letters, lowercased (an apostrophe splits a word, as it does for the tokenizer); a word is covered if it is in the list (the model spells
the rest in bytes). Reads at most 1.5M words a sample. The data files are read as data only."""
import bz2
import json
import re
import sys
from collections import Counter

words = open(sys.argv[1]).read().split()
lists = {"8,192": set(words), "4,096": set(words[:4096])}
WORD = re.compile(r"[a-z]+")  # an apostrophe is a byte to the tokenizer: don't = don, ', t
SENT = re.compile(r"[^.!?]+[.!?]+")
CUES = ("place", "need", "needs", "belongs", "holds", "inside", "found", "comes", "gives", "goes", "kind", "tell", "which", "where", "who", "what", "why", "how")
LIMIT = 1_500_000


def texts(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        t = pq.read_table(path, columns=["story"])
        for x in t.column("story").to_pylist():
            yield x
    elif path.endswith(".jsonl"):
        for line in open(path, encoding="utf-8", errors="replace"):
            d = json.loads(line)
            if "text" in d:
                yield d["text"]
            else:
                yield "\n".join(str(d.get(k, "")) for k in ("instruction", "input", "output"))
    elif path.endswith(".bz2"):
        for line in bz2.open(path, "rt", encoding="utf-8", errors="replace"):
            yield line.rstrip("\n").split("\t")[-1]
    else:
        for line in open(path, encoding="utf-8", errors="replace"):
            yield re.sub(r"\*\*[^*]{1,40}\*\*( \([^)]*\))?:", " ", line.replace("\\n", " ")).replace("<|endoftext|>", " ")


print(f"{'sample':28s}{'words':>10s}{'in 8,192':>10s}{'in 4,096':>10s}{'sentences all in 8,192':>24s}{'words a sentence':>18s}{'questions':>11s}   cue words in questions, per 10,000 questions")
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    n = 0
    inlist = Counter()
    sents = full = quest = 0
    missing, cues = Counter(), Counter()
    for text in texts(path):
        if n >= LIMIT:
            break
        text = text.lower()
        for s in SENT.findall(text):
            ws = WORD.findall(s)
            if not ws:
                continue
            sents += 1
            n += len(ws)
            ok = [len(w) == 1 or w in lists["8,192"] for w in ws]  # a single letter is one byte token
            inlist["8,192"] += sum(ok)
            inlist["4,096"] += sum(len(w) == 1 or w in lists["4,096"] for w in ws)
            full += all(ok)
            missing.update(w for w, o in zip(ws, ok) if not o)
            if s.rstrip().endswith("?"):
                quest += 1
                cues.update(set(ws) & set(CUES))
    print(f"{name:28s}{n:>10,}{inlist['8,192'] / n:>10.1%}{inlist['4,096'] / n:>10.1%}{full / sents:>24.1%}{n / sents:>18.1f}{quest / sents:>11.1%}   "
          + " ".join(f"{c} {10000 * cues[c] // max(1, quest)}" for c in ("what", "where", "who", "which", "how", "why", "place", "need", "kind", "inside", "found", "comes")))
    print(f"{'':28s}most frequent words not in the list: " + ", ".join(f"{w} {c}" for w, c in missing.most_common(22)))
