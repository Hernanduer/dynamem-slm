"""MCTest (MC160 and MC500) -> our own items: the test sets to score, the train and dev sets for the training measures only.
Standard library only; run with -I.
    python -I runs/diag/bench/convert_mctest.py data/bench/mctest/raw data/bench/mctest
Wordings: A the question with its four options as words ("... which one: X, Y, Z or W?", the project's way of asking for one
of several); B the question alone (open). A: a reply counts as the option it names (strict: it is that option's text;
lenient: that option's text, and no other's, stands in it as whole words). B: strict, the reply is the right option's
text; lenient, the right option shares the most words with the reply (ties count wrong). Chance 25%."""
import csv
import json
import os
import re
import sys

raw, out = sys.argv[1], sys.argv[2]
csv.field_size_limit(10_000_000)
LETTERS = "ABCD"


def read(tsv, ans, split, name):
    items = []
    with open(ans) as f:
        keys = [line.strip().split("\t") for line in f if line.strip()]
    with open(tsv, newline="") as f:
        for n, (row, key) in enumerate(zip(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE), keys)):
            sid, story = row[0], row[2].replace("\\newline", " ").replace("\\tab", " ")
            ctx = [x for x in re.split(r"(?<=[.!?\"])\s+", " ".join(story.split())) if x]
            for j in range(4):
                q = row[3 + 5 * j]
                kind, _, q = q.partition(": ")
                opts = [o.strip() for o in row[4 + 5 * j:8 + 5 * j]]
                lab = key[j]
                gold = opts[LETTERS.index(lab)]
                offer = " which one: " + ", ".join(opts[:-1]) + " or " + opts[-1] + "?"
                items.append({"id": f"{sid}.q{j}", "split": split, "group": name, "type": kind, "context": ctx,
                              "wordings": {"A": q.strip() + offer, "B": q.strip()}, "prompt": " ".join(ctx + [q.strip() + offer]),
                              "answer": [gold], "label": lab, "choices": {LETTERS[i]: [o] for i, o in enumerate(opts)}, "gold": gold,
                              "kind": "mc", "trunc": "drop"})
    return items


test, train = [], []
for name in ("mc160", "mc500"):
    test += read(os.path.join(raw, "MCTest", f"{name}.test.tsv"), os.path.join(raw, "MCTestAnswers", f"{name}.test.ans"), "test", name)
    for split in ("train", "dev"):
        train += read(os.path.join(raw, "MCTest", f"{name}.{split}.tsv"), os.path.join(raw, "MCTest", f"{name}.{split}.ans"), split, name)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "items.jsonl"), "w") as f:
    for it in test:
        f.write(json.dumps(it) + "\n")
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for it in train:
        f.write(json.dumps({"id": it["id"], "group": it["group"], "prompt": it["prompt"], "answer": it["gold"]}) + "\n")
print(f"test {len(test)} questions, train+dev {len(train)} questions")
