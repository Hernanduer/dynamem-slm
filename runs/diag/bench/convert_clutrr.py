"""CLUTRR v1, gen_train23_test2to10 -> our own items. Standard library only; run with -I.
    python -I runs/diag/bench/convert_clutrr.py data/bench/clutrr/raw data/bench/clutrr
The story loses its [brackets]. The query (A, B) asks what B is to A (the target is B's relation to A):
  A "who is B to A?"      B "B is A's what?"   (trained: "{} has what?", "{} likes what?")
A reply counts as a relation when it names it ("son-in-law" may be "son in law"); strict also takes "the X", "his X",
"her X" and "A's X". Group: the number of relations in the chain (task_1.k)."""
import csv
import json
import os
import re
import sys

raw, out = sys.argv[1], sys.argv[2]
csv.field_size_limit(10_000_000)


def rows(path):
    with open(path, newline="") as f:
        yield from csv.DictReader(f)


def convert(path, split, labels=None):
    items = []
    for r in rows(path):
        story = r["story"].replace("[", "").replace("]", "")
        m = re.fullmatch(r"\('(.+?)', '(.+?)'\)", r["query"].strip())
        a, b = m[1], m[2]
        lab = r["target_text"].strip()
        k = int(r["task_name"].split(".")[-1])
        ctx = [x for x in re.split(r"(?<=[.!?])\s+", story.strip()) if x]
        forms = [lab, f"the {lab}", f"his {lab}", f"her {lab}", f"{a}'s {lab}"]
        items.append({"id": f"{split}-{r['id']}", "split": split, "group": f"hops{k:02d}", "context": ctx,
                      "wordings": {"A": f"who is {b} to {a}?", "B": f"{b} is {a}'s what?"}, "prompt": " ".join(ctx + [f"who is {b} to {a}?"]),
                      "answer": forms, "label": lab, "gold": lab, "trunc": "drop"})
    return items


test = convert(os.path.join(raw, "gen_train23_test2to10.test.csv"), "test")
train = convert(os.path.join(raw, "gen_train23_test2to10.train.csv"), "train")
labels = sorted({it["label"] for it in test + train})
choices = {l: [l, l.replace("-", " ")] for l in labels}
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "items.jsonl"), "w") as f:
    for it in test:
        it["choices"] = choices
        f.write(json.dumps(it) + "\n")
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for it in train:
        f.write(json.dumps({"id": it["id"], "group": it["group"], "prompt": it["prompt"], "answer": it["label"]}) + "\n")
print(f"test {len(test)}, train {len(train)}, labels {len(labels)}: {labels}")
