"""StepGame (the regenerated Hugging Face copy) -> our own items. Standard library only; run with -I.
    python -I runs/diag/bench/convert_stepgame.py data/bench/stepgame/raw data/bench/stepgame
Wordings: A the question as it is ("What is the relation of the agent B to the agent J?"); B the same with the nine labels
offered ("... which one: left, right, above, below, upper-left, upper-right, lower-left, lower-right or overlap?", the
project's way of asking for one of several). A reply counts as a label when it names it; a hyphen may be a space."""
import json
import os
import sys

raw, out = sys.argv[1], sys.argv[2]
LABELS = ["left", "right", "above", "below", "upper-left", "upper-right", "lower-left", "lower-right", "overlap"]
CHOICES = {l: [l, l.replace("-", " ")] for l in LABELS}
CHOICES["overlap"] = ["overlap", "overlapping"]
OFFER = " which one: " + ", ".join(LABELS[:-1]) + " or " + LABELS[-1] + "?"


def convert(path, split):
    items = []
    with open(path) as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            q, lab, k = d["question"].strip(), d["label"], int(d["k_hop"])
            ctx = [s.strip() for s in d["story"]]
            items.append({"id": f"{split}-{i}", "split": split, "group": f"k{k:02d}", "context": ctx, "wordings": {"A": q, "B": q + OFFER},
                          "prompt": " ".join(ctx + [q]), "answer": CHOICES[lab], "label": lab, "choices": CHOICES, "gold": lab, "trunc": "drop"})
    return items


test, train = convert(os.path.join(raw, "test.jsonl"), "test"), convert(os.path.join(raw, "train.jsonl"), "train")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "items.jsonl"), "w") as f:
    for it in test:
        f.write(json.dumps(it) + "\n")
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for it in train:
        f.write(json.dumps({"id": it["id"], "group": it["group"], "prompt": it["prompt"], "answer": it["label"]}) + "\n")
print(f"test {len(test)}, train {len(train)}")
