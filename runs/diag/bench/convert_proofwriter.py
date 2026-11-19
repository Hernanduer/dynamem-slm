"""ProofWriter (V2020.12.3, depth-5 test sets, open- and closed-world) -> our own items. Standard library only; run with -I.
    python -I runs/diag/bench/convert_proofwriter.py data/bench/proofwriter/raw data/bench/proofwriter
Questions are statements ("The squirrel is big."); the three wordings put them as the project's yes/no questions:
  A  "The squirrel is big, yes or no?"          (trained: "{0} is {1}, yes or no?")
  B  "would you say the squirrel is big?"       (trained: "would you say {0} is {1}?")
  C  "is the squirrel big?" / "does the lion eat the tiger?" / "is the cow not big?" / "does the lion not visit the squirrel?"
     (trained: "is the {0} {1}?", "does {0} like {1}?")
Labels and the replies that count as each (fixed before scoring):
  open world:   true <- yes | true;  false <- no | false;  unknown <- it does not say | unknown
  closed world: true <- yes | true;  false <- no | false | it does not say | unknown   (closed world: what is not shown is false)"""
import json
import os
import re
import sys

raw, out = sys.argv[1], sys.argv[2]
base = os.path.join(raw, "proofwriter-dataset-V2020.12.3")
VERB = {"chases": "chase", "eats": "eat", "likes": "like", "needs": "need", "sees": "see", "visits": "visit"}
OWA = {"true": ["yes", "true"], "false": ["no", "false"], "unknown": ["it does not say", "unknown"]}
CWA = {"true": ["yes", "true"], "false": ["no", "false", "it does not say", "unknown"]}


def lower_first(s):
    return s if re.match(r"(Anne|Bob|Charlie|Dave|Erin|Fiona|Gary|Harry)\b", s) else s[0].lower() + s[1:]


def inverted(st):
    s = st.rstrip(".")
    m = re.fullmatch(r"(.+?) is not (.+)", s)
    if m:
        return f"is {lower_first(m[1])} not {m[2]}?"
    m = re.fullmatch(r"(.+?) does not (\w+) (.+)", s)
    if m:
        return f"does {lower_first(m[1])} not {m[2]} {m[3]}?"
    m = re.fullmatch(r"(.+?) is (.+)", s)
    if m:
        return f"is {lower_first(m[1])} {m[2]}?"
    m = re.fullmatch(r"(.+?) (\w+s) (.+)", s)
    if m and m[2] in VERB:
        return f"does {lower_first(m[1])} {VERB[m[2]]} {m[3]}?"
    return None


def sentences(text):
    return [x for x in re.split(r"(?<=\.)\s+", text.strip()) if x]


def label(a):
    return {True: "true", False: "false"}.get(a, str(a).lower())


def convert(path, world, split):
    items, bad = [], 0
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            ctx = sentences(d["theory"])
            for qid, q in d["questions"].items():
                st, lab = q["question"].strip(), label(q["answer"])
                c = inverted(st)
                if c is None:
                    bad += 1
                    continue
                words = {"A": st.rstrip(".") + ", yes or no?", "B": "would you say " + lower_first(st.rstrip(".")) + "?", "C": c}
                choices = OWA if world == "OWA" else CWA
                items.append({"id": f"{world}-{d['id']}-{qid}", "split": split, "group": f"{world}-d{q['QDep']}", "context": ctx,
                              "wordings": words, "prompt": " ".join(ctx + [words["A"]]), "answer": choices[lab], "label": lab,
                              "choices": choices, "gold": lab, "trunc": "drop"})
    return items, bad


test, skipped = [], 0
for world in ("OWA", "CWA"):
    got, bad = convert(os.path.join(base, world, "depth-5", "meta-test.jsonl"), world, "test")
    test += got
    skipped += bad
train, tbad = convert(os.path.join(base, "OWA", "depth-3", "meta-train.jsonl"), "OWA", "train")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "items.jsonl"), "w") as f:
    for it in test:
        f.write(json.dumps(it) + "\n")
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for it in train:
        f.write(json.dumps({"id": it["id"], "group": it["group"], "prompt": it["prompt"], "answer": it["answer"][0]}) + "\n")
print(f"test questions {len(test)} (statements not turned into a question: {skipped}); OWA depth-3 train questions {len(train)} ({tbad} not turned)")
