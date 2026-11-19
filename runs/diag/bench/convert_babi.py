"""bAbI 20 QA (English, 1k) -> our own items. Standard library only; run with -I.
    python -I runs/diag/bench/convert_babi.py data/bench/babi/raw data/bench/babi
Writes items.jsonl (the test questions) and train.jsonl (the 1k training questions, wording A), and prints the sizes of the
1k and 10k training splits."""
import json
import os
import re
import sys

raw, out = sys.argv[1], sys.argv[2]
base = os.path.join(raw, "tasks_1-20_v1-2")
COUNT = {"none": ["none", "0", "zero", "nothing"], "one": ["one", "1"], "two": ["two", "2"], "three": ["three", "3"]}
DIRS = {"n": "north", "s": "south", "e": "east", "w": "west"}
YES_NO = {"yes": ["yes"], "no": ["no"], "maybe": ["maybe", "it does not say"]}


def accepted(task, ans):
    if task == 7:
        return COUNT.get(ans, [ans])
    if task == 10 and ans == "maybe":
        return YES_NO["maybe"]
    if "," in ans:
        parts = ans.split(",")
        if task == 19:
            words = [DIRS[p] for p in parts]
            return [" ".join(parts), ", ".join(words), " ".join(words), " and ".join(words), " then ".join(words)]
        out = []
        for seq in (parts, parts[::-1]):
            out += [" and ".join(seq), ", ".join(seq), " and ".join(f"the {p}" for p in seq)]
        return out
    return [ans]


def reworded(task, q):
    """Wording B: the question in the closest trained form, where one is near; None where B would be the same as A."""
    q = q.strip()
    m = re.fullmatch(r"Is (\w+) in the (\w+)\?", q)  # 6, 9, 10: "{0} is {1}, yes or no?"
    if m:
        return f"{m[1]} is in the {m[2]}, yes or no?"
    m = re.fullmatch(r"Is the (.+?) (to the left of|to the right of|below|above|bigger than) the (.+?)\?", q)  # 17, 18
    if m:
        return f"the {m[1]} is {m[2]} the {m[3]}, yes or no?"
    m = re.fullmatch(r"Does the (.+?) fit in the (.+?)\?", q)  # 18
    if m:
        return f"the {m[1]} fits in the {m[2]}, yes or no?"
    m = re.fullmatch(r"What is (\w+) carrying\?", q)  # 8: "what does {} have?"
    if m:
        return f"what does {m[1]} have?"
    m = re.fullmatch(r"How many objects is (\w+) carrying\?", q)  # 7
    if m:
        return f"how many things does {m[1]} have?"
    m = re.fullmatch(r"Where is (\w+)\?", q)  # 1, 11-13: "where is the {} now?"
    if m:
        return f"where is {m[1]} now?"
    m = re.fullmatch(r"Where is the (\w+)\?", q)  # 2
    if m:
        return f"where is the {m[1]} now?"
    return None


def parse(path, task, split):
    items, story, n = [], [], 0
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            num, _, rest = line.partition(" ")
            if int(num) == 1:
                story, ids = [], {}
            if "\t" in rest:
                q, ans, sup = rest.split("\t")
                q = q.strip()
                support = [ids[int(s)] for s in sup.split()] if sup.strip() else []
                words = {"A": q}
                b = reworded(task, q)
                if b:
                    words["B"] = b
                item = {"id": f"qa{task}-{split}-{n}", "split": split, "group": f"qa{task}", "context": list(story), "support": support,
                        "wordings": words, "prompt": " ".join(story + [q]), "answer": accepted(task, ans), "gold": ans, "trunc": "front"}
                if ans in ("yes", "no", "maybe"):
                    item["choices"] = {k: v for k, v in YES_NO.items() if task == 10 or k != "maybe"}
                    item["label"] = ans
                items.append(item)
                n += 1
            else:
                ids[int(num)] = len(story)
                story.append(rest.strip())
    return items


def files(folder, split):
    for name in sorted(os.listdir(folder)):
        m = re.fullmatch(r"qa(\d+)_.*_" + split + r"\.txt", name)
        if m:
            yield int(m[1]), os.path.join(folder, name)


test = [it for task, p in files(os.path.join(base, "en"), "test") for it in parse(p, task, "test")]
train = [it for task, p in files(os.path.join(base, "en"), "train") for it in parse(p, task, "train")]
train10k = sum(1 for task, p in files(os.path.join(base, "en-10k"), "train") for _ in parse(p, task, "train"))
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "items.jsonl"), "w") as f:
    for it in test:
        f.write(json.dumps(it) + "\n")
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for it in train:
        f.write(json.dumps({"id": it["id"], "group": it["group"], "prompt": it["prompt"], "answer": it["answer"][0]}) + "\n")
print(f"test questions {len(test)}, 1k train questions {len(train)}, 10k train questions {train10k}")
