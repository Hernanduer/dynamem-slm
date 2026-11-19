"""Entity tracking "boxes" (Kim & Schuster 2023; Base split test, NumOps split train) -> our own items. Standard library only;
run with -I.
    python -I runs/diag/bench/convert_boxes.py data/bench/boxes/raw data/bench/boxes
The context is the description (start state and operations); the question asks for one box:
  A "what is in box 3?"   (trained: "what is in {}?")      B "what does box 3 have?"   (trained: "what does {} have?")
Strict: the reply is the contents in the data's order ("the cake and the fan", "cake and fan", "box 3 contains the cake and
the fan", commas allowed) or, for an empty box, "nothing" / "empty" / "it is empty" / "box 3 is empty" / "none".
Lenient (the paper's measure, a set): the objects of the scenario the reply names are exactly the box's; an empty box needs
no object named and "empty", "nothing" or "none". Group: the number of operations that touched the box (numops, 5+ pooled)."""
import json
import os
import re
import sys

raw, out = sys.argv[1], sys.argv[2]
base = os.path.join(raw, "boxes-dataset-v1")
EMPTY = ["nothing", "empty", "it is empty", "is empty", "none"]


def accepted(box, objs):
    if not objs:
        return EMPTY + [f"box {box} is empty"]
    the = [f"the {o}" for o in objs]
    lists = [" and ".join(the), " and ".join(objs), ", ".join(the[:-1]) + " and " + the[-1] if len(objs) > 1 else the[0],
             ", ".join(objs[:-1]) + " and " + objs[-1] if len(objs) > 1 else objs[0]]
    lists = list(dict.fromkeys(lists))
    return lists + [f"box {box} contains {x}" for x in lists] + [f"contains {x}" for x in lists]


def convert(path, split, keep=None):
    items = []
    with open(path) as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            m = re.fullmatch(r"(.*) Box (\d+) <extra_id_0> \.", d["sentence_masked"].strip(), re.S)
            desc, box = m[1].strip(), int(m[2])
            content = d["masked_content"].replace("<extra_id_0>", "").strip()
            objs = [] if content == "is empty" else re.findall(r"the (\w+)", content)
            scene = sorted(set(re.findall(r"the (\w+)", desc)))
            ops = d["numops"]
            ctx = [x for x in re.split(r"(?<=\.)\s+", desc) if x]
            items.append({"id": f"{split}-{i}", "split": split, "group": f"ops{min(ops, 5)}" + ("+" if ops >= 5 else ""), "context": ctx,
                          "wordings": {"A": f"what is in box {box}?", "B": f"what does box {box} have?"},
                          "prompt": " ".join(ctx + [f"what is in box {box}?"]), "answer": accepted(box, objs), "objects": scene, "gold_set": objs,
                          "gold": content, "kind": "boxes", "trunc": "drop"})
    return items


test = convert(os.path.join(base, "t5_boxes_nso_exp2_max3", "test-t5.jsonl"), "test")
train = convert(os.path.join(base, "t5_boxes_nso_numops_trainlen=2_exp2_max3", "train-t5.jsonl"), "train")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "items.jsonl"), "w") as f:
    for it in test:
        f.write(json.dumps(it) + "\n")
with open(os.path.join(out, "train.jsonl"), "w") as f:
    for it in train:
        f.write(json.dumps({"id": it["id"], "group": it["group"], "prompt": it["prompt"], "answer": it["answer"][0]}) + "\n")
print(f"test {len(test)} (Base split), train {len(train)} (NumOps split train file)")
