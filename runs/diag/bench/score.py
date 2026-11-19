"""Let a model answer a benchmark's items closed-loop and keep every reply.

    cd runs/diag/code-gn9 && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:../bench OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
        ../../../.venv/bin/python ../bench/score.py CKPT ITEMS OUT.jsonl [--n 200] [--wordings A,B] [--groups g1,g2]

A seeded sample of at most --n items per group (random.Random("bench-<group>"), the same for every model and wording) is
answered in each wording the items have (or those named). The prompt is the context sentences, a space and the question.
A prompt longer than LIMIT tokens is cut from the front, sentence by sentence, where the item allows it (trunc "front"),
and dropped and counted otherwise. One line per (item, wording) goes to OUT: the reply, its tool calls, its tokens."""
import argparse
import json
import random
import time
from collections import defaultdict

from common import answer, load_model, prompt_tokens, spelled_share

LIMIT = 1000  # tokens of the first turn, <bos><user> ... <asst> included

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("items")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--wordings", default="")
ap.add_argument("--groups", default="")
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--think", action="store_true", help="keep the chains of thought (slower)")
a = ap.parse_args()

model = load_model(a.ckpt)
tok = model.tok
by = defaultdict(list)  # group -> line numbers (the files are large: only the sample is parsed whole)
with open(a.items) as f:
    for i, line in enumerate(f):
        by[json.loads(line)["group"]].append(i)
want = set(a.groups.split(",")) if a.groups else None
keep = {}  # line number -> its place in the sample
for g in sorted(by):
    if want and g not in want:
        continue
    pool = by[g]
    for i in random.Random(f"bench-{g}").sample(pool, min(a.n, len(pool))):
        keep[i] = len(keep)
chosen = [None] * len(keep)
with open(a.items) as f:
    for i, line in enumerate(f):
        if i in keep:
            chosen[keep[i]] = json.loads(line)
ways = sorted({w for it in chosen for w in it["wordings"]})
if a.wordings:
    ways = [w for w in ways if w in a.wordings.split(",")]

t0 = time.time()
with open(a.out, "w") as f:
    for way in ways:
        rows, prompts = [], []
        for it in chosen:
            q = it["wordings"].get(way)
            if q is None:
                continue
            ctx, cut = list(it.get("context", [])), 0
            prompt = " ".join(ctx + [q])
            n = prompt_tokens(tok, prompt)
            while n > LIMIT and it.get("trunc") == "front" and ctx:
                ctx.pop(0)
                cut += 1
                prompt = " ".join(ctx + [q])
                n = prompt_tokens(tok, prompt)
            row = {"id": it["id"], "group": it["group"], "wording": way, "tokens": n, "cut": cut, "dropped": n > LIMIT}
            row.update({k: it[k] for k in ("answer", "label", "choices", "kind", "objects", "gold_set", "gold", "type") if k in it})
            if cut and "support" in it:
                row["support_cut"] = min(it["support"]) < cut if it["support"] else False
            row["spelled"], row["words"] = spelled_share(tok, prompt)
            rows.append(row)
            prompts.append(None if row["dropped"] else prompt)
        live = [i for i, p in enumerate(prompts) if p is not None]
        got = answer(model, [prompts[i] for i in live], batch=a.batch, think=a.think)
        for i, (reply, calls, trunc, thought) in zip(live, got):
            rows[i].update(reply=reply, calls=calls, truncated=trunc, prompt=prompts[i])
            if thought is not None:
                rows[i]["thought"] = thought
        for r in rows:
            f.write(json.dumps(r) + "\n")
        print(f"wording {way}: {len(live)} answered, {len(rows) - len(live)} dropped, {time.time() - t0:.0f}s so far", flush=True)
print(f"{a.ckpt} on {a.items}: {len(chosen)} items, {time.time() - t0:.0f}s")
