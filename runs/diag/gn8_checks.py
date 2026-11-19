"""Checks of runs/diag/code-gn8 (19 November), on the CPU, no model. code-gn8 is code-da (the tree at b0e9717) with three
changes to the chains of thought in slm/tasks.py:

    order   `walked`, `t_order`       the pointing walk of code-gn7, the code as there
    deref   `t_deref`                 the chain also on the token after a one-digit answer, as build/gn6/only-7 has it
    bigger  `descended`, `t_bigger`   the walk down from a points: the first pass says a and points at the name after `a >`,
                                      each later pass says the name it reads back and points at the name after `cur >`; the
                                      pass that reads back b points at b in the question, one that finds no name points nowhere

    cd runs/diag/code-gn8 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. python -B ../gn8_checks.py > ../../../build/gn8/checks.out

It makes the same streams of conversations with code-da and code-gn8, and some of them with code-gn7 and build/gn6/only-7 (a
process each, `dump`), and compares:
1. Only the chains changed: every file of the copy but slm/tasks.py and FROZEN is code-da's; for each stream one hash over all
   that is not a thought or a place (sheets, loads, and of every turn its task, prompt, first wording, answer, tokens, mask,
   files before and after, loads, start; the packed rows of tokens, mask, task and turn) is the same; the turns whose thoughts
   or places differ are of `order`, `bigger`, `deref` and `deref_multi`, counted by kind, and those of them that did not change.
2. `bigger`'s new chain re-derived from the turn's tokens alone: the first pass says the name the question takes for the bigger
   one; every later pass says the token at the place the pass before pointed at; each place is the name after `cur >`, or, for
   the pass that holds b, b's one mention in the question, or nowhere where no name stands after `cur >`; the answer is yes
   exactly where the last pass found a place. Lengths, the window, and the chains that are cut.
3. The `order` chains are token for token code-gn7's and the `deref` chains only-7's, turn by turn on the same seeds (the
   prompts are the same in all four copies).
4. Lengths before and after, the longest chain of every stream, shares, examples.

The streams: `train` as `slm.data.Batches` draws it (one generator, a length a batch, the training weights, narrow and near),
`reach` the same with the second stage's REACH (24), `test` and `eval` as `evaluate.py` and `train.py` score
(`slm.data.fixed_convs`), the three splits of words, bytes, and conversations of one task alone (`bigger`, at both reaches;
`order`; the three of `deref`).
"""
import hashlib
import os
import pickle
import random
import re
import subprocess
import sys
from collections import Counter
from itertools import accumulate
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "build" / "gn8"
LENS, BATCH, CHUNK = (512, 1024, 2048, 4096), 24576, 128  # train.py's --lens and --batch-tokens, Config.chunk
COPIES = {"da": HERE / "code-da", "gn8": HERE / "code-gn8", "gn7": HERE / "code-gn7", "only7": HERE.parents[1] / "build/gn6/only-7"}
SOME = ("train", "reach", "test", "order alone", "deref alone")  # the streams made with code-gn7 and only-7 too
MINE = ("order", "bigger", "deref", "deref_multi")


def dump(name, which):
    """The streams of the copy this runs in -> build/gn8/NAME.pkl."""
    import slm
    import slm.tasks as T
    assert Path(slm.__file__).resolve().parents[1] == Path.cwd().resolve(), slm.__file__
    words = T.Vocab(open("slm/words.txt").read().split())

    def train(seed, n):
        r, out = random.Random(seed), []
        while len(out) < n:
            size = r.choice(LENS)
            r.random()  # (a batch of stories, with `--p-story`)
            out += [(size, T.conversation(r, size, CHUNK, words, T.boosted(T.TRAIN), narrow=T.NARROW, near=T.NEAR)) for _ in range(BATCH // size)]
        return out[:n]

    def fixed(seed, n, max_len, tok=words, split="train", cum=T.CUM):
        T.SPLIT = split
        out = [(max_len, T.conversation(random.Random(f"{seed}-{i}"), max_len, CHUNK, tok, cum)) for i in range(n)]
        T.SPLIT = "train"
        return out

    alone = lambda *tasks: list(accumulate(w * (name in tasks) for name, _, w in T.TASKS))
    def far(make):  # with the second stage's REACH (`train.py --reach`)
        T.REACH = 24
        out = make()
        T.REACH = T.STEPS
        return out
    makers = {
        "train": lambda: train("gn8-train-0", 500), "reach": lambda: far(lambda: train("gn8-train-1", 300)),
        "test": lambda: fixed("test", 400, 1024), "eval": lambda: fixed("eval", 64, 4096),
        "short": lambda: fixed("test", 150, 1024, split="short"), "long": lambda: fixed("test", 150, 1024, split="long"),
        "held": lambda: fixed("test", 150, 1024, split="held"), "bytes": lambda: fixed("test", 100, 1024, T.BYTES),
        "bigger alone": lambda: fixed("alone-bigger", 300, 1024, cum=alone("bigger")),
        "bigger alone, reach": lambda: far(lambda: fixed("alone-bigger-far", 120, 1024, cum=alone("bigger"))),
        "order alone": lambda: fixed("alone-order", 60, 1024, cum=alone("order")),
        "deref alone": lambda: fixed("alone-deref", 60, 1024, cum=alone("deref", "deref_multi", "deref_alike")),
    }
    out = {}
    for stream in which or makers:
        rows = []
        for n, conv in makers[stream]():
            packed = T.pack(conv, n)
            turns = [dict(task=T.task_name(t.tid), prompt=t.prompt, plain=t.plain, answer=t.answer, toks=list(t.toks), mask=list(t.mask), before=t.fs_before,
                          after=t.fs_after, loads=t.loads, start=t.start, trace=dict(t.trace), spots=dict(t.spots)) for t in conv.turns]
            rows.append(dict(n=n, sheets=conv.sheets, loads=conv.loads, turns=turns, rows=hashlib.md5(packed[:4].tobytes()).hexdigest(),
                             deep=T.deepest(conv), thoughts=int((packed[4:4 + (len(packed) - 4) // (T.SLOTS + T.POINT) * T.SLOTS][::T.SLOTS] != -1).sum())))
        out[stream] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(streams=out, STEPS=T.STEPS, SLOTS=T.SLOTS, NOWHERE=T.NOWHERE, QUIET=T.QUIET), open(OUT / f"{name}.pkl", "wb"))


def rest(rows):
    """One hash over everything of a stream that is not a thought or a place."""
    keep = [(c["n"], sorted(c["sheets"].items()), sorted(c["loads"].items()), c["rows"],
             [[t[k] if k not in ("before", "after") else sorted(t[k].items()) for k in ("task", "prompt", "plain", "answer", "toks", "mask", "before", "after", "loads", "start")]
              for t in c["turns"]]) for c in rows]
    return hashlib.md5(repr(keep).encode()).hexdigest()


def kind(t):
    """The kind of a turn of the four tasks concerned: None for the others."""
    q = t["plain"]
    if t["task"] == "order":
        return "order " + ("biggest" if "biggest" in q[q.rfind(". ") + 2:] else "smallest")
    if t["task"] == "bigger":
        return "bigger " + t["answer"]
    if t["task"] in ("deref", "deref_multi"):
        return f"{t['task']} {'one digit' if len(t['answer']) == 1 else 'two digits'}" + ", no chain" * (not t["trace"])  # (no chain: the asked variable holds the number)
    return None


def main():
    env = dict(os.environ, PYTHONPATH=".", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    for name, where in COPIES.items():
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "dump", name, *(SOME if name in ("gn7", "only7") else ())], cwd=where, env=env, check=True)
    old, new, gn7, only7 = (pickle.load(open(OUT / f"{name}.pkl", "rb")) for name in COPIES)
    from slm.tok import ASST, BYTES, EOT, Vocab
    words = Vocab(open(COPIES["gn8"] / "slm/words.txt").read().split())
    STEPS, SLOTS, NOWHERE, QUIET = (new[k] for k in ("STEPS", "SLOTS", "NOWHERE", "QUIET"))
    reach = lambda stream: 24 if "reach" in stream else STEPS

    print("1. only the chains changed (code-da -> code-gn8)")
    def files(d):
        return {str(p.relative_to(d)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    a, b = files(COPIES["da"]), files(COPIES["gn8"])
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    print(f"   files of code-gn8 that are not code-da's: {differ}; slm/tasks.py md5 {b['slm/tasks.py']} (code-da: {a['slm/tasks.py']})")
    assert differ == ["FROZEN", "slm/tasks.py"]
    changed, total, deep, kept = {}, Counter(), {}, Counter()
    for stream in old["streams"]:
        o, n = old["streams"][stream], new["streams"][stream]
        h = rest(o), rest(n)
        pairs = [(x, y) for c, d in zip(o, n) for x, y in zip(c["turns"], d["turns"])]
        diff = [(x, y) for x, y in pairs if (x["trace"], x["spots"]) != (y["trace"], y["spots"])]
        same = Counter(kind(y) for x, y in pairs if kind(y) and (x["trace"], x["spots"]) == (y["trace"], y["spots"]))
        changed[stream], total[stream] = diff, len(pairs)
        deep[stream] = max(c["deep"] for c in o), max(c["deep"] for c in n), sum(c["thoughts"] for c in o), sum(c["thoughts"] for c in n)
        print(f"   {stream:19s} {len(o):3d} conversations {len(pairs):5d} turns: the rest {h[0][:12]} / {h[1][:12]} {'same' if h[0] == h[1] else 'DIFFERENT'}; chains changed in {len(diff):4d} turns "
              f"{dict(sorted(Counter(kind(y) for _, y in diff).items()))}; of the four tasks unchanged {dict(sorted(same.items()))}")
        assert h[0] == h[1] and len(o) == len(n) and all(y["task"] in MINE for _, y in diff)
        if stream != "bytes":  # every order and bigger turn changed, and every one-digit answer of deref; nothing else of the four tasks
            assert all(k.endswith(("two digits", "no chain")) for k in same), same
            assert not any(kind(y).endswith(("two digits", "no chain")) for _, y in diff)
        else:  # in bytes a name is several tokens: order has no chain and bigger keeps the one it had
            assert all(k.startswith(("order", "bigger")) or k.endswith(("two digits", "no chain")) for k in same), same

    print("2. `bigger`'s new chain, re-derived from the turn's tokens alone")
    seen, lens, cut, facts, examples = Counter(), Counter(), Counter(), Counter(), {}
    for stream, rows in new["streams"].items():
        tok = BYTES if stream == "bytes" else words
        one = lambda x: tok.dec([x])
        for c in rows:
            at = 1  # <bos>
            for t in c["turns"]:
                first, at = at + t["start"], at + len(t["toks"])
                if t["task"] != "bigger":
                    continue
                toks, start = t["toks"], t["start"]
                if not t["spots"]:  # the chain it had: the path, said
                    kept[stream] += 1
                    continue
                assert set(t["trace"]) == set(t["spots"]) == {0} and toks[start - 1] == ASST and tok.dec(toks[start:-1]) == t["answer"] in ("yes", "no")
                chain, spots = t["trace"][0], t["spots"][0]
                assert len(chain) == len(spots) <= reach(stream) and QUIET not in spots and all(len(item) == 1 for item in chain)
                assert all(s == NOWHERE or (0 < s[0] == s[1] < start - 1 and ((first - 1) // CHUNK - 1) * CHUNK <= first - start + s[0]) for s in spots)  # one token of the prompt, in the window
                below, i = {}, 1  # the statements: a name -> where the name after `name >` stands
                while one(toks[i + 1]) == " " and one(toks[i + 2]) == ">" and one(toks[i + 3]) == " " and one(toks[i + 5]) == ".":
                    assert toks[i] not in below
                    below[toks[i]], i = i + 4, i + 6
                m = re.fullmatch(r"is (\S+) ([<>]) (\S+)\?", t["plain"][t["plain"].rfind(". ") + 2:])  # the question, in its first wording: which name it takes for the bigger one
                big, b = (tok.enc(m.group(k))[0] for k in ((1, 3) if m.group(2) == ">" else (3, 1)))
                asked = [k for k in range(i, start - 1) if toks[k] == b]  # b's mentions in the question
                assert big in toks[i:start - 1] and asked, t["prompt"]
                if len(asked) > 1:  # a name that is also a word of the question ("smaller is smaller than x"): the place is the wording's (`mention`)
                    facts["turns in which b's word stands twice in the question (the place: one of the two, by the wording)"] += 1
                    asked = [k for k in asked if (k, k) == spots[-1]] or asked[:1]  # (a "no" never points there)
                cur, found = big, None
                for r, item in enumerate(chain):
                    assert item == (cur,), (t["prompt"], r)  # the first: the question's bigger name; then the token at the place read back
                    found = (asked[0], asked[0]) if cur == b else (below[cur], below[cur]) if cur in below else NOWHERE
                    assert spots[r] == found, (t["prompt"], r, spots[r], found)
                    if found == NOWHERE or cur == b:
                        assert r == len(chain) - 1
                        break
                    facts["the name pointed at stands 4 tokens after the one in hand"] += toks[found[0] - 4] == cur
                    facts["places in the statements"] += 1
                    cur = toks[found[0]]
                else:  # the loop had no pass for the last one: the pass that reads back the last name answers
                    assert len(chain) == reach(stream) and (cur == b or cur not in below)
                    cut[stream] += 1
                    found = "cut"
                yes = cur == b
                assert (t["answer"] == "yes") == yes and (found == "cut" or (found != NOWHERE) == yes)
                seen[kind(t), "reach" in stream] += 1
                lens[stream, len(chain)] += 1
                if stream == "test":
                    examples.setdefault((kind(t), len(chain)), t)
    print(f"   turns replayed (first stage / REACH 24): {dict(sorted((k, (seen[k, False], seen[k, True])) for k in {k for k, _ in seen}))}")
    for key, n in sorted(facts.items()):
        print(f"   {key}: {n}")
    print(f"   chains cut before their last pass (a path of as many names as the loop has passes): {dict(cut)}")
    print(f"   turns that keep the chain they had, said and not pointed: {dict(kept)}")
    assert all(seen[k, False] >= 2000 for k in ("bigger yes", "bigger no")) and set(kept) <= {"bytes"} and not any("reach" in s for s in cut)

    print("3. the `order` chains are code-gn7's and the `deref` chains only-7's, turn by turn")
    for other, name, tasks in ((gn7, "code-gn7", ("order",)), (only7, "only-7", ("deref", "deref_multi", "deref_alike"))):
        n = Counter()
        for stream in SOME:
            for c, d in zip(new["streams"][stream], other["streams"][stream]):
                assert len(c["turns"]) == len(d["turns"])
                for x, y in zip(c["turns"], d["turns"]):
                    assert (x["task"], x["prompt"], x["answer"], x["toks"], x["mask"]) == (y["task"], y["prompt"], y["answer"], y["toks"], y["mask"])
                    if x["task"] in tasks:
                        assert (x["trace"], x["spots"]) == (y["trace"], y["spots"]), x["prompt"]
                        n[x["task"]] += 1
                        n[x["task"] + ", a chain on the token after a one-digit answer"] += x["task"] != "order" and len(x["answer"]) == 1 and 1 in x["trace"] and x["toks"][x["start"] + 1] == EOT
        print(f"   {name}: the same prompts in every turn of {', '.join(SOME)}; the same chains in {dict(sorted(n.items()))}")
    for stream in new["streams"]:  # item 7 as it is: the chain of the first token again on the second, which is the <eot> after one digit
        for c in new["streams"][stream]:
            for t in c["turns"]:
                if t["task"] in ("deref", "deref_multi") and t["trace"]:
                    assert set(t["trace"]) == {0, 1} and t["trace"][0] == t["trace"][1] and t["spots"].get(0) == t["spots"].get(1)

    print("4. lengths, shares, examples")
    for stream in ("bigger alone", "bigger alone, reach"):
        before = Counter(len(t["trace"].get(0, ())) for c in old["streams"][stream] for t in c["turns"])
        after = {n: v for (s, n), v in sorted(lens.items()) if s == stream}
        print(f"   bigger, passes before the answer ({stream}): before {dict(sorted(before.items()))}; after {after}")
    print("   longest chain and thought passes of each stream, code-da -> code-gn8: " + "; ".join(f"{s} {d[0]} -> {d[1]}, {d[2]} -> {d[3]}" for s, d in deep.items()))
    assert all(d[1] <= reach(s) and (d[1] == d[0] or "reach" in s) for s, d in deep.items())  # (the first stage: STEPS, as it was; a walk of `bigger` has a pass more)
    for stream in ("train", "reach", "test", "eval", "short", "long", "held", "bytes"):
        by = Counter(y["task"] for _, y in changed[stream])
        tasks = Counter(t["task"] for c in new["streams"][stream] for t in c["turns"])
        print(f"   {stream:6s} changed: " + ", ".join(f"{k} {by[k]} of {tasks[k]} = {by[k] / total[stream]:.2%} of the {total[stream]} turns" for k in MINE))
    print("   examples (stream `test`): a pass `what it says` -> what it points at")
    for key in sorted(k for k in examples if k[1] in (2, 4)):
        t = examples[key]
        cutq = t["prompt"].rfind(". ") + 2
        where = ["nowhere" if s == NOWHERE else f"{words.dec(t['toks'][s[0]:s[1] + 1]).strip()} in " + ("the question" if s[0] >= len(words.enc(t["prompt"][:cutq])) else "its statement") for s in t["spots"][0]]
        print(f"   ({key[0]}) <user>{t['prompt']}<asst>{t['answer']}<eot>")
        print("       " + " | ".join(f"`{words.dec(list(item)).strip()}` -> {where[r]}" for r, item in enumerate(t["trace"][0])))
    print("ok")


if __name__ == "__main__":
    dump(sys.argv[2], sys.argv[3:]) if sys.argv[1:2] == ["dump"] else main()
