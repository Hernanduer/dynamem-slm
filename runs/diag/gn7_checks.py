"""Checks of runs/diag/code-gn7 (19 November), on the CPU, no model. code-gn7 is code-t1 with THREE changes to the chains of
thought, one function each (items 8, 10 and 11 of docs/reviews/2026-11-19-data-gemini-neon.md):

    order (`walked`, called by `t_order`)    who is the biggest / smallest: a walk from the first statement, every pass pointing
    count (`counted`, called by `t_str`)     the pass that says the total points nowhere, not at the last two characters again
    pick  (`picked`, called by `t_arith`)    the largest / smallest of a list: one pass says max / min and points at the number

    cd runs/diag/code-gn7 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. python -B ../gn7_checks.py
    cd runs/diag/code-t1  && ... python -B ../gn7_checks.py show      # ten turns of each kind with their chains, as that copy makes them

It makes the same streams of conversations with each copy (a process each, `dump`), and compares:
1. code-t1 as the review reads it: `order` and the lists of `arith` have no thoughts; a count's last pass repeats its place.
2. Only the chains changed: every file of the copy but slm/tasks.py is code-t1's; for each stream one hash over all that is
   not a thought or a place (sheets, loads, and of every turn its task, prompt, first wording, answer, tokens, mask, files
   before and after, loads, start; the packed rows of tokens, mask, task and turn) is the same; the turns whose thoughts or
   places differ are those three kinds, and which of them did not change.
3. Each new chain replayed pass by pass from the turn's tokens with what a pass has: what the pass before said and the tokens
   at the place it pointed at. The replay finds every place by the rule of its kind and has to arrive at the chain's own
   places, at a last pass that points nowhere, and at the answer's tokens.
4. Chain lengths before and after, the longest chain of every stream (STEPS at most), shares, examples.

The streams: `train` as `slm.data.Batches` draws it (one generator, a length a batch, the training weights, narrow and near),
`train24` the same with the second stage's REACH, `test` and `eval` as `evaluate.py` and `train.py` score
(`slm.data.fixed_convs`), the three splits of words, bytes, and conversations of one task alone (`order`, `str`, `arith`) so
that each kind has its 2,000 turns.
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
OUT = HERE.parents[1] / "build" / "gn7"
LENS, BATCH, CHUNK = (512, 1024, 2048, 4096), 24576, 128  # train.py's --lens and --batch-tokens, Config.chunk
ALONE = {"order": 170, "str": 260, "arith": 220}  # conversations of one task alone
COUNT, PICK = r"count (\d) in (\d+)", r"(max|min|biggest|smallest) of ([\d ]+)"


def dump(name):
    """The streams of the copy this runs in -> build/gn7/NAME.pkl."""
    import slm
    import slm.tasks as T
    assert Path(slm.__file__).resolve().parents[1] == Path.cwd().resolve(), slm.__file__
    words = T.Vocab(open("slm/words.txt").read().split())

    def train(seed):
        r = random.Random(seed)
        while True:
            n = r.choice(LENS)
            r.random()  # (a batch of stories, with `--p-story`)
            yield from ((n, T.conversation(r, n, CHUNK, words, T.boosted(T.TRAIN), narrow=T.NARROW, near=T.NEAR)) for _ in range(BATCH // n))

    def fixed(seed, n, max_len, tok=words, split="train", cum=T.CUM):
        T.SPLIT = split
        out = [(max_len, T.conversation(random.Random(f"{seed}-{i}"), max_len, CHUNK, tok, cum)) for i in range(n)]
        T.SPLIT = "train"
        return out

    made, streams = train("gn7-train-0"), {}
    streams["train"] = [next(made) for _ in range(600)]
    T.REACH = 24  # the second stage of training (`train.py --reach`)
    made = train("gn7-train-1")
    streams["train24"] = [next(made) for _ in range(300)]
    T.REACH = T.STEPS
    streams["test"], streams["eval"] = fixed("test", 400, 1024), fixed("eval", 64, 4096)
    for split in ("short", "long", "held"):
        streams[split] = fixed("test", 150, 1024, split=split)
    streams["bytes"] = fixed("test", 100, 1024, T.BYTES)
    for task, n in ALONE.items():
        streams[f"{task} alone"] = fixed(f"alone-{task}", n, 1024, cum=list(accumulate(w * (name == task) for name, _, w in T.TASKS)))
    out = {}
    for stream, convs in streams.items():
        rows = []
        for n, conv in convs:
            packed = T.pack(conv, n)
            turns = [dict(task=T.task_name(t.tid), prompt=t.prompt, plain=t.plain, answer=t.answer, toks=list(t.toks), mask=list(t.mask), before=t.fs_before,
                          after=t.fs_after, loads=t.loads, start=t.start, trace=dict(t.trace), spots=dict(t.spots)) for t in conv.turns]
            rows.append(dict(n=n, sheets=conv.sheets, loads=conv.loads, turns=turns, rows=hashlib.md5(packed[:4].tobytes()).hexdigest(),
                             deep=T.deepest(conv), thoughts=int((packed[4:4 + (len(packed) - 4) // (T.SLOTS + T.POINT) * T.SLOTS][::T.SLOTS] != -1).sum())))
        out[stream] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(streams=out, STEPS=T.STEPS, SLOTS=T.SLOTS, NOWHERE=T.NOWHERE, QUIET=T.QUIET), open(OUT / f"{name}.pkl", "wb"))


def show():
    """Ten turns of each kind with their chains, as the copy this runs in makes them."""
    import slm.tasks as T
    tok = T.Vocab(open("slm/words.txt").read().split())
    print(f"{T.__file__}: ten turns of each kind, a pass `what it says` -> what it points at")
    for name, fn, mine in (("order", T.t_order, lambda w, p: True), ("count", T.t_str, lambda w, p: re.fullmatch(COUNT, T.first(w, p))),
                           ("pick", T.t_arith, lambda w, p: w.q[0] == "pick")):
        w, n = T.World(random.Random(1), tok=tok), 0
        while n < 10:
            w.trace, w.spots, w.q = {}, {}, None
            prompt, policy = fn(w)
            if not mine(w, prompt):
                continue
            toks, n = tok.enc(prompt), n + 1
            print(f"[{name}] {prompt!r} -> {policy(None)!r}" + "   no thoughts" * (not w.trace))
            for at, chain in w.trace.items():
                where = [("QUIET" if s == T.QUIET else "nowhere" if s == T.NOWHERE else repr(tok.dec(toks[s[0]:s[1] + 1]))) for s in w.spots.get(at, ())]
                print(f"     token {at}: " + " | ".join(f"`{tok.dec(list(item))}`" + (f" -> {where[k]}" if where else "") for k, item in enumerate(chain)))


def rest(rows):
    """One hash over everything of a stream that is not a thought or a place."""
    keep = [(c["n"], sorted(c["sheets"].items()), sorted(c["loads"].items()), c["rows"],
             [[t[k] if k not in ("before", "after") else sorted(t[k].items()) for k in ("task", "prompt", "plain", "answer", "toks", "mask", "before", "after", "loads", "start")]
              for t in c["turns"]]) for c in rows]
    return hashlib.md5(repr(keep).encode()).hexdigest()


def kind(t):
    """Which of the three kinds a turn is, by its first wording: None for the others."""
    q = t["plain"]
    if t["task"] == "order":
        return "order " + ("biggest" if "biggest" in q[q.rfind(". ") + 2:] else "smallest")
    if t["task"] == "str" and re.fullmatch(COUNT, q):
        return "count"
    if t["task"] == "arith" and (m := re.fullmatch(PICK, q)):
        return "pick " + ("max" if m.group(1) in ("max", "biggest") else "min")
    return None


def main():
    env = dict(os.environ, PYTHONPATH=".", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    for name in ("t1", "gn7"):
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "dump", name], cwd=HERE / f"code-{name}", env=env, check=True)
    old, new = (pickle.load(open(OUT / f"{name}.pkl", "rb")) for name in ("t1", "gn7"))
    from slm.tok import ASST, BYTES, EOT, Vocab
    words = Vocab(open(HERE / "code-gn7/slm/words.txt").read().split())
    STEPS, SLOTS, NOWHERE, QUIET = (new[k] for k in ("STEPS", "SLOTS", "NOWHERE", "QUIET"))
    voc = lambda stream: BYTES if stream == "bytes" else words
    worded = [s for s in new["streams"] if s != "bytes"]

    print("1. code-t1 (every stream)")
    was = Counter()
    for stream, rows in old["streams"].items():
        for t in (t for c in rows for t in c["turns"] if kind(t)):
            what = kind(t).split()[0]
            if what == "count" and t["trace"]:
                assert set(t["trace"]) == {0} and t["spots"][0][-1] == t["spots"][0][-2] and QUIET not in t["spots"][0] and NOWHERE not in t["spots"][0]
                was[what, "the last pass points at the last two characters again"] += 1
            else:
                assert not t["trace"] and not t["spots"], t
                was[what, "no thoughts"] += 1
    for key, n in sorted(was.items()):
        print(f"   {key[0]:6s} {key[1]}: {n} turns")

    print("2. only the chains changed")
    def files(d):
        return {str(p.relative_to(d)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    a, b = files(HERE / "code-t1"), files(HERE / "code-gn7")
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    print(f"   files of code-gn7 that are not code-t1's: {differ}; slm/tasks.py md5 {b['slm/tasks.py']} (code-t1: {a['slm/tasks.py']})")
    assert differ == ["slm/tasks.py"]
    changed, total, deep = {}, Counter(), {}
    for stream in old["streams"]:
        o, n = old["streams"][stream], new["streams"][stream]
        h = rest(o), rest(n)
        pairs = [(x, y) for c, d in zip(o, n) for x, y in zip(c["turns"], d["turns"])]
        diff = [(x, y) for x, y in pairs if (x["trace"], x["spots"]) != (y["trace"], y["spots"])]
        same = Counter(kind(y) for x, y in pairs if kind(y) and (x["trace"], x["spots"]) == (y["trace"], y["spots"]))
        changed[stream], total[stream] = diff, len(pairs)
        deep[stream] = max(c["deep"] for c in o), max(c["deep"] for c in n), sum(c["thoughts"] for c in o), sum(c["thoughts"] for c in n)
        print(f"   {stream:11s} {len(o):3d} conversations {len(pairs):5d} turns {sum(len(t['toks']) for c in n for t in c['turns']):7d} tokens: the rest {h[0][:12]} / {h[1][:12]} "
              f"{'same' if h[0] == h[1] else 'DIFFERENT'}; chains changed in {len(diff):4d} turns {dict(sorted(Counter(kind(y) for _, y in diff).items()))}; of the three kinds unchanged {dict(same)}")
        assert h[0] == h[1] and len(o) == len(n) and all(kind(y) for _, y in diff)
        assert not same if stream != "bytes" else set(same) <= {"order biggest", "order smallest"}  # every turn of the three kinds changed; in bytes a name is several tokens
        assert all(x["trace"] == y["trace"] and len(x["spots"][0]) == len(y["spots"][0]) and x["spots"][0][:-1] == y["spots"][0][:-1] for x, y in diff if kind(y) == "count")

    print("3. the new chains, replayed pass by pass from the turn's tokens")
    seen, lens, facts, examples = Counter(), Counter(), Counter(), {}
    for stream, rows in new["streams"].items():
        tok = voc(stream)
        one = lambda x: tok.dec([x])
        digit = lambda x: one(x).isdigit()
        for c in rows:
            at = 1  # <bos>
            for t in c["turns"]:
                first, at = at + t["start"], at + len(t["toks"])
                what, toks, start = kind(t), t["toks"], t["start"]
                if not what or not t["trace"]:
                    continue
                assert toks[start - 1] == ASST and toks[-1] == EOT and tok.dec(toks[start:-1]) == t["answer"]
                for k, chain in t["trace"].items():
                    spots = t["spots"][k]
                    assert len(chain) == len(spots) <= STEPS and QUIET not in spots and all(1 <= len(item) <= SLOTS for item in chain)
                    assert all(s == NOWHERE or (0 < s[0] <= s[1] < start - 1 and ((first - 1) // CHUNK - 1) * CHUNK <= first - start + s[0]) for s in spots)  # in the prompt, and in the window
                if what.startswith("order"):
                    # what a pass has: the name it says (the first: the name the first statement gives on the asked side; then the token at the place it reads back),
                    # and that place. Up: a name in hand -> the `>` two before it; a `>` read back -> the name two before that. Down: a name -> the name after `cur >`.
                    assert set(t["trace"]) == {0}
                    chain, spots, up = t["trace"][0], t["spots"][0], what.endswith("biggest")
                    signs = [i for i in range(1, start - 1) if one(toks[i]) == ">"]
                    assert all(one(toks[g - 1]) == one(toks[g + 1]) == " " and one(toks[g + 3]) == "." and (g == 3 or one(toks[g - 3]) == ".") for g in signs) and signs[0] == 3
                    cur, read = toks[signs[0] - 2 if up else signs[0] + 2], None
                    for r, item in enumerate(chain):
                        assert item == (cur,), (t["prompt"], r)
                        if not up:
                            found = [g + 2 for g in signs if toks[g - 2] == cur]
                            facts["down: the name pointed at stands 4 tokens after the one in hand"] += len(found)
                        elif read in signs:
                            found = [read - 2]
                            facts["up: the name pointed at stands 2 before the `>` that was read back"] += 1
                        else:
                            found = [g for g in signs if toks[g + 2] == cur]
                            facts["up: the `>` pointed at stands 2 before the name in hand (and the bigger name 4 before it)"] += len(found)
                        assert len(found) <= 1 and spots[r] == ((found[0], found[0]) if found else NOWHERE), (t["prompt"], r, found, spots[r])
                        if not found:
                            assert r == len(chain) - 1
                            break
                        cur, read = toks[found[0]], found[0]
                    names = [toks[g - 2] for g in signs], [toks[g + 2] for g in signs]
                    (end,) = set(names[0]) - set(names[1]) if up else set(names[1]) - set(names[0])  # the order's own end, whatever the walk did
                    assert [cur] == toks[start:-1] and cur == end
                    lens[what, f"{len(signs) + 1} names", len(chain)] += stream != "bytes"
                elif what == "count":
                    # a pass has the count it said and the two tokens it reads back; it adds those that are the character, and points at the two after them
                    assert set(t["trace"]) == {0}
                    chain, spots = t["trace"][0], t["spots"][0]
                    ch, s = re.fullmatch(COUNT, t["plain"]).groups()
                    lo, hi = start - 1 - len(s), start - 2  # the string's first and last token: it ends the prompt
                    assert tok.dec(toks[lo:hi + 1]).strip() == s and all(digit(x) for x in toks[lo:hi + 1]) and not digit(toks[lo - 1])
                    n, read = 0, None
                    for r, item in enumerate(chain):
                        n += sum(one(toks[i]) == ch for i in range(read[0], read[1] + 1)) if read else 0  # (the token before the string is no digit)
                        nxt = (lo - len(s) % 2, lo - len(s) % 2 + 1) if read is None else (read[1] + 1, read[1] + 2)
                        assert tok.dec(list(item)).strip() == str(n) and spots[r] == (nxt if nxt[1] <= hi else NOWHERE), (t["prompt"], r)
                        read = nxt
                    assert read[0] == hi + 1 and spots[-1] == NOWHERE and NOWHERE not in spots[:-1] and str(n) == t["answer"] == str(s.count(ch))
                    lens[what, f"{len(s)} characters", len(chain)] += stream != "bytes"
                else:
                    # the one pass: max or min by the question's word, and the place of the number that is it (the pointer's pick); the answer's tokens from the place
                    name, xs = re.fullmatch(PICK, t["plain"]).groups()
                    xs, f = [int(x) for x in xs.split()], max if name in ("max", "biggest") else min
                    runs, i = [], 1
                    while i < start - 1:  # every number of the prompt: where its digits stand
                        j = i
                        while digit(toks[j]):
                            j += 1
                        runs, i = runs + [(i, j - 1)] * (j > i), max(j, i + 1)
                    value = lambda run: int(tok.dec(toks[run[0]:run[1] + 1]))
                    assert [value(run) for run in runs] == xs
                    lo, hi = next(run for run in runs if value(run) == f(xs))  # the first of them
                    span = (lo - (lo == hi), hi)
                    assert not digit(toks[span[0]]) or lo < hi
                    assert set(t["trace"]) == {0, 1} and all(t["trace"][k] == (tuple(tok.enc(f.__name__)[:SLOTS]),) and t["spots"][k] == (span,) for k in (0, 1))
                    said = [toks[span[0]] if digit(toks[span[0]]) else toks[span[1]], toks[span[1]] if digit(toks[span[0]]) else EOT]  # the first token, the second
                    assert said == toks[start:start + 2] and toks[start + 2:] == [EOT] * (lo < hi)
                    facts["pick: the number stands twice in the list (the first is pointed at)"] += xs.count(f(xs)) > 1
                    lens[what, f"an answer of {hi - lo + 1} digit{'s' * (lo < hi)}", 1] += stream != "bytes"
                seen[what, stream != "bytes"] += 1
                if stream == "test":
                    examples.setdefault((what, len(t["answer"]) if what.startswith("pick") else len(t["trace"][0])), t)
    print(f"   turns replayed (words / bytes): {dict(sorted((k, (seen[k, True], seen[k, False])) for k in {k for k, _ in seen}))}")
    for key, n in sorted(facts.items()):
        print(f"   {key}: {n}")
    assert all(seen[k, True] >= 2000 for k in ("count", "pick max", "pick min", "order biggest", "order smallest"))
    assert sum(seen.values()) == sum(1 for rows in new["streams"].values() for c in rows for t in c["turns"] if kind(t) and t["trace"])

    print("4. chain lengths (passes before the token), streams of words; before -> after")
    before = Counter()
    for stream in worded:
        for t in (t for c in old["streams"][stream] for t in c["turns"] if kind(t)):
            before[kind(t), len(t["trace"].get(0, ()))] += 1
    for what in ("order smallest", "order biggest", "count", "pick max", "pick min"):
        after = Counter()
        for (k, group, n), v in lens.items():
            after[group, n] += v * (k == what)
        by = {}
        for (group, n), v in sorted(after.items()):
            if v:
                by.setdefault(group, []).append(f"{n}: {v}")
        was_ = ", ".join(f"{n}: {v}" for (k, n), v in sorted(before.items()) if k == what)
        print(f"   {what:14s} before {{{was_}}}; after " + "; ".join(f"{g} {{{', '.join(v)}}}" for g, v in by.items()))
    mean = lambda what: sum(n * v for (k, _, n), v in lens.items() if k == what) / max(1, sum(v for (k, _, n), v in lens.items() if k == what))
    print(f"   mean passes: order smallest {mean('order smallest'):.2f}, order biggest {mean('order biggest'):.2f}, count {mean('count'):.2f} (as before), pick 1 on each of two tokens")
    print("   longest chain and thought passes of each stream, code-t1 -> code-gn7: " + "; ".join(f"{s} {d[0]} -> {d[1]}, {d[2]} -> {d[3]}" for s, d in deep.items()))
    assert all(d[1] <= (24 if s == "train24" else STEPS) and d[1] == d[0] for s, d in deep.items())
    assert max(n for (k, _, n) in lens) <= STEPS
    for stream in ("train", "train24", "test", "eval", "short", "long", "held", "bytes"):
        tasks = Counter(t["task"] for c in new["streams"][stream] for t in c["turns"])
        by = Counter(kind(y).split()[0] for _, y in changed[stream])
        print(f"   {stream:8s} changed: " + ", ".join(f"{k} {by[k]} = {by[k] / total[stream]:.2%} of the {total[stream]} turns ({by[k] / max(1, tasks[task]):.0%} of `{task}`)"
                                                    for k, task in (("order", "order"), ("count", "str"), ("pick", "arith"))))
    print("   examples (stream `test`): a pass `what it says` -> what it points at")
    for key in (("order smallest", 3), ("order biggest", 5), ("order biggest", 1), ("count", 4), ("count", 3), ("pick max", 2), ("pick min", 1)):
        t = examples[key]  # (order, count: by the passes of the chain; pick: by the digits of the answer)
        print(f"   ({key[0]}) <user>{t['prompt']}<asst>{t['answer']}<eot>")
        for k, chain in t["trace"].items():
            where = ["nowhere" if s == NOWHERE else repr(words.dec(t["toks"][s[0]:s[1] + 1])) + f" (tokens {s[0]}-{s[1]})" for s in t["spots"][k]]
            print(f"       token {k}: " + " | ".join(f"`{words.dec(list(item)).strip()}` -> {where[r]}" for r, item in enumerate(chain)))
    print("ok")


if __name__ == "__main__":
    dump(sys.argv[2]) if sys.argv[1:2] == ["dump"] else show() if sys.argv[1:2] == ["show"] else main()
