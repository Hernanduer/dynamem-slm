"""Checks of runs/diag/code-g1 (19 November), on the CPU, no model. code-g1 is code-t1 with ONE change to the data: the
yes / no questions of `passage` point (item 1 of docs/reviews/2026-11-19-data-gemini-neon.md; `slm.tasks.passage`, "From
19 November"). Their chain in code-t1: what the passage says, no pass pointing. In code-g1: what the question is about,
pointed at in the sentence that says the fact; (the giver, not pointed;) what that sentence says of it, pointed at there;
that again, pointed at in the question, or at nothing where the question names another.

    cd runs/diag/code-g1 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. python -B ../g1_checks.py

It makes the same streams of conversations with each copy (a process each, `dump`), and compares:
1. code-t1 as the review reads it: no yes / no turn of `passage` points; what its thoughts are.
2. Only the chains changed: every file of the copy but slm/tasks.py is code-t1's; for each stream, one hash over all that
   is not a thought or a place (sheets, loads, and of every turn its task, prompt, first wording, answer, tokens, mask,
   files before and after, loads, start; the packed rows of tokens, mask, task and turn) is the same; the turns whose
   thoughts or places differ are yes / no turns of `passage`, and a stream of bytes has none.
3. The new chains, read back from the tokens of the turn alone and from the passage taken apart again here: the steps,
   what each pass points at and in which sentence, the place in the question (the one mention of the value there), a
   thought = the first tokens of what its pass points at, word tokens only, the lengths, the window.
   `mention` by itself: every wording and style of the three kinds of question, with the thing's word twice in some.
4. The share of the turns that changed, and examples.

The streams: `train` as `slm.data.Batches` draws it (one generator, a length a batch, the training weights, narrow and
near), `test` and `eval` as `evaluate.py` and `train.py` score (`slm.data.fixed_convs`), the three splits of words, bytes.
"""
import hashlib
import os
import pickle
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "build" / "g1"
LENS, BATCH, CHUNK = (512, 1024, 2048, 4096), 24576, 128  # train.py's --lens and --batch-tokens, Config.chunk
PLACE = r"(?:in|on|under|by) the \w+"


def dump(name):
    """The streams of the copy this runs in -> build/g1/NAME.pkl."""
    import slm
    import slm.tasks as T
    assert Path(slm.__file__).resolve().parents[1] == Path.cwd().resolve(), slm.__file__
    words = T.Vocab(open("slm/words.txt").read().split())

    def train(r=random.Random("g1-train-0")):
        while True:
            n = r.choice(LENS)
            r.random()  # (a batch of stories, with `--p-story`)
            yield from ((n, T.conversation(r, n, CHUNK, words, T.boosted(T.TRAIN), narrow=T.NARROW, near=T.NEAR)) for _ in range(BATCH // n))

    def fixed(seed, n, max_len, tok=words, split="train"):
        T.SPLIT = split
        out = [(max_len, T.conversation(random.Random(f"{seed}-{i}"), max_len, CHUNK, tok)) for i in range(n)]
        T.SPLIT = "train"
        return out

    made, streams = train(), {}
    streams["train"] = [next(made) for _ in range(600)]
    streams["test"], streams["eval"] = fixed("test", 400, 1024), fixed("eval", 64, 4096)
    for split in ("short", "long", "held"):
        streams[split] = fixed("test", 150, 1024, split=split)
    streams["bytes"] = fixed("test", 100, 1024, T.BYTES)
    out = {}
    for stream, convs in streams.items():
        rows = []
        for n, conv in convs:
            packed = T.pack(conv, n)
            turns = [dict(task=T.task_name(t.tid), prompt=t.prompt, plain=t.plain, answer=t.answer, toks=list(t.toks), mask=list(t.mask), before=t.fs_before,
                          after=t.fs_after, loads=t.loads, start=t.start, trace=dict(t.trace), spots=dict(t.spots)) for t in conv.turns]
            rows.append(dict(n=n, sheets=conv.sheets, loads=conv.loads, turns=turns, rows=hashlib.md5(packed[:4].tobytes()).hexdigest(),
                             deep=T.deepest(conv), thoughts=int((packed[4:] != -1).sum())))
        out[stream] = rows
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(streams=out, STEPS=T.STEPS, SLOTS=T.SLOTS, NOWHERE=T.NOWHERE, QUIET=T.QUIET, COLORS=T.COLORS), open(OUT / f"{name}.pkl", "wb"))


def rest(rows):
    """One hash over everything of a stream that is not a thought or a place."""
    keep = [(c["n"], sorted(c["sheets"].items()), sorted(c["loads"].items()), c["rows"],
             [[t[k] if k not in ("before", "after") else sorted(t[k].items()) for k in ("task", "prompt", "plain", "answer", "toks", "mask", "before", "after", "loads", "start")]
              for t in c["turns"]]) for c in rows]
    return hashlib.md5(repr(keep).encode()).hexdigest()


def kind(t):
    """Which yes / no question of `passage` a turn asks, by its first wording: None for the others."""
    q = t["plain"][t["plain"].rfind(". ") + 2:]
    for name, form in (("is_where", rf"is the (\w+) ({PLACE})\?"), ("is_color", r"is the (\w+) (\w+)\?"), ("does_have", r"does (\w+) have the (\w+)\?"), ("does_like", r"does (\w+) like (\w+)\?")):
        if t["task"] == "passage" and (m := re.fullmatch(form, q)):
            return name, m.groups()
    return None


def truth(t):
    """A yes / no turn taken apart with nothing of the generator: -> (the steps, where in the passage the first and the
    value's pass point: (start, end) characters, the value as the passage writes it, what the question names)."""
    (name, (a, b)), body = kind(t), t["plain"][:t["plain"].rfind(". ") + 2]
    one = lambda form: [m for m in re.finditer(form, body)]
    if name == "is_color":
        (m,) = one(rf"\w+ has an? (\w+) ({a})\. ") + one(rf"The ({a}) is (\w+)\. ")
        thing, value = (2, 1) if " has " in m.group() else (1, 2)
        return [a, m.group(value), m.group(value)], m.span(thing), m.span(value), m.group(value), b
    if name == "is_where":
        (m,) = one(rf"The ({a}) is ({PLACE})\. ")
        return [a, " ".join(m.group(2).split()[:2]), " ".join(m.group(2).split()[:2])], m.span(1), m.span(2), m.group(2), b
    if name == "does_like":
        (m,) = one(rf"(?<![A-Za-z])({a}) likes (\w+)\. ")
        return [a.lower(), m.group(2), m.group(2)], m.span(1), m.span(2), m.group(2), b
    gave, (had,) = one(rf"(\w+) gave the ({b}) to (\w+)\. "), one(rf"(\w+) has an? \w+ ({b})\. ")
    if gave:  # the last sentence about it counts
        (m,) = gave
        assert m.group(1) == had.group(1) and m.start() > had.start()
        return [b, m.group(1).lower(), m.group(3).lower(), m.group(3).lower()], m.span(2), m.span(3), m.group(3), a
    return [b, had.group(1).lower(), had.group(1).lower()], had.span(2), had.span(1), had.group(1), a


def main():
    env = dict(os.environ, PYTHONPATH=".", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    for name in ("t1", "g1"):
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "dump", name], cwd=HERE / f"code-{name}", env=env, check=True)
    old, new = (pickle.load(open(OUT / f"{name}.pkl", "rb")) for name in ("t1", "g1"))
    from slm.tok import CAP, VOCAB, Vocab
    tok = Vocab(open(HERE / "code-g1/slm/words.txt").read().split())
    STEPS, SLOTS, NOWHERE, QUIET = (new[k] for k in ("STEPS", "SLOTS", "NOWHERE", "QUIET"))
    said = lambda chain: [tok.dec(list(item)).strip() for item in chain]

    print("1. code-t1, the yes / no turns of `passage` (all streams of words)")
    turns = [t for stream, rows in old["streams"].items() if stream != "bytes" for c in rows for t in c["turns"] if kind(t)]
    shape = Counter((kind(t)[0], len(t["trace"].get(0, ())), "points" if t["spots"] else "no pass points") for t in turns)
    for key, n in sorted(shape.items()):
        print(f"   {key[0]:10s} {key[1]} thoughts, {key[2]}: {n}")
    assert turns and not any(t["spots"] for t in turns)
    for name in ("is_color", "does_have", "is_where", "does_like"):
        t = next(t for t in turns if kind(t)[0] == name)
        print(f"   e.g. {t['plain'][t['plain'].rfind('. ') + 2:]!r} -> {t['answer']!r}: thoughts {said(t['trace'][0])}")

    print("2. only the chains changed")
    def files(d):
        return {str(p.relative_to(d)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    a, b = files(HERE / "code-t1"), files(HERE / "code-g1")
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    print(f"   files of code-g1 that are not code-t1's: {differ}; slm/tasks.py md5 {b['slm/tasks.py']} (code-t1: {a['slm/tasks.py']})")
    assert set(differ) <= {"slm/tasks.py", "test_core.py"}
    changed, total, kept = {}, Counter(), Counter()
    for stream in old["streams"]:
        o, n = old["streams"][stream], new["streams"][stream]
        h = rest(o), rest(n)
        pairs = [(x, y) for c, d in zip(o, n) for x, y in zip(c["turns"], d["turns"])]
        diff = [(x, y) for x, y in pairs if (x["trace"], x["spots"]) != (y["trace"], y["spots"])]
        yn = [y for _, y in pairs if kind(y)]
        changed[stream], total[stream] = diff, len(pairs)
        kept[stream] = len(yn) - len(diff)
        print(f"   {stream:5s} {len(o):3d} conversations, {len(pairs):5d} turns, {sum(len(t['toks']) for c in n for t in c['turns']):7d} tokens: "
              f"hash of the rest {h[0]} / {h[1]} {'same' if h[0] == h[1] else 'DIFFERENT'}; "
              f"chains changed in {len(diff)} turns {dict(Counter(y['task'] for _, y in diff))}, yes / no turns of passage {len(yn)}, of them unchanged {kept[stream]}")
        assert h[0] == h[1] and len(o) == len(n) and all(kind(y) for _, y in diff)
        assert stream != "bytes" or not diff
        assert all(c["deep"] <= STEPS for c in n) or stream == "train"  # (train: REACH is STEPS here too; nothing is longer)
    assert all(c["deep"] <= STEPS for rows in new["streams"].values() for c in rows)

    print("3. the new chains (code-g1), read back from the turn's tokens and from the passage taken apart again")
    seen, lens, twice, spans = Counter(), Counter(), 0, Counter()
    examples = {}
    for stream, rows in new["streams"].items():
        for c in rows:
            at = 1  # <bos>
            for t in c["turns"]:
                first, at = at + t["start"], at + len(t["toks"])
                if not kind(t) or stream == "bytes":
                    continue
                (name, _), toks, prompt = kind(t), t["toks"], t["prompt"]
                body = t["plain"][:t["plain"].rfind(". ") + 2]
                assert prompt.startswith(body) and set(t["trace"]) == {0}
                if not t["spots"]:  # a turn left as it was: counted above
                    continue
                chain, spots = t["trace"][0], t["spots"][0]
                steps, key_at, value_at, value, named = truth(t)
                assert said(chain) == steps and len(chain) == len(spots) <= STEPS, (prompt, said(chain), steps)
                assert all(1 <= len(item) <= SLOTS and all(VOCAB <= x < VOCAB + len(tok) and x != CAP for x in item) for item in chain)  # words, one token each
                shown = []
                for r, (i, j) in enumerate(spots):
                    if (i, j) in (QUIET, NOWHERE):
                        shown.append(None)
                        continue
                    assert 0 < i <= j < t["start"] and tuple(toks[i:i + SLOTS][:j - i + 1]) == chain[r]  # a pass says the first tokens of what it points at
                    assert ((first - 1) // CHUNK - 1) * CHUNK <= first - t["start"] + i  # in the window of the answer's first token
                    lo, hi = len(tok.dec(toks[1:i], specials=False)), len(tok.dec(toks[1:j + 1], specials=False))
                    assert prompt.startswith(tok.dec(toks[1:j + 1], specials=False))
                    lo += prompt[lo] == " "
                    shown.append((lo, hi))
                    spans[j - i + 1] += 1
                gave = len(steps) - 3
                assert spots[1:1 + gave] == (QUIET,) * gave and shown[0] == key_at and shown[-2] == value_at, (prompt, shown, key_at, value_at)
                yes = t["answer"] == "yes"
                assert yes == (named == value) and t["answer"] in (("yes", "it does not say") if name == "does_like" else ("yes", "no"))
                assert (spots[-1] == NOWHERE) == (not yes)
                if yes:  # in the question, and nowhere else: the value's one mention there, where it has one
                    lo, hi = shown[-1]
                    q = prompt[len(body):]
                    here = [m.start() for m in re.finditer(rf"(?<![A-Za-z]){re.escape(value)}(?![A-Za-z])", q)]
                    assert lo >= len(body) and prompt[lo:hi] == value and lo - len(body) in here, (prompt, lo, hi)
                    twice += len(here) > 1
                seen[name, t["answer"]] += 1
                lens[name, len(chain)] += 1
                what = ("a place of several tokens" if name == "is_where" and yes else "it does not say" if t["answer"] == "it does not say" else
                        "reworded, of a thing that changed hands" if name == "does_have" and gave and prompt != t["plain"] and yes else t["answer"])
                if stream in ("test", "eval"):
                    examples.setdefault(what, (t, shown, len(body)))
    print(f"   turns checked by kind and answer: {dict(sorted(seen.items()))}")
    print(f"   passes of a chain, by kind: {dict(sorted(lens.items()))} (STEPS = {STEPS}); tokens of a place pointed at: {dict(sorted(spans.items()))}")
    print(f"   questions that hold the value's word twice: {twice}")
    assert sum(seen.values()) == sum(len(v) for k, v in changed.items()) and min(seen.values()) > 20

    import slm.tasks as T
    assert Path(T.__file__).resolve().parents[1] == (HERE / "code-g1").resolve(), T.__file__
    n, w = 0, type("W", (), {})()
    for name, about in (("is", ("orange", "orange")), ("is", ("cat", "under the bed")), ("have", ("Well", "ball")), ("have", ("Tom", "tom")), ("like", ("Now", "now")), ("like", ("Tom", "eggs"))):
        for form in T.WORDED[name]:
            for lead in ("",) + T.LEADS + T.ASKS:
                for bare in (False, True):
                    for big in (False, True):  # styled as `ask` styles a question, and more: the place is told by the wording, not by the word
                        q = lead + form.format(*about)
                        q = q[:-1] if bare and q.endswith("?") and q[-2].isalnum() else q
                        w.q = name, about, T.cap(q) if big else q
                        for k in (0, 1):
                            at = T.mention(w, k)
                            assert at == len(lead) + form.format(*("\0" if i == k else x for i, x in enumerate(about))).index("\0"), (w.q, k, at)
                            assert w.q[2][at:at + len(about[k])].lower() == about[k].lower()
                            n += 1
    w.q = None, ("is it so?",), "is it so?"
    assert T.mention(w, 0) is None
    print(f"   `mention`: {n} questions of the three kinds in every wording and style, the thing's word twice in a third of them: the place is the wording's")

    print("4. shares")
    for stream in ("train", "test", "eval", "short", "long", "held"):
        rows = new["streams"][stream]
        tasks = Counter(t["task"] for c in rows for t in c["turns"])
        n = len(changed[stream])
        print(f"   {stream:5s} changed {n} = {n / tasks['passage']:.1%} of the {tasks['passage']} passage turns, {n / total[stream]:.2%} of the {total[stream]} turns; "
              f"yes / no turns left as they were: {kept[stream]}")
    print("   examples (streams `test`, `eval`): the turn, then a line a pass: what it says -> what it points at, [in brackets] in its sentence")
    for what in ("yes", "no", "it does not say", "a place of several tokens", "reworded, of a thing that changed hands"):
        t, shown, cut = examples[what]
        print(f"   ({what}) <user>{t['prompt']}<asst>{t['answer']}<eot>")
        for r, (step, place) in enumerate(zip(said(t["trace"][0]), shown)):
            if place is None:
                print(f"       pass {r}: `{step}` -> {'nothing (NOWHERE)' if t['spots'][0][r] == NOWHERE else 'does not point (QUIET)'}")
                continue
            lo, hi = place
            a = cut if lo >= cut else t["prompt"].rfind(". ", 0, lo) + 2 if ". " in t["prompt"][:lo] else 0
            b = t["prompt"].find(". ", lo) + 1 if lo < cut else len(t["prompt"])
            print(f"       pass {r}: `{step}` -> {'the passage' if lo < cut else 'the question'}: \"{t['prompt'][a:lo]}[{t['prompt'][lo:hi]}]{t['prompt'][hi:b]}\"")
    print("ok")


if __name__ == "__main__":
    dump(sys.argv[2]) if sys.argv[1:2] == ["dump"] else main()
