"""Checks of runs/diag/code-gn6 (19 November), on the CPU, no model. code-gn6 is code-t1 with THREE changes to the chains of
thought, items 6, 7 and 9 of docs/reviews/2026-11-19-data-gemini-neon.md, each in functions of its own:

  6  `t_fileq`: "is WORD in FILE?" thinks as `t_cond` does: a pass says the word and points at it in the question, the
     next says it again and points at it where it stands in the file that was read, or at nothing. code-t1: no thoughts.
  7  `t_deref`: the token after the first digit of the number has the chain of variables whatever it is, a second digit
     or the <eot> of a number of one digit. code-t1: the tokens of the number alone.
  9  `chosen`, which `t_if` and `t_var_if` call: where a word is asked for, a pass after the yes / no says it again and
     points at the word to say, and the answer is the word read back. code-t1: the chain ends in the yes / no.
  (`mention`, by which 6 and 9 find a word in a worded question, is code-g1's, letter for letter.)

    cd runs/diag/code-gn6 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. python -B ../gn6_checks.py

It makes the same streams of conversations with each copy (a process each, `dump`, kept in build/gn6 until the copy or
this file changes), and compares:
1. code-t1 as the review reads it: what the turns of the three kinds think there.
2. Only the chains changed: every file of the copy but slm/tasks.py is code-t1's; for each stream one hash over all that
   is not a thought or a place (sheets, loads, and of every turn its task, prompt, first wording, answer, tokens, mask,
   files before and after, loads, start; the packed rows of tokens, mask, task and turn) is the same; the turns whose
   thoughts or places differ are of the three kinds; no chain is lost and none is longer than STEPS.
3. The new chains, read back from the tokens of the turn and from the question taken apart again here (by its wordings,
   with a regular expression: not by `mention`): what each pass says and where it points, in characters of the question
   or of the file; that a thought is the first tokens of what its pass points at (6), or the yes / no once more (9);
   the window; the lengths before and after.
4. The share of the turns that changed, and examples.
5. Each change by itself: slm/tasks.py put together from code-t1's text and code-gn6's text of the functions ONE item
   touches (`ITEMS`) is a copy of its own (build/gn6/only-N); with all three it is code-gn6's file to the letter and
   with none code-t1's; a copy with one change makes the turns of that item as code-gn6 does and all others as code-t1.

The streams: `train` as `slm.data.Batches` draws it (one generator, a length a batch, the training weights, narrow and
near), `test` and `eval` as `evaluate.py` and `train.py` score (`slm.data.fixed_convs`), the three splits of words,
bytes: 400 conversations each and 600 of `train`. And `kinds`: 5,000 conversations of the tasks concerned alone (and
`write`, for files), for 2,000 turns and more of each kind. (A copy with one change: `test`, and 600 of `kinds`.)
The two large dumps take a minute each; `... ../gn6_checks.py dump t1` in code-t1 makes that one ahead of the rest.
"""
import hashlib
import inspect
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from itertools import accumulate
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "build" / "gn6"
LENS, BATCH, CHUNK = (512, 1024, 2048, 4096), 24576, 128  # train.py's --lens and --batch-tokens, Config.chunk
ONLY = {"write": 2, "fileq": 6, "deref": 10, "deref_multi": 10, "deref_alike": 1, "if": 3, "var_if": 5}  # the weights of `kinds`
MINE = ("fileq", "deref", "deref_multi", "deref_alike", "if", "var_if")
ITEMS = {"6": ("mention", "t_fileq"), "7": ("t_deref",), "9": ("mention", "chosen", "t_if", "t_var_if")}  # the functions each change touches (`mention`, `chosen`: new)
md5 = lambda path: hashlib.md5(Path(path).read_bytes()).hexdigest()
made_by = lambda: hashlib.md5((inspect.getsource(dump) + repr((LENS, BATCH, CHUNK, ONLY, MINE))).encode()).hexdigest()  # what a dump is made by, besides the copy


def alone(items):
    """slm/tasks.py with some of the three changes: code-gn6's text of the functions those touch, code-t1's of every other."""
    import ast
    a, b = ((HERE / f"code-{name}/slm/tasks.py").read_text().split("\n") for name in ("t1", "gn6"))
    spans = lambda lines: {n.name: (n.lineno - 1, n.end_lineno) for n in ast.parse("\n".join(lines)).body if isinstance(n, ast.FunctionDef)}
    (sa, sb), keep, out = (spans(a), spans(b)), {f for item in items for f in ITEMS[item]}, list(b)
    for name, (lo, hi) in sorted(sb.items(), key=lambda kv: -kv[1][0]):  # from the end, so the lines before keep their numbers
        if name not in keep and (name not in sa or a[slice(*sa[name])] != b[lo:hi]):
            out[lo:hi + 2 * (name not in sa)] = a[slice(*sa[name])] if name in sa else []  # (a new function goes with the two empty lines after it)
    return "\n".join(out)


def dump(name, small=False):
    """The streams of the copy this runs in -> build/gn6/NAME.pkl. small: `test`, and the first 600 of `kinds`."""
    import numpy as np
    import slm
    import slm.tasks as T
    assert Path(slm.__file__).resolve().parents[1] == Path.cwd().resolve(), slm.__file__
    words = T.Vocab(open("slm/words.txt").read().split())

    def train(r=random.Random("gn6-train-0")):
        while True:
            n = r.choice(LENS)
            r.random()  # (a batch of stories, with `--p-story`)
            yield from ((n, T.conversation(r, n, CHUNK, words, T.boosted(T.TRAIN), narrow=T.NARROW, near=T.NEAR)) for _ in range(BATCH // n))

    def fixed(seed, n, max_len, tok=words, split="train", cum=T.CUM):
        for i in range(n):
            T.SPLIT = split
            conv = T.conversation(random.Random(f"{seed}-{i}"), max_len, CHUNK, tok, cum)
            T.SPLIT = "train"
            yield max_len, conv

    made = train()
    streams = {"train": (next(made) for _ in range(600)), "test": fixed("test", 400, 1024), "eval": fixed("eval", 400, 4096)}
    for split in ("short", "long", "held"):
        streams[split] = fixed("test", 400, 1024, split=split)
    streams["bytes"] = fixed("test", 400, 1024, T.BYTES)
    streams["kinds"] = fixed("kinds", 600 if small else 5000, 1024, cum=list(accumulate(ONLY.get(t[0], 0) for t in T.TASKS)))
    out = {}
    for stream, convs in streams.items():
        if small and stream not in ("test", "kinds"):
            continue
        rests, rows = [], []  # a hash a conversation over everything that is not a thought or a place
        for n, conv in convs:
            packed, turns, rest = T.pack(conv, n), [], hashlib.md5()
            rest.update(repr((n, sorted(conv.sheets.items()), sorted(conv.loads.items()), hashlib.md5(packed[:4].tobytes()).hexdigest())).encode())
            for t in conv.turns:
                task = T.task_name(t.tid)
                rest.update(repr((task, t.prompt, t.plain, t.answer, t.toks, t.mask, sorted(t.fs_before.items()), sorted(t.fs_after.items()), t.loads, t.start)).encode())
                turn = dict(task=task, n=len(t.toks), start=t.start, trace=dict(t.trace), spots=dict(t.spots))
                if task in MINE:
                    turn.update(prompt=t.prompt, plain=t.plain, answer=t.answer, toks=np.asarray(t.toks, np.int32).tobytes(), files=t.fs_before if task == "fileq" else None)
                turns.append(turn)
            rows.append(dict(n=n, turns=turns, deep=T.deepest(conv), thoughts=int((packed[4:] != -1).sum())))
            rests.append(rest.hexdigest())
        out[stream] = dict(rest=hashlib.md5("".join(rests).encode()).hexdigest(), rests=rests, rows=rows)  # ... and one over the stream
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(streams=out, STEPS=T.STEPS, REACH=T.REACH, SLOTS=T.SLOTS, ROOM=T.ROOM, NOWHERE=T.NOWHERE, QUIET=T.QUIET, made_from=(md5("slm/tasks.py"), made_by())),
                open(OUT / f"{name}.pkl", "wb"))


def worded(T, kind, about, q):
    """Where the things a question is about stand in it as it was worded and styled, told by the wordings alone:
    -> {k: (start, end)}, characters of q. The one wording that gives the whole question back (after the words
    that may stand before it, with or without its question mark, whatever its capitals)."""
    lead, found = "(?:" + "|".join(map(re.escape, T.LEADS + T.ASKS)) + ")?", []
    for form in T.WORDED[kind]:
        parts = re.split(r"\{(\d)\}", form)  # fixed text, a thing's number, fixed text, ...
        pat = "".join(re.escape(x) if i % 2 == 0 else f"(?P<g{x}>{re.escape(str(about[int(x)]))})" for i, x in enumerate(parts))
        if m := re.fullmatch(lead + (pat[:-2] + r"\??" if pat.endswith(r"\?") else pat), q, re.I):
            found.append({int(k[1:]): span for k, span in ((k, m.span(k)) for k in m.groupdict())})
    assert found and all(f == found[0] for f in found), (kind, about, q)
    return found[0]


def dumped(name, copy, small=False):
    """The dump of a copy, made again if the copy's slm/tasks.py or `dump` is not what it was made from."""
    made = (md5(copy / "slm/tasks.py"), made_by())
    if not (OUT / f"{name}.pkl").exists() or pickle.load(open(OUT / f"{name}.pkl", "rb"))["made_from"] != made:
        env = dict(os.environ, PYTHONPATH=".", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "dump", name] + ["small"] * small, cwd=copy, env=env, check=True)
    return pickle.load(open(OUT / f"{name}.pkl", "rb"))


def main():
    old, new = (dumped(name, HERE / f"code-{name}") for name in ("t1", "gn6"))
    import numpy as np
    import slm.tasks as T
    from slm.tok import ASST, END, EOT, ERR, READ, RES, USER, VOCAB
    assert Path(T.__file__).resolve().parents[1] == (HERE / "code-gn6").resolve(), T.__file__
    words = T.Vocab(open(HERE / "code-gn6/slm/words.txt").read().split())
    STEPS, SLOTS, ROOM, NOWHERE, QUIET = (new[k] for k in ("STEPS", "SLOTS", "ROOM", "NOWHERE", "QUIET"))
    assert all(old[k] == new[k] for k in ("STEPS", "REACH", "SLOTS", "ROOM", "NOWHERE", "QUIET")) and new["REACH"] == STEPS
    tok_of = lambda stream: T.BYTES if stream == "bytes" else words
    ids = lambda t: np.frombuffer(t["toks"], np.int32).tolist()
    yes_no = lambda flag: "yes" if flag else "no"

    def kind(t):
        """Which of the turns concerned a turn is, by its first wording: -> (kind, what it is about), or None."""
        q = t["plain"].rsplit(". ", 1)[-1] if t["task"] in MINE else ""
        if t["task"] == "fileq" and (m := re.fullmatch(r"does (\S+) contain (\S+)\?", q)):
            return "contains", m.groups()
        if t["task"] in ("if", "var_if") and (m := re.fullmatch(r"if (\S+ [<>] \S+) say (\S+) else say (\S+)", q)):
            return t["task"], m.groups()
        if t["task"] in ("deref", "deref_multi", "deref_alike"):
            return t["task"], (q.rstrip("?"),)
        return None

    def pairs(stream):
        """The turns of a stream in both copies, with where each stands: -> (old turn, new turn, the position of the turn's first token)."""
        for c, d in zip(old["streams"][stream]["rows"], new["streams"][stream]["rows"], strict=True):
            at = 1  # <bos>
            for x, y in zip(c["turns"], d["turns"], strict=True):
                yield x, y, at
                at += y["n"]

    def show(tok, t, toks):
        """A turn and its chains, a line a token that has one: what each pass says -> the tokens it points at."""
        out = [f"<user>{t['prompt']}<asst>{tok.dec(toks[len(tok.enc(t['prompt'])) + 2:])}"]
        for at in sorted(t["trace"]):
            passes = []
            for r, item in enumerate(t["trace"][at]):
                i, j = t["spots"][at][r] if at in t["spots"] else (None, None)
                where = "" if i is None else " (does not point)" if (i, j) == QUIET else " -> nothing" if (i, j) == NOWHERE else f" -> [{'|'.join(tok.dec([x]) for x in toks[i:j + 1])}]@{i}" + f"..{j}" * (j > i)
                passes.append(f"`{tok.dec(list(item)).strip()}`{where}")
            out.append(f"       before {tok.dec([toks[t['start'] + at]])!r} (token {at} of the answer): " + ";  ".join(passes))
        return "\n".join(out)

    print("1. code-t1 as the review reads it (all streams)")
    seen = Counter()
    for stream in old["streams"]:
        tok = tok_of(stream)
        for x, _, _ in pairs(stream):
            if not (k := kind(x)):
                continue
            if k[0] == "contains":
                seen["6", "no file" if x["answer"].startswith("no file") else "the file was read", f"{len(x['trace'])} chains"] += 1
            elif k[0].startswith("deref"):
                digits = len(tok.enc(x["answer"]))
                has = "no chain (the asked variable holds the number, or no place)" if not x["trace"] else f"chains before tokens {sorted(x['trace'])}"
                seen["7", k[0] if k[0] == "deref_alike" else "deref / deref_multi", f"{digits} digit{'s' * (digits > 1)}", has] += 1
            else:
                chain, spots = x["trace"][0], x["spots"].get(0)
                last = tok.dec(list(chain[-1])).strip()  # (in bytes "yes" is three tokens: `ye` where the chain points, `ye` and `s` where it does not)
                seen["9", k[0], f"the last pass says {'yes / no' if last in ('yes', 'no') + ('ye', 's') * (stream == 'bytes') else 'something else'}",
                     "and does not point (QUIET)" if spots and spots[-1] == QUIET else "in a chain that does not point" if not spots else "and POINTS"] += 1
    for key, n in sorted(seen.items()):
        print(f"   item {key[0]}  {', '.join(key[1:])}: {n}")
    assert not any(k[0] == "6" and k[2] != "0 chains" for k in seen) and not any(k[0] == "9" and (k[2].endswith("else") or k[3] == "and POINTS") for k in seen)
    assert not any(k[0] == "7" and k[3] not in ("no chain (the asked variable holds the number, or no place)", f"chains before tokens {list(range(int(k[2][0])))}") for k in seen)

    print("2. only the chains changed")
    def files(d):
        return {str(p.relative_to(d)): md5(p) for p in sorted(d.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    a, b = files(HERE / "code-t1"), files(HERE / "code-gn6")
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    print(f"   files of code-gn6 that are not code-t1's: {differ}; slm/tasks.py md5 {b['slm/tasks.py']} (code-t1: {a['slm/tasks.py']})")
    assert differ == ["slm/tasks.py"]
    changed, total, tasks, ends = {}, Counter(), {}, {"code-t1": Counter(), "code-gn6": Counter()}
    for stream in old["streams"]:
        o, n = old["streams"][stream], new["streams"][stream]
        every = list(pairs(stream))
        diff = [(x, y, at) for x, y, at in every if (x["trace"], x["spots"]) != (y["trace"], y["spots"])]
        changed[stream], total[stream], tasks[stream] = diff, len(every), Counter(y["task"] for _, y, _ in every)
        by = Counter(kind(y)[0] for _, y, _ in diff)
        print(f"   {stream:5s} {len(n['rows']):4d} conversations, {len(every):6d} turns, {sum(y['n'] for _, y, _ in every):7d} tokens: hash of the rest {o['rest']} / {n['rest']} "
              f"{'same' if o['rest'] == n['rest'] else 'DIFFERENT'}; chains changed in {len(diff)} turns {dict(sorted(by.items()))}")
        assert o["rest"] == n["rest"] and all(kind(y) for _, y, _ in diff) and by["deref_alike"] == 0
        assert all(set(x["trace"]) <= set(y["trace"]) and set(x["spots"]) <= set(y["spots"]) for x, y, _ in every)  # no token lost its chain
        assert all(c["deep"] <= STEPS and d["deep"] <= STEPS for c, d in zip(o["rows"], n["rows"]))  # and none is longer than the first stage has passes for
        for which, turns in (("code-t1", (x for x, _, _ in every)), ("code-gn6", (y for _, y, _ in every))):
            ends[which].update(t["task"] for t in turns if t["n"] - 1 - t["start"] in t["trace"])  # the turn's last token is its <eot>
    print(f"   turns with a chain before the <eot> that ends the answer, any task, all streams: code-t1 {dict(ends['code-t1'])}, code-gn6 {dict(ends['code-gn6'])}")
    assert not ends["code-t1"] and set(ends["code-gn6"]) == {"deref", "deref_multi"}

    print("3. the new chains (code-gn6), read back from the turn's tokens and from the question taken apart again")
    seen, lens, examples, said_as = Counter(), {}, {}, Counter()
    for stream in new["streams"]:
        tok = tok_of(stream)
        said = lambda chain: [tok.dec(list(item)).strip() for item in chain]
        for x, y, at in pairs(stream):
            if not (k := kind(y)):
                continue
            (name, about), toks, prompt, start = k, ids(y), y["prompt"], y["start"]
            head = len(tok.enc(prompt)) + 2  # <user>, the prompt, <asst>
            assert toks[0] == USER and toks[head - 1] == ASST and toks[-1] == EOT and tok.dec(toks[start:-1]) == y["answer"]
            was = (x["trace"], x["spots"]) != (y["trace"], y["spots"])
            for chains in (x, y):
                for chain in chains["trace"].values():
                    lens.setdefault((name, "code-t1" if chains is x else "code-gn6"), Counter())[len(chain)] += 1

            def chars(i, j, first, text):
                """Tokens i..j of the turn as characters of `text`, which starts at token `first`."""
                lo, upto = len(tok.dec(toks[first:i], specials=False)), tok.dec(toks[first:j + 1], specials=False)
                assert text.startswith(upto), (text, upto)
                return lo + (text[lo] == " "), len(upto)

            def reach(spots, k=0, room=CHUNK):  # every place is in the turn, before the answer and in the window of the token that thinks; after a call, within ROOM
                for i, j in spots:
                    assert (i, j) in (QUIET, NOWHERE) or (0 < i <= j < start and start + k - i <= room and ((at + start + k - 1) // CHUNK - 1) * CHUNK <= at + i), (prompt, i, j)

            if name == "contains":
                f, wd = about
                if y["answer"].startswith("no file"):
                    assert not y["trace"] and toks[head] == READ and ERR in toks[head:start] and f not in y["files"]
                    seen["6", "no file: no thoughts, as before"] += 1
                    continue
                res = toks.index(RES, head)
                end = toks.index(END, res)
                text = tok.dec(toks[res + 1:end], specials=False)
                found = wd in text.split()
                assert end + 1 == start and text == y["files"][f] and y["answer"] == yes_no(found)
                if not y["trace"]:
                    seen["6", "the file was read: NO thoughts (a place that is not the word's own tokens, or out of ROOM)"] += 1
                    continue
                (chain,), (spots,) = y["trace"].values(), y["spots"].values()
                mine = tuple(tok.enc(wd)[:SLOTS])
                assert set(y["trace"]) == set(y["spots"]) == {0} and chain == (mine, mine) and len(spots) == 2 and was
                (i, j), there = spots
                assert 0 < i <= j < head - 1 and toks[i:j + 1] == tok.enc(wd) and chars(i, j, 1, prompt) == worded(T, "contains", about, prompt)[1]
                assert (there == NOWHERE) == (not found) == (y["answer"] == "no")
                if found:
                    i, j = there
                    lo, hi = chars(i, j, res + 1, text)
                    first = min(m.start() for m in re.finditer(r"\S+", text) if m.group() == wd)  # its first mention as a whole word
                    # ... or its second, where the word stands twice in a row ("owl rock rock"): `place` looks at the token after the space
                    # before it looks at the token that holds the space, and there the word is again (so in `t_cond`)
                    twice = text[first:].startswith(f"{wd} {wd}") and re.fullmatch(r"\S+", text[first:].split(" ", 2)[1]) and lo == first + len(wd) + 1
                    assert res < i <= j < end and toks[i:j + 1] == tok.enc(wd) and hi == lo + len(wd) and (lo == first or twice), (stream, prompt, text, wd, (lo, hi), first)
                    seen["6", "(of the answers yes: the place is the word's second mention, the word standing twice in a row)"] += bool(lo != first)
                reach(spots, room=ROOM)
                said_as["6", "a word token" if len(tok.enc(wd)) == 1 and mine[0] >= VOCAB else "a number, a digit a token" if wd.isdigit() else "a string spelled in bytes"] += 1
                seen["6", f"checked, answer {y['answer']}"] += 1
                examples.setdefault(("6", y["answer"]), (stream, y, toks))
            elif name.startswith("deref"):
                *stmts, asked = y["plain"].rstrip("?").split(". ")
                ref, var, path = dict(st.split("=") for st in stmts), about[0], []
                assert asked == var and prompt.startswith(". ".join(stmts) + ". ")
                while not ref[var].isdigit():
                    var = ref[var]
                    path.append(var)
                digits = tok.enc(y["answer"])
                assert ref[var] == y["answer"] and len(digits) in (1, 2) and toks[start:start + len(digits)] == digits and toks[start + len(digits)] == EOT
                assert set(y["spots"]) in (set(), set(y["trace"])) and x["trace"] == {k: y["trace"][0] for k in range(len(digits))} and x["spots"].get(0) == y["spots"].get(0) if y["trace"] else not x["trace"]
                if not y["trace"]:
                    assert not was
                    seen["7", "no chain, as before: " + ("the asked variable holds the number" if not path else "a path, and no place for a step")] += 1
                    continue
                assert set(y["trace"]) == {0, 1} and y["trace"][0] == y["trace"][1] and y["spots"].get(0) == y["spots"].get(1) and was == (len(digits) == 1)
                chain, spots, cur = list(y["trace"][0]), list(y["spots"].get(0, ())), about[0]
                for step in path:  # the chain is the path: a pass a variable with its place in the statement that leads to it, or its tokens SLOTS at a time
                    mine = tok.enc(step)
                    if y["spots"]:
                        i, j = spots.pop(0)
                        assert chain.pop(0) == tuple(mine[:SLOTS]) and toks[i:j + 1] == mine and tok.dec(toks[1:j + 1]).endswith(f"{cur}={step}")
                    while mine and not y["spots"]:
                        assert chain.pop(0) == tuple(mine[:SLOTS])
                        mine = mine[SLOTS:]
                    cur = step
                assert not chain and not spots
                reach(y["spots"].get(0, ())), reach(y["spots"].get(1, ()), 1)
                # what the pass after the chain reads at the second token: the variable's statement, and what follows the first digit in it
                stmt = f"{var}={y['answer']}."
                where = 0 if prompt.startswith(stmt) else prompt.index(". " + stmt) + 2
                n = len(tok.enc(prompt[:where + len(var) + 1]))
                body = tok.enc(prompt)
                assert body[n:n + len(digits)] == digits and body[n + len(digits)] == ord(".") and all(d < 256 for d in digits)
                seen["7", f"{name}: {len(digits)} digit{'s' * (len(digits) > 1)}, the chain before tokens 0 and 1 (token 1: {'<eot>, NEW' if len(digits) == 1 else 'the second digit, as before'})"] += 1
                if len(digits) == 1:
                    examples.setdefault(("7", name), (stream, y, toks))
            else:
                cond, word_yes, word_no = about
                body = prompt[:len(y["plain"]) - len(f"if {cond} say {word_yes} else say {word_no}")]
                assert y["plain"].startswith(body) and (not body or body.endswith(". ")) and (name == "var_if") == bool(body) and word_yes != word_no
                a, op, b = cond.split()
                if name == "var_if":
                    ref = dict(st.split("=") for st in body[:-2].split(". "))
                    def value(v):
                        while not v.isdigit():
                            v = ref[v]
                        return int(v)
                else:
                    value = int
                holds = value(a) < value(b) if op == "<" else value(a) > value(b)
                word = word_yes if holds else word_no
                assert y["answer"] == word and set(x["trace"]) == set(y["trace"]) == {0}
                (chain,), (before,) = y["trace"].values(), x["trace"].values()
                spots, places = y["spots"].get(0), x["spots"].get(0)
                if not was:
                    why = ("the chain does not point (numbers not a token a digit, or too long a chain: the layout of before)" if not places else
                           f"no pass to spare: the chain has {STEPS} already" if len(before) == STEPS else "the word is not tokens of its own, or its place cannot be told")
                    seen["9", f"{name}: as before, {why}"] += 1
                    continue
                yn = tuple(tok.enc(yes_no(holds))[:SLOTS])
                assert places and len(before) < STEPS and before[-1] == yn and places[-1] == QUIET
                assert chain == before + (yn,) and spots[:-1] == places and len(chain) == len(spots) <= STEPS
                i, j = spots[-1]
                span = worded(T, "if", about, prompt[len(body):])[1 if holds else 2]
                assert 0 < i <= j < head - 1 and toks[i:j + 1] == tok.enc(word) == toks[start:-1]  # the place holds the very tokens of the answer
                assert chars(i, j, 1, prompt) == (len(body) + span[0], len(body) + span[1]) and prompt[len(body) + span[0]:len(body) + span[1]] == word
                lead = prompt[len(body):len(body) + span[0]].lower()  # what tells the pass which of the two words it is: the words before it in the question
                cue = "say" if lead.endswith("say ") and "else" not in lead else next(c for c in ("else say", "else", "and") if lead.endswith(c + " "))
                assert (cue == "say") == holds
                said_as["9", f"the word stands after `{cue}`"] += 1
                reach(spots)
                said_as["9", "a word token" if len(tok.enc(word)) == 1 and tok.enc(word)[0] >= VOCAB else "a string spelled in bytes"] += 1
                seen["9", f"{name}: checked, the word after {'`say`' if holds else '`else`'}"] += 1
                examples.setdefault(("9", name, yes_no(holds)), (stream, y, toks))
    for key, n in sorted(seen.items()):
        print(f"   item {key[0]}  {key[1]}: {n}")
    print(f"   what a pass of 6 says (the first {SLOTS} tokens of the word it points at), and what the new pass of 9 points at: {dict(sorted(said_as.items()))}")
    print(f"   passes of a chain, code-t1 -> code-gn6 (STEPS = {STEPS}):")
    for name in ("contains", "deref", "deref_multi", "deref_alike", "if", "var_if"):
        o, n = lens.get((name, "code-t1"), Counter()), lens[name, "code-gn6"]
        print(f"      {name:11s} {dict(sorted(o.items()))} -> {dict(sorted(n.items()))}")
        assert max(n) <= STEPS
    by = lambda item: sum(n for key, n in seen.items() if key[0] == item and ("checked" in key[1] or "NEW" in key[1]))
    assert sum(len(v) for v in changed.values()) == by("6") + by("7") + by("9") and by("6") >= 2000
    assert all(sum(n for key, n in seen.items() if key[1].startswith(start)) >= 2000 for start in ("deref: 1 digit", "deref_multi: 1 digit", "if: checked", "var_if: checked"))

    n, w = 0, type("W", (), {})()
    for name, about in (("contains", ("in.txt", "in")), ("contains", ("a.txt", "word")), ("contains", ("x.txt", "the")), ("contains", ("list1.txt", "it")),
                        ("if", ("3 < 15", "when", "tell")), ("if", ("v > 60", "me", "please")), ("if", ("7 < kim", "so", "so"))):
        for form in T.WORDED[name]:
            for lead in ("",) + T.LEADS + T.ASKS:
                for bare in (False, True):
                    for big in (False, True):  # styled as `ask` styles a question, and more: the place is told by the wording, not by the word
                        q = lead + form.format(*about)
                        q = q[:-1] if bare and q.endswith("?") and q[-2].isalnum() else q
                        w.q = name, about, T.cap(q) if big else q
                        for k in range(1, len(about)):
                            assert T.mention(w, k) == len(lead) + form.format(*("\0" if i == k else x for i, x in enumerate(about))).index("\0") == worded(T, name, about, w.q[2])[k][0]
                            n += 1
    print(f"   `mention` and the wordings taken apart here agree on {n} questions of `contains` and `if` in every wording and style, with words the wordings are written with")

    print("4. shares")
    for stream in ("train", "test", "eval", "short", "long", "held", "bytes"):
        by = Counter(kind(y)[0] for _, y, _ in changed[stream])
        item = {"6": by["contains"], "7": by["deref"] + by["deref_multi"], "9": by["if"] + by["var_if"]}
        of = {"6": tasks[stream]["fileq"], "7": tasks[stream]["deref"] + tasks[stream]["deref_multi"], "9": tasks[stream]["if"] + tasks[stream]["var_if"]}
        print(f"   {stream:5s} " + "; ".join(f"item {k}: {item[k]} turns = {item[k] / total[stream]:.2%} of all {total[stream]}, {item[k] / max(of[k], 1):.0%} of its tasks' {of[k]}" for k in item)
              + f"; together {len(changed[stream]) / total[stream]:.2%}")
    print("   examples: the turn, then a line for each token of the answer that has a chain: what each pass says -> the tokens it points at @ their place in the turn")
    for key in (("6", "yes"), ("6", "no"), ("7", "deref"), ("7", "deref_multi"), ("9", "if", "yes"), ("9", "if", "no"), ("9", "var_if", "yes"), ("9", "var_if", "no")):
        stream, t, toks = examples[key]
        print(f"   (item {key[0]}, stream `{stream}`) " + show(tok_of(stream), t, toks))

    print("5. each change by itself (build/gn6/only-N: code-t1 with code-gn6's text of the functions of one item)")
    assert alone(()) == (HERE / "code-t1/slm/tasks.py").read_text() and alone(tuple(ITEMS)) == (HERE / "code-gn6/slm/tasks.py").read_text()
    print(f"   code-gn6's slm/tasks.py with none of {ITEMS} is code-t1's file, with all three itself: the two copies differ in these functions and nowhere else")
    item_of = lambda t: None if not kind(t) else {"contains": "6", "if": "9", "var_if": "9"}.get(kind(t)[0], "7")
    for item in ITEMS:
        copy = OUT / f"only-{item}"
        if not copy.exists():
            shutil.copytree(HERE / "code-t1", copy, ignore=shutil.ignore_patterns("__pycache__"))
        if (copy / "slm/tasks.py").read_text() != alone((item,)):
            (copy / "slm/tasks.py").write_text(alone((item,)))
        one, n = dumped(f"only-{item}", copy, small=True), Counter()
        for stream, mine in one["streams"].items():
            o, g = old["streams"][stream], new["streams"][stream]
            assert mine["rests"] == o["rests"][:len(mine["rests"])] == g["rests"][:len(mine["rests"])]
            for c, d, e in zip(o["rows"], g["rows"], mine["rows"]):
                for x, y, z in zip(c["turns"], d["turns"], e["turns"], strict=True):  # a turn of the item: as code-gn6 has it; any other: as code-t1
                    as_it = y if item_of(y) == item else x
                    assert (z["trace"], z["spots"]) == (as_it["trace"], as_it["spots"])
                    n[stream] += (z["trace"], z["spots"]) != (x["trace"], x["spots"])
        print(f"   item {item} alone, {ITEMS[item]}: slm/tasks.py md5 {md5(copy / 'slm/tasks.py')}; " + ", ".join(
            f"`{stream}` {len(mine['rows'])} conversations, the rest as code-t1, {n[stream]} turns changed" for stream, mine in one["streams"].items())
            + ": its own turns as in code-gn6, every other as in code-t1")
    print("ok")


if __name__ == "__main__":
    dump(sys.argv[2], sys.argv[3:4] == ["small"]) if sys.argv[1:2] == ["dump"] else main()
