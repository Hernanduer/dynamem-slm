"""Checks of runs/diag/code-gn4 (19 November), on the CPU, no model. code-gn4 is code-t1 with ONE change to the data, item 4 of
docs/reviews/2026-11-19-data-gemini-neon.md: expressions of true and false get a chain of thought (`slm.tasks.walked`: in
`bool`, and in the boolean halves of `solve` and `evalto`), and training asks the one word `false`, which the hold-out of
one expression in eight had taken with it (`slm.tasks.shown`). In training an expression whose chain is longer than REACH
is drawn again (`slm.tasks.t_bool`).

    cd runs/diag/code-gn4 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=. python -B ../gn4_checks.py

It makes the same streams of conversations with each copy (a process each, one at a time: `dump`), and compares:
1. The two claims on code-t1: the thoughts of 20 `bool` turns (none); in 20,000 training turns of `bool`, and 20,000
   expressions of `solve` / `evalto`, how often `true` and `false` stand alone, and what `aside` says of them by SPLIT.
2. Only the chains changed: every file of the copy but slm/tasks.py is code-t1's; for each stream one hash over all that
   is not a thought or a place (`rest`) is the same. The training stream is compared twice: with what training alone
   draws switched off in the copy (`World.training` held at False, here, from outside: the mend and the redraw), where
   it must be code-t1's to the token; and as it is, where it is another draw from the first bare `false` on.
3. The new chains, replayed pass by pass from the turn's own tokens (`a_pass`: what a pass says and where it points,
   from what the pass before said and the stretch it pointed at, nothing else), teacher-forced and running free, and
   the value against Python's own evaluation of the expression. Also on the data alone: what a pass says is a
   function of (the thought before, the words of the stretch).
4. 20,000 random expressions of each depth (`bexpr(r, 0..3)`, in six wordings): the same replay, the lengths of the
   chains by number of operators, the share past STEPS.
5. Shares and examples.

The streams: `train` as `slm.data.Batches` draws it (one generator, a length a batch, the training weights, narrow and
near), `test` and `eval` as `evaluate.py` and `train.py` score (`slm.data.fixed_convs`), `reach` = `test` drawn with a
REACH of 24 (the second stage's test), the three splits of words, bytes.
"""
import hashlib
import os
import pickle
import random
import re
import subprocess
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "build" / "gn4"
LENS, BATCH, CHUNK = (512, 1024, 2048, 4096), 24576, 128  # train.py's --lens and --batch-tokens, Config.chunk
N = int(os.environ.get("GN4_N", 400))  # conversations a stream (the training stream: half as many again)
LIT, OPS, FLIP = ("true", "false"), ("and", "or"), {"true": "false", "false": "true"}
ev = lambda s: str(eval(s.replace("true", "True").replace("false", "False"))).lower()  # Python's own value of an expression


def dump(name, mode):
    """The streams of the copy this runs in -> build/gn4/NAME.pkl. mode "untaught": the training stream alone, drawn with
    `World.training` held at False (nothing in the copy reads anything else to tell training from a test)."""
    import slm
    import slm.tasks as T
    assert Path(slm.__file__).resolve().parents[1] == Path.cwd().resolve(), slm.__file__
    words = T.Vocab(open("slm/words.txt").read().split())
    if mode == "untaught":
        T.World.training = property(lambda self: False, lambda self, value: None)

    def train(seed):
        r = random.Random(seed)
        while True:
            n = r.choice(LENS)
            r.random()  # (a batch of stories, with `--p-story`)
            yield from ((n, T.conversation(r, n, CHUNK, words, T.boosted(T.TRAIN), narrow=T.NARROW, near=T.NEAR)) for _ in range(BATCH // n))

    def fixed(seed, n, max_len, tok=words, split="train", reach=None):
        T.SPLIT, T.REACH = split, reach or T.STEPS
        out = [(max_len, T.conversation(random.Random(f"{seed}-{i}"), max_len, CHUNK, tok)) for i in range(n)]
        T.SPLIT, T.REACH = "train", T.STEPS
        return out

    made, streams = train("gn4-train-0"), {}
    streams["train"] = [next(made) for _ in range(N * 3 // 2)]
    T.REACH = 24
    made = train("gn4-train-24")
    streams["train24"] = [next(made) for _ in range(N)]
    T.REACH = T.STEPS
    if mode != "untaught":
        streams["test"], streams["eval"] = fixed("test", N, 1024), fixed("eval", N, 4096)
        streams["reach"] = fixed("test", N, 1024, reach=24)
        for split in ("short", "long", "held"):
            streams[split] = fixed("test", N, 1024, split=split)
        streams["bytes"] = fixed("test", N, 1024, T.BYTES)
    out = {}
    for stream, convs in streams.items():
        rows = []
        for n, conv in convs:
            packed = T.pack(conv, n)
            turns = [dict(task=T.task_name(t.tid), prompt=t.prompt, plain=t.plain, answer=t.answer, toks=list(t.toks), mask=list(t.mask), before=t.fs_before,
                          after=t.fs_after, loads=t.loads, start=t.start, trace=dict(t.trace), spots=dict(t.spots)) for t in conv.turns]
            rows.append(dict(n=n, sheets=conv.sheets, loads=conv.loads, turns=turns, rows=hashlib.md5(packed[:4].tobytes()).hexdigest(), deep=T.deepest(conv)))
        out[stream] = rows
    claims = {}
    if mode != "untaught":  # 20,000 turns of `bool` and 20,000 expressions of `solve` / `evalto`, as training draws them and as the held-out split does
        for split in ("train", "held"):
            T.SPLIT = split
            w, bare, ops, shown, chains = T.World(random.Random(f"gn4-claims-{split}"), 0, words), Counter(), Counter(), [], Counter()
            w.training = split == "train"  # (code-t1 has no such thing: its `t_bool` draws the same for training and for a test)
            for _ in range(20000):
                w.trace, w.spots = {}, {}
                prompt, policy = T.t_bool(w)
                s = w.q[1][0]
                bare[s if s in LIT else "other"] += 1
                ops[len(re.findall(r"\b(?:and|or)\b", s))] += 1
                chains[len(w.trace.get(0, ()))] += 1
                if len(shown) < 20:
                    shown.append((prompt, policy(None), {k: [words.dec(list(x)).strip() for x in v] for k, v in w.trace.items()}, dict(w.spots)))
            r, kinds = random.Random(f"gn4-claims-expr-{split}"), Counter()
            for _ in range(20000):
                s = (T.expr(r, 2, True) if name != "t1" and split == "train" else T.expr(r, 2))[0]
                kinds[s if s in LIT else "a sum" if "+" in s else "other"] += 1
            claims[split] = dict(bare=bare, ops=ops, shown=shown, chains=chains, expr=kinds, aside={s: T.aside(s) for s in LIT})
        T.SPLIT = "train"
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(streams=out, claims=claims, STEPS=T.STEPS, NOWHERE=T.NOWHERE, QUIET=T.QUIET), open(OUT / f"{name}-{mode}.pkl", "wb"))


def rest(rows):
    """One hash over everything of a stream that is not a thought or a place."""
    keep = [(c["n"], sorted(c["sheets"].items()), sorted(c["loads"].items()), c["rows"],
             [[t[k] if k not in ("before", "after") else sorted(t[k].items()) for k in ("task", "prompt", "plain", "answer", "toks", "mask", "before", "after", "loads", "start")]
              for t in c["turns"]]) for c in rows]
    return hashlib.md5(repr(keep).encode()).hexdigest()


def asked(t):
    """The expression of true and false a turn asks, taken from its first wording (and its file): None for other turns."""
    if t["task"] == "bool":
        s = t["plain"][5:]  # "eval {}"
    elif t["task"] == "solve":
        s = t["before"].get(t["plain"][6:], "")  # "solve {}"
    elif t["task"] == "evalto":
        s = re.fullmatch(r"eval (.+) and write it to \S+", t["plain"]).group(1)
    else:
        return None
    return s if re.fullmatch(r"(?:true|false|and|or|not|[() ])+", s) else None


# ---- the replay: a pass, from what a pass may know ------------------------------------------------------------------

def first_stretch(X, lo, hi):
    """Where the first pass points, which has read nothing: from the start of the expression to its first literal. X: the
    turn's tokens as words ("" for a blank); lo, hi: where the expression can stand (the question, or the result)."""
    j = next(i for i in range(lo, hi) if X[i] in LIT)
    i = j
    while i > lo and X[i - 1] in ("not", "(", ""):
        i -= 1
    while X[i] == "":
        i += 1
    return i, j


def stretch_after(X, e, hi):
    """The stretch after token e: past blanks and brackets that close, an operator, then `not`s and brackets that open,
    then a literal. None if that is not what stands there (the end; `... and write it to`)."""
    q = e + 1
    while q < hi and X[q] in (")", ""):
        q += 1
    if q >= hi or X[q] not in OPS:
        return None
    j = q + 1
    while j < hi and X[j] in ("not", "(", ""):
        j += 1
    return (q, j) if j < hi and X[j] in LIT else None


def group_end(X, i):
    """The bracket that closes the one at i."""
    stack = []
    for j in range(i, len(X)):
        if X[j] == "(":
            stack.append(j)
        elif X[j] == ")":
            stack.pop()
            if not stack:
                return j


def a_pass(X, hi, said, span):
    """One pass of the chain, from what the pass before said and the stretch it pointed at (None: nowhere), read off the
    turn's tokens -> (what it says, where it points; None: nowhere, the chain ends), and whether it skipped a group."""
    i, j = span
    at = [t for t in range(i, j + 1) if X[t]]
    words = [X[t] for t in at]
    if words == ["not"]:  # the `not` of the whole expression, at its end: said with the value, then turned round; what follows it is no stretch
        return (FLIP[said[4:]], stretch_after(X, j, hi), False) if said.startswith("not ") else ("not " + said, span, False)
    k = len(words) - 2
    while k >= 0 and words[k] in ("not", "("):
        k -= 1
    mods, op = words[k + 1:-1], words[k] if k >= 0 else None
    assert words[-1] in LIT and (op is None and k == -1 or op in OPS), words
    anchored = op is not None and words[0] == "not"  # the stretch starts at the `not` of a group
    assert not anchored or words[1] == "(", words
    goes_on = anchored and words.count("(") >= 2
    opens = "(" in mods
    lead = next((n for n, x in enumerate(mods) if x != "not"), len(mods)) if opens else 0  # the `not`s before a bracket that opens
    own = len(mods) - max(n for n, x in enumerate(mods) if x == "(") - 1 if opens else len(mods)  # the literal's own `not`s
    assert set(mods[lead:len(mods) - own]) <= {"("} and not (anchored and opens and lead % 2), words

    def onward(e, anchor):
        nxt = stretch_after(X, e, hi)
        return ((anchor if anchor is not None else nxt[0]), nxt[1]) if nxt else (anchor, anchor) if anchor is not None else None
    inside = i if goes_on else at[k + lead] if opens and lead % 2 and not anchored else None  # the `not` a stretch inside the group starts at
    if said.startswith("not "):
        return FLIP[said[4:]], onward(j, inside), False
    if op and said == ("true" if op == "or" else "false"):  # settled
        if anchored and not goes_on:
            return "not " + said, span, False
        return said, onward(group_end(X, at[k + 1 + lead]) if opens else j, i if goes_on else None), opens
    if (own + (anchored and not goes_on)) % 2:
        return "not " + words[-1], span, False
    return words[-1], onward(j, inside), False


def replay(X, lo, hi, chain=None, spots=None, nowhere=(-1, -1)):
    """The whole chain from the tokens: running free (each pass from the replay's own pass before), and, with the data's
    chain, teacher-forced as well (each pass from the DATA's pass before). -> (what is said, where each points, skips)."""
    says, aims, skips = ["true"], [first_stretch(X, lo, hi)], 0
    while aims[-1] is not None:
        say, aim, skipped = a_pass(X, hi, says[-1], aims[-1])
        says, aims, skips = says + [say], aims + [aim], skips + skipped
        assert len(says) < 40
    if chain is not None:
        assert chain[0] == "true" and spots[0] == aims[0], (chain, spots, aims)
        for r in range(1, len(chain)):
            say, aim, _ = a_pass(X, hi, chain[r - 1], spots[r - 1])  # (only the last pass points nowhere)
            assert (say, aim) == (chain[r], None if spots[r] == nowhere else spots[r]), (r, chain, spots, say, aim)
        assert chain == says and [None if s == nowhere else s for s in spots] == aims
    return says, aims, skips


def main():
    env = dict(os.environ, PYTHONPATH=".", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    for name, mode in (("t1", "as-is"), ("gn4", "as-is"), ("gn4", "untaught")):
        if not (OUT / f"{name}-{mode}.pkl").exists() or not os.environ.get("GN4_KEEP"):
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "dump", name, mode], cwd=HERE / f"code-{name}", env=env, check=True)
    old, new, bare = (pickle.load(open(OUT / f"{name}.pkl", "rb")) for name in ("t1-as-is", "gn4-as-is", "gn4-untaught"))
    from slm.tok import ASST, END, RES, USER, Vocab
    tok = Vocab(open(HERE / "code-gn4/slm/words.txt").read().split())
    STEPS, NOWHERE, QUIET = (new[k] for k in ("STEPS", "NOWHERE", "QUIET"))
    word = {}

    def words_of(toks):
        return [word.setdefault(x, tok.dec([x]).strip().lower()) for x in toks]
    said = lambda chain: [tok.dec(list(item)).strip() for item in chain]

    print("1. the two claims, on code-t1")
    c = old["claims"]
    print("   (a) 20 `bool` turns of training: the prompt -> the answer; thoughts; places")
    for prompt, answer, trace, spots in c["train"]["shown"]:
        print(f"       {prompt!r} -> {answer!r}; {trace}; {spots}")
    for stream in ("train", "test"):
        seen = Counter((t["task"], "has a chain" if t["trace"] else "no chain") for conv in old["streams"][stream] for t in conv["turns"] if asked(t))
        print(f"       stream `{stream}`, turns that ask an expression of true and false: {dict(sorted(seen.items()))}")
        assert seen and all(k[1] == "no chain" for k in seen)
    assert all(not trace and not spots for _, _, trace, spots in c["train"]["shown"]) and set(c["train"]["chains"]) == {0}
    print("   (b) the one-word expressions, in 20,000 turns of `bool` and 20,000 expressions of `solve` / `evalto`")
    for s in LIT:
        print(f"       crc32({s!r}) % 8 = {zlib.crc32(s.encode()) % 8}: aside({s!r}) is {c['train']['aside'][s]} with SPLIT = \"train\" and {c['held']['aside'][s]} with \"held\"")
    for split in ("train", "held"):
        print(f"       SPLIT = {split!r}: `bool` {dict(c[split]['bare'])}; by operators {dict(sorted(c[split]['ops'].items()))}; `solve` / `evalto` {dict(c[split]['expr'])}")
    assert c["train"]["bare"]["false"] == 0 and c["train"]["bare"]["true"] > 2000 and c["held"]["bare"]["true"] == 0 and c["held"]["bare"]["false"] > 10000
    for stream in ("train", "test", "eval", "held"):
        n = Counter((t["task"], asked(t)) for conv in old["streams"][stream] for t in conv["turns"] if asked(t) in LIT)
        print(f"       stream `{stream}` of code-t1: {dict(sorted(n.items()))}")
    g = new["claims"]
    print(f"       code-gn4, training: `bool` {dict(g['train']['bare'])}; `solve` / `evalto` {dict(g['train']['expr'])}; held-out split: `bool` {dict(g['held']['bare'])}; `solve` / `evalto` {dict(g['held']['expr'])}")
    assert g["held"]["bare"] == c["held"]["bare"] and g["held"]["expr"] == c["held"]["expr"] and g["train"]["bare"]["false"] > 1500

    print("2. only the chains changed")
    def files(d):
        return {str(p.relative_to(d)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    a, b = files(HERE / "code-t1"), files(HERE / "code-gn4")
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    print(f"   files of code-gn4 that are not code-t1's: {differ}; slm/tasks.py md5 {b['slm/tasks.py']} (code-t1: {a['slm/tasks.py']})")
    assert differ == ["slm/tasks.py"]
    changed, total = {}, Counter()
    pairs_of = lambda o, n: [(x, y) for c, d in zip(o, n) for x, y in zip(c["turns"], d["turns"])]
    for stream, o, n, note in [(s, old["streams"][s], new["streams"][s], "") for s in ("test", "eval", "reach", "short", "long", "held", "bytes")] + [
            (s, old["streams"][s], bare["streams"][s], " (the copy with what training alone draws switched off)") for s in ("train", "train24")]:
        h = rest(o), rest(n)
        pairs = pairs_of(o, n)
        diff = [(x, y) for x, y in pairs if (x["trace"], x["spots"]) != (y["trace"], y["spots"])]
        changed[stream], total[stream] = diff, len(pairs)
        print(f"   {stream:7s} {len(o):3d} conversations, {len(pairs):5d} turns, {sum(len(t['toks']) for c in n for t in c['turns']):7d} tokens: "
              f"hash of the rest {h[0]} / {h[1]} {'same' if h[0] == h[1] else 'DIFFERENT'}; chains changed in {len(diff)} turns {dict(Counter(y['task'] for _, y in diff))}{note}")
        assert h[0] == h[1] and len(o) == len(n) and all(asked(y) for _, y in diff) and not any(x["trace"] or x["spots"] for x, _ in diff)
        assert stream != "bytes" or not diff
        assert all(c["deep"] <= (24 if stream in ("reach", "train24") else STEPS) for c in n)
    for stream in ("train", "train24"):  # the training stream as the copy draws it
        o, n = old["streams"][stream], new["streams"][stream]
        same = next((i for i, (c, d) in enumerate(zip(o, n)) if rest([c]) != rest([d])), len(o))
        first = next(((j, y) for j, (x, y) in enumerate(zip(o[same]["turns"], n[same]["turns"])) if (x["prompt"], x["answer"]) != (y["prompt"], y["answer"])), None) if same < len(o) else None
        lone = Counter((t["task"], asked(t)) for conv in n for t in conv["turns"] if asked(t) in LIT)
        was = Counter((t["task"], asked(t)) for conv in o for t in conv["turns"] if asked(t) in LIT)
        turns, mine = sum(len(c["turns"]) for c in n), [t for conv in n for t in conv["turns"] if asked(t)]
        print(f"   {stream:7s} as the copy draws it: the first {same} of {len(o)} conversations are code-t1's, then the stream is another draw"
              + (f" (conversation {same}, turn {first[0]}: {first[1]['prompt']!r})" if first else "") + f"; {turns} turns ({sum(len(c['turns']) for c in o)} in code-t1)")
        print(f"           one-word expressions: {dict(sorted(lone.items()))} (code-t1: {dict(sorted(was.items()))}); "
              f"boolean turns {len(mine)}, without a chain {sum(not t['trace'] for t in mine)}; longest chain {max(len(v) for t in mine for v in t['trace'].values())}")
        assert all(t["trace"] for t in mine) and all(c["deep"] <= (24 if stream == "train24" else STEPS) for c in n)
        assert sum(v for k, v in lone.items() if k[1] == "false") > N // 40 and not any(k[1] == "false" for k in was)

    print("3. the new chains (code-gn4), replayed from the turn's tokens, and Python's value")
    seen, lens, none, follows, examples, skipped = Counter(), defaultdict(Counter), Counter(), defaultdict(set), {}, Counter()
    for stream, rows in list(new["streams"].items()) + [("train (switched off)", bare["streams"]["train"])]:
        for c in rows:
            at = 1  # <bos>
            for t in c["turns"]:
                first, at = at + t["start"], at + len(t["toks"])
                s = asked(t)
                if not s:
                    continue
                value, toks = ev(s), t["toks"]
                ops = len(re.findall(r"\b(?:and|or)\b", s))
                if stream == "bytes":
                    assert not t["trace"] and not t["spots"]
                    continue
                X = words_of(toks)
                if t["task"] == "solve":  # the expression stands in the result of the one call
                    lo = max(i for i in range(t["start"]) if toks[i] == RES) + 1
                    hi = lo + toks[lo:].index(END)
                else:  # ... or in the question
                    lo, hi = 1, toks.index(ASST)
                assert toks[0] == USER and " ".join(x for x in X[lo:hi] if x).replace("( ", "(").replace(" )", ")").count(s) == 1, (s, X[lo:hi])
                free = replay(X, lo, hi)
                assert free[0][-1] == value, (s, free)
                if not t["trace"]:  # left without a chain: only where the loop has no passes for it
                    assert len(free[0]) > STEPS and stream not in ("train", "train24", "reach"), (stream, s, free)
                    none[stream] += 1
                    continue
                (key, chain), = t["trace"].items()
                spots = t["spots"][key]
                assert all(1 <= len(item) <= 2 for item in chain) and len(chain) == len(spots) <= (24 if stream in ("reach", "train24") else STEPS)
                chain = said(chain)
                says, aims, skips = replay(X, lo, hi, chain, list(spots), NOWHERE)
                assert chain[-1] == value and spots[-1] == NOWHERE and NOWHERE not in spots[:-1] and QUIET not in spots
                if t["task"] == "evalto":  # the chain stands on the word the call writes
                    assert key < 0 and t["answer"] == "done" and X[t["start"] + key] == value and t["mask"][t["start"] + key] == 1
                else:
                    assert key == 0 and t["answer"] == value
                for r, (i, j) in enumerate(spots):
                    if (i, j) != NOWHERE:
                        assert lo <= i <= j < hi and ((first + key - 1) // CHUNK - 1) * CHUNK <= first - t["start"] + i  # in the window of the token the chain is for
                    follows[chain[r - 1] if r else None, tuple(x for x in X[spots[r - 1][0]:spots[r - 1][1] + 1] if x) if r else None].add(chain[r])
                seen[t["task"]] += 1
                lens[ops][len(chain)] += 1
                skipped[skips] += 1
                kind = ("a bare literal" if s == "false" and stream == "train" and t["task"] == "bool" else "one operator" if re.fullmatch(r"\w+ (and|or) \w+", s) and t["task"] == "bool" else
                        "a `not` that counts" if "not (" in s and ops == 1 and t["task"] == "bool" else "a group skipped" if skips and ops <= 3 and t["task"] == "bool" and "not" not in s else
                        "read from a file" if t["task"] == "solve" and ops == 2 and "not" in s else "written to a file" if t["task"] == "evalto" and ops == 2 else
                        "the `not` of the whole expression" if len(aims) > 3 and aims[-2][0] == aims[-2][1] and X[aims[-2][0]] == "not" else None)
                if kind and stream in ("train", "test", "eval"):
                    examples.setdefault(kind, (t, chain, spots))
    print(f"   chains replayed, by task: {dict(sorted(seen.items()))}: each pass is what `a_pass` makes of the pass before it, the last says Python's value and points nowhere")
    print(f"   boolean turns left without a chain (every one of them a chain of more than {STEPS} passes): {dict(none)}")
    print(f"   chains that skip a group (a pass says the value again and points past brackets): {sum(v for k, v in skipped.items() if k)} of {sum(skipped.values())}")
    many = {k: v for k, v in follows.items() if len(v) != 1}
    print(f"   (the thought before, the words of the stretch it pointed at) -> the thought: {len(follows)} different pairs, {len(many)} followed by more than one thought")
    assert not many and min(seen.values()) > 50
    for ops, c in sorted(lens.items()):
        print(f"   {ops} operators: {sum(c.values()):5d} chains, passes {dict(sorted(c.items()))}")

    print("4. 20,000 random expressions of each depth (`bexpr(r, depth)`), in six wordings")
    import slm.tasks as T
    assert Path(T.__file__).resolve().parents[1] == (HERE / "code-gn4").resolve(), T.__file__
    w = type("W", (), {"tok": tok})()
    forms = ("eval {}", "what is {}?", "{} = ?", "tell me {}.", "{} is?", "eval {} and write it to out.txt")
    for depth in range(4):
        r, by, fails, laid, over, most = random.Random(f"gn4-depth-{depth}"), defaultdict(Counter), 0, 0, 0, 0
        for n in range(20000):
            s, v, _ = T.bexpr(r, depth)
            prompt = forms[n % len(forms)].format(s)
            chain = T.walked(s)
            spots = chain and T.stretches(chain[1], lambda at, wd: T.place(w, prompt, prompt.index(s) + at, wd))
            toks = [USER] + tok.enc(prompt) + [ASST]
            X = words_of(toks)
            try:
                assert chain and spots and chain[0][-1] == ev(s) == str(v).lower()
                spots = [sp if sp == NOWHERE else (sp[0] + 1, sp[1] + 1) for sp in spots]  # after <user>, as `build_turn` counts
                says, aims, _ = replay(X, 1, len(toks) - 1, chain[0], spots, NOWHERE)
                assert says[-1] == ev(s)
                laid += 1
                by[len(re.findall(r"\b(?:and|or)\b", s))][len(says)] += 1
                over, most = over + (len(says) > STEPS), max(most, len(says))
            except AssertionError as e:
                fails += 1
                print("      FAILED", s, chain, e)
        print(f"   depth {depth}: 20000 expressions, {laid} chains laid and replayed, {fails} failures; more than {STEPS} passes: {over} ({over / 200:.2f}%), the most {most}")
        for ops, c in sorted(by.items()):
            n = sum(c.values())
            print(f"       {ops} operators: {n:5d}; passes {dict(sorted(c.items()))}; mean {sum(k * v for k, v in c.items()) / n:.2f}; past {STEPS}: {sum(v for k, v in c.items() if k > STEPS) / n:.1%}")
        assert not fails and laid == 20000
    for split in ("train", "held"):
        ch = g[split]["chains"]
        print(f"   20,000 `bool` turns as code-gn4 draws them, SPLIT = {split!r}{' (training: the long ones drawn again)' if split == 'train' else ' (a test: nothing drawn again)'}: "
              f"passes of the chain {dict(sorted(ch.items()))} (0: none)")
    assert g["train"]["chains"][0] == 0 and max(g["train"]["chains"]) <= STEPS

    print("5. shares")
    for stream in ("train", "test", "eval", "reach", "short", "long", "held"):
        rows = new["streams"][stream]
        tasks = Counter(t["task"] for c in rows for t in c["turns"])
        mine = [t for c in rows for t in c["turns"] if asked(t) and t["trace"]]
        turns = sum(tasks.values())
        print(f"   {stream:5s} {turns:5d} turns; with a new chain {len(mine)} = {len(mine) / turns:.2%} of them ({dict(Counter(t['task'] for t in mine))}; "
              f"all of `bool` {tasks['bool']}, `solve` {tasks['solve']}, `evalto` {tasks['evalto']})")
    print("   examples: the turn, then a line a pass: what it says -> the stretch it points at")
    for kind in ("a bare literal", "one operator", "a `not` that counts", "a group skipped", "read from a file", "written to a file", "the `not` of the whole expression"):
        if kind not in examples:
            print(f"   ({kind}) none in these streams")
            continue
        t, chain, spots = examples[kind]
        print(f"   ({kind}) {tok.dec(t['toks'])}")
        for r, (step, (i, j)) in enumerate(zip(chain, spots)):
            print(f"       pass {r}: `{step}` -> {'nowhere' if (i, j) == NOWHERE else '[' + tok.dec(t['toks'][i:j + 1]).strip() + ']'}")
    print("ok")


if __name__ == "__main__":
    dump(*sys.argv[2:4]) if sys.argv[1:2] == ["dump"] else main()
