"""exists, order, chain_not's kinds and the test's overlap with training, on the generator of the folder this runs in."""
import random, re, collections, sys
import slm.tasks as T
from slm.tasks import World, both, conversation, task_name, TASKS, build_turn
from slm.tok import Vocab
tok = Vocab(open("/home/lucas/agents/slm/slm/words.txt").read().split())
N = int(sys.argv[1]) if len(sys.argv) > 1 else 600
hit = yes = n = 0; cell = collections.Counter()
for i in range(N):
    conv = conversation(random.Random(f"ex-{i}"), 1024, 128, tok)
    seen = set()
    for t in conv.turns:
        text = t.prompt + " " + tok.dec([x for x in t.toks]) if True else ""
        if task_name(t.tid) == "exists":
            f = t.prompt[len("is there a file "):-1]
            a = t.answer.strip()
            n += 1; hit += (f in seen) == (a == "yes"); yes += a == "yes"; cell[f in seen, a] += 1
        seen |= {x.strip('?,."') for x in re.split(r"[\s<>]+", text) if x.strip('?,."').endswith(".txt")}
print(f"exists: {n} turns; 'the name stood earlier in the conversation' -> yes {hit / n:.1%}; yes {yes / n:.1%}; (stood earlier, answer): {dict(cell)}")
w = World(random.Random("order"), 0, tok); names = [t[0] for t in TASKS]
last = once = first = m = 0
for _ in range(3000):
    t = build_turn(w, names.index("order"), 1, 128)
    body = t.prompt.rsplit(". ", 1)[0]
    ws = re.findall(r"[a-z]+", body.replace(">", " "))
    cnt = collections.Counter(ws)
    m += 1; last += ws[-1] == t.answer.strip(); once += cnt[t.answer.strip()] == 1
    first += [x for x in ws if cnt[x] == 1][0] == t.answer.strip()
print(f"order: the last name in the statements is the answer {last / m:.1%}; the answer is a name that stands once {once / m:.1%}; the first such name is the answer {first / m:.1%}")
kinds = collections.Counter(); nonot = collections.Counter()
for _ in range(4000):
    prompt, answer, kind, path, met = both(w, nots=0.5)
    kinds[kind.replace(", hard", "").split(",  ")[0] if not kind.startswith("yes") else "yes"] += 1
    nonot[" not " not in prompt, answer] += 1
print("chain_not kinds:", dict(kinds))
print(f"chain_not: prompts without a `not` {(nonot[True, 'yes'] + nonot[True, 'no']) / 4000:.1%}; of those, no {nonot[True, 'no'] / max(1, nonot[True, 'yes'] + nonot[True, 'no']):.1%}; of the others, no {nonot[False, 'no'] / max(1, nonot[False, 'yes'] + nonot[False, 'no']):.1%}")
# what the questions about numbers alone ask, in each split, against a sample of training
def asks(name, t):
    """What a turn asks, apart from its wording and its words: the expression, or the numbers compared."""
    if name == "solve":
        return t.fs_before[t.prompt.split()[1]]
    if name == "evalto":
        return t.prompt[len("eval "):t.prompt.index(" and write")]
    if name == "sum":
        a, b = re.findall(r"\S+\.txt", t.prompt)[:2]
        return tuple(sorted((t.fs_before[a], t.fs_before[b])))
    if name == "numq":
        return tuple(sorted((int(t.fs_before[t.prompt.split()[4]]), int(re.search(r"[<>] (\d+)", t.prompt).group(1)))))
    if name == "if":
        tail = t.prompt.rsplit(". ", 1)[-1]
        return tuple(sorted(int(x) for x in re.findall(r"\d+", tail)))
    if name in ("add", "sub", "mul"):
        return tuple(sorted(map(int, re.findall(r"\d+", t.prompt))))
    return t.prompt
ASKED = ("bool", "mul", "add", "sub", "arith", "if", "solve", "evalto", "sum", "numq")
train = collections.defaultdict(set)
wt = World(random.Random("train-sample"), 3, tok)
for name in ASKED:
    for _ in range(20000):
        wt.fs.files.clear()
        t = build_turn(wt, names.index(name), 1, 128)
        train[name].add(asks(name, t))
# the same question through another task: a sum of the held-out split's `add` that training's `evalto` or `solve` or `sum` asks
sums = {x for k in ("add", "sum") for x in train[k]} | {tuple(sorted(map(int, re.findall(r"\d+", x)))) for k in ("solve", "evalto") for x in train[k] if x[0].isdigit()}
bools = {x for k in ("solve", "evalto") for x in train[k] if not x[0].isdigit()} | {re.sub(r"^eval |^what is | = \?$|\?$", "", x) for x in train["bool"]}
for split in ("train", "held"):
    T.SPLIT = split
    wh = World(random.Random("test-sample"), 3, tok); out = []
    for name in ASKED:
        got = []
        for _ in range(1500):
            wh.fs.files.clear()
            got.append(asks(name, build_turn(wh, names.index(name), 1, 128)))
        out.append(f"{name} {sum(x in train[name] for x in got) / len(got):.1%}")
        if name == "add":
            out.append(f"(add's pairs summed by add, sum, solve or evalto in training {sum(x in sums for x in got) / len(got):.1%})")
        if name == "bool":
            out.append(f"(bool's expressions in training's bool, solve or evalto {sum(re.sub(r'^eval |^what is | = [?]$|[?]$', '', x) in bools for x in got) / len(got):.1%})")
    print(f"questions of the {split} split that 20,000 training turns of the task also asked: " + ", ".join(out))
T.SPLIT = "train"
