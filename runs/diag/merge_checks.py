"""Is a merged data copy the sum of its parts? (19 November, night.)

    python3 runs/diag/merge_checks.py MERGED BASE PART [PART ...]        (folders under runs/diag/)

Each copy makes the same streams from its own slm/tasks.py (300 training conversations as train.py draws them, 200 of the
test stream; the way runs/diag/g1_checks.py makes them; no torch). Held to:
  - MERGED asks what BASE asks: every turn's task, prompt, answer and tokens are the same;
  - a turn's chain (thoughts and places) in MERGED is BASE's, unless exactly one PART changed it, and then it is that PART's;
  - every turn a PART changed is changed in MERGED.
Prints the turns each part changed, by task. Output and dumps: build/merge/."""
import hashlib
import pickle
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parents[2]
OUT = R / "build" / "merge"
LENS, BATCH, CHUNK = (512, 1024, 2048, 4096), 24576, 128


def dump(name):
    import slm
    import slm.tasks as T
    assert Path(slm.__file__).resolve().parents[1] == Path.cwd().resolve(), slm.__file__
    words = T.Vocab(open("slm/words.txt").read().split())

    def train(r=random.Random("merge-train-0")):
        while True:
            n = r.choice(LENS)
            r.random()
            yield from (T.conversation(r, n, CHUNK, words, T.boosted(T.TRAIN), narrow=T.NARROW, near=T.NEAR) for _ in range(BATCH // n))

    made = train()
    convs = [next(made) for _ in range(300)] + [T.conversation(random.Random(f"test-{i}"), 1024, CHUNK, words) for i in range(200)]
    rows = [[(T.task_name(t.tid), t.prompt, t.answer, tuple(t.toks), repr(sorted(t.trace.items())), repr(sorted(t.spots.items()))) for t in c.turns] for c in convs]
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(rows, open(OUT / f"{name}.pkl", "wb"))


def main():
    if sys.argv[1] == "dump":
        return dump(sys.argv[2])
    names = sys.argv[1:]
    for n in names:
        subprocess.run([sys.executable, "-B", __file__, "dump", n], cwd=R / "runs" / "diag" / n, env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin"}, check=True)
    merged, base, *parts = [pickle.load(open(OUT / f"{n}.pkl", "rb")) for n in names]
    bad, by, turns = [], {n: Counter() for n in names[2:]}, 0
    assert len(merged) == len(base) and all(len(p) == len(base) for p in parts)
    for ci, (cm, cb) in enumerate(zip(merged, base)):
        if [t[:4] for t in cm] != [t[:4] for t in cb]:
            bad.append(("asks something else", ci))
            continue
        for ti, (tm, tb) in enumerate(zip(cm, cb)):
            turns += 1
            changed = [(n, p[ci][ti]) for n, p in zip(names[2:], parts) if [t[:4] for t in p[ci]] == [t[:4] for t in cb] and p[ci][ti][4:] != tb[4:]]
            for n, _ in changed:
                by[n][tb[0]] += 1
            want = tb[4:] if not changed else changed[0][1][4:]
            if len(changed) > 1:
                bad.append(("two parts change one turn", ci, ti, tb[0], [n for n, _ in changed]))
            elif tm[4:] != want:
                bad.append(("chain is neither the base's nor the part's", ci, ti, tb[0], [n for n, _ in changed]))
    for n, p in zip(names[2:], parts):
        same = sum([t[:4] for t in c] == [t[:4] for t in cb] for c, cb in zip(p, base))
        print(f"{n}: asks what the base asks in {same} of {len(base)} conversations; chains changed: {dict(by[n])}")
    print(f"{names[0]}: {turns} turns of {len(base)} conversations; " + ("OK: every chain is the base's or its one part's" if not bad else f"FAILED {len(bad)}: {bad[:6]}"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
