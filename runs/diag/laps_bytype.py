# python runs/diag/laps_bytype.py OUT LABEL [LABEL ...]   (OUT and the LABELs of a runs/diag/laps.sh session)
# The laps of runs/diag/laps.sh drew different batches (the mix-setting evaluation came out differently), so their
# tokens a second are not comparable lap by lap. This reads, for every 100-step lap, the tokens a second and the number
# of task and story batches in it (the swap line), and fits seconds a task batch and seconds a story batch by least
# squares over laps 2 on (lap 1 holds the start); it also gives the rate each folder would have at one common mix.
import re, sys
import numpy as np
out = sys.argv[1]
for stage in ("s1", "s2"):
    rows = {}
    for label in sys.argv[2:]:
        rate, tasks, toks = [], [], []
        for line in open(f"{out}/{label}-{stage}.log"):
            m = re.search(r"(\d+)k over the last 100", line)
            if line.startswith("step") and m:
                rate.append(float(m.group(1)) * 1000)
            m = re.search(r"swap: task batches (\d+):.*story batches (\d+):", line)
            if m:
                tasks.append((int(m.group(1)), int(m.group(2))))
        n = min(len(rate), len(tasks))
        rows[label] = (rate[:n], tasks[:n])
    print(f"--- stage {stage[1]}")
    for label, (rate, tasks) in rows.items():
        r = np.array(rate[1:]); t = np.array(tasks[1:], dtype=float)
        tok = 24576.0 * t.sum(1)                       # every batch holds 24,576 tokens
        secs = tok / r
        keep = secs < np.median(secs) * 1.25           # a lap with a compile in it is left out
        A = t[keep]; y = secs[keep]
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        common = 24576.0 * 100 / (53 * a + 47 * b)
        print(f"{label:>8}: laps (task/story, k tok/s) " + " ".join(f"{int(x[0])}/{int(x[1])}:{int(v/1000)}" for x, v in zip(tasks, rate))
              + f" | left out {int((~keep).sum())} | task batch {a*1000:.0f} ms, story batch {b*1000:.0f} ms | at 53 task / 47 story: {common/1000:.0f}k tok/s")
