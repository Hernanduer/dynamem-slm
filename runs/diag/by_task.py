"""Two scored runs task by task, beside runs/diag/versus.py's groups: how many tasks rise and fall, by how much, and
the mean without the tasks that swing between runs of the test schedule whatever is tested (N199).

    python3 runs/diag/by_task.py RUN CONTROL        names under runs/, e.g. colab/exp-mxs-ni-g0 colab/exp-mxs-lg6-g0

Reads eval-code-rec1.txt (the older test set) and eval-code-var2.txt (the run's own) of both."""
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
SWING = ("var_if", "numq", "bigger", "if")


def scores(run, name):
    out = {}
    for line in (R / run / name).read_text().split("\n"):
        m = re.match(r"^(\w+)\s+(\d+\.\d)%", line)
        if m and m.group(1) not in ("all", "logic", "english", "tools", "memory", "chains", "text"):
            out.setdefault(m.group(1), float(m.group(2)))
    return out


def main():
    run, control = sys.argv[1:3]
    for name in ("eval-code-rec1.txt", "eval-code-var2.txt"):
        a, b = scores(run, name), scores(control, name)
        both = sorted(set(a) & set(b))
        diff = {t: a[t] - b[t] for t in both}
        calm = [d for t, d in diff.items() if t not in SWING]
        up, down = [t for t in both if diff[t] > 0], [t for t in both if diff[t] < 0]
        show = lambda ts: ", ".join(f"{t} {b[t]:.0f} -> {a[t]:.0f}" for t in sorted(ts, key=lambda t: -abs(diff[t])))
        print(f"{name}: {len(both)} tasks, {len(up)} up, {len(down)} down; mean {sum(diff.values()) / len(both):+.1f}, without {'/'.join(SWING)} {sum(calm) / len(calm):+.1f}; "
              f"5+ up {sum(d >= 5 for d in diff.values())}, 5+ down {sum(d <= -5 for d in diff.values())}")
        print("   up 10+:  ", show([t for t in both if diff[t] >= 10]) or "none")
        print("   down 10+:", show([t for t in both if diff[t] <= -10]) or "none")
        print("   down 5-10:", show([t for t in both if -10 < diff[t] <= -5]) or "none")


if __name__ == "__main__":
    main()
