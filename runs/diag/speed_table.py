"""The Colab speed batches as a table (runs/colab/speed1, speed2, speed3: speed_all.out, and step.txt of batch 1):

    python runs/diag/speed_table.py speed1 [speed2 ...]

One line a run: base weights, the five laps of 100 steps after step 300 (thousands of tokens a second), their median, and
the median against the batch's own base runs (the first and the last of the batch, minutes apart: their difference is the
spread a difference is read against). Batches 2 and 3 also give the loss at step 800 and the peak memory."""
import re
import statistics
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "colab"
LINE = re.compile(r"^SPEED (\S+) \S+: ([\d,]+) base weights.*?laps after step 300: ([\dk ]*)\|(?: loss at 800: (\S*) \| peak (?:peak )?([\d.]*)(?: GB)? \|)?")


def main():
    for batch in sys.argv[1:]:
        rows = []
        for line in (R / batch / "speed_all.out").read_text().splitlines():
            m = LINE.match(line)
            if m:
                laps = [int(x[:-1]) for x in m[3].split()]
                rows.append((m[1], m[2], laps, m[4] or "", m[5] or "", "Traceback" in line or "rror" in line.split("|")[-1]))
        bases = [statistics.median(laps) for name, _, laps, *_ in rows if name.startswith("base") and "8k" not in name and laps]
        ref = statistics.mean(bases) if bases else None
        print(f"{batch}: base runs' medians {', '.join(f'{b:.0f}k' for b in bases)}" + (f" (apart by {100 * (max(bases) - min(bases)) / ref:.1f}%)" if len(bases) > 1 else ""))
        print(f"  {'run':14s}{'weights':>10s}  {'laps (k tok/s)':26s}{'median':>7s}{'vs base':>9s}{'loss@800':>10s}{'peak GB':>9s}")
        for name, weights, laps, loss, peak, failed in rows:
            if not laps:
                print(f"  {name:14s}{weights:>10s}  {'did not run' if failed else 'no laps'}")
                continue
            mid = statistics.median(laps)
            print(f"  {name:14s}{weights:>10s}  {' '.join(map(str, laps)):26s}{mid:6.0f}k{100 * (mid / ref - 1):+8.1f}%{loss:>10s}{peak:>9s}")


if __name__ == "__main__":
    main()
