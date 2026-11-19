"""One scored run against another, from the scoreboard's data (build/scoreboard/runs.json; run runs/diag/scoreboard.py first):

    python3 runs/diag/versus.py RUN [BASE, default exp-var-g0]

Both test sets: everything and the groups, the tasks that differ by 10 points or more, the tokens a second."""
import json
import sys
from pathlib import Path

G = ["all", "g_logic", "g_english", "g_tools", "g_memory", "g_memory_far", "g_lookup"]
META = set(G) | {"id", "run", "steps", "recipe", "model", "weights", "testset", "scored", "against", "machine", "toks", "toks_mid"}


def main():
    run, base = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "exp-var-g0"
    rows = {r["id"]: r for r in json.loads((Path(__file__).resolve().parents[2] / "build/scoreboard/runs.json").read_text())["rows"]}
    for ts in ("rec1", "var2"):
        a, b = rows[f"{base}@{ts}"], rows[f"{run}@{ts}"]
        print(f"{ts}: {base} {[a[g] for g in G]} | {run} {[b[g] for g in G]} | {b['weights']:,} weights, {b['machine'][:5]} {b['toks']:,} / {b['toks_mid']:,} tok/s")
        moved = [(k, a[k], b[k]) for k in a if k not in META and isinstance(a[k], (int, float)) and isinstance(b.get(k), (int, float)) and abs(a[k] - b[k]) >= 10]
        print("   up 10+:   " + ", ".join(f"{k} {x}->{y}" for k, x, y in moved if y > x))
        print("   down 10+: " + ", ".join(f"{k} {x}->{y}" for k, x, y in moved if y < x))


if __name__ == "__main__":
    main()
