#!/bin/sh
# 20 November, 21:30. = laps3.sh with a process that holds a queued run back (a command line with "train.py --out HOLD-",
# build/perf4/hold.sh: exp-one8.sh waits while one runs) not counted as a training: the third speed review's laps (D157)
# run while the define run waits behind them.
# 20 November, 16:35. = laps2.sh with the stages to run in STAGES ("1 2" by default; "1" or "2" alone): the user's
# performance samples of the second review (D152: "short performance samples at the part where they matter most (1000
# steps a piece to verify the performance difference.)"): STAGES=1 sh runs/diag/laps3.sh OUT FIRST 1000 base:... x:...
# 20 November, 14:50. = laps.sh for copies of the tree that hold the design of 20 November: the second stage is started as
# size-seven.sh starts it, with train.py's own rate and warm-up (no --lr 3e-4 --warmup 100), so a copy that carries the first
# stage's optimizer into it does so here too (FIRST must hold optim.pt, as it does for stage 1).
# Timing laps of two or more code folders on a FREE card, 19 November 2026 (the user, D123: performance checks are run as
# soon as they are ready; the queue waits for them, a training that runs is never stopped for them).
#   sh runs/diag/laps.sh OUT FIRST STEPS LABEL:CODE[:OPTIONS] [LABEL:CODE[:OPTIONS] ...]
#   OUT      a new folder for the logs (it must not exist)
#   FIRST    a first-stage run folder with model.pt, vocab.pt and optim.pt (runs/NAME of a size-*.sh run: step 12,000 of 36,000)
#   STEPS    steps a lap run (600: six laps of 100 steps, the first two left out)
#   LABEL    a name for the lap's log; CODE a folder with train.py (a name under runs/diag/ or a path); OPTIONS further
#            train.py options for both stages (a switch under test), in the same argument: "sw:code-x:--one-back --split-rows"
# The first LABEL is what the others are compared with. Every lap is run alone, one after the other:
#   stage 1: FIRST carried on for STEPS steps (--start-step, the optimizer restored): the first stage as it is in mid-run,
#            with a trained stop gate (a model from scratch has not learned to stop yet, and what a change saves on stopped
#            tokens would not show);
#   stage 2: a fine-tune from FIRST's model with --near, the second stage's first STEPS steps as size-*.sh starts it.
# The seed and the start step are the same for every lap, so lap k of one folder holds the same batches as lap k of another
# (for changes that leave the random draws alone): the laps are compared one by one.
# It refuses to start, and stops between laps, if another train.py is running. Printed at the end, a stage: every lap in
# thousands of tokens a second, the median of laps 3 on, the same against the first LABEL lap by lap, the peak, the loss of
# the last step line (equal across folders if the change is exact), the host's load when the lap began and the share of
# the lap during which another job was on the card (the machine is shared: a lap waits up to 3 minutes for a free card).
# It also says when a lap drew other batches than the first LABEL's (20 November: the mix-setting evaluation came out
# differently between two starts of the same code); such a lap is compared by its batch counts, not lap by lap.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; ST=$R/data/mix/mix1-train.txt
training() { pgrep -af 'trai[n].py --out' | grep -qv 'train.py --out HOLD-'; }  # a training on the card (a hold is not one)
OUT=$1; FIRST=$2; STEPS=$3; shift 3
case "$OUT" in /*) ;; *) OUT=$PWD/$OUT ;; esac      # a lap runs from inside its code folder: both paths must be whole
case "$FIRST" in /*) ;; *) FIRST=$PWD/$FIRST ;; esac
[ -e "$OUT" ] && { echo "$OUT exists"; exit 2; }
for f in model.pt vocab.pt optim.pt; do [ -f "$FIRST/$f" ] || { echo "no $FIRST/$f"; exit 2; }; done
at=$($PY -c "import torch; print(torch.load('$FIRST/optim.pt', map_location='cpu')['step'])") || exit 2
training && { echo "a training is running: no laps"; exit 3; }
for spec in "$@"; do
  rest=${spec#*:}; c=${rest%%:*}
  case "$c" in /*) C=$c ;; *) C=$R/runs/diag/$c ;; esac
  [ -f "$C/train.py" ] || { echo "no train.py in $C"; exit 2; }
done
mkdir -p "$OUT" || exit 2
: > "$OUT/order.txt"
others() {  # compute processes on the card that are not a train.py of ours (the machine is shared with the user's other sessions)
  k=0
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    grep -qa 'train.py' /proc/$p/cmdline 2>/dev/null || k=$((k + 1))
  done
  echo $k
}
for stage in ${STAGES:-1 2}; do
  for spec in "$@"; do
    label=${spec%%:*}; rest=${spec#*:}; c=${rest%%:*}; x=; case "$rest" in *:*) x=${rest#*:} ;; esac
    case "$c" in /*) C=$c ;; *) C=$R/runs/diag/$c ;; esac
    n=$label-s$stage
    training && { echo "a training has started: the laps stop before $n"; break 2; }
    mkdir -p "$OUT/$n"
    if [ $stage = 1 ]; then
      cp "$FIRST/model.pt" "$FIRST/vocab.pt" "$FIRST/optim.pt" "$OUT/$n/"
      opts="--resume $OUT/$n/model.pt --start-step $at --steps 36000 --stop-at $((at + STEPS))"
    else
      opts="--resume $FIRST/model.pt --steps 2000 --stop-at $STEPS --near"
    fi
    w=0; while [ "$(others)" -gt 0 ] && [ $w -lt 60 ]; do sleep 3; w=$((w + 1)); done  # another job on the card: up to 3 minutes for it to end
    echo "$n $(cut -d' ' -f1-3 /proc/loadavg) $(date +%H:%M:%S)" >> "$OUT/order.txt"
    (while sleep 3; do echo "$(others)"; done > "$OUT/$n.gpu") & G=$!  # what else is on the card while the lap runs (our train.py is counted out)
    t0=$(date +%s)
    (cd "$C" && $PY train.py --out "$OUT/$n" --seed 0 --stories $ST $opts $x > "$OUT/$n.log" 2>&1); rc=$?
    kill $G 2>/dev/null
    echo "$n: exit $rc in $(( $(date +%s) - t0 )) s"
    rm -rf "$OUT/$n"
  done
done
$PY - "$OUT" <<'PYEOF'
import re, statistics, sys
out = sys.argv[1]
runs = [l.split() for l in open(out + "/order.txt")]
for stage in "12":  # a stage not run prints its header alone
    first = None; fsig = None
    print(f"--- stage {stage}: thousands of tokens a second over 100 steps, lap by lap; the median and the ratios are of laps 3 on")
    for name, l1, l5, l15, t in runs:
        if not name.endswith("-s" + stage): continue
        lines = [l for l in open(f"{out}/{name}.log", errors="replace") if l.startswith("step")]
        laps = [int(m.group(1)) for l in lines for m in [re.search(r"(\d+)k over the last 100", l)] if m]
        if len(laps) < 3: print(f"{name}: {len(laps)} step lines: no laps (see {out}/{name}.log)"); continue
        if first is None: first = laps
        # the task and story batches of every 100 steps (the swap line): two laps that differ here drew other batches (the
        # evaluation that sets the mix can come out differently between two starts), and their ratios are not lap by lap
        sig = re.findall(r"swap: task batches (\d+):.*?story batches (\d+):", open(f"{out}/{name}.log", errors="replace").read())
        if fsig is None: fsig = sig
        same = "batches ?" if not sig else "the first's batches" if sig == fsig else "OTHER BATCHES than the first: compare by runs/diag/laps_bytype.py"
        peak = re.search(r"peak ([0-9.]+) GB", lines[-1]); loss = re.search(r"loss +([0-9.]+)", lines[-1])
        med = statistics.median(laps[2:])
        pair = [100.0 * a / b - 100 for a, b in zip(laps[2:], first[2:])]
        try:
            g = [int(x) for x in open(f"{out}/{name}.gpu").read().split()]
            shared = f"{100 * sum(x > 0 for x in g) // max(len(g), 1)}% of the time"
        except OSError:
            shared = "?"
        print(f"{name:>16}: {' '.join(f'{x:4d}' for x in laps)} | median {med:6.1f}k | against the first {statistics.median(pair):+5.1f}% "
              f"({' '.join(f'{p:+.0f}' for p in pair)}) | peak {peak.group(1) if peak else '?'} GB | last loss {loss.group(1) if loss else '?'} | load {l1} at {t} | another job on the card {shared} | {same}")
PYEOF
