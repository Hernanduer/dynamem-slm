#!/bin/sh
# COLAB COPY of runs/diag/laps.sh, second version (delta d1 of the pack of 20 November 2026, runs/colab/pack-2026-11-20/;
# it replaces the base archive's laps.sh). Called by chain10.sh for a line "lap NAME STEPS SPEC ..." as
#   sh laps.sh OUT FIRST STEPS SPEC ...      (chain10 gives OUT = /content/slmx/runs/NAME, FIRST = the pack's runs/exp-mx8-sw)
# What differs from runs/diag/laps.sh (whose comment follows, unchanged):
#   - CODE is a folder of the pack (/content/slmx/pack-2026-11-20/NAME) or a whole path; python and the runtime's mixed text;
#   - SPEC: LABEL:CODE[:OPT,OPT]: a label's options joined by commas (a queue line is split at spaces);
#     first:RUN    the first-stage model is the pack's runs/RUN (exp-mx8-cot2, exp-mx8-sw) in place of FIRST;
#     all:OPT,OPT  options for every label (both stages), before the label's own;
#   - STEPS "graphs" runs graphs.sh OUT (the --compile-graphs check), "then" runs then.sh OUT (the --then timing);
#   - a label with --compile-graphs is skipped until that check has passed (laps-graphs/.graphs-ok, here or on Drive);
#   - the logs and the summary (summary.txt, and laps_bytype.py's in bytype.txt) go to Drive e2e_out/slm/laps/NAME/ after
#     every lap; it ends with exit 3 when a training started in between and laps were left out.
# --- runs/diag/laps.sh:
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
P=${P:-/content/slmx/pack-2026-11-20}; PY=${PY:-python}; ST=${MIX:-/content/slmx/text/mix1-train.txt}
DR=${LAPS_DRIVE:-"${OUT:-/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm}/laps"}; export LAPS_DRIVE="$DR"  # (OUT is the Drive folder in chain10's environment; it is this script's first argument below)
TRAINING=${TRAINING:-'trai[n].py --out'}
OUT=$1; FIRST=$2; STEPS=$3; shift 3
case "$OUT" in /*) ;; *) OUT=$PWD/$OUT ;; esac      # a lap runs from inside its code folder: both paths must be whole
case "$STEPS" in graphs) exec sh $P/graphs.sh "$OUT" ;; then) exec sh $P/then.sh "$OUT" ;; esac
ALL=; specs=
for s in "$@"; do
  case "$s" in first:*) FIRST=$P/runs/${s#first:} ;; all:*) ALL=$(echo "${s#all:}" | tr ',' ' ') ;; *) specs="$specs $s" ;; esac
done
set -- $specs
case "$FIRST" in /*) ;; *) FIRST=$PWD/$FIRST ;; esac
[ -e "$OUT" ] && { echo "$OUT exists"; exit 2; }
for f in model.pt vocab.pt optim.pt; do [ -f "$FIRST/$f" ] || { echo "no $FIRST/$f"; exit 2; }; done
at=$($PY -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu')['step'])" "$FIRST/optim.pt") || exit 2
pgrep -f "$TRAINING" > /dev/null && { echo "a training is running: no laps"; exit 3; }
for spec in "$@"; do
  rest=${spec#*:}; c=${rest%%:*}
  case "$c" in /*) C=$c ;; *) C=$P/$c ;; esac
  [ -f "$C/train.py" ] || { echo "no train.py in $C"; exit 2; }
done
mkdir -p "$OUT" || exit 2
D="$DR/$(basename "$OUT")"; mkdir -p "$D"
echo "first stage $FIRST (step $at), $STEPS steps a lap, options for all: ${ALL:-none}" | tee "$OUT/setup.txt"
: > "$OUT/order.txt"
others() {  # compute processes on the card that are not a train.py of ours (the machine is shared with the user's other sessions)
  k=0
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    grep -qa 'train.py' /proc/$p/cmdline 2>/dev/null || k=$((k + 1))
  done
  echo $k
}
left=0; labels=
for stage in 1 2; do
  for spec in "$@"; do
    label=${spec%%:*}; rest=${spec#*:}; c=${rest%%:*}; x=; case "$rest" in *:*) x=$(echo "${rest#*:}" | tr ',' ' ') ;; esac
    case "$c" in /*) C=$c ;; *) C=$P/$c ;; esac
    n=$label-s$stage
    case " $x " in *" --compile-graphs "*)
      [ -e "$(dirname "$OUT")/laps-graphs/.graphs-ok" ] || [ -e "$DR/laps-graphs/.graphs-ok" ] || { echo "$n: left out, --compile-graphs has not passed its check (lap laps-graphs graphs)"; continue; } ;;
    esac
    pgrep -f "$TRAINING" > /dev/null && { echo "a training has started: the laps stop before $n"; left=1; break 2; }
    [ $stage = 1 ] && labels="$labels $label"
    mkdir -p "$OUT/$n"
    if [ $stage = 1 ]; then
      cp "$FIRST/model.pt" "$FIRST/vocab.pt" "$FIRST/optim.pt" "$OUT/$n/"
      opts="--resume $OUT/$n/model.pt --start-step $at --steps 36000 --stop-at $((at + STEPS))"
    else
      opts="--resume $FIRST/model.pt --steps 2000 --stop-at $STEPS --lr 3e-4 --warmup 100 --near"
    fi
    w=0; while [ "$(others)" -gt 0 ] && [ $w -lt 60 ]; do sleep 3; w=$((w + 1)); done  # another job on the card: up to 3 minutes for it to end
    echo "$n $(cut -d' ' -f1-3 /proc/loadavg) $(date +%H:%M:%S)" >> "$OUT/order.txt"
    (while sleep 3; do echo "$(others)"; done > "$OUT/$n.gpu") & G=$!  # what else is on the card while the lap runs (our train.py is counted out)
    t0=$(date +%s)
    (cd "$C" && $PY $P/cw.py train.py --out "$OUT/$n" --seed 0 --stories $ST $opts $ALL $x > "$OUT/$n.log" 2>&1); rc=$?
    kill $G 2>/dev/null
    echo "$n: exit $rc in $(( $(date +%s) - t0 )) s ($c: $ALL $x)"
    rm -rf "$OUT/$n"
    cp "$OUT"/*.log "$OUT"/*.gpu "$OUT/order.txt" "$OUT/setup.txt" "$D/" 2>/dev/null
  done
done
$PY - "$OUT" > "$OUT/summary.txt" 2>&1 <<'PYEOF'
import re, statistics, sys
out = sys.argv[1]
runs = [l.split() for l in open(out + "/order.txt")]
for stage in "12":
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
cat "$OUT/summary.txt"
[ -f $P/diag/laps_bytype.py ] && $PY $P/diag/laps_bytype.py "$OUT" $labels > "$OUT/bytype.txt" 2>&1
cp "$OUT/summary.txt" "$OUT/bytype.txt" "$D/" 2>/dev/null
[ $left = 0 ] || exit 3
