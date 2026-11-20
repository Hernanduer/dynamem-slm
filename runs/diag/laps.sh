#!/bin/sh
# Timing laps of two or more code folders on a FREE card, 19 November 2026 (the user: performance checks are run as soon as
# they are ready; the queue waits for them, a training that runs is never stopped for them).
#   sh runs/diag/laps.sh OUT FIRST STEPS CODE [CODE...]
#   OUT    a new folder for the logs and the lap models (it must not exist)
#   FIRST  a first-stage run folder with model.pt, vocab.pt and optim.pt (runs/NAME of a size-*.sh run: step 12,000 of 36,000)
#   STEPS  steps a lap run (600: the log's 100-step laps, the first two left out)
#   CODE   code folders with train.py (a name under runs/diag/ or a path), run in the order given
# Each CODE is run twice, one after the other, nothing else on the card:
#   stage 1: FIRST carried on for STEPS steps (--start-step, the optimizer restored): the first stage as it is in mid-run,
#            with a trained stop gate (a model from scratch has not learned to stop yet, and what a change saves on stopped
#            tokens would not show);
#   stage 2: a fine-tune from FIRST's model with --near, the second stage's first STEPS steps as size-*.sh starts it.
# It refuses to start, and stops between runs, if another train.py is running. At the end: for every run the 100-step laps
# after the first two (thousands of tokens a second), their median, the peak GPU memory and the seconds to the first step line.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; ST=$R/data/mix/mix1-train.txt
OUT=$1; FIRST=$2; STEPS=$3; shift 3
[ -e "$OUT" ] && { echo "$OUT exists"; exit 2; }
for f in model.pt vocab.pt optim.pt; do [ -f "$FIRST/$f" ] || { echo "no $FIRST/$f"; exit 2; }; done
at=$($PY -c "import torch; print(torch.load('$FIRST/optim.pt', map_location='cpu')['step'])") || exit 2
pgrep -f 'trai[n].py --out' > /dev/null && { echo "a training is running: no laps"; exit 3; }
mkdir -p "$OUT" || exit 2
for stage in 1 2; do
  for c in "$@"; do
    case "$c" in /*) C=$c ;; *) C=$R/runs/diag/$c ;; esac
    [ -f "$C/train.py" ] || { echo "no train.py in $C"; exit 2; }
    n=$(basename "$C")-s$stage
    pgrep -f 'trai[n].py --out' > /dev/null && { echo "a training has started: the laps stop before $n"; exit 3; }
    mkdir -p "$OUT/$n"
    if [ $stage = 1 ]; then
      cp "$FIRST/model.pt" "$FIRST/vocab.pt" "$FIRST/optim.pt" "$OUT/$n/"
      opts="--resume $OUT/$n/model.pt --start-step $at --steps 36000 --stop-at $((at + STEPS))"
    else
      opts="--resume $FIRST/model.pt --steps $STEPS --lr 3e-4 --warmup 100 --near"
    fi
    t0=$(date +%s)
    (cd "$C" && $PY train.py --out "$OUT/$n" --seed 0 --stories $ST $opts > "$OUT/$n.log" 2>&1); rc=$?
    echo "$n: exit $rc in $(( $(date +%s) - t0 )) s"
    rm -f "$OUT/$n/optim.pt" "$OUT/$n/model.pt" "$OUT/$n/vocab.pt"
  done
done
echo "--- thousands of tokens a second over 100 steps (the first two laps left out), the median, the peak"
for f in "$OUT"/*.log; do
  laps=$(grep '^step' "$f" | sed -n '3,$p' | grep -o '[0-9]*k over the last 100' | grep -o '^[0-9]*' | tr '\n' ' ')
  med=$(echo $laps | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END{if(NR) print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2); else print "-"}')
  peak=$(grep '^step' "$f" | tail -n 1 | grep -o 'peak [0-9.]* GB')
  echo "$(basename "$f" .log): laps $laps| median ${med}k | $peak | $(grep -c '^step' "$f") step lines"
done
