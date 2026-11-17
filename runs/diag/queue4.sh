#!/bin/sh
# The queue of 2026-11-16 18:10 (queue4): exp-open first, in place of exp-wide (exp-open opens every word list, the chains among them).
# runs/queue4.log and runs/NAME.out. It replaces runs/diag/queue2.sh, stopped after exp-gate-w, so that the test of
# names from the whole vocabulary (exp-wide) and its control (exp-tasks) come first.
#   exp-tasks, exp-wide   runs/diag/exp-tasks.sh, exp-wide.sh
#   exp-gate-ww           v21 + 2,000 steps, --halt-regret 4 in the third form (runs/diag/code-push23ww/): a stop's
#                         cost in weighted nats AND positions counted by their loss weight. The first form
#                         (exp-gate: nats, positions weighted) closed the gap of recall and spent 0.3 passes a token
#                         more on fed positions; the second (exp-gate-w: weighted nats, positions alike) kept the
#                         passes (1.07) and closed a fifth of the gap.
#   exp-gate-chain        as exp-gate (runs/diag/code-push23/) with --p-chain 1
#   exp-derived, exp-sums runs/diag/exp-derived.sh, exp-sums.sh
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
gate() {
  name=$1; cd $R/runs/diag/$2 || return 1; shift 2
  (while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-gate'; break; }; done) & G=$!
  echo "STEP $name start $(date +%H:%M:%S)"
  if $PY train.py --out $R/runs/$name --resume $R/runs/v21/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
      --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile "$@" \
      > $R/runs/$name.log 2>&1; then
    echo "STEP $name trained $(date +%H:%M:%S)"
    PYTHONPATH=. $PY -B $R/runs/diag/thresholds.py $R/runs/$name/model.pt 256 > $R/runs/$name/thresholds.txt 2>&1
    PYTHONPATH=. $PY -B $R/runs/diag/story_passes.py $R/runs/$name/model.pt > $R/runs/$name/story-passes.txt 2>&1
    PYTHONPATH=. $PY -B $R/runs/diag/passes_where.py $R/runs/$name/model.pt 64 > $R/runs/$name/passes-where.txt 2>&1
    $PY evaluate.py $R/runs/$name/model.pt --n 256 --len 1024 > $R/runs/$name/eval-1024.txt 2>&1
    echo "STEP $name scored $(date +%H:%M:%S)"
  else
    echo "STEP $name FAILED at $(date +%H:%M:%S)"; tail -3 $R/runs/$name.log
  fi
  kill $G 2>/dev/null
}
script() {
  cd $R; sh runs/diag/$1.sh > runs/$1.out 2>&1; echo "SCRIPT $1 ended with $? at $(date +%H:%M:%S): $(tail -1 runs/$1.out)"
}

script exp-open
gate exp-gate-ww code-push23ww --halt-regret 4
script exp-derived
script exp-sums
gate exp-gate-chain code-push23 --halt-regret 4 --p-chain 1
echo "--- queue ended $(date +%H:%M:%S)"
