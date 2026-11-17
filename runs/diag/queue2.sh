#!/bin/sh
# The queue of 2026-11-16 17:51, one training at a time, after host memory ran out at 17:48 and the guard stopped
# exp-gate-chain at step 800 and everything queued behind it (a CPU check of the main session's, run beside the
# training, was what filled the memory).
#   exp-gate-w      v21 + 2,000 steps, --halt-regret 4 in the variant of runs/diag/code-push23w/: a stop's cost in
#                   weighted nats (the token's loss weight times the nats over delta), every explored position
#                   counted alike. exp-gate (positions counted by their loss weight) spent its extra passes on fed
#                   positions: 1.02 -> 1.32 passes a token there, 1.11 -> 1.12 where the model has to say a token.
#   exp-gate-chain  as exp-gate (runs/diag/code-push23/) with --p-chain 1
#   then runs/diag/exp-tasks.sh, exp-derived.sh, exp-sums.sh, each with its own guard.
# Stages go to runs/queue2.log.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-gate'; break; }; done) & G=$!
gate() {
  name=$1; cd $R/runs/diag/$2 || return 1; shift 2
  echo "STEP $name start $(date +%H:%M:%S)"
  $PY train.py --out $R/runs/$name --resume $R/runs/v21/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
    --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile "$@" \
    > $R/runs/$name.log 2>&1 || { echo "STEP $name FAILED at $(date +%H:%M:%S)"; tail -3 $R/runs/$name.log; return 1; }
  echo "STEP $name trained $(date +%H:%M:%S)"
  PYTHONPATH=. $PY -B $R/runs/diag/thresholds.py $R/runs/$name/model.pt 256 > $R/runs/$name/thresholds.txt 2>&1
  PYTHONPATH=. $PY -B $R/runs/diag/story_passes.py $R/runs/$name/model.pt > $R/runs/$name/story-passes.txt 2>&1
  PYTHONPATH=. $PY -B $R/runs/diag/passes_where.py $R/runs/$name/model.pt 64 > $R/runs/$name/passes-where.txt 2>&1
  $PY evaluate.py $R/runs/$name/model.pt --n 256 --len 1024 > $R/runs/$name/eval-1024.txt 2>&1
  echo "STEP $name scored $(date +%H:%M:%S)"
}
gate exp-gate-w code-push23w --halt-regret 4
gate exp-gate-chain code-push23 --halt-regret 4 --p-chain 1
kill $G 2>/dev/null
cd $R
for s in exp-tasks exp-derived exp-sums; do
  sh runs/diag/$s.sh > runs/$s.out 2>&1; echo "SCRIPT $s ended with $? at $(date +%H:%M:%S): $(tail -1 runs/$s.out)"
done
echo "--- queue ended $(date +%H:%M:%S)"
