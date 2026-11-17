#!/bin/sh
# Step 3 of the plan of 2026-11-16 17:12: the task file of push 24 (D039: order comparisons on long orders as the
# task `bigger`; rows for add, sub, mul and sort; `exists` thinking after the listing and pointing into it), as
# v21 + 2,000 steps of exactly the recipe of exp-gate-ctl, which is its control (same steps on the task file before).
# From the frozen code runs/diag/code-push24/. Waits for the gate experiments: one training at a time.
# Then scores the new model, its control and v21 on the new questions (files *-push24.txt beside each model).
R=/home/lucas/agents/slm; C=$R/runs/diag/code-push24; PY=$R/.venv/bin/python; O=$R/runs/speed/push23
cd $C || exit 1
while pgrep -f 'push23/step[2].sh' > /dev/null; do sleep 10; done
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-tasks'; break; }; done) & G=$!
echo "STEP exp-tasks start $(date +%H:%M:%S)"
$PY train.py --out $R/runs/exp-tasks --resume $R/runs/v21/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
  --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile \
  > $R/runs/exp-tasks.log 2>&1 || { echo "STEP exp-tasks FAILED at $(date +%H:%M:%S)"; tail -5 $R/runs/exp-tasks.log; kill $G 2>/dev/null; exit 1; }
echo "STEP exp-tasks trained $(date +%H:%M:%S)"
for m in exp-tasks exp-gate-ctl v21; do
  PYTHONPATH=. $PY -B $R/runs/diag/by_prompt.py $R/runs/$m/model.pt 512 > $R/runs/$m/by-prompt-push24.txt 2>&1
  PYTHONPATH=. $PY -B $R/runs/diag/thresholds.py $R/runs/$m/model.pt 256 > $R/runs/$m/thresholds-push24.txt 2>&1
  PYTHONPATH=. $PY -B $R/runs/diag/said.py $R/runs/$m/model.pt 256 > $R/runs/$m/said-push24.txt 2>&1
  echo "STEP $m scored on the new questions $(date +%H:%M:%S)"
done
$PY evaluate.py $R/runs/exp-tasks/model.pt --n 256 --len 1024 > $R/runs/exp-tasks/eval-1024.txt 2>&1
kill $G 2>/dev/null
echo "STEP exp-tasks done $(date +%H:%M:%S)"
