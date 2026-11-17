#!/bin/sh
# Step 4 of the plan of 2026-11-16 17:12: second things of a two-premise rule that are not said outright but
# follow from something that is (`both` with DERIVED = 0.35; chain: the second thing named, what it follows
# from named, the second thing again, then the rule). exp-derived: the model of exp-tasks + 2,000 steps on that
# task file (frozen: runs/diag/code-push24-derived/); exp-derived-ctl: the same steps on the task file of
# push 24 (runs/diag/code-push24/). Both scored on questions with derived second things.
# Waits for exp-tasks: one training at a time.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; D=$R/runs/diag/code-push24-derived
while pgrep -f 'diag/exp-task[s].sh' > /dev/null; do sleep 10; done
test -s $R/runs/exp-tasks/model.pt || { echo "no runs/exp-tasks/model.pt: exp-tasks did not finish"; exit 1; }
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-derived'; break; }; done) & G=$!
for name in exp-derived exp-derived-ctl; do
  if [ $name = exp-derived ]; then C=$D; else C=$R/runs/diag/code-push24; fi
  cd $C || exit 1
  echo "STEP $name start $(date +%H:%M:%S)"
  $PY train.py --out $R/runs/$name --resume $R/runs/exp-tasks/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
    --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile \
    > $R/runs/$name.log 2>&1 || { echo "STEP $name FAILED at $(date +%H:%M:%S)"; tail -5 $R/runs/$name.log; kill $G 2>/dev/null; exit 1; }
  echo "STEP $name trained $(date +%H:%M:%S)"
  cd $D
  PYTHONPATH=. $PY -B $R/runs/diag/hops_and.py $R/runs/$name/model.pt > $R/runs/$name/hops-and-derived.txt 2>&1
  PYTHONPATH=. $PY -B $R/runs/diag/steps_and.py $R/runs/$name/model.pt > $R/runs/$name/steps-and-derived.txt 2>&1
  cd $R/runs/diag/code-push24
  PYTHONPATH=. $PY -B $R/runs/diag/thresholds.py $R/runs/$name/model.pt 256 > $R/runs/$name/thresholds-push24.txt 2>&1
  PYTHONPATH=. $PY -B $R/runs/diag/by_prompt.py $R/runs/$name/model.pt 512 > $R/runs/$name/by-prompt-push24.txt 2>&1
  echo "STEP $name scored $(date +%H:%M:%S)"
done
cd $D && PYTHONPATH=. $PY -B $R/runs/diag/hops_and.py $R/runs/exp-tasks/model.pt > $R/runs/exp-tasks/hops-and-derived.txt 2>&1
kill $G 2>/dev/null
echo "STEP exp-derived done $(date +%H:%M:%S)"
