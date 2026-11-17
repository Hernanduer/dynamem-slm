#!/bin/sh
# Step 2 of the plan of 2026-11-16 17:12 (review items 3.1, 3.2): the stop gate's loss weighted by what a stop
# costs (--halt-regret 4), and with that every position with a chain of thought explored (--p-chain 1), against
# the loss as it was. Each is v21 + 2,000 steps of the recipe with stories, from the frozen code of
# runs/diag/code-push23/ (story tokens not forced, their batches ending early, one pass compiled).
# Learning rate 3e-4 and 100 steps of warmup, lower than the 7e-4 of the earlier short tests: a trained model
# carried on (the main session's choice; v21 lost 5 points in its first 1,000 steps at 7e-4).
# Read: runs/NAME/thresholds.txt (each task with the gate deciding against every pass forced, and the passes a
# token costs), runs/NAME/eval-1024.txt, runs/NAME/story-passes.txt, the laps in runs/NAME.log.
R=/home/lucas/agents/slm; C=$R/runs/diag/code-push23; PY=$R/.venv/bin/python
cd $C || exit 1
for name in exp-gate-ctl exp-gate exp-gate-chain; do
  case $name in exp-gate-ctl) how="";; exp-gate) how="--halt-regret 4";; *) how="--halt-regret 4 --p-chain 1";; esac
  echo "STEP $name start $(date +%H:%M:%S)"
  $PY train.py --out $R/runs/$name --resume $R/runs/v21/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
    --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile $how \
    > $R/runs/$name.log 2>&1 || { echo "STEP $name FAILED at $(date +%H:%M:%S)"; tail -5 $R/runs/$name.log; exit 1; }
  echo "STEP $name trained $(date +%H:%M:%S)"
  PYTHONPATH=. $PY -B $R/runs/diag/thresholds.py $R/runs/$name/model.pt 256 > $R/runs/$name/thresholds.txt 2>&1
  PYTHONPATH=. $PY -B $R/runs/diag/story_passes.py $R/runs/$name/model.pt > $R/runs/$name/story-passes.txt 2>&1
  $PY evaluate.py $R/runs/$name/model.pt --n 256 --len 1024 > $R/runs/$name/eval-1024.txt 2>&1
  echo "STEP $name scored $(date +%H:%M:%S)"
done
