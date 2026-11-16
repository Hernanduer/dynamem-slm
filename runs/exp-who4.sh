#!/bin/sh
# exp-who4: push-13 passages. The first thought of "who has the X?" is the X's colour, which can only be
# read at the X in the passage (models looked at the names instead and picked one); then the name.
# Carried on from exp-who3 (push 12: it already answers "what does P have?", so the owner is written at
# the thing), tasks only, passages boosted, 4,000 steps of 12,288 tokens.
# The code is a copy of the project with slm/tasks.py = runs/diag/tasks.push13.py.
# Usage: sh runs/exp-who4.sh /path/to/the/copy
R=/home/lucas/agents/slm
cd "$1" || exit 1
while pgrep -f '[r]uns/exp-who3 ' > /dev/null; do sleep 5; done
echo "STEP exp-who4 train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-who4 --resume $R/runs/exp-who3/model.pt --bf16 --lean \
  --steps 4000 --lr 1e-3 --warmup 200 --boost passage=50 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 2000 \
  > $R/runs/exp-who4.log 2>&1 || { echo "STEP exp-who4 FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-who4.log; exit 1; }
echo "STEP exp-who4 trained $(date +%H:%M:%S)"
