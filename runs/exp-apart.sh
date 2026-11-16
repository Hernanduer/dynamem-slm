#!/bin/sh
# exp-apart: do the two other look-alike lookups get learned as tasks of their own (push 16)?
#   color  "what color is the ball?" after "Tom has a red ball." with another colour in the passage
#          (v16: right 100 / 86 / 50% with 1 / 2 / 3+ candidates); its thought is now the thing
#   where  "where is the cow?" when two places start with the same word (v16: 47% right, and 100%
#          when no other place starts alike)
# From v16 (which has the "who" lookup), tasks only, --adapt, 3,000 steps of 12,288 tokens, evaluated
# every 500 steps. The code is a copy of the project with slm/tasks.py = runs/diag/tasks.push16.py and
# evaluate.py = runs/diag/evaluate.push16.py. Waits for exp-who7 to finish.
# Usage: sh runs/exp-apart.sh /path/to/the/copy
R=/home/lucas/agents/slm
cd "$1" || exit 1
while pgrep -f '[r]uns/exp-who7 ' > /dev/null; do sleep 5; done
echo "STEP exp-apart train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-apart --resume $R/runs/v16/model.pt --bf16 --lean --adapt \
  --steps 3000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 500 \
  > $R/runs/exp-apart.log 2>&1 || { echo "STEP exp-apart FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-apart.log; exit 1; }
echo "STEP exp-apart trained $(date +%H:%M:%S)"
