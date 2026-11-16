#!/bin/sh
# exp-isit: push 17 = push 16 plus one line: "is the ball red?" thinks the thing and then the colour
# (was: the colour alone). In exp-apart "what color is the ball?" after "Tom has a red ball." went to
# 98-100% while this yes / no stayed at chance for "no" (53-63%) and 78-86% for "yes".
# From exp-apart at step 2,000, tasks only, --adapt, 2,000 steps of 12,288 tokens, evaluated every 500.
# Usage: sh runs/exp-isit.sh /path/to/the/copy
R=/home/lucas/agents/slm
cd "$1" || exit 1
echo "STEP exp-isit train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-isit --resume $R/runs/exp-apart-step2000/model.pt --bf16 --lean --adapt \
  --steps 2000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 500 \
  > $R/runs/exp-isit.log 2>&1 || { echo "STEP exp-isit FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-isit.log; exit 1; }
echo "STEP exp-isit trained $(date +%H:%M:%S)"
