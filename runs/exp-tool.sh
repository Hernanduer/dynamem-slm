#!/bin/sh
# exp-tool: push 19 = push 18 plus: a turn that calls a tool can carry thoughts (they were dropped), and two
# tasks use it: `exists` thinks, before its yes or no, what follows the name's first word in the listing
# (a digit or the dot) for every file that starts with it; `cond` thinks whether the word is in the file
# before the word it writes. `exists` was 65-70% in the from-scratch models whatever its share of the turns.
# From v18, tasks only, --adapt with exists at the base weight v18 had (8), 2,000 steps of 12,288 tokens.
# The code is a copy of the project with slm/tasks.py = runs/diag/tasks.push19-candidate.py.
# Usage: sh runs/exp-tool.sh /path/to/the/copy
R=/home/lucas/agents/slm
cd "$1" || exit 1
echo "STEP exp-tool train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-tool --resume $R/runs/v18/model.pt --bf16 --lean --adapt --boost exists=8 \
  --steps 2000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 500 \
  > $R/runs/exp-tool.log 2>&1 || { echo "STEP exp-tool FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-tool.log; exit 1; }
echo "STEP exp-tool trained $(date +%H:%M:%S)"
cd "$1" && $R/.venv/bin/python evaluate.py $R/runs/exp-tool/model.pt --n 128 --len 1024 > $R/runs/exp-tool/eval-1024.txt 2>&1
echo "STEP exp-tool scored $(date +%H:%M:%S)"
