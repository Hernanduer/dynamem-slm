#!/bin/sh
# exp-deref: push 18 = push 17 plus: every digit of a variable question's answer has the chain as its
# thoughts (was: the first digit only), and a task deref_alike asks only questions where another number
# starts with the same digit as the answer (h=51 and l=56). In v16 15 of 16 misses of deref and
# deref_multi were the second digit of such a rival.
# From v17, tasks only, --adapt, 2,000 steps of 12,288 tokens, evaluated every 500.
# The code is a copy of the project with slm/tasks.py = runs/diag/tasks.push18-candidate.py.
# Usage: sh runs/exp-deref.sh /path/to/the/copy
R=/home/lucas/agents/slm
cd "$1" || exit 1
echo "STEP exp-deref train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-deref --resume $R/runs/v17/model.pt --bf16 --lean --adapt \
  --steps 2000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 500 \
  > $R/runs/exp-deref.log 2>&1 || { echo "STEP exp-deref FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-deref.log; exit 1; }
echo "STEP exp-deref trained $(date +%H:%M:%S)"
