#!/bin/sh
# exp-ctl: the control for exp-item. v18 carried on for 2,000 steps on the tasks as they are (push 18:
# a pass per thought token, nothing read back), tasks only, --adapt, 12,288 tokens, evaluated every 500.
# Usage: sh runs/exp-ctl.sh [CODE]     CODE: the folder with the code to run (default: the project)
R=/home/lucas/agents/slm
cd "${1:-$R}" || exit 1
echo "STEP exp-ctl train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-ctl --resume $R/runs/v18/model.pt --bf16 --lean --adapt \
  --steps 2000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 6 --eval-every 500 \
  > $R/runs/exp-ctl.log 2>&1 || { echo "STEP exp-ctl FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-ctl.log; exit 1; }
echo "STEP exp-ctl trained $(date +%H:%M:%S)"
