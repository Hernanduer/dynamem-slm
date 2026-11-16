#!/bin/sh
# exp-who7: does the several-candidate "who" get learned without a hand-made focus phase, once it is a task
# of its own (push 14) and the adaptive mix can raise its share (x5 = 22% of the turns while it is wrong)?
# From exp-who3 (push-12 passages, "who" at chance, the rest fine), tasks only, --adapt, 4,000 steps of
# 12,288 tokens, evaluated every 500 steps (the "mix:" lines show what the mix does).
# The code is a copy of the project with slm/tasks.py = runs/diag/tasks.push14.py and
# evaluate.py = runs/diag/evaluate.push14.py. Waits for v16 to finish (one run at a time on the card).
# Usage: sh runs/exp-who7.sh /path/to/the/copy
R=/home/lucas/agents/slm
cd "$1" || exit 1
while pgrep -f '[r]uns/v16' > /dev/null; do sleep 10; done
echo "STEP exp-who7 train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-who7 --resume $R/runs/exp-who3/model.pt --bf16 --lean --adapt \
  --steps 4000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 500 \
  > $R/runs/exp-who7.log 2>&1 || { echo "STEP exp-who7 FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-who7.log; exit 1; }
echo "STEP exp-who7 trained $(date +%H:%M:%S)"
