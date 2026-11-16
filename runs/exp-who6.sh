#!/bin/sh
# exp-who6: does the "who" lookup stay learned on the ordinary mix, and does the rest come back?
# From exp-who5 at step 1,000 (the focus test: who questions 88-97% right, everything else slipped),
# 3,000 steps of 12,288 tokens on the project tree as it is (push-12 passages), tasks only, adaptive mix.
# Usage, from anywhere: sh runs/exp-who6.sh   (waits for exp-look to finish first)
R=/home/lucas/agents/slm
cd $R || exit 1
while pgrep -f '[r]uns/exp-look ' > /dev/null; do sleep 5; done
echo "STEP exp-who6 train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
.venv/bin/python train.py --out runs/exp-who6 --resume runs/exp-who5-step1000/model.pt --bf16 --lean --adapt \
  --steps 3000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 1000 \
  > runs/exp-who6.log 2>&1 || { echo "STEP exp-who6 FAILED $(date +%H:%M:%S)"; tail -5 runs/exp-who6.log; exit 1; }
echo "STEP exp-who6 trained $(date +%H:%M:%S)"
