#!/bin/sh
# exp-who5: a focus test, not a recipe. Can "who has / who likes" with several candidates be learned at all
# when nearly every turn asks one? In exp-who2 and exp-who3 such questions were 4-5% of the turns and stayed
# at chance. Here passages are nearly the whole mix (--boost passage=2000) and every passage that can asks
# one (44% of them): about ten times the examples.
# Carried on from exp-who3, 4,000 steps of 12,288 tokens.
# The code is a copy of the project with the focus generator (push 12 + one changed branch in t_passage).
# Usage: sh runs/exp-who5.sh /path/to/the/copy
R=/home/lucas/agents/slm
cd "$1" || exit 1
while pgrep -f '[r]uns/exp-who3 ' > /dev/null; do sleep 5; done
echo "STEP exp-who5 train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-who5 --resume $R/runs/exp-who3/model.pt --bf16 --lean \
  --steps 4000 --lr 1e-3 --warmup 200 --boost passage=2000 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 1000 \
  > $R/runs/exp-who5.log 2>&1 || { echo "STEP exp-who5 FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-who5.log; exit 1; }
echo "STEP exp-who5 trained $(date +%H:%M:%S)"
