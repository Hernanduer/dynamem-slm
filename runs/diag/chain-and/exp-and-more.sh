#!/bin/sh
# Does more training close what 4,000 steps left open on the two-thing rules? exp-and carried on in two stages of
# 4,000 steps (same recipe, from try28), scored on the new task after each: runs/exp-and-2 (8,000 in all), runs/exp-and-3 (12,000).
R=/home/lucas/agents/slm; S=/tmp/claude-1000/-home-lucas-agents-slm/f46818a6-2256-4861-90e9-52ce430b3c94/scratchpad
cd $S/try28 || exit 1
from=exp-and
for name in exp-and-2 exp-and-3; do
  echo "STEP $name start $(date +%H:%M:%S)"
  $R/.venv/bin/python train.py --out $R/runs/$name --resume $R/runs/$from/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 \
    --boost chain_multi=12 deref_multi=9 chain_and=30 --steps 4000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 6 --eval-every 1000 \
    > $R/runs/$name.log 2>&1 || { echo "STEP $name FAILED"; tail -5 $R/runs/$name.log; exit 1; }
  PYTHONPATH=. $R/.venv/bin/python runs/diag/hops_and.py $R/runs/$name/model.pt > $R/runs/$name/hops-and.txt 2>&1
  PYTHONPATH=. $R/.venv/bin/python runs/diag/steps_and.py $R/runs/$name/model.pt > $R/runs/$name/steps-and.txt 2>&1
  echo "STEP $name scored $(date +%H:%M:%S): $(sed -n 2p $R/runs/$name/hops-and.txt)"
  from=$name
done
cd $R && .venv/bin/python evaluate.py runs/exp-and-3/model.pt --n 128 --len 1024 > runs/exp-and-3/eval-1024.txt 2>&1
echo "STEP more training done $(date +%H:%M:%S)"
