#!/bin/sh
# exp-who3: does "who has / who likes" with several candidates become learnable with the push-12 passages?
# (a forward "what does P have?", and the thought before a name is the thing asked about, then the name).
# From v15, tasks only, passages boosted, the same number of tokens as exp-who2 (3,000 steps of 24,576)
# in half-size batches so that it fits beside v14-s0 on the local card.
# The code is a copy of the project with the push-12 generator: slm/tasks.py = runs/diag/tasks.push12.py.
# Usage: sh runs/exp-who3.sh /path/to/the/copy
R=/home/lucas/agents/slm
cd "$1" || exit 1
echo "STEP exp-who3 train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-who3 --resume $R/runs/colab/v15/model.pt --bf16 --lean \
  --steps 6000 --lr 1e-3 --warmup 200 --boost passage=50 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 2000 \
  > $R/runs/exp-who3.log 2>&1 || { echo "STEP exp-who3 FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-who3.log; exit 1; }
echo "STEP exp-who3 trained $(date +%H:%M:%S)"
