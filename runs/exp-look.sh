#!/bin/sh
# exp-look: a test of telling the model where to look. On a "who" question with the push-12 passages the
# loss asks one head of the second pass (the one that already looks there most) to look at the thing asked
# about in the passage, where who has it or likes it is written (--look 0.3). Nothing else differs from
# exp-who3, which this carries on from: tasks only, passages boosted, 4,000 steps of 12,288 tokens.
# The code is a copy of the project with runs/diag/look/{model.py,train.py,tasks.py} in place
# (model.py and train.py changed for the test only: marked TEST in the source).
# Usage: sh runs/exp-look.sh /path/to/the/copy
R=/home/lucas/agents/slm
cd "$1" || exit 1
echo "STEP exp-look train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8), model.py $(md5sum slm/model.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/exp-look --resume $R/runs/exp-who3/model.pt --bf16 --lean --look 0.3 \
  --steps 4000 --lr 1e-3 --warmup 200 --boost passage=50 --batch-tokens 12288 --gpu-gb 4.5 --eval-every 1000 \
  > $R/runs/exp-look.log 2>&1 || { echo "STEP exp-look FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/exp-look.log; exit 1; }
echo "STEP exp-look trained $(date +%H:%M:%S)"
