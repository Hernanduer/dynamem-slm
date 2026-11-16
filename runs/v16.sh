#!/bin/sh
# v16: the v15 line with the "who" lookup in it, brought back to the full recipe.
#   v15 -> exp-who3 (6,000 steps of 12,288, push-12 passages, tasks only, passage=50)
#       -> exp-who5 to step 1,000 (the focus phase: nearly every turn a passage, every passage that can
#          asking a several-candidate "who")
#       -> exp-who6 (3,000 steps of 12,288 on the ordinary mix, tasks only, --adapt)
#       -> this: 5,000 steps of 24,576, half the batches stories, --adapt, then hops.py and evaluate.py.
# Usage, from anywhere: sh runs/v16.sh
cd /home/lucas/agents/slm || exit 1
echo "STEP v16 train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
.venv/bin/python train.py --out runs/v16 --resume runs/exp-who6/model.pt --bf16 --lean --adapt \
  --stories data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 5000 --lr 7e-4 --warmup 300 --batch-tokens 24576 \
  > runs/v16.log 2>&1 || { echo "STEP v16 FAILED $(date +%H:%M:%S)"; tail -5 runs/v16.log; exit 1; }
echo "STEP v16 trained $(date +%H:%M:%S)"
.venv/bin/python hops.py runs/v16/model.pt > runs/v16/hops.txt 2>&1
.venv/bin/python evaluate.py runs/v16/model.pt --n 128 --len 1024 > runs/v16/eval-1024.txt 2>&1
echo "STEP v16 scored $(date +%H:%M:%S)"
