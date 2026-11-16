#!/bin/sh
# v18: v17 (the recipe from scratch, 30,000 steps) carried on for 10,000 more steps on the push-18 tasks
# (every digit of a variable answer thinks the chain; deref_alike). Asks whether more steps bring the
# from-scratch model up to the staged ones, and whether a larger base share teaches `exists` and `sum`,
# which v17 left at 64% and 79% although the mix had them at x5 and x3.6 (their weights are 2 of 160).
# Usage, from anywhere:
#   sh runs/v18.sh        from runs/v17/model.pt
#   sh runs/v18.sh K      carry on from runs/v18/model.pt at step K (the step stored in runs/v18/optim.pt)
# At the end: runs/v18/hops.txt and runs/v18/eval-1024.txt.
cd /home/lucas/agents/slm || exit 1
start=${1:-0}
if [ "$start" -gt 0 ]; then from="--resume runs/v18/model.pt --start-step $start"; else from="--resume runs/v17/model.pt"; fi
echo "STEP v18 train from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
echo "--- from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8) ---" >> runs/v18.log
.venv/bin/python train.py --out runs/v18 $from --bf16 --lean --adapt --boost exists=8 sum=6 \
  --stories data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 10000 --lr 7e-4 --warmup 300 --batch-tokens 24576 \
  >> runs/v18.log 2>&1 || { echo "STEP v18 train FAILED at $(date +%H:%M:%S)"; tail -5 runs/v18.log; exit 1; }
echo "STEP v18 trained at $(date +%H:%M:%S)"
.venv/bin/python hops.py runs/v18/model.pt > runs/v18/hops.txt 2>&1
.venv/bin/python evaluate.py runs/v18/model.pt --n 128 --len 1024 > runs/v18/eval-1024.txt 2>&1
echo "STEP v18 scored at $(date +%H:%M:%S)"
