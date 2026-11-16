#!/bin/sh
# v17: the whole recipe from scratch in one run, on the generator of 16 November (passage questions that
# have to be told apart are tasks of their own: who, color, where). Eight passes, 30,000 steps of 24,576
# tokens, half the batches stories, adaptive mix. The command of v14-s0 (which ran 3,000 steps on older
# passages and was given up), plus --lean to stay under the card's 11 GB cap.
# Usage, from anywhere:
#   sh runs/v17.sh        from step 0
#   sh runs/v17.sh K      carry on from runs/v17/model.pt at step K (K = the step stored in runs/v17/optim.pt:
#                         .venv/bin/python -c "import torch; print(torch.load('runs/v17/optim.pt', map_location='cpu')['step'])")
# At the end: runs/v17/hops.txt (chains by depth) and runs/v17/eval-1024.txt (every task, closed-loop).
cd /home/lucas/agents/slm || exit 1
start=${1:-0}
if [ "$start" -gt 0 ]; then from="--resume runs/v17/model.pt --start-step $start"; else from="--words slm/words.txt --in-proj --head 32"; fi
echo "STEP v17 train from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
echo "--- from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8) ---" >> runs/v17.log
.venv/bin/python train.py --out runs/v17 $from --expand 4096 --bf16 --lean \
  --stories data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 30000 --seed 0 --adapt --batch-tokens 24576 \
  >> runs/v17.log 2>&1 || { echo "STEP v17 train FAILED at $(date +%H:%M:%S)"; tail -5 runs/v17.log; exit 1; }
echo "STEP v17 trained at $(date +%H:%M:%S)"
.venv/bin/python hops.py runs/v17/model.pt > runs/v17/hops.txt 2>&1
.venv/bin/python evaluate.py runs/v17/model.pt --n 128 --len 1024 > runs/v17/eval-1024.txt 2>&1
echo "STEP v17 scored at $(date +%H:%M:%S)"
