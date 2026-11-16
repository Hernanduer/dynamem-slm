#!/bin/sh
# v19-s1: the recipe of v17 once more from scratch, seed 1, on the push-18 tasks (v17 had push 17: without the
# chain on every digit of a variable answer and without deref_alike). Eight passes, 30,000 steps of 24,576
# tokens, half the batches stories, adaptive mix. It measures the spread between two runs of the recipe and
# whether the look-alike lookups are learned from nothing a second time.
# Usage, from anywhere:
#   sh runs/v19-s1.sh        from step 0
#   sh runs/v19-s1.sh K      carry on from runs/v19-s1/model.pt at step K (K = the step stored in runs/v19-s1/optim.pt:
#                         .venv/bin/python -c "import torch; print(torch.load('runs/v19-s1/optim.pt', map_location='cpu')['step'])")
# At the end: runs/v19-s1/hops.txt (chains by depth) and runs/v19-s1/eval-1024.txt (every task, closed-loop).
cd /home/lucas/agents/slm || exit 1
start=${1:-0}
if [ "$start" -gt 0 ]; then from="--resume runs/v19-s1/model.pt --start-step $start"; else from="--words slm/words.txt --in-proj --head 32"; fi
echo "STEP v19-s1 train from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
echo "--- from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8) ---" >> runs/v19-s1.log
.venv/bin/python train.py --out runs/v19-s1 $from --expand 4096 --bf16 --lean \
  --stories data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 30000 --seed 1 --adapt --batch-tokens 24576 \
  >> runs/v19-s1.log 2>&1 || { echo "STEP v19-s1 train FAILED at $(date +%H:%M:%S)"; tail -5 runs/v19-s1.log; exit 1; }
echo "STEP v19-s1 trained at $(date +%H:%M:%S)"
.venv/bin/python hops.py runs/v19-s1/model.pt > runs/v19-s1/hops.txt 2>&1
.venv/bin/python evaluate.py runs/v19-s1/model.pt --n 128 --len 1024 > runs/v19-s1/eval-1024.txt 2>&1
echo "STEP v19-s1 scored at $(date +%H:%M:%S)"
