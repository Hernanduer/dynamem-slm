#!/bin/sh
# v14-s0 carried on locally (RTX 4080) from its last Colab checkpoint, after the Colab runtime stopped
# at about 01:14 on 2026-11-16. Same recipe: from scratch at 8 passes, 30,000 steps, adaptive mix, half stories.
# From step 3,000 on the passages are push 12 (a forward "what does P have?", and the thought before a
# name is the thing asked about, then the name); steps 1-3,000 had push 10.
# --lean keeps it at about 6.6 GB under the card's 11 GB cap. Usage, from the project folder:
#   sh runs/v14-s0.sh START_STEP [CHECKPOINT]
cd /home/lucas/agents/slm || exit 1
start=${1:-2000}
ckpt=${2:-runs/colab/v14-s0/model.pt}
echo "STEP v14-s0 train from step $start of $ckpt at $(date +%H:%M:%S)"
.venv/bin/python train.py --out runs/v14-s0 --resume "$ckpt" --start-step "$start" --expand 4096 --bf16 --lean \
  --stories data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 30000 --seed 0 --adapt --batch-tokens 24576 \
  >> runs/v14-s0.log 2>&1 || { echo "STEP v14-s0 train FAILED at $(date +%H:%M:%S)"; tail -5 runs/v14-s0.log; exit 1; }
echo "STEP v14-s0 trained at $(date +%H:%M:%S)"
.venv/bin/python hops.py runs/v14-s0/model.pt > runs/v14-s0/hops.txt 2>&1
.venv/bin/python evaluate.py runs/v14-s0/model.pt --n 128 --len 1024 > runs/v14-s0/eval-1024.txt 2>&1
echo "STEP v14-s0 scored at $(date +%H:%M:%S)"
