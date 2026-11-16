#!/bin/sh
# v20: v18 carried on for 10,000 steps on the layout of 16 November, late morning: a pass says a step of
# a chain of thought as up to two tokens and the next pass reads them back (SLOTS = 2, Config.feed).
# The command of v18 (stories in half the batches, adaptive mix) with what taught the second slot in
# runs/exp-two: its loss weighted 8 times and the two multi-token chain tasks at three times their share.
# Usage, from anywhere:
#   sh runs/v20.sh        from runs/v18/model.pt
#   sh runs/v20.sh K      carry on from runs/v20/model.pt at step K (the step stored in runs/v20/optim.pt)
# At the end: runs/v20/hops.txt, eval-1024.txt, and from runs/diag: slots.txt, said.txt, hops-range.txt.
cd /home/lucas/agents/slm || exit 1
start=${1:-0}
if [ "$start" -gt 0 ]; then from="--resume runs/v20/model.pt --start-step $start"; else from="--resume runs/v18/model.pt"; fi
echo "STEP v20 train from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
echo "--- from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8) ---" >> runs/v20.log
.venv/bin/python train.py --out runs/v20 $from --bf16 --lean --adapt --slot-weight 8 --boost chain_multi=12 deref_multi=9 \
  --stories data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 10000 --lr 7e-4 --warmup 300 --batch-tokens 24576 \
  >> runs/v20.log 2>&1 || { echo "STEP v20 train FAILED at $(date +%H:%M:%S)"; tail -5 runs/v20.log; exit 1; }
echo "STEP v20 trained at $(date +%H:%M:%S)"
.venv/bin/python hops.py runs/v20/model.pt > runs/v20/hops.txt 2>&1
.venv/bin/python evaluate.py runs/v20/model.pt --n 128 --len 1024 > runs/v20/eval-1024.txt 2>&1
for d in slots said hops_range; do PYTHONPATH=. .venv/bin/python runs/diag/$d.py runs/v20/model.pt > runs/v20/$(echo $d | tr _ -).txt 2>&1; done
echo "STEP v20 scored at $(date +%H:%M:%S)"
