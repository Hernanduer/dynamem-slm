#!/bin/sh
# v21: v20 carried on for 10,000 steps on the code of 16 November, afternoon (push 22): in chains through names
# of several tokens a pass says its step's first two tokens and points at where the whole step stands in the
# prompt, and the next pass reads that place back (Config.point). The command of v20 without --lean (the loss
# no longer keeps its logits), with the pointer and its gate weighted as the second slot is.
# Usage, from anywhere:
#   sh runs/v21.sh        from runs/v20/model.pt
#   sh runs/v21.sh K      carry on from runs/v21/model.pt at step K (the step stored in runs/v21/optim.pt)
# At the end: runs/v21/hops.txt, eval-1024.txt, and from runs/diag: slots.txt, said.txt, points.txt, hops-point.txt;
# and v20 on the same questions: runs/v20/eval-1024-push22.txt, runs/v20/hops-point.txt.
cd /home/lucas/agents/slm || exit 1
start=${1:-0}
if [ "$start" -gt 0 ]; then from="--resume runs/v21/model.pt --start-step $start"; else from="--resume runs/v20/model.pt"; fi
echo "STEP v21 train from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8)"
echo "--- from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8) ---" >> runs/v21.log
.venv/bin/python train.py --out runs/v21 $from --bf16 --adapt --slot-weight 8 --point 32 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
  --stories data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 10000 --lr 7e-4 --warmup 300 --batch-tokens 24576 \
  >> runs/v21.log 2>&1 || { echo "STEP v21 train FAILED at $(date +%H:%M:%S)"; tail -5 runs/v21.log; exit 1; }
echo "STEP v21 trained at $(date +%H:%M:%S)"
.venv/bin/python hops.py runs/v21/model.pt > runs/v21/hops.txt 2>&1
.venv/bin/python evaluate.py runs/v21/model.pt --n 128 --len 1024 > runs/v21/eval-1024.txt 2>&1
for d in slots said points hops_point; do PYTHONPATH=. .venv/bin/python runs/diag/$d.py runs/v21/model.pt > runs/v21/$(echo $d | tr _ -).txt 2>&1; done
.venv/bin/python evaluate.py runs/v20/model.pt --n 128 --len 1024 > runs/v20/eval-1024-push22.txt 2>&1
PYTHONPATH=. .venv/bin/python runs/diag/hops_point.py runs/v20/model.pt > runs/v20/hops-point.txt 2>&1
echo "STEP v21 scored at $(date +%H:%M:%S)"
