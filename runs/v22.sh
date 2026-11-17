#!/bin/sh
# v22: v21 carried on for 10,000 steps on the code of 16 November, evening (push 25), frozen as
# runs/diag/code-v22/ when the run starts:
#   - word lists opened (World.open): half the time a question takes its atoms, ranked names and variables from
#     the whole vocabulary and a passage its people, things and places from the names and things of the story
#     corpus (slm/pools.txt); one word in eight is held out, for the test of what transfers (runs/diag/held_words.py)
#   - order comparisons as a task of their own on long orders, a yes and a no the same number of steps (bigger)
#   - rows of their own for add, sub, mul and sort
#   - the stop gate's loss weighted by what a stop costs (--halt-regret, the form chosen from exp-gate, -w, -ww)
#   - story tokens not forced through every pass, their batches ended early, one loop pass compiled
# Learning rate 3e-4 with 100 steps of warmup, as in the 2,000-step tests of the evening (v21 itself ran at 7e-4
# and lost 5 points in its first 1,000 steps).
# Usage, from anywhere:
#   sh runs/v22.sh        from runs/v21/model.pt
#   sh runs/v22.sh K      carry on from runs/v22/model.pt at step K (the step stored in runs/v22/optim.pt)
# At the end, in runs/v22/: eval-1024.txt, held-words.txt, thresholds.txt, by-prompt.txt, said.txt, hops.txt,
# story-passes.txt, passes-where.txt; and v21 on the same questions: runs/v21/*-v22.txt.
R=/home/lucas/agents/slm; C=$R/runs/diag/code-v22; PY=$R/.venv/bin/python
GATE="--halt-regret 4"
cd $C || exit 1
start=${1:-0}
if [ "$start" -gt 0 ]; then from="--resume $R/runs/v22/model.pt --start-step $start"; else from="--resume $R/runs/v21/model.pt"; fi
tries=0
while :; do  # the machine is shared: a run the memory guard stops carries on from its last checkpoint once memory is back
  (while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/v22'; break; }; done) & G=$!
  echo "STEP v22 train from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8), model.py $(md5sum slm/model.py | cut -c1-8)"
  echo "--- from step $start at $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8) ---" >> $R/runs/v22.log
  $PY train.py --out $R/runs/v22 $from --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
    --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 10000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --compile $GATE \
    >> $R/runs/v22.log 2>&1 && { kill $G 2>/dev/null; break; }
  kill $G 2>/dev/null
  tries=$((tries + 1))
  echo "STEP v22 train stopped at $(date +%H:%M:%S) (try $tries): $(tail -1 $R/runs/v22.log | cut -c1-120)"
  [ $tries -ge 6 ] && { echo "STEP v22 train FAILED at $(date +%H:%M:%S)"; exit 1; }
  while [ "$(free -m | awk 'NR==2{print $7}')" -lt 3500 ]; do sleep 20; done
  start=$($PY -c "import torch; print(torch.load('$R/runs/v22/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0  # no checkpoint yet: from v21 again
  if [ "$start" -gt 0 ]; then from="--resume $R/runs/v22/model.pt --start-step $start"; else from="--resume $R/runs/v21/model.pt"; fi
done
echo "STEP v22 trained at $(date +%H:%M:%S)"
$PY evaluate.py $R/runs/v22/model.pt --n 256 --len 1024 > $R/runs/v22/eval-1024.txt 2>&1
PYTHONPATH=. $PY -B $R/runs/diag/held_words.py $R/runs/v22/model.pt 192 all > $R/runs/v22/held-words.txt 2>&1
echo "STEP v22 scored (eval, held-out words) at $(date +%H:%M:%S)"
PYTHONPATH=. $PY -B $R/runs/diag/held_words.py $R/runs/v21/model.pt 192 all > $R/runs/v21/held-words-v22.txt 2>&1
$PY evaluate.py $R/runs/v21/model.pt --n 256 --len 1024 > $R/runs/v21/eval-1024-v22.txt 2>&1
for d in thresholds by_prompt said story_passes passes_where; do
  PYTHONPATH=. $PY -B $R/runs/diag/$d.py $R/runs/v22/model.pt > $R/runs/v22/$(echo $d | tr _ -).txt 2>&1
done
$PY hops.py $R/runs/v22/model.pt > $R/runs/v22/hops.txt 2>&1
PYTHONPATH=. $PY -B $R/runs/diag/by_prompt.py $R/runs/v21/model.pt > $R/runs/v21/by-prompt-v22.txt 2>&1
echo "STEP v22 scored at $(date +%H:%M:%S)"
