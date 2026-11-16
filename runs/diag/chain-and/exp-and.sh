#!/bin/sh
# A test of the task with two-thing rules (try28: push 22 + chain_and). $1 = and | ctl.
#   and: v21 carried on for 4,000 steps on tasks alone from try28, the new task at 30 in the mix -> runs/exp-and
#   ctl: the same from the project's code, which has no such task                                 -> runs/exp-and-ctl
# Each is then scored on the project's questions (eval-1024.txt), on try28's, which include the new task
# (eval-1024-and.txt), and on the new task by kind of question (hops-and.txt, said-and.txt).
R=/home/lucas/agents/slm; S=/tmp/claude-1000/-home-lucas-agents-slm/f46818a6-2256-4861-90e9-52ce430b3c94/scratchpad
if [ "$1" = and ]; then name=exp-and; code=$S/try28; boost="chain_and=30"; else name=exp-and-ctl; code=$R; boost=""; fi
cd $code || exit 1
echo "STEP $name start $(date +%H:%M:%S)"
$R/.venv/bin/python train.py --out $R/runs/$name --resume $R/runs/v21/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 \
  --boost chain_multi=12 deref_multi=9 $boost --steps 4000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 6 --eval-every 500 \
  > $R/runs/$name.log 2>&1 || { echo "STEP $name FAILED"; tail -5 $R/runs/$name.log; exit 1; }
echo "STEP $name trained $(date +%H:%M:%S)"
cd $R && .venv/bin/python evaluate.py runs/$name/model.pt --n 128 --len 1024 > runs/$name/eval-1024.txt 2>&1
cd $S/try28 && $R/.venv/bin/python evaluate.py $R/runs/$name/model.pt --n 128 --len 1024 > $R/runs/$name/eval-1024-and.txt 2>&1
PYTHONPATH=. $R/.venv/bin/python runs/diag/hops_and.py $R/runs/$name/model.pt > $R/runs/$name/hops-and.txt 2>&1
PYTHONPATH=. $R/.venv/bin/python runs/diag/said.py $R/runs/$name/model.pt > $R/runs/$name/said-and.txt 2>&1
echo "STEP $name scored $(date +%H:%M:%S)"
