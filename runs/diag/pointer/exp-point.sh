#!/bin/sh
# A test run of the pointer code (try26): $1 = name, the rest = options. v20 carried on for 4,000 steps on tasks alone,
# the chains through names of several tokens boosted as in exp-two-b, then scored.
R=/home/lucas/agents/slm; S=/tmp/claude-1000/-home-lucas-agents-slm/f46818a6-2256-4861-90e9-52ce430b3c94/scratchpad
name=$1; shift
cd $S/try26 || exit 1
echo "STEP $name start $(date +%H:%M:%S)"
$R/.venv/bin/python train.py --out $R/runs/$name --resume $R/runs/v20/model.pt --bf16 --adapt --slot-weight 8 --boost chain_multi=12 deref_multi=9 \
  --steps 4000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 6 --eval-every 500 "$@" > $R/runs/$name.log 2>&1 || { echo "STEP $name FAILED"; tail -5 $R/runs/$name.log; exit 1; }
echo "STEP $name trained $(date +%H:%M:%S)"
PYTHONPATH=. $R/.venv/bin/python hops_point.py $R/runs/$name/model.pt > $R/runs/$name/hops-point.txt 2>&1
PYTHONPATH=. $R/.venv/bin/python hops.py $R/runs/$name/model.pt > $R/runs/$name/hops.txt 2>&1
PYTHONPATH=. $R/.venv/bin/python evaluate.py $R/runs/$name/model.pt --n 128 --len 1024 > $R/runs/$name/eval-1024.txt 2>&1
case "$*" in *"--point 0"*) ;; *) PYTHONPATH=. $R/.venv/bin/python points.py $R/runs/$name/model.pt > $R/runs/$name/points.txt 2>&1;; esac
echo "STEP $name scored $(date +%H:%M:%S)"
