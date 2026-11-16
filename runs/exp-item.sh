#!/bin/sh
# exp-item: a pass says a whole item of a chain of thought (up to SLOTS = 4 tokens, each read from
# its own slot of the state), and the next pass reads the item back (--no-feed: it does not).
# v18 carried on for 2,000 steps, tasks only, --adapt, 12,288 tokens, evaluated every 500: the command
# of exp-ctl, which is its control.
# Usage: sh runs/exp-item.sh CODE NAME [more train.py options]
#   CODE: the folder with the code to run (a copy of the project with the change); NAME: the run's name
R=/home/lucas/agents/slm
cd "$1" || exit 1
name=$2
shift 2
echo "STEP $name train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8), model.py $(md5sum slm/model.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/$name --resume $R/runs/v18/model.pt --bf16 --lean --adapt \
  --steps 2000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 6 --eval-every 500 "$@" \
  > $R/runs/$name.log 2>&1 || { echo "STEP $name FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/$name.log; exit 1; }
echo "STEP $name trained $(date +%H:%M:%S)"
