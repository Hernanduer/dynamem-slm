#!/bin/sh
# exp-focus: can the slots after the first be learned at all? In exp-item, 2,000 steps on the ordinary mix
# left slots 1-3 at 5-7% (slot 0: 97%): multi-token items are about one thought token in six.
# Here chain_multi and deref_multi are most of the mix. A focus test, not a recipe.
# Usage: sh runs/exp-focus.sh CODE NAME FROM [more train.py options]
R=/home/lucas/agents/slm
cd "$1" || exit 1
name=$2
from=$3
shift 3
echo "STEP $name train start $(date +%H:%M:%S), tasks.py $(md5sum slm/tasks.py | cut -c1-8), model.py $(md5sum slm/model.py | cut -c1-8)"
$R/.venv/bin/python train.py --out $R/runs/$name --resume $from --bf16 --lean \
  --steps 2000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 6 --eval-every 500 --boost chain_multi=300 deref_multi=300 "$@" \
  > $R/runs/$name.log 2>&1 || { echo "STEP $name FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/$name.log; exit 1; }
echo "STEP $name trained $(date +%H:%M:%S)"
