#!/bin/sh
# One 1,000-step run of the v20 recipe from v18, for timing: $1 = code folder, $2 = name, the rest = more options.
R=/home/lucas/agents/slm
cd "$1" || exit 1
name=$2
shift 2
echo "STEP $name start $(date +%H:%M:%S)"
$R/.venv/bin/python train.py --out $R/runs/speed/$name --resume $R/runs/v18/model.pt --bf16 --adapt --slot-weight 8 --boost chain_multi=12 deref_multi=9 \
  --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 1000 --lr 7e-4 --warmup 300 --batch-tokens 24576 --eval-every 100000 "$@" \
  > $R/runs/speed/$name.log 2>&1 || { echo "STEP $name FAILED $(date +%H:%M:%S)"; tail -5 $R/runs/speed/$name.log; }
echo "STEP $name done $(date +%H:%M:%S)"
