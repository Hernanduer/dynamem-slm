#!/bin/sh
# The pair code (--product 6): a training step timed against the keys as they are, twice each in turn; what v20's overlay
# holds with the code swapped in untrained; then v20 carried on for 3,000 steps with it (exp-pk6), scored and probed.
R=/home/lucas/agents/slm; S=/tmp/claude-1000/-home-lucas-agents-slm/f46818a6-2256-4861-90e9-52ce430b3c94/scratchpad; O=$R/runs/speed/product
P="--n 12 --facts 100 400 1600 --sets 8 32 64 --sheet 100 400 1600"
echo "STEP pk3 start $(date +%H:%M:%S): $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
: > $O/bench-pairs.log
for turn in 1 2; do
  cd $R && PYTHONPATH=. .venv/bin/python -B $R/runs/speed/push21/bench_step.py --label "keys as they are" --repeat 1 2>&1 | grep p_seq >> $O/bench-pairs.log
  cd $S/try27 && PYTHONPATH=. $R/.venv/bin/python -B $R/runs/speed/push21/bench_step.py --label "6 x 6 pairs" --repeat 1 --resume $S/v20-product6/model.pt 2>&1 | grep p_seq >> $O/bench-pairs.log
done
echo "STEP timed $(date +%H:%M:%S)"
cd $S/try27 && $R/.venv/bin/python probe.py $S/v20-product6/model.pt $P > $O/probe-v20-pairs-untrained.txt 2>&1
echo "STEP probed untrained $(date +%H:%M:%S)"
$R/.venv/bin/python train.py --out $R/runs/exp-pk6 --resume $R/runs/v20/model.pt --bf16 --adapt --slot-weight 8 --boost chain_multi=12 deref_multi=9 \
  --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 3000 --lr 7e-4 --warmup 300 --batch-tokens 24576 --eval-every 500 --product 6 \
  > $R/runs/exp-pk6.log 2>&1 || { echo "STEP exp-pk6 FAILED"; tail -5 $R/runs/exp-pk6.log; exit 1; }
echo "STEP exp-pk6 trained $(date +%H:%M:%S)"
$R/.venv/bin/python evaluate.py $R/runs/exp-pk6/model.pt --n 128 --len 1024 > $R/runs/exp-pk6/eval-1024.txt 2>&1
$R/.venv/bin/python probe.py $R/runs/exp-pk6/model.pt $P > $R/runs/exp-pk6/probe.txt 2>&1
echo "STEP exp-pk6 scored $(date +%H:%M:%S)"
