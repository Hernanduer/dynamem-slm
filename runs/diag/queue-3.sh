#!/bin/sh
# 17 November, 10:27: takes over from queue-2.sh once exp-data2 (the data before the last four fixes) is scored.
# Everything here is on the final data (runs/diag/code-data3 = the tree of 10:23, plus --d and --n-pre in the copy's train.py):
#   exp-data3       the final data from scratch as the tree builds it (kv-heads 2, 945,294 weights): the baseline of what follows
#   exp-size3-mlp   --mlp 632 (1,074,318)      exp-size3-d  --d 192 (1,077,990)      exp-size3-pre  --n-pre 2 --mlp 408 (1,071,966)
#   exp-data3-s1    the baseline again with seed 1: what two seeds differ by at this length, on this data
# Each: 12,000 steps of the 36,000 schedule, then 2,000 gate steps (-g0), 4,096 words, scored by exp-one6.sh and runs/diag/data1.py.
# (queue-2.sh's size runs were on the old data, runs/diag/code-size1: not run.)
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
cd $R || exit 1
until [ -s runs/exp-data2-g0/eval-code-base.txt ]; do sleep 20; done
sleep 5
pkill -f 'queue-[2].sh'; pkill -f 'exp-on[e]5.sh exp-size-mlp'; sleep 2; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-size-mlp '; sleep 5
[ -d runs/exp-size-mlp ] && mv runs/exp-size-mlp runs/exp-size-mlp.stopped && echo "queue-2.sh stopped at its first size run $(date +%H:%M:%S)"
run3() {  # name, seed, options of the 12,000 steps
  n=$1; seed=$2; shift 2
  sh runs/diag/exp-one6.sh $n code-data3 36000 $seed - - --stop-at 12000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
  sh runs/diag/exp-one6.sh $n-g0 code-data3 2000 $seed - ft:$n --lr 3e-4 --warmup 100 $ST > runs/$n-g0.sh.log 2>&1
  (cd runs/diag/code-data3 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/data1.txt 2>&1)
  (cd runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-code-base.txt 2>&1)
  echo "$n and $n-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
}
run3 exp-data3 0
run3 exp-size3-mlp 0 --mlp 632
run3 exp-size3-d 0 --d 192
run3 exp-size3-pre 0 --n-pre 2 --mlp 408
run3 exp-data3-s1 1
echo "queue-3 ended $(date +%H:%M:%S)"
