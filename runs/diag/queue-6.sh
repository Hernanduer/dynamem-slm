#!/bin/sh
# 17 November, 13:08: after queue-4.sh and queue-5.sh were stopped (the token-by-token scoring of exp-stage2 filled the card:
# keys kept for 100 passes of every stream; mended in runs/diag/code-cap2, where a token also goes past the eighth pass only with a thought).
#   evaluate.py of code-cap2 (closed loop too) on exp-stage2 and exp-cap-g0; data1.py on both
#   exp-if-boost (--boost if=12 arith=12) and exp-if-alone (--boost var_if=0): 2,000 steps each from exp-data3, control exp-data3-g0
#   then the three size runs and the baseline's second seed, from runs/diag/code-data3
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
cd $R || exit 1
for n in exp-stage2 exp-cap-g0; do
  (cd runs/diag/code-cap2 && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n/model.pt > $R/runs/exp-stage2/eval-code-cap2.of-$n.txt 2>&1)
  echo "evaluate.py on $n ended $(date +%H:%M:%S)"
done
for n in exp-cap-g0 exp-stage2; do
  (cd runs/diag/code-cap2 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n/model.pt > $R/runs/$n/data1.txt 2>&1)
done
echo "stage test scored again $(date +%H:%M:%S)"
sh runs/diag/exp-one6.sh exp-if-boost code-data3 2000 0 - ft:exp-data3 --lr 3e-4 --warmup 100 --boost if=12 arith=12 $ST > runs/exp-if-boost.sh.log 2>&1
sh runs/diag/exp-one6.sh exp-if-alone code-data3 2000 0 - ft:exp-data3 --lr 3e-4 --warmup 100 --boost var_if=0 $ST > runs/exp-if-alone.sh.log 2>&1
for n in exp-if-boost exp-if-alone; do
  (cd runs/diag/code-data3 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n/model.pt > $R/runs/$n/data1.txt 2>&1)
done
echo "if tests scored $(date +%H:%M:%S)"
run3() {  # name, seed, options of the 12,000 steps (as queue-3.sh)
  n=$1; seed=$2; shift 2
  sh runs/diag/exp-one6.sh $n code-data3 36000 $seed - - --stop-at 12000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
  sh runs/diag/exp-one6.sh $n-g0 code-data3 2000 $seed - ft:$n --lr 3e-4 --warmup 100 $ST > runs/$n-g0.sh.log 2>&1
  (cd runs/diag/code-data3 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/data1.txt 2>&1)
  (cd runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-code-base.txt 2>&1)
  echo "$n and $n-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
}
run3 exp-size3-mlp 0 --mlp 632
run3 exp-size3-d 0 --d 192
run3 exp-size3-pre 0 --n-pre 2 --mlp 408
run3 exp-data3-s1 1
echo "queue-6 ended $(date +%H:%M:%S)"
