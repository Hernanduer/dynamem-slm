#!/bin/sh
# 17 November, 12:20: two short tests of why number comparison is not learned from scratch with the new data, put before the size runs.
# (exp-data2-g0 and exp-data3-g0, 14,000 steps: `if` 42% and 37%, arith 49%, var_if 43-44%, all at chance; with the old data `if` was 87%.)
# Waits until queue-4.sh has scored the stage test (exp-stage2, exp-cap-g0), stops it there, then, each 2,000 steps from exp-data3
# with the rate of exp-data3-g0, which is the control (if 37.1 / 41.2%, arith 49.5 / 40.7%, var_if 44.1%):
#   exp-if-boost   --boost if=12 arith=12 : is it the share? (`if` and `arith` are 0.8% of the turns each)
#   exp-if-alone   --boost var_if=0       : is it var_if? (three times as many turns that look like an `if` and cannot be answered yet)
# data1.py on both. Then what queue-4.sh had left: the three size runs and the baseline's second seed, from runs/diag/code-data3.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
cd $R || exit 1
until [ -s runs/exp-stage2/data1.txt ] && ! pgrep -f 'data[1].py' > /dev/null; do sleep 20; done
sleep 5
pkill -f 'queue-[4].sh'; pkill -f 'exp-on[e]6.sh exp-size3-mlp'; sleep 2; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-size3-mlp '; sleep 5
[ -d runs/exp-size3-mlp ] && mv runs/exp-size3-mlp runs/exp-size3-mlp.stopped2 && echo "queue-4.sh stopped at its first size run $(date +%H:%M:%S)"
for f in runs/exp-size3-mlp.log runs/exp-size3-mlp.sh.log; do [ -e $f ] && mv $f $f.stopped2; done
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
echo "queue-5 ended $(date +%H:%M:%S)"
