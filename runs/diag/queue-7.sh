#!/bin/sh
# 17 November, 13:40: number comparison is not learned from scratch with the new data (if 37-42%, arith and order at chance in
# exp-data2-g0 and exp-data3-g0), and two fine-tunes of 2,000 steps at a seventh of the main rate did not move it (exp-if-boost,
# exp-if-alone). A fine-tune is a weak instrument for a skill that has to start. So: exp-data3 carried on from step 12,000 on
# its own schedule (36,000 steps laid out, rate about 1.5e-3), 4,000 steps each:
#   exp-data3-onb  --boost if=12 arith=12 order=12   : does a large share start it at the full rate?
#   exp-data3-on   no change                          : the control, and "is it only late?"
# Scored by data1.py and if_look.py (what the model says on plain `if`, pass by pass). Stops queue-6.sh at its first size run
# (6 minutes in), then runs what it had left: the three size runs and the baseline's second seed, from runs/diag/code-data3.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
cd $R || exit 1
pkill -f 'queue-[6].sh'; pkill -f 'exp-on[e]6.sh exp-size3-mlp'; sleep 2; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-size3-mlp '; sleep 5
[ -d runs/exp-size3-mlp ] && mv runs/exp-size3-mlp runs/exp-size3-mlp.stopped3 && echo "queue-6.sh stopped at its first size run $(date +%H:%M:%S)"
for f in runs/exp-size3-mlp.log runs/exp-size3-mlp.sh.log; do [ -e $f ] && mv $f $f.stopped3; done
on() {  # name, options: exp-data3 carried on to step 16,000
  n=$1; shift
  sh runs/diag/exp-one6.sh $n code-data3 36000 0 - exp-data3 --stop-at 16000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
  (cd runs/diag/code-data3 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n/model.pt > $R/runs/$n/data1.txt 2>&1)
  for t in if arith order; do
    (cd runs/diag/code-data3 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/if_look.py $R/runs/$n/model.pt $t > $R/runs/$n/look-$t.txt 2>&1)
  done
  echo "$n ended $(date +%H:%M:%S): $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
}
on exp-data3-onb --boost if=12 arith=12 order=12
on exp-data3-on
echo "carried-on tests scored $(date +%H:%M:%S)"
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
echo "queue-7 ended $(date +%H:%M:%S)"
