#!/bin/sh
# 17 November, 14:15: exp-data3 carried on from step 12,000 for 4,000 steps at the full rate learns plain `if` when if, arith
# and order are boosted to 12 (exp-data3-onb: if 76.6 / 66.2%, order 67.8 / 67.6) and does not without (exp-data3-on: 40.3 /
# 42.6, 52.2 / 41.9). So the from-scratch runs are made with that mix: the baseline first, then the three sizes and a
# second seed on the same mix (the size runs on the old mix would be read against a baseline that is being replaced).
# Stops queue-7.sh at its first size run (2 minutes in). Everything from runs/diag/code-data3; 12,000 + 2,000 gate steps each.
#   exp-cmp, exp-cmp-g0            the final data with --boost if=12 arith=12 order=12; against exp-data3, exp-data3-g0
#   exp-size4-mlp / -d / -pre      the same with --mlp 632 / --d 192 / --n-pre 2 --mlp 408
#   exp-cmp-s1                     seed 1
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
MIX="--boost if=12 arith=12 order=12"
cd $R || exit 1
pkill -f 'queue-[7].sh'; pkill -f 'exp-on[e]6.sh exp-size3-mlp'; sleep 2; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-size3-mlp '; sleep 5
[ -d runs/exp-size3-mlp ] && mv runs/exp-size3-mlp runs/exp-size3-mlp.stopped4 && echo "queue-7.sh stopped at its first size run $(date +%H:%M:%S)"
for f in runs/exp-size3-mlp.log runs/exp-size3-mlp.sh.log; do [ -e $f ] && mv $f $f.stopped4; done
run4() {  # name, seed, options of the 12,000 steps
  n=$1; seed=$2; shift 2
  sh runs/diag/exp-one6.sh $n code-data3 36000 $seed - - --stop-at 12000 --words $W $ST $MIX "$@" > runs/$n.sh.log 2>&1
  sh runs/diag/exp-one6.sh $n-g0 code-data3 2000 $seed - ft:$n --lr 3e-4 --warmup 100 $ST $MIX > runs/$n-g0.sh.log 2>&1
  (cd runs/diag/code-data3 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/data1.txt 2>&1)
  (cd runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-code-base.txt 2>&1)
  for t in if arith order; do
    (cd runs/diag/code-data3 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/if_look.py $R/runs/$n-g0/model.pt $t > $R/runs/$n-g0/look-$t.txt 2>&1)
  done
  echo "$n and $n-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
}
run4 exp-cmp 0
echo "exp-cmp scored $(date +%H:%M:%S)"
run4 exp-size4-mlp 0 --mlp 632
run4 exp-size4-d 0 --d 192
run4 exp-size4-pre 0 --n-pre 2 --mlp 408
run4 exp-cmp-s1 1
echo "queue-8 ended $(date +%H:%M:%S)"
