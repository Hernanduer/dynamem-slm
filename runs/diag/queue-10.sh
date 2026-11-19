#!/bin/sh
# 17 November, 14:50. The comparison as a step of thought (runs/diag/code-data4) works for plain `if`: exp-data3-ont if 91.9 /
# 91.2% against exp-data3-onb's 76.6 / 66.2, a word that is not in the question 0.3% of the answers against 9.9%, everything
# 78.2 against 75.0. var_if is still at chance (46.4 against 42.6): comparing a number that came from a thought with the one
# in the question is a skill of its own, and plain comparison needed a large share at the full rate to start.
#   1. exp-data3-onv: exp-data3 carried on from step 12,000, 4,000 steps, code-data4, --boost if=12 arith=12 order=12 var_if=24
#      (var_if four times its standing boost). Control: exp-data3-ont.
#   2. The from-scratch list, from code-data4 with --boost if=12 arith=12 order=12, and var_if=24 too if (1) brought var_if to
#      60% or more (the control has 46.4%): exp-cmp / exp-cmp-g0 (against exp-data3 / exp-data3-g0), exp-size4-mlp / -d / -pre,
#      exp-cmp-s1. 12,000 + 2,000 gate steps each.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=code-data4
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
MIX="--boost if=12 arith=12 order=12"
cd $R || exit 1
look() {  # run, tasks...
  n=$1; shift
  for t in "$@"; do
    (cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/if_look.py $R/runs/$n/model.pt $t > $R/runs/$n/look-$t.txt 2>&1)
  done
}
n=exp-data3-onv
sh runs/diag/exp-one6.sh $n $C 36000 0 - exp-data3 --stop-at 16000 --words $W $ST $MIX var_if=24 > runs/$n.sh.log 2>&1
(cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n/model.pt > $R/runs/$n/data1.txt 2>&1)
look $n if var_if
v=$(grep -A1 "^ var_if" runs/$n/data1.txt | grep "every question" | grep -o "[0-9.]*%" | head -1 | tr -d %)
[ "${v%.*}" -ge 60 ] 2>/dev/null && MIX="$MIX var_if=24"
echo "var_if share test scored $(date +%H:%M:%S): var_if $v% (control 46.4%); the from-scratch runs use: $MIX"
run4() {  # name, seed, options of the 12,000 steps
  n=$1; seed=$2; shift 2
  sh runs/diag/exp-one6.sh $n $C 36000 $seed - - --stop-at 12000 --words $W $ST $MIX "$@" > runs/$n.sh.log 2>&1
  sh runs/diag/exp-one6.sh $n-g0 $C 2000 $seed - ft:$n --lr 3e-4 --warmup 100 $ST $MIX > runs/$n-g0.sh.log 2>&1
  (cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/data1.txt 2>&1)
  (cd runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-code-base.txt 2>&1)
  look $n-g0 if var_if arith order
  echo "$n and $n-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
}
run4 exp-cmp 0
echo "exp-cmp scored $(date +%H:%M:%S)"
run4 exp-size4-mlp 0 --mlp 632
run4 exp-size4-d 0 --d 192
run4 exp-size4-pre 0 --n-pre 2 --mlp 408
run4 exp-cmp-s1 1
echo "queue-10 ended $(date +%H:%M:%S)"
