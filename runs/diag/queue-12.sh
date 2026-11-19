#!/bin/sh
# 17 November, 15:28. The var_if share test (exp-data3-onv) showed that var_if's turns, which the model cannot answer, keep
# plain `if` from being learned when they are many (if 57 / 46% against 92 / 91%), and more of them do not start var_if
# (47.7%). So var_if's form is settled before the recipe is run from scratch (exp-rec was 2 minutes in: stopped).
#   1. exp-data3-onp: exp-data3 carried on from step 12,000, 4,000 steps, from runs/diag/code-rec2 (= code-rec1 with
#      var_if's chain pointed: each variable at its statement, the number where it stands), no options (the standing mix:
#      if / arith / order 12, var_if 6). Control: exp-data3-ont (var_if 46.4%, if 91.9 / 91.2%, all 78.2).
#   2. The from-scratch list of queue-11.sh, from code-rec2 if (1) brought var_if to 60% or more, else from code-rec1:
#      exp-rec / exp-rec-g0, exp-size5-mlp / -d / -pre, exp-rec-s1. 12,000 steps (stage one) + 2,000 (stage two) each.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
cd $R || exit 1
pkill -f 'queue-1[1].sh'; pkill -f 'exp-on[e]6.sh exp-rec '; sleep 2; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-rec '; sleep 5
[ -d runs/exp-rec ] && mv runs/exp-rec runs/exp-rec.stopped && echo "queue-11.sh stopped in exp-rec $(date +%H:%M:%S)"
for f in runs/exp-rec.log runs/exp-rec.sh.log; do [ -e $f ] && mv $f $f.stopped; done
look() {  # code, run, tasks...
  c=$1; n=$2; shift 2
  for t in "$@"; do
    (cd runs/diag/$c && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/if_look.py $R/runs/$n/model.pt $t > $R/runs/$n/look-$t.txt 2>&1)
  done
}
n=exp-data3-onp
sh runs/diag/exp-one6.sh $n code-rec2 36000 0 - exp-data3 --stop-at 16000 --words $W $ST > runs/$n.sh.log 2>&1
(cd runs/diag/code-rec2 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n/model.pt > $R/runs/$n/data1.txt 2>&1)
look code-rec2 $n if var_if
v=$(grep -A1 "^ var_if" runs/$n/data1.txt | grep "every question" | grep -o "[0-9.]*%" | head -1 | tr -d %)
C=code-rec1; [ "${v%.*}" -ge 60 ] 2>/dev/null && C=code-rec2
echo "pointed var_if test scored $(date +%H:%M:%S): var_if $v% (control 46.4%); the from-scratch runs are made from $C"
[ -s runs/exp-data3-g0/eval-$C.txt ] || (cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/exp-data3-g0/model.pt > $R/runs/exp-data3-g0/eval-$C.txt 2>&1)
run5() {  # name, seed, options of the 12,000 steps
  n=$1; seed=$2; shift 2
  sh runs/diag/exp-one6.sh $n $C 36000 $seed - - --stop-at 12000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
  sh runs/diag/exp-one6.sh $n-g0 $C 2000 $seed - ft:$n --lr 3e-4 --warmup 100 $ST > runs/$n-g0.sh.log 2>&1
  (cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/data1.txt 2>&1)
  (cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-$C.txt 2>&1)
  (cd runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-code-base.txt 2>&1)
  (cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/reach.txt 2>&1)
  look $C $n-g0 if var_if arith order
  echo "$n and $n-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
}
run5 exp-rec 0
echo "exp-rec scored $(date +%H:%M:%S)"
run5 exp-size5-mlp 0 --mlp 632
run5 exp-size5-d 0 --d 192
run5 exp-size5-pre 0 --n-pre 2 --mlp 408
run5 exp-rec-s1 1
echo "queue-12 ended $(date +%H:%M:%S)"
