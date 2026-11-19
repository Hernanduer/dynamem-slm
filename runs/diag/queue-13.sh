#!/bin/sh
# 17 November, 15:55. var_if is at chance with the comparison step (46.4%), with four times the share (47.7%, and plain `if`
# then does not start) and with a pointed chain (48.0%). Where plain `if` is learned (exp-data3-ont: 91%), var_if's answers
# do not depend on how far apart the numbers are (46.5% at 30 or more): the number that was looked up is not used at all.
# One thing not tried: order. In every test var_if's comparison had to start before or while plain comparison did.
#   exp-ont-v: exp-data3-ont (step 16,000: plain `if` at 91%) carried on 4,000 steps with --boost var_if=24
#   exp-ont-c: the same with the standing mix (var_if 6): the control
# from runs/diag/code-rec1 (an 8-pass checkpoint keeps its 8 passes and one stage). Scored by data1.py, var_look.py, if_look.py.
# Takes over from queue-12.sh once exp-rec is scored, then runs what queue-12.sh had left (the sizes and seed 1, code-rec1).
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=code-rec1
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
O=/tmp/claude-1000/-home-lucas-agents-slm/f46818a6-2256-4861-90e9-52ce430b3c94/tasks/balw8fgc0.output
cd $R || exit 1
until grep -q "exp-rec scored" $O 2>/dev/null || ! pgrep -f 'queue-1[2].sh' > /dev/null; do sleep 5; done
grep -q "made from code-rec1" $O || { echo "queue-12.sh did not pick code-rec1: not taking over"; exit 1; }
sleep 3
pkill -f 'queue-1[2].sh'; pkill -f 'exp-on[e]6.sh exp-size5-mlp '; sleep 2; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-size5-mlp '; sleep 5
[ -d runs/exp-size5-mlp ] && mv runs/exp-size5-mlp runs/exp-size5-mlp.stopped && echo "queue-12.sh stopped at its first size run $(date +%H:%M:%S)"
for f in runs/exp-size5-mlp.log runs/exp-size5-mlp.sh.log; do [ -e $f ] && mv $f $f.stopped; done
look() {  # run, tasks...
  n=$1; shift
  for t in "$@"; do
    (cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/if_look.py $R/runs/$n/model.pt $t > $R/runs/$n/look-$t.txt 2>&1)
  done
}
on() {  # name, options: exp-data3-ont carried on to step 20,000
  n=$1; shift
  sh runs/diag/exp-one6.sh $n $C 36000 0 - exp-data3-ont --stop-at 20000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
  (cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n/model.pt > $R/runs/$n/data1.txt 2>&1)
  (cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/var_look.py $R/runs/$n/model.pt > $R/runs/$n/look-var.txt 2>&1)
  look $n if
  echo "$n ended $(date +%H:%M:%S): $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
}
on exp-ont-v --boost var_if=24
on exp-ont-c
echo "var_if order test scored $(date +%H:%M:%S)"
run5() {  # name, seed, options of the 12,000 steps
  n=$1; seed=$2; shift 2
  sh runs/diag/exp-one6.sh $n $C 36000 $seed - - --stop-at 12000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
  sh runs/diag/exp-one6.sh $n-g0 $C 2000 $seed - ft:$n --lr 3e-4 --warmup 100 $ST > runs/$n-g0.sh.log 2>&1
  (cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/data1.txt 2>&1)
  (cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-$C.txt 2>&1)
  (cd runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-code-base.txt 2>&1)
  (cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/reach.txt 2>&1)
  look $n-g0 if var_if arith order
  echo "$n and $n-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
}
run5 exp-size5-mlp 0 --mlp 632
run5 exp-size5-d 0 --d 192
run5 exp-size5-pre 0 --n-pre 2 --mlp 408
run5 exp-rec-s1 1
echo "queue-13 ended $(date +%H:%M:%S)"
