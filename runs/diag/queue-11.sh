#!/bin/sh
# 17 November, 15:05. The user (D058): what worked goes into the retrain: the cap of 100 with longer chains in two stages, the
# comparison as a step of thought, the new mix. They are the tree's defaults now, frozen as runs/diag/code-rec1 (= the tree,
# plus --d and --n-pre in its train.py for the size runs). The from-scratch list is made with that code and no recipe options:
# 12,000 steps (the first stage: chains of up to 7 steps, under a cap of 100) and 2,000 steps from them (a fine-tune of a
# model with the cap is the second stage: chains of up to 24 steps).
#   exp-rec / exp-rec-g0             the recipe in short; against exp-data3 / exp-data3-g0 (old mix, no step, 8 passes) and exp-stage2
#   exp-size5-mlp / -d / -pre        the same with --mlp 632 / --d 192 / --n-pre 2 --mlp 408
#   exp-rec-s1                       seed 1
# Takes over from queue-10.sh once its var_if share test (exp-data3-onv) is scored; var_if=24 is added if that reached 60%.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=code-rec1
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
O=/tmp/claude-1000/-home-lucas-agents-slm/f46818a6-2256-4861-90e9-52ce430b3c94/tasks/bfjd0k0hk.output
cd $R || exit 1
until grep -q "var_if share test scored" $O 2>/dev/null || ! pgrep -f 'queue-1[0].sh' > /dev/null; do sleep 5; done
sleep 3
pkill -f 'queue-1[0].sh'; pkill -f 'exp-on[e]6.sh exp-cmp '; sleep 2; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-cmp '; sleep 5
[ -d runs/exp-cmp ] && mv runs/exp-cmp runs/exp-cmp.stopped2 && echo "queue-10.sh stopped at exp-cmp $(date +%H:%M:%S)"
for f in runs/exp-cmp.log runs/exp-cmp.sh.log; do [ -e $f ] && mv $f $f.stopped2; done
MIX=
v=$(grep -A1 "^ var_if" runs/exp-data3-onv/data1.txt | grep "every question" | grep -o "[0-9.]*%" | head -1 | tr -d %)
[ "${v%.*}" -ge 60 ] 2>/dev/null && MIX="--boost var_if=24"
echo "var_if share test: var_if $v% (control 46.4%); options on top of the defaults: ${MIX:-none}"
look() {  # run, tasks...
  n=$1; shift
  for t in "$@"; do
    (cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/if_look.py $R/runs/$n/model.pt $t > $R/runs/$n/look-$t.txt 2>&1)
  done
}
# the old-mix baseline on this code's short-chain test set, for a like-for-like column (2 minutes, before any training)
(cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/exp-data3-g0/model.pt > $R/runs/exp-data3-g0/eval-$C.txt 2>&1)
run5() {  # name, seed, options of the 12,000 steps
  n=$1; seed=$2; shift 2
  sh runs/diag/exp-one6.sh $n $C 36000 $seed - - --stop-at 12000 --words $W $ST $MIX "$@" > runs/$n.sh.log 2>&1
  sh runs/diag/exp-one6.sh $n-g0 $C 2000 $seed - ft:$n --lr 3e-4 --warmup 100 $ST $MIX > runs/$n-g0.sh.log 2>&1
  (cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/data1.txt 2>&1)
  (cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-$C.txt 2>&1)
  (cd runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-code-base.txt 2>&1)
  (cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/reach.txt 2>&1)
  look $n-g0 if var_if arith order
  echo "$n and $n-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
}
run5 exp-rec 0
echo "exp-rec scored $(date +%H:%M:%S)"
run5 exp-size5-mlp 0 --mlp 632
run5 exp-size5-d 0 --d 192
run5 exp-size5-pre 0 --n-pre 2 --mlp 408
run5 exp-rec-s1 1
echo "queue-11 ended $(date +%H:%M:%S)"
