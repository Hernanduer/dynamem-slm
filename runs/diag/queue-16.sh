#!/bin/sh
# 17 November, 19:25. A second seed of the recipe r3 (queue-15.sh's exp-var, seed 0), from the same frozen code
# (runs/diag/code-var2): no boosts, training weights add 2 / sub 2 / mul 4 / chain_multi 8 / if 4 / arith 4 / order 4,
# every question asked in 4-8 ways and styled, cap 100, two stages, the comparison step.
#   exp-var-s1     from scratch, seed 1, 12,000 steps (stage one)
#   exp-var-s1-g0  2,000 steps from it (stage two)
# Why: exp-var-g0 lost add (100 -> 78) and sub (90 -> 61) and gained 5-7 points overall on the test set of code-rec1.
# Two seeds of an earlier recipe differed by 2.1 points overall and by 10 or more on 6 of 43 tasks (largest 31), so one
# run does not say which of its task changes are the recipe's. This run gives the spread on this recipe.
# Scored as exp-var-g0 was: evaluate.py of code-var2 and of code-rec1, reach.py, unseen.py.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=code-var2
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
cd $R || exit 1
n=exp-var-s1
sh runs/diag/exp-one7.sh $n $C 36000 1 - - --stop-at 12000 --words $W $ST > runs/$n.sh.log 2>&1
echo "$n trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
sh runs/diag/exp-one7.sh $n-g0 $C 2000 1 - ft:$n --lr 3e-4 --warmup 100 $ST > runs/$n-g0.sh.log 2>&1
echo "$n-g0 trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
for c in code-var2 code-rec1; do
  (cd runs/diag/$c && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-$c.txt 2>&1)
done
(cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/reach.txt 2>&1)
(cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/unseen.py $R/runs/$n-g0/model.pt 64 > $R/runs/$n-g0/unseen2.txt 2>&1)
echo "unseen $n-g0 $(date +%H:%M:%S): $(grep 'every question' runs/$n-g0/unseen2.txt | cut -c1-140)"
echo "exp-var-s1 scored $(date +%H:%M:%S)"
