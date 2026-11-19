#!/bin/sh
# 17 November, 18:17. = queue-14.sh with the code of 18:16 (runs/diag/code-var2): the user agreed to if, arith and order at
# weight 4 (2% of the task turns each; they had 2), so the run of queue-14.sh, which had them at 2, was stopped at step
# 5,300 (runs/exp-var.stopped). The recipe as it now stands: no boosts, training weights add 2 / sub 2 / mul 4 /
# chain_multi 8 / if 4 / arith 4 / order 4, every question asked in 4-8 ways and styled (slm.tasks.ask), cap 100, two
# stages, the comparison step.
#   exp-var     from scratch, 12,000 steps (stage one)          as exp-rec was, which had 12 boosts and 1-3 wordings a question
#   exp-var-g0  2,000 steps from it (stage two)
# Scored: evaluate.py of code-var2 (its test set has the new wordings; exp-data3-g0 and exp-rec-g0 on the same set),
# unseen.py (exp-var-g0; the two baselines were probed by queue-14.sh: unseen2.txt in each), reach.py.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=code-var2
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
cd $R || exit 1
unseen() {  # models: on the CPU, beside the training
  for m in "$@"; do
    (cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1)
    echo "unseen $m $(date +%H:%M:%S): $(grep 'every question' runs/$m/unseen2.txt | cut -c1-140)"
  done
}
n=exp-var
sh runs/diag/exp-one7.sh $n $C 36000 0 - - --stop-at 12000 --words $W $ST > runs/$n.sh.log 2>&1
echo "$n trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
sh runs/diag/exp-one7.sh $n-g0 $C 2000 0 - ft:$n --lr 3e-4 --warmup 100 $ST > runs/$n-g0.sh.log 2>&1
echo "$n-g0 trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
for m in $n-g0 exp-data3-g0 exp-rec-g0; do
  (cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-$C.txt 2>&1)
done
(cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/reach.txt 2>&1)
unseen $n-g0
wait
echo "exp-var scored $(date +%H:%M:%S)"
