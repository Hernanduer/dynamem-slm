#!/bin/sh
# A data change tested by one fine-tune of the base (18 November, night; D069 "Go back to data training if needed"):
#   sh runs/diag/data-test.sh NAME CODE STEPS TASKS CHAINS
#   NAME    the test: runs/exp-NAME (the fine-tune), runs/diag/NAME/ (results, .scored)
#   CODE    the frozen copy with the changed data (runs/diag/CODE); its conversations are the base's, token for token
#   STEPS   steps of the fine-tune of runs/exp-var-g0/model.pt (recipe weights, no boost; --lr 3e-4 --warmup 100, seed 0)
#   TASKS   comma list for runs/diag/task_probe.py (150 conversations of those tasks alone): the base, the fine-tune, and
#           the other fine-tunes of the night that are there (exp-cmp-none: as many steps on the old data; the boosted ones)
#   CHAINS  comma list for runs/diag/chain_steps.py (each pass by itself, the chain before it given), the fine-tune only
# Also the copy's whole test set (runs/exp-NAME/eval-CODE.txt), for what else moved.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"
n=$1; C=$2; steps=$3; tasks=$4; chains=$5
cd $R || exit 1
[ -d runs/diag/$C ] || { echo "no code folder $C"; exit 2; }
mkdir -p runs/diag/$n
sh runs/diag/exp-one7.sh exp-$n $C $steps 0 - ft:exp-var-g0 --lr 3e-4 --warmup 100 $ST > runs/exp-$n.sh.log 2>&1
echo "exp-$n trained $(date +%H:%M:%S): $(grep 'eval turns' runs/exp-$n.log | tail -1 | cut -c1-150)"
others=""
for m in exp-cmp-none exp-boost-sum exp-boost-sort exp-boost-eval; do [ -e runs/$m/.ended ] && [ -e runs/$m/model.pt ] && others="$others $R/runs/$m/model.pt"; done
(cd runs/diag/$C && PYTHONPATH=. $PY -B ../task_probe.py 150 $tasks $R/runs/exp-var-g0/model.pt $R/runs/exp-$n/model.pt $others > $R/runs/diag/$n/probe.txt 2>&1)
(cd runs/diag/$C && PYTHONPATH=. $PY -B ../chain_steps.py 60 $chains $R/runs/exp-$n/model.pt > $R/runs/diag/$n/steps.txt 2>&1)
(cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/exp-$n/model.pt > $R/runs/exp-$n/eval-$C.txt 2>&1)
touch runs/diag/$n/.scored
echo "data test $n scored $(date +%H:%M:%S)"; tail -n 8 runs/diag/$n/probe.txt | cut -c1-220; cat runs/diag/$n/steps.txt | cut -c1-300
