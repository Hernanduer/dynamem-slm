#!/bin/sh
# 17 November, night. Can the lowest tasks be learned at all? (The user, 23:52: "feel free to fiddle with weights to prove
# learning vs not, I'll make final call on adopting them is all." D071.)
#   sh runs/diag/boost-test.sh [STEPS, default 3000]
# Fine-tunes of runs/exp-var-g0/model.pt (945,294 base weights; --lr 3e-4 --warmup 100, seed 0, code-var2w with no model
# options), each with ONE skill at a training weight of 100 (about 40% of the turns; the recipe gives these tasks 1-3 of
# about 190, and its adapting mix up to five times that):
#   exp-boost-sum     sum=100                 two numbers in two files, added (5% in exp-var-g0)
#   exp-boost-sort    sort=100                three to five words in alphabetical order (36%)
#   exp-boost-eval    evalto=50 solve=50      an expression of two operations worked out, written to a file / read from one (50%, 47%)
# Read only the boosted task of each run (runs/diag/task_probe.py, about a thousand turns of each task, all runs and the
# base on the same turns): a task that rises is short of turns or steps; one that stays is not learned in this form.
# The other tasks of a boosted run lose steps and are not a finding. Result: runs/diag/boost1/probe.txt, then .scored.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=code-var2w
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"
steps=${1:-3000}
cd $R || exit 1
mkdir -p runs/diag/boost1
one() {  # run, boosts
  n=$1; shift
  sh runs/diag/exp-one7.sh $n $C $steps 0 - ft:exp-var-g0 --lr 3e-4 --warmup 100 $ST --boost "$@" > runs/$n.sh.log 2>&1
  echo "$n trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-120)"
}
one exp-boost-sum sum=100
one exp-boost-sort sort=100
one exp-boost-eval evalto=50 solve=50
(cd runs/diag/$C && PYTHONPATH=. $PY -B ../task_probe.py 150 sum,sort,evalto,solve,add $R/runs/exp-var-g0/model.pt $R/runs/exp-boost-sum/model.pt $R/runs/exp-boost-sort/model.pt $R/runs/exp-boost-eval/model.pt > $R/runs/diag/boost1/probe.txt 2>&1)
touch runs/diag/boost1/.scored
echo "boost test scored $(date +%H:%M:%S)"; tail -n 6 runs/diag/boost1/probe.txt | cut -c1-200
