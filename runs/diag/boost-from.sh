#!/bin/sh
# As boost-one.sh, from a model other than the base:  boost-from.sh NAME CODE STEPS BOOSTS TASKS CHAINS FROM
# FROM: the run to fine-tune (runs/FROM/model.pt); the probe compares FROM with the fine-tune. A learnability test
# (the user, 17 November 23:52: weights may be changed in tests "to prove learning vs not").
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"
n=$1; C=$2; steps=$3; boosts=$(echo $4 | tr ',' ' '); tasks=$5; chains=$6; from=$7
cd $R || exit 1
[ -d runs/diag/$C ] && [ -f runs/$from/model.pt ] || { echo "no code folder $C or no model runs/$from"; exit 2; }
mkdir -p runs/diag/$n
sh runs/diag/exp-one7.sh exp-$n $C $steps 0 - ft:$from --lr 3e-4 --warmup 100 --boost $boosts $ST > runs/exp-$n.sh.log 2>&1
echo "exp-$n trained $(date +%H:%M:%S): $(grep 'eval turns' runs/exp-$n.log | tail -1 | cut -c1-150)"
[ -e runs/exp-$n/model.pt ] || { echo "exp-$n: no model"; exit 1; }
(cd runs/diag/$C && PYTHONPATH=. $PY -B ../task_probe.py 150 $tasks $R/runs/$from/model.pt $R/runs/exp-$n/model.pt > $R/runs/diag/$n/probe.txt 2>&1)
(cd runs/diag/$C && PYTHONPATH=. $PY -B ../chain_steps.py 60 $chains $R/runs/exp-$n/model.pt > $R/runs/diag/$n/steps.txt 2>&1)
touch runs/diag/$n/.scored
echo "boost test $n scored $(date +%H:%M:%S)"; tail -n 4 runs/diag/$n/probe.txt | cut -c1-220; cat runs/diag/$n/steps.txt | cut -c1-300
