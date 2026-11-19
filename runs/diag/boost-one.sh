#!/bin/sh
# Can a task be learned as its data stands? One fine-tune of the base with that task's weight raised (the user,
# 17 November 23:52: "feel free to fiddle with weights to prove learning vs not, I'll make final call on adopting them"):
#   sh runs/diag/boost-one.sh NAME CODE STEPS BOOSTS TASKS CHAINS
#   NAME    the test: runs/exp-NAME (the fine-tune), runs/diag/NAME/ (probe.txt, steps.txt, .scored)
#   CODE    the frozen copy to train from (runs/diag/CODE)
#   BOOSTS  comma list TASK=WEIGHT for train.py --boost (a test option: nothing here is a recipe)
#   TASKS   comma list for runs/diag/task_probe.py (150 conversations of those alone): the base and the fine-tune
#   CHAINS  comma list for runs/diag/chain_steps.py (each pass by itself), the fine-tune only
# Read only the boosted tasks: the others lose their steps.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"
n=$1; C=$2; steps=$3; boosts=$(echo $4 | tr ',' ' '); tasks=$5; chains=$6
cd $R || exit 1
[ -d runs/diag/$C ] || { echo "no code folder $C"; exit 2; }
mkdir -p runs/diag/$n
sh runs/diag/exp-one7.sh exp-$n $C $steps 0 - ft:exp-var-g0 --lr 3e-4 --warmup 100 --boost $boosts $ST > runs/exp-$n.sh.log 2>&1
echo "exp-$n trained $(date +%H:%M:%S): $(grep 'eval turns' runs/exp-$n.log | tail -1 | cut -c1-150)"
[ -e runs/exp-$n/model.pt ] || { echo "exp-$n: no model"; exit 1; }
(cd runs/diag/$C && PYTHONPATH=. $PY -B ../task_probe.py 150 $tasks $R/runs/exp-var-g0/model.pt $R/runs/exp-$n/model.pt > $R/runs/diag/$n/probe.txt 2>&1)
(cd runs/diag/$C && PYTHONPATH=. $PY -B ../chain_steps.py 60 $chains $R/runs/exp-$n/model.pt > $R/runs/diag/$n/steps.txt 2>&1)
touch runs/diag/$n/.scored
echo "boost test $n scored $(date +%H:%M:%S)"; tail -n 4 runs/diag/$n/probe.txt | cut -c1-220; cat runs/diag/$n/steps.txt | cut -c1-300
