#!/bin/sh
# 17 November, 23:15. The oracle test of the comparison read (a review's proposal; note N099; code: runs/diag/code-cmp1).
#   sh runs/diag/cmp-test.sh AFTER STEPS
#   AFTER  a size run to wait for (until runs/AFTER-g0/.scored exists, or its script is gone), or -
#   STEPS  steps of each fine-tune (4000)
# Two fine-tunes from runs/exp-var-g0/model.pt (945,294 base weights), the same data, seed and schedule (--lr 3e-4 --warmup 100):
#   exp-cmp-read   --cmp 32: the pass after the one that says a comparison's operator reads the two numbers' places (967,566)
#   exp-cmp-none   no read: the same new chain (the operator, then yes/no) and nothing more (945,294)
# The data is code-cmp1's: `if` and `var_if` give the places of the two numbers; every other task is code-var2's.
# Judged by runs/diag/cmp_probe.py (the two tasks alone, about 1,600 and 2,500 turns): runs/diag/cmp1/probe.txt.
# The whole test set of the copy, for what else moved: runs/NAME/eval-code-cmp1.txt.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=code-cmp1
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"
after=$1; steps=${2:-4000}
cd $R || exit 1
mkdir -p runs/diag/cmp1
if [ "$after" != "-" ]; then
  while [ ! -e runs/$after-g0/.scored ] && pgrep -f "size-(on[e]|tw[o]).sh $after " > /dev/null; do sleep 20; done
fi
sh runs/diag/exp-one7.sh exp-cmp-read $C $steps 0 - ft:exp-var-g0 --lr 3e-4 --warmup 100 $ST --cmp 32 > runs/exp-cmp-read.sh.log 2>&1
echo "exp-cmp-read trained $(date +%H:%M:%S): $(grep 'base weights' runs/exp-cmp-read.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/exp-cmp-read.log | tail -1 | cut -c1-150)"
sh runs/diag/exp-one7.sh exp-cmp-none $C $steps 0 - ft:exp-var-g0 --lr 3e-4 --warmup 100 $ST > runs/exp-cmp-none.sh.log 2>&1
echo "exp-cmp-none trained $(date +%H:%M:%S): $(grep 'eval turns' runs/exp-cmp-none.log | tail -1 | cut -c1-150)"
(cd runs/diag/$C && PYTHONPATH=. $PY -B ../cmp_probe.py 300 $R/runs/exp-var-g0/model.pt $R/runs/exp-cmp-none/model.pt $R/runs/exp-cmp-read/model.pt > $R/runs/diag/cmp1/probe.txt 2>&1)
for m in exp-cmp-read exp-cmp-none; do
  (cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-cmp1.txt 2>&1)
done
(cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/exp-var-g0/model.pt > $R/runs/diag/cmp1/eval-exp-var-g0.txt 2>&1)
touch runs/diag/cmp1/.scored
echo "cmp test scored $(date +%H:%M:%S)"; tail -n 7 runs/diag/cmp1/probe.txt
