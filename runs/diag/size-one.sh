#!/bin/sh
# 17 November, 19:40. One size run on recipe r3, scored as exp-var-g0 was (queue-15.sh). The user, 19:32: "I don't think we
# need a second seed right now, let's focus on the weight tests as a comparison point."
#   sh size-one.sh NAME AFTER [train.py options of the new model]
#   NAME   the run: runs/NAME (from scratch, seed 0, 12,000 steps, stage one), runs/NAME-g0 (2,000 steps, stage two)
#   AFTER  a size run to wait for (until runs/AFTER-g0/.scored exists, or its script is gone), or -
# Code: runs/diag/code-var2s = code-var2 with --d and --n-pre added to train.py (nothing else differs), so the data, the
# mix and the test set are exp-var's. The comparison is exp-var-g0 (945,294 base weights; note N094).
# Scores: runs/NAME-g0/eval-code-var2.txt, eval-code-rec1.txt, reach.txt, unseen2.txt; then runs/NAME-g0/.scored.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=code-var2s
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
n=$1; after=$2; shift 2
cd $R || exit 1
if [ "$after" != "-" ]; then
  while [ ! -e runs/$after-g0/.scored ] && pgrep -f "size-on[e].sh $after " > /dev/null; do sleep 20; done
fi
sh runs/diag/exp-one7.sh $n $C 36000 0 - - --stop-at 12000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
echo "$n trained $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
sh runs/diag/exp-one7.sh $n-g0 $C 2000 0 - ft:$n --lr 3e-4 --warmup 100 $ST > runs/$n-g0.sh.log 2>&1
m=$n-g0
echo "$m trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$m.log | tail -1 | cut -c1-150)"
(cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-var2.txt 2>&1)
(cd runs/diag/code-rec1 && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-rec1.txt 2>&1)
(cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$m/model.pt > $R/runs/$m/reach.txt 2>&1)
(cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1)
touch runs/$m/.scored
echo "$n scored $(date +%H:%M:%S): rec1 $(grep '^all ' runs/$m/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' runs/$m/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' runs/$m/unseen2.txt | cut -c1-140)"
