#!/bin/sh
# 18 November. A second stage alone: 2,000 steps at 3e-4 from a first stage that is already trained, scored as
# size-two.sh scores a run, for tests of what the second stage does (the training idea of D078 / D079).
#   sh runs/diag/stage2.sh NAME AFTER CODE REC1 FROM [train.py options of the test]
#   NAME   the run: runs/NAME-g0, to be read beside runs/FROM-g0 (the same first stage's plain second stage)
#   AFTER  a run to wait for (until runs/AFTER-g0/.scored exists, or no script of it is left), or -
#   CODE   the frozen code it trains from and is scored with (the new-wording test set); REC1 scores the older set
#   FROM   the first stage: runs/FROM/model.pt
# Scores: runs/NAME-g0/eval-code-var2.txt, eval-code-rec1.txt, reach.txt, unseen2.txt, own.txt (own_probe.py, where
# CODE has `own_chains`); then runs/NAME-g0/.scored.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"
n=$1; after=$2; C=$3; C1=$4; from=$5; shift 5
cd $R || exit 1
[ -d runs/diag/$C ] && [ -d runs/diag/$C1 ] && [ -f runs/$from/model.pt ] || { echo "no code folder $C or $C1, or no runs/$from/model.pt"; exit 2; }
m=$n-g0
[ -e runs/$m ] && [ ! -e runs/$m/optim.pt ] && { echo "runs/$m is there and is not this script's: choose another name"; exit 2; }
if [ "$after" != "-" ]; then
  while [ ! -e runs/$after-g0/.scored ] && pgrep -f "(size-tw[o]|ref-run[2]|stage[2]).sh $after " > /dev/null; do sleep 20; done
fi
sh runs/diag/exp-one7.sh $m $C 2000 0 - ft:$from --lr 3e-4 --warmup 100 $ST "$@" > runs/$m.sh.log 2>&1
echo "$m trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$m.log | tail -1 | cut -c1-150)"
[ -f runs/$m/model.pt ] && grep -q '^step   2000 ' runs/$m.log || { echo "$m FAILED: no model of step 2,000"; exit 1; }
(cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-var2.txt 2>&1)
(cd runs/diag/$C1 && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-rec1.txt 2>&1)
(cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$m/model.pt > $R/runs/$m/reach.txt 2>&1)
(cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1)
grep -q "def own_chains" runs/diag/$C/slm/model.py && (cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/own_probe.py $R/runs/$m/model.pt 96 > $R/runs/$m/own.txt 2>&1)
touch runs/$m/.scored
echo "$n scored $(date +%H:%M:%S): rec1 $(grep '^all ' runs/$m/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' runs/$m/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' runs/$m/unseen2.txt | cut -c1-140)"
