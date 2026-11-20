#!/bin/sh
# 20 November, 14:00. = size-six.sh for a frozen copy of the tree that holds the design of 20 November (D143, D148): train.py's own
# defaults train both stages, so the second stage gets NO --lr and NO --warmup here (the rate stays where the first stage's
# was, the first stage's optimizer is carried, and train.py lays the fall over the stage's last fifth); and the model code that
# CODE and EVAL must share is every file of slm/ but the data's (data.py, stories.py, tasks.py, swap.py), since the model is
# no longer one file.
# 19 November, 22:00 (build/es1). = size-five.sh with each training run by exp-one8.sh (shorter waits, no needless Python start)
# and this script's own wait for the run before it every 2 s, not 20.
# size-five.sh, 19 November, 21:15: = size-four.sh with the word list of a new model given by WORDS (default: the 4,096 list of the runs
# before; runs/diag/words/4097-plural.txt = that list + "plural", the user's lead word, D118 / D119). A later run may wait on
# a run of this script or of the earlier ones.
# size-four.sh, 19 November, 01:30: = size-three.sh with the folders that SCORE a run given apart from the folder that TRAINS it: a data
# copy (a changed slm/tasks.py or slm/stories.py) is trained from its own folder and asked the control's questions.
#   STORIES=TEXT S2="--near" WORDS=LIST sh runs/diag/size-seven.sh NAME AFTER CODE EVAL EVAL-REC1 [train.py options of the new model]
#   S2         for a copy of the tree: "--near" (the tree has no --fast-near: the read by matching keys is what it does)
#   CODE       the frozen folder the run trains from
#   EVAL       the folder whose generators ask the newer test set, reach.py and unseen.py (the control's: code-t1)
#   EVAL-REC1  the folder of the older test set (code-t1-rec1)
# Scores: eval-code-var2.txt, eval-code-rec1.txt, reach.txt, unseen2.txt as size-three.sh; and eval-own.txt, the run's own
# generator's test set, where its slm/tasks.py differs from EVAL's (the changed tasks, with their new chains teacher-forced).
# The model code of CODE and EVAL must be the same file (checked): only data differs.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories ${STORIES:-$R/data/tinystories/TinyStoriesV2-GPT4-train.txt}"; W=${WORDS:-$R/runs/diag/code-next2/slm/words.txt}
n=$1; after=$2; C=$3; E=$4; C1=$5; shift 5
cd $R || exit 1
[ -f "$W" ] || { echo "no word list $W"; exit 2; }
[ -d runs/diag/$C ] && [ -d runs/diag/$E ] && [ -d runs/diag/$C1 ] || { echo "no code folder $C, $E or $C1"; exit 2; }
for f in runs/diag/$C/slm/*.py; do
  b=${f##*/}
  case $b in data.py|stories.py|tasks.py|swap.py) continue ;; esac
  for e in $E $C1; do cmp -s $f runs/diag/$e/slm/$b || { echo "$C and $e differ in slm/$b"; exit 2; }; done
done
if [ "$after" != "-" ]; then
  while [ ! -e runs/$after-g0/.scored ] && pgrep -f "size-(on[e]|tw[o]|thre[e]|fou[r]|fiv[e]|si[x]|seve[n]).sh $after " > /dev/null; do sleep 2; done
fi
if [ -f runs/$n/model.pt ] && grep -q '^step  12000 ' runs/$n.log 2>/dev/null; then echo "$n: the first stage is there, not trained again"
else sh runs/diag/exp-one8.sh $n $C 36000 0 - - --stop-at 12000 --words $W $ST "$@" > runs/$n.sh.log 2>&1; fi
echo "$n trained $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
[ -f runs/$n/model.pt ] && grep -q '^step  12000 ' runs/$n.log || { echo "$n FAILED: no model of step 12,000"; exit 1; }
sh runs/diag/exp-one8.sh $n-g0 $C 2000 0 - ft:$n $ST $S2 > runs/$n-g0.sh.log 2>&1
m=$n-g0
echo "$m trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$m.log | tail -1 | cut -c1-150)"
[ -f runs/$m/model.pt ] && grep -q '^step   2000 ' runs/$m.log || { echo "$m FAILED: no model of step 2,000"; exit 1; }
(cd runs/diag/$E && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-var2.txt 2>&1)
(cd runs/diag/$C1 && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-rec1.txt 2>&1)
(cd runs/diag/$E && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$m/model.pt > $R/runs/$m/reach.txt 2>&1)
(cd runs/diag/$E && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1)
cmp -s runs/diag/$C/slm/tasks.py runs/diag/$E/slm/tasks.py || (cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-own.txt 2>&1)
touch runs/$m/.scored
echo "$n scored $(date +%H:%M:%S): rec1 $(grep '^all ' runs/$m/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' runs/$m/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' runs/$m/unseen2.txt | cut -c1-140)"
