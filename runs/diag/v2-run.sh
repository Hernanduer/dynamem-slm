#!/bin/sh
# 21 November (D164, D165). The schedule from slm-v2 on, for a frozen copy of the tree: 26,000 steps in four parts, each carried on
# from the one before with --start-step, which trains as one run would (the same batches, mix, optimizer and random draws), so
# that each part's checkpoint is a branch point (D164 item 13):
#   NAME-14k   steps 1-14,000, the first stage (p_seq's curriculum over it), the rate flat at 2e-3
#   NAME-16k   to 16,000, the second stage's first part (S2A)
#   NAME-22k   to 22,000, with --adapt-by answers (S2B) and $S2B (a branch's options from here on)
#   NAME       to 26,000, the rate's fall to 0.05 of it, the same options as NAME-22k; scored as size-seven.sh scores
#
#   STORIES=TEXT WORDS=LIST S2B="options" sh runs/diag/v2-run.sh NAME AFTER CODE EVAL EVAL-REC1 [train.py options of every part]
#   CODE       the frozen folder the run trains from (train.py with --second-at / --fall: slm-v2 or later)
#   EVAL       the folder whose generators ask the newer test set, reach.py and unseen.py
#   EVAL-REC1  the folder of the older test set
# A part already there (its last step in its log) is not trained again. The model code of CODE, EVAL and EVAL-REC1 must be the same.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories ${STORIES:-$R/data/tinystories/TinyStoriesV2-GPT4-train.txt}"; W=${WORDS:-$R/runs/diag/words/8193-plural.txt}
n=$1; after=$2; C=$3; E=$4; C1=$5; shift 5
cd $R || exit 1
[ -f "$W" ] || { echo "no word list $W"; exit 2; }
[ -d runs/diag/$C ] && [ -d runs/diag/$E ] && [ -d runs/diag/$C1 ] || { echo "no code folder $C, $E or $C1"; exit 2; }
grep -q -- '--second-at' runs/diag/$C/train.py || { echo "$C's train.py has no --second-at: older than slm-v2"; exit 2; }
for f in runs/diag/$C/slm/*.py; do
  b=${f##*/}
  case $b in data.py|stories.py|tasks.py|swap.py) continue ;; esac
  for e in $E $C1; do cmp -s $f runs/diag/$e/slm/$b || { echo "$C and $e differ in slm/$b"; exit 2; }; done
done
if [ "$after" != "-" ]; then
  while [ ! -e runs/$after/.scored ] && pgrep -f "v2-ru[n].sh $after " > /dev/null; do sleep 2; done
fi
part() {  # name, from (- or the part before), last step, options...
  p=$1; from=$2; last=$3; shift 3
  if [ -f runs/$p/model.pt ] && grep -q "^step $(printf '%6d' $last) " runs/$p.log 2>/dev/null; then echo "$p: there, not trained again"; return 0; fi
  sh runs/diag/exp-one8.sh $p $C 26000 0 - $from "$@" > runs/$p.sh.log 2>&1
  echo "$p trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$p.log | tail -1 | cut -c1-150)"
  [ -f runs/$p/model.pt ] && grep -q "^step $(printf '%6d' $last) " runs/$p.log || { echo "$p FAILED: no model of step $last"; exit 1; }
}
part $n-14k - 14000 --stop-at 14000 --words $W $ST "$@"
part $n-16k $n-14k 16000 --stop-at 16000 $ST "$@"
part $n-22k $n-16k 22000 --stop-at 22000 --adapt-by answers $ST $S2B "$@"
part $n $n-22k 26000 --adapt-by answers $ST $S2B "$@"
m=$n
(cd runs/diag/$E && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-var2.txt 2>&1)
(cd runs/diag/$C1 && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-rec1.txt 2>&1)
(cd runs/diag/$E && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$m/model.pt > $R/runs/$m/reach.txt 2>&1)
(cd runs/diag/$E && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1)
cmp -s runs/diag/$C/slm/tasks.py runs/diag/$E/slm/tasks.py || (cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-own.txt 2>&1)
touch runs/$m/.scored
echo "$n scored $(date +%H:%M:%S): rec1 $(grep '^all ' runs/$m/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' runs/$m/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' runs/$m/unseen2.txt | cut -c1-140)"
