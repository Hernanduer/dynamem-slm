#!/bin/sh
# 18 November (D087). The chain that spells the words of a sorted answer, as second stages of exp-long2-ref at home,
# after the tests of g2-home.sh and g3-home.sh. This list replaces runs/diag/sp1-home.sh (stopped while it still
# waited: nothing ran from it), with the run of the user's second half ("shorting the chain and just answering would be
# totally allowed and should even be rewarded when the answer is right") third:
#   sh runs/diag/sp-home2.sh
# All six with sort at 8 times its weight (a test of whether it can be learned, D071; no weight is changed in the
# recipe: the user, 11:14) and a mix that is NOT adapted (--no-adapt), so that every run gives sort the same share: an
# adapted mix would give a run with a new, still unlearned chain more sort turns than one without.
#   exp-sp-c0   code-sp1, no chain (SLM_SORT_CHAIN=0): the control of the five
#   exp-sp-l1   layout 1: before each word of the answer, its rank and the item pointed at, then its letters two a pass
#   exp-sp-l1o  layout 1 from code-sp2 (= code-sp1 + code-own1's switches) with --own --own-sure 0.9 --pass-cost 0.05:
#               where the model answers a word right and surely with a shorter chain or none, that is what is taught,
#               and the stop gate is told that a pass still to come has to buy 0.05 nats
#   exp-sp-l1s  layout 1 with six letters of spelling in the word vectors (--spell 6, 10,368 weights)
#   exp-sp-l2   layout 2: from the second word on, the item said before is pointed at first
#   exp-sp-l2s  ... with --spell 6
# After each: runs/NAME-g0/sort.txt (sort_probe.py: by kind of item, items, place in the answer) and kind.txt.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
cd $R || exit 1
while pgrep -f "g[23]-hom[e].sh" > /dev/null; do sleep 45; done
echo "the tests before are over at $(date +%H:%M:%S)"
for job in "c0 code-sp1 0" "l1 code-sp1 1" "l1o code-sp2 1 --own --own-sure 0.9 --pass-cost 0.05" "l1s code-sp1 1 --spell 6" "l2 code-sp1 2" "l2s code-sp1 2 --spell 6"; do
  set -- $job; n=exp-sp-$1; C=$2; layout=$3; shift 3
  [ -e runs/$n-g0/.scored ] && continue
  SLM_SORT_CHAIN=$layout sh runs/diag/stage2.sh $n - $C code-g3-rec1 exp-long2-ref --boost sort=8 --no-adapt "$@" || { echo "$n FAILED $(date +%H:%M:%S)"; continue; }
  m=$R/runs/$n-g0/model.pt
  (cd runs/diag/$C || exit 1
   SLM_SORT_CHAIN=$layout PYTHONPATH=. $PY -B ../sort_probe.py 120 $m > $R/runs/$n-g0/sort.txt 2>&1
   SLM_SORT_CHAIN=$layout PYTHONPATH=. $PY -B ../kind_probe.py 120 str,arith,sort $m > $R/runs/$n-g0/kind.txt 2>&1)
  echo "$n probed $(date +%H:%M:%S): $(grep 'turns right by items  ' runs/$n-g0/sort.txt | cut -c1-110) | $(grep "answer's middle" runs/$n-g0/sort.txt | cut -c1-70)"
done
echo "sp home tests ended $(date +%H:%M:%S)"
