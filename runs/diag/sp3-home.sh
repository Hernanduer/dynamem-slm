#!/bin/sh
# 18 November (D087; my addition after the letter chain's diagnosis, N177). The comparison chain for `sort`
# (runs/diag/code-sp3, layout 3: the least of the items not said yet, found a comparison a pass; checks
# runs/diag/sp3_checks.py), as second stages of exp-long2-ref at home, after the six tests of sp-home2.sh:
#   sh runs/diag/sp3-home.sh
# As those: sort at 8 times its weight (a test of whether it can be learned, D071; nothing changes in the recipe) and
# a mix that is not adapted. Beside exp-sp-c0 (no chain) and exp-sp-l1 (the letter chain).
#   exp-sp-l3   layout 3
#   exp-sp-l3o  layout 3 with --own --own-sure 0.9 --pass-cost 0.05 (the model's own shorter chain, or none, is what
#               is taught where it answers a word right and surely: the user's "shorting the chain and just answering")
# After each: runs/NAME-g0/sort.txt (sort_probe.py), kind.txt and scan.txt (sort_scan.py: each pass by itself, and
# the model's own chains by the word's place in the answer).
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
cd $R || exit 1
while pgrep -f "sp-hom[e]2.sh" > /dev/null; do sleep 30; done
echo "the tests before are over at $(date +%H:%M:%S)"
for job in "l3" "l3o --own --own-sure 0.9 --pass-cost 0.05"; do
  set -- $job; n=exp-sp-$1; shift
  [ -e runs/$n-g0/.scored ] && continue
  SLM_SORT_CHAIN=3 sh runs/diag/stage2.sh $n - code-sp3 code-g3-rec1 exp-long2-ref --boost sort=8 --no-adapt "$@" || { echo "$n FAILED $(date +%H:%M:%S)"; continue; }
  m=$R/runs/$n-g0/model.pt
  (cd runs/diag/code-sp3 || exit 1
   SLM_SORT_CHAIN=3 PYTHONPATH=. $PY -B ../sort_probe.py 120 $m > $R/runs/$n-g0/sort.txt 2>&1
   SLM_SORT_CHAIN=3 PYTHONPATH=. $PY -B ../kind_probe.py 120 str,arith,sort $m > $R/runs/$n-g0/kind.txt 2>&1
   SLM_SORT_CHAIN=3 PYTHONPATH=. $PY -B ../sort_scan.py 60 $m > $R/runs/$n-g0/scan.txt 2>&1)
  echo "$n probed $(date +%H:%M:%S): $(grep 'turns right by items  ' runs/$n-g0/sort.txt | cut -c1-110) | $(grep "answer's middle" runs/$n-g0/sort.txt | cut -c1-70)"
done
echo "sp3 home tests ended $(date +%H:%M:%S)"
