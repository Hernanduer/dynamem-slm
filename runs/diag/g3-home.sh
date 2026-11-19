#!/bin/sh
# 18 November. The last item of Gemini's list (D083): each query head of the loop also reads its token's own earlier
# passes (runs/diag/code-g3 = code-g2 + --own-past, 24 weights), as a second stage of exp-long2-ref, at home, after
# the tests of runs/diag/g2-home.sh. Beside exp-long2-ref-g0; read the long chains (reach.txt), bool, the sums.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
cd $R || exit 1
while pgrep -f "g2-hom[e].sh" > /dev/null; do sleep 45; done
echo "g2 tests over at $(date +%H:%M:%S)"
n=exp-g3-past
sh runs/diag/stage2.sh $n - code-g3 code-g3-rec1 exp-long2-ref --own-past || { echo "$n FAILED $(date +%H:%M:%S)"; exit 1; }
m=$R/runs/$n-g0/model.pt
(cd runs/diag/code-g3 || exit 1
 PYTHONPATH=. $PY -B ../row_probe.py 100 add,sub $m > $R/runs/$n-g0/row.txt 2>&1
 PYTHONPATH=. $PY -B ../kind_probe.py 120 str,arith,sort $m > $R/runs/$n-g0/kind.txt 2>&1)
echo "$n probed $(date +%H:%M:%S): $(grep '^  add' runs/$n-g0/row.txt | grep -o '16+ before: [0-9]*%')"
