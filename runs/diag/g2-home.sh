#!/bin/sh
# 18 November. The switches of runs/diag/code-g2 (Gemini's list, D083) as second stages of exp-long2-ref, at home, one
# after another: 2,000 steps each at 3e-4 (runs/diag/stage2.sh), to be read beside exp-long2-ref-g0, the same first
# stage's plain second stage. After each: the probes of what the switches are for.
#   sh runs/diag/g2-home.sh        (waits for the own-chain tests to be over)
# near   the overlay read inside the chunk          -> recalls.txt (same-chunk recall)
# turn   a weight on a turn's distance, a head each -> row.txt (sums asked many in a row)
# spell  six letters of a word's spelling, with sort at 8 times its weight, and sortb: the same weight without the
#        letters (a weight raised to see whether a thing can be learned, D071: read sort in kind.txt, not the totals)
# gate   a gate on what a pass reads from the memory -> row.txt
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
cd $R || exit 1
miss=0
while [ ! -e runs/exp-own-cost-g0/.scored ] && [ $miss -lt 2 ]; do
  if pgrep -f "stage[2].sh exp-own-" > /dev/null; then miss=0; else miss=$((miss + 1)); fi
  sleep 45
done
echo "own tests over at $(date +%H:%M:%S)"
for job in "near --near" "turn --turn-decay" "spell --spell 6 --boost sort=8" "sortb --boost sort=8" "gate --read-gate"; do
  set -- $job; n=exp-g2-$1; shift
  [ -e runs/$n-g0/.scored ] && continue
  sh runs/diag/stage2.sh $n - code-g2 code-g2-rec1 exp-long2-ref "$@" || { echo "$n FAILED $(date +%H:%M:%S)"; continue; }
  m=$R/runs/$n-g0/model.pt
  (cd runs/diag/code-g2 || exit 1
   PYTHONPATH=. $PY -B ../row_probe.py 100 add,sub $m > $R/runs/$n-g0/row.txt 2>&1
   PYTHONPATH=. $PY -B ../kind_probe.py 120 str,arith,sort $m > $R/runs/$n-g0/kind.txt 2>&1
   PYTHONPATH=. $PY -B ../near_probe.py $m 60 - > $R/runs/$n-g0/recalls.txt 2>&1)
  echo "$n probed $(date +%H:%M:%S): $(grep 'same chunk' runs/$n-g0/recalls.txt | head -1 | cut -c1-70) | $(grep '^  sort' runs/$n-g0/kind.txt | cut -c1-80) | $(grep '^  add' runs/$n-g0/row.txt | grep -o '16+ before: [0-9]*%')"
done
echo "g2 home tests ended $(date +%H:%M:%S)"
