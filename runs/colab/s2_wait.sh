#!/bin/sh
# Runs colab_s2.sh while chain6.sh sits in its job `wait s2-mix1n 890` (a line of chain6.list), and ends that wait
# when the run is scored.   setsid nohup sh s2_wait.sh > s2_wait.out 2>&1 < /dev/null &
# exp-mix1n-g0: exp-mix1's first stage (the mixed text, no read) with the read inside a chunk (by keys, the tree's
# form: codef3) from the second stage on; beside exp-mix1-g0 (the same first stage, no read) and exp-mixn-g0.
R=/content/slmx; OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"
i=0
while [ $i -lt 1440 ] && ! pgrep -x -f "sleep 890" > /dev/null; do sleep 5; i=$((i + 1)); done  # two hours at most for the queue to reach its wait
pgrep -x -f "sleep 890" > /dev/null || { echo "the queue did not reach its wait: not run $(date -u +%H:%M:%SZ)"; exit 1; }
STORIES=$R/text/mix1-train.txt sh $R/colab_s2.sh exp-mix1n exp-mix1 codef3 codeg-rec1 --near --fast-near > $R/s2-mix1n.out 2>&1
cp $R/s2-mix1n.out "$OUT"/ 2>/dev/null
pkill -x -f "sleep 890" && echo "the queue's wait ended $(date -u +%H:%M:%SZ)"
