#!/bin/sh
# Runs speed_near3.sh while chain6.sh sits in its job `wait speed-near3 1190` (a line of chain6.list), and ends that
# wait when the measurement is over.   setsid nohup sh speed_wait3.sh > speed_wait3.out 2>&1 < /dev/null &
R=/content/slmx; OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm/speed-near3"
i=0
while [ $i -lt 1440 ] && ! pgrep -x -f "sleep 1190" > /dev/null; do sleep 5; i=$((i + 1)); done  # two hours at most for the queue to reach its wait
pgrep -x -f "sleep 1190" > /dev/null || { echo "the queue did not reach its wait: no measurement $(date -u +%H:%M:%SZ)"; exit 1; }
mkdir -p $R/speed-near3 "$OUT"
sh $R/speed_near3.sh > $R/speed-near3/speed_all.out 2>&1
cp $R/speed-near3/speed_all.out "$OUT"/ 2>/dev/null
pkill -x -f "sleep 1190" && echo "the queue's wait ended $(date -u +%H:%M:%SZ)"
