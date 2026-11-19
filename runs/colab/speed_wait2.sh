#!/bin/sh
# Runs speed_near2.sh while chain5.sh sits in its job `wait speed-near2 1490` (a line of chain5.list), and ends that
# wait when the measurement is over.   setsid nohup sh speed_wait2.sh > speed_wait2.out 2>&1 < /dev/null &
R=/content/slmx; OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm/speed-near2"
i=0
while [ $i -lt 1440 ] && ! pgrep -x -f "sleep 1490" > /dev/null; do sleep 5; i=$((i + 1)); done  # two hours at most for the queue to reach its wait
pgrep -x -f "sleep 1490" > /dev/null || { echo "the queue did not reach its wait: no measurement $(date -u +%H:%M:%SZ)"; exit 1; }
mkdir -p $R/speed-near2 "$OUT"
sh $R/speed_near2.sh > $R/speed-near2/speed_all.out 2>&1
cp $R/speed-near2/speed_all.out "$OUT"/ 2>/dev/null
pkill -x -f "sleep 1490" && echo "the queue's wait ended $(date -u +%H:%M:%SZ)"
