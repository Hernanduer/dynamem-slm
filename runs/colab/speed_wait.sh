#!/bin/sh
# Waits for the long run to be scored, then runs speed_near.sh while chain5.sh sits in its job `wait speed-near 1790`
# (the line after the long run in chain5.list), and ends that wait when the measurement is over.
#   setsid nohup sh speed_wait.sh > speed_wait.out 2>&1 < /dev/null &
R=/content/slmx; OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm/speed-near"
while [ ! -e $R/runs/exp-long1/.scored ]; do sleep 5; done
i=0
while [ $i -lt 24 ] && ! pgrep -x -f "sleep 1790" > /dev/null; do sleep 5; i=$((i + 1)); done  # the queue has to be in its wait
pgrep -x -f "sleep 1790" > /dev/null || { echo "the queue is not waiting: no measurement $(date -u +%H:%M:%SZ)"; exit 1; }
mkdir -p $R/speed-near "$OUT"
sh $R/speed_near.sh > $R/speed-near/speed_all.out 2>&1
cp $R/speed-near/speed_all.out "$OUT"/ 2>/dev/null
pkill -x -f "sleep 1790" && echo "the queue's wait ended $(date -u +%H:%M:%SZ)"
