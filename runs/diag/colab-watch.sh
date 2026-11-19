#!/bin/sh
# Waits until a Colab run is scored, pulling its copies from Drive as they arrive (read-only remote, copy only):
#   sh colab-watch.sh NAME [hours to wait at most, default 8]
# -> runs/colab/NAME/, runs/colab/NAME-g0/ (checkpoints, scores), runs/colab/NAME.log, NAME-g0.log, chain*.out
# Ends when runs/colab/NAME-g0/.scored is there (0), when the chain's output says the run failed (1), after the hours (2),
# or when no log has come from Colab for 20 minutes (3).
n=$1; hours=${2:-8}; R=/home/lucas/agents/slm/runs/colab; end=$(( $(date +%s) + hours * 3600 ))
pull() { (cd /home/lucas/agents/weather && timeout 170 mise exec rclone@1.75.2 -- rclone copy "$@" --log-level ERROR > /dev/null 2>&1); }
while [ $(date +%s) -lt $end ]; do
  pull gdrive:slm/$n-g0 $R/$n-g0
  pull gdrive:slm $R --max-depth 1 --include "$n*.log" --include "chain*.out"
  if [ -e $R/$n-g0/.scored ]; then
    pull gdrive:slm/$n $R/$n
    echo "$n scored on Colab, pulled $(date +%H:%M:%S): rec1 $(grep '^all ' $R/$n-g0/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' $R/$n-g0/eval-code-var2.txt | cut -c1-40)"
    exit 0
  fi
  grep -q "STEP $n FAILED\|STEP $n-g0 FAILED" $R/chain*.out 2>/dev/null && { echo "$n FAILED on Colab: $(grep "STEP $n" $R/chain*.out | tail -2 | cut -c1-200)"; exit 1; }
  # a runtime that has ended stops sending copies: end when the newest copy of any log is 20 minutes old
  if ls $R/exp-var*.log > /dev/null 2>&1 && [ -z "$(find $R -maxdepth 1 -name 'exp-var*.log' -newermt '-20 minutes' | head -1)" ]; then
    echo "no copy from Colab for 20 minutes at $(date +%H:%M:%S) while waiting for $n: the runtime may have ended"; exit 3
  fi
  sleep 150
done
echo "$n: not scored after $hours hours"; exit 2
