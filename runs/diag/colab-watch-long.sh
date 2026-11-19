#!/bin/sh
# Waits until a long Colab run (colab_long.sh: one folder, no -g0) is scored, pulling its copies from Drive as they arrive:
#   sh colab-watch-long.sh NAME [hours to wait at most, default 8]
# -> runs/colab/NAME/ (checkpoints, at-10k/ ..., scores), runs/colab/NAME.log, chain*.out
# Ends when runs/colab/NAME/.scored is there (0), when the chain's output says the run failed (1), after the hours (2),
# or when nothing has come from Colab for 25 minutes (3). A line is printed for every kept checkpoint as it arrives.
n=$1; hours=${2:-8}; R=/home/lucas/agents/slm/runs/colab; end=$(( $(date +%s) + hours * 3600 ))
pull() { (cd /home/lucas/agents/weather && timeout 170 mise exec rclone@1.75.2 -- rclone copy "$@" --log-level ERROR > /dev/null 2>&1); }
while [ $(date +%s) -lt $end ]; do
  pull gdrive:slm/$n $R/$n
  pull gdrive:slm $R --max-depth 1 --include "$n*.log" --include "chain*.out"
  if [ -e $R/$n/.scored ]; then
    echo "$n scored on Colab, pulled $(date +%H:%M:%S): rec1 $(grep '^all ' $R/$n/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' $R/$n/eval-code-var2.txt | cut -c1-40)"
    exit 0
  fi
  grep -q "STEP $n FAILED" $R/chain*.out 2>/dev/null && { echo "$n FAILED on Colab: $(grep "STEP $n" $R/chain*.out | tail -2 | cut -c1-200)"; exit 1; }
  if [ -e $R/$n.log ] && [ -z "$(find $R -maxdepth 2 \( -name '*.log' -o -name 'speed_all.out' -o -name 'chain*.out' \) -newermt '-25 minutes' | head -1)" ]; then
    echo "no copy from Colab for 25 minutes at $(date +%H:%M:%S) while waiting for $n (last: $(grep '^step' $R/$n.log | tail -1 | cut -c1-40)): the runtime may have ended"; exit 3
  fi
  sleep 150
done
echo "$n: not scored after $hours hours"; exit 2
