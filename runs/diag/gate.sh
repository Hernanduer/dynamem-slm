#!/bin/sh
# Holds the home queue (runs/diag/home2.list) until a file is there:  job NAME gate.sh NAME [SECONDS]
# The queue starts the next line the moment a job is scored; a decision that has to be taken between two jobs (which
# data the long run trains on, 18 November) needs the card to wait for it. Release: touch runs/diag/NAME/go
# With SECONDS the gate opens by itself after that long, so that an unanswered gate does not idle the card all night;
# touch runs/diag/NAME/hold keeps it shut past that.
R=/home/lucas/agents/slm; n=$1; limit=${2:-0}; t=0
mkdir -p $R/runs/diag/$n
echo "$n waiting for runs/diag/$n/go $(date +%H:%M:%S)"
while [ ! -e $R/runs/diag/$n/go ]; do
  sleep 5; t=$((t + 5))
  [ "$limit" -gt 0 ] && [ $t -ge "$limit" ] && [ ! -e $R/runs/diag/$n/hold ] && { echo "$n opened by itself after $t s"; break; }
done
touch $R/runs/diag/$n/.scored
echo "$n released $(date +%H:%M:%S)"
