#!/bin/sh
# Waits until a chain on Colab says it is done, pulling its output from Drive: sh colab-chain-watch.sh chain4 [hours, default 12]
# Ends 0 at "CHAIN ... done", 3 when nothing has come from Colab for 25 minutes after the chain's output was first seen, 2 after the hours.
c=$1; hours=${2:-12}; R=/home/lucas/agents/slm/runs/colab; end=$(( $(date +%s) + hours * 3600 ))
pull() { (cd /home/lucas/agents/weather && timeout 170 mise exec rclone@1.75.2 -- rclone copy "$@" --log-level ERROR > /dev/null 2>&1); }
while [ $(date +%s) -lt $end ]; do
  pull gdrive:slm $R --max-depth 1 --include "$c.out" --include "*.log"
  grep -q "^CHAIN .* done" $R/$c.out 2>/dev/null && { echo "$c done on Colab $(date +%H:%M:%S): $(tail -n 3 $R/$c.out | cut -c1-160)"; exit 0; }
  if [ -e $R/$c.out ] && [ -z "$(find $R -maxdepth 2 \( -name '*.log' -o -name 'speed_all.out' -o -name 'chain*.out' \) -newermt '-25 minutes' | head -1)" ]; then
    echo "no copy from Colab for 25 minutes at $(date +%H:%M:%S) while waiting for $c: the runtime may have ended"; exit 3
  fi
  sleep 240
done
echo "$c: not done after $hours hours"; exit 2
