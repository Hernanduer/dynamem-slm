#!/bin/sh
# Wait for a set of speed runs on Colab (speed_all.sh there): every 2 minutes pull Drive e2e_out/slm/NAME into runs/colab/NAME.
#   sh colab-speed-watch.sh NAME [hours]     ends 0 when speed_all.out there says "SPEED done", 2 after the hours (default 3)
n=$1; hours=${2:-3}
R=/home/lucas/agents/slm
pull() { (cd /home/lucas/agents/weather && timeout 170 mise exec rclone@1.75.2 -- rclone copy "$@" --log-level ERROR > /dev/null 2>&1); }
end=$(( $(date +%s) + hours * 3600 ))
mkdir -p $R/runs/colab/$n
while [ $(date +%s) -lt $end ]; do
  pull gdrive:slm/$n $R/runs/colab/$n
  if grep -q 'SPEED done' $R/runs/colab/$n/speed_all.out 2>/dev/null; then
    echo "$n: speed runs done on Colab, pulled $(date +%H:%M)"; exit 0
  fi
  sleep 120
done
echo "$n: not done after $hours hours"; exit 2
