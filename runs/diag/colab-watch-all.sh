#!/bin/sh
# One watcher for every run on Colab: pulls Drive's copies (read-only remote, copy only) and ends at the first run that is
# newly scored, naming it; start it again for the next.
#   sh runs/diag/colab-watch-all.sh [hours to wait at most, default 10]
# Scored = a .scored marker in a run's folder on Drive (NAME-g0 for a test run, NAME for a long run). The runs already seen
# are listed in runs/colab/.seen. Also pulled each round: the logs, the chains' outputs, the speed batches' lines.
# Ends 0 at a newly scored run (its folder, and NAME's for NAME-g0, pulled whole), 1 at a new "FAILED" line in a chain's
# output, 3 when nothing has come from Colab for 25 minutes, 2 after the hours.
hours=${1:-10}; R=/home/lucas/agents/slm/runs/colab; end=$(( $(date +%s) + hours * 3600 ))
pull() { (cd /home/lucas/agents/weather && timeout 170 mise exec rclone@1.75.2 -- rclone copy "$@" --log-level ERROR > /dev/null 2>&1); }
touch $R/.seen $R/.failed-seen
while [ $(date +%s) -lt $end ]; do
  pull gdrive:slm $R --max-depth 2 --include "/*.log" --include "/chain*.out" --include "/*/.scored" --include "/speed*/speed_all.out"
  pull gdrive:slm/laps $R/laps --max-depth 2 --include "/*/*.log" --include "/*/order.txt" --include "/*/summary.txt" --include "/*/bytype.txt"  # (20 Nov: lap jobs write nothing else for an hour)
  pull gdrive:slm/pack-2026-11-20 $R/pack-out --include "chain10.out" --include "chain10.list"
  for f in $R/*/.scored; do
    [ -e "$f" ] || continue
    n=$(basename $(dirname $f))
    grep -qx "$n" $R/.seen && continue
    pull gdrive:slm/$n $R/$n
    case $n in *-g0) pull gdrive:slm/${n%-g0} $R/${n%-g0} ;; esac
    echo "$n" >> $R/.seen
    echo "$n scored on Colab, pulled $(date +%H:%M:%S): rec1 $(grep '^all ' $R/$n/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' $R/$n/eval-code-var2.txt | cut -c1-40)"
    exit 0
  done
  bad=$(grep -h "FAILED" $R/chain*.out $R/pack-out/chain10.out 2>/dev/null | grep -vxF -f $R/.failed-seen | head -1)
  [ -n "$bad" ] && { echo "$bad" >> $R/.failed-seen; echo "on Colab at $(date +%H:%M:%S): $bad"; exit 1; }
  if [ -z "$(find $R -maxdepth 3 \( -name '*.log' -o -name 'speed_all.out' -o -name 'chain*.out' -o -name 'order.txt' \) -newermt '-25 minutes' | head -1)" ]; then
    echo "no copy from Colab for 25 minutes at $(date +%H:%M:%S): the runtime may have ended (last lines: $(tail -n 1 $R/pack-out/chain10.out 2>/dev/null | cut -c1-120))"; exit 3
  fi
  sleep 120
done
echo "no newly scored run after $hours hours"; exit 2
