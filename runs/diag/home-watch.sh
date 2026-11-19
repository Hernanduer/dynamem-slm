#!/bin/sh
# One watcher for the home queue (runs/diag/home-queue2.sh does not tell when a job ends):
#   sh runs/diag/home-watch.sh [hours]
# Ends (0) at each job of runs/diag/home2.list newly scored (its mark: runs/diag/NAME/.scored for a `job`,
# runs/NAME-g0/.scored for a `w`), naming it; the names already told are kept in runs/diag/.home-seen.
# Ends 1 on a new line in runs/diag/home.failed, 2 when the queue's shell is gone and nothing is new, 3 after the hours.
R=/home/lucas/agents/slm; cd $R || exit 1
end=$(( $(date +%s) + ${1:-10} * 3600 )); touch runs/diag/.home-seen
failed=$(wc -l < runs/diag/home.failed 2>/dev/null || echo 0)
while [ $(date +%s) -lt $end ]; do
  for n in $(grep -v '^#' runs/diag/home2.list | awk '$1 == "job" {print "job:" $2} $1 == "w" {print "w:" $2}'); do
    k=${n%%:*}; name=${n#*:}
    [ $k = job ] && mark=runs/diag/$name/.scored || mark=runs/$name-g0/.scored
    if [ -e $mark ] && ! grep -qx "$name" runs/diag/.home-seen; then
      echo "$name" >> runs/diag/.home-seen
      echo "home: $name scored $(date +%H:%M:%S)"; exit 0
    fi
  done
  now=$(wc -l < runs/diag/home.failed 2>/dev/null || echo 0)
  [ "$now" -gt "$failed" ] && { echo "home: FAILED $(tail -n 1 runs/diag/home.failed)"; exit 1; }
  ps -eo args | grep -q "^sh runs/diag/home-queue2[.]sh" || { echo "home: the queue has ended $(date +%H:%M:%S)"; exit 2; }
  sleep 30
done
exit 3
