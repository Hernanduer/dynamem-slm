#!/bin/sh
# One watcher for the home tests of 18 November (the own-chain tests, runs/diag/g2-home.sh, g3-home.sh), which tell
# nothing until their whole queue ends:   sh runs/diag/home-watch2.sh [hours, default 5]
# Ends (0) at each run newly scored AND probed, naming it (names already told: runs/diag/.home-seen); 3 after the hours.
# Start it again after each notification.
R=/home/lucas/agents/slm; cd $R || exit 1
end=$(( $(date +%s) + ${1:-5} * 3600 )); touch runs/diag/.home-seen
done_() {  # a run's last file is complete
  case $1 in
    exp-g2-*) grep -q "^the test set" runs/$1-g0/recalls.txt 2>/dev/null ;;
    exp-g3-*) [ -e runs/$1-g0/.scored ] && grep -q "^  sort" runs/$1-g0/kind.txt 2>/dev/null ;;
    *) [ -e runs/$1-g0/.scored ] ;;
  esac
}
while [ $(date +%s) -lt $end ]; do
  for n in exp-own-cost exp-g2-near exp-g2-turn exp-g2-spell exp-g2-sortb exp-g2-gate exp-g3-past; do
    if done_ $n && ! grep -qx "$n" runs/diag/.home-seen; then
      echo "$n" >> runs/diag/.home-seen
      echo "home: $n scored $(date +%H:%M:%S): rec1 $(grep '^all ' runs/$n-g0/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' runs/$n-g0/eval-code-var2.txt | cut -c1-40)"; exit 0
    fi
  done
  grep -l "FAILED" /dev/null runs/exp-g2-*-g0.sh.log 2>/dev/null | head -1 | grep -q . && ! grep -qx "failed-told" runs/diag/.home-seen && { echo "failed-told" >> runs/diag/.home-seen; echo "home: a run FAILED: $(grep -h FAILED runs/exp-g2-*-g0.sh.log | tail -n 1 | cut -c1-120)"; exit 1; }
  sleep 30
done
exit 3
