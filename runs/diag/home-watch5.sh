#!/bin/sh
# The watcher of the home sort-chain tests (18 November):   sh runs/diag/home-watch5.sh [hours, default 5]
# As home-watch4.sh, for sp-home2.sh's runs still to come and sp3-home.sh's two (those wait for scan.txt as well).
# Ends (0) at each run newly scored AND probed, naming it (names already told: runs/diag/.home-seen); 1 at a FAILED
# line in a run's script log; 3 after the hours. Start it again after each notification.
R=/home/lucas/agents/slm; cd $R || exit 1
end=$(( $(date +%s) + ${1:-5} * 3600 )); touch runs/diag/.home-seen
while [ $(date +%s) -lt $end ]; do
  for n in exp-sp-l2 exp-sp-l2s exp-sp-l3 exp-sp-l3o; do
    probed=1
    case $n in exp-sp-l3*) grep -q "its own way, all" runs/$n-g0/scan.txt 2>/dev/null || probed=0 ;; esac
    if [ $probed = 1 ] && [ -e runs/$n-g0/.scored ] && grep -q "^  sort" runs/$n-g0/kind.txt 2>/dev/null && ! grep -qx "$n" runs/diag/.home-seen; then
      echo "$n" >> runs/diag/.home-seen
      echo "home: $n scored $(date +%H:%M:%S): rec1 $(grep '^all ' runs/$n-g0/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' runs/$n-g0/eval-code-var2.txt | cut -c1-40) | $(grep '^  sort' runs/$n-g0/kind.txt | cut -c1-90)"
      exit 0
    fi
    if grep -q "FAILED\|Traceback" runs/$n-g0.sh.log runs/$n-g0.log 2>/dev/null && ! grep -qx "$n-failed" runs/diag/.home-seen; then
      echo "$n-failed" >> runs/diag/.home-seen
      echo "home: $n FAILED: $(grep -h 'FAILED\|Error' runs/$n-g0.sh.log runs/$n-g0.log 2>/dev/null | tail -n 2 | cut -c1-200)"; exit 1
    fi
  done
  sleep 30
done
exit 3
