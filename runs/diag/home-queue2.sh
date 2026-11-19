#!/bin/sh
# The home card's queue for the night of 17-18 November: after the comparison test (runs/diag/cmp-test.sh), the jobs of
# runs/diag/home2.list, one at a time (see the list for the kinds of job).
#   sh runs/diag/home-queue2.sh
# exp-one7.sh (under every job) waits while another training runs and guards host memory.
R=/home/lucas/agents/slm
cd $R || exit 1
while pgrep -f 'cmp-tes[t].sh' > /dev/null; do sleep 30; done
while :; do
  line=$(grep -v '^#' runs/diag/home2.list | while read kind n rest; do
    [ -n "$n" ] || continue
    case $kind in w) mark=runs/$n-g0/.scored ;; *) mark=runs/diag/$n/.scored ;; esac
    [ ! -e $mark ] && ! grep -qx "$n" runs/diag/home.failed 2>/dev/null && { echo "$kind $n $rest"; break; }
  done)
  [ -z "$line" ] && break
  set -- $line; kind=$1; n=$2; shift 2
  echo "QUEUE $kind $n start $(date +%H:%M:%S): $*"
  case $kind in
    w) sh runs/diag/size-two.sh $n - code-var2w code-rec1w "$@"
       grep -q '^all ' runs/$n-g0/eval-code-var2.txt 2>/dev/null || { echo "QUEUE $n FAILED $(date +%H:%M:%S)"; echo "$n" >> runs/diag/home.failed; } ;;
    job) s=$1; shift; sh runs/diag/$s "$@"
       [ -e runs/diag/$n/.scored ] || { echo "QUEUE $n FAILED $(date +%H:%M:%S)"; echo "$n" >> runs/diag/home.failed; } ;;
    *) echo "unknown job: $line"; echo "$n" >> runs/diag/home.failed ;;
  esac
done
echo "QUEUE done $(date +%H:%M:%S)"
