#!/bin/sh
# Dispatcher (rewritten 21:38, before it was started): waits for the queue, runs the short test of exp-v22-aim.sh, then the
# from-scratch run of exp-fresh.sh, which may be rewritten until the short test ends. Stages go to runs/exp-fresh-back.sh.log.
R=/home/lucas/agents/slm
while pgrep -f 'diag/exp-v22[q].sh' > /dev/null; do sleep 15; done
sh $R/runs/diag/exp-v22-aim.sh
sh $R/runs/diag/exp-fresh.sh
echo "--- the from-scratch test ended $(date +%H:%M:%S)"
