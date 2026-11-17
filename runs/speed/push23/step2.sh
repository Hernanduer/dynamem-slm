#!/bin/sh
# The early end of story batches timed again (the first timing never set the flag), then step 2 of the plan:
# the gate experiments of runs/diag/exp-gate.sh. A guard stops them if the host runs short of memory.
R=/home/lucas/agents/slm; O=$R/runs/speed/push23; PY=$R/.venv/bin/python
cd $R || exit 1
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping" >> $O/step2.log; pkill -f 'bench_[a-z]*[.]py'; pkill -f 'code-push23/trai[n].py'; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-gate'; break; }; done) & G=$!
echo "--- started $(date +%H:%M:%S)" > $O/step2.log
: > $O/bench-rest.log
for turn in 1 2 3; do
  PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "stories not forced" --repeat 1 --story-share 0 2>&1 | grep p_seq >> $O/bench-rest.log
  PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "and their batches end early" --repeat 1 --story-share 0 --rest 2>&1 | grep p_seq >> $O/bench-rest.log
  PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "compiled, stories not forced" --repeat 1 --story-share 0 --compile 2>&1 | grep p_seq >> $O/bench-rest.log
  PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "compiled, batches end early" --repeat 1 --story-share 0 --rest --compile 2>&1 | grep p_seq >> $O/bench-rest.log
done
echo "--- early end timed $(date +%H:%M:%S)" >> $O/step2.log
sh runs/diag/exp-gate.sh >> $O/step2.log 2>&1
kill $G 2>/dev/null
echo "--- ended $(date +%H:%M:%S)" >> $O/step2.log
