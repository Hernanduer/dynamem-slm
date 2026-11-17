#!/bin/sh
# Step 1 of the plan of 2026-11-16 17:12: measurements on v21 that need no training, then the early end of story batches timed.
R=/home/lucas/agents/slm; O=$R/runs/speed/push23; PY=$R/.venv/bin/python
cd $R || exit 1
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1200 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping" >> $O/step1.log; pkill -f 'bench_[a-z]*[.]py'; pkill -f 'diag/threshold[s].py'; pkill -f 'diag/first_wron[g].py'; break; }; done) & G=$!
echo "--- started $(date +%H:%M:%S)" > $O/step1.log
PYTHONPATH=. timeout 900 $PY -B runs/diag/thresholds.py runs/v21/model.pt 256 > runs/v21/thresholds.txt 2>&1; echo "--- thresholds: exit $? at $(date +%H:%M:%S)" >> $O/step1.log
PYTHONPATH=. timeout 900 $PY -B runs/diag/first_wrong.py runs/v21/model.pt 256 > runs/v21/first-wrong.txt 2>&1; echo "--- first wrong token: exit $? at $(date +%H:%M:%S)" >> $O/step1.log
: > $O/bench-rest.log
for turn in 1 2 3; do
  PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "stories not forced" --repeat 1 --story-share 0 2>&1 | grep p_seq >> $O/bench-rest.log
  PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "and their batches end early" --repeat 1 --story-share 0 --rest 2>&1 | grep p_seq >> $O/bench-rest.log
  PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "compiled, stories not forced" --repeat 1 --story-share 0 --compile 2>&1 | grep p_seq >> $O/bench-rest.log
  PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "compiled, batches end early" --repeat 1 --story-share 0 --rest --compile 2>&1 | grep p_seq >> $O/bench-rest.log
done
kill $G 2>/dev/null
echo "--- ended $(date +%H:%M:%S)" >> $O/step1.log
