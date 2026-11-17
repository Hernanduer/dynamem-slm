#!/bin/sh
# Review item 2.4 (arithmetic with carries): sums and differences think a column a pass, from the right, each pass
# saying the column's digit and its carry and pointing at the column's two digits (`columns`, frozen code
# runs/diag/code-push24-sums/). exp-sums: the model of exp-tasks + 2,000 steps on that task file. Its control is
# exp-derived-ctl: the same model + the same steps on the task file of push 24 (sub and add have rows there too,
# so the adaptive mix gives both runs more of them). Waits for exp-derived: one training at a time.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=$R/runs/diag/code-push24-sums
while pgrep -f 'diag/exp-derive[d].sh' > /dev/null; do sleep 10; done
test -s $R/runs/exp-tasks/model.pt || { echo "no runs/exp-tasks/model.pt"; exit 1; }
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-sums'; break; }; done) & G=$!
cd $C || exit 1
echo "STEP exp-sums start $(date +%H:%M:%S)"
$PY train.py --out $R/runs/exp-sums --resume $R/runs/exp-tasks/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
  --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile \
  > $R/runs/exp-sums.log 2>&1 || { echo "STEP exp-sums FAILED at $(date +%H:%M:%S)"; tail -5 $R/runs/exp-sums.log; kill $G 2>/dev/null; exit 1; }
echo "STEP exp-sums trained $(date +%H:%M:%S)"
PYTHONPATH=. $PY -B $R/runs/diag/by_prompt.py $R/runs/exp-sums/model.pt 512 > $R/runs/exp-sums/by-prompt-push24.txt 2>&1
PYTHONPATH=. $PY -B $R/runs/diag/thresholds.py $R/runs/exp-sums/model.pt 256 > $R/runs/exp-sums/thresholds-push24.txt 2>&1
PYTHONPATH=. $PY -B $R/runs/diag/said.py $R/runs/exp-sums/model.pt 256 > $R/runs/exp-sums/said-sums.txt 2>&1
kill $G 2>/dev/null
echo "STEP exp-sums done $(date +%H:%M:%S)"
