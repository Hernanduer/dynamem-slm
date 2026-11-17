#!/bin/sh
# Are the rules the model's, or its 48 words'? v21 answers 99.6% of implication chains about the 48 pool words
# and 56-59% of the same chains about other words of its vocabulary (runs/diag/other_words.py: "yes" 20-25%).
# exp-wide: v21 + 2,000 steps of the recipe of exp-tasks on the task file of runs/diag/code-push24-wide/
# (= push 24 + World.pool: half the implication questions take their names from the whole vocabulary, one word in
# eight held out). Control: exp-tasks, the same steps on push 24's task file.
# Read runs/{exp-wide,exp-tasks,v21}/other-words.txt: the rows "held out" say whether the rule transfers to words
# never used as names; the rows "the 48 pool words" whether widening costs the old questions anything.
R=/home/lucas/agents/slm; C=$R/runs/diag/code-push24-wide; PY=$R/.venv/bin/python
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-wide'; break; }; done) & G=$!
cd $C || exit 1
echo "STEP exp-wide start $(date +%H:%M:%S)"
$PY train.py --out $R/runs/exp-wide --resume $R/runs/v21/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
  --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile \
  > $R/runs/exp-wide.log 2>&1 || { echo "STEP exp-wide FAILED at $(date +%H:%M:%S)"; tail -5 $R/runs/exp-wide.log; kill $G 2>/dev/null; exit 1; }
echo "STEP exp-wide trained $(date +%H:%M:%S)"
for m in exp-wide exp-tasks v21; do
  test -s $R/runs/$m/model.pt && PYTHONPATH=. $PY -B $R/runs/diag/other_words.py $R/runs/$m/model.pt 48 > $R/runs/$m/other-words.txt 2>&1
  echo "STEP $m asked with other words $(date +%H:%M:%S)"
done
PYTHONPATH=. $PY -B $R/runs/diag/said.py $R/runs/exp-wide/model.pt 256 > $R/runs/exp-wide/said-wide.txt 2>&1
$PY evaluate.py $R/runs/exp-wide/model.pt --n 256 --len 1024 > $R/runs/exp-wide/eval-1024.txt 2>&1
cd $R/runs/diag/code-push24
PYTHONPATH=. $PY -B $R/runs/diag/thresholds.py $R/runs/exp-wide/model.pt 256 > $R/runs/exp-wide/thresholds-push24.txt 2>&1
PYTHONPATH=. $PY -B $R/runs/diag/by_prompt.py $R/runs/exp-wide/model.pt 512 > $R/runs/exp-wide/by-prompt-push24.txt 2>&1
kill $G 2>/dev/null
echo "STEP exp-wide done $(date +%H:%M:%S)"
