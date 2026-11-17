#!/bin/sh
# Has the model learned its rules or its word lists? v21 answers 96.1% of the test conversations asked with each
# task's own short list of words, 79.8% with long lists and 76.7% with held-out words (runs/diag/held_words.py;
# english 97.8 / 59.5 / 46.9, logic 92.9 / 61.3 / 61.2).
# exp-open: v21 + 2,000 steps of the recipe of exp-tasks on the task file of runs/diag/code-push25/ (= push 24 +
# World.open: half the time a question takes its atoms, ranked names and variables from the whole vocabulary and a
# passage its people, things and places from the names and things of the story corpus, slm/pools.txt; one word in
# eight held out). Control: exp-tasks, the same steps on push 24's task file.
# Read runs/{exp-open,exp-tasks,v21}/held-words.txt: the column "held-out words" says whether a rule transfers to
# words never drawn in training; the column "short lists" whether opening the lists costs the old questions.
R=/home/lucas/agents/slm; C=$R/runs/diag/code-push25; PY=$R/.venv/bin/python
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-open'; break; }; done) & G=$!
cd $C || exit 1
echo "STEP exp-open start $(date +%H:%M:%S)"
$PY train.py --out $R/runs/exp-open --resume $R/runs/v21/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
  --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile \
  > $R/runs/exp-open.log 2>&1 || { echo "STEP exp-open FAILED at $(date +%H:%M:%S)"; tail -5 $R/runs/exp-open.log; kill $G 2>/dev/null; exit 1; }
echo "STEP exp-open trained $(date +%H:%M:%S)"
for m in exp-open exp-tasks v21; do
  test -s $R/runs/$m/model.pt && PYTHONPATH=. $PY -B $R/runs/diag/held_words.py $R/runs/$m/model.pt 192 all > $R/runs/$m/held-words.txt 2>&1
  echo "STEP $m asked with long lists and held-out words $(date +%H:%M:%S)"
done
PYTHONPATH=. $PY -B $R/runs/diag/said.py $R/runs/exp-open/model.pt 256 > $R/runs/exp-open/said-open.txt 2>&1
$PY evaluate.py $R/runs/exp-open/model.pt --n 256 --len 1024 > $R/runs/exp-open/eval-1024.txt 2>&1
cd $R/runs/diag/code-push24
PYTHONPATH=. $PY -B $R/runs/diag/thresholds.py $R/runs/exp-open/model.pt 256 > $R/runs/exp-open/thresholds-push24.txt 2>&1
PYTHONPATH=. $PY -B $R/runs/diag/by_prompt.py $R/runs/exp-open/model.pt 512 > $R/runs/exp-open/by-prompt-push24.txt 2>&1
kill $G 2>/dev/null
echo "STEP exp-open done $(date +%H:%M:%S)"
