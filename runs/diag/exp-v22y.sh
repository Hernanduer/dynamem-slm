#!/bin/sh
# One more test on top of v22, after runs/diag/exp-v22x.sh: `exists` asks the harness. "is there a file X?" is
# answered by reading X and seeing whether the file or an error comes back (runs/diag/code-v22-exists/, LOOK =
# "read"), where it listed the files and looked through the listing: 75-78% in every model so far, 81-91% with
# 1-3 files listed and 56% with 4-8 (runs/diag/exists_why.py on v21).
# exp-v22-exists: v22 + 2,000 steps; control exp-v22-ctl (its exists row is the listing kind).
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=$R/runs/diag/code-v22-exists
while pgrep -f 'diag/exp-v22[x].sh' > /dev/null; do sleep 15; done
test -s $R/runs/v22/model.pt || { echo "no runs/v22/model.pt"; exit 1; }
while [ "$(free -m | awk 'NR==2{print $7}')" -lt 3500 ]; do sleep 20; done
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-v22-exists'; break; }; done) & G=$!
cd $C || exit 1
echo "STEP exp-v22-exists start $(date +%H:%M:%S)"
$PY train.py --out $R/runs/exp-v22-exists --resume $R/runs/v22/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
  --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile --halt-regret 4 \
  > $R/runs/exp-v22-exists.log 2>&1 || { echo "STEP exp-v22-exists FAILED at $(date +%H:%M:%S)"; tail -3 $R/runs/exp-v22-exists.log; kill $G 2>/dev/null; exit 1; }
kill $G 2>/dev/null
echo "STEP exp-v22-exists trained $(date +%H:%M:%S)"
PYTHONPATH=. $PY -B $R/runs/diag/held_words.py $R/runs/exp-v22-exists/model.pt 192 all > $R/runs/exp-v22-exists/held-words.txt 2>&1
$PY evaluate.py $R/runs/exp-v22-exists/model.pt --n 256 --len 1024 > $R/runs/exp-v22-exists/eval-1024.txt 2>&1
cd $R/runs/diag/code-v22 && $PY evaluate.py $R/runs/exp-v22-ctl/model.pt --n 256 --len 1024 > $R/runs/exp-v22-ctl/eval-1024.txt 2>&1
echo "STEP exp-v22-exists scored $(date +%H:%M:%S)"
