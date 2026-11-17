#!/bin/sh
# The vocabulary test again with new words that start apart (2026-11-16 20:28). exp-v22-words2: v22 takes the same
# 4,096 words, their vectors starting with half the spread of its rare words (slm.model.grow noise 0.5, where
# exp-v22-words had 0.1), then 2,000 steps of v22's recipe from runs/diag/code-v22-words2/. exp-v22-words: questions
# with new words training draws 94.4%, with new words held out of it 79.2% (their vectors were nearly one). Untrained,
# on the CPU: 78% with noise 0.1, 93% with 0.5. Read runs/exp-v22-words2/new-words.txt against exp-v22-words's, and
# 'eval stories' in the log. Waits for exp-v22q.sh. Stages go to runs/exp-v22p.log.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
run() {
  name=$1; steps=$3; base=$4; cd $R/runs/diag/$2 || return 1; shift 4
  tries=0
  while :; do
    while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
    start=$($PY -c "import torch; print(torch.load('$R/runs/$name/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0
    if [ "$start" -ge "$steps" ]; then echo "STEP $name already trained"; return 0; fi
    if [ "$start" -gt 0 ]; then from="--resume $R/runs/$name/model.pt --start-step $start"; else from="--resume $R/runs/$base/model.pt"; fi
    (while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-v22'; break; }; done) & G=$!
    echo "STEP $name start from step $start at $(date +%H:%M:%S)"
    $PY train.py --out $R/runs/$name $from --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
      --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps $steps --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile --halt-regret 4 "$@" \
      >> $R/runs/$name.log 2>&1; rc=$?
    kill $G 2>/dev/null
    [ $rc -eq 0 ] && { echo "STEP $name trained $(date +%H:%M:%S)"; return 0; }
    tries=$((tries + 1))
    echo "STEP $name stopped at $(date +%H:%M:%S) (try $tries): $(tail -1 $R/runs/$name.log | cut -c1-80)"
    [ $tries -ge 8 ] && { echo "STEP $name FAILED at $(date +%H:%M:%S)"; return 1; }
  done
}
score() {  # model, code folder, diagnostic, output name, arguments
  cd $R/runs/diag/$2 && PYTHONPATH=. $PY -B $R/runs/diag/$3.py $R/runs/$1/model.pt $5 $6 > $R/runs/$1/$4.txt 2>&1
}
while pgrep -f 'diag/exp-v22[q].sh' > /dev/null; do sleep 15; done
if run exp-v22-words2 code-v22-words2 2000 v22 --grow $R/runs/diag/code-v22-words2/words8k.txt; then
  score exp-v22-words2 code-v22-words2 new_words new-words 192; score exp-v22-words2 code-v22-words2 held_words held-words "192 all"
  cd $R/runs/diag/code-v22-words2 && $PY evaluate.py $R/runs/exp-v22-words2/model.pt --n 256 --len 1024 > $R/runs/exp-v22-words2/eval-1024.txt 2>&1
  echo "STEP exp-v22-words2 scored $(date +%H:%M:%S)"
fi
echo "--- the second vocabulary test ended $(date +%H:%M:%S)"
