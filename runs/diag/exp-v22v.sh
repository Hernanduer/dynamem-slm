#!/bin/sh
# A larger vocabulary, on top of v22 (2026-11-16 19:32; the user, D043: "we should probably increase the words
# anyways"). exp-v22-words: v22 takes 4,096 more words (8,192 in all: runs/diag/code-v22-words/words8k.txt, the
# old list with the next most common words of 200 MB of the stories after it, none under three letters), then
# 2,000 steps of v22's recipe from runs/diag/code-v22-words/ (the tree at 19:30 + slm.model.grow, train.py --grow,
# slm.tasks.SPAN). The table is memory: base weights stay 1,063,534. Control: exp-v22-ctl (the same steps, 4,096 words).
# Read: "eval stories" in runs/exp-v22-words.log against runs/exp-v22-ctl.log (bits a character compare across
# vocabularies), tokens a second and peak memory there; runs/exp-v22-words/new-words.txt (questions with the words
# it had and with the new ones), held-words.txt, thresholds.txt, eval-1024.txt.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
run() {
  name=$1; cd $R/runs/diag/$2 || return 1; shift 2
  tries=0
  while :; do
    while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
    start=$($PY -c "import torch; print(torch.load('$R/runs/$name/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0
    if [ "$start" -ge 2000 ]; then echo "STEP $name already trained"; return 0; fi
    if [ "$start" -gt 0 ]; then from="--resume $R/runs/$name/model.pt --start-step $start"; else from="--resume $R/runs/v22/model.pt"; fi
    (while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-v22'; break; }; done) & G=$!
    echo "STEP $name start from step $start at $(date +%H:%M:%S)"
    $PY train.py --out $R/runs/$name $from --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
      --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile --halt-regret 4 "$@" \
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
while pgrep -f 'diag/exp-v22z[2].sh|diag/exp-v22[w].sh' > /dev/null; do sleep 15; done
if run exp-v22-words code-v22-words --grow $R/runs/diag/code-v22-words/words8k.txt; then
  score exp-v22-words code-v22-words new_words new-words 192; score exp-v22-words code-v22-words held_words held-words "192 all"
  score exp-v22-words code-v22-words thresholds thresholds 256
  cd $R/runs/diag/code-v22-words && $PY evaluate.py $R/runs/exp-v22-words/model.pt --n 256 --len 1024 > $R/runs/exp-v22-words/eval-1024.txt 2>&1
  echo "STEP exp-v22-words scored $(date +%H:%M:%S)"
fi
echo "--- the vocabulary test ended $(date +%H:%M:%S)"
