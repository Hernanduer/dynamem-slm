#!/bin/sh
# Sums a column a pass, second layout, on top of v22 (2026-11-16 19:58). exp-v22-sums2: 2,000 steps of v22's recipe
# from runs/diag/code-v22-sums2/ (scratch try42). The first layout (exp-v22-sums) had a pass say the digit of the
# column it pointed at in that same pass: place right 84-90%, digit 42%, answers down (a + b with 3 digits 85 -> 50%).
# What a pass points at comes back a pass later, so here a pass says the digit and carry of the column it has just
# read back and points at the next one; the first pass says the starting carry and points at the last digits.
# Control: exp-v22-ctl. Read: runs/exp-v22-sums2/by-prompt.txt (sums by kind), said.txt (chains whole, items,
# place), held-words.txt, thresholds.txt. Waits for the other queue scripts. Stages go to runs/exp-v22t.log.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
run() {
  name=$1; steps=$3; cd $R/runs/diag/$2 || return 1; shift 3
  tries=0
  while :; do
    while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
    start=$($PY -c "import torch; print(torch.load('$R/runs/$name/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0
    if [ "$start" -ge "$steps" ]; then echo "STEP $name already trained"; return 0; fi
    if [ "$start" -gt 0 ]; then from="--resume $R/runs/$name/model.pt --start-step $start"; else from="--resume $R/runs/v22/model.pt"; fi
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
while pgrep -f 'diag/exp-v22(z2|w|u).sh' > /dev/null; do sleep 15; done
if run exp-v22-sums2 code-v22-sums2 2000; then
  score exp-v22-sums2 code-v22-sums2 by_prompt by-prompt 512; score exp-v22-sums2 code-v22-sums2 said said 256
  score exp-v22-sums2 code-v22-sums2 held_words held-words "192 all"; score exp-v22-sums2 code-v22-sums2 thresholds thresholds 256
  echo "STEP exp-v22-sums2 scored $(date +%H:%M:%S)"
fi
echo "--- the second layout of sums ended $(date +%H:%M:%S)"
