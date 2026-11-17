#!/bin/sh
# One more test on top of v22, after runs/diag/exp-v22z2.sh (2026-11-16 19:25): the user's suggestion for `exists`,
# "it might just need more training on how the tool works" (D044). exp-v22-lsmore: v22 + 2,000 steps of v22's
# recipe and code (runs/diag/code-v22/: exists lists the files and looks through the listing) with exists given
# ten times its share of the mix (--boost exists=20, where it has 2; the adaptive mix can raise it five times more).
# Control: exp-v22-ctl (the same steps at the normal share); the other way of doing the task: exp-v22-exists.
# Second start (20:01): the first was stopped at step 200, with the card shared at a quarter of its speed, to let the
# test of reading backward go first (runs/diag/exp-v22u.sh); this script now waits for exp-v22u.sh and exp-v22t.sh.
# Read: runs/exp-v22-lsmore/held-words.txt and eval-1024.txt (row exists), exists-why.txt (by length of listing).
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
while pgrep -f 'diag/exp-v22(u|t).sh' > /dev/null; do sleep 15; done
if run exp-v22-lsmore code-v22 --boost chain_multi=12 deref_multi=9 exists=20; then
  score exp-v22-lsmore code-v22 held_words held-words "192 all"; score exp-v22-lsmore code-v22 exists_why exists-why 512
  score exp-v22-ctl code-v22 exists_why exists-why 512; score v22 code-v22 exists_why exists-why 512
  cd $R/runs/diag/code-v22 && $PY evaluate.py $R/runs/exp-v22-lsmore/model.pt --n 256 --len 1024 > $R/runs/exp-v22-lsmore/eval-1024.txt 2>&1
  echo "STEP exp-v22-lsmore scored $(date +%H:%M:%S)"
fi
echo "--- exists with more practice ended $(date +%H:%M:%S)"
