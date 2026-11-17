#!/bin/sh
# exists in two lookups, on top of v22 (2026-11-16 20:07). exp-v22-find: 2,000 steps of v22's recipe from
# runs/diag/code-v22-find/ (scratch try45) with exists at three times its share (6 for 2; the adaptive mix adds).
# v22 answers "is there a file X?" from the listing in one pass and matches the name's first word alone: a missing
# file with a look-alike listed 58% right (19 turns), every other kind 77-100% (runs/v22/exists-why.txt). Here the
# turn thinks after the listing: a pass names the asked file (its first word and what follows, pointing at them in
# the question), and a second pass finds exactly those in the listing and points at them, or the chain ends.
# Beside it: exp-v22-lsmore (the one-pass kind with ten times the practice, the user's suggestion) and
# exp-v22-exists (reading the file: 100%). Control: exp-v22-ctl (80.7% closed loop).
# Read: runs/exp-v22-find/eval-1024.txt (row exists), exists-why.txt, said.txt (row exists), held-words.txt.
# Waits for the other queue scripts. Stages go to runs/exp-v22s.log.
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
while pgrep -f 'diag/exp-v22(u|t|w2).sh' > /dev/null; do sleep 15; done
if run exp-v22-find code-v22-find 2000 --boost chain_multi=12 deref_multi=9 exists=6; then
  score exp-v22-find code-v22-find exists_why exists-why 256; score exp-v22-find code-v22-find said said 256
  score exp-v22-find code-v22-find held_words held-words "192 all"
  cd $R/runs/diag/code-v22-find && $PY evaluate.py $R/runs/exp-v22-find/model.pt --n 256 --len 1024 > $R/runs/exp-v22-find/eval-1024.txt 2>&1
  echo "STEP exp-v22-find scored $(date +%H:%M:%S)"
fi
echo "--- exists in two lookups ended $(date +%H:%M:%S)"
