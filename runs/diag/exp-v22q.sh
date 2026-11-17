#!/bin/sh
# One queue for the tests still to run on v22 (2026-11-16 20:18), in the order they matter. It replaces
# exp-v22t.sh, exp-v22w2.sh and exp-v22s.sh, which were stopped while they waited, and waits for exp-v22u.sh
# (exp-v22-words is training). One training at a time; a run starts with 5.5 GB of host memory available and
# resumes itself after a guard stop. run NAME CODEFOLDER STEPS BASEMODEL [options].
#   exp-v22-back2   code-v22-back2   3,000 steps on from exp-v22-back (not from v22). Third layout of a worked-out
#                   second thing: a second thing that is not said is always looked up, `d p` or `nothing p`.
#                   exp-v22-back answers "what gives p?" 72% and "what goes with x?" (before x) 95%, names a second
#                   thing written before the first 39% (v22 0.6%), and at the worked-out pass says `no p` (0 of 611).
#   exp-v22-sums2   code-v22-sums2   2,000 steps on v22: a pass says the digit of the column it has just read back.
#   exp-v22-find    code-v22-find    2,000 steps on v22: exists in two lookups (name the asked file, find it listed).
#   exp-v22-lsmore  code-v22         2,000 steps on v22: exists in one pass at ten times its share (the user's suggestion).
# Stages go to runs/exp-v22q.log.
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
while pgrep -f 'diag/exp-v22[u].sh' > /dev/null; do sleep 15; done
if run exp-v22-back2 code-v22-back2 3000 exp-v22-back --boost chain_multi=12 deref_multi=9 chain_and=24 gives=6 with=6; then
  score exp-v22-back2 code-v22-back2 before_why before-why; score exp-v22-back2 code-v22-back2 steps_and steps-and; score exp-v22-back2 code-v22-back2 hops_and hops-and
  score exp-v22-back code-v22-back2 steps_and steps-and-back2; score exp-v22-back code-v22-back2 hops_and hops-and-back2
  score exp-v22-back2 code-v22-back2 held_words held-words "192 all"; score exp-v22-back2 code-v22-back2 thresholds thresholds 256
  score exp-v22-back2 code-v22-back2 said said 256
  cd $R/runs/diag/code-v22-back2 && $PY evaluate.py $R/runs/exp-v22-back2/model.pt --n 256 --len 1024 > $R/runs/exp-v22-back2/eval-1024.txt 2>&1
  echo "STEP exp-v22-back2 scored $(date +%H:%M:%S)"
fi
if run exp-v22-sums2 code-v22-sums2 2000 v22; then
  score exp-v22-sums2 code-v22-sums2 by_prompt by-prompt 512; score exp-v22-sums2 code-v22-sums2 said said 256
  score exp-v22-sums2 code-v22-sums2 held_words held-words "192 all"; score exp-v22-sums2 code-v22-sums2 thresholds thresholds 256
  echo "STEP exp-v22-sums2 scored $(date +%H:%M:%S)"
fi
if run exp-v22-find code-v22-find 2000 v22 --boost chain_multi=12 deref_multi=9 exists=6; then
  score exp-v22-find code-v22-find exists_why exists-why 256; score exp-v22-find code-v22-find said said 256
  score exp-v22-find code-v22-find held_words held-words "192 all"
  cd $R/runs/diag/code-v22-find && $PY evaluate.py $R/runs/exp-v22-find/model.pt --n 256 --len 1024 > $R/runs/exp-v22-find/eval-1024.txt 2>&1
  echo "STEP exp-v22-find scored $(date +%H:%M:%S)"
fi
if run exp-v22-lsmore code-v22 2000 v22 --boost chain_multi=12 deref_multi=9 exists=20; then
  score exp-v22-lsmore code-v22 held_words held-words "192 all"; score exp-v22-lsmore code-v22 exists_why exists-why 256
  score exp-v22-ctl code-v22 exists_why exists-why 256
  cd $R/runs/diag/code-v22 && $PY evaluate.py $R/runs/exp-v22-lsmore/model.pt --n 256 --len 1024 > $R/runs/exp-v22-lsmore/eval-1024.txt 2>&1
  echo "STEP exp-v22-lsmore scored $(date +%H:%M:%S)"
fi
echo "--- the queue on v22 ended $(date +%H:%M:%S)"
