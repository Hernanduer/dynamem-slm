#!/bin/sh
# The tests on top of v22, third script (2026-11-16 19:19; after exp-v22x.sh / exp-v22y.sh, which could not carry
# a stopped run on, and exp-v22z.sh, which restarted a run as soon as 3.5 GB of host memory were free: a training
# takes about 3.3 GB itself, so beside the user's engine jobs it fell under the guard's 1 GB within seconds, twice).
# Here a run starts only when 5.5 GB are available, and a run the guard stops waits for that again and resumes
# from its last checkpoint (every 1,000 steps). Each is v22 + 2,000 steps of v22's recipe from a frozen copy:
#   exp-v22-ctl      runs/diag/code-v22/           the control: trained and scored by exp-v22z.sh (19:13)
#   exp-v22-exists   runs/diag/code-v22-exists/    "is there a file X?" answered by reading X
#   exp-v22-derived  runs/diag/code-v22-derived/   second things of two-premise rules that are worked out
#   exp-v22-sums     runs/diag/code-v22-sums/      sums and differences a column a pass
#   exp-v22-chain    runs/diag/code-v22/           --p-chain 1
# Stages go to runs/exp-v22z2.log.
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
if run exp-v22-exists code-v22-exists; then
  score exp-v22-exists code-v22-exists held_words held-words "192 all"
  cd $R/runs/diag/code-v22-exists && $PY evaluate.py $R/runs/exp-v22-exists/model.pt --n 256 --len 1024 > $R/runs/exp-v22-exists/eval-1024.txt 2>&1
  echo "STEP exp-v22-exists scored $(date +%H:%M:%S)"
fi
if run exp-v22-derived code-v22-derived; then
  score exp-v22-derived code-v22-derived hops_and hops-and-derived; score exp-v22-derived code-v22-derived steps_and steps-and-derived
  score exp-v22-derived code-v22 held_words held-words "192 all"; score exp-v22-derived code-v22 thresholds thresholds 256
  score v22 code-v22-derived hops_and hops-and-derived
  echo "STEP exp-v22-derived scored $(date +%H:%M:%S)"
fi
if run exp-v22-sums code-v22-sums; then
  score exp-v22-sums code-v22-sums by_prompt by-prompt 512; score exp-v22-sums code-v22-sums said said-sums 256
  score exp-v22-sums code-v22 held_words held-words "192 all"; score exp-v22-sums code-v22 thresholds thresholds 256
  echo "STEP exp-v22-sums scored $(date +%H:%M:%S)"
fi
if run exp-v22-chain code-v22 --p-chain 1; then
  score exp-v22-chain code-v22 held_words held-words "192 all"; score exp-v22-chain code-v22 thresholds thresholds 256
  score exp-v22-chain code-v22 said said 256; score exp-v22-ctl code-v22 said said 256
  echo "STEP exp-v22-chain scored $(date +%H:%M:%S)"
fi
echo "--- tests on v22 ended $(date +%H:%M:%S)"
