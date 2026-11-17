#!/bin/sh
# Tests on top of v22 (2026-11-16 evening), each v22 + 2,000 steps of v22's recipe from a frozen copy, one at a
# time, against the same steps on v22's own code:
#   exp-v22-ctl      runs/diag/code-v22/           the control
#   exp-v22-derived  runs/diag/code-v22-derived/   second things of two-premise rules that are worked out (DERIVED)
#   exp-v22-sums     runs/diag/code-v22-sums/      sums and differences a column a pass (columns)
#   exp-v22-chain    runs/diag/code-v22/           --p-chain 1: positions with a chain of thought always explored
# Waits for runs/v22.sh. Stages go to runs/exp-v22x.log.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
while pgrep -f 'runs/v2[2].sh' > /dev/null; do sleep 15; done
grep -q "^STEP v22 scored at" $R/runs/v22.out || { echo "v22 did not finish: not starting"; exit 1; }
run() {
  name=$1; cd $R/runs/diag/$2 || return 1; shift 2
  while [ "$(free -m | awk 'NR==2{print $7}')" -lt 3500 ]; do sleep 20; done
  (while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-v22'; break; }; done) & G=$!
  echo "STEP $name start $(date +%H:%M:%S)"
  $PY train.py --out $R/runs/$name --resume $R/runs/v22/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
    --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile --halt-regret 4 "$@" \
    > $R/runs/$name.log 2>&1; rc=$?
  kill $G 2>/dev/null
  [ $rc -eq 0 ] && echo "STEP $name trained $(date +%H:%M:%S)" || { echo "STEP $name FAILED at $(date +%H:%M:%S)"; tail -3 $R/runs/$name.log; }
  return $rc
}
score() {  # model, code folder, diagnostic, output name, arguments
  cd $R/runs/diag/$2 && PYTHONPATH=. $PY -B $R/runs/diag/$3.py $R/runs/$1/model.pt $5 $6 > $R/runs/$1/$4.txt 2>&1
}
if run exp-v22-ctl code-v22; then
  score exp-v22-ctl code-v22 held_words held-words "192 all"; score exp-v22-ctl code-v22 thresholds thresholds 256
  score exp-v22-ctl code-v22-derived hops_and hops-and-derived; score exp-v22-ctl code-v22-sums by_prompt by-prompt 512
  echo "STEP exp-v22-ctl scored $(date +%H:%M:%S)"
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
