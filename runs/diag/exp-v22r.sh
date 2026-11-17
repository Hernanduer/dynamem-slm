#!/bin/sh
# A learned projection on the thought read-back (2026-11-16 21:08), then the from-scratch test.
# exp-v22-feed: exp-v22-back2 + 3,000 steps of its own recipe and mix, from runs/diag/code-v22-feed/ with
# --feed-rank 32 (slm.model.SLM.feeds: beside the unit-by-unit scaling `fed`, a thought read back passes through a
# projection of rank 32 a slot, starting at nothing; +21,504 base weights = 1,085,038). Proposed by the Gemini review
# (docs/reviews/2026-11-16-gemini-carbon-high.md, A2) for what exp-v22-back2 showed: a word before the key is read
# when the key is in the prompt (86%) and never when it is a thought (0 of 471, 0 of 628).
# Read runs/exp-v22-feed/steps-and.txt against runs/exp-v22-back2/steps-and.txt: the rows "... it stands before the
# first, at a later pass" and "what the second thing follows from, named".
# Then runs/diag/exp-fresh-back.sh (the same question from scratch). Waits for exp-v22q.sh. Stages: runs/exp-v22r.log.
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
# First (added 21:12): exp-v22-sums3, v22 + 2,000 steps from runs/diag/code-v22-sums3/: the sums layout of exp-v22-sums2 with one
# fix: where a number has no digit in a column, its end of the pointer rests on the sign between the numbers, not on the
# other number's digit (205 - 3 read back at the hundreds as 205 - 203 does; found by the review). Read by-prompt.txt, said.txt.
if run exp-v22-sums3 code-v22-sums3 2000 v22; then
  score exp-v22-sums3 code-v22-sums3 by_prompt by-prompt 512; score exp-v22-sums3 code-v22-sums3 said said 256
  score exp-v22-sums3 code-v22-sums3 held_words held-words "192 all"
  echo "STEP exp-v22-sums3 scored $(date +%H:%M:%S)"
fi
if run exp-v22-feed code-v22-feed 3000 exp-v22-back2 --boost chain_multi=12 deref_multi=9 chain_and=24 gives=6 with=6 --feed-rank 32; then
  score exp-v22-feed code-v22-feed steps_and steps-and; score exp-v22-feed code-v22-feed before_why before-why; score exp-v22-feed code-v22-feed hops_and hops-and
  score exp-v22-feed code-v22-feed held_words held-words "192 all"
  echo "STEP exp-v22-feed scored $(date +%H:%M:%S)"
fi
echo "--- the read-back projection test ended $(date +%H:%M:%S)"
sh $R/runs/diag/exp-fresh-back.sh > $R/runs/exp-fresh-back.sh.log 2>&1
