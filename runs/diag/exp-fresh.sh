#!/bin/sh
# From scratch, on everything built tonight (rewritten 21:41, before it was started). Called by exp-fresh-back.sh.
# exp-fresh-a: a new model of v22's configuration (1,063,534 base weights, 4,096 words), 6,000 steps of the from-scratch
# recipe (lr 2e-3, warmup 500, every token looping for the first 40% of the steps) from runs/diag/code-next2/: the tasks
# gives / with, the third layout of a worked-out second thing, sums a column a pass (third layout), the adaptive mix
# counting chains (--adapt-by chains, the default there); exists as in v22. Mix as exp-v22-back2 (chain_and=24 gives=6 with=6).
# Questions, each read at the pass that failed in the fine-tunes from v22:
#   steps-and.txt  "... it stands before the first, at a later pass" (0 of 471) and "what the second thing follows from, named" (0 of 628)
#   sums-why.txt   "a column, both digits there": the digit (40%)
# A fine-tune takes a new layout differently from a fresh training (the user, 20:31); this is the fresh one, and the
# baseline for any change of the model itself (--kv-heads, --feed-rank, --aim-rank: all off here).
# A run stopped by the memory guard is carried on from its last checkpoint.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=$R/runs/diag/code-next2; N=exp-fresh-a
score() {  # diagnostic, output name, arguments
  cd $C && PYTHONPATH=. $PY -B $R/runs/diag/$1.py $R/runs/$N/model.pt $3 $4 > $R/runs/$N/$2.txt 2>&1
}
cd $C || exit 1
tries=0
while :; do
  while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
  start=$($PY -c "import torch; print(torch.load('$R/runs/$N/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0
  if [ "$start" -ge 6000 ]; then echo "STEP $N already trained"; break; fi
  if [ "$start" -gt 0 ]; then from="--resume $R/runs/$N/model.pt --start-step $start"; else from="--words $C/slm/words.txt --in-proj --head 32 --expand 4096"; fi
  (while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-fresh'; break; }; done) & G=$!
  echo "STEP $N start from step $start at $(date +%H:%M:%S)"
  $PY train.py --out $R/runs/$N $from --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 chain_and=24 gives=6 with=6 \
    --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 6000 --seed 0 --batch-tokens 24576 --eval-every 1000 --compile --halt-regret 4 \
    >> $R/runs/$N.log 2>&1; rc=$?
  kill $G 2>/dev/null
  [ $rc -eq 0 ] && { echo "STEP $N trained $(date +%H:%M:%S)"; break; }
  tries=$((tries + 1))
  echo "STEP $N stopped at $(date +%H:%M:%S) (try $tries): $(tail -1 $R/runs/$N.log | cut -c1-80)"
  [ $tries -ge 8 ] && { echo "STEP $N FAILED at $(date +%H:%M:%S)"; exit 1; }
done
score steps_and steps-and; score before_why before-why; score hops_and hops-and; score held_words held-words "192 all"
cd $C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/sums_why.py $R/runs/$N/model.pt > $R/runs/$N/sums-why.txt 2>&1
score said said 256; score by_prompt by-prompt 512
echo "STEP $N scored $(date +%H:%M:%S)"
