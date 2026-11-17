#!/bin/sh
# exp-fresh-a carried on from step 6,000 to 12,000 (2026-11-16 23:03), in a folder of its own (exp-fresh-a's files stay).
# Why: at step 6,000 from scratch a chain's later passes are at 6% in all three runs (a, b, c), so none could say whether
# a fresh model learns to read the word before a thought, or to add the two digits a pointer reads back. The unchanged
# model (a) is the one whose first-pass lookups had begun. Same code (runs/diag/code-next2/), mix and seed.
# Not the schedule of a 12,000-step run: exp-fresh-a's learning rate had come down to nothing at its step 6,000, and
# here it starts again at the middle of a cosine laid out for 12,000 (about 1e-3), with p_seq back at 0.83. A second
# half-run, then, good for "does it form at all" and not for a score to compare with a run of 12,000 steps.
# Read steps-and.txt (later passes; "... it stands before the first"; "what the second thing follows from, named"),
# before-why.txt and sums-why.txt against runs/exp-fresh-a/. Stages go to runs/exp-fresh-a2.sh.log.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=$R/runs/diag/code-next2; N=exp-fresh-a2
score() {  # diagnostic, output name, arguments
  cd $C && PYTHONPATH=. $PY -B $R/runs/diag/$1.py $R/runs/$N/model.pt $3 $4 > $R/runs/$N/$2.txt 2>&1
}
mkdir -p $R/runs/$N
[ -f $R/runs/$N/optim.pt ] || cp $R/runs/exp-fresh-a/model.pt $R/runs/exp-fresh-a/vocab.pt $R/runs/exp-fresh-a/optim.pt $R/runs/$N/
cd $C || exit 1
tries=0
while :; do
  while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
  start=$($PY -c "import torch; print(torch.load('$R/runs/$N/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0
  if [ "$start" -ge 12000 ]; then echo "STEP $N already trained"; break; fi
  if [ "$start" -gt 0 ]; then from="--resume $R/runs/$N/model.pt --start-step $start"; else from="--words $C/slm/words.txt --in-proj --head 32 --expand 4096"; fi
  (while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-fresh'; break; }; done) & G=$!
  echo "STEP $N start from step $start at $(date +%H:%M:%S)"
  $PY train.py --out $R/runs/$N $from --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 chain_and=24 gives=6 with=6 \
    --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 12000 --seed 0 --batch-tokens 24576 --eval-every 1000 --compile --halt-regret 4 \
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
echo "--- the carried-on from-scratch run ended $(date +%H:%M:%S)"
