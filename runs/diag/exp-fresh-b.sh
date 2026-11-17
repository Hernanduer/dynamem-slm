#!/bin/sh
# From scratch with shared keys and values (2026-11-16 21:55): the twin of exp-fresh-a (runs/diag/exp-fresh.sh).
# exp-fresh-b: the same code (runs/diag/code-next2/), recipe, mix, seed and 6,000 steps, a new model with --kv-heads 2:
# 2 heads of keys and values shared by the 6 query heads, 934,510 base weights (129,024 fewer). Its speed is known
# (7-9% more tokens a second untrained); what it costs in what the model learns is not: this pair is the first measure.
# One seed each: the spread between two seeds of one recipe is about 2 points overall and 10 or more on one task, so
# only differences beyond that count. Read held-words.txt, steps-and.txt, sums-why.txt, hops-and.txt against exp-fresh-a.
# Waits for exp-fresh-back.sh (the dispatcher of exp-fresh-a). Stages go to runs/exp-fresh-b.sh.log.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; C=$R/runs/diag/code-next2; N=exp-fresh-b
score() {  # diagnostic, output name, arguments
  cd $C && PYTHONPATH=. $PY -B $R/runs/diag/$1.py $R/runs/$N/model.pt $3 $4 > $R/runs/$N/$2.txt 2>&1
}
while pgrep -f 'diag/exp-fresh-bac[k].sh' > /dev/null; do sleep 15; done
cd $C || exit 1
tries=0
while :; do
  while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
  start=$($PY -c "import torch; print(torch.load('$R/runs/$N/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0
  if [ "$start" -ge 6000 ]; then echo "STEP $N already trained"; break; fi
  if [ "$start" -gt 0 ]; then from="--resume $R/runs/$N/model.pt --start-step $start"; else from="--words $C/slm/words.txt --in-proj --head 32 --expand 4096 --kv-heads 2"; fi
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
echo "--- the from-scratch twin ended $(date +%H:%M:%S)"
