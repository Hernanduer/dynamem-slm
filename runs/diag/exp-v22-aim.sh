#!/bin/sh
# A projection on what a pointer reads back, tried on sums (2026-11-16 21:26). Called by exp-fresh-back.sh before its own run.
# exp-v22-sums-aim: v22 + 2,000 steps from runs/diag/code-v22-aim/ (the sums layout of code-v22-sums3) with --aim-rank 32
# (slm.model.SLM.repoint: beside the unit-by-unit scaling `aimed`, each of the two states read back passes through a
# projection of rank 32 of its own, starting at nothing; +21,504 base weights = 1,085,038).
# Why: runs/diag/sums_why.py on exp-v22-sums2: the place is right 99.7-100% of the time, the digit of a column with
# both digits there 38.6% (carry 89.4%), with one digit there 56.3%. The two digits come back as two states scaled
# unit by unit and added. Read runs/exp-v22-sums-aim/sums-why.txt against the same on exp-v22-sums3 (no projection).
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
if run exp-v22-sums-aim code-v22-aim 2000 v22 --aim-rank 32; then
  cd $R/runs/diag/code-v22-aim && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/sums_why.py $R/runs/exp-v22-sums-aim/model.pt > $R/runs/exp-v22-sums-aim/sums-why.txt 2>&1
  score exp-v22-sums-aim code-v22-aim by_prompt by-prompt 512; score exp-v22-sums-aim code-v22-aim said said 256
  score exp-v22-sums-aim code-v22-aim held_words held-words "192 all"
  echo "STEP exp-v22-sums-aim scored $(date +%H:%M:%S)"
fi
