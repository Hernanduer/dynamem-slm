#!/bin/sh
# One training run of the night of 16-17 November, with its scoring. Do not edit while a run uses it: write exp-one6.sh.
# exp-one5.sh: waits for a run started by ANY exp-one*.sh (exp-one3.sh did not know exp-one4.sh: a run started out of turn,
# 17 November 00:49) and clears its own end marker when it starts, so a name that was queued and cancelled can be queued again.
# = exp-one.sh + the scoring of runs/diag/instead.py (what a pass says where it should read the word before the key)
#   and of runs/diag/keyed_why.py (the direct lookups keyed by a thought; code-next4 or later, else its file holds the error)
#   and of runs/diag/steps_point.py (chains that point at their next step; code-point or later: there steps-and.txt is the
#   same passes WITHOUT the places read back, which such a model was not trained for).
#
#   sh runs/diag/exp-one5.sh NAME CODE STEPS SEED AFTER FROM [train.py options...] > runs/NAME.sh.log 2>&1
#
#   NAME   the run: runs/NAME/ (checkpoints, scores), runs/NAME.log (training log)
#   CODE   a frozen code folder under runs/diag/ (code-next2, code-near, code-next3, ...)
#   STEPS  the step the run ends at
#   SEED   --seed
#   AFTER  a run to wait for (until runs/AFTER/.ended exists, or its script is gone), or -
#   FROM   -        a new model, the from-scratch recipe (--words CODE/slm/words.txt --in-proj --head 32 --expand 4096)
#          RUN      carried on from runs/RUN/ (model.pt, vocab.pt, optim.pt copied here; --start-step from its optim.pt)
#          ft:RUN   a fine-tune from runs/RUN/model.pt (no curriculum, warmup)
#   options are added after the standing ones, so a later --boost, --words, --lr ... replaces the standing one.
#
# One local training at a time: waits while another train.py runs. Host memory: starts at 5,500 MB available,
# stops the training under 1,000 MB and carries on from its last checkpoint (up to 8 times). The scoring is the
# same as exp-fresh.sh: steps_and, before_why, hops_and, held_words, sums_why (CPU), said, by_prompt.
# (A fine-tune stopped by the guard resumes with --start-step, which train.py reads as a run with a curriculum.)
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
N=$1; C=$R/runs/diag/$2; STEPS=$3; SEED=$4; AFTER=$5; FROM=$6; shift 6
[ -d "$C" ] || { echo "no code folder $C"; exit 2; }
mkdir -p $R/runs/$N; rm -f $R/runs/$N/.ended
trap 'exit 143' TERM INT
trap 'touch $R/runs/$N/.ended' EXIT
if [ "$AFTER" != "-" ]; then
  while [ ! -e $R/runs/$AFTER/.ended ] && pgrep -f "exp-on[e][0-9]*.sh $AFTER " > /dev/null; do sleep 15; done
fi
case "$FROM" in
  -) new="--words $C/slm/words.txt --in-proj --head 32 --expand 4096" ;;
  ft:*) new="--resume $R/runs/${FROM#ft:}/model.pt" ;;
  *) [ -f $R/runs/$N/optim.pt ] || cp $R/runs/$FROM/model.pt $R/runs/$FROM/vocab.pt $R/runs/$FROM/optim.pt $R/runs/$N/ || exit 2; new= ;;
esac
score() {  # diagnostic, output name, arguments
  cd $C && PYTHONPATH=. $PY -B $R/runs/diag/$1.py $R/runs/$N/model.pt $3 $4 > $R/runs/$N/$2.txt 2>&1
}
cd $C || exit 1
tries=0
while :; do
  while pgrep -f 'trai[n].py --out' > /dev/null; do sleep 20; done
  while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
  start=$($PY -c "import torch; print(torch.load('$R/runs/$N/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0
  if [ "$start" -ge "$STEPS" ]; then echo "STEP $N already trained"; break; fi
  if [ "$start" -gt 0 ]; then from="--resume $R/runs/$N/model.pt --start-step $start"; else from="$new"; fi
  (while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f "trai[n].py --out $R/runs/$N "; break; }; done) & G=$!
  echo "STEP $N start from step $start at $(date +%H:%M:%S): $from $*"
  $PY train.py --out $R/runs/$N $from --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 chain_and=24 gives=6 with=6 \
    --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps $STEPS --seed $SEED --batch-tokens 24576 --eval-every 1000 --compile --halt-regret 4 \
    "$@" >> $R/runs/$N.log 2>&1; rc=$?
  kill $G 2>/dev/null
  [ $rc -eq 0 ] && { echo "STEP $N trained $(date +%H:%M:%S)"; break; }
  tries=$((tries + 1))
  echo "STEP $N stopped at $(date +%H:%M:%S) (try $tries): $(tail -1 $R/runs/$N.log | cut -c1-80)"
  [ $tries -ge 8 ] && { echo "STEP $N FAILED at $(date +%H:%M:%S)"; exit 1; }
done
score steps_and steps-and; score before_why before-why; score hops_and hops-and; score held_words held-words "192 all"
cd $C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/sums_why.py $R/runs/$N/model.pt > $R/runs/$N/sums-why.txt 2>&1
score said said 256; score by_prompt by-prompt 512; score keyed_why keyed-why; score steps_point steps-point
cd $C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/instead.py $R/runs/$N/model.pt 20 2> /dev/null > $R/runs/$N/instead.txt
echo "STEP $N scored $(date +%H:%M:%S)"
echo "--- $N ended $(date +%H:%M:%S)"
