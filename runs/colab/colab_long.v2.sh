#!/bin/sh
# The long run on Colab: ONE training of STEPS steps (train.py lays out its two stages: chains of thought of up to 7
# steps until half the steps, up to 24 after), kept on Drive as it goes.
#   sh colab_long.sh NAME STEPS CODE CODE-REC1 [train.py options of the model]
# - Its folder and log go to Drive "Colab Notebooks/data/e2e_out/slm/NAME" every 2 minutes.
# - After a runtime reset it carries on: if the runtime has no checkpoint and Drive has one, Drive's copy is taken
#   and training starts again from the step that checkpoint holds (train.py --resume ... --start-step).
# - Every 10,000 steps the checkpoint is kept with its word vectors (runs/NAME/at-10k, at-20k, ...), scored at once
#   on CODE's test set beside the training, and copied to Drive: the curve can be read while it trains.
# - At the end: both test sets, chains by length, unseen wordings; then runs/NAME/.scored.
# Version 2 (18 November, 10:10): version 1 died at step 35,001 of the 70k: train.py's line "step 35001: the second
# stage ..." gave `keep` a step that is not a number, and sh ends a script on that. The training went on alone. So:
# `keep` reads only steps that are numbers, and a training of NAME that is already running is watched, not started twice.
R=/content/slmx; ST=/content/slm/data/tinystories/TinyStoriesV2-GPT4-train.txt
OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"
n=$1; steps=$2; C=$3; C1=$4; shift 4
mkdir -p "$OUT" $R/runs/$n
[ -d $R/$C ] && [ -d $R/$C1 ] || { echo "no code folder $C or $C1"; exit 2; }
cd $R/$C || exit 1
save() {
  mkdir -p "$OUT/$n" && cp $R/runs/$n/* $R/runs/$n/.[a-z]* "$OUT/$n/" 2>/dev/null
  cp $R/runs/$n.log "$OUT"/ 2>/dev/null
}
keep() {  # the checkpoint of step k * 10,000 is on disk for the 1,000 steps after it: keep it in the first 800 of them
  s=$(awk '$1 == "step" && $2 ~ /^[0-9]+$/ { s = $2 } END { print s }' $R/runs/$n.log 2>/dev/null)
  [ -n "$s" ] || return 0
  k=$(( (s - 100) / 10000 )); r=$(( (s - 100) % 10000 ))
  if [ "$s" -ge 10100 ] && [ $r -lt 800 ] && [ ! -d $R/runs/$n/at-${k}0k ]; then
    mkdir -p $R/runs/$n/at-${k}0k.part && cp $R/runs/$n/model.pt $R/runs/$n/vocab.pt $R/runs/$n/at-${k}0k.part/ && mv $R/runs/$n/at-${k}0k.part $R/runs/$n/at-${k}0k
    echo "$n kept at-${k}0k $(date -u +%H:%M:%SZ): $(grep 'eval turns' $R/runs/$n.log | tail -1 | cut -c1-150)"
    ( d=$R/runs/$n/at-${k}0k
      PYTHONPATH=. python -B evaluate.py $d/model.pt > $d/eval-code-var2.txt 2>&1
      mkdir -p "$OUT/$n/at-${k}0k" && cp $d/* "$OUT/$n/at-${k}0k/" ) &
  fi
}
if [ ! -f $R/runs/$n/optim.pt ] && [ -f "$OUT/$n/optim.pt" ]; then
  cp -r "$OUT/$n/." $R/runs/$n/ && cp "$OUT/$n.log" $R/runs/ 2>/dev/null
  echo "$n: taken back from Drive $(date -u +%H:%M:%SZ)"
fi
tries=0
while [ ! -e $R/runs/$n/.trained ]; do
  T=$(pgrep -o -f "train.py --out $R/runs/$n ")
  if [ -n "$T" ]; then  # a training of it runs already (its script died): watch that one; the loop's top then reads how far it got
    echo "STEP $n: its training is running (pid $T): watching it from $(date -u +%H:%M:%SZ)"
    i=0
    while kill -0 $T 2>/dev/null; do
      sleep 20; i=$((i + 1)); keep
      [ $((i % 6)) -eq 0 ] && save
    done
    save
    echo "STEP $n: the watched training ended $(date -u +%H:%M:%SZ): $(tail -n 1 $R/runs/$n.log | cut -c1-100)"
  fi
  start=$(python -c "import torch; print(torch.load('$R/runs/$n/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0
  if [ "$start" -ge "$steps" ]; then touch $R/runs/$n/.trained; break; fi
  if [ "$start" -gt 0 ]; then from="--resume $R/runs/$n/model.pt --start-step $start"; else from=; fi
  echo "STEP $n train start from step $start $(date -u +%H:%M:%SZ): $from $*"
  python train.py --out $R/runs/$n $from --steps $steps --seed 0 --words $R/words.txt --stories $ST "$@" >> $R/runs/$n.log 2>&1 &
  T=$!; i=0
  while kill -0 $T 2>/dev/null; do
    sleep 20; i=$((i + 1)); keep
    [ $((i % 6)) -eq 0 ] && save
  done
  wait $T; rc=$?
  save
  [ $rc -eq 0 ] && { touch $R/runs/$n/.trained; break; }
  tries=$((tries + 1))
  echo "STEP $n stopped rc=$rc $(date -u +%H:%M:%SZ) (try $tries): $(tail -n 1 $R/runs/$n.log | cut -c1-100)"
  [ $tries -ge 5 ] && { echo "STEP $n FAILED"; exit 1; }
done
wait
echo "STEP $n trained $(date -u +%H:%M:%SZ): $(grep 'base weights' $R/runs/$n.log | head -1 | cut -c1-40) $(grep 'eval turns' $R/runs/$n.log | tail -1 | cut -c1-150)"
m=$n
PYTHONPATH=. python -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-var2.txt 2>&1
(cd $R/$C1 && PYTHONPATH=. python -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-rec1.txt 2>&1)
PYTHONPATH=. python -B $R/diag/reach.py $R/runs/$m/model.pt > $R/runs/$m/reach.txt 2>&1
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. python -B $R/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1
for d in $R/runs/$m/at-*; do
  [ -d "$d" ] || continue
  [ -s $d/eval-code-var2.txt ] || PYTHONPATH=. python -B evaluate.py $d/model.pt > $d/eval-code-var2.txt 2>&1
  mkdir -p "$OUT/$m/$(basename $d)" && cp $d/* "$OUT/$m/$(basename $d)/"
done
touch $R/runs/$m/.scored
save
echo "STEP $n scored $(date -u +%H:%M:%SZ): rec1 $(grep '^all ' $R/runs/$m/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' $R/runs/$m/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' $R/runs/$m/unseen2.txt | cut -c1-140)"
