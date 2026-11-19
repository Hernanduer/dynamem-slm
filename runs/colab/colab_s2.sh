#!/bin/sh
# A second stage alone on Colab, from a first stage that is there: 2,000 steps at 3e-4 with train.py options of its own
# (a switch that comes in with the second stage), scored as colab_w.sh scores a run.
#   STORIES=TEXT sh colab_s2.sh NAME FROM CODE CODE-REC1 [train.py options of the second stage]
#   NAME   runs/NAME-g0        FROM   runs/FROM/model.pt, a first stage of 12,000 steps
# 18 November: exp-mixn-g0 (the read inside a chunk from the first step, on the mixed text) answers `who` 48% and
# `color` 66%; exp-mix1-g0 (no read) 92% and 96%. Does the read do that when it comes in with the second stage?
R=/content/slmx; ST=${STORIES:?}
OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"
n=$1; from=$2; C=$3; C1=$4; shift 4
m=$n-g0
[ -d $R/$C ] && [ -d $R/$C1 ] && [ -f $R/runs/$from/model.pt ] || { echo "no code folder $C or $C1, or no runs/$from/model.pt"; exit 2; }
[ -e $R/runs/$m ] && [ ! -e $R/runs/$m/.s2 ] && { echo "runs/$m is there and is not this script's: choose another name"; exit 2; }
cd $R/$C || exit 1
mkdir -p $R/runs/$m "$OUT/$m"; touch $R/runs/$m/.s2
save() { cp $R/runs/$m/* $R/runs/$m/.[a-z]* "$OUT/$m/" 2>/dev/null; cp $R/runs/$m.log "$OUT"/ 2>/dev/null; }
if [ ! -e $R/runs/$m/.trained ]; then
  echo "STEP $m train start $(date -u +%H:%M:%SZ): from $from, $ST $*"
  python train.py --out $R/runs/$m --resume $R/runs/$from/model.pt --steps 2000 --seed 0 --lr 3e-4 --warmup 100 --stories $ST "$@" >> $R/runs/$m.log 2>&1 &
  T=$!; i=0
  while kill -0 $T 2>/dev/null; do
    sleep 20; i=$((i + 1))
    [ $((i % 6)) -eq 0 ] && save
  done
  wait $T; rc=$?
  [ $rc -eq 0 ] && touch $R/runs/$m/.trained
  save
  echo "STEP $m train end rc=$rc $(date -u +%H:%M:%SZ): $(grep 'base weights' $R/runs/$m.log | head -1 | cut -c1-40) $(grep 'eval turns' $R/runs/$m.log | tail -1 | cut -c1-150) | $(grep '^step' $R/runs/$m.log | tail -1 | sed 's/.*p_seq [0-9.]* *//')"
  [ $rc -eq 0 ] || { echo "STEP $m FAILED"; exit 1; }
fi
PYTHONPATH=. python -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-var2.txt 2>&1
(cd $R/$C1 && PYTHONPATH=. python -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-rec1.txt 2>&1)
PYTHONPATH=. python -B $R/diag/reach.py $R/runs/$m/model.pt > $R/runs/$m/reach.txt 2>&1
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. python -B $R/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1
touch $R/runs/$m/.scored
save
echo "STEP $n scored $(date -u +%H:%M:%SZ): rec1 $(grep '^all ' $R/runs/$m/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' $R/runs/$m/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' $R/runs/$m/unseen2.txt | cut -c1-140)"
