#!/bin/sh
# One test run on Colab, trained and scored as colab_w.sh does it, with its text from STORIES and with train.py options
# of its own for the second stage (S2): a switch that comes in with the second stage. 18 November: the read inside a chunk
# from the first step makes a model look everything up through it (exp-mixn-g0, N191); from the second stage on it does
# what it is for (exp-mix1n-g0, N193).
#   STORIES=TEXT S2="--near --fast-near" sh colab_w3.sh NAME CODE CODE-REC1 [train.py options of the new model]
#   NAME       runs/NAME (from scratch, seed 0, 12,000 steps of a 36,000-step schedule: stage one), runs/NAME-g0
#              (2,000 steps at 3e-4: stage two)
#   CODE       the folder to train from and to score var2's conversations with (codew = the base's data,
#              codes = the candidate data of 18 November)
#   CODE-REC1  the folder that scores the older test set (codew-rec1, codes-rec1)
# A run's folder and log are copied to Drive every 2 minutes and when it ends:
#   Drive "Colab Notebooks/data/e2e_out/slm/NAME", ".../NAME-g0" and the two logs beside them.
# A stage that is already trained (its .trained marker) is skipped.
R=/content/slmx; ST=${STORIES:?}
OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"
n=$1; C=$2; C1=$3; shift 3
mkdir -p "$OUT" $R/runs
[ -d $R/$C ] && [ -d $R/$C1 ] || { echo "no code folder $C or $C1"; exit 2; }
cd $R/$C || exit 1
save() {  # run
  mkdir -p "$OUT/$1" && cp $R/runs/$1/* $R/runs/$1/.[a-z]* "$OUT/$1/" 2>/dev/null
  cp $R/runs/$1.log "$OUT"/ 2>/dev/null
}
train() {  # run, train.py options
  m=$1; shift
  [ -e $R/runs/$m/.trained ] && { echo "STEP $m already trained"; return 0; }
  mkdir -p $R/runs/$m
  echo "STEP $m train start $(date -u +%H:%M:%SZ): $*"
  python train.py --out $R/runs/$m "$@" >> $R/runs/$m.log 2>&1 &
  T=$!; i=0
  while kill -0 $T 2>/dev/null; do
    sleep 20; i=$((i + 1))
    [ $((i % 6)) -eq 0 ] && save $m
  done
  wait $T; rc=$?
  [ $rc -eq 0 ] && touch $R/runs/$m/.trained
  save $m
  echo "STEP $m train end rc=$rc $(date -u +%H:%M:%SZ): $(grep 'base weights' $R/runs/$m.log | head -1 | cut -c1-40) $(grep 'eval turns' $R/runs/$m.log | tail -1 | cut -c1-150)"
  return $rc
}
train $n --steps 36000 --seed 0 --stop-at 12000 --words $R/words.txt --stories $ST "$@" || { echo "STEP $n FAILED"; exit 1; }
train $n-g0 --resume $R/runs/$n/model.pt --steps 2000 --seed 0 --lr 3e-4 --warmup 100 --stories $ST $S2 || { echo "STEP $n-g0 FAILED"; exit 1; }
m=$n-g0
PYTHONPATH=. python -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-var2.txt 2>&1
(cd $R/$C1 && PYTHONPATH=. python -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-rec1.txt 2>&1)
PYTHONPATH=. python -B $R/diag/reach.py $R/runs/$m/model.pt > $R/runs/$m/reach.txt 2>&1
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. python -B $R/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1
touch $R/runs/$m/.scored
save $m
echo "STEP $n scored $(date -u +%H:%M:%SZ): rec1 $(grep '^all ' $R/runs/$m/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' $R/runs/$m/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' $R/runs/$m/unseen2.txt | cut -c1-140)"
