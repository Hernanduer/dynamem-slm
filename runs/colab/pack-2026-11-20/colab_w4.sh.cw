#!/bin/sh
# 20 November 2026. One test run on Colab as runs/diag/size-six.sh makes it at home, from the pack of 20 November
# (runs/colab/pack-2026-11-20/README.md): 12,000 steps of a 36,000-step schedule from scratch (seed 0) as NAME, then
# 2,000 steps at 3e-4 as NAME-g0, then the scores: evaluate.py from EVAL (eval-code-var2.txt) and from EVAL-REC1
# (eval-code-rec1.txt), reach.py and unseen.py from EVAL, and eval-own.txt from CODE where CODE's slm/tasks.py differs.
#   S2="second-stage options" sh colab_w4.sh NAME CODE EVAL EVAL-REC1 [first-stage options]
#   CODE, EVAL, EVAL-REC1: folders of the pack (code-cot3ds, code-t1-cot3ds, code-t1-rec1-cot3ds ...). Their slm/model.py
#   must be one file (checked). The word list is the pack's words/8193-plural.txt; the text is the mixed text ($MIX).
# A runtime can end at any moment: the run's folder and log are copied to Drive e2e_out/slm/NAME every 2 minutes, and its
# last checkpoint as one set (ck/: model.pt, optim.pt, vocab.pt, ck.md5 written last). On a new runtime a first stage that
# was cut off goes on from that checkpoint (--resume --start-step, as exp-one8.sh at home); a cut second stage (2,000
# steps) starts again from the first stage's model, because train.py reads --start-step as a run with a curriculum.
# A stage that is trained (.trained, here or on Drive) is not trained again; scoring is redone until .scored exists.
RR=${RR:-/content/slmx}; P=${P:-$RR/pack-2026-11-20}; OUT=${OUT:-"/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"}
PY=${PY:-python}; MIX=${MIX:-$RR/text/mix1-train.txt}; W=$P/words/8193-plural.txt
TICK=${TICK:-20}; EVERY=${EVERY:-6}   # a look every 20 s, a copy to Drive every 6 looks
n=$1; C=$P/$2; E=$P/$3; C1=$P/$4; shift 4
for d in "$C" "$E" "$C1"; do [ -f "$d/slm/model.py" ] && [ -f "$d/evaluate.py" ] || { echo "no code folder $d"; exit 2; }; done
[ -f "$C/train.py" ] && [ -f "$W" ] && [ -s "$MIX" ] || { echo "no $C/train.py, $W or $MIX"; exit 2; }
cmp -s "$C/slm/model.py" "$E/slm/model.py" || { echo "$C and $E differ in slm/model.py"; exit 2; }
cmp -s "$C/slm/model.py" "$C1/slm/model.py" || { echo "$C and $C1 differ in slm/model.py"; exit 2; }
mkdir -p "$OUT" $RR/runs
save() {  # run: its folder and log to Drive
  mkdir -p "$OUT/$1" && cp $RR/runs/$1/* $RR/runs/$1/.[a-z]* "$OUT/$1/" 2>/dev/null
  cp $RR/runs/$1.log "$OUT"/ 2>/dev/null
  ck $1
}
ck() {  # run: its last checkpoint to Drive as one set, when it is whole (optim.pt is written after model.pt) and did not move
  d=$RR/runs/$1; s=$d.snap
  [ -f $d/model.pt ] && [ -f $d/optim.pt ] && [ -f $d/vocab.pt ] || return 0
  [ $d/model.pt -nt $d/optim.pt ] && return 0                  # model.pt of a new step, its optim.pt not yet written
  st=$(stat -c '%y %s' $d/model.pt $d/optim.pt | tr '\n' ' ')
  [ "$st" = "$(cat $s/stat 2>/dev/null)" ] && return 0          # this set is on Drive already
  rm -rf $s.part && mkdir -p $s.part && cp $d/model.pt $d/optim.pt $d/vocab.pt $s.part/ || return 0
  [ "$st" = "$(stat -c '%y %s' $d/model.pt $d/optim.pt | tr '\n' ' ')" ] || { rm -rf $s.part; return 0; }   # moved during the copy
  (cd $s.part && md5sum model.pt optim.pt vocab.pt > ck.md5) && echo "$st" > $s.part/stat
  rm -rf $s && mv $s.part $s
  mkdir -p "$OUT/$1/ck" && rm -f "$OUT/$1/ck/ck.md5" && cp $s/model.pt $s/optim.pt $s/vocab.pt "$OUT/$1/ck/" && cp $s/ck.md5 "$OUT/$1/ck/"
}
back() {  # run: on a new runtime, its trained folder or its last whole checkpoint back from Drive
  m=$1; d=$RR/runs/$m
  [ -e $d/.trained ] && return 0
  if [ -e "$OUT/$m/.trained" ]; then
    mkdir -p $d && cp "$OUT/$m"/* "$OUT/$m"/.[a-z]* $d/ 2>/dev/null; cp "$OUT/$m.log" $RR/runs/ 2>/dev/null
    echo "STEP $m trained before: taken back from Drive"; return 0
  fi
  [ -f $d/optim.pt ] && return 0
  [ -f "$OUT/$m/ck/ck.md5" ] || return 0
  rm -rf $d.back && mkdir -p $d.back && cp "$OUT/$m/ck/"* $d.back/ 2>/dev/null
  if (cd $d.back && md5sum -c --quiet ck.md5 > /dev/null 2>&1); then
    mkdir -p $d && cp $d.back/model.pt $d.back/optim.pt $d.back/vocab.pt $d/ && cp "$OUT/$m.log" $RR/runs/ 2>/dev/null
    echo "STEP $m checkpoint taken back from Drive"
  else echo "STEP $m: the checkpoint on Drive is not whole, the stage starts again"; fi
  rm -rf $d.back
}
train() {  # run, carry on (1: a cut stage goes on from its checkpoint; 0: it starts again), train.py options
  m=$1; go=$2; shift 2; d=$RR/runs/$m
  [ -e $d/.trained ] && { echo "STEP $m already trained"; return 0; }
  mkdir -p $d; start=0; from=
  if [ $go = 1 ] && [ -f $d/optim.pt ]; then
    start=$($PY -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu')['step'])" $d/optim.pt 2>/dev/null) || start=0
    [ "${start:-0}" -gt 0 ] 2>/dev/null && from="--resume $d/model.pt --start-step $start" || start=0
  fi
  echo "STEP $m train start $(date -u +%H:%M:%SZ) from step $start: $from $*"
  (cd $C && exec $PY $P/cw.py train.py --out $d $from "$@") >> $RR/runs/$m.log 2>&1 &
  T=$!; i=0
  while kill -0 $T 2>/dev/null; do
    sleep $TICK; i=$((i + 1))
    [ $((i % EVERY)) -eq 0 ] && save $m
  done
  wait $T; rc=$?
  [ $rc -eq 0 ] && touch $d/.trained
  save $m
  echo "STEP $m train end rc=$rc $(date -u +%H:%M:%SZ): $(grep 'base weights' $RR/runs/$m.log | head -1 | cut -c1-40) $(grep 'eval turns' $RR/runs/$m.log | tail -1 | cut -c1-150)"
  return $rc
}
back $n
train $n 1 --steps 36000 --seed 0 --stop-at 12000 --words $W --stories $MIX "$@" || { echo "STEP $n FAILED"; exit 1; }
m=$n-g0
back $m
[ -e $RR/runs/$m/.trained ] || rm -f $RR/runs/$m/optim.pt   # a cut second stage starts again (see above)
train $m 0 --resume $RR/runs/$n/model.pt --steps 2000 --seed 0 --lr 3e-4 --warmup 100 --stories $MIX $S2 || { echo "STEP $m FAILED"; exit 1; }
f=$RR/runs/$m/model.pt; o=$RR/runs/$m
(cd $E && PYTHONPATH=. $PY -B evaluate.py $f > $o/eval-code-var2.txt 2>&1)
(cd $C1 && PYTHONPATH=. $PY -B evaluate.py $f > $o/eval-code-rec1.txt 2>&1)
(cd $E && PYTHONPATH=. $PY -B $P/diag/reach.py $f > $o/reach.txt 2>&1)
(cd $E && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. $PY -B $P/diag/unseen.py $f 64 > $o/unseen2.txt 2>&1)
cmp -s $C/slm/tasks.py $E/slm/tasks.py || (cd $C && PYTHONPATH=. $PY -B evaluate.py $f > $o/eval-own.txt 2>&1)
touch $o/.scored
save $m
echo "STEP $n scored $(date -u +%H:%M:%SZ): rec1 $(grep '^all ' $o/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' $o/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' $o/unseen2.txt | cut -c1-140)"
