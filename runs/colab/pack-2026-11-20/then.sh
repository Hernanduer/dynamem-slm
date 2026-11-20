#!/bin/sh
# 20 November 2026 (delta d1 of the pack, runs/colab/pack-2026-11-20/README.md): the --then timing of o-sp2's list
# (build/lapsB/colab-laps.txt). A two-stage run of 600 + 600 steps from the home first stage runs/exp-mx8-sw on the tree at
# 4c563b7, timed end to end, in one process (--then: the second stage with no new process, compile or loader start) and as
# two processes, as laps.sh starts its stages (stage one carried on from FIRST's step with its optimizer; stage two a
# fine-tune from stage one's model with --near). Each way twice, in the order A B A B: the first time with a new, empty
# compile cache of its own (cold, as a new runtime), the second time with that cache (warm, as a later run on a runtime).
#   sh then.sh OUT            (chain10: "lap laps-then then"; OUT = /content/slmx/runs/laps-then)
# Summary in OUT/summary.txt and on Drive e2e_out/slm/laps/NAME/ with the logs.
P=${P:-/content/slmx/pack-2026-11-20}; PY=${PY:-python}; MIX=${MIX:-/content/slmx/text/mix1-train.txt}
DR=${LAPS_DRIVE:-"${OUT:-/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm}/laps"}; TRAINING=${TRAINING:-'trai[n].py --out'}
O=$1; T=$P/code-tree-4c563b7; F=$P/runs/exp-mx8-sw; N=${THEN_STEPS:-600}
case "$O" in /*) ;; *) O=$PWD/$O ;; esac
[ -e "$O" ] && { echo "$O exists"; exit 2; }
[ -f $T/train.py ] && [ -f $F/optim.pt ] && [ -s "$MIX" ] || { echo "no $T/train.py, $F/optim.pt or $MIX"; exit 2; }
pgrep -f "$TRAINING" > /dev/null && { echo "a training is running: no timing"; exit 3; }
at=$($PY -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu')['step'])" $F/optim.pt) || exit 2
D="$DR/$(basename $O)"; mkdir -p $O "$D"
cd $T || exit 2
S2="--steps 2000 --stop-at $N --lr 3e-4 --warmup 100 --near --no-adapt --stories $MIX"
one() {  # name: stage one with --then stage two, one process
  w=$O/$1; mkdir -p $w/s1 && cp $F/model.pt $F/vocab.pt $F/optim.pt $w/s1/
  $PY -B train.py --out $w/s1 --resume $w/s1/model.pt --start-step $at --steps 36000 --stop-at $((at + N)) --seed 0 --no-adapt \
    --stories $MIX --then "--out $w/s2 --resume $w/s1/model.pt --seed 0 $S2" --then-log $w/s2.log > $w/s1.log 2>&1
}
two() {  # name: the same as two processes
  w=$O/$1; mkdir -p $w/s1 && cp $F/model.pt $F/vocab.pt $F/optim.pt $w/s1/
  $PY -B train.py --out $w/s1 --resume $w/s1/model.pt --start-step $at --steps 36000 --stop-at $((at + N)) --seed 0 --no-adapt \
    --stories $MIX > $w/s1.log 2>&1 &&
  $PY -B train.py --out $w/s2 --resume $w/s1/model.pt --seed 0 $S2 > $w/s2.log 2>&1
}
: > $O/summary.txt
for k in 1 2; do
  for way in one two; do
    c=$O/cache-$way; [ $k = 1 ] && rm -rf $c
    t0=$(date +%s)
    export TORCHINDUCTOR_CACHE_DIR=$c/inductor TRITON_CACHE_DIR=$c/triton
    $way $way$k; rc=$?
    s=$(( $(date +%s) - t0 ))
    l1=$(grep '^step' $O/$way$k/s1.log | tail -n 1 | cut -c1-60); l2=$(grep '^step' $O/$way$k/s2.log | tail -n 1 | cut -c1-60)
    echo "$way$k ($([ $k = 1 ] && echo cold || echo warm) cache, $([ $way = one ] && echo 'one process, --then' || echo 'two processes')): exit $rc, $s s end to end | last lines: $l1 | $l2" | tee -a $O/summary.txt
    cp $O/$way$k/s1.log "$D/$way$k-s1.log"; cp $O/$way$k/s2.log "$D/$way$k-s2.log" 2>/dev/null; cp $O/summary.txt "$D/"
    rm -rf $O/$way$k/s1/*.pt $O/$way$k/s2/*.pt
    pgrep -f "$TRAINING" > /dev/null && { echo "a training has started: the timing stops" | tee -a $O/summary.txt; cp $O/summary.txt "$D/"; exit 3; }
  done
done
exit 0
