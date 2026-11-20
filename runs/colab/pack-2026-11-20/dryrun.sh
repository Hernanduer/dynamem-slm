#!/bin/sh
# 20 November 2026: the dry run of the pack at home, CPU only, no torch: a stub in place of python (stubpy.sh) trains by
# writing small files. A fake Drive and a fake /content/slmx under build/colab-pack/dry/.
#   sh runs/colab/pack-2026-11-20/dryrun.sh ARCHIVE > runs/colab/pack-2026-11-20/dryrun.log 2>&1
# (1) the unpack cell: archive md5, unpack, every file against MANIFEST.md5, the mixed text's gz on "Drive" (the home
#     file, linked), the list from the pack (all commented), nothing started; (2) the queue cell names exp-mxc-cot2: the
#     queue waits for a busy process (named zzbusy9 here, matched as zzbus[y]: the home card's real train.py is not ours), then
#     trains; (3) the "runtime" ends in the first stage (the queue's process group killed, the fake /content/slmx deleted);
#     (4) the restore is redone, the unpack cell takes the list from "Drive" and starts the queue, which takes the
#     checkpoint back and goes on from its step; (5) a line whose folders differ in slm/model.py fails; (6) a mixed text
#     whose md5 is not the home text's stops the queue.
H=$(cd "$(dirname "$0")" && pwd); A=$1; X=$(cd "$H/../../.." && pwd)/build/colab-pack/dry
[ -f "$A" ] || { echo "no archive $A"; exit 2; }
[ -e $X ] && { echo "$X exists"; exit 2; }
mkdir -p $X/drive/e2e_out/slm/text $X/bin
ln -s "$A" $X/drive/$(basename "$A")
ln -s "$(cd "$H/../../.." && pwd)/data/mix/mix1-train.txt.gz" $X/drive/e2e_out/slm/text/mix1-train.txt.gz
cat > $X/bin/stubpy.sh <<'EOF'
#!/bin/sh
case "$1" in
  -c) sed -n 's/^step //p' "$3"; exit 0 ;;
  -B) shift; case "$1" in
        evaluate.py) echo "all      97.0%  (stub, from $(basename $PWD))" ;;
        *reach.py) echo "reach stub from $(basename $PWD)" ;;
        *unseen.py) echo "every question 50% (stub, from $(basename $PWD))" ;;
      esac; exit 0 ;;
  train.py) shift; out=; start=0; stop=0; steps=0; resume=-; all="$*"
     while [ $# -gt 0 ]; do case $1 in --out) out=$2; shift ;; --start-step) start=$2; shift ;; --stop-at) stop=$2; shift ;;
       --steps) steps=$2; shift ;; --resume) resume=$(basename $(dirname $2))/$(basename $2); shift ;; esac; shift; done
     last=$steps; [ $stop -gt 0 ] && last=$stop
     echo "STUB train.py from $(basename $PWD): out $(basename $out) resume $resume start $start last $last | $all"
     echo "1,000,000 base weights (stub)"; s=$start
     while [ $s -lt $last ]; do
       sleep 2; s=$((s + 1000))
       echo "model $s" > $out/model.pt; echo vocab > $out/vocab.pt; echo "step $s" > $out/optim.pt
       printf 'step %6d loss 1.0\n' $s
     done
     echo "eval turns stub"; exit 0 ;;
esac
echo "stub: unknown $*"; exit 1
EOF
export PACK_D=$X/drive PACK_R=$X/slmx PACK_BUSY='zzbus[y][0-9]|chain[0-9]+\.sh|colab_w[0-9]\.sh'
export PY="sh $X/bin/stubpy.sh" RR=$X/slmx OUT=$X/drive/e2e_out/slm MIX=$X/slmx/text/mix1-train.txt VALID=/dev/null
export BUSY='zzbus[y][0-9]' WAIT=1 TICK=1 EVERY=2
mkdir -p $RR/text && printf 'Once upon a time.\n' > $MIX
export MIX_MD5=$(md5sum < $MIX | cut -d' ' -f1)
cell() { sed "s/@BASE_MD5@/$(md5sum < "$A" | cut -d' ' -f1)/" $H/$1 > $X/$1 && (cd $X && python3 -I $X/$1) 2>&1 | sed 's/^/  cell| /'; }
echo "=== (1) unpack cell on a fresh runtime"; cell unpack_cell.py
echo "=== (1b) run again: nothing unpacked twice"; cell unpack_cell.py
echo "=== (2) queue cell names exp-mxc-cot2; a busy process zzbusy9 for 4 s"
bash -c 'exec -a zzbusy9 sleep 4' &
sed 's/^RUN = \[\]/RUN = ["exp-mxc-cot2"]/' $H/queue_cell.py > $X/queue_cell.py && (cd $X && python3 -I $X/queue_cell.py) 2>&1 | sed 's/^/  cell| /'
sleep 3
echo "--- chain10.out of the first runtime:"; sed 's/^/  | /' $RR/pack-2026-11-20/chain10.out | cut -c1-200
echo "=== (3) the runtime ends 13 s after the queue started (stage one, 2 s a 1,000 stub steps); Drive holds:"
ls $OUT/exp-mxc-cot2/ck/ 2>&1 | tr '\n' ' '; echo; cat $OUT/exp-mxc-cot2/ck/optim.pt
pkill -9 -f "sh chain10.sh"; pkill -9 -f "colab_w4.sh exp-mxc-cot2"; pkill -9 -f "stubpy.sh train.py"; sleep 1
rm -rf $RR; mkdir -p $RR/text && printf 'Once upon a time.\n' > $MIX
echo "=== (4) a new runtime: restore, then the unpack cell"
cell unpack_cell.py
while [ "$(cat $RR/pack-2026-11-20/chain10.pid 2>/dev/null)" ] && kill -0 $(cat $RR/pack-2026-11-20/chain10.pid) 2>/dev/null; do sleep 1; done
echo "--- chain10.out of the second runtime:"; sed 's/^/  | /' $RR/pack-2026-11-20/chain10.out | cut -c1-230
echo "--- stage-one log (both runtimes, as on Drive):"; grep -E '^STUB|^step +(1000|2000|12000) ' $OUT/exp-mxc-cot2.log | cut -c1-160
echo "--- scores on Drive:"; ls -A $OUT/exp-mxc-cot2-g0 | tr '\n' ' '; echo; head -1 $OUT/exp-mxc-cot2-g0/eval-code-rec1.txt $OUT/exp-mxc-cot2-g0/reach.txt | tr '\n' ' '; echo
echo "=== (5) a line whose folders differ in slm/model.py"
echo "n dry-mismatch code-cot3ds code-t1-cot5b code-t1-rec1-cot3ds --fed-once :: --near" >> $RR/pack-2026-11-20/chain10.list
(cd $RR/pack-2026-11-20 && sh chain10.sh) 2>&1 | sed 's/^/  | /' | cut -c1-200
echo "=== (6) a mixed text that is not the home text"
echo "n dry-badmix code-cot4b code-t1-cot4b code-t1-rec1-cot4b --fed-once :: --near" >> $RR/pack-2026-11-20/chain10.list
printf 'other text\n' > $MIX; rm -f $MIX.md5-*
(cd $RR/pack-2026-11-20 && sh chain10.sh) 2>&1 | sed 's/^/  | /' | cut -c1-200
ls $RR/runs | tr '\n' ' '; echo
echo "=== dry run over $(date +%T)"
