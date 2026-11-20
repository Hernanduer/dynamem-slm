#!/bin/sh
# 20 November 2026: the dry run of delta d1 at home, CPU only, no torch: a stub for python (train.py writes lap-like step
# lines, graphs_check.py and prof_step.py print what the real ones print), an empty nvidia-smi, a fake Drive and a fake
# /content/slmx under build/colab-pack/dry2/ (deleted at the start of the next dry run, not by this one).
#   sh runs/colab/pack-2026-11-20/dryrun2.sh BASE DELTA1 > runs/colab/pack-2026-11-20/dryrun2.log 2>&1
# (1) the small cell on a fresh runtime: both archives by md5, unpacked in order, unpack.sh: every file against both lists
#     (delta d1's laps.sh stands for the base's), the list from the pack with d1's lines added, nothing started;
# (2) the cell again: nothing unpacked, no line added twice; (3) queue.sh with the four lap jobs: chain10 runs laps-graphs
#     (passes), laps-stack (first:exp-mx8-cot2, all:), laps-tree (its graphs label kept), laps-then; Drive laps/ holds them.
H=$(cd "$(dirname "$0")" && pwd); B=$1; A=$2; X=$(cd "$H/../../.." && pwd)/build/colab-pack/dry2
[ -f "$B" ] && [ -f "$A" ] || { echo "no archive"; exit 2; }
rm -rf $X; mkdir -p $X/drive/e2e_out/slm/text $X/bin $X/slmx/text
ln -s "$B" $X/drive/$(basename "$B"); ln -s "$A" $X/drive/$(basename "$A")
ln -s "$(cd "$H/../../.." && pwd)/data/mix/mix1-train.txt.gz" $X/drive/e2e_out/slm/text/mix1-train.txt.gz
printf '#!/bin/sh\nexit 0\n' > $X/bin/nvidia-smi; chmod +x $X/bin/nvidia-smi
cat > $X/bin/stubpy.sh <<'EOF'
#!/bin/sh
case "$1" in
  -c) s=$(sed -n 's/^step //p' "$3" 2>/dev/null); echo ${s:-12000}; exit 0 ;;
  -) shift; exec python3 -I - "$@" ;;
  */laps_bytype.py) exec python3 "$@" ;;   # (the pack's own file; numpy is in the user's site here)
  -B) shift; case "$1" in
        build/es1/graphs_check.py) if [ "$2" = cmp ]; then
            for i in 1 2 3 4 5; do echo "step $i (task): loss 1.5 vs 1.5 (equal), grads all equal to the bit"; done
            echo "weights after the steps: equal to the bit"
          else touch "$2"; echo "saved $2 GRAPHS=${GRAPHS:-} SLM_ROOT=$SLM_ROOT CKPT=$CKPT"; ls $SLM_ROOT/data/mix/mix1-train.txt; fi ;;
        build/es1/prof_step.py) printf 'least of the laps (stub, GRAPHS=%s)\n  forward 10 ms\n' "${GRAPHS:-}" ;;
        train.py) shift; set -- train.py "$@"; exec sh "$0" "$@" ;;
      esac; exit 0 ;;
  train.py) shift; out=; start=0; stop=0; steps=0; tl=; all="$*"
     while [ $# -gt 0 ]; do case $1 in --out) out=$2; shift ;; --start-step) start=$2; shift ;; --stop-at) stop=$2; shift ;;
       --steps) steps=$2; shift ;; --then-log) tl=$2; shift ;; --then|--resume|--stories|--lr|--warmup|--seed|--head-block) shift ;; esac; shift; done
     last=$steps; [ $stop -gt 0 ] && last=$stop; [ $start -gt $last ] && start=0
     echo "STUB train.py from $(basename $PWD) | $all" | cut -c1-300; mkdir -p $out; s=$start
     while [ $s -lt $last ]; do
       s=$((s + 100)); echo "step $s | loss 2.000 | 250k over the last 100 | peak 3.1 GB"
       echo "  swap: task batches 60: 1 story batches 40: 2"
     done
     echo "model" > $out/model.pt; [ -n "$tl" ] && echo "step 600 | loss 2.000 (stub, the --then stage)" >> $tl; exit 0 ;;
esac
echo "stub: unknown $*"; exit 1
EOF
export PATH=$X/bin:$PATH PY="sh $X/bin/stubpy.sh" RR=$X/slmx P=$X/slmx/pack-2026-11-20 OUT=$X/drive/e2e_out/slm MIX=$X/slmx/text/mix1-train.txt
export VALID=/dev/null BUSY='zzbus[y][0-9]' TRAINING='zz[n]one' WAIT=1
printf 'Once upon a time.\n' > $MIX; export MIX_MD5=$(md5sum < $MIX | cut -d' ' -f1)
sed -e "s|@D1_MD5@|$(md5sum < "$A" | cut -d' ' -f1)|" -e "s|^D, R = .*|D, R = \"$X/drive\", \"$X/slmx\"|" $H/cell_unpack.py > $X/cell.py
cell() { (cd $X && python3 -I $X/cell.py) 2>&1 | sed 's/^/  cell| /' | cut -c1-200; }
echo "=== (1) the small cell on a fresh runtime"; cell
echo "--- chain10.list's active and lap lines:"; grep -c '^# lap ' $P/chain10.list
echo "=== (2) the cell again"; cell; grep -c '^# lap ' $P/chain10.list
echo "=== (3) queue.sh laps-graphs laps-stack laps-tree laps-then"
sh $P/queue.sh laps-graphs laps-stack laps-tree laps-then 2>&1 | sed 's/^/  | /' | cut -c1-200
while kill -0 $(cat $P/chain10.pid) 2>/dev/null; do sleep 1; done
echo "--- chain10.out:"; sed 's/^/  | /' $P/chain10.out | cut -c1-220
echo "--- Drive laps/:"; for d in $OUT/laps/*; do echo "  $(basename $d): $(ls -A $d | tr '\n' ' ' | cut -c1-200)"; done
echo "--- laps-stack summary.txt (the stub's numbers):"; sed 's/^/  | /' $OUT/laps/laps-stack/summary.txt | cut -c1-200
echo "--- laps-stack bytype.txt (head):"; head -n 4 $OUT/laps/laps-stack/bytype.txt | sed 's/^/  | /' | cut -c1-200
echo "--- laps-tree setup and a label's first line (the tree, the switch):"; cat $OUT/laps/laps-tree/setup.txt; head -n 1 $OUT/laps/laps-tree/graphs-s1.log | cut -c1-260
echo "--- laps-then summary:"; sed 's/^/  | /' $OUT/laps/laps-then/summary.txt | cut -c1-220
echo "--- markers:"; ls -d $RR/runs/*/.lapped $RR/runs/laps-graphs/.graphs-ok 2>&1 | sed "s|$RR/||" | tr '\n' ' '; echo
echo "=== dry run 2 over $(date +%T)"
