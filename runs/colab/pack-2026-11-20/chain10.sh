#!/bin/sh
# 20 November 2026: the queue of the pack of 20 November (runs/colab/pack-2026-11-20/README.md), beside chain9.sh.
# Jobs one after another; chain10.list is read again before every job, so jobs can be added, removed or reordered while it
# runs. Start it from the pack's folder:   cd /content/slmx/pack-2026-11-20 && setsid nohup sh chain10.sh > chain10.out 2>&1 < /dev/null &
#   n NAME CODE EVAL EVAL-REC1 [first-stage options] [:: second-stage options]
#                                one test run as size-six.sh makes it at home (colab_w4.sh); the second-stage options are
#                                what S2 is at home (for example ":: --near --thin-mlp --compile-rows --compile-prelude")
#   lap NAME STEPS LABEL:CODE[:OPT,OPT] ...
#                                timing laps of pack folders from the home control's first stage runs/exp-mx8-sw (laps.sh)
#   wait NAME SECONDS            nothing, for that long
# One training at a time: before every job it waits while another queue (chain1.sh ... chain9.sh), colab_w*.sh or a
# train.py runs. A job that is done, here or on Drive (after a runtime reset), is not run again; a cut run goes on from
# its last checkpoint on Drive (colab_w4.sh). The mixed text is /content/slmx/text/mix1-train.txt, taken from Drive
# (e2e_out/slm/text/mix1-train.txt.gz) if it is not here, and must have the md5 of the home text (data/mix/mix1-train.txt).
# The list and this log are copied to Drive e2e_out/slm/pack-2026-11-20/ before every job.
RR=${RR:-/content/slmx}; P=${P:-$RR/pack-2026-11-20}; OUT=${OUT:-"/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"}
MIX=${MIX:-$RR/text/mix1-train.txt}; MIX_MD5=${MIX_MD5:-8022ce58a939bc39ec07baa0ed18ab08}
VALID=${VALID:-/content/slm/data/tinystories/TinyStoriesV2-GPT4-valid.txt}
BUSY=${BUSY:-'chain[0-9]\.sh|colab_w[0-9]\.sh|train\.py'}
export RR P OUT MIX
cd $P || exit 1
o=$(cat chain10.pid 2>/dev/null); [ -n "$o" ] && grep -qa chain10 /proc/$o/cmdline 2>/dev/null && { echo "chain10.sh runs already ($o)"; exit 0; }
echo $$ > chain10.pid
mkdir -p $RR/runs "$OUT/pack-2026-11-20"; touch chain10.failed
mark() { case $1 in n) echo $2-g0/.scored ;; lap) echo $2/.lapped ;; *) echo $2.waited ;; esac; }
mix() {
  if [ ! -s $MIX ]; then
    mkdir -p $(dirname $MIX) && gunzip -c "$OUT/text/mix1-train.txt.gz" > $MIX.part && mv $MIX.part $MIX || return 1
    echo "the mixed text was taken back from Drive $(date -u +%H:%M:%SZ)"
  fi
  ln -sf $VALID $(dirname $MIX)/mix1-valid.txt  # train.py's held-out stories (the corpus path with 'train' made 'valid')
  [ -e $MIX.md5-$MIX_MD5 ] && return 0
  [ "$(md5sum < $MIX | cut -d' ' -f1)" = "$MIX_MD5" ] && touch $MIX.md5-$MIX_MD5
}
while :; do
  line=$(grep -v '^#' chain10.list | while read kind n rest; do
    [ -n "$n" ] || continue
    m=$(mark $kind $n)
    [ -e "$RR/runs/$m" ] || [ -e "$OUT/$m" ] || grep -qx "$n" chain10.failed || { echo "$kind $n $rest"; break; }
  done)
  [ -z "$line" ] && break
  said=
  while pgrep -f "$BUSY" > /dev/null; do
    [ -z "$said" ] && { echo "CHAIN waits $(date -u +%H:%M:%SZ) for: $(pgrep -af "$BUSY" | head -n 2 | cut -c1-90 | tr '\n' ';')"; said=1; }
    sleep ${WAIT:-30}
  done
  [ -n "$said" ] && echo "CHAIN the card is free $(date -u +%H:%M:%SZ)"
  cp chain10.list chain10.out "$OUT/pack-2026-11-20/" 2>/dev/null
  set -- $line; kind=$1; n=$2; shift 2
  echo "CHAIN $kind $n start $(date -u +%H:%M:%SZ): $*"
  case $kind in
    n) a=" $* "; s2=; case "$a" in *" :: "*) s2=${a#* :: } ;; esac; s1=${a%% :: *}
       if mix; then S2="$s2" sh $P/colab_w4.sh $n $s1
       else echo "CHAIN STOPS: the mixed text is not there or its md5 is not the home text's ($MIX_MD5)"; break; fi ;;
    lap) steps=$1; shift
       if mix; then
         [ -e $RR/runs/$n ] && mv $RR/runs/$n $RR/runs/$n.cut-$(date +%H%M%S)
         sh $P/laps.sh $RR/runs/$n $P/runs/exp-mx8-sw $steps "$@" > $RR/runs/$n.txt 2>&1 && touch $RR/runs/$n/.lapped
         mkdir -p "$OUT/$n" && cp $RR/runs/$n/* $RR/runs/$n/.[a-z]* "$OUT/$n/" 2>/dev/null; cp $RR/runs/$n.txt "$OUT"/
         tail -n 12 $RR/runs/$n.txt | cut -c1-200
       else echo "CHAIN STOPS: the mixed text is not there or its md5 is not the home text's ($MIX_MD5)"; break; fi ;;
    wait) sleep $1; touch $RR/runs/$n.waited ;;
    *) echo "unknown job: $line" ;;
  esac
  [ -e "$RR/runs/$(mark $kind $n)" ] || { echo "CHAIN $n FAILED $(date -u +%H:%M:%SZ)"; echo "$n" >> chain10.failed; }
  cp chain10.list chain10.out "$OUT/pack-2026-11-20/" 2>/dev/null
done
echo "CHAIN done $(date -u +%H:%M:%SZ)"
cp chain10.list chain10.out "$OUT/pack-2026-11-20/" 2>/dev/null
