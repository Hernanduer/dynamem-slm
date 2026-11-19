#!/bin/sh
# 19 November: the queue for the next Colab runtime. The runtime of the night ended by itself at about 02:00 local in the
# first stage of exp-mxb-wr; exp-mxb-p48 and exp-mxb-m2 never started (records: exp-mxb-wr, exp-mxb-p48, exp-mxb-m2,
# paused; task T002, the two performance reviews N212 / N214). This is chain7.sh without the wait for an earlier queue.
# Jobs one after another (one training at a time); chain9.list is read again before every job, so jobs can be added,
# removed or reordered while it runs:   setsid nohup sh chain9.sh > chain9.out 2>&1 < /dev/null &
#   n NAME CODE CODE-REC1 [options]   one test run from scratch on the mixed text, the read inside a chunk coming in with
#                                     the second stage (colab_w3.sh, S2="--near --fast-near")
#   wait NAME SECONDS                 nothing, for that long
# A job that is already scored, here or on Drive (after a runtime reset), is not run again. The mixed corpus is
# /content/slmx/text/mix1-train.txt; if it is not on the runtime it is taken back from Drive
# (e2e_out/slm/text/mix1-train.txt.gz) and checked against its manifest.
R=/content/slmx; OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"
MIX=$R/text/mix1-train.txt
cd $R || exit 1
mkdir -p runs; touch chain9.failed
mark() { case $1 in w|m|n|s) echo $2-g0/.scored ;; *) echo $2.waited ;; esac; }
mix() {
  if [ ! -s $MIX ]; then
    mkdir -p $R/text && gunzip -c "$OUT/text/mix1-train.txt.gz" > $MIX.part && mv $MIX.part $MIX && cp "$OUT/mix1.manifest.json" $MIX.manifest.json || return 1
    echo "the mixed text was taken back from Drive $(date -u +%H:%M:%SZ)"
  fi
  ln -sf /content/slm/data/tinystories/TinyStoriesV2-GPT4-valid.txt $R/text/mix1-valid.txt  # train.py's held-out stories
  [ -e $MIX.md5ok ] && return 0
  [ "$(md5sum < $MIX | cut -d' ' -f1)" = "$(python -c "import json; print(json.load(open('$MIX.manifest.json'))['md5'])")" ] && touch $MIX.md5ok
}
while :; do
  line=$(grep -v '^#' chain9.list | while read kind n rest; do
    [ -n "$n" ] || continue
    m=$(mark $kind $n)
    [ -e "runs/$m" ] || [ -e "$OUT/$m" ] || grep -qx "$n" chain9.failed || { echo "$kind $n $rest"; break; }
  done)
  [ -z "$line" ] && break
  set -- $line; kind=$1; n=$2; shift 2
  echo "CHAIN $kind $n start $(date -u +%H:%M:%SZ): $*"
  case $kind in
    n) if mix; then STORIES=$MIX S2="--near --fast-near" sh colab_w3.sh $n "$@"; else echo "the mixed text is not there or not its manifest's: $n not run"; fi ;;
    wait) sleep $1; touch runs/$n.waited ;;
    *) echo "unknown job: $line" ;;
  esac
  [ -e "runs/$(mark $kind $n)" ] || { echo "CHAIN $n FAILED $(date -u +%H:%M:%SZ)"; echo "$n" >> chain9.failed; }
  cp chain9.out "$OUT"/ 2>/dev/null
done
echo "CHAIN done $(date -u +%H:%M:%SZ)"
cp chain9.out "$OUT"/ 2>/dev/null
