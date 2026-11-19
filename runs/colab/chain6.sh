#!/bin/sh
# 18 November, D089 (the user, 13:33: "start using the new dataset on colab"). Jobs one after another on Colab (one
# training at a time), started when chain5.sh has ended; chain6.list is read again before every job, so jobs can be
# added, removed or reordered while it runs:   setsid nohup sh chain6.sh > chain6.out 2>&1 < /dev/null &
#   m NAME CODE CODE-REC1 [options]   one test run with its text from the mixed corpus (colab_w2.sh, STORIES): runs/NAME, runs/NAME-g0
#   w NAME CODE CODE-REC1 [options]   one test run on TinyStories alone (colab_w.sh)
#   wait NAME SECONDS                 nothing, for that long
# A job that is already scored, here or on Drive (after a runtime reset), is not run again. The mixed corpus is
# /content/slmx/text/mix1-train.txt (runs/colab/mix_text.py built it; its manifest holds its md5); if it is not on
# the runtime it is taken back from Drive (e2e_out/slm/text/mix1-train.txt.gz) and checked.
R=/content/slmx; OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"
MIX=$R/text/mix1-train.txt
cd $R || exit 1
while pgrep -x -f "sh chain5.sh" > /dev/null; do sleep 10; done
echo "chain5 has ended $(date -u +%H:%M:%SZ)"
mkdir -p runs; touch chain6.failed
mark() { case $1 in w|m) echo $2-g0/.scored ;; *) echo $2.waited ;; esac; }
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
  line=$(grep -v '^#' chain6.list | while read kind n rest; do
    [ -n "$n" ] || continue
    m=$(mark $kind $n)
    [ -e "runs/$m" ] || [ -e "$OUT/$m" ] || grep -qx "$n" chain6.failed || { echo "$kind $n $rest"; break; }
  done)
  [ -z "$line" ] && break
  set -- $line; kind=$1; n=$2; shift 2
  echo "CHAIN $kind $n start $(date -u +%H:%M:%SZ): $*"
  case $kind in
    m) if mix; then STORIES=$MIX sh colab_w2.sh $n "$@"; else echo "the mixed text is not there or not its manifest's: $n not run"; fi ;;
    w) sh colab_w.sh $n "$@" ;;
    wait) sleep $1; touch runs/$n.waited ;;
    *) echo "unknown job: $line" ;;
  esac
  [ -e "runs/$(mark $kind $n)" ] || { echo "CHAIN $n FAILED $(date -u +%H:%M:%SZ)"; echo "$n" >> chain6.failed; }
  cp chain6.out "$OUT"/ 2>/dev/null
done
echo "CHAIN done $(date -u +%H:%M:%SZ)"
cp chain6.out "$OUT"/ 2>/dev/null
