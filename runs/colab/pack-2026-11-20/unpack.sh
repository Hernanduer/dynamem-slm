#!/bin/sh
# 20 November 2026 (delta d1 of the pack, runs/colab/pack-2026-11-20/README.md). Run by the small unpack cell after it has
# unpacked the archives:   sh /content/slmx/pack-2026-11-20/unpack.sh
# Checks every file of the pack against the check lists (MANIFEST.md5, then MANIFEST-d1.md5, -d2 ...: a later delta's file
# stands for an earlier one's), puts chain10.list in place (the queue's last copy on Drive, else the pack's, every line
# commented out) and appends the commented lines of each delta (chain10.list.dN) once, checks the mixed text on Drive
# once, and starts chain10.sh when a line is to run, nothing else runs and chain10 does not. About 10 lines.
RR=${RR:-/content/slmx}; P=${P:-$RR/pack-2026-11-20}; OUT=${OUT:-"/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"}
BUSY=${BUSY:-'chain[0-9]\.sh|colab_w[0-9]\.sh|train\.py'}; GZ_MD5=c2d13256fbd1f3ed888825484c3e274b
cd $P || { echo "no $P"; exit 1; }
ms="MANIFEST.md5 $(ls MANIFEST-d*.md5 2>/dev/null | sort -V | tr '\n' ' ')"
awk '{h[$2] = $1} END {for (p in h) print h[p] "  " p}' $ms | LC_ALL=C sort -k2 > .all.md5
bad=$(md5sum -c --quiet .all.md5 2>/dev/null | head -n 3 | tr '\n' ' ')
echo "files: $(wc -l < .all.md5) checked against $ms: ${bad:-every one right}"
if [ ! -e chain10.list ]; then
  if [ -e "$OUT/pack-2026-11-20/chain10.list" ]; then cp "$OUT/pack-2026-11-20/chain10.list" chain10.list; echo "chain10.list: the queue's last copy on Drive"
  else cp chain10.list.orig chain10.list; echo "chain10.list: the pack's (every line commented out)"; fi
fi
for d in $(ls chain10.list.d* 2>/dev/null | sort -V); do
  grep -qxF "$(head -n 1 $d)" chain10.list || { cat $d >> chain10.list; echo "chain10.list: the lines of $d added (commented out)"; }
done
mkdir -p "$OUT/pack-2026-11-20" && cp chain10.list "$OUT/pack-2026-11-20/"
if [ ! -e .mixgz-ok ]; then
  g=$(md5sum < "$OUT/text/mix1-train.txt.gz" 2>/dev/null | cut -d' ' -f1)
  [ "$g" = $GZ_MD5 ] && { touch .mixgz-ok; echo "the mixed text on Drive: the home file"; } || echo "THE MIXED TEXT ON DRIVE IS NOT THE HOME FILE (${g:-missing}): chain10 will refuse to train"
fi
echo "folders: $(ls -d code-* | tr '\n' ' ' | cut -c1-400)"
todo=$(grep -v '^#' chain10.list | while read k n rest; do
  [ -n "$n" ] || continue
  case $k in n) m=$n-g0/.scored ;; lap) m=$n/.lapped ;; *) m=$n.waited ;; esac
  [ -e "$RR/runs/$m" ] || [ -e "$OUT/$m" ] || grep -qx "$n" chain10.failed 2>/dev/null || printf '%s ' $n
done)
o=$(cat chain10.pid 2>/dev/null); run=; [ -n "$o" ] && grep -qa chain10 /proc/$o/cmdline 2>/dev/null && run=$o
busy=$(pgrep -af "$BUSY" | cut -c1-80 | head -n 2 | tr '\n' ';')
echo "queue lines to run: ${todo:-none} | chain10: ${run:-not running} | other jobs: ${busy:-none}"
if [ -n "$todo" ] && [ -z "$run" ] && [ -z "$busy" ]; then
  setsid nohup sh chain10.sh >> chain10.out 2>&1 < /dev/null &
  sleep 10; echo "chain10 started: $(tail -n 2 chain10.out | cut -c1-150 | tr '\n' ' ')"
else echo "chain10 not started"; fi
