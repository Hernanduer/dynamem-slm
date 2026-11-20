#!/bin/sh
# 20 November 2026 (delta d1 of the pack, runs/colab/pack-2026-11-20/README.md): queue jobs of chain10.list by name.
#   sh /content/slmx/pack-2026-11-20/queue.sh NAME...
# Takes the "# " off the lines of those jobs (they keep their places in the list), copies the list to Drive, and starts
# chain10.sh if it is not running (chain10.sh waits for chain9.sh, colab_w*.sh and any train.py before every job).
RR=${RR:-/content/slmx}; P=${P:-$RR/pack-2026-11-20}; OUT=${OUT:-"/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"}
cd $P || exit 1
for n in "$@"; do
  awk -v n="$n" '{ if ($1 == "#" && ($2 == "n" || $2 == "lap" || $2 == "wait") && $3 == n) sub(/^# /, ""); print }' chain10.list > chain10.list.new &&
    mv chain10.list.new chain10.list
  grep -q "^[a-z]* $n " chain10.list && echo "$n: queued" || echo "$n: NO SUCH LINE"
done
mkdir -p "$OUT/pack-2026-11-20" && cp chain10.list "$OUT/pack-2026-11-20/"
echo "active: $(grep -v '^#' chain10.list | awk 'NF {print $2}' | tr '\n' ' ')"
o=$(cat chain10.pid 2>/dev/null)
if [ -n "$o" ] && grep -qa chain10 /proc/$o/cmdline 2>/dev/null; then echo "chain10 runs ($o): it reads the list before every job"
else setsid nohup sh chain10.sh >> chain10.out 2>&1 < /dev/null & sleep 10; echo "chain10 started: $(tail -n 2 chain10.out | cut -c1-150 | tr '\n' ' ')"; fi
