#!/bin/sh
# 18 November, D089: the read by keys as the tree has it, in real (compiled) trainings at home, alone on the card:
#   sh runs/diag/near-home-speed.sh
# 400 steps from scratch each, one after another: the tree as it is (the read by keys, two 32-bit indices kept a
# pair), then from runs/diag/code-nf2 (the same forms behind flags): by keys, as a table, no read; and the tree again
# (the two tree runs are the spread). Logs: runs/speed/near-tree/NAME.log (tokens a second a lap of 100 steps, peak GB).
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python; D=$R/runs/speed/near-tree
ST=$R/data/tinystories/TinyStoriesV2-GPT4-train.txt
mkdir -p $D
run() {  # name, folder, options
  n=$1; C=$2; shift 2
  [ -e $D/$n.log ] && { echo "$n is there already"; return; }
  (cd $C && OMP_NUM_THREADS=4 $PY train.py --out $D/$n --seed 0 --steps 36000 --stop-at 400 --stories $ST "$@" > $D/$n.log 2>&1)
  echo "$n rc=$? $(date +%H:%M:%S): $(grep 'base weights' $D/$n.log | head -1 | cut -c1-60) | $(grep '^step' $D/$n.log | sed -E 's/.*loss ([0-9.]+) .* ([0-9]+)k over the last 100, peak ([0-9.]+) GB.*/\2k@\3GB(\1)/' | tr '\n' ' ')"
}
echo "start $(date +%H:%M:%S): $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
run tree-1 $R
run keys   $R/runs/diag/code-nf2 --near --fast-near
run table  $R/runs/diag/code-nf2 --near
run none   $R/runs/diag/code-nf2
run tree-2 $R
echo "done $(date +%H:%M:%S)"
