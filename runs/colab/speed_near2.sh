#!/bin/sh
# 18 November: does the read inside a chunk cost less when it matches keys (--fast-near) than as a table of writes?
# Alone on the card, between two jobs of chain5 (its line `wait speed-near2 1490`).   sh speed_near2.sh   (from speed_wait2.sh)
# From /content/slmx/codef (= codeg with runs/diag/code-nf1's slm/model.py and train.py), each run by itself: the read by
# keys, as a table, by keys again (the two runs by keys are the spread), and no read: 800 steps from scratch, then 600
# steps on a trained model. Then speed_near2.py: scoring, the three ways. Logs and speed_all.out go to Drive
# e2e_out/slm/speed-near2. Nothing is started after 20 minutes.
R=/content/slmx; ST=/content/slm/data/tinystories/TinyStoriesV2-GPT4-train.txt
OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm/speed-near2"
D=$R/speed-near2; M=$R/runs/exp-long1-ref-g0/model.pt; t0=$(date +%s)
mkdir -p $D "$OUT"; cd $R/codef || exit 1
run() {  # name, train.py options
  n=$1; shift
  [ $(( $(date +%s) - t0 )) -gt 1200 ] && { echo "$n not started: out of time"; return; }
  python train.py --out $D/$n --seed 0 --stories $ST "$@" > $D/$n.log 2>&1
  echo "$n rc=$? $(date -u +%H:%M:%SZ): $(grep -c '^step' $D/$n.log) laps; first: $(grep '^step' $D/$n.log | head -1 | cut -c1-30) last: $(grep '^step' $D/$n.log | tail -1 | cut -c1-150)"
  cp $D/$n.log "$OUT"/ 2>/dev/null
}
echo "SPEED start $(date -u +%H:%M:%SZ): $(nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader)"
run fresh-keys-1 --words $R/words.txt --steps 36000 --stop-at 800 --near --fast-near
run fresh-table  --words $R/words.txt --steps 36000 --stop-at 800 --near
run fresh-keys-2 --words $R/words.txt --steps 36000 --stop-at 800 --near --fast-near
run fresh-base   --words $R/words.txt --steps 36000 --stop-at 800
run tuned-keys-1 --resume $M --steps 600 --lr 3e-4 --warmup 100 --near --fast-near
run tuned-table  --resume $M --steps 600 --lr 3e-4 --warmup 100 --near
run tuned-keys-2 --resume $M --steps 600 --lr 3e-4 --warmup 100 --near --fast-near
run tuned-base   --resume $M --steps 600 --lr 3e-4 --warmup 100
if [ $(( $(date +%s) - t0 )) -le 1320 ]; then
  PYTHONPATH=. python -B $R/speed_near2.py $M 2>&1 | grep -v Warning > $D/infer.txt
  cp $D/infer.txt "$OUT"/ 2>/dev/null; tail -n 5 $D/infer.txt
fi
echo "SPEED done $(date -u +%H:%M:%SZ)"
