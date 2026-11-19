#!/bin/sh
# 18 November: what does the read inside a chunk (--near) cost? Alone on the card, after the long run (the user:
# "curious on real numbers of speed and memory cost").   sh speed_near.sh   (from speed_wait.sh)
# Training, from /content/slmx/codeg, each run by itself, a base run before and after the run with the read (the two
# base runs are the spread): 800 steps from scratch (stage one of the 36,000-step schedule), then 600 steps on a
# trained model (stage two, as the test runs' second stage). Then speed_near.py: scoring and a token a call.
# Logs and speed_all.out go to Drive e2e_out/slm/speed-near. Nothing is started after 25 minutes.
R=/content/slmx; ST=/content/slm/data/tinystories/TinyStoriesV2-GPT4-train.txt
OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm/speed-near"
D=$R/speed-near; M=$R/runs/exp-long1-ref-g0/model.pt; t0=$(date +%s)
mkdir -p $D "$OUT"; cd $R/codeg || exit 1
run() {  # name, train.py options
  n=$1; shift
  [ $(( $(date +%s) - t0 )) -gt 1500 ] && { echo "$n not started: out of time"; return; }
  python train.py --out $D/$n --seed 0 --stories $ST "$@" > $D/$n.log 2>&1
  echo "$n rc=$? $(date -u +%H:%M:%SZ): $(grep -c '^step' $D/$n.log) laps; last: $(grep '^step' $D/$n.log | tail -1 | cut -c1-150)"
  cp $D/$n.log "$OUT"/ 2>/dev/null
}
echo "SPEED start $(date -u +%H:%M:%SZ): $(nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader)"
run fresh-base-1 --words $R/words.txt --steps 36000 --stop-at 800
run fresh-near   --words $R/words.txt --steps 36000 --stop-at 800 --near
run fresh-base-2 --words $R/words.txt --steps 36000 --stop-at 800
run tuned-base-1 --resume $M --steps 600 --lr 3e-4 --warmup 100
run tuned-near   --resume $M --steps 600 --lr 3e-4 --warmup 100 --near
run tuned-base-2 --resume $M --steps 600 --lr 3e-4 --warmup 100
if [ $(( $(date +%s) - t0 )) -le 1500 ]; then
  PYTHONPATH=. python -B $R/speed_near.py $M 2>&1 | grep -v Warning > $D/infer.txt
  cp $D/infer.txt "$OUT"/ 2>/dev/null; tail -n 4 $D/infer.txt
fi
echo "SPEED done $(date -u +%H:%M:%SZ)"
