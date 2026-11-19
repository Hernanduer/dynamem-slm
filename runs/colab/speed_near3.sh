#!/bin/sh
# 18 November, D089: what the read by keys costs in a compiled training as the tree has it (the pairs made in blocks,
# nothing kept for a pair: /content/slmx/codef3 = codef with runs/diag/code-nf3's slm/model.py), beside the form with
# two 32-bit indices kept a pair (codef2 = code-nf2's), and no read. Alone on the card, in chain6's job
# `wait speed-near3 1190`.   sh speed_near3.sh   (from speed_wait3.sh)
# As speed_near2.sh (the table's and the first key form's numbers are there, on the same card): 800 steps from scratch,
# then 600 steps on a trained model; the two runs of the tree's form are the spread. Logs and speed_all.out go to Drive
# e2e_out/slm/speed-near3. Nothing is started after 16 minutes.
# (Second version, sent before the first had started: that one timed codef2 beside codef.)
R=/content/slmx; ST=/content/slm/data/tinystories/TinyStoriesV2-GPT4-train.txt
OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm/speed-near3"
D=$R/speed-near3; M=$R/runs/exp-long1-ref-g0/model.pt; t0=$(date +%s)
mkdir -p $D "$OUT"
run() {  # name, code folder, train.py options
  n=$1; C=$2; shift 2
  [ $(( $(date +%s) - t0 )) -gt 960 ] && { echo "$n not started: out of time"; return; }
  (cd $R/$C && python train.py --out $D/$n --seed 0 --stories $ST "$@" > $D/$n.log 2>&1)
  echo "$n rc=$? $(date -u +%H:%M:%SZ): $(grep -c '^step' $D/$n.log) laps; first: $(grep '^step' $D/$n.log | head -1 | cut -c1-30) last: $(grep '^step' $D/$n.log | tail -1 | cut -c1-150)"
  cp $D/$n.log "$OUT"/ 2>/dev/null
}
echo "SPEED start $(date -u +%H:%M:%SZ): $(nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader)"
run fresh-blocks-1 codef3 --words $R/words.txt --steps 36000 --stop-at 800 --near --fast-near
run fresh-two      codef2 --words $R/words.txt --steps 36000 --stop-at 800 --near --fast-near
run fresh-blocks-2 codef3 --words $R/words.txt --steps 36000 --stop-at 800 --near --fast-near
run fresh-base     codef3 --words $R/words.txt --steps 36000 --stop-at 800
run tuned-blocks-1 codef3 --resume $M --steps 600 --lr 3e-4 --warmup 100 --near --fast-near
run tuned-two      codef2 --resume $M --steps 600 --lr 3e-4 --warmup 100 --near --fast-near
run tuned-blocks-2 codef3 --resume $M --steps 600 --lr 3e-4 --warmup 100 --near --fast-near
run tuned-base     codef3 --resume $M --steps 600 --lr 3e-4 --warmup 100
echo "SPEED done $(date -u +%H:%M:%SZ)"
