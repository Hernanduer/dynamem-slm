#!/bin/sh
# 17 November, 11:45: the test of D057 (a cap of 100, longer chains, two stages), put before the size runs.
# Waits until queue-3.sh has scored exp-data3 and exp-data3-g0 (the final data, 12,000 steps + 2,000 gate steps), stops it there, then:
#   exp-stage2   the second stage as a fine-tune of exp-data3 (which is the first: chains of up to 7 steps): 2,000 steps with
#                --cap 100 --reach 24. Same start, steps, rate and seed as exp-data3-g0, which is its control (8 passes, short chains).
#   exp-cap-g0   the cap alone: the same 2,000 steps with --cap 100 and the short chains: what opening the cap changes by itself.
#   reach.py (chains by their length) and evaluate.py of code-cap1 (the short chains' test set) on the three; data1.py on the two new ones.
# Then what queue-3.sh had left: the three size runs and the baseline's second seed, from runs/diag/code-data3.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
cd $R || exit 1
until [ -s runs/exp-data3-g0/eval-code-base.txt ]; do sleep 20; done
sleep 5
pkill -f 'queue-[3].sh'; pkill -f 'exp-on[e]6.sh exp-size3-mlp'; sleep 2; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-size3-mlp '; sleep 5
[ -d runs/exp-size3-mlp ] && mv runs/exp-size3-mlp runs/exp-size3-mlp.stopped && echo "queue-3.sh stopped at its first size run $(date +%H:%M:%S)"
for f in runs/exp-size3-mlp.log runs/exp-size3-mlp.sh.log; do [ -e $f ] && mv $f $f.stopped; done
sh runs/diag/exp-one6.sh exp-stage2 code-cap1 2000 0 - ft:exp-data3 --lr 3e-4 --warmup 100 --cap 100 --reach 24 $ST > runs/exp-stage2.sh.log 2>&1
echo "exp-stage2 ended $(date +%H:%M:%S): $(grep 'eval turns' runs/exp-stage2.log | tail -1 | cut -c1-150)"
sh runs/diag/exp-one6.sh exp-cap-g0 code-cap1 2000 0 - ft:exp-data3 --lr 3e-4 --warmup 100 --cap 100 $ST > runs/exp-cap-g0.sh.log 2>&1
echo "exp-cap-g0 ended $(date +%H:%M:%S): $(grep 'eval turns' runs/exp-cap-g0.log | tail -1 | cut -c1-150)"
(cd runs/diag/code-cap1 && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/exp-data3-g0/model.pt $R/runs/exp-cap-g0/model.pt $R/runs/exp-stage2/model.pt > $R/runs/exp-stage2/reach.txt 2>&1)
for n in exp-data3-g0 exp-cap-g0 exp-stage2; do
  (cd runs/diag/code-cap1 && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n/model.pt > $R/runs/exp-stage2/eval-code-cap1.of-$n.txt 2>&1)
done
for n in exp-cap-g0 exp-stage2; do
  (cd runs/diag/code-cap1 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n/model.pt > $R/runs/$n/data1.txt 2>&1)
done
echo "stage test scored $(date +%H:%M:%S)"
run3() {  # name, seed, options of the 12,000 steps (as queue-3.sh)
  n=$1; seed=$2; shift 2
  sh runs/diag/exp-one6.sh $n code-data3 36000 $seed - - --stop-at 12000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
  sh runs/diag/exp-one6.sh $n-g0 code-data3 2000 $seed - ft:$n --lr 3e-4 --warmup 100 $ST > runs/$n-g0.sh.log 2>&1
  (cd runs/diag/code-data3 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/data1.txt 2>&1)
  (cd runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n-g0/model.pt > $R/runs/$n-g0/eval-code-base.txt 2>&1)
  echo "$n and $n-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
}
run3 exp-size3-mlp 0 --mlp 632
run3 exp-size3-d 0 --d 192
run3 exp-size3-pre 0 --n-pre 2 --mlp 408
run3 exp-data3-s1 1
echo "queue-4 ended $(date +%H:%M:%S)"
