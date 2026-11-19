#!/bin/sh
# 17 November, 14:25: one short test before the from-scratch baseline, because its outcome decides which data the baseline
# and the size runs are made with. var_if is at chance in every run, also where plain `if` is learned (exp-data3-onb: if 70%,
# var_if 42.6%), and the boosted model takes two passes for a plain `if` (52.6% after one, 70.4% after two).
#   runs/diag/code-data4 = code-data3 with the comparison's outcome as a step of thought: `if`: one step (yes / no), then the
#   word; var_if's word questions: the variables, the number, yes / no, then the word.
#   exp-data3-ont: exp-data3 carried on from step 12,000, 4,000 steps, --boost if=12 arith=12 order=12, from code-data4.
#   Control: exp-data3-onb (the same from code-data3).
# Stops queue-8.sh and exp-cmp (10 minutes in; it is started again after this, from the code this test picks).
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
cd $R || exit 1
pkill -f 'queue-[8].sh'; pkill -f 'exp-on[e]6.sh exp-cmp '; sleep 2; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-cmp '; sleep 5
[ -d runs/exp-cmp ] && mv runs/exp-cmp runs/exp-cmp.stopped && echo "queue-8.sh stopped in exp-cmp $(date +%H:%M:%S)"
for f in runs/exp-cmp.log runs/exp-cmp.sh.log; do [ -e $f ] && mv $f $f.stopped; done
n=exp-data3-ont
sh runs/diag/exp-one6.sh $n code-data4 36000 0 - exp-data3 --stop-at 16000 --words $W $ST --boost if=12 arith=12 order=12 > runs/$n.sh.log 2>&1
(cd runs/diag/code-data4 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/$n/model.pt > $R/runs/$n/data1.txt 2>&1)
for t in if var_if arith order; do
  (cd runs/diag/code-data4 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/if_look.py $R/runs/$n/model.pt $t > $R/runs/$n/look-$t.txt 2>&1)
done
(cd runs/diag/code-data3 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/if_look.py $R/runs/exp-data3-onb/model.pt var_if > $R/runs/exp-data3-onb/look-var_if.txt 2>&1)
echo "thought test scored $(date +%H:%M:%S): $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
