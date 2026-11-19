#!/bin/sh
# 17 November: the 300-step check of the committed code, then the new data as a fine-tune, its control, and the scoring.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"  # a frozen copy has no data/ beside it
cd $R || exit 1
while pgrep -f 'trai[n].py --out /home' > /dev/null; do sleep 10; done
while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
echo "base-check start $(date +%H:%M:%S)"
(cd runs/diag/code-base && $PY train.py --out $R/runs/base-check --words $R/runs/diag/code-next2/slm/words.txt --seed 0 --stop-at 300 $ST > $R/runs/base-check.log 2>&1)
echo "base-check ended $(date +%H:%M:%S) rc=$?"
grep "base weights" runs/base-check.log
echo "candidate (exp-fresh-all):"; grep "^step" runs/exp-fresh-all.log | head -3 | cut -c1-80
echo "base code, no options:"; grep "^step" runs/base-check.log | head -3 | cut -c1-80
sh runs/diag/exp-one6.sh exp-data1 code-data1 3000 0 - ft:exp-v22-find5 --lr 3e-4 --warmup 100 $ST > runs/exp-data1.sh.log 2>&1
echo "exp-data1 ended $(date +%H:%M:%S)"
sh runs/diag/exp-one6.sh exp-data1-ctl code-base 3000 0 - ft:exp-v22-find5 --lr 3e-4 --warmup 100 $ST > runs/exp-data1-ctl.sh.log 2>&1
echo "exp-data1-ctl ended $(date +%H:%M:%S)"
cd runs/diag/code-data1 || exit 1
PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/exp-v22-find5/model.pt $R/runs/exp-data1-ctl/model.pt $R/runs/exp-data1/model.pt > $R/runs/exp-data1/data1.txt 2>&1
echo "data1 scored $(date +%H:%M:%S) rc=$?"
for n in exp-data1 exp-data1-ctl; do
  PYTHONPATH=. $PY -B evaluate.py $R/runs/$n/model.pt > $R/runs/$n/eval-code-data1.txt 2>&1
  (cd $R/runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/$n/model.pt > $R/runs/$n/eval-code-base.txt 2>&1)
done
echo "cross-scored $(date +%H:%M:%S)"
