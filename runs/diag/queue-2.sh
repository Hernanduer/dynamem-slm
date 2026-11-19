#!/bin/sh
# 17 November: after the data test (queue-data1.sh): two 300-step repeats that measure what two identical runs differ by,
# then the new data with the review's fixes from scratch (code-data2: exp-data2, as the shared-heads baseline was run),
# then the ways to spend the 129,024 weights that --kv-heads 2 frees (D056), each as the shared-heads baseline was run
# (exp-fresh-all-kv2: 12,000 steps of the 36,000 schedule, then 2,000 gate steps; seed 0; 4,096 words), then seed 1 of the baseline.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"
cd $R || exit 1
while pgrep -f 'queue-data[1].sh' > /dev/null; do sleep 20; done
idle() {
  while pgrep -f 'trai[n].py --out /home' > /dev/null; do sleep 10; done
  while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
}
idle; echo "cand-check start $(date +%H:%M:%S)"
(cd runs/diag/code-point6-find && $PY train.py --out $R/runs/cand-check --words $R/runs/diag/code-point6-find/slm/words.txt --in-proj --head 32 --expand 4096 \
  --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 chain_and=24 gives=6 with=6 $ST --steps 36000 --seed 0 \
  --batch-tokens 24576 --eval-every 1000 --compile --halt-regret 4 --stop-at 300 --chain-weight 1 --ahead --nowhere \
  --words $R/runs/diag/code-next2/slm/words.txt > $R/runs/cand-check.log 2>&1)
idle; echo "base-check2 start $(date +%H:%M:%S)"
(cd runs/diag/code-base && $PY train.py --out $R/runs/base-check2 --words $R/runs/diag/code-next2/slm/words.txt --seed 0 --stop-at 300 $ST > $R/runs/base-check2.log 2>&1)
for n in exp-fresh-all cand-check base-check base-check2; do echo "$n: $(grep '^step' runs/$n.log | head -3 | awk '{printf "%s ", $4}')"; done
run() {  # name, code folder, seed, options of the 12,000 steps
  n=$1; c=$2; seed=$3; shift 3
  sh runs/diag/exp-one5.sh $n $c 36000 $seed - - --stop-at 12000 --chain-weight 1 --ahead --nowhere --kv-heads 2 --words $R/runs/diag/code-next2/slm/words.txt "$@" > runs/$n.sh.log 2>&1
  sh runs/diag/exp-one5.sh $n-g0 $c 2000 $seed - ft:$n --lr 3e-4 --warmup 100 --chain-weight 1 --ahead --nowhere > runs/$n-g0.sh.log 2>&1
  (cd runs/diag/$c && PYTHONPATH=. $PY -B $R/runs/diag/exists_why.py $R/runs/$n-g0/model.pt 256 > $R/runs/$n-g0/exists-why.txt 2>&1)
  echo "$n and $n-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n-g0.log | tail -1 | cut -c1-150)"
}
# the new data, from scratch: 12,000 steps and 2,000 gate steps of the tree's code (kv-heads 2 by default), 4,096 words as the baseline
sh runs/diag/exp-one6.sh exp-data2 code-data2 36000 0 - - --stop-at 12000 --words $R/runs/diag/code-next2/slm/words.txt $ST > runs/exp-data2.sh.log 2>&1
sh runs/diag/exp-one6.sh exp-data2-g0 code-data2 2000 0 - ft:exp-data2 --lr 3e-4 --warmup 100 $ST > runs/exp-data2-g0.sh.log 2>&1
(cd runs/diag/code-data2 && PYTHONPATH=. $PY -B $R/runs/diag/data1.py $R/runs/exp-fresh-all-kv2-g0/model.pt $R/runs/exp-data2-g0/model.pt > $R/runs/exp-data2-g0/data1.txt 2>&1
 PYTHONPATH=. $PY -B evaluate.py $R/runs/exp-fresh-all-kv2-g0/model.pt > $R/runs/exp-data2-g0/eval-code-data2.of-exp-fresh-all-kv2-g0.txt 2>&1
 PYTHONPATH=. $PY -B evaluate.py $R/runs/exp-data2-g0/model.pt > $R/runs/exp-data2-g0/eval-code-data2.txt 2>&1)
(cd runs/diag/code-base && PYTHONPATH=. $PY -B evaluate.py $R/runs/exp-data2-g0/model.pt > $R/runs/exp-data2-g0/eval-code-base.txt 2>&1)
echo "exp-data2 and exp-data2-g0 ended $(date +%H:%M:%S): $(grep 'base weights' runs/exp-data2.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/exp-data2-g0.log | tail -1 | cut -c1-150)"
run exp-size-mlp code-size1 0 --mlp 632
run exp-size-d code-size1 0 --d 192
run exp-size-pre code-size1 0 --n-pre 2 --mlp 408
run exp-fresh-all-kv2-s1 code-point6-find 1
echo "queue-size ended $(date +%H:%M:%S)"
