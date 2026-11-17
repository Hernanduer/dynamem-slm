#!/bin/sh
# Push 23, every timing in one go, runs in turn (the GPU is shared): inference and scoring before and after
# items 5-7, how much of a batch still loops at each pass, a training step with items 1-3, grouped keys (item 4)
# on untrained models with every pass forced, and a short train.py run with the pass compiled.
R=/home/lucas/agents/slm; S=/tmp/claude-1000/-home-lucas-agents-slm/f46818a6-2256-4861-90e9-52ce430b3c94/scratchpad; O=$R/runs/speed/push23; PY=$R/.venv/bin/python
while pgrep -f 'bench_ste[p].py' > /dev/null; do sleep 5; done
(while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1200 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping" >> $O/bench-all.log; pkill -f 'bench_[a-z]*[.]py'; pkill -f 'trai[n].py --out $S'; break; }; done) & G=$!
echo "--- started $(date +%H:%M:%S)" > $O/bench-all.log
: > $O/bench-infer.log
for turn in 1 2; do
  (cd $S/before57 && PYTHONPATH=. timeout 600 $PY -B $R/runs/diag/bench_infer.py --label "before items 5-7" 2>&1 | grep -v "^$" | tail -9 >> $O/bench-infer.log)
  (cd $R && PYTHONPATH=. timeout 600 $PY -B runs/diag/bench_infer.py --label "after items 5-7" 2>&1 | grep -v "^$" | tail -9 >> $O/bench-infer.log)
  (cd $R && PYTHONPATH=. timeout 600 $PY -B runs/diag/bench_infer.py --label "after items 5-7" --bf16 2>&1 | grep -v "^$" | tail -9 >> $O/bench-infer.log)
done
echo "--- inference done $(date +%H:%M:%S)" >> $O/bench-all.log
(cd $R && PYTHONPATH=. timeout 600 $PY -B $S/active_by_pass.py > $O/active-by-pass.txt 2>&1)
echo "--- passes counted $(date +%H:%M:%S)" >> $O/bench-all.log
: > $O/bench-train.log
for turn in 1 2 3; do
  (cd $S/before23 && PYTHONPATH=. timeout 300 $PY -B $R/runs/diag/bench_step.py --label "before (push 22 + chain_and)" --repeat 1 2>&1 | grep p_seq >> $O/bench-train.log)
  (cd $R && PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "2: attention split" --repeat 1 2>&1 | grep p_seq >> $O/bench-train.log)
  (cd $R && PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "1+2: and stories not forced" --repeat 1 --story-share 0 2>&1 | grep p_seq >> $O/bench-train.log)
  (cd $R && PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "2+3: split, pass compiled" --repeat 1 --compile 2>&1 | grep p_seq >> $O/bench-train.log)
  (cd $R && PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --label "1+2+3: all three" --repeat 1 --compile --story-share 0 2>&1 | grep p_seq >> $O/bench-train.log)
done
echo "--- training steps done $(date +%H:%M:%S)" >> $O/bench-all.log
: > $O/bench-kv.log
for turn in 1 2 3; do
  for g in 6 3 2; do
    (cd $R && PYTHONPATH=. timeout 300 $PY -B runs/diag/bench_step.py --resume $S/fresh-${g}kv/model.pt --label "untrained, $g heads of keys and values" --repeat 1 --p-seq 1.0 2>&1 | grep p_seq >> $O/bench-kv.log)
  done
done
echo "--- grouped keys done $(date +%H:%M:%S)" >> $O/bench-all.log
(cd $R && timeout 900 $PY train.py --out $S/smoke-compile --resume runs/v21/model.pt --bf16 --slot-weight 8 --point 32 --point-weight 8 --stories data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 300 --eval-every 100 --lr 1e-5 --warmup 10 --batch-tokens 24576 --compile > $O/smoke-compile.log 2>&1; echo "--- train.py --compile, 300 steps: exit $? at $(date +%H:%M:%S)" >> $O/bench-all.log)
kill $G 2>/dev/null
echo "--- ended $(date +%H:%M:%S)" >> $O/bench-all.log
