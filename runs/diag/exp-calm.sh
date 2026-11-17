#!/bin/sh
# Story tokens never forced through every pass (train.py --explore story=0, the new default) against forcing them as
# before (--explore with no value): v21 carried on for 2,000 steps of its own recipe, half the batches stories, each way.
#   runs/exp-calm      story tokens obey the gate      runs/exp-calm-ctl   forced as the others (the old way)
R=/home/lucas/agents/slm
cd $R || exit 1
for name in exp-calm exp-calm-ctl; do
  if [ $name = exp-calm ]; then how="--explore story=0"; else how="--explore"; fi
  echo "STEP $name start $(date +%H:%M:%S)"
  .venv/bin/python train.py --out runs/$name --resume runs/v21/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
    --stories data/tinystories/TinyStoriesV2-GPT4-train.txt --steps 2000 --lr 7e-4 --warmup 200 --batch-tokens 24576 --eval-every 1000 $how \
    > runs/$name.log 2>&1 || { echo "STEP $name FAILED"; tail -5 runs/$name.log; exit 1; }
  PYTHONPATH=. .venv/bin/python runs/diag/story_passes.py runs/$name/model.pt > runs/$name/story-passes.txt 2>&1
  .venv/bin/python evaluate.py runs/$name/model.pt --n 128 --len 1024 > runs/$name/eval-1024.txt 2>&1
  echo "STEP $name scored $(date +%H:%M:%S)"
done
PYTHONPATH=. .venv/bin/python runs/diag/story_passes.py runs/v21/model.pt > runs/v21/story-passes.txt 2>&1
echo "STEP calm stories done $(date +%H:%M:%S)"
