#!/bin/sh
# Does a pass of its own for a rule's second thing make the check learnable? Two runs from v21, 4,000 steps each on tasks
# alone (try28, chain_and at 30), on the same chain_and questions (a second thing is said or it is not; none is worked out):
#   runs/exp-and-p  SLM_AND=plain: the pass that takes a two-thing rule checks its second thing itself (as in exp-and)
#   runs/exp-and-n  SLM_AND=named: a pass names the second thing, the next takes the rule or stops
R=/home/lucas/agents/slm; S=/tmp/claude-1000/-home-lucas-agents-slm/f46818a6-2256-4861-90e9-52ce430b3c94/scratchpad
cd $S/try28 || exit 1
SLM_AND=plain PYTHONPATH=. $R/.venv/bin/python runs/diag/hops_and.py $R/runs/v21/model.pt > $R/runs/v21/hops-and-plain.txt 2>&1
for v in named plain; do
  name=exp-and-$(echo $v | cut -c1)
  echo "STEP $name start $(date +%H:%M:%S)"
  SLM_AND=$v $R/.venv/bin/python train.py --out $R/runs/$name --resume $R/runs/v21/model.pt --bf16 --adapt --slot-weight 8 --point-weight 8 \
    --boost chain_multi=12 deref_multi=9 chain_and=30 --steps 4000 --lr 7e-4 --warmup 200 --batch-tokens 12288 --gpu-gb 6 --eval-every 1000 \
    > $R/runs/$name.log 2>&1 || { echo "STEP $name FAILED"; tail -5 $R/runs/$name.log; exit 1; }
  SLM_AND=$v PYTHONPATH=. $R/.venv/bin/python runs/diag/hops_and.py $R/runs/$name/model.pt > $R/runs/$name/hops-and.txt 2>&1
  SLM_AND=$v PYTHONPATH=. $R/.venv/bin/python runs/diag/steps_and.py $R/runs/$name/model.pt > $R/runs/$name/steps-and.txt 2>&1
  echo "STEP $name scored $(date +%H:%M:%S): $(sed -n 2p $R/runs/$name/hops-and.txt)"
done
echo "STEP named against plain done $(date +%H:%M:%S)"
