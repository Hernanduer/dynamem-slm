#!/bin/sh
# 18 November, 17:35. = size-three.sh with the first stage carried on from a checkpoint where FROM names one:
#   FROM=RUN STORIES=TEXT S2="..." sh runs/diag/size-four.sh NAME AFTER CODE REC1 [train.py options of the new model]
#   FROM     - (default): a new model; RUN: runs/RUN/ holds model.pt, vocab.pt and optim.pt of a first stage that was
#            cut off, and it is carried on from its step to 12,000 (exp-one7.sh: --resume with --start-step)
#   STORIES, S2, NAME, AFTER, CODE, REC1 and the scores: as size-three.sh
# What a frozen copy reads from the environment (SLM_SORT_CHAIN) is passed on to training and scoring.
# First use: exp-mxh-sp3o, the comparison chain of `sort` from scratch (D090). Colab's runtime ended at step 8,900 of
# its first stage (exp-mxs-sp3o, 23:04Z); its checkpoint of step 8,000 was on Drive (runs/colab/exp-mxs-sp3o):
#   SLM_SORT_CHAIN=3 FROM=colab/exp-mxs-sp3o STORIES=data/mix/mix1-train.txt S2="--near --fast-near --own --own-sure 0.9 --pass-cost 0.05" \
#     sh runs/diag/size-four.sh exp-mxh-sp3o exp-mxh-lg code-sp4 code-g3-rec1 --spell 6
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories ${STORIES:-$R/data/tinystories/TinyStoriesV2-GPT4-train.txt}"; W=$R/runs/diag/code-next2/slm/words.txt
n=$1; after=$2; C=$3; C1=$4; shift 4
cd $R || exit 1
[ -d runs/diag/$C ] && [ -d runs/diag/$C1 ] || { echo "no code folder $C or $C1"; exit 2; }
if [ "$after" != "-" ]; then
  while [ ! -e runs/$after-g0/.scored ] && pgrep -f "size-(on[e]|tw[o]|thre[e]|fou[r]).sh $after " > /dev/null; do sleep 20; done
fi
echo "$n starts $(date +%H:%M:%S) from ${FROM:--}; SLM_SORT_CHAIN=${SLM_SORT_CHAIN:-unset}; second stage: $S2"
sh runs/diag/exp-one7.sh $n $C 36000 0 - ${FROM:--} --stop-at 12000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
echo "$n trained $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
[ -f runs/$n/model.pt ] && grep -q '^step  12000 ' runs/$n.log || { echo "$n FAILED: no model of step 12,000"; exit 1; }
sh runs/diag/exp-one7.sh $n-g0 $C 2000 0 - ft:$n --lr 3e-4 --warmup 100 $ST $S2 > runs/$n-g0.sh.log 2>&1
m=$n-g0
echo "$m trained $(date +%H:%M:%S): $(grep 'eval turns' runs/$m.log | tail -1 | cut -c1-150)"
[ -f runs/$m/model.pt ] && grep -q '^step   2000 ' runs/$m.log || { echo "$m FAILED: no model of step 2,000"; exit 1; }
(cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-var2.txt 2>&1)
(cd runs/diag/$C1 && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-rec1.txt 2>&1)
(cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$m/model.pt > $R/runs/$m/reach.txt 2>&1)
(cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1)
touch runs/$m/.scored
echo "$n scored $(date +%H:%M:%S): rec1 $(grep '^all ' runs/$m/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' runs/$m/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' runs/$m/unseen2.txt | cut -c1-140)"
