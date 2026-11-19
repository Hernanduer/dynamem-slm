#!/bin/sh
# 18 November, 17:05. = size-two.sh with the text and the second stage's options from the environment, as Colab's
# colab_w3.sh has them: a run from scratch at home that can be read beside the Colab runs of chain7.sh (kind n).
#   STORIES=TEXT S2="--near --fast-near" sh runs/diag/size-three.sh NAME AFTER CODE REC1 [train.py options of the new model]
#   STORIES  the training text (default: TinyStories); train.py takes its held-out stories from the -valid.txt beside it
#   S2       train.py options of the second stage alone (the read inside a chunk comes in there: N193)
#   NAME, AFTER, CODE, REC1 and the scores: as size-two.sh
# First use: exp-mxs-lg, the three logic tasks of D090 from scratch on the mixed text (data/mix/mix1-train.txt, taken
# from Drive: md5 8022ce58a939bc39ec07baa0ed18ab08), when the Colab runtime with the queue could not be reached.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories ${STORIES:-$R/data/tinystories/TinyStoriesV2-GPT4-train.txt}"; W=$R/runs/diag/code-next2/slm/words.txt
n=$1; after=$2; C=$3; C1=$4; shift 4
cd $R || exit 1
[ -d runs/diag/$C ] && [ -d runs/diag/$C1 ] || { echo "no code folder $C or $C1"; exit 2; }
if [ "$after" != "-" ]; then
  while [ ! -e runs/$after-g0/.scored ] && pgrep -f "size-(on[e]|tw[o]|thre[e]).sh $after " > /dev/null; do sleep 20; done
fi
sh runs/diag/exp-one7.sh $n $C 36000 0 - - --stop-at 12000 --words $W $ST "$@" > runs/$n.sh.log 2>&1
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
