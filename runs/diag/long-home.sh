#!/bin/sh
# One long run on the home card, for when Colab is not there (the user, 17 November 23:35: "something like a 70k step
# run on the colab with all the best findings here, so we can see where we still have gaps at long training"; the local
# card is the standing fallback while no Colab runtime is connected). As a `job` of runs/diag/home2.list:
#   job NAME long-home.sh NAME STEPS CODE CODE-REC1 [train.py options of the model]
# One training of STEPS steps from runs/diag/CODE (chains of up to 24 steps from half the steps on, as train.py lays a
# run out), started and restarted by exp-one7.sh (it carries on from the last checkpoint after a stop). Every 10,000
# steps the checkpoint is kept with its word vectors (runs/NAME/at-10k/, at-20k/, ...), as colab_long.sh keeps them.
# Then scored: both test sets (CODE for var2's conversations, CODE-REC1 for the older set), chains by length, unseen
# wordings, and each kept checkpoint on var2's set. Marks: runs/NAME/.scored and runs/diag/NAME/.scored.
echo 1000 > /proc/self/oom_score_adj
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
ST="--stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt"; W=$R/runs/diag/code-next2/slm/words.txt
n=$1; steps=$2; C=$3; C1=$4; shift 4
cd $R || exit 1
[ -d runs/diag/$C ] && [ -d runs/diag/$C1 ] || { echo "no code folder $C or $C1"; exit 2; }
mkdir -p runs/$n runs/diag/$n
(
  while sleep 20; do
    k=$(grep '^step' runs/$n.log 2>/dev/null | tail -1 | awk '{print int(($2 - 100) / 10000)}')
    if [ -n "$k" ] && [ "$k" -gt 0 ] && [ ! -d runs/$n/at-${k}0k ]; then  # the checkpoint of step k * 10,000 is on disk and the next is 900 steps off
      mkdir -p runs/$n/at-${k}0k.part && cp runs/$n/model.pt runs/$n/vocab.pt runs/$n/at-${k}0k.part/ && mv runs/$n/at-${k}0k.part runs/$n/at-${k}0k
      echo "$n kept at-${k}0k $(date +%H:%M:%S): $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
    fi
  done
) &
K=$!
sh runs/diag/exp-one7.sh $n $C $steps 0 - - --words $W $ST "$@" > runs/$n.sh.log 2>&1
kill $K 2>/dev/null
grep -q "STEP $n \(trained\|already trained\)" runs/$n.sh.log || { echo "$n FAILED $(date +%H:%M:%S): $(tail -n 1 runs/$n.sh.log | cut -c1-120)"; exit 1; }
echo "$n trained $(date +%H:%M:%S): $(grep 'base weights' runs/$n.log | head -1 | cut -c1-40); $(grep 'eval turns' runs/$n.log | tail -1 | cut -c1-150)"
m=$n
(cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-var2.txt 2>&1)
(cd runs/diag/$C1 && PYTHONPATH=. $PY -B evaluate.py $R/runs/$m/model.pt > $R/runs/$m/eval-code-rec1.txt 2>&1)
(cd runs/diag/$C && PYTHONPATH=. $PY -B $R/runs/diag/reach.py $R/runs/$m/model.pt > $R/runs/$m/reach.txt 2>&1)
(cd runs/diag/$C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. $PY -B $R/runs/diag/unseen.py $R/runs/$m/model.pt 64 > $R/runs/$m/unseen2.txt 2>&1)
for d in runs/$m/at-*; do
  [ -d "$d" ] && (cd runs/diag/$C && PYTHONPATH=. $PY -B evaluate.py $R/$d/model.pt > $R/$d/eval-code-var2.txt 2>&1)
done
touch runs/$m/.scored runs/diag/$n/.scored
echo "$n scored $(date +%H:%M:%S): rec1 $(grep '^all ' runs/$m/eval-code-rec1.txt | cut -c1-40) | var2 $(grep '^all ' runs/$m/eval-code-var2.txt | cut -c1-40) | $(grep 'every question' runs/$m/unseen2.txt | cut -c1-140)"
