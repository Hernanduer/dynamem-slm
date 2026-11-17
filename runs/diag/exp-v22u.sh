#!/bin/sh
# Reading the word before, then the vocabulary, on top of v22 (2026-11-16 19:52). Replaces runs/diag/exp-v22v.sh,
# which was stopped while it waited. Each run starts only with 5.5 GB of host memory available and resumes
# itself after a guard stop; one training at a time; this script waits for exp-v22z2.sh and exp-v22w.sh.
#   exp-v22-back   runs/diag/code-v22-back/   3,000 steps. The user (D045) wants worked-out second things made to
#                  work. v22 names a second thing written after the first 90% of the time and one written before
#                  it 0.6%; what a thing follows from (`if d then p`, from p) 0%. The code adds the two lookups
#                  alone (tasks `gives`, `with`: slm.tasks.before) and a one-pass layout for the worked-out step
#                  (`d p`). Read: runs/exp-v22-back/before-why.txt, steps-and.txt, hops-and.txt (and v22's own in
#                  runs/v22/*-back.txt), held-words.txt, thresholds.txt, eval-1024.txt.
#   exp-v22-words  runs/diag/code-v22-words/  2,000 steps: v22 with 8,192 words (see runs/diag/exp-v22v.sh).
#                  chain_and has four times its share here (24 for 6): the afternoon's exp-and-n, which trained on
#                  it at 14% of its turns for 4,000 steps, names a second thing as well written before the first
#                  as after (53% and 46% on today's questions, half of which use words it never saw; 97.9% on its
#                  own), where v22, with the task at 3.5% of the turns of half its batches, learned one order only.
# Stages go to runs/exp-v22u.log.
R=/home/lucas/agents/slm; PY=$R/.venv/bin/python
run() {
  name=$1; steps=$3; cd $R/runs/diag/$2 || return 1; shift 3
  tries=0
  while :; do
    while [ "$(free -m | awk 'NR==2{print $7}')" -lt 5500 ]; do sleep 20; done
    start=$($PY -c "import torch; print(torch.load('$R/runs/$name/optim.pt', map_location='cpu')['step'])" 2>/dev/null) || start=0
    if [ "$start" -ge "$steps" ]; then echo "STEP $name already trained"; return 0; fi
    if [ "$start" -gt 0 ]; then from="--resume $R/runs/$name/model.pt --start-step $start"; else from="--resume $R/runs/v22/model.pt"; fi
    (while sleep 5; do a=$(free -m | awk 'NR==2{print $7}'); [ "$a" -lt 1000 ] && { echo "LOW MEMORY $a MB at $(date +%H:%M:%S): stopping"; pkill -f 'trai[n].py --out /home/lucas/agents/slm/runs/exp-v22'; break; }; done) & G=$!
    echo "STEP $name start from step $start at $(date +%H:%M:%S)"
    $PY train.py --out $R/runs/$name $from --bf16 --adapt --slot-weight 8 --point-weight 8 --boost chain_multi=12 deref_multi=9 \
      --stories $R/data/tinystories/TinyStoriesV2-GPT4-train.txt --steps $steps --lr 3e-4 --warmup 100 --batch-tokens 24576 --eval-every 1000 --compile --halt-regret 4 "$@" \
      >> $R/runs/$name.log 2>&1; rc=$?
    kill $G 2>/dev/null
    [ $rc -eq 0 ] && { echo "STEP $name trained $(date +%H:%M:%S)"; return 0; }
    tries=$((tries + 1))
    echo "STEP $name stopped at $(date +%H:%M:%S) (try $tries): $(tail -1 $R/runs/$name.log | cut -c1-80)"
    [ $tries -ge 8 ] && { echo "STEP $name FAILED at $(date +%H:%M:%S)"; return 1; }
  done
}
score() {  # model, code folder, diagnostic, output name, arguments
  cd $R/runs/diag/$2 && PYTHONPATH=. $PY -B $R/runs/diag/$3.py $R/runs/$1/model.pt $5 $6 > $R/runs/$1/$4.txt 2>&1
}
while pgrep -f 'diag/exp-v22z[2].sh|diag/exp-v22[w].sh' > /dev/null; do sleep 15; done
if run exp-v22-back code-v22-back 3000 --boost chain_multi=12 deref_multi=9 chain_and=24 gives=6 with=6; then
  score exp-v22-back code-v22-back before_why before-why; score exp-v22-back code-v22-back steps_and steps-and; score exp-v22-back code-v22-back hops_and hops-and
  score v22 code-v22-back before_why before-why-back; score v22 code-v22-back steps_and steps-and-back; score v22 code-v22-back hops_and hops-and-back
  score exp-v22-back code-v22-back held_words held-words "192 all"; score exp-v22-back code-v22-back thresholds thresholds 256
  cd $R/runs/diag/code-v22-back && $PY evaluate.py $R/runs/exp-v22-back/model.pt --n 256 --len 1024 > $R/runs/exp-v22-back/eval-1024.txt 2>&1
  echo "STEP exp-v22-back scored $(date +%H:%M:%S)"
fi
if run exp-v22-words code-v22-words 2000 --grow $R/runs/diag/code-v22-words/words8k.txt; then
  score exp-v22-words code-v22-words new_words new-words 192; score exp-v22-words code-v22-words held_words held-words "192 all"
  score exp-v22-words code-v22-words thresholds thresholds 256
  cd $R/runs/diag/code-v22-words && $PY evaluate.py $R/runs/exp-v22-words/model.pt --n 256 --len 1024 > $R/runs/exp-v22-words/eval-1024.txt 2>&1
  echo "STEP exp-v22-words scored $(date +%H:%M:%S)"
fi
echo "--- reading backward and the vocabulary test ended $(date +%H:%M:%S)"
