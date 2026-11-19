#!/bin/sh
# 18 November (D088): the mixed-text test. Builds the mixed corpus (mix_text.py; public sources fetched by the runtime
# itself), puts a wait at the head of chain5's list, runs one test run in that wait and ends it:
#   setsid nohup sh mix_wait.sh > mix_wait.out 2>&1 < /dev/null &
# exp-mix1 = the reference run's code, model and steps (codes = runs/diag/code-long2; 12,000 + 2,000 steps, seed 0),
# with the text of both stages drawn from the mix (colab_w2.sh = colab_w.sh with its text file from STORIES; the
# stories' loss in the log stays TinyStories' held-out file). Read beside exp-long2-ref-g0, by diag/unseen.py first.
# The wait goes into the list only when the mix is built, so a failed build holds nothing up.
R=/content/slmx; OUT="/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm"
TS=/content/slm/data/tinystories
MIX=$R/text/mix1-train.txt
mkdir -p $R/text
if [ ! -s $MIX.manifest.json ]; then
  python $R/mix_text.py $MIX --tinystories $TS/TinyStoriesV2-GPT4-train.txt --words $R/words.txt --cache $R/text/cache > $R/text/mix1.out 2>&1 \
    || { echo "the mix was not built $(date -u +%H:%M:%SZ): $(tail -n 2 $R/text/mix1.out | cut -c1-300)"; exit 1; }
fi
ln -sf $TS/TinyStoriesV2-GPT4-valid.txt $R/text/mix1-valid.txt  # train.py's held-out stories: the text's path with train -> valid
cp $MIX.manifest.json "$OUT"/mix1.manifest.json 2>/dev/null
sed 's|; ST=/content/slm/data/tinystories/TinyStoriesV2-GPT4-train.txt$|; ST=${STORIES:?}|' $R/colab_w.sh > $R/colab_w2.sh
grep -q '; ST=${STORIES:?}$' $R/colab_w2.sh || { echo "colab_w2.sh was not made $(date -u +%H:%M:%SZ)"; exit 1; }
echo "the mix is built $(date -u +%H:%M:%SZ): $(ls -la $MIX | cut -c1-90)"
grep -q '^wait mix1 ' $R/chain5.list || sed -i '1i wait mix1 3590' $R/chain5.list
i=0
while [ $i -lt 1440 ] && ! pgrep -x -f "sleep 3590" > /dev/null; do sleep 5; i=$((i + 1)); done  # two hours at most for the queue to reach the wait
pgrep -x -f "sleep 3590" > /dev/null || { echo "the queue did not reach its wait: no run $(date -u +%H:%M:%SZ)"; exit 1; }
echo "the queue waits: exp-mix1 starts $(date -u +%H:%M:%SZ)"
STORIES=$MIX sh $R/colab_w2.sh exp-mix1 codes codes-rec1 --n-pre 2 --mlp 408 --dk 168 --no-m --small-emb --after-spot --fast-crowd
pkill -x -f "sleep 3590" && echo "the queue's wait ended $(date -u +%H:%M:%SZ)"
