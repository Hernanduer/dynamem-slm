#!/bin/sh
# A full test run (12,000 + 2,000 steps, scored on both test sets) trained from a data copy other than the base's, as a
# `job` of runs/diag/home2.list (its `w` kind always trains from code-var2w):
#   job NAME ref-run.sh NAME CODE [train.py options of the model]
# CODE: the frozen copy to train from (runs/diag/CODE; its scoring conversations are the base's, so its test set is
# var2's); the older test set is scored from code-rec1w. The run is runs/NAME-g0 as any other; the queue's mark is
# runs/diag/NAME/.scored.
R=/home/lucas/agents/slm; cd $R || exit 1
n=$1; C=$2; shift 2
sh runs/diag/size-two.sh $n - $C code-rec1w "$@"
[ -e runs/$n-g0/.scored ] && mkdir -p runs/diag/$n && touch runs/diag/$n/.scored
