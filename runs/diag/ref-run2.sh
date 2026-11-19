#!/bin/sh
# As ref-run.sh, with the copy the older test set is scored from named too (a data copy that changes slm/model.py,
# as the long run's does with SPAN, needs both test sets scored with that model.py):
#   job NAME ref-run2.sh NAME CODE CODE-REC1 [train.py options of the model]
R=/home/lucas/agents/slm; cd $R || exit 1
n=$1; C=$2; C1=$3; shift 3
sh runs/diag/size-two.sh $n - $C $C1 "$@"
[ -e runs/$n-g0/.scored ] && mkdir -p runs/diag/$n && touch runs/diag/$n/.scored
