#!/usr/bin/env bash
# Score one model on the six benchmarks, one after the other (one process at a time, CPU, 4 threads).
#   runs/diag/bench/run_all.sh CODE_FOLDER CKPT TAG [WORDINGS]
# e.g. runs/diag/bench/run_all.sh runs/diag/code-gn9 runs/exp-mxh-dh-g0/model.pt dh        (every wording)
#      runs/diag/bench/run_all.sh runs/diag/code-gp runs/exp-mxh-dp-g0/model.pt dp A        (wording A only)
set -euo pipefail
root=/home/lucas/agents/slm
code=$root/$1 ckpt=$root/$2 tag=$3 ways=${4:-}
cd "$code"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:$root/runs/diag/bench OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
py=$root/.venv/bin/python
w=${ways:+--wordings $ways}
for spec in "clutrr 200" "mctest 200" "babi 100" "boxes 100" "stepgame 100" \
            "proofwriter 100 --groups OWA-d0,OWA-d1,OWA-d2,OWA-d3,OWA-d4,OWA-d5,CWA-d0,CWA-d1,CWA-d2,CWA-d3,CWA-d4,CWA-d5"; do
    set -- $spec
    name=$1 n=$2
    shift 2
    echo "== $name $(date +%T)"
    $py $root/runs/diag/bench/score.py "$ckpt" $root/data/bench/$name/items.jsonl $root/build/bench/$name.$tag.jsonl --n $n $w "$@"
done
echo "== done $(date +%T)"
