#!/usr/bin/env bash
set -euo pipefail

# E279: Upgraded Per-Pass Closed-Loop RLVR (thought-quality penalties: dsl/rep+stutter+tautology/contra/ungrounded,
# rebalanced CLUTRR/StepGame/ProofWriter + verifiable stereotypical chat tasks chat_recall & chat_concise,
# clean mix16-english-anneal.json SFT anchor) off E278 (8k offset s2c/swa/model.pt, A2 7,292,608 base weights)
# on local RTX 4080 (--gpu-gb 10.5, frozen build/wt-e278-cot-fixes). NO SOUPING (D291).

SLM_ROOT="${SLM_ROOT:-/home/lucas/agents/slm/build/wt-e278-cot-fixes}"
REPO_ROOT="/home/lucas/agents/slm"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
BASE_CKPT="${BASE_CKPT:-$REPO_ROOT/runs/local/mix16-e278-cot-offset8k/s2c/swa/model.pt}"
OUT="${OUT:-$REPO_ROOT/runs/local/mix16-e279-rlvr-mp-e278}"
EVAL_HELPERS="${EVAL_HELPERS:-$REPO_ROOT/runs/colab/e274-pack}"

export SLM_ROOT
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$OUT/eval"
cd "$SLM_ROOT"

[ -f "$BASE_CKPT" ] || { echo "ERROR: Missing BASE_CKPT=$BASE_CKPT"; exit 1; }
[ -f "$SLM_ROOT/data/mix/mix16-english-anneal.json" ] || { echo "ERROR: Missing mix16-english-anneal.json"; exit 1; }

echo "=== GPU: $(nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader | head -n 1) ==="
T0=$(date +%s)
echo "=== START E279 mix16-e279-rlvr-mp-e278 (off $BASE_CKPT, 480 steps x 8x8 = 30,720 rollouts, Upgraded Per-Pass RLVR + Thought-Quality Audit + Chat Tasks, local RTX 4080 --gpu-gb 10.5) at $(date -Iseconds) ==="

"$PYTHON" -u rlvr_think.py \
  --resume "$BASE_CKPT" \
  --out "$OUT" \
  --pool grounded --hard-p 0.80 \
  --steps 480 --prompts 8 --K 8 --micro 16 \
  --max-gen 448 --max-think 384 \
  --temp 0.90 --temp-asst 1.25 --top-k 0 \
  --explore-think 2 --explore-depth 2 --depth-mode direct \
  --per-pass --pass-pg-weight 0.35 --pass-kl-weight 1.0 \
  --halt-weight 0.15 --halt-beta 0.02 \
  --beta-think 0.0006 --max-think-pen 0.20 --unclosed-pen 0.25 \
  --rep-pen 0.30 --dsl-pen 0.45 --contra-pen 0.45 --ungrounded-pen 0.30 \
  --latent-bonus 0.05 --mc-format-bonus 0.15 \
  --kl 0.04 --lr 2e-5 --warmup 16 --swa-from 240 --swa-every 15 \
  --freeze-base \
  --sft-every 2 --sft-weight 0.25 --sft-len 1024 --sft-tokens 4096 \
  --sft-p-story 0.35 --think-story 0.85 \
  --stories "$SLM_ROOT/data/mix/mix16-english-anneal.json" \
  --save-winners \
  --eval-every 60 --eval-n 96 --log-every 10 \
  --gpu-gb 10.5 --seed 2790 \
  > "$OUT/train_rlvr.log" 2>&1

T1=$(date +%s)
echo "=== E279 RLVR TRAIN DONE in $((T1 - T0))s at $(date -Iseconds) ==="

CKPT="$OUT/swa/model.pt"
[ -f "$CKPT" ] || CKPT="$OUT/model.pt"

echo "=== PHASE 2: FULL 11-SUITE + SATURATION SCORING ON $CKPT at $(date -Iseconds) ==="
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u - "$CKPT" <<'PY' | tee "$OUT/eval/valid_adult.txt"
import math, os, sys
from evaluate import text_loss
from slm.data import fixed_stories
from slm.model import load
from slm.stories import Corpus

ckpt = sys.argv[1]
m = load(ckpt, "cuda").eval()
root = os.environ.get("SLM_ROOT", ".")
held_s, chars = fixed_stories(Corpus(os.path.join(root, "data/mix/mix11-valid.txt")), 256, 512, m.c.chunk, m.tok)
nats, n = text_loss(m, held_s)
print(f"valid-adult [{ckpt}]: {nats / n:.4f} nats/tok, {nats / chars / math.log(2):.4f} bpc ({chars:,} chars)")
PY

PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/eval_adult_stories.py" "$CKPT" --dev cuda --json "$OUT/eval/adult_stories.json" | tee "$OUT/eval/adult_stories.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/think_probe.py" "$CKPT" --dev cuda --json "$OUT/eval/think_probe.json" | tee "$OUT/eval/think_probe.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/chat_probe.py" "$CKPT" --dev cuda --json "$OUT/eval/chat_probe.json" | tee "$OUT/eval/chat_probe.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/puzzle_eval.py" "$CKPT" --dev cuda --raw-dir "$SLM_ROOT/data/puzzles/raw" --json "$OUT/eval/puzzle_eval.json" | tee "$OUT/eval/puzzle_eval.txt"

if [ -f "$SLM_ROOT/data/bench/babi/items.jsonl" ] && [ -f "$EVAL_HELPERS/score_think_bench.py" ]; then
  PYTHONPATH="$SLM_ROOT:$EVAL_HELPERS" "$PYTHON" -u "$EVAL_HELPERS/score_think_bench.py" "$CKPT" --src "$SLM_ROOT" --dev cuda --batch 64 --max-think 512 --max-gen 640 --out "$OUT/eval/think_bench.json" | tee "$OUT/eval/think_bench.txt"
  PYTHONPATH="$SLM_ROOT:$EVAL_HELPERS" "$PYTHON" -u "$EVAL_HELPERS/score_think_bench.py" "$CKPT" --src "$SLM_ROOT" --dev cuda --batch 64 --max-think 0 --max-gen 128 --mask-think --out "$OUT/eval/think_masked.json" | tee "$OUT/eval/think_masked.txt"
fi

PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/oow_probe.py" "$CKPT" --n 32 --long --device cuda --json "$OUT/eval/oow_long.json" | tee "$OUT/eval/oow_long.txt" || true
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/tier4_probe.py" 64 "$CKPT" --split held --dev cuda --json "$OUT/eval/tier4_held.json" | tee "$OUT/eval/tier4_held.txt" || true
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/sheet_probe.py" "$CKPT" --dev cuda | tee "$OUT/eval/sheet_probe.txt" || true
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/saturation_probe.py" "$CKPT" --dev cuda --json "$OUT/eval/saturation.json" | tee "$OUT/eval/saturation.txt" || true

T2=$(date +%s)
echo "=== E279 ALL DONE in $((T2 - T0))s (train=$((T1 - T0))s, eval=$((T2 - T1))s) at $(date -Iseconds) ==="
date -Iseconds > "$OUT/DONE.marker"
