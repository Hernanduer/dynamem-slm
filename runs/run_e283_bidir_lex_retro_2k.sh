#!/usr/bin/env bash
set -euo pipefail

# E283: 2,000-step short local RTX 4080 test (R003) off E280 s2c SWA (7,359,300 base weights, +66,692 = +0.91%)
# fixing the exact three mechanisms diagnosed by E282 ablations (N542):
#   1. --lex-sets --lex-set-gate --lex-right 64:
#      - Dedicated <load> sheet write gates (g_set_self/g_set_sh1/g_set_right, init bias 0.0 -> 0.50) so saved
#        sheets are NEVER suppressed by the in-conv OOW filler-rejection gate (which was 99.4% shut on wiki in E282!).
#      - Strictly-right within-chunk consolidation attention (2x32 heads, 100% causal at chunk-end 0..c-2 lag &
#        write_set) so cue words bind answer tokens appearing to their right (77-87% of wiki cues!).
#   2. --retro-no-sink --wake-retro -1.2:
#      - Mask protocol/PAD sink tokens (<bos>/<user>/<asst>/<eot>/<pad>) out of retro_bind keys & writes (+0 weights),
#        eliminating the 52-96% <bos> attention sink observed on E282 oow_8192 passage_fact color.
#   3. --sheet-first-weight 2.0 (balanced pos + miss):
#      - Symmetrically weights tok[0] on BOTH positive lookup/lookup_again AND lookup/miss ("it does not say")
#        eliminating E282's -33.3pt wiki unans / -12.5pt cross_unans regression.
#   4. Gentler LR (7e-4 / 1.05e-3 -> floor 0.05) to preserve E280 valid-adult & AVG6.
# Exact E280 data mix (zero boosting per R015), --gpu-gb 10.5, frozen build/wt-e283-bidir-lex-retro.

SLM_ROOT="${SLM_ROOT:-/home/lucas/agents/slm/build/wt-e283-bidir-lex-retro}"
REPO_ROOT="/home/lucas/agents/slm"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
BASE_CKPT="${BASE_CKPT:-$REPO_ROOT/runs/local/mix16b-e280-cot-offset8k/s2c/swa/model.pt}"
OUT="${OUT:-$REPO_ROOT/runs/local/mix16b-e283-bidir-lex-retro-2k}"
EVAL_HELPERS="${EVAL_HELPERS:-$REPO_ROOT/runs/colab/e274-pack}"
BATCH_TOKENS="${BATCH_TOKENS:-16384}"
GRAD_ACCUM="${GRAD_ACCUM:-3}"

export SLM_ROOT
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export TORCHINDUCTOR_CACHE_DIR="$REPO_ROOT/build/inductor-cache-4080-a2"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE_ALLOW_CUSTOM_AUTOGRAD=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export OMP_NUM_THREADS=4
mkdir -p "$OUT/eval/step1000"
cd "$SLM_ROOT"

[ -f "$BASE_CKPT" ] || { echo "ERROR: Missing BASE_CKPT=$BASE_CKPT"; exit 1; }
[ -f "$SLM_ROOT/data/mix/mix16b-english-anneal.json" ] || { echo "ERROR: Missing mix16b-english-anneal.json"; exit 1; }

COMMON_ARGS=(
  --out "$OUT/s2c"
  --stories "$SLM_ROOT/data/mix/mix16b-english-anneal.json"
  --stories-eval "$SLM_ROOT/data/mix/mix11-valid.txt"
  --held ""
  --batch-tokens "$BATCH_TOKENS" --grad-accum "$GRAD_ACCUM" --swap 43
  --gpu-gb 10.5 --workers 1 --compile-workers 1
  --d 256 --n-head 8 --head 32 --kv-heads 4 --n-loop 3
  --coda-n-head 8 --coda-kv-heads 4
  --simple-hc --loopback --pass-attn 32 --pass-attn-heads 4
  --mlp 1536 --loop-mlp 2016 --coda-mlp 1536
  --chunk 512 --point 64 --point-rope 0
  --point-pos --point-pos-cap 1.5 --point-pos-drop 0.2
  --point-span --point-span-mono --point-mid --point-ctx --aim-mlp 64
  --point-vis --point-vis-cap 1.0
  --anchor --lanes 8 --lane-k 4
  --halt-best --halt-delta --step-gate 32 --step-gate-dx
  --attn-gate --v-res --loop-mid-kv --pre-canon
  --explore-mode p2 --ponder-calm 0.005 --explore-ent 0.2 --explore-rand 0.03
  --pass0-full stories --calm-later 1 --calm-focus --rand-is 8 --gate-drop 0.5
  --step-drop 0.05 --whole-drop 0.08
  --dv 128 --lex-ent-stage2 --lex-sets --lex-set-gate --lex-right 64
  --mem-decay 0.0 --lex-decay 0.0
  --retro-bind 128 --retro-heads 1 --retro-no-sink --wake-retro -1.2 --mem-read-heads 2 --multi-sweep
  --p-sheet 0.12 --p-oov-task 0.10 --mix-chat 0.25 --no-story-says
  --think-story 0.85
  --oow-weight 4 --oow-ctx-norm --sheet-first-weight 2.0
  --task-zloss-s1 5e-5 --task-zloss 2e-4 --point-ls 0.05 --aim-drop 0.1
  --reach 36 --flex --set-decay 0.08
  --p-story 0.50
  --expand 8192 --lex-ent 4096 --lens 2048 4096 8192 --story-max 4096
  --lr 7.0e-4 --lr-adam 1.05e-3 --wd-muon 0.06 --warmup 100
  --steps 2000 --second-at 0 --fall 600 --floor 0.05
  --swa-from 1400 --swa-every 50 --eval-every 1000 --seed 2831
)

echo "=== GPU: $(nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader | head -n 1) ==="
T0=$(date +%s)
echo "=== START E283 mix16b-e283-bidir-lex-retro-2k (steps 1..1000 off E280 SWA, +66,692 base = 7,359,300) at $(date -Iseconds) ==="

"$PYTHON" -u train.py \
  --resume "$BASE_CKPT" \
  --no-carry-optim \
  --stop-at 1000 \
  "${COMMON_ARGS[@]}" \
  > "$OUT/train_s2c.log" 2>&1

cp "$OUT/s2c/model.pt" "$OUT/s2c/step1000.pt"
T_MID=$(date +%s)
echo "=== E283 STEP 1000 SNAPSHOT SAVED in $((T_MID - T0))s -> $OUT/s2c/step1000.pt at $(date -Iseconds) ==="

"$PYTHON" -u train.py \
  --resume "$OUT/s2c/model.pt" \
  --start-step 1000 \
  "${COMMON_ARGS[@]}" \
  >> "$OUT/train_s2c.log" 2>&1

T1=$(date +%s)
echo "=== E283 2K TRAIN DONE in $((T1 - T0))s at $(date -Iseconds) ==="

score_valid_adult() {
  local ckpt="$1"
  local out_txt="$2"
  PYTHONPATH="$SLM_ROOT" "$PYTHON" -u - "$ckpt" <<'PY' | tee "$out_txt"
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
}

echo "=== PHASE 2A: INTERMEDIATE STEP-1000 PROBES (R003) at $(date -Iseconds) ==="
score_valid_adult "$OUT/s2c/step1000.pt" "$OUT/eval/step1000/valid_adult.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/sheet_probe.py" "$OUT/s2c/step1000.pt" --dev cuda --json "$OUT/eval/step1000/sheet_probe.json" | tee "$OUT/eval/step1000/sheet_probe.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/word_order_probe.py" "$OUT/s2c/step1000.pt" --dev cuda --json "$OUT/eval/step1000/word_order_probe.json" | tee "$OUT/eval/step1000/word_order_probe.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/oow_probe.py" "$OUT/s2c/step1000.pt" --n 32 --long --closed-loop --device cuda --json "$OUT/eval/step1000/oow_long.json" | tee "$OUT/eval/step1000/oow_long.txt"

CKPT="$OUT/s2c/swa/model.pt"
[ -f "$CKPT" ] || CKPT="$OUT/s2c/model.pt"

echo "=== PHASE 2B: FINAL SWA TARGETED MEMORY + REGRESSION SCORING ON $CKPT at $(date -Iseconds) ==="
score_valid_adult "$CKPT" "$OUT/eval/valid_adult.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/sheet_probe.py" "$CKPT" --dev cuda --json "$OUT/eval/sheet_probe.json" | tee "$OUT/eval/sheet_probe.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/word_order_probe.py" "$CKPT" --dev cuda --json "$OUT/eval/word_order_probe.json" | tee "$OUT/eval/word_order_probe.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/oow_probe.py" "$CKPT" --n 32 --long --closed-loop --device cuda --json "$OUT/eval/oow_long.json" | tee "$OUT/eval/oow_long.txt"
PYTHONPATH="$SLM_ROOT" "$PYTHON" -u "$SLM_ROOT/runs/diag/eval_adult_stories.py" "$CKPT" --dev cuda --json "$OUT/eval/adult_stories.json" | tee "$OUT/eval/adult_stories.txt"

if [ -f "$SLM_ROOT/data/bench/babi/items.jsonl" ] && [ -f "$EVAL_HELPERS/score_think_bench.py" ]; then
  PYTHONPATH="$SLM_ROOT:$EVAL_HELPERS" "$PYTHON" -u "$EVAL_HELPERS/score_think_bench.py" "$CKPT" --src "$SLM_ROOT" --dev cuda --batch 64 --max-think 512 --max-gen 640 --out "$OUT/eval/think_bench.json" | tee "$OUT/eval/think_bench.txt"
fi

T2=$(date +%s)
echo "=== E283 ALL DONE in $((T2 - T0))s (train=$((T1 - T0))s, eval=$((T2 - T1))s) at $(date -Iseconds) ==="
date -Iseconds > "$OUT/DONE.marker"
