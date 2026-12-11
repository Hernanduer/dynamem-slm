#!/usr/bin/env bash
set -euo pipefail

# E280: Iteration-2 8k s2c offset off E276 s12a (step 42,000, A2 7,292,608 base weights, 16,385 vocab)
# on local RTX 4080 (--gpu-gb 10.5, frozen build/wt-e278-cot-fixes) fixing EVERY forensic finding from E278/E279:
#   - ProofWriter: restored balanced p_th (0.10/0.28/0.48) + lower distractor drift (0.18), keeping explicit match/contradict & grammatical verb CoT
#   - StepGame: zero cardinal leakage + ~50% compact CoT + coord-restoring backtrack (52.7% ATH / k10 50%)
#   - CLUTRR: restored balanced p_th_k (0.10/0.32/0.44/0.54) + 88% gendered / 12% gender-neutral names + natural narrative phrasing (fixes t4_held & think_masked!)
#   - Chat/think: 3-hop 'and' equality chain joiner + 0.82 <think> rate, strictly D105-clean _CONCISE_EXPLAIN
#   - Clean mix16b-english-anneal.json: 2.5% semicolon/cycle/contra-audited STaR (E279+E277+mix15, 3,722 winners) + 2.0% natural chat_think
#   - Matched word-swap density (--swap 43 x 3 accum = 129 rows/step vs E276 128).
# NO SOUPING (D291).

SLM_ROOT="${SLM_ROOT:-/home/lucas/agents/slm/build/wt-e278-cot-fixes}"
REPO_ROOT="/home/lucas/agents/slm"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
BASE_CKPT="${BASE_CKPT:-$REPO_ROOT/runs/colab/mix15-e276-a2-pre50k/s12a/model.pt}"
OUT="${OUT:-$REPO_ROOT/runs/local/mix16b-e280-cot-offset8k}"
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
mkdir -p "$OUT/eval"
cd "$SLM_ROOT"

[ -f "$BASE_CKPT" ] || { echo "ERROR: Missing BASE_CKPT=$BASE_CKPT"; exit 1; }
[ -f "$SLM_ROOT/data/mix/mix16b-english-anneal.json" ] || { echo "ERROR: Missing mix16b-english-anneal.json"; exit 1; }

echo "=== GPU: $(nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader | head -n 1) ==="
T0=$(date +%s)
echo "=== START E280 mix16b-e280-cot-offset8k (8k s2c off E276 s12a 42k, A2 7,292,608 base, mix16b-english-anneal, batch=${BATCH_TOKENS}x${GRAD_ACCUM}=49152, swap=43, --gpu-gb 10.5) at $(date -Iseconds) ==="

"$PYTHON" -u train.py \
  --resume "$BASE_CKPT" \
  --out "$OUT/s2c" \
  --stories "$SLM_ROOT/data/mix/mix16b-english-anneal.json" \
  --stories-eval "$SLM_ROOT/data/mix/mix11-valid.txt" \
  --held "" \
  --batch-tokens "$BATCH_TOKENS" --grad-accum "$GRAD_ACCUM" --swap 43 \
  --gpu-gb 10.5 --workers 1 --compile-workers 1 \
  --d 256 --n-head 8 --head 32 --kv-heads 4 --n-loop 3 \
  --coda-n-head 8 --coda-kv-heads 4 \
  --simple-hc --loopback --pass-attn 32 --pass-attn-heads 4 \
  --mlp 1536 --loop-mlp 2016 --coda-mlp 1536 \
  --chunk 512 --point 64 --point-rope 0 \
  --point-pos --point-pos-cap 1.5 --point-pos-drop 0.2 \
  --point-span --point-span-mono --point-mid --point-ctx --aim-mlp 64 \
  --point-vis --point-vis-cap 1.0 \
  --anchor --lanes 8 --lane-k 4 \
  --halt-best --halt-delta --step-gate 32 --step-gate-dx \
  --attn-gate --v-res --loop-mid-kv --pre-canon \
  --explore-mode p2 --ponder-calm 0.005 --explore-ent 0.2 --explore-rand 0.03 \
  --pass0-full stories --calm-later 1 --calm-focus --rand-is 8 --gate-drop 0.5 \
  --step-drop 0.05 --whole-drop 0.08 \
  --dv 128 --lex-ent-stage2 \
  --mem-decay 0.0 --lex-decay 0.0 \
  --retro-bind 128 --retro-heads 1 --mem-read-heads 2 --multi-sweep \
  --p-sheet 0.12 --p-oov-task 0.10 --mix-chat 0.25 --no-story-says \
  --think-story 0.85 \
  --oow-weight 4 --oow-ctx-norm \
  --task-zloss-s1 5e-5 --task-zloss 2e-4 --point-ls 0.05 --aim-drop 0.1 \
  --reach 36 --flex --set-decay 0.08 \
  --p-story 0.50 \
  --expand 8192 --lex-ent 4096 --lens 2048 4096 8192 --story-max 4096 \
  --lr 1.4e-3 --lr-adam 2.1e-3 --wd-muon 0.06 --warmup 0 \
  --steps 8000 --second-at 0 --fall 6500 --floor 0.05 \
  --swa-from 5000 --swa-every 100 --eval-every 2000 --seed 2801 \
  > "$OUT/train_s2c.log" 2>&1

T1=$(date +%s)
echo "=== E280 8K OFFSET TRAIN DONE in $((T1 - T0))s at $(date -Iseconds) ==="

CKPT="$OUT/s2c/swa/model.pt"
[ -f "$CKPT" ] || CKPT="$OUT/s2c/model.pt"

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
echo "=== E280 ALL DONE in $((T2 - T0))s (train=$((T1 - T0))s, eval=$((T2 - T1))s) at $(date -Iseconds) ==="
date -Iseconds > "$OUT/DONE.marker"
