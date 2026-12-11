#!/usr/bin/env bash
set -euo pipefail

# E276: Fresh 50k plain-English pretrain of A2 (7,292,608 base weights, +5.23% vs E274 6,929,842;
# 1,310,800 non-base vocab) + wt-a2-speed optimizations (O1a/O1b/O2/O3/O4 + D1/D2/D3) on Colab G4.
# Matches E274's exact 50,000 steps x 49,152 tok/step = 2.46B tokens on mix15-english-train + anneal.

SLM_ROOT="${SLM_ROOT:-/content/slm}"
OUT="${OUT:-/content/runs/mix15-e276-a2-pre50k}"
DRIVE_OUT="${DRIVE_OUT:-/content/drive/MyDrive/Colab Notebooks/data/e2e_out/slm/mix15-e276-a2-pre50k}"
EVAL_HELPERS="${EVAL_HELPERS:-$SLM_ROOT/colab_e274}"
WORDS="$SLM_ROOT/runs/diag/words/16384-mix10b.txt"

export SLM_ROOT
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/content/inductor-cache-e276-a2}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE_ALLOW_CUSTOM_AUTOGRAD=1
export OMP_NUM_THREADS=4
# Blackwell + cu130: expandable_segments:True triggers CUBLAS_STATUS_INTERNAL_ERROR on shared-pool CUDAGraph capture (4th bucket); G4 has 98 GB VRAM
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"

mkdir -p "$OUT/eval" "$DRIVE_OUT/eval"
cd "$SLM_ROOT"

# 1. Strict GPU check: require G4 / RTX PRO 6000 / Blackwell unless ALLOW_ANY_GPU=1
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
echo "=== GPU: $GPU_NAME ==="
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
if [ "${ALLOW_ANY_GPU:-0}" != "1" ]; then
  if ! echo "$GPU_NAME" | grep -qiE "PRO 6000|Blackwell|RTX 6000|G4"; then
    echo "ERROR: Expected Colab G4 (RTX PRO 6000 Blackwell), got: $GPU_NAME. Aborting."
    exit 2
  fi
fi

# 2. Verify all 54 mix15 corpus files exist before starting
python3 - <<'PY'
import json, os, sys
for mf in ("data/mix/mix15-english-train.json", "data/mix/mix15-english-anneal.json"):
    m = json.load(open(mf))
    missing = []
    for p in m["parts"]:
        fp = os.path.normpath(os.path.join(os.path.dirname(mf), p["file"]))
        if not os.path.exists(fp):
            missing.append(fp)
    if missing:
        print(f"MISSING {len(missing)} files for {mf}:", missing[:10])
        sys.exit(1)
print("OK: all 54 mix15 train+anneal corpus files verified present.")
PY

# 3. Build local_wiki.sqlite from unpacked Wikipedia + SimpleWiktionary if not present
if [ ! -f "$SLM_ROOT/data/wiki/local_wiki.sqlite" ]; then
  echo "=== Building data/wiki/local_wiki.sqlite from unpacked mix10b-src + simplewiktionary ==="
  mkdir -p "$SLM_ROOT/data/wiki"
  PYTHONPATH="$SLM_ROOT" python3 -u -m slm.wiki
fi

# 4. Background Drive sync every 120s (R006: Colab resets wipe /content)
sync_to_drive() {
  local min_age=5
  if [ "${1:-}" = "--force" ]; then min_age=0; fi
  (
    flock -w 60 9 || exit 0
    mkdir -p "$DRIVE_OUT/s12a" "$DRIVE_OUT/s2c/swa" "$DRIVE_OUT/eval"
    local now_s
    now_s=$(date +%s)
    for sub in s12a s2c; do
      # In background mode, wait until optim.pt (written last by train.py) is quiet >= min_age so triplet stays consistent
      if [ "$min_age" -gt 0 ] && [ -f "$OUT/$sub/optim.pt" ]; then
        local opt_age=$((now_s - $(stat -c %Y "$OUT/$sub/optim.pt")))
        if [ "$opt_age" -lt "$min_age" ]; then continue; fi
      fi
      for f in model.pt vocab.pt optim.pt; do
        if [ -f "$OUT/$sub/$f" ]; then
          local age=$((now_s - $(stat -c %Y "$OUT/$sub/$f")))
          if [ "$age" -ge "$min_age" ] && { [ ! -f "$DRIVE_OUT/$sub/$f" ] || [ "$OUT/$sub/$f" -nt "$DRIVE_OUT/$sub/$f" ]; }; then
            cp -f "$OUT/$sub/$f" "$DRIVE_OUT/$sub/$f.tmp.$$" && mv -f "$DRIVE_OUT/$sub/$f.tmp.$$" "$DRIVE_OUT/$sub/$f"
          fi
        fi
      done
      if [ -f "$OUT/$sub/DONE.marker" ]; then cp -f "$OUT/$sub/DONE.marker" "$DRIVE_OUT/$sub/DONE.marker"; fi
    done
    for f in model.pt vocab.pt; do
      if [ -f "$OUT/s2c/swa/$f" ]; then
        local age=$((now_s - $(stat -c %Y "$OUT/s2c/swa/$f")))
        if [ "$age" -ge "$min_age" ] && { [ ! -f "$DRIVE_OUT/s2c/swa/$f" ] || [ "$OUT/s2c/swa/$f" -nt "$DRIVE_OUT/s2c/swa/$f" ]; }; then
          cp -f "$OUT/s2c/swa/$f" "$DRIVE_OUT/s2c/swa/$f.tmp.$$" && mv -f "$DRIVE_OUT/s2c/swa/$f.tmp.$$" "$DRIVE_OUT/s2c/swa/$f"
        fi
      fi
    done
    cp -f "$OUT"/*.log "$DRIVE_OUT/" 2>/dev/null || true
    cp -f "$OUT/eval/"* "$DRIVE_OUT/eval/" 2>/dev/null || true
    if [ -f "$OUT/DONE.marker" ]; then cp -f "$OUT/DONE.marker" "$DRIVE_OUT/DONE.marker"; fi
  ) 9>"$OUT/.sync.lock"
}

(
  while true; do
    sleep 120
    sync_to_drive || true
  done
) &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; sync_to_drive --force || true' EXIT

COMMON=(
  --colab
  --stories-eval "$SLM_ROOT/data/mix/mix11-valid.txt"
  --held ""
  --batch-tokens 49152 --grad-accum 1
  --gpu-gb 48 --workers 8 --compile-workers 8
  --d 256 --n-head 8 --head 32 --kv-heads 4
  --coda-n-head 8 --coda-kv-heads 4
  --dw 128 --id-dim 48
  --n-loop 3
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
  --dv 128 --lex-ent-stage2
  --mem-decay 0.0 --lex-decay 0.0
  --retro-bind 128 --retro-heads 1 --mem-read-heads 2 --multi-sweep
  --p-sheet 0.12 --p-oov-task 0.10 --mix-chat 0.25 --no-story-says
  --think-story 0.85
  --oow-weight 4 --oow-ctx-norm
  --task-zloss-s1 5e-5 --task-zloss 2e-4 --point-ls 0.05 --aim-drop 0.1
  --reach 36 --flex --set-decay 0.08
)

T0=$(date +%s)
echo "=== START E276 mix15-e276-a2-pre50k (A2 7,292,608 base +5.23%, 1,310,800 non-base vocab, wt-a2-speed, pure plain-English 50k pretrain, G4 --colab 49,152 tok/step) at $(date -Iseconds) ==="

# Restore any prior Drive checkpoints on reset (including s2c/swa/)
for sub in s12a s2c; do
  if [ ! -f "$OUT/$sub/model.pt" ] && [ -f "$DRIVE_OUT/$sub/model.pt" ]; then
    echo "=== Restoring $sub checkpoint from Drive ==="
    mkdir -p "$OUT/$sub"
    cp -f "$DRIVE_OUT/$sub/"*.pt "$DRIVE_OUT/$sub/DONE.marker" "$OUT/$sub/" 2>/dev/null || true
  fi
done
if [ ! -f "$OUT/s2c/swa/model.pt" ] && [ -f "$DRIVE_OUT/s2c/swa/model.pt" ]; then
  echo "=== Restoring s2c/swa checkpoint from Drive ==="
  mkdir -p "$OUT/s2c/swa"
  cp -f "$DRIVE_OUT/s2c/swa/"*.pt "$OUT/s2c/swa/" 2>/dev/null || true
fi

# PHASE 1: s12a (42k steps = 2.06B tok)
if [ ! -f "$OUT/s12a/DONE.marker" ]; then
  RESUME_S12A=()
  if [ -f "$OUT/s12a/optim.pt" ] && [ -f "$OUT/s12a/model.pt" ]; then
    S12_STEP=$(python3 -c "import torch; print(int(torch.load('$OUT/s12a/optim.pt', map_location='cpu', weights_only=False)['step']))")
    if [ "$S12_STEP" -lt 42000 ]; then
      echo "=== Resuming s12a from step $S12_STEP ==="
      RESUME_S12A=(--resume "$OUT/s12a/model.pt" --start-step "$S12_STEP")
    else
      date -Iseconds > "$OUT/s12a/DONE.marker"
    fi
  fi
  if [ ! -f "$OUT/s12a/DONE.marker" ]; then
    echo "=== PHASE 1: s12a (42k steps = 2.06B tok, mix15-english-train, K=4096, lex=2048, seed=2760) at $(date -Iseconds) ==="
    python3 -u train.py \
      --out "$OUT/s12a" \
      --words "$WORDS" --add-symbols \
      "${RESUME_S12A[@]}" \
      --stories "$SLM_ROOT/data/mix/mix15-english-train.json" \
      "${COMMON[@]}" \
      --p-story 0.48 \
      --expand 4096 --lex-ent 2048 --lens 1024 2048 4096 4096 --story-max 2048 \
      --lr 1.5e-3 --lr-adam 2.1e-3 --wd-muon 0.08 --warmup 400 \
      --steps 42000 --second-at 10000 --fall 0 --eval-every 2000 --seed 2760 \
      >> "$OUT/train_s12a.log" 2>&1
    date -Iseconds > "$OUT/s12a/DONE.marker"
    sync_to_drive --force
  fi
fi
T1=$(date +%s)
echo "=== PHASE 1 DONE in $((T1 - T0))s at $(date -Iseconds) ==="

# PHASE 2: s2c (8k steps = 0.39B tok, --carry-optim)
if [ ! -f "$OUT/s2c/DONE.marker" ]; then
  RESUME_S2C=(--resume "$OUT/s12a/model.pt" --carry-optim)
  if [ -f "$OUT/s2c/optim.pt" ] && [ -f "$OUT/s2c/model.pt" ]; then
    S2_STEP=$(python3 -c "import torch; print(int(torch.load('$OUT/s2c/optim.pt', map_location='cpu', weights_only=False)['step']))")
    if [ "$S2_STEP" -lt 8000 ]; then
      echo "=== Resuming s2c from step $S2_STEP ==="
      RESUME_S2C=(--resume "$OUT/s2c/model.pt" --start-step "$S2_STEP")
    else
      date -Iseconds > "$OUT/s2c/DONE.marker"
    fi
  fi
  if [ ! -f "$OUT/s2c/DONE.marker" ]; then
    echo "=== PHASE 2: s2c (8k steps = 0.39B tok, mix15-english-anneal, K=8192, lex=4096, SWA 5k..8k, seed=2761) at $(date -Iseconds) ==="
    python3 -u train.py \
      "${RESUME_S2C[@]}" \
      --out "$OUT/s2c" \
      --stories "$SLM_ROOT/data/mix/mix15-english-anneal.json" \
      "${COMMON[@]}" \
      --p-story 0.50 \
      --expand 8192 --lex-ent 4096 --lens 2048 4096 8192 --story-max 4096 \
      --lr 1.4e-3 --lr-adam 2.1e-3 --wd-muon 0.06 --warmup 0 \
      --steps 8000 --second-at 0 --fall 6500 --floor 0.05 \
      --swa-from 5000 --swa-every 100 --eval-every 2000 --seed 2761 \
      >> "$OUT/train_s2c.log" 2>&1
    date -Iseconds > "$OUT/s2c/DONE.marker"
    sync_to_drive --force
  fi
fi
T2=$(date +%s)
echo "=== PHASE 2 DONE in $((T2 - T1))s at $(date -Iseconds) ==="

CKPT="$OUT/s2c/swa/model.pt"
if [ -f "$CKPT" ]; then
  # Preserve SWA-averaged vocab.pt written by save_swa(); only fall back to s2c/vocab.pt if absent
  if [ ! -f "$OUT/s2c/swa/vocab.pt" ] && [ -f "$OUT/s2c/vocab.pt" ]; then
    cp -f "$OUT/s2c/vocab.pt" "$OUT/s2c/swa/vocab.pt"
  fi
else
  CKPT="$OUT/s2c/model.pt"
fi

echo "=== PHASE 3: FULL 11-SUITE SCORING + SATURATION PROBE ON $CKPT (D290 max_think=512, max_gen=640) at $(date -Iseconds) ==="
PYTHONPATH="$SLM_ROOT" python3 -u - "$CKPT" <<'PY' | tee "$OUT/eval/valid_adult.txt"
import math, os, sys
from evaluate import text_loss
from slm.data import fixed_stories
from slm.model import load
from slm.stories import Corpus

ckpt = sys.argv[1]
m = load(ckpt, "cuda").eval()
root = os.environ.get("SLM_ROOT", "/content/slm")
held_s, chars = fixed_stories(Corpus(os.path.join(root, "data/mix/mix11-valid.txt")), 256, 512, m.c.chunk, m.tok)
nats, n = text_loss(m, held_s)
print(f"valid-adult [{ckpt}]: {nats / n:.4f} nats/tok, {nats / chars / math.log(2):.4f} bpc ({chars:,} chars)")
PY

PYTHONPATH="$SLM_ROOT" python3 -u "$SLM_ROOT/runs/diag/eval_adult_stories.py" "$CKPT" --dev cuda --json "$OUT/eval/adult_stories.json" | tee "$OUT/eval/adult_stories.txt"
PYTHONPATH="$SLM_ROOT" python3 -u "$SLM_ROOT/runs/diag/think_probe.py" "$CKPT" --dev cuda --json "$OUT/eval/think_probe.json" | tee "$OUT/eval/think_probe.txt"
PYTHONPATH="$SLM_ROOT" python3 -u "$SLM_ROOT/runs/diag/chat_probe.py" "$CKPT" --dev cuda --json "$OUT/eval/chat_probe.json" | tee "$OUT/eval/chat_probe.txt"
PYTHONPATH="$SLM_ROOT" python3 -u "$SLM_ROOT/runs/diag/puzzle_eval.py" "$CKPT" --dev cuda --raw-dir "$SLM_ROOT/data/puzzles/raw" --json "$OUT/eval/puzzle_eval.json" | tee "$OUT/eval/puzzle_eval.txt"

if [ -f "$SLM_ROOT/data/bench/babi/items.jsonl" ] && [ -f "$EVAL_HELPERS/score_think_bench.py" ]; then
  PYTHONPATH="$SLM_ROOT:$EVAL_HELPERS" python3 -u "$EVAL_HELPERS/score_think_bench.py" "$CKPT" --src "$SLM_ROOT" --dev cuda --batch 128 --max-think 512 --max-gen 640 --out "$OUT/eval/think_bench.json" | tee "$OUT/eval/think_bench.txt"
  PYTHONPATH="$SLM_ROOT:$EVAL_HELPERS" python3 -u "$EVAL_HELPERS/score_think_bench.py" "$CKPT" --src "$SLM_ROOT" --dev cuda --batch 128 --max-think 0 --max-gen 128 --mask-think --out "$OUT/eval/think_masked.json" | tee "$OUT/eval/think_masked.txt"

  PYTHONPATH="$SLM_ROOT:$EVAL_HELPERS" python3 -u - "$CKPT" <<'PY' | tee "$OUT/eval/boxes_4way.txt"
import re, sys
import score_think_bench as STB
import pw_sg_forensic as pf
from slm.model import load

ckpt = sys.argv[1]
model = load(ckpt, "cuda").eval()
can = pf.load_stratified("boxes", 90, "loopbench")
h1 = pf.load_stratified("boxes", 300, "held-v1", {x["prompt"] for x in can})[:120]

print(f"=== E276 A2 4-WAY CONTAINER GENERALIZATION PROBE (n=120, max_think=512): {ckpt} ===", flush=True)
for label, sub in [
    ("Box (unseen container, in THINGS+pools)", None),
    ("Locker (unseen container, NOT in THINGS/pools)", "locker"),
    ("Bin (seen container, in pools)", "bin"),
    ("Crate (seen container, NOT in THINGS/pools)", "crate"),
]:
    cur = h1 if sub is None else [
        dict(it, prompt=re.sub(r"\bBox\b", sub.title(), re.sub(r"\bbox\b", sub, it["prompt"])))
        for it in h1
    ]
    preds = STB.run_closed_loop(model, [x["prompt"] for x in cur], batch=128, max_gen=640, max_think=512)
    n = len(cur)
    ok_l = ok_s = n_th = ok_th = n_no = ok_no = hijack = 0
    for it, pr in zip(cur, preds):
        s_ok, l_ok = STB.grade_item(it, pr)
        ok_s += int(s_ok); ok_l += int(l_ok)
        used = bool(pr["think"])
        if used:
            n_th += 1; ok_th += int(l_ok)
            th_s = " | ".join(pr["think"]).lower()
            w = (sub or "box").lower()
            if f"{w}:" in th_s or f"in {w}?" in th_s or "->out" in th_s:
                hijack += 1
        else:
            n_no += 1; ok_no += int(l_ok)
    print(f"  [{label}] len={100*ok_l/n:.1f}% str={100*ok_s/n:.1f}% | th={100*n_th/n:.1f}% | w/th={100*ok_th/max(1,n_th):.1f}% ({ok_th}/{n_th}) | no/th={100*ok_no/max(1,n_no):.1f}% ({ok_no}/{n_no}) | hijack={hijack}", flush=True)
PY
else
  echo "SKIP: data/bench/{babi..stepgame} not unpacked on Colab; run score_think_bench locally after pulling ckpt." | tee "$OUT/eval/think_bench.txt"
fi

PYTHONPATH="$SLM_ROOT" python3 -u "$SLM_ROOT/runs/diag/oow_probe.py" "$CKPT" --n 32 --long --device cuda --json "$OUT/eval/oow_long.json" | tee "$OUT/eval/oow_long.txt" || true
PYTHONPATH="$SLM_ROOT" python3 -u "$SLM_ROOT/runs/diag/tier4_probe.py" 64 "$CKPT" --split held --dev cuda --json "$OUT/eval/tier4_held.json" | tee "$OUT/eval/tier4_held.txt" || true
PYTHONPATH="$SLM_ROOT" python3 -u "$SLM_ROOT/runs/diag/sheet_probe.py" "$CKPT" --dev cuda | tee "$OUT/eval/sheet_probe.txt" || true
if [ -f "$SLM_ROOT/runs/diag/saturation_probe.py" ]; then
  PYTHONPATH="$SLM_ROOT" python3 -u "$SLM_ROOT/runs/diag/saturation_probe.py" "$CKPT" --logs "$OUT/train_s12a.log" "$OUT/train_s2c.log" --dev cuda --json "$OUT/eval/saturation.json" | tee "$OUT/eval/saturation.txt" || true
fi

T3=$(date +%s)
echo "=== E276 A2 ALL DONE in $((T3 - T0))s (s12a=$((T1 - T0))s, s2c=$((T2 - T1))s, eval=$((T3 - T2))s) at $(date -Iseconds) ==="
date -Iseconds > "$OUT/DONE.marker"
sync_to_drive --force
echo "=== SYNCED TO DRIVE: $DRIVE_OUT ==="
