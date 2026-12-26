#!/usr/bin/env bash
set -euo pipefail

# Cloud GPU workflow helper (run on RTX 4090 / A100 server).
# Usage:
#   bash scripts/run_cloud_gpu.sh --pilot
#   bash scripts/run_cloud_gpu.sh --full
# Optional env overrides:
#   MODEL=Qwen/Qwen2.5-3B-Instruct
#   BATCH_SIZE=8
#   HF_ENDPOINT=https://hf-mirror.com

MODE="${1:-}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
BATCH_SIZE="${BATCH_SIZE:-8}"
DATA_DIR="data"

mkdir -p "$DATA_DIR"

if [[ "$MODE" == "--pilot" ]]; then
  echo "[Pilot] Sampling 50 questions each from GSM8K and MATH-500 using $MODEL"
  python3 scripts/01_generate_trajectories.py \
    --model "$MODEL" \
    --dataset both \
    --pilot \
    --n-samples 16 \
    --out-dir "$DATA_DIR" \
    --resume

  python3 scripts/02_check_pilot.py \
    --gsm8k "$DATA_DIR/gsm8k_pilot_trajs.jsonl" \
    --math500 "$DATA_DIR/math500_pilot_trajs.jsonl"

  echo "[Pilot] Done. Review GO/WARN checks before running --full."
elif [[ "$MODE" == "--full" ]]; then
  echo "[Full] Step 1/3: Generating full GSM8K (1000) and MATH-500 (500) trajectories"
  python3 scripts/01_generate_trajectories.py \
    --model "$MODEL" \
    --dataset both \
    --gsm8k-n 1000 \
    --math500-n 500 \
    --n-samples 16 \
    --out-dir "$DATA_DIR" \
    --resume

  echo "[Full] Step 2/3: Exporting MATH-500 grading spot-check audit"
  python3 scripts/03_spotcheck_grading.py \
    --input "$DATA_DIR/math500_trajs.jsonl" \
    --out "$DATA_DIR/grading_spotcheck.md"

  echo "[Full] Step 3/3: Extracting compact float16 hidden states"
  python3 scripts/04_extract_hidden_states.py \
    --model "$MODEL" \
    --input-jsonl "$DATA_DIR/gsm8k_trajs.jsonl" \
    --out-npz "$DATA_DIR/gsm8k_hidden.npz" \
    --batch-size "$BATCH_SIZE"

  python3 scripts/04_extract_hidden_states.py \
    --model "$MODEL" \
    --input-jsonl "$DATA_DIR/math500_trajs.jsonl" \
    --out-npz "$DATA_DIR/math500_hidden.npz" \
    --batch-size "$BATCH_SIZE"

  echo "[Full] Artifact sizes:"
  ls -lh "$DATA_DIR"/*.jsonl "$DATA_DIR"/*.npz "$DATA_DIR/grading_spotcheck.md"
  echo "[Full] Next: scp data/*.jsonl data/*.npz data/grading_spotcheck.md back to your local machine, then release the GPU instance."
else
  echo "Usage: bash scripts/run_cloud_gpu.sh [--pilot | --full]"
  exit 1
fi
