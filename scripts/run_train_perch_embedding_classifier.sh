#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
FOCAL_CACHE="${FOCAL_CACHE:-${ROOT_DIR}/cache/perch_focal_embeddings.npz}"
LSS_CACHE="${LSS_CACHE:-${ROOT_DIR}/cache/perch_lss_embeddings.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/perch_birdclef_head_mlp}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_train_perch_embedding_classifier.sh

Prerequisite: focal and LSS Perch embedding caches. The Perch ONNX model remains
frozen; this trains only an MLP head aligned to the 234 BirdCLEF labels.
EOF
  exit 0
fi

cd "${ROOT_DIR}"
"${PYTHON_BIN}" scripts/train_perch_embedding_classifier.py \
  --data-root "${DATA_ROOT}" \
  --focal-embedding-cache "${FOCAL_CACHE}" \
  --lss-embedding-cache "${LSS_CACHE}" \
  --output-dir "${OUTPUT_DIR}" \
  --head-type "${HEAD_TYPE:-mlp}" \
  --hidden-dim "${HIDDEN_DIM:-512}" \
  --dropout "${DROPOUT:-0.2}" \
  --batch-size "${BATCH_SIZE:-512}" \
  --num-workers "${NUM_WORKERS:-8}" \
  --epochs "${EPOCHS:-20}" \
  --learning-rate "${LEARNING_RATE:-1e-3}" \
  --lss-sampling-weight "${LSS_SAMPLING_WEIGHT:-8.0}" \
  --device "${DEVICE:-cuda}"
