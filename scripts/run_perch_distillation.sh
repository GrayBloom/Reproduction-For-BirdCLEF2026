#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
TEACHER_EMBEDDINGS="${TEACHER_EMBEDDINGS:-${ROOT_DIR}/cache/perch_focal_embeddings.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_perch_distill}"
BACKBONE="${BACKBONE:-tf_efficientnetv2_s.in21k_ft_in1k}"
TEACHER_DIM="${TEACHER_DIM:-1536}"
EPOCHS="${EPOCHS:-11}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LEARNING_RATE="${LEARNING_RATE:-5e-4}"
DEVICE="${DEVICE:-cuda}"
LIMIT_SAMPLES="${LIMIT_SAMPLES:-0}"
PRETRAINED=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --teacher-embeddings) TEACHER_EMBEDDINGS="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --backbone) BACKBONE="$2"; shift 2 ;;
    --teacher-dim) TEACHER_DIM="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --learning-rate) LEARNING_RATE="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --limit-samples) LIMIT_SAMPLES="$2"; shift 2 ;;
    --no-pretrained) PRETRAINED=0; shift ;;
    --help|-h)
      cat <<'EOF'
Usage:
  bash scripts/run_perch_distillation.sh [options]

Options:
  --data-root PATH             BirdCLEF data root.
  --teacher-embeddings PATH    Perch .npz cache.
  --output-dir PATH            Distillation output directory.
  --backbone NAME              Student timm backbone.
  --teacher-dim N              Teacher embedding dimension, default: 1536.
  --epochs N                   Distillation epochs, default: 11.
  --batch-size N               Training batch size, default: 32.
  --num-workers N              DataLoader workers, default: 4.
  --learning-rate VALUE        Learning rate, default: 5e-4.
  --device {cuda,cpu}          Training device, default: cuda.
  --limit-samples N            Train only N rows for a smoke test.
  --no-pretrained              Disable ImageNet initialization.

Environment variables with the same names are also supported.
EOF
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

ARGS=(
  scripts/train_perch_distillation.py
  --data-root "${DATA_ROOT}"
  --teacher-embeddings "${TEACHER_EMBEDDINGS}"
  --output-dir "${OUTPUT_DIR}"
  --backbone "${BACKBONE}"
  --teacher-dim "${TEACHER_DIM}"
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --learning-rate "${LEARNING_RATE}"
  --device "${DEVICE}"
)
if [[ "${PRETRAINED}" -eq 1 ]]; then
  ARGS+=(--pretrained)
fi
if [[ "${LIMIT_SAMPLES}" -gt 0 ]]; then
  ARGS+=(--limit-samples "${LIMIT_SAMPLES}")
fi

cd "${ROOT_DIR}"
echo "Python: ${PYTHON_BIN}"
echo "Teacher cache: ${TEACHER_EMBEDDINGS}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Backbone: ${BACKBONE}"
echo "Device: ${DEVICE}"
"${PYTHON_BIN}" "${ARGS[@]}"
