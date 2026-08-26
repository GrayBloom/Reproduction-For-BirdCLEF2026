#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
DISTILL_CHECKPOINT="${DISTILL_CHECKPOINT:-${ROOT_DIR}/outputs/effv2s_perch_distill/best_distill.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_perch_finetune}"
BACKBONE="${BACKBONE:-}"
EPOCHS="${EPOCHS:-12}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
DEVICE="${DEVICE:-cuda}"
LIMIT_SAMPLES="${LIMIT_SAMPLES:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --distill-checkpoint) DISTILL_CHECKPOINT="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --backbone) BACKBONE="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --learning-rate) LEARNING_RATE="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --limit-samples) LIMIT_SAMPLES="$2"; shift 2 ;;
    --help|-h)
      cat <<'EOF'
Usage:
  bash scripts/run_perch_finetune.sh [options]

Loads a Perch-distilled Student checkpoint, creates fresh 234-class SED heads,
and fine-tunes on focal BirdCLEF audio using GPU by default.

Options:
  --data-root PATH           BirdCLEF data root.
  --distill-checkpoint PATH  best_distill.pt path.
  --output-dir PATH          Fine-tuning output directory.
  --backbone NAME            Optional override; default reads checkpoint config.
  --epochs N                 Fine-tuning epochs, default: 12.
  --batch-size N             Batch size, default: 16.
  --num-workers N            DataLoader workers, default: 4.
  --learning-rate VALUE      Learning rate, default: 2e-4.
  --device {cuda,cpu}        Training device, default: cuda.
  --limit-samples N          Train only N rows for a smoke test.
EOF
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

ARGS=(
  scripts/train_perch_finetune.py
  --data-root "${DATA_ROOT}"
  --distill-checkpoint "${DISTILL_CHECKPOINT}"
  --output-dir "${OUTPUT_DIR}"
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --learning-rate "${LEARNING_RATE}"
  --device "${DEVICE}"
)
if [[ -n "${BACKBONE}" ]]; then
  ARGS+=(--backbone "${BACKBONE}")
fi
if [[ "${LIMIT_SAMPLES}" -gt 0 ]]; then
  ARGS+=(--limit-samples "${LIMIT_SAMPLES}")
fi

cd "${ROOT_DIR}"
echo "Python: ${PYTHON_BIN}"
echo "Distill checkpoint: ${DISTILL_CHECKPOINT}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Device: ${DEVICE}"
"${PYTHON_BIN}" "${ARGS[@]}"
