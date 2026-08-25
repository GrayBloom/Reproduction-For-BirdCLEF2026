#!/usr/bin/env bash
set -euo pipefail

# Run this file from any directory:
#   bash scripts/run_sed_baseline.sh --pretrained --batch-size 16

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/sed_baseline_b0}"
BACKBONE="${BACKBONE:-tf_efficientnet_b0.ns_jft_in1k}"
EPOCHS="${EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
DEVICE="${DEVICE:-cuda}"
PRETRAINED=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pretrained)
      PRETRAINED=1
      shift
      ;;
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --num-workers)
      NUM_WORKERS="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --backbone)
      BACKBONE="$2"
      shift 2
      ;;
    --data-root)
      DATA_ROOT="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --help|-h)
      cat <<'EOF'
Usage:
  bash scripts/run_sed_baseline.sh [options]

Options:
  --pretrained             Use the ImageNet-pretrained timm backbone.
  --epochs N               Number of epochs, default: 15.
  --batch-size N           Batch size, default: 16.
  --num-workers N          DataLoader workers, default: 4.
  --device {cuda,cpu}      Device, default: cuda.
  --backbone NAME          timm backbone name.
  --data-root PATH         Dataset root.
  --output-dir PATH        Checkpoint/output directory.
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ARGS=(
  -m src.birdclef2026.train_sed_baseline
  --data-root "${DATA_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --backbone "${BACKBONE}"
  --device "${DEVICE}"
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
)

if [[ "${PRETRAINED}" -eq 1 ]]; then
  ARGS+=(--pretrained)
fi

cd "${ROOT_DIR}"
echo "Python: ${PYTHON_BIN}"
echo "Data root: ${DATA_ROOT}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Backbone: ${BACKBONE}"
echo "Device: ${DEVICE}"

"${PYTHON_BIN}" "${ARGS[@]}"
