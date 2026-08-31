#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
PERCH_ONNX="${PERCH_ONNX:-${ROOT_DIR}/models/perch_v2_no_dft.onnx}"
HEAD_CHECKPOINT="${HEAD_CHECKPOINT:-${ROOT_DIR}/outputs/perch_birdclef_head_mlp/best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/cache/uss_perch_birdclef_head_v1}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_generate_perch_classifier_pseudolabels.sh

Runs frozen Perch ONNX embeddings through the competition-trained Perch head to
create an independent USS soft pseudo-label cache. Override PERCH_ONNX,
HEAD_CHECKPOINT, OUTPUT_DIR, PERCH_PROVIDER, DEVICE, BATCH_SIZE, and filters.
EOF
  exit 0
fi

cd "${ROOT_DIR}"
"${PYTHON_BIN}" scripts/generate_perch_classifier_pseudolabels.py \
  --data-root "${DATA_ROOT}" \
  --perch-onnx "${PERCH_ONNX}" \
  --head-checkpoint "${HEAD_CHECKPOINT}" \
  --output-dir "${OUTPUT_DIR}" \
  --perch-provider "${PERCH_PROVIDER:-CPUExecutionProvider}" \
  --batch-size "${BATCH_SIZE:-32}" \
  --device "${DEVICE:-cuda}" \
  --min-confidence "${MIN_CONFIDENCE:-0.60}" \
  --min-margin "${MIN_MARGIN:-0.08}" \
  --top-k "${TOP_K:-1}" \
  --max-per-class "${MAX_PER_CLASS:-1500}"
