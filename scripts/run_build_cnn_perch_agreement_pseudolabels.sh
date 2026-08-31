#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
CNN_CACHE_DIR="${CNN_CACHE_DIR:-${ROOT_DIR}/cache/uss_ns2_teacher_v1}"
PERCH_CACHE_DIR="${PERCH_CACHE_DIR:-${ROOT_DIR}/cache/uss_perch_birdclef_head_v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/cache/uss_cnn_perch_agree_v1}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_build_cnn_perch_agreement_pseudolabels.sh

Builds strict top-1 agreement pseudo-labels from the best CNN USS-1 teacher
cache and the Perch-adapted BirdCLEF head cache. Defaults use confidence >=0.60
and margin >=0.08 for both models, then blend soft probabilities 50/50.
EOF
  exit 0
fi

cd "${ROOT_DIR}"
"${PYTHON_BIN}" scripts/build_cnn_perch_agreement_pseudolabels.py \
  --data-root "${DATA_ROOT}" \
  --cnn-cache-dir "${CNN_CACHE_DIR}" \
  --perch-cache-dir "${PERCH_CACHE_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --cnn-min-confidence "${CNN_MIN_CONFIDENCE:-0.60}" \
  --cnn-min-margin "${CNN_MIN_MARGIN:-0.08}" \
  --perch-min-confidence "${PERCH_MIN_CONFIDENCE:-0.60}" \
  --perch-min-margin "${PERCH_MIN_MARGIN:-0.08}" \
  --cnn-blend-weight "${CNN_BLEND_WEIGHT:-0.50}" \
  --max-per-class "${MAX_PER_CLASS:-1500}"
