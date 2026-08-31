#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
PERCH_ONNX="${PERCH_ONNX:-${ROOT_DIR}/models/perch_v2_no_dft.onnx}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/cache/perch_lss_embeddings.npz}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_extract_perch_lss_embeddings.sh

Extracts Perch embeddings for the 5-second LSS windows used to train the
BirdCLEF classification head. Environment overrides: DATA_ROOT, PERCH_ONNX,
OUTPUT, BATCH_SIZE, NUM_WORKERS, PROVIDER, LIMIT_SAMPLES.
EOF
  exit 0
fi

ARGS=(
  scripts/extract_perch_lss_embeddings.py
  --data-root "${DATA_ROOT}"
  --perch-onnx "${PERCH_ONNX}"
  --output "${OUTPUT}"
  --batch-size "${BATCH_SIZE:-16}"
  --num-workers "${NUM_WORKERS:-4}"
  --provider "${PROVIDER:-CPUExecutionProvider}"
)
if [[ "${LIMIT_SAMPLES:-0}" -gt 0 ]]; then
  ARGS+=(--limit-samples "${LIMIT_SAMPLES}")
fi
cd "${ROOT_DIR}"
"${PYTHON_BIN}" "${ARGS[@]}"
