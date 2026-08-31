#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
PERCH_ONNX="${PERCH_ONNX:-${ROOT_DIR}/models/perch_v2_no_dft.onnx}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/cache/perch_uss_embeddings.npz}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_extract_perch_uss_embeddings.sh

Creates a reusable float16 Perch embedding cache for all USS 5-second windows.
Required before training a Perch-head student with pseudo-labels. Environment
overrides: DATA_ROOT, PERCH_ONNX, OUTPUT, PROVIDER, BATCH_SIZE, LIMIT_FILES.
EOF
  exit 0
fi

ARGS=(
  scripts/extract_perch_uss_embeddings.py
  --data-root "${DATA_ROOT}"
  --perch-onnx "${PERCH_ONNX}"
  --output "${OUTPUT}"
  --provider "${PROVIDER:-CPUExecutionProvider}"
  --batch-size "${BATCH_SIZE:-32}"
)
if [[ "${LIMIT_FILES:-0}" -gt 0 ]]; then
  ARGS+=(--limit-files "${LIMIT_FILES}")
fi
cd "${ROOT_DIR}"
"${PYTHON_BIN}" "${ARGS[@]}"
