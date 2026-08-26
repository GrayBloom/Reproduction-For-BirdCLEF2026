#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
PERCH_ONNX="${PERCH_ONNX:-${ROOT_DIR}/models/perch_v2.onnx}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/cache/perch_focal_embeddings.npz}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PROVIDER="${PROVIDER:-CPUExecutionProvider}"
LIMIT_SAMPLES="${LIMIT_SAMPLES:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --perch-onnx) PERCH_ONNX="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --provider) PROVIDER="$2"; shift 2 ;;
    --limit-samples) LIMIT_SAMPLES="$2"; shift 2 ;;
    --help|-h)
      cat <<'EOF'
Usage:
  bash scripts/run_extract_perch_embeddings.sh [options]

Options:
  --data-root PATH       BirdCLEF data root.
  --perch-onnx PATH      Perch v2 ONNX model path.
  --output PATH          Output .npz embedding cache.
  --batch-size N         Extraction batch size, default: 8.
  --num-workers N        DataLoader workers, default: 4.
  --provider NAME        ONNX Runtime provider, default: CPUExecutionProvider.
  --limit-samples N      Extract only N samples for a smoke test.

Environment variables with the same names are also supported.
EOF
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

ARGS=(
  scripts/extract_perch_embeddings.py
  --data-root "${DATA_ROOT}"
  --perch-onnx "${PERCH_ONNX}"
  --output "${OUTPUT}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --provider "${PROVIDER}"
)
if [[ "${LIMIT_SAMPLES}" -gt 0 ]]; then
  ARGS+=(--limit-samples "${LIMIT_SAMPLES}")
fi

cd "${ROOT_DIR}"
echo "Python: ${PYTHON_BIN}"
echo "Perch ONNX: ${PERCH_ONNX}"
echo "Output: ${OUTPUT}"
echo "Provider: ${PROVIDER}"
"${PYTHON_BIN}" "${ARGS[@]}"
