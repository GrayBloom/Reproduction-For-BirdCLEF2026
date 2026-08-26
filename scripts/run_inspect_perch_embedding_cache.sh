#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
CACHE="${CACHE:-${ROOT_DIR}/cache/perch_focal_embeddings.npz}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --cache) CACHE="$2"; shift 2 ;;
    --help|-h)
      cat <<'EOF'
Usage:
  bash scripts/run_inspect_perch_embedding_cache.sh [options]

Options:
  --data-root PATH    BirdCLEF data root.
  --cache PATH        Perch embedding .npz path.

Environment variables DATA_ROOT and CACHE are also supported.
EOF
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

cd "${ROOT_DIR}"
echo "Python: ${PYTHON_BIN}"
echo "Data root: ${DATA_ROOT}"
echo "Cache: ${CACHE}"
"${PYTHON_BIN}" scripts/inspect_perch_embedding_cache.py \
  --data-root "${DATA_ROOT}" \
  --cache "${CACHE}"
