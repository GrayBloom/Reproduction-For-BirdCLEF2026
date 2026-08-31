#!/usr/bin/env bash
set -euo pipefail

# Build an offline dependency folder for a Kaggle Python 3.12 Linux notebook.
# Upload the resulting directory as a Kaggle Dataset, then attach it to the
# Perch classifier inference notebook.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/kaggle_perch_cpu_wheels}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/download_kaggle_perch_cpu_wheels.sh

Downloads CPython 3.12 manylinux wheels for offline Kaggle Perch inference.
Upload OUTPUT_DIR as a Kaggle Dataset. Set PIP_INDEX_URL if your server uses a
mirror. This script requires outbound network access on the download machine.
EOF
  exit 0
fi

mkdir -p "${OUTPUT_DIR}"
"${PYTHON_BIN}" -m pip download \
  --dest "${OUTPUT_DIR}" \
  --only-binary=:all: \
  --python-version 312 \
  --implementation cp \
  --abi cp312 \
  --platform manylinux_2_27_x86_64 \
  onnxruntime \
  soundfile

echo "Downloaded wheels to: ${OUTPUT_DIR}"
echo "Upload this entire folder as a Kaggle Dataset."
