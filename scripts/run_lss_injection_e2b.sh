#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_lss_injection_e2b.sh

E2b starts from the same Perch fine-tune checkpoint as E2a and adds:
  - 25% LSS waveform injection
  - 2 clean, non-mixed LSS windows per focal batch

Override defaults with environment variables such as EPOCHS, BATCH_SIZE,
NUM_WORKERS, OUTPUT_DIR, and DEVICE.
EOF
  exit 0
fi

ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
exec bash "${SCRIPT_DIR}/run_lss_injection.sh" \
  --lss-ratio "${LSS_RATIO:-0.25}" \
  --lss-mix-lambda "${LSS_MIX_LAMBDA:-0.5}" \
  --lss-label-sum "${LSS_LABEL_SUM:-0.5}" \
  --clean-lss-per-batch "${CLEAN_LSS_PER_BATCH:-2}" \
  --epochs "${EPOCHS:-10}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --learning-rate "${LEARNING_RATE:-1e-4}" \
  --device "${DEVICE:-cuda}" \
  --output-dir "${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_lss_e2b}"
