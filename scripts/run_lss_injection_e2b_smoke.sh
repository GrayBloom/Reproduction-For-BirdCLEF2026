#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_lss_injection_e2b_smoke.sh

Runs E2b with a small focal/LSS subset before full GPU training.
EOF
  exit 0
fi

ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
exec bash "${SCRIPT_DIR}/run_lss_injection.sh" \
  --lss-ratio "${LSS_RATIO:-0.25}" \
  --lss-mix-lambda "${LSS_MIX_LAMBDA:-0.5}" \
  --lss-label-sum "${LSS_LABEL_SUM:-0.5}" \
  --clean-lss-per-batch "${CLEAN_LSS_PER_BATCH:-2}" \
  --epochs "${EPOCHS:-1}" \
  --limit-samples "${LIMIT_SAMPLES:-128}" \
  --lss-limit "${LSS_LIMIT:-32}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --num-workers "${NUM_WORKERS:-2}" \
  --device "${DEVICE:-cuda}" \
  --output-dir "${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_lss_e2b_smoke}"
