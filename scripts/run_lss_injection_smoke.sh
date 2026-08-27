#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_lss_injection_smoke.sh

Runs E2a on a small subset before full GPU training.
Environment overrides: LIMIT_SAMPLES, LSS_LIMIT, BATCH_SIZE, NUM_WORKERS,
EPOCHS, OUTPUT_DIR, DEVICE.
EOF
  exit 0
fi

ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
exec bash "${SCRIPT_DIR}/run_lss_injection.sh" \
  --epochs "${EPOCHS:-1}" \
  --limit-samples "${LIMIT_SAMPLES:-128}" \
  --lss-limit "${LSS_LIMIT:-32}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --num-workers "${NUM_WORKERS:-2}" \
  --device "${DEVICE:-cuda}" \
  --output-dir "${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_lss_e2a_smoke}"
