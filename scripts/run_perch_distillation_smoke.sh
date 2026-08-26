#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_perch_distillation_smoke.sh

Runs a small one-epoch GPU smoke test before the full Perch distillation run.

Override defaults with environment variables:
  LIMIT_SAMPLES (default 128)
  BATCH_SIZE   (default 8)
  NUM_WORKERS  (default 2)
  OUTPUT_DIR   (default outputs/effv2s_perch_distill_smoke)
EOF
  exit 0
fi

ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
exec bash "${SCRIPT_DIR}/run_perch_distillation.sh" \
  --epochs "${EPOCHS:-1}" \
  --limit-samples "${LIMIT_SAMPLES:-128}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --num-workers "${NUM_WORKERS:-2}" \
  --device "${DEVICE:-cuda}" \
  --output-dir "${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_perch_distill_smoke}"
