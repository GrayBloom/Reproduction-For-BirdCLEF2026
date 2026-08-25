#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  exec bash "${SCRIPT_DIR}/run_sed_baseline.sh" --help
fi
exec bash "${SCRIPT_DIR}/run_sed_baseline.sh" \
  --pretrained \
  --backbone "tf_efficientnetv2_s.in21k_ft_in1k" \
  --batch-size "${BATCH_SIZE:-8}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --epochs "${EPOCHS:-15}" \
  --output-dir "${OUTPUT_DIR:-${SCRIPT_DIR}/../outputs/sed_baseline_effv2s}"
