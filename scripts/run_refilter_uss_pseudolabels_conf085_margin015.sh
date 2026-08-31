#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_refilter_uss_pseudolabels_conf085_margin015.sh

Re-filters the existing E2b USS cache with confidence >= 0.85 and margin >=
0.15. Default output: cache/uss_e2b_teacher_conf085_margin015
EOF
  exit 0
fi

exec env \
  MIN_CONFIDENCE="${MIN_CONFIDENCE:-0.85}" \
  MIN_MARGIN="${MIN_MARGIN:-0.15}" \
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/cache/uss_e2b_teacher_conf085_margin015}" \
  bash "${SCRIPT_DIR}/run_refilter_uss_pseudolabels.sh"
