#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_uss_noisy_student_cnn_perch_agreement_e2b_lssclean.sh

Initializes the CNN student from E2b/LSS-Clean and uses strict E2b-CNN + Perch
agreement PL. Default PL ratio is 0.125 because agreement labels are narrow.
EOF
  exit 0
fi

exec env \
  CNN_TEACHER="${CNN_TEACHER:-${ROOT_DIR}/outputs/effv2s_lss_e2b/best.pt}" \
  AGREEMENT_DIR="${AGREEMENT_DIR:-${ROOT_DIR}/cache/uss_e2bclean_perch_agree_v1}" \
  PSEUDO_RATIO="${PSEUDO_RATIO:-0.125}" \
  LSS_RATIO="${LSS_RATIO:-0.25}" \
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_lssclean_cnnperch_agree_v1_pl0125}" \
  bash "${SCRIPT_DIR}/run_uss_noisy_student_cnn_perch_agreement.sh"
