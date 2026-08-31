#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_build_cnn_perch_agreement_e2b_lssclean.sh

Builds strict CNN-Perch agreement labels using the USS cache generated from the
E2b/LSS-Clean CNN checkpoint and the Perch-head cache.
EOF
  exit 0
fi

exec env \
  CNN_CACHE_DIR="${CNN_CACHE_DIR:-${ROOT_DIR}/cache/uss_e2b_clean_teacher_v1}" \
  PERCH_CACHE_DIR="${PERCH_CACHE_DIR:-${ROOT_DIR}/cache/uss_perch_birdclef_head_v1}" \
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/cache/uss_e2bclean_perch_agree_v1}" \
  bash "${SCRIPT_DIR}/run_build_cnn_perch_agreement_pseudolabels.sh"
