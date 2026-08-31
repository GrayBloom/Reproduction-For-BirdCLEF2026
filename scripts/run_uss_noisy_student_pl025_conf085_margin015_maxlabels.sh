#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FILTERED_PSEUDO_DIR="${FILTERED_PSEUDO_DIR:-${ROOT_DIR}/cache/uss_e2b_teacher_conf085_margin015}"
SOURCE_CACHE="${SOURCE_CACHE:-${ROOT_DIR}/cache/uss_e2b_teacher_v1/uss_teacher_predictions.npz}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_uss_noisy_student_pl025_conf085_margin015_maxlabels.sh

Prerequisite:
  bash scripts/run_refilter_uss_pseudolabels_conf085_margin015.sh

Trains a PL=0.25 USS student using confidence >= 0.85, margin >= 0.15 pseudo
labels and per-file max-label-sum sampling. Default output:
outputs/effv2s_uss_ns1_pl025_conf085_margin015_maxlabels
EOF
  exit 0
fi

if [[ ! -f "${FILTERED_PSEUDO_DIR}/pseudo_labels.csv" ]]; then
  echo "Missing ${FILTERED_PSEUDO_DIR}/pseudo_labels.csv. Run the re-filter script first." >&2
  exit 1
fi

exec env \
  PSEUDO_LABEL_DIR="${FILTERED_PSEUDO_DIR}" \
  PSEUDO_PREDICTION_CACHE="${SOURCE_CACHE}" \
  PSEUDO_RATIO="${PSEUDO_RATIO:-0.25}" \
  LSS_RATIO="${LSS_RATIO:-0.25}" \
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_uss_ns1_pl025_conf085_margin015_maxlabels}" \
  bash "${SCRIPT_DIR}/run_uss_noisy_student.sh"
