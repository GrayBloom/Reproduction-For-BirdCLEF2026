#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
AGREEMENT_DIR="${AGREEMENT_DIR:-${ROOT_DIR}/cache/uss_cnn_perch_agree_v1}"
CNN_TEACHER="${CNN_TEACHER:-${ROOT_DIR}/outputs/effv2s_uss_ns1_pl025_conf060_margin008_maxlabels/best.pt}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_uss_noisy_student_cnn_perch_agreement.sh

Prerequisite: run_build_cnn_perch_agreement_pseudolabels.sh. Trains a CNN
student from the best USS-1 checkpoint using strict CNN-Perch agreement PL.
EOF
  exit 0
fi

if [[ ! -f "${AGREEMENT_DIR}/pseudo_labels.csv" ]]; then
  echo "Missing ${AGREEMENT_DIR}/pseudo_labels.csv. Build agreement pseudo-labels first." >&2
  exit 1
fi

exec env \
  TEACHER_CHECKPOINT="${CNN_TEACHER}" \
  PSEUDO_LABEL_DIR="${AGREEMENT_DIR}" \
  PSEUDO_PREDICTION_CACHE="${AGREEMENT_DIR}/uss_teacher_predictions.npz" \
  PSEUDO_RATIO="${PSEUDO_RATIO:-0.25}" \
  LSS_RATIO="${LSS_RATIO:-0.25}" \
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_uss_ns2_cnn_perch_agree_v1}" \
  bash "${SCRIPT_DIR}/run_uss_noisy_student.sh"
