#!/usr/bin/env bash
set -euo pipefail

# Cross-teacher experiment:
# frozen-Perch + BirdCLEF MLP pseudo-labels teach an E2b/LSS-Clean CNN student.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
E2B_CHECKPOINT="${E2B_CHECKPOINT:-${ROOT_DIR}/outputs/effv2s_lss_e2b/best.pt}"
PERCH_PSEUDO_DIR="${PERCH_PSEUDO_DIR:-${ROOT_DIR}/cache/uss_perch_birdclef_head_v1}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_uss_noisy_student_perch_head_e2b_lssclean.sh

Initializes EfficientNetV2-S from the Perch-LSS-Clean (E2b) checkpoint and
uses only Perch-head USS pseudo-labels as PL. LSS injection remains enabled.

Default output:
  outputs/effv2s_lssclean_perchhead_pl025_maxlabels_v1

Override E2B_CHECKPOINT, PERCH_PSEUDO_DIR, PSEUDO_RATIO, LSS_RATIO,
OUTPUT_DIR, BATCH_SIZE, NUM_WORKERS, EPOCHS, and DEVICE as needed.
EOF
  exit 0
fi

if [[ ! -f "${E2B_CHECKPOINT}" ]]; then
  echo "Missing E2b/LSS-Clean checkpoint: ${E2B_CHECKPOINT}" >&2
  exit 1
fi
if [[ ! -f "${PERCH_PSEUDO_DIR}/pseudo_labels.csv" || ! -f "${PERCH_PSEUDO_DIR}/uss_teacher_predictions.npz" ]]; then
  echo "Missing Perch pseudo-label cache in ${PERCH_PSEUDO_DIR}" >&2
  exit 1
fi

exec env \
  TEACHER_CHECKPOINT="${E2B_CHECKPOINT}" \
  PSEUDO_LABEL_DIR="${PERCH_PSEUDO_DIR}" \
  PSEUDO_PREDICTION_CACHE="${PERCH_PSEUDO_DIR}/uss_teacher_predictions.npz" \
  PSEUDO_RATIO="${PSEUDO_RATIO:-0.25}" \
  LSS_RATIO="${LSS_RATIO:-0.25}" \
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_lssclean_perchhead_pl025_maxlabels_v1}" \
  bash "${SCRIPT_DIR}/run_uss_noisy_student.sh"
