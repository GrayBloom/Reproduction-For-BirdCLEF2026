#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_train_perch_head_cnn_perch_agreement_pl.sh

Continues the Perch BirdCLEF MLP head using strict E2b-CNN + Perch agreement
soft PL. Requires cache/perch_uss_embeddings.npz. Default pseudo fraction=0.125.
EOF
  exit 0
fi

exec env \
  INIT_CHECKPOINT="${INIT_CHECKPOINT:-${ROOT_DIR}/outputs/perch_birdclef_head_mlp/best.pt}" \
  PSEUDO_LABEL_DIR="${PSEUDO_LABEL_DIR:-${ROOT_DIR}/cache/uss_e2bclean_perch_agree_v1}" \
  PSEUDO_EMBEDDING_CACHE="${PSEUDO_EMBEDDING_CACHE:-${ROOT_DIR}/cache/perch_uss_embeddings.npz}" \
  PSEUDO_SAMPLING_FRACTION="${PSEUDO_SAMPLING_FRACTION:-0.125}" \
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/perch_head_student_cnnperch_agree_pl0125_v1}" \
  bash "${SCRIPT_DIR}/run_train_perch_embedding_classifier.sh"
