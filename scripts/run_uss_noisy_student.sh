#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT:-${ROOT_DIR}/outputs/effv2s_lss_e2b/best.pt}"
PSEUDO_LABEL_DIR="${PSEUDO_LABEL_DIR:-${ROOT_DIR}/cache/uss_e2b_teacher_v1}"
PSEUDO_PREDICTION_CACHE="${PSEUDO_PREDICTION_CACHE:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_uss_ns1}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_uss_noisy_student.sh

Prerequisite: run_generate_uss_pseudolabels.sh must have produced
PSEUDO_LABEL_DIR/pseudo_labels.csv and uss_teacher_predictions.npz.

The default uses E2b as teacher, 75% pseudo-label injection, 25% disjoint LSS
injection, 2 clean LSS samples per batch, pseudo top-3 power=2 targets, and
drop-path 0.15. Override values with environment variables.
EOF
  exit 0
fi

cd "${ROOT_DIR}"
ARGS=(
  scripts/train_uss_noisy_student.py
  --data-root "${DATA_ROOT}" \
  --teacher-checkpoint "${TEACHER_CHECKPOINT}" \
  --pseudo-label-dir "${PSEUDO_LABEL_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --epochs "${EPOCHS:-12}" \
  --learning-rate "${LEARNING_RATE:-5e-5}" \
  --lss-ratio "${LSS_RATIO:-0.25}" \
  --lss-mix-lambda "${LSS_MIX_LAMBDA:-0.5}" \
  --lss-label-sum "${LSS_LABEL_SUM:-0.5}" \
  --clean-lss-per-batch "${CLEAN_LSS_PER_BATCH:-2}" \
  --pseudo-ratio "${PSEUDO_RATIO:-0.75}" \
  --pseudo-mix-lambda "${PSEUDO_MIX_LAMBDA:-0.5}" \
  --pseudo-label-sum "${PSEUDO_LABEL_SUM:-0.75}" \
  --pseudo-top-k "${PSEUDO_TOP_K:-3}" \
  --pseudo-power "${PSEUDO_POWER:-2.0}" \
  --pseudo-sampler "${PSEUDO_SAMPLER:-max-label-sum}" \
  --drop-path-rate "${DROP_PATH_RATE:-0.15}" \
  --device "${DEVICE:-cuda}"
)
if [[ -n "${PSEUDO_PREDICTION_CACHE}" ]]; then
  ARGS+=(--pseudo-prediction-cache "${PSEUDO_PREDICTION_CACHE}")
fi
"${PYTHON_BIN}" "${ARGS[@]}"
