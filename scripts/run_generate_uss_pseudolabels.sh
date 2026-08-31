#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT:-${ROOT_DIR}/outputs/effv2s_lss_e2b/best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/cache/uss_e2b_teacher_v1}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_generate_uss_pseudolabels.sh

USS is discovered as train_soundscapes files not listed in
train_soundscapes_labels.csv. The script writes both all teacher probabilities
and a deliberately conservative accepted pseudo-label subset.

Useful overrides:
  DEVICE=cuda BATCH_SIZE=32 MIN_CONFIDENCE=0.50 MIN_MARGIN=0.05 \
  MAX_PER_CLASS=1500 bash scripts/run_generate_uss_pseudolabels.sh

Use LIMIT_FILES=20 for a smoke run. Inspect pseudo_label_summary.json and
pseudo_label_class_counts.csv before training a student.
EOF
  exit 0
fi

ARGS=(
  scripts/generate_uss_pseudolabels.py
  --data-root "${DATA_ROOT}"
  --teacher-checkpoint "${TEACHER_CHECKPOINT}"
  --output-dir "${OUTPUT_DIR}"
  --batch-size "${BATCH_SIZE:-16}"
  --device "${DEVICE:-cuda}"
  --min-confidence "${MIN_CONFIDENCE:-0.50}"
  --min-margin "${MIN_MARGIN:-0.05}"
  --top-k "${TOP_K:-1}"
  --max-per-class "${MAX_PER_CLASS:-1500}"
)
if [[ "${LIMIT_FILES:-0}" -gt 0 ]]; then
  ARGS+=(--limit-files "${LIMIT_FILES}")
fi

cd "${ROOT_DIR}"
echo "Teacher: ${TEACHER_CHECKPOINT}"
echo "Pseudo-label output: ${OUTPUT_DIR}"
"${PYTHON_BIN}" "${ARGS[@]}"
