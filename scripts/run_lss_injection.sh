#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
FINETUNE_CHECKPOINT="${FINETUNE_CHECKPOINT:-${ROOT_DIR}/outputs/effv2s_perch_finetune/best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_lss_e2a}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
LSS_RATIO="${LSS_RATIO:-0.25}"
LSS_MIX_LAMBDA="${LSS_MIX_LAMBDA:-0.5}"
LSS_LABEL_SUM="${LSS_LABEL_SUM:-0.5}"
CLEAN_LSS_PER_BATCH="${CLEAN_LSS_PER_BATCH:-0}"
FOCAL_MIXUP_PROBABILITY="${FOCAL_MIXUP_PROBABILITY:-0.5}"
DEVICE="${DEVICE:-cuda}"
LIMIT_SAMPLES="${LIMIT_SAMPLES:-0}"
LSS_LIMIT="${LSS_LIMIT:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --finetune-checkpoint) FINETUNE_CHECKPOINT="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --learning-rate) LEARNING_RATE="$2"; shift 2 ;;
    --lss-ratio) LSS_RATIO="$2"; shift 2 ;;
    --lss-mix-lambda) LSS_MIX_LAMBDA="$2"; shift 2 ;;
    --lss-label-sum) LSS_LABEL_SUM="$2"; shift 2 ;;
    --clean-lss-per-batch) CLEAN_LSS_PER_BATCH="$2"; shift 2 ;;
    --focal-mixup-probability) FOCAL_MIXUP_PROBABILITY="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --limit-samples) LIMIT_SAMPLES="$2"; shift 2 ;;
    --lss-limit) LSS_LIMIT="$2"; shift 2 ;;
    --help|-h)
      cat <<'EOF'
Usage:
  bash scripts/run_lss_injection.sh [options]

E2a: initialize from a Perch-fine-tuned checkpoint and inject LSS into a
subset of focal waveforms. This version does not add clean LSS or pseudo labels.

Options:
  --finetune-checkpoint PATH  Input Perch fine-tune best.pt.
  --output-dir PATH           E2a output directory.
  --epochs N                  Epochs, default: 10.
  --batch-size N              Focal batch size, default: 16.
  --learning-rate VALUE       Default: 1e-4.
  --lss-ratio VALUE           Focal samples injected with LSS, default: 0.25.
  --lss-mix-lambda VALUE      Waveform focal weight, default: 0.5.
  --lss-label-sum VALUE       Capped LSS label mass, default: 0.5.
  --clean-lss-per-batch N     Append N clean LSS windows, default: 0.
  --focal-mixup-probability VALUE  Existing focal MixUp probability, default: 0.5.
  --limit-samples N           Focal smoke-test limit.
  --lss-limit N               LSS smoke-test limit.
EOF
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

ARGS=(
  scripts/train_lss_injection.py
  --data-root "${DATA_ROOT}"
  --finetune-checkpoint "${FINETUNE_CHECKPOINT}"
  --output-dir "${OUTPUT_DIR}"
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --learning-rate "${LEARNING_RATE}"
  --lss-ratio "${LSS_RATIO}"
  --lss-mix-lambda "${LSS_MIX_LAMBDA}"
  --lss-label-sum "${LSS_LABEL_SUM}"
  --clean-lss-per-batch "${CLEAN_LSS_PER_BATCH}"
  --focal-mixup-probability "${FOCAL_MIXUP_PROBABILITY}"
  --device "${DEVICE}"
)
if [[ "${LIMIT_SAMPLES}" -gt 0 ]]; then
  ARGS+=(--limit-samples "${LIMIT_SAMPLES}")
fi
if [[ "${LSS_LIMIT}" -gt 0 ]]; then
  ARGS+=(--lss-limit "${LSS_LIMIT}")
fi

cd "${ROOT_DIR}"
echo "Fine-tune checkpoint: ${FINETUNE_CHECKPOINT}"
echo "LSS ratio: ${LSS_RATIO}; label sum: ${LSS_LABEL_SUM}; mix lambda: ${LSS_MIX_LAMBDA}; clean LSS: ${CLEAN_LSS_PER_BATCH}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Device: ${DEVICE}"
"${PYTHON_BIN}" "${ARGS[@]}"
