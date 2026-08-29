#!/usr/bin/env bash
set -euo pipefail

# Conservative USS ablation: only 25% of focal samples receive pseudo-label injection.
# LSS remains at 25%, so half of the focal batch stays free of injected audio.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_uss_noisy_student_pl025.sh

Runs USS-1 from the E2b teacher with pseudo_ratio=0.25 and lss_ratio=0.25.
Default output: outputs/effv2s_uss_ns1_pl025

Override standard settings with environment variables, for example:
  DEVICE=cuda BATCH_SIZE=16 EPOCHS=12 bash scripts/run_uss_noisy_student_pl025.sh
EOF
  exit 0
fi

exec env \
  PSEUDO_RATIO="${PSEUDO_RATIO:-0.25}" \
  LSS_RATIO="${LSS_RATIO:-0.25}" \
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/effv2s_uss_ns1_pl025}" \
  bash "${SCRIPT_DIR}/run_uss_noisy_student.sh"
