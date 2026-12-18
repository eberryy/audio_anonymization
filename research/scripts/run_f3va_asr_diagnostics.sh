#!/usr/bin/env bash
# Bounded diagnostics. Existing ASR experiments and datasets are read-only.
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
ASR_PY=${ASR_PY:-/data/liaolinghan/envs/f3va-asr/bin/python}
ICE=${ICE:-$ROOT/tools/icefall}
OLD_EXP=${ASR_AUDIT_EXP:-$ROOT/runs/asr100-zipformer-fp32-lr0035}
phase=${1:-all}
case "$phase" in sweep|overfit|short|continue|train-anonymized|all) ;; *) echo "Use sweep|overfit|short|continue|train-anonymized|all" >&2; exit 2 ;; esac
CUDA_LIB_DIRS=$("$ASR_PY" research/f3va_asr_runtime.py)
export LD_LIBRARY_PATH="${CUDA_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$ROOT/runs"
if [[ "$phase" == continue ]]; then
  OUT=$(mktemp -d "$ROOT/runs/asr100-continued.XXXXXX")
elif [[ "$phase" == train-anonymized ]]; then
  OUT=$(mktemp -d "$ROOT/runs/asr100-anonymized.XXXXXX")
else
  OUT=$(mktemp -d "$ROOT/runs/asr100-diagnostics.XXXXXX")
fi
trap 'echo "Diagnostic directory: $OUT"' EXIT
common=(--icefall "$ICE" --data-dir "$ROOT/datasets/asr100-zipformer")
run_phase() {
  "$ASR_PY" -u research/audit_f3va_asr_training.py "$1" "${common[@]}" \
    --out-dir "$OUT/$1" "${@:2}" 2>&1 | tee "$OUT/$1.log"
}
if [[ "$phase" == all ]]; then
  run_phase sweep --exp-dir "$OLD_EXP"
  # Exit code 2 means the small-set learning check did not pass its budget.
  # set -e + pipefail stops here; the full-data short run is then NOT launched.
  run_phase overfit
  run_phase short
else
  shift || true
  if [[ "$phase" == sweep ]]; then
    run_phase sweep --exp-dir "$OLD_EXP" "$@"
  elif [[ "$phase" == train-anonymized ]]; then
    run_phase train --variant anonymized "$@"
  else
    run_phase "$phase" "$@"
  fi
fi

