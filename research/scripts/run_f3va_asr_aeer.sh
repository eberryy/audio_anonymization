#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export HF_HUB_OFFLINE=1
mkdir -p "$ROOT/runs"
OUT=${ASR_AEER_OUT:-$(mktemp -d "$ROOT/runs/asr100-aeer.XXXXXX")}
mkdir -p "$OUT"
trap 'echo "Results directory: $OUT"' EXIT
"$F3_PY" -u research/evaluate_f3va_asr_aeer.py --root "$ROOT" --out-dir "$OUT/eval" \
  "$@" 2>&1 | tee -a "$OUT/a-eer.log"
