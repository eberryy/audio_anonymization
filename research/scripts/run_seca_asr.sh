#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export HF_HOME=${HF_HOME:-$ROOT/cache/seca-hf}
export TORCH_HOME=${TORCH_HOME:-$ROOT/cache/torch}
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
ASR_PY=${ASR_PY:-/data/liaolinghan/envs/f3va-asr/bin/python}
SECA_PY=${SECA_PY:-/data/liaolinghan/envs/f3va-seca/bin/python}
WORK=${SECA_ASR_WORK:-$ROOT/datasets/asr100-seca-work}
BASE=${SECA_ASR_BASE:-$ROOT/datasets/asr100-zipformer}
ICE=${ICE:-$ROOT/tools/icefall}
phase=${1:?Use setup|inputs|plan|labels|repair-labels|render-seca|render-f3va-seca|prepare-seca|prepare-f3va-seca|train-seca|train-f3va-seca}
shift
mkdir -p "$ROOT/runs/seca-asr-logs"
case "$phase" in
  labels|repair-labels|prepare-*|train-*)
    CUDA_LIB_DIRS=$("$ASR_PY" research/f3va_asr_runtime.py)
    export LD_LIBRARY_PATH="${CUDA_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac
common=(--root "$ROOT" --work "$WORK" --base-data "$BASE" --icefall "$ICE")
case "$phase" in
  setup) bash research/scripts/setup_seca_asr.sh ;;
  inputs) "$F3_PY" -u research/prepare_seca_asr.py inputs "${common[@]}" "$@" ;;
  plan) "$SECA_PY" -u research/prepare_seca_asr.py plan "${common[@]}" "$@" ;;
  labels) "$ASR_PY" -u research/prepare_seca_asr.py labels "${common[@]}" "$@" ;;
  repair-labels)
    "$SECA_PY" -u research/prepare_seca_asr.py pool "${common[@]}" "$@"
    "$ASR_PY" -u research/prepare_seca_asr.py repair-labels "${common[@]}" "$@" ;;
  render-seca|render-f3va-seca)
    variant=${phase#render-}; variant=${variant//-/_}
    "$SECA_PY" -u research/prepare_seca_asr.py render --variant "$variant" "${common[@]}" "$@" ;;
  prepare-seca|prepare-f3va-seca)
    variant=${phase#prepare-}; variant=${variant//-/_}
    "$ASR_PY" -u research/prepare_seca_asr.py prepare --variant "$variant" "${common[@]}" "$@" ;;
  train-seca|train-f3va-seca)
    condition=${phase#train-}
    OUT=$(mktemp -d "$ROOT/runs/asr100-$condition.XXXXXX")
    echo "ASR output: $OUT/train"
    "$ASR_PY" -u research/audit_f3va_asr_training.py train --variant original \
      --icefall "$ICE" --data-dir "$ROOT/datasets/asr100-$condition" \
      --out-dir "$OUT/train" --base-lr 0.015 --num-epochs 30 --seed 2026 "$@" ;;
  *) echo "Unknown phase $phase" >&2; exit 2 ;;
esac 2>&1 | tee -a "$ROOT/runs/seca-asr-logs/$phase.log"
