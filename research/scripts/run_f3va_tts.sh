#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
TTS_PY=${TTS_PY:-/data/liaolinghan/envs/f3va-tts/bin/python}
F5=${F5:-$ROOT/tools/F5-TTS}
DATA_DIR=${TTS_DATA_DIR:-$ROOT/datasets/tts100-f5}
EXP_DIR=${TTS_EXP_DIR:-$ROOT/runs/tts100-f5-small}
LOG_DIR=${TTS_LOG_DIR:-$ROOT/runs/tts100-logs}
mkdir -p "$LOG_DIR"
phase=${1:?Usage: bash research/scripts/run_f3va_tts.sh audio|features|vocos|export|setup|prepare|train-original|train-anonymized [options]}
case "$phase" in
  audio|features)
    "$F3_PY" -u research/prepare_f3va_tts.py "$phase" --root "$ROOT" "${@:2}" ;;
  vocos)
    HF_HUB_OFFLINE=0 "$F3_PY" -u research/prepare_vocos_cache.py ;;
  export)
    HF_HUB_OFFLINE=1 "$F3_PY" -u research/prepare_f3va_tts.py export --root "$ROOT" "${@:2}" ;;
  setup) bash research/scripts/setup_f3va_tts.sh ;;
  prepare)
    "$TTS_PY" -u research/prepare_f3va_tts.py prepare --root "$ROOT" --data-dir "$DATA_DIR" "${@:2}" ;;
  train-original|train-anonymized)
    "$TTS_PY" -u research/train_f3va_tts.py --variant "${phase#*-}" \
      --data-dir "$DATA_DIR" --exp-dir "$EXP_DIR" --f5 "$F5" "${@:2}" ;;
  *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac 2>&1 | tee -a "$LOG_DIR/$phase.log"
