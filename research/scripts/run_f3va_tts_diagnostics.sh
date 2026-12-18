#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1
export HF_HOME=${HF_HOME:-$ROOT/cache/seca-hf}
export HF_HUB_OFFLINE=1
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
TTS_PY=${TTS_PY:-/data/liaolinghan/envs/f3va-tts/bin/python}
phase=${1:-all}
case "$phase" in all|generate|score) ;; *) echo 'Usage: bash research/scripts/run_f3va_tts_diagnostics.sh [all|generate|score]' >&2; exit 2 ;; esac
if [[ -z ${TTS_DIAGNOSTIC_DIR:-} ]]; then
  TTS_DIAGNOSTIC_DIR=$(mktemp -d "$ROOT/runs/tts100-diagnostic.XXXXXX")
fi
mkdir -p "$TTS_DIAGNOSTIC_DIR"
echo "TTS diagnostic directory: $TTS_DIAGNOSTIC_DIR"
if [[ $phase == all || $phase == generate ]]; then
  "$TTS_PY" -u research/diagnose_f3va_tts.py generate \
    --checkpoint "${TTS_CHECKPOINT:-$ROOT/runs/tts100-f5-small/original/model_last.pt}" \
    --data-dir "${TTS_DATA_DIR:-$ROOT/datasets/tts100-f5}" \
    --f5 "${F5:-$ROOT/tools/F5-TTS}" --expected-update "${TTS_EXPECTED_UPDATE:-10000}" \
    --per-split "${TTS_DIAGNOSTIC_PER_SPLIT:-2}" --output "$TTS_DIAGNOSTIC_DIR" \
    2>&1 | tee -a "$TTS_DIAGNOSTIC_DIR/generate.log"
fi
if [[ $phase == all || $phase == score ]]; then
  "$F3_PY" -u research/diagnose_f3va_tts.py score --output "$TTS_DIAGNOSTIC_DIR" \
    --whisper-model "${WHISPER_MODEL:-$ROOT/cache/whisper/large-v3.pt}" \
    2>&1 | tee -a "$TTS_DIAGNOSTIC_DIR/score.log"
fi
echo "TTS diagnostic results: $TTS_DIAGNOSTIC_DIR"
