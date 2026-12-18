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
SECA_PY=${SECA_PY:-/data/liaolinghan/envs/f3va-seca/bin/python}
OUT=${TTS_FULL_OUT:-$ROOT/runs/tts100-full-eval-200k}
phase=${1:-all}
case "$phase" in all|plan|generate|wer|secs|utmos|summary) ;; *) echo 'Use all|plan|generate|wer|secs|utmos|summary' >&2; exit 2 ;; esac
common=(--root "$ROOT" --output "$OUT" --f5 "${F5:-$ROOT/tools/F5-TTS}"
        --audio-root "${TTS_EVAL_AUDIO:-$ROOT/datasets/LibriSpeech/test-clean}"
        --secs-assets "${TTS_SECS_ASSETS:-$ROOT/models/tts-secs}" --utmos-hub "${UTMOS_HUB_DIR:-$ROOT/cache/torch-utmos}"
        --whisper-model "${WHISPER_MODEL:-$ROOT/cache/whisper/large-v3.pt}")
if [[ -n ${TTS_FULL_MODELS:-} ]]; then common+=(--models "$TTS_FULL_MODELS"); fi
mkdir -p "$ROOT/runs/tts-full-logs"
"$F3_PY" -u research/evaluate_tts_full.py plan "${common[@]}" 2>&1 | tee -a "$ROOT/runs/tts-full-logs/plan.log"
mkdir -p "$OUT/logs"
exec 9>"$OUT/.pipeline.lock"
flock -n 9 || { echo 'A full TTS evaluation is already using this output' >&2; exit 1; }
trap 'echo "Full TTS evaluation directory: $OUT"' EXIT
if [[ $phase == all || $phase == generate ]]; then
  for condition in original f3va seca f3va_seca; do
    "$TTS_PY" -u research/evaluate_tts_full.py generate --condition "$condition" "${common[@]}" 2>&1 | tee -a "$OUT/logs/generate-$condition.log"
  done
fi
if [[ $phase == all || $phase == wer ]]; then
  for condition in original f3va seca f3va_seca; do
    "$F3_PY" -u research/evaluate_tts_full.py wer --condition "$condition" "${common[@]}" 2>&1 | tee -a "$OUT/logs/wer-$condition.log"
  done
fi
if [[ $phase == all || $phase == secs ]]; then
  "$SECA_PY" -u research/evaluate_tts_full.py secs "${common[@]}" 2>&1 | tee -a "$OUT/logs/secs.log"
fi
if [[ $phase == all || $phase == utmos ]]; then
  "$F3_PY" -u research/evaluate_tts_full.py utmos "${common[@]}" 2>&1 | tee -a "$OUT/logs/utmos.log"
fi
if [[ $phase == all || $phase == summary ]]; then
  "$F3_PY" -u research/evaluate_tts_full.py summary "${common[@]}" 2>&1 | tee -a "$OUT/logs/summary.log"
fi
