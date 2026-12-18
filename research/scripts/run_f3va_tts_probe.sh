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
variant=${TTS_VARIANT:-original}
case "$variant" in original|anonymized) ;; *) echo 'Invalid TTS_VARIANT' >&2; exit 2 ;; esac
F5=${F5:-$ROOT/tools/F5-TTS}
DATA_DIR=${TTS_DATA_DIR:-$ROOT/datasets/tts100-f5}
EXP_DIR=${TTS_EXP_DIR:-$ROOT/runs/tts100-f5-small}
if [[ -z ${TTS_PROBE_DIR:-} ]]; then
  TTS_PROBE_DIR=$(mktemp -d "$ROOT/runs/tts100-probe-$variant.XXXXXX")
fi
mkdir -p "$TTS_PROBE_DIR"
echo "TTS probe directory: $TTS_PROBE_DIR"
phase=${1:-all}
case "$phase" in all|generate|score) ;; *) echo 'Usage: bash research/scripts/run_f3va_tts_probe.sh [all|generate|score]' >&2; exit 2 ;; esac
if [[ $phase == all || $phase == generate ]]; then
  extra=()
  if [[ -n ${TTS_EXPECTED_UPDATE:-} ]]; then extra+=(--expected-update "$TTS_EXPECTED_UPDATE"); fi
  "$TTS_PY" -u research/evaluate_f3va_tts.py generate \
    --checkpoint "${TTS_CHECKPOINT:-$EXP_DIR/$variant/model_last.pt}" \
    --data-dir "$DATA_DIR" --f5 "$F5" \
    --audio-root "${TTS_EVAL_AUDIO:-$ROOT/datasets/LibriSpeech/test-clean}" \
    --output "$TTS_PROBE_DIR" --limit "${TTS_PROBE_LIMIT:-16}" \
    --seed "${TTS_PROBE_SEED:-2026}" "${extra[@]}" 2>&1 | tee -a "$TTS_PROBE_DIR/generate.log"
fi
if [[ $phase == all || $phase == score ]]; then
  "$F3_PY" -u research/evaluate_f3va_tts.py score --output "$TTS_PROBE_DIR" \
    --whisper-model "${WHISPER_MODEL:-$ROOT/cache/whisper/large-v3.pt}" \
    --seed "${TTS_PROBE_SEED:-2026}" 2>&1 | tee -a "$TTS_PROBE_DIR/score.log"
fi
echo "TTS probe results: $TTS_PROBE_DIR"
