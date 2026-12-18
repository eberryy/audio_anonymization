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
SECA_PY=${SECA_PY:-/data/liaolinghan/envs/f3va-seca/bin/python}
OUT=${TTS_PRIVACY_OUT:-$ROOT/runs/tts100-privacy-four}
phase=${1:-all}
case "$phase" in all|prepare|aeer|readback|ceer|summary|resume-content) ;; *) echo 'Use all|prepare|aeer|readback|ceer|summary|resume-content' >&2; exit 2 ;; esac
common=(--root "$ROOT" --output "$OUT"
        --base-metrics "${TTS_PRIVACY_BASE:-$ROOT/runs/tts100-probe-anonymized-200k.VlxVl1/table3-metrics}"
        --base-data "${TTS_METRICS_BASE:-$ROOT/datasets/tts100-f5}"
        --full-eval "${TTS_FULL_OUT:-$ROOT/runs/tts100-full-eval-200k}"
        --plans "${TTS_PRIVACY_PLANS:-$ROOT/datasets/tts100-seca-work/tts-plans.jsonl}"
        --whisper-model "${WHISPER_MODEL:-$ROOT/cache/whisper/large-v3.pt}")
mkdir -p "$ROOT/runs/tts-privacy-logs"
"$F3_PY" -u research/evaluate_tts_privacy4.py prepare "${common[@]}" 2>&1 | tee -a "$ROOT/runs/tts-privacy-logs/prepare.log"
mkdir -p "$OUT/logs"
exec 9>"$OUT/.pipeline.lock"
flock -n 9 || { echo 'Another TTS privacy pipeline is using this output' >&2; exit 1; }
trap 'echo "TTS four-condition privacy directory: $OUT"' EXIT
for stage in aeer readback ceer summary; do
  if [[ $phase == all || $phase == "$stage" || ( $phase == resume-content && $stage != aeer ) ]]; then
    python_bin=$F3_PY
    [[ $stage != ceer ]] || python_bin=$SECA_PY
    "$python_bin" -u research/evaluate_tts_privacy4.py "$stage" "${common[@]}" 2>&1 | tee -a "$OUT/logs/$stage.log"
  fi
done
