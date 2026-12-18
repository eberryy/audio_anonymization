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
ORIGINAL=${TTS_ORIGINAL_PROBE:-$ROOT/runs/tts100-probe-original-200k.wx8BuQ}
F3VA=${TTS_F3VA_PROBE:-$ROOT/runs/tts100-probe-anonymized-200k.VlxVl1}
OUT=${TTS_METRICS_OUT:-$F3VA/table3-metrics}
SECS_ASSETS=${TTS_SECS_ASSETS:-$ROOT/models/tts-secs}
PLANS=${TTS_PRIVACY_PLANS:-$ROOT/datasets/tts100-seca-work/plans.jsonl}
phase=${1:-all}
case "$phase" in all|prepare|assets|secs|utmos|aeer|content|bert|readback|ceer|summary) ;; *) echo 'Use all|prepare|assets|secs|utmos|aeer|content|bert|readback|ceer|summary' >&2; exit 2 ;; esac
common=(--root "$ROOT" --original-probe "$ORIGINAL" --f3va-probe "$F3VA" --output "$OUT"
        --base-data "${TTS_METRICS_BASE:-$ROOT/datasets/tts100-f5}" --plans "$PLANS"
        --f5 "${F5:-$ROOT/tools/F5-TTS}" --secs-assets "$SECS_ASSETS"
        --utmos-hub "${UTMOS_HUB_DIR:-$ROOT/cache/torch-utmos}"
        --whisper-model "${WHISPER_MODEL:-$ROOT/cache/whisper/large-v3.pt}")
mkdir -p "$ROOT/runs/tts-metrics-logs"
"$F3_PY" -u research/evaluate_tts_table3.py prepare "${common[@]}" 2>&1 | tee -a "$ROOT/runs/tts-metrics-logs/prepare.log"
mkdir -p "$OUT/logs"
exec 9>"$OUT/.pipeline.lock"
flock -n 9 || { echo 'Another TTS metric pipeline is using this output' >&2; exit 1; }
trap 'echo "TTS metric directory: $OUT"' EXIT
log() {
  local name=$1; shift
  "$@" 2>&1 | tee -a "$OUT/logs/$name.log"
}
assets() { log secs-assets "$SECA_PY" -u research/prepare_tts_secs.py --directory "$SECS_ASSETS"; }
secs() { log secs "$SECA_PY" -u research/evaluate_tts_table3.py secs "${common[@]}"; }
utmos() { log utmos "$F3_PY" -u research/evaluate_tts_table3.py utmos "${common[@]}"; }
aeer() { log aeer "$F3_PY" -u research/evaluate_tts_table3.py aeer "${common[@]}"; }
content() {
  if [[ ! -f $PLANS ]]; then
    # Only needed if the SECA TTS pipelines have not produced their shared NER plans.
    [[ $PLANS == "$ROOT/datasets/tts100-seca-work/plans.jsonl" ]] || { echo 'Custom PII plans missing' >&2; return 1; }
    log pii-inputs bash research/scripts/run_seca_tts.sh inputs || return
    log pii-plan bash research/scripts/run_seca_tts.sh plan || return
  fi
  log content "$F3_PY" -u research/evaluate_tts_table3.py content "${common[@]}"
}
bert() {
  log bert-assets "$SECA_PY" -u research/evaluate_seca_ceer.py assets --root "$ROOT" --out-dir "$OUT" || return
  log bert-train "$SECA_PY" -u research/evaluate_seca_ceer.py train --root "$ROOT" --out-dir "$OUT" --epochs 3
}
readback() { log content-asr "$F3_PY" -u research/evaluate_tts_table3.py readback "${common[@]}"; }
ceer() { log ceer "$SECA_PY" -u research/evaluate_tts_table3.py ceer "${common[@]}"; }
summary() { log summary "$F3_PY" -u research/evaluate_tts_table3.py summary "${common[@]}"; }
if [[ $phase == all ]]; then
  failures=()
  # Independent stages continue even if a new model download is interrupted.
  for stage in utmos aeer; do "$stage" || failures+=("$stage"); done
  if content && bert && readback && ceer; then :; else failures+=(ceer); fi
  if assets && secs; then :; else failures+=(secs); fi
  if (( ${#failures[@]} )); then
    printf 'Incomplete stages: %s\n' "${failures[*]}" >&2
    echo 'Completed stages and per-audio caches are retained; rerun all or an individual stage.' >&2
    exit 1
  fi
  summary
elif [[ $phase != prepare ]]; then
  "$phase"
fi
