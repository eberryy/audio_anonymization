#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1
export HF_HOME=${HF_HOME:-$ROOT/cache/seca-hf}
export TORCH_HOME=${TORCH_HOME:-$ROOT/cache/torch}
export HF_HUB_OFFLINE=1
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
SECA_PY=${SECA_PY:-/data/liaolinghan/envs/f3va-seca/bin/python}
TTS_PY=${TTS_PY:-/data/liaolinghan/envs/f3va-tts/bin/python}
WORK=${SECA_TTS_WORK:-$ROOT/datasets/tts100-seca-work}
BASE=${SECA_TTS_BASE:-$ROOT/datasets/tts100-f5}
SECA=${SECA:-$PWD/seca}
phase=${1:?Use inputs|plan|labels|all-seca|all-f3va-seca|render-CONDITION|prepare-CONDITION|train-CONDITION|probe-CONDITION}
shift
mkdir -p "$ROOT/runs/seca-tts-logs"
common=(--root "$ROOT" --work "$WORK" --base-data "$BASE" --seca "$SECA")
case "$phase" in
  inputs) "$F3_PY" -u research/prepare_seca_tts.py inputs "${common[@]}" "$@" ;;
  plan|labels) "$SECA_PY" -u research/prepare_seca_tts.py "$phase" "${common[@]}" "$@" ;;
  all-seca|all-f3va-seca|render-seca|render-f3va-seca|prepare-seca|prepare-f3va-seca|train-seca|train-f3va-seca|probe-seca|probe-f3va-seca)
    action=${phase%%-*}; condition=${phase#*-}; variant=${condition//-/_}
    export TTS_DATA_DIR=${SECA_TTS_DATA_DIR:-$ROOT/datasets/tts100-$condition-f5}
    export TTS_EXP_DIR=${SECA_TTS_EXP_DIR:-$ROOT/runs/tts100-$condition-f5-small}
    export TTS_LOG_DIR=$ROOT/runs/seca-tts-logs/$condition
    export TTS_VARIANT=anonymized
    mkdir -p "$TTS_EXP_DIR" "$TTS_LOG_DIR"
    # One condition cannot be rendered/trained twice in concurrent shells.
    exec 9>"$TTS_EXP_DIR/.pipeline.lock"
    flock -n 9 || { echo "This TTS condition already has an active pipeline" >&2; exit 1; }
    if [[ $action == all || $action == render ]]; then
      "$SECA_PY" -u research/prepare_seca_tts.py render --variant "$variant" "${common[@]}" "$@"
    fi
    if [[ $action == all || $action == prepare ]]; then
      "$TTS_PY" -u research/prepare_seca_tts.py prepare --variant "$variant" --data-dir "$TTS_DATA_DIR" "${common[@]}" "$@"
    fi
    if [[ $action == all || $action == train ]]; then
      "$TTS_PY" -u research/train_f3va_tts.py --variant anonymized --data-dir "$TTS_DATA_DIR" \
        --exp-dir "$TTS_EXP_DIR" --f5 "${F5:-$ROOT/tools/F5-TTS}" \
        --stop-after-updates "${TTS_STOP_AFTER_UPDATES:-200000}" "$@"
    fi
    if [[ $action == all || $action == probe ]]; then
      export TTS_EXPECTED_UPDATE=${TTS_EXPECTED_UPDATE:-${TTS_STOP_AFTER_UPDATES:-200000}}
      export TTS_CHECKPOINT="$TTS_EXP_DIR/anonymized/model_last.pt"
      export TTS_PROBE_LIMIT=${TTS_PROBE_LIMIT:-16}
      export TTS_PROBE_SEED=2026
      export TTS_PROBE_DIR=${TTS_PROBE_DIR:-$TTS_EXP_DIR/probe-$TTS_EXPECTED_UPDATE}
      bash research/scripts/run_f3va_tts_probe.sh all
    fi ;;
  *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac 2>&1 | tee -a "$ROOT/runs/seca-tts-logs/$phase.log"
