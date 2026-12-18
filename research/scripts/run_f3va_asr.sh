#!/usr/bin/env bash
# Run each phase separately inside tmux; all phases can be repeated to resume.
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
ASR_PY=${ASR_PY:-/data/liaolinghan/envs/f3va-asr/bin/python}
ICE=${ICE:-$ROOT/tools/icefall}
EXPORT_DIR=$ROOT/datasets/asr100-anonymized
DATA_DIR=$ROOT/datasets/asr100-zipformer
EXP_DIR=${ASR_EXP_DIR:-$ROOT/runs/asr100-zipformer}
LOG_DIR=${ASR_LOG_DIR:-$ROOT/runs/asr100-logs}
mkdir -p "$LOG_DIR"
phase=${1:?Usage: bash research/scripts/run_f3va_asr.sh audio|export|setup|prepare|audit|train-original|train-anonymized|decode-original|decode-anonymized}
# setup runs in a child shell. Its loader path must also be established for
# subsequent prepare/train/decode invocations, including fresh tmux sessions.
case "$phase" in
  prepare|audit|train-original|train-anonymized|decode-original|decode-anonymized)
    CUDA_LIB_DIRS=$("$ASR_PY" research/f3va_asr_runtime.py)
    export LD_LIBRARY_PATH="${CUDA_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    ;;
esac
case "$phase" in
  audio)
    "$F3_PY" -u research/prepare_f3va_asr.py audio --audio-root "$ROOT/datasets/LibriSpeech" \
      --archives "$ROOT/datasets/librispeech-archives" "${@:2}" ;;
  export)
    HF_HUB_OFFLINE=1 "$F3_PY" -u research/prepare_f3va_asr.py export \
      --audio-root "$ROOT/datasets/LibriSpeech" \
      --features "$ROOT/datasets/f3-train-600/features" \
      --dit "$ROOT/runs/dit-600-joint-vq-500k/best.pt" \
      --speaker "$ROOT/runs/speaker-600-epochs2000/best.pt" \
      --out-dir "$EXPORT_DIR" --weight -0.5 --steps 16 --seed 2026 "${@:2}" ;;
  setup) bash research/scripts/setup_f3va_asr.sh ;;
  audit)
    "$ASR_PY" -u research/prepare_f3va_asr.py audit --data-dir "$DATA_DIR" "${@:2}" ;;
  prepare)
    "$ASR_PY" -u research/prepare_f3va_asr.py prepare --icefall "$ICE" \
      --audio-root "$ROOT/datasets/LibriSpeech" --export-dir "$EXPORT_DIR" \
      --out-dir "$DATA_DIR" --num-jobs 8 "${@:2}" ;;
  train-original|train-anonymized|decode-original|decode-anonymized)
    "$ASR_PY" -u research/prepare_f3va_asr.py "${phase%%-*}" --variant "${phase#*-}" \
      --icefall "$ICE" --data-dir "$DATA_DIR" --exp-dir "$EXP_DIR" "${@:2}" ;;
  *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac 2>&1 | tee -a "$LOG_DIR/$phase.log"
