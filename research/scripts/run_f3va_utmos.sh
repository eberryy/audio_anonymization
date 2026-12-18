#!/usr/bin/env bash
# Table IV: F3-VA LibriSpeech/LibriTTS clean/other subsets only.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -gt 1 ]]; then
  echo 'Usage: bash research/scripts/run_f3va_utmos.sh [--discover|--all-existing|/absolute/path/to/evaluation-directory-or-json]' >&2
  exit 2
fi
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
HUB_DIR=${UTMOS_HUB_DIR:-$ROOT/cache/torch-utmos}
extra=()
if [[ -n ${UTMOS_OUTPUT:-} ]]; then extra+=(--output "$UTMOS_OUTPUT"); fi
case ${1:---all-existing} in
  --discover)
    exec "$F3_PY" research/evaluate_f3va_utmos.py --discover --root "$ROOT" ;;
  --all-existing)
    source_args=(--all-existing --root "$ROOT") ;;
  -*) echo 'Unknown option' >&2; exit 2 ;;
  *) source_args=(--input "$1") ;;
esac
"$F3_PY" -u research/evaluate_f3va_utmos.py "${source_args[@]}" --dry-run "${extra[@]}"
"$F3_PY" -u research/evaluate_f3va_utmos.py "${source_args[@]}" \
  --device "${UTMOS_DEVICE:-cuda}" --hub-dir "$HUB_DIR" "${extra[@]}"
