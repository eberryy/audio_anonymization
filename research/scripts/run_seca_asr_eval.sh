#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1
export HF_HOME=${HF_HOME:-$ROOT/cache/seca-hf}
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-300}
export HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-60}
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
ASR_PY=${ASR_PY:-/data/liaolinghan/envs/f3va-asr/bin/python}
SECA_PY=${SECA_PY:-/data/liaolinghan/envs/f3va-seca/bin/python}
phase=${1:-all}
case "$phase" in all|wer|aeer|ceer|content|assets|bert|readback|score-content) ;; *) echo 'Use all|wer|aeer|ceer|content|assets|bert|readback|score-content' >&2; exit 2 ;; esac
condition=${SECA_EVAL_CONDITION:-f3va_seca}
if [[ $phase == all || $phase == wer ]]; then
  : "${ASR_TRAIN_DIR:?Set ASR_TRAIN_DIR to the completed train directory}"
fi
mkdir -p "$ROOT/runs"
OUT=${SECA_ASR_EVAL_OUT:-$(mktemp -d "$ROOT/runs/asr100-seca-eval.XXXXXX")}
mkdir -p "$OUT/logs"
trap 'echo "SECA ASR evaluation results: $OUT"' EXIT
echo "SECA ASR evaluation directory: $OUT"
common=(--root "$ROOT" --work "${SECA_ASR_WORK:-$ROOT/datasets/asr100-seca-work}" --out-dir "$OUT")
content_common=(--root "$ROOT" --out-dir "$OUT")
wer_stage() {
  local cuda_dirs
  cuda_dirs=$("$ASR_PY" research/f3va_asr_runtime.py)
  LD_LIBRARY_PATH="${cuda_dirs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$ASR_PY" -u research/evaluate_seca_asr.py wer "${common[@]}" \
    --train-dir "$ASR_TRAIN_DIR" --condition "$condition" 2>&1 | tee -a "$OUT/logs/wer.log"
}
aeer_stage() {
  "$F3_PY" -u research/evaluate_seca_asr.py aeer "${common[@]}" 2>&1 | tee -a "$OUT/logs/aeer.log"
}
content_stage() {
  "$F3_PY" -u research/evaluate_seca_asr.py content "${common[@]}" 2>&1 | tee -a "$OUT/logs/content.log"
}
assets_stage() {
  "$SECA_PY" -u research/prepare_seca_bert.py --endpoint "${HF_ENDPOINT:-https://hf-mirror.com}" \
    2>&1 | tee -a "$OUT/logs/bert-assets.log"
  "$SECA_PY" -u research/evaluate_seca_ceer.py assets "${content_common[@]}" \
    2>&1 | tee -a "$OUT/logs/bert-assets.log"
}
bert_stage() {
  "$SECA_PY" -u research/evaluate_seca_ceer.py train "${content_common[@]}" \
    --epochs 3 2>&1 | tee -a "$OUT/logs/bert-train.log"
}
readback_stage() {
  "$F3_PY" -u research/evaluate_seca_ceer.py readback "${content_common[@]}" \
    --whisper-model "${WHISPER_MODEL:-$ROOT/cache/whisper/large-v3.pt}" \
    2>&1 | tee -a "$OUT/logs/content-asr.log"
}
score_stage() {
  "$SECA_PY" -u research/evaluate_seca_ceer.py score "${content_common[@]}" \
    2>&1 | tee -a "$OUT/logs/ceer.log"
}
case "$phase" in
  all) wer_stage; aeer_stage; content_stage; assets_stage; bert_stage; readback_stage; score_stage ;;
  ceer) content_stage; assets_stage; bert_stage; readback_stage; score_stage ;;
  wer) wer_stage ;;
  aeer) aeer_stage ;;
  content) content_stage ;;
  assets) assets_stage ;;
  bert) bert_stage ;;
  readback) readback_stage ;;
  score-content) score_stage ;;
esac

