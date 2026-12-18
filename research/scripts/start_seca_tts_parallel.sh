#!/usr/bin/env bash
# Shared planning once, then two independent, resumable one-GPU TTS pipelines.
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export TTS_STOP_AFTER_UPDATES=${TTS_STOP_AFTER_UPDATES:-200000}
repo=$PWD
require_absent() {
  if tmux has-session -t "=$1" 2>/dev/null; then
    echo "tmux session $1 already exists; inspect it before starting another pipeline" >&2
    exit 1
  fi
}
for name in tts-seca-prep tts-seca tts-f3va-seca; do require_absent "$name"; done
mkdir -p "$ROOT/runs/seca-tts-logs"
# A retained interactive shell keeps failures and final messages visible in tmux.
# Pass values as arguments through a quoted bash command; do not depend on tmux's
# server-wide environment (it may have been started by an older job).
printf -v prep 'export ROOT=%q TTS_STOP_AFTER_UPDATES=%q; cd %q; bash research/scripts/run_seca_tts.sh inputs && CUDA_VISIBLE_DEVICES=0 bash research/scripts/run_seca_tts.sh plan && bash research/scripts/run_seca_tts.sh labels && bash research/scripts/start_seca_tts_jobs.sh; result=$?; echo "Shared preparation/launch exit code: $result"; exec bash' "$ROOT" "$TTS_STOP_AFTER_UPDATES" "$repo"
tmux new-session -d -s tts-seca-prep -c "$repo" "$prep"
echo "Shared preparation: tmux attach -t tts-seca-prep"
echo "After labels pass, GPU0 and GPU2 start automatically. GPU1 is not used."
