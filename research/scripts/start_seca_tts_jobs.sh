#!/usr/bin/env bash
# Called after shared plans/labels are complete; also usable to resume both jobs.
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
export TTS_STOP_AFTER_UPDATES=${TTS_STOP_AFTER_UPDATES:-200000}
for name in tts-seca tts-f3va-seca; do
  if tmux has-session -t "=$name" 2>/dev/null; then
    echo "Existing tmux session: $name; inspect it before restarting" >&2; exit 1
  fi
done
for condition in seca f3va-seca; do
  gpu=0; [[ $condition != f3va-seca ]] || gpu=2
  printf -v command 'export ROOT=%q CUDA_VISIBLE_DEVICES=%q TTS_STOP_AFTER_UPDATES=%q; cd %q; bash research/scripts/run_seca_tts.sh %q; result=$?; echo "TTS pipeline exit code: $result"; exec bash' "$ROOT" "$gpu" "$TTS_STOP_AFTER_UPDATES" "$PWD" "all-$condition"
  tmux new-session -d -s "tts-$condition" -c "$PWD" "$command"
  echo "GPU$gpu $condition: tmux attach -t tts-$condition"
done
