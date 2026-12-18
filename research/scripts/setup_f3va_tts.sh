#!/usr/bin/env bash
# Separate environment; do not modify the working F3-VA or ASR environments.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
TTS_ENV=${TTS_ENV:-/data/liaolinghan/envs/f3va-tts}
F5=${F5:-$ROOT/tools/F5-TTS}
revision=e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac
export GIT_TERMINAL_PROMPT=0
unset GIT_ASKPASS SSH_ASKPASS
if [[ ! -d "$F5/.git" ]]; then
  if [[ -d "$F5" && -n "$(ls -A "$F5")" ]]; then
    echo "Nonempty untracked F5-TTS directory: $F5; select a new F5 path" >&2; exit 1
  fi
  mkdir -p "$F5"
  git -C "$F5" init
  git -C "$F5" remote add origin https://github.com/SWivid/F5-TTS.git
fi
if ! git -C "$F5" rev-parse --verify HEAD >/dev/null 2>&1; then
  for attempt in 1 2 3 4 5; do
    if git -c http.version=HTTP/1.1 -C "$F5" fetch --depth 1 https://github.com/SWivid/F5-TTS.git "$revision"; then
      break
    fi
    if [[ "$attempt" == 5 ]]; then exit 1; fi
    sleep 5
  done
  git -C "$F5" checkout --detach "$revision"
fi
[[ "$(git -C "$F5" rev-parse HEAD)" == "$revision" ]] || { echo "F5-TTS revision differs; use a new F5 directory" >&2; exit 1; }
[[ -z "$(git -C "$F5" status --porcelain --untracked-files=no)" ]] || { echo "Tracked F5 files changed" >&2; exit 1; }
if [[ ! -x "$TTS_ENV/bin/python" ]]; then
  "$F3_PY" -m venv --system-site-packages "$TTS_ENV"
fi
PY="$TTS_ENV/bin/python"
# A venv created from another venv does not automatically inherit its packages.
# Add the parent site directory read-only, behind the new environment's own site.
F3_SITE=$("$F3_PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$PY" - "$F3_SITE" <<'PY'
import sys, sysconfig
from pathlib import Path
Path(sysconfig.get_path('purelib'), 'f3-parent.pth').write_text(sys.argv[1] + '\n')
PY
# Constrain inherited CUDA wheels so pip cannot replace Torch with a new build.
"$F3_PY" - "$TTS_ENV/tts-constraints.txt" <<'PY'
import sys
import torch, torchaudio
from pathlib import Path
if torch.__version__.split('+')[0] != '2.5.1' or torchaudio.__version__.split('+')[0] != '2.5.1':
    raise SystemExit('This setup targets the existing torch/torchaudio 2.5.1 CUDA environment')
Path(sys.argv[1]).write_text(f'torch=={torch.__version__}\ntorchaudio=={torchaudio.__version__}\nnumpy==1.26.4\n')
PY
# Training dependencies only: no Gradio, torchcodec, pretrained TTS or 8-bit optimizer.
"$PY" -m pip install --constraint "$TTS_ENV/tts-constraints.txt" \
  'accelerate==1.2.1' 'datasets==3.2.0' 'ema-pytorch==0.7.7' \
  'x-transformers==1.43.4' 'torchdiffeq==0.2.5' 'hydra-core==1.3.2' \
  'wandb==0.19.1' 'librosa==0.10.2.post1' 'soundfile==0.12.1' \
  'einops==0.8.0' 'pypinyin==0.53.0' 'rjieba==0.1.11' 'numpy==1.26.4'
PYTHONPATH="$F5/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" - <<'PY'
import torch, torchaudio
from f5_tts.model import CFM, DiT, Trainer
from f5_tts.model.dataset import load_dataset
print('F5-TTS training imports OK; torch=', torch.__version__, 'torchaudio=', torchaudio.__version__)
print('CUDA available:', torch.cuda.is_available())
PY
"$PY" -m pip freeze > "$TTS_ENV/tts-freeze.txt"
printf 'TTS environment ready: %s\nPinned F5-TTS: %s\n' "$TTS_ENV" "$revision"
