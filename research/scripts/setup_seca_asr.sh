#!/usr/bin/env bash
# Isolate SECA's newer inference dependencies from working ASR/F3-VA environments.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
SECA_ENV=${SECA_ENV:-/data/liaolinghan/envs/f3va-seca}
F5_SECA=${F5_SECA:-$ROOT/tools/F5-TTS-seca}
revision=600e5fdfbf319f84735557aca80a7aaf60d487e6
"$F3_PY" -c 'import sys,torch,torchaudio; assert sys.version_info[:2]==(3,10); assert torch.__version__.split("+")[0]=="2.5.1"; assert torchaudio.__version__.split("+")[0]=="2.5.1"'
if [[ ! -x "$SECA_ENV/bin/python" ]]; then
  "$F3_PY" -m venv --system-site-packages "$SECA_ENV"
fi
PY=$SECA_ENV/bin/python
F3_SITE=$("$F3_PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$PY" - "$F3_SITE" <<'PY'
import sys,sysconfig
from pathlib import Path
Path(sysconfig.get_path('purelib'),'f3-parent.pth').write_text(sys.argv[1]+'\n')
PY
"$F3_PY" - "$SECA_ENV/seca-constraints.txt" <<'PY'
import sys,torch,torchaudio
from pathlib import Path
Path(sys.argv[1]).write_text(f'torch=={torch.__version__}\ntorchaudio=={torchaudio.__version__}\nnumpy==1.26.4\n')
PY
"$PY" -m pip install -c "$SECA_ENV/seca-constraints.txt" -r seca/requirements-seca.txt
export GIT_TERMINAL_PROMPT=0
unset GIT_ASKPASS SSH_ASKPASS
if [[ ! -d "$F5_SECA/.git" ]]; then
  [[ ! -d "$F5_SECA" || -z "$(ls -A "$F5_SECA")" ]] || { echo "Nonempty untracked F5_SECA directory" >&2; exit 1; }
  mkdir -p "$F5_SECA"
  git -C "$F5_SECA" init
fi
if ! git -C "$F5_SECA" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -c http.version=HTTP/1.1 -C "$F5_SECA" fetch --depth 1 https://github.com/SWivid/F5-TTS.git "$revision"
  git -C "$F5_SECA" checkout --detach "$revision"
fi
[[ "$(git -C "$F5_SECA" rev-parse HEAD)" == "$revision" ]] || { echo "F5_SECA revision differs" >&2; exit 1; }
[[ -z "$(git -C "$F5_SECA" status --porcelain --untracked-files=no)" ]] || { echo "Tracked F5_SECA files changed" >&2; exit 1; }
"$PY" -m pip install --no-deps -e "$F5_SECA"
mkdir -p "$ROOT/seca-assets/models" "$ROOT/seca-assets/datasets"
[[ -e seca/models ]] || ln -s "$ROOT/seca-assets/models" seca/models
[[ -e seca/datasets ]] || ln -s "$ROOT/seca-assets/datasets" seca/datasets
export HF_HOME=${HF_HOME:-$ROOT/cache/seca-hf}
export TORCH_HOME=${TORCH_HOME:-$ROOT/cache/torch}
"$PY" -c 'from flair.models import SequenceTagger; from f5_tts.infer.utils_infer import load_model; import torch; print("SECA imports OK; torch",torch.__version__)'
cd seca
if [[ ! -f models/seca/assets.json || ! -f models/seca/f5-base.safetensors || ! -f models/seca/flair-ner-english-large.bin || ! -f datasets/wikiann/en-train.parquet || ! -f models/vocos/config.yaml || ! -f models/vocos/pytorch_model.bin ]]; then
  "$PY" -u prepare_seca_assets.py
else
  echo "Reusing prepared SECA assets and their recorded revisions"
fi
"$PY" -m pip freeze > "$SECA_ENV/seca-freeze.txt"
echo "SECA environment ready: $PY"
