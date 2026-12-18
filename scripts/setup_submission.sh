#!/usr/bin/env bash
# Install model environments only. The CPU web UI itself uses the standard library.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3.10}
case "${DEVICE:-cuda}" in
    cpu) torch_index=https://download.pytorch.org/whl/cpu ;;
    cuda) torch_index=https://download.pytorch.org/whl/cu118 ;;
    *) echo 'DEVICE must be cpu or cuda' >&2; exit 2 ;;
esac
"$PYTHON" -m venv .venv-f3
.venv-f3/bin/python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url "$torch_index"
.venv-f3/bin/python -m pip install -r requirements/inference-f3.txt
"$PYTHON" -m venv .venv-seca
.venv-seca/bin/python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url "$torch_index"
.venv-seca/bin/python -m pip install -r requirements/inference-seca.txt
revision=600e5fdfbf319f84735557aca80a7aaf60d487e6
mkdir -p tools/F5-TTS-seca
if [[ ! -d tools/F5-TTS-seca/.git ]]; then git -C tools/F5-TTS-seca init; fi
git -C tools/F5-TTS-seca fetch --depth 1 https://github.com/SWivid/F5-TTS.git "$revision"
git -C tools/F5-TTS-seca checkout --detach "$revision"
.venv-seca/bin/python -m pip install --no-deps -e tools/F5-TTS-seca
echo 'Environments installed. Extract the runtime bundle, configure configs/local.json, then run doctor.'
