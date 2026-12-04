#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
.venv/bin/python -m pip install -r requirements-seca.txt
revision=600e5fdfbf319f84735557aca80a7aaf60d487e6
source_dir=models/upstream/F5-TTS
if [[ ! -d "$source_dir/.git" ]]; then
    git clone https://github.com/SWivid/F5-TTS.git "$source_dir"
fi
git -C "$source_dir" checkout --detach "$revision"
.venv/bin/python -m pip install --no-deps -e "$source_dir"
export HF_HOME="${HF_HOME:-$PWD/models/hf}" TORCH_HOME="${TORCH_HOME:-$PWD/models/torch}"
.venv/bin/python prepare_seca_assets.py
