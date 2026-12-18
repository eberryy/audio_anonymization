#!/usr/bin/env bash
# Separate ASR environment; keep the working F3-VA environment intact.
set -euo pipefail
ROOT=${ROOT:-/data/liaolinghan/audio_anonymization}
F3_PY=${F3_PY:-/data/liaolinghan/envs/f3va/bin/python}
ASR_ENV=${ASR_ENV:-/data/liaolinghan/envs/f3va-asr}
ICE=${ICE:-$ROOT/tools/icefall}
PIN=ed16de9534d79252cac51f1729fdcee5699e9758

"$F3_PY" -c 'import sys, torch; assert sys.version_info[:2] == (3,10), sys.version; assert torch.__version__.split("+")[0] == "2.5.1", torch.__version__; assert torch.version.cuda == "11.8", torch.version.cuda'
if [[ ! -x "$ASR_ENV/bin/python" ]]; then
  "$F3_PY" -m venv --system-site-packages "$ASR_ENV"
fi
PY=$ASR_ENV/bin/python
# k2 links to libnvrtc.so.11.2; torch's own CUDA loading does not expose every
# pip-provided library to third-party extensions. Install the matching CUDA 11.8
# runtime and set the loader search path before the first k2 import.
"$PY" -m pip install --no-deps nvidia-cuda-nvrtc-cu11==11.8.89
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CUDA_LIB_DIRS=$("$PY" "$SCRIPT_DIR/../f3va_asr_runtime.py")
export LD_LIBRARY_PATH="${CUDA_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PY" -c 'import ctypes; ctypes.CDLL("libnvrtc.so.11.2"); print("NVRTC library loaded")'
if [[ ! -d "$ICE/.git" ]]; then
  mkdir -p "$ICE"
  git -C "$ICE" init
  git -C "$ICE" remote add origin https://github.com/k2-fsa/icefall.git
fi
if ! git -C "$ICE" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$ICE" fetch --depth 1 origin "$PIN"
  git -C "$ICE" checkout --detach FETCH_HEAD
fi
test "$(git -C "$ICE" rev-parse HEAD)" = "$PIN"
test -z "$(git -C "$ICE" status --porcelain --untracked-files=no)"

mkdir -p "$ROOT/cache/asr-wheels"
WHEEL=k2-1.24.4.dev20250715+cuda11.8.torch2.5.1-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
if ! "$PY" -c 'import k2; from importlib.metadata import version; assert "cuda11.8.torch2.5.1" in version("k2")' >/dev/null 2>&1; then
  if [[ ! -f "$ROOT/cache/asr-wheels/$WHEEL" ]]; then
    # The official k2 CUDA-wheel index links to this Hugging Face repository.
    curl -fL -C - --connect-timeout 30 --retry 5 --retry-delay 5 \
      -o "$ROOT/cache/asr-wheels/$WHEEL.part" \
      "https://huggingface.co/csukuangfj/k2/resolve/main/ubuntu-cuda/$WHEEL?download=true"
    mv "$ROOT/cache/asr-wheels/$WHEEL.part" "$ROOT/cache/asr-wheels/$WHEEL"
  fi
  "$PY" -m pip install --no-deps "$ROOT/cache/asr-wheels/$WHEEL"
fi
printf 'torch==2.5.1\ntorchaudio==2.5.1\nnumpy==1.26.4\nnvidia-cuda-nvrtc-cu11==11.8.89\n' > "$ASR_ENV/asr-constraints.txt"
"$PY" -m pip install -c "$ASR_ENV/asr-constraints.txt" lhotse lilcom \
  -r "$ICE/requirements.txt"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2} "$PY" -c 'import torch, k2, lhotse; from importlib.metadata import version; assert torch.cuda.is_available(); x=k2.RaggedTensor([[1,2],[3]]).to("cuda"); print("ASR environment:", torch.__version__, version("k2"), lhotse.__version__, torch.cuda.get_device_name(0), x)'
"$PY" -m pip freeze > "$ASR_ENV/asr-freeze.txt"
echo "Ready: $PY; icefall $PIN"
