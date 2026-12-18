"""Locate pip-provided CUDA libraries before launching an ASR Python process."""

import os
import sys
from pathlib import Path


def library_directories(search_paths):
    result, seen = [], set()
    for entry in search_paths:
        if not entry:
            continue
        base = Path(entry)
        # The ASR venv inherits torch and may inherit NVIDIA packages from F3-VA.
        # Search the selected interpreter's actual sys.path, not a hard-coded venv.
        candidates = [base / "nvidia/cuda_nvrtc/lib"]
        candidates += sorted((base / "nvidia").glob("*/lib"))
        candidates += [base / "torch/lib"]
        for directory in candidates:
            if directory.is_dir():
                resolved = str(directory.resolve())
                if resolved not in seen:
                    seen.add(resolved)
                    result.append(resolved)
    return result


if __name__ == "__main__":
    print(os.pathsep.join(library_directories(sys.path)))
