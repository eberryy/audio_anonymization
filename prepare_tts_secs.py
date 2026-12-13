"""Download the official F5-TTS WavLM SIM assets without changing training environments."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

from prepare_f3va_asr import atomic_json, digest_file

S3_REVISION = "7ab62aaf2606d83da6c71ee74e7d16e0979edbc3"
SOURCES = {
    "s3prl/upstream/interfaces.py": "1a826f60a018bf77fb9374c930ef7c3833f5e284",
    "s3prl/upstream/wavlm/WavLM.py": "644ab89af21cd90348391d5b09cc7c94ac0d5f6a",
    "s3prl/upstream/wavlm/modules.py": "1dcfc6f061cc189ca51fc90107116f38e2e48daf",
    "s3prl/upstream/wavlm/expert.py": "3d295eb23ae8a4f2abda1e5af528de64d57211bd",
    "s3prl/utility/helper.py": "3cf81ff6ecc03c6107ac9d484be3f2ba15084862",
}
PRETRAIN_ID = "1p8nbj16b7YA16sqPZ4E0JUL-oIDUBGwU"
FINETUNE_ID = "1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP"


def git_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def source_check(directory):
    for name, expected in SOURCES.items():
        if not (directory / name).is_file() or git_blob(directory / name) != expected:
            raise ValueError(f"Missing/changed pinned WavLM source: {directory / name}")
    for name in ("s3prl", "s3prl/upstream", "s3prl/upstream/wavlm", "s3prl/utility"):
        if (directory / name / "__init__.py").read_bytes():
            raise ValueError("Expected empty local package initializers")


def weights_ready(path, minimum_bytes=100_000_000):
    if not path.is_file() or path.stat().st_size < minimum_bytes or not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return any(n.endswith("/data.pkl") for n in archive.namelist()) and archive.testzip() is None
    except (OSError, zipfile.BadZipFile, EOFError):
        return False


def prepare(args):
    import gdown
    from prepare_f3va_tts import exclusive
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with exclusive(directory / ".lock"):
        for name, expected in SOURCES.items():
            path = directory / "source" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if git_blob(path) != expected:
                    raise ValueError(f"Changed source: {path}")
                continue
            temporary = path.with_suffix(".part")
            url = f"https://raw.githubusercontent.com/s3prl/s3prl/{S3_REVISION}/{name}"
            for attempt in range(6):
                result = subprocess.run(["curl", "-fL", "--connect-timeout", "30", "--max-time", "180", "-o", str(temporary), url])
                if result.returncode == 0 and git_blob(temporary) == expected:
                    temporary.replace(path)
                    break
                if attempt == 5:
                    raise RuntimeError(f"Cannot prepare pinned source: {name}")
                time.sleep(5)
        for name in ("s3prl", "s3prl/upstream", "s3prl/upstream/wavlm", "s3prl/utility"):
            init = directory / "source" / name / "__init__.py"
            if not init.exists():
                init.write_bytes(b"")
        source_check(directory / "source")
        for name, ident in (("wavlm_large.pt", PRETRAIN_ID), ("wavlm_large_finetune.pth", FINETUNE_ID)):
            path = directory / name
            if path.exists():
                if not weights_ready(path):
                    raise ValueError(f"Invalid existing WavLM weights: {path}")
                continue
            partial = path.with_suffix(path.suffix + ".part")
            for attempt in range(6):
                if not weights_ready(partial):
                    try:
                        gdown.download(id=ident, output=str(partial), quiet=False, resume=True)
                    except Exception as error:
                        print(f"WavLM transfer interrupted ({attempt+1}/6): {error}", flush=True)
                if weights_ready(partial):
                    partial.replace(path)
                    break
                if attempt == 5:
                    raise RuntimeError(f"Incomplete {name}; partial download retained; rerun the assets stage")
                time.sleep(10)
        atomic_json(directory / "assets.json", {
            "source": "Official F5-TTS SIM / Microsoft UniSpeech WavLM large, Fix pre-train=No",
            "s3prl_revision": S3_REVISION, "source_git_blobs": SOURCES,
            "google_drive_ids": {"pretrain": PRETRAIN_ID, "finetune": FINETUNE_ID},
            "weights": {n: digest_file(directory / n) for n in ("wavlm_large.pt", "wavlm_large_finetune.pth")}})
        print(f"Official WavLM SIM assets ready: {directory}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    prepare(parser.parse_args())
