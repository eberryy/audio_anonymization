"""Download the official F5-TTS WavLM SIM assets without changing training environments."""
import argparse
import hashlib
import json
import os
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
WEIGHTS = {
    "wavlm_large.pt": {
        "repo": "s3prl/converted_ckpts", "revision": "7bc66ae", "bytes": 1261965425,
        "sha256": "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f"},
    "wavlm_large_finetune.pth": {
        "repo": "bezzam/wavlm_large_finetune_seed_tts_eval", "revision": "f127f69", "bytes": 1301926579,
        "sha256": "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"},
}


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
    if not path.is_file() or path.stat().st_size < minimum_bytes:
        return False
    try:
        # A complete pinned file is valid regardless of Torch serialization age.
        spec = WEIGHTS.get(path.name.removesuffix(".part"))
        if spec and matches_download(path, spec):
            return True
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                return any(n.endswith("/data.pkl") for n in archive.namelist()) and archive.testzip() is None
        # Preserve valid manually supplied/old Google Drive checkpoints too.
        # Never deserialize an HTML error page or a random partial payload.
        with path.open("rb") as stream:
            if stream.read(1) != b"\x80":
                return False
        import torch
        value = torch.load(path, map_location="cpu", weights_only=True)
        return isinstance(value, dict) and isinstance(value.get("model"), dict) and bool(value["model"])
    except Exception:
        return False


def matches_download(path, spec):
    return path.is_file() and path.stat().st_size == spec["bytes"] and digest_file(path) == spec["sha256"]


def preserve_bad(path):
    backup = path.with_name(path.name + f".invalid-{time.time_ns()}")
    path.replace(backup)
    print(f"Preserved invalid full transfer: {backup}", flush=True)


def fetch_weight(directory, name, spec, endpoint, attempts=8):
    path = directory / name
    if path.exists():
        if not weights_ready(path):
            raise ValueError(f"Invalid existing WavLM weights: {path}; retained for inspection")
        return {"status": "existing", "sha256": digest_file(path)}
    old_partial = path.with_suffix(path.suffix + ".part")
    if weights_ready(old_partial):
        old_partial.replace(path)
        return {"status": "recovered_previous_download", "sha256": digest_file(path)}
    # Do not append an HF asset onto an unverified old Google Drive stream.
    partial = directory / (name + ".hf.part")
    endpoints = list(dict.fromkeys((endpoint.rstrip("/"), "https://huggingface.co")))
    for attempt in range(attempts):
        if matches_download(partial, spec):
            partial.replace(path)
            return {"status": "downloaded", **spec}
        if partial.exists() and partial.stat().st_size >= spec["bytes"]:
            preserve_bad(partial)
        base = endpoints[attempt % len(endpoints)]
        url = f"{base}/{spec['repo']}/resolve/{spec['revision']}/{name}?download=true"
        print(f"WavLM {name}: attempt {attempt+1}/{attempts}, {base}; SHA256 pinned", flush=True)
        result = subprocess.run(["curl", "-fL", "-C", "-", "--connect-timeout", "30",
                                 "--speed-limit", "1024", "--speed-time", "300", "-o", str(partial), url])
        if matches_download(partial, spec):
            partial.replace(path)
            return {"status": "downloaded", "url": url, **spec}
        if partial.exists() and (result.returncode == 0 or partial.stat().st_size >= spec["bytes"]):
            preserve_bad(partial)
        if attempt+1 < attempts:
            time.sleep(10)
    raise RuntimeError(f"Incomplete {name}; resumable HF partial: {partial}; old Google Drive files retained; rerun assets")


def prepare(args):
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
        downloads = {name: fetch_weight(directory, name, spec, args.endpoint) for name, spec in WEIGHTS.items()}
        metadata = {
            "source": "Official F5-TTS SIM / Microsoft UniSpeech WavLM large, Fix pre-train=No",
            "s3prl_revision": S3_REVISION, "source_git_blobs": SOURCES,
            "google_drive_ids": {"pretrain": PRETRAIN_ID, "finetune": FINETUNE_ID},
            "downloads": downloads,
            "weights": {n: digest_file(directory / n) for n in WEIGHTS}}
        manifest = directory / "assets.json"
        if manifest.exists():
            old = json.loads(manifest.read_text(encoding="utf-8"))
            if any(old[k] != metadata[k] for k in ("weights", "s3prl_revision", "source_git_blobs")):
                raise ValueError("Existing asset identity changed; use a new asset directory")
            # Preserve identities consumed by a previous completed SECS run.
        else:
            atomic_json(manifest, metadata)
        print(f"Official WavLM SIM assets ready: {directory}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    prepare(parser.parse_args())
