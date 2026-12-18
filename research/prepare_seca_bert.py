"""Prepare the pinned BERT snapshot via resumable curl, without Hub HEAD metadata."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from prepare_f3va_asr import atomic_json, digest_file
from prepare_f3va_tts import exclusive


MODEL = "google-bert/bert-base-uncased"
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors")
# Published SHA256 on the official model's pinned file page, not the Xet chunk hash:
# https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/model.safetensors
WEIGHTS_SHA256 = "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3"
SPECIAL = {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "[MASK]": 103}
# Git blob ID exposed by the official pinned resolve URL's ETag. Check the
# actual bytes instead of assuming a particular tokenizers serialization schema.
# https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json
TOKENIZER_BLOB_SHA1 = "949a6f013d67eb8a5b4b5b46026217b888021b88"


def git_blob_sha1(path):
    body = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(body)).encode("ascii") + b"\0" + body).hexdigest()


def verify_file(path, name, weights_sha256=WEIGHTS_SHA256):
    if name == "tokenizer.json":
        actual = git_blob_sha1(path)
        if actual != TOKENIZER_BLOB_SHA1:
            raise ValueError(f"BERT tokenizer Git blob mismatch: expected {TOKENIZER_BLOB_SHA1}, got {actual}")
        return
    if name == "model.safetensors":
        if digest_file(path) != weights_sha256:
            raise ValueError("BERT model SHA256 differs from the pinned official weights")
        return
    if name == "vocab.txt":
        vocab = path.read_text(encoding="utf-8").splitlines()
        if len(vocab) != 30522 or len(set(vocab)) != 30522 or any(vocab[i] != token for token, i in SPECIAL.items()):
            raise ValueError("Wrong/truncated bert-base-uncased vocabulary")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a BERT JSON object: {name}")
    if name == "config.json":
        expected = {"model_type": "bert", "hidden_size": 768, "num_hidden_layers": 12,
                    "num_attention_heads": 12, "vocab_size": 30522}
        if any(value.get(k) != v for k, v in expected.items()):
            raise ValueError("Wrong/truncated bert-base-uncased configuration")
    elif name == "tokenizer_config.json":
        if value.get("do_lower_case") is not True or value.get("model_max_length") != 512:
            raise ValueError("Wrong uncased BERT tokenizer configuration")
    else:
        raise ValueError(f"Unexpected BERT file: {name}")


def is_valid(path, name, weights_sha256=WEIGHTS_SHA256):
    try:
        verify_file(path, name, weights_sha256)
        return True
    except (OSError, ValueError, KeyError, IndexError, UnicodeError):
        return False


def validation_error(path, name, weights_sha256=WEIGHTS_SHA256):
    try:
        verify_file(path, name, weights_sha256)
    except (OSError, ValueError, KeyError, IndexError, UnicodeError) as error:
        return str(error)
    return None


def fetch_file(path, name, endpoint, attempts=8, weights_sha256=WEIGHTS_SHA256):
    """Keep .part on TLS/connection failure; verify before promoting or accepting 416."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_valid(path, name, weights_sha256):
        print(f"BERT cache hit: {name}", flush=True)
        return
    if path.exists() or path.is_symlink():
        path.replace(path.with_name(path.name + f".invalid-{time.time_ns()}"))
    partial = path.with_name(path.name + ".curl.part")
    if partial.is_symlink():
        raise ValueError("Refuse to write a partial download through a symlink")
    # The previous schema check could quarantine a correct official tokenizer.
    # Recheck retained candidates before making another request; leave invalid
    # candidates and any unrelated incomplete download untouched.
    candidates = sorted(path.parent.glob(path.name + ".invalid-*"))
    candidates += sorted(path.parent.glob(partial.name + ".invalid-*"))
    for candidate in candidates:
        if not candidate.is_symlink() and is_valid(candidate, name, weights_sha256):
            candidate.replace(path)
            print(f"BERT recovered retained file: {name}", flush=True)
            return
    if name == "model.safetensors" and not partial.exists():
        # Preserve and reuse Hub's previous incomplete download if it has one.
        blobs = path.parents[2] / "blobs"
        for candidate in (blobs / weights_sha256, blobs / (weights_sha256 + ".incomplete")):
            if candidate.is_file():
                shutil.copyfile(candidate, partial)
                print("Reusing existing BERT Hub blob/partial", flush=True)
                break
    for attempt in range(attempts):
        if is_valid(partial, name, weights_sha256):
            partial.replace(path)
            print(f"BERT verified: {name}", flush=True)
            return
        url = (f"{endpoint.rstrip('/')}/{MODEL}/resolve/{REVISION}/{name}"
               f"?download=true&nocache={time.time_ns()}")
        print(f"BERT curl {name}, attempt {attempt+1}/{attempts}; pinned revision {REVISION}", flush=True)
        result = subprocess.run(["curl", "-fL", "-C", "-", "--connect-timeout", "30",
                                 "--speed-limit", "1024", "--speed-time", "300",
                                 "-o", str(partial), url])
        error = validation_error(partial, name, weights_sha256)
        if error is None:
            partial.replace(path)
            print(f"BERT verified: {name}", flush=True)
            return
        if result.returncode == 0:
            print(f"BERT validation failed: {name}: {error}", flush=True)
            # A complete but invalid response must not be resumed into the valid object.
            if partial.exists():
                partial.replace(partial.with_name(partial.name + f".invalid-{time.time_ns()}"))
        if attempt + 1 == attempts or result.returncode not in {0, 5, 6, 7, 18, 22, 28, 33, 35, 52, 55, 56, 60, 92}:
            raise RuntimeError(f"Cannot prepare {name}; curl={result.returncode}; validation={error}; partial files retained under {path.parent}")
        time.sleep(5)


def prepare(cache_dir, endpoint):
    repository = cache_dir / "models--google-bert--bert-base-uncased"
    snapshot = repository / "snapshots" / REVISION
    with exclusive(repository / ".seca-bert-curl.lock"):
        for name in FILES:
            fetch_file(snapshot / name, name, endpoint)
        vocab = (snapshot / "vocab.txt").read_text(encoding="utf-8").splitlines()
        fast = json.loads((snapshot / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
        if fast != {word: index for index, word in enumerate(vocab)}:
            raise ValueError("Fast tokenizer and vocab.txt mappings differ")
        atomic_json(repository / "seca-curl-verified.json", {"model": MODEL, "revision": REVISION,
            "endpoint": endpoint, "weights_sha256": WEIGHTS_SHA256,
            "tokenizer_git_blob_sha1": TOKENIZER_BLOB_SHA1,
            "small_file_validation": "Pinned tokenizer Git blob, BERT model dimensions and exact tokenizer-vocabulary mapping consistency",
            "files": {name: digest_file(snapshot / name) for name in FILES}})
    print(f"Pinned BERT snapshot ready: {snapshot}", flush=True)
    return snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, help="HF Hub cache root (same environment as C-EER)")
    p.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    args = p.parse_args()
    if args.cache_dir is None:
        from huggingface_hub.constants import HF_HUB_CACHE
        args.cache_dir = Path(HF_HUB_CACHE)
    if not args.endpoint.startswith("https://"):
        p.error("Use an HTTPS model endpoint")
    prepare(args.cache_dir.resolve(), args.endpoint)


if __name__ == "__main__":
    main()
