"""Export the evaluated Table III models on the lab host, then resume via OpenSSH."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = "/data/liaolinghan/audio_anonymization"
REMOTE = ROOT + "/delivery/downstream-v1"
PYTHON = "/data/liaolinghan/envs/f3va/bin/python"
NAMES = ("original", "f3va", "seca", "f3va_seca")
ASR_BASE = {
    "original": ("asr100-continued.GPH0Sp/continue", "asr100-original-eval.W4lCkm"),
    "f3va": ("asr100-anonymized.M9tO87/train", "asr100-anonymized-eval.byOEQx"),
}
ASR_REPORTS = {"seca": "asr100-seca-eval.63wp1xv1", "f3va_seca": "asr100-f3va-seca-eval.EVFh5J"}
OPTIONS = ["-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=6"]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matches(path, spec):
    return path.is_file() and path.stat().st_size == spec["bytes"] and digest(path) == spec["sha256"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def asr_source(root, name):
    runs = root / "runs"
    if name in ASR_BASE:
        train, evaluation = ASR_BASE[name]
        source = runs / train / "best-valid-exact.pt"
        aliases = list((runs / evaluation).glob("epoch-*.pt"))
        for alias in aliases:
            check(alias.resolve() == source.resolve() or digest(alias) == digest(source),
                  f"Evaluation checkpoint differs from {source}: {alias}")
        expected = None
    else:
        cfg = read(runs / ASR_REPORTS[name] / "wer/wer.json")["config"]
        check(cfg["condition"] == name and cfg["avg"] == 1 and not cfg["use_averaged_model"],
              f"Unexpected ASR evaluation for {name}")
        source = Path(cfg["checkpoint"])
        expected = cfg["sha256"]
    check(source.name == "best-valid-exact.pt" and source.resolve().is_relative_to(runs.resolve()),
          f"Unexpected ASR path: {source}")
    training = read(source.parent / "diagnostic.json")
    check(training.get("variant", "original") == ("anonymized" if name == "f3va" else "original"),
          f"Unexpected ASR training variant: {source}")
    bpe = Path(training["data_dir"]) / "lang_bpe_500/bpe.model"
    check(digest(bpe) == training["bpe_sha256"], f"Changed BPE: {bpe}")
    if name in ASR_REPORTS:
        check(cfg["bpe"] == training["bpe_sha256"], f"Different evaluation BPE: {name}")
    return source, expected, bpe, training["icefall_revision"]


def extract(source, task, target):
    import torch
    from torch.torch_version import TorchVersion
    # icefall also serializes recipe paths and version metadata.
    with torch.serialization.safe_globals([type(source), TorchVersion, argparse.Namespace]):
        saved = torch.load(source, map_location="cpu", weights_only=True)
    if task == "asr":
        state = saved["model"]
        params = {k: v for k, v in saved.items()
                  if type(v) in (int, float, str, bool) and not k.endswith(("_dir", "_path", "_model"))
                  and "/" not in str(v) and str(v) not in ("inf", "-inf", "nan")}
        for key in ("vocab_size", "blank_id", "batch_idx_train"):
            check(key in params, f"Missing icefall parameter {key}")
    else:
        check(int(saved["update"]) == 200000, f"Wrong TTS checkpoint: {source}")
        params = {"update": 200000}
        state = {}
        for k, v in saved["ema_model_state_dict"].items():
            if k in ("step", "initted"):
                continue
            check(k.startswith("ema_model."), f"Unexpected EMA key: {k}")
            key = k.removeprefix("ema_model.")
            if key not in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
                state[key] = v
    del saved
    check(state and all(isinstance(v, torch.Tensor) for v in state.values()), f"Invalid weights: {source}")
    torch.save(dict(state), target)
    return params


def export(root, out):
    import fcntl
    os.umask(0o077)
    runs = root / "runs"
    full = runs / "tts100-full-eval-200k"
    plan = read(full / "plan.json")
    check(plan["update"] == 200000 and set(plan["models"]) == set(NAMES), "Unexpected TTS plan")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".export.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = out / "manifest.json"
    old = read(manifest) if manifest.exists() else {}
    files, models = {}, {}

    def include(path, name):
        info = {"sha256": digest(path), "bytes": path.stat().st_size}
        if name in files:
            check(info == files[name], f"Conflicting shared asset: {name}")
            return
        tmp = out / (name + ".tmp")
        shutil.copyfile(path, tmp)
        check(matches(tmp, info), f"Asset changed during export: {name}")
        tmp.replace(out / name)
        files[name] = info

    for task in ("asr", "tts"):
        for name in NAMES:
            key = f"{task}-{name}"
            if task == "asr":
                source, expected, vocab, revision = asr_source(root, name)
                vocab_name = "bpe-" + digest(vocab)[:16] + ".model"
                meta = dict(icefall_revision=revision, beam=4, decoding_method="modified_beam_search")
            else:
                spec = plan["models"][name]
                source, expected = Path(spec["checkpoint"]), spec["sha256"]
                check(source.resolve().is_relative_to(runs.resolve()), f"Unexpected TTS path: {source}")
                vocab = Path(spec["data"]) / "vocab.txt"
                check(digest(vocab) == read(vocab.parent / "complete.json")["vocab"], "Changed TTS vocab")
                vocab_name = "vocab.txt"
                cfg = spec["training_config"]
                meta = {k: cfg[k] for k in ("arch", "mel", "vocab_size", "f5_revision")}
                generated = read(full / name / "generated.json")
                check(generated["checkpoint_sha256"] == expected, f"Changed TTS selection: {name}")
                meta["vocos"] = generated["vocos"]
                meta["generation"] = plan["generation"]
                for part in ("config.yaml", "pytorch_model.bin"):
                    required = meta["vocos"]["files"][part]
                    dest = "vocos-" + part
                    if dest not in files:
                        snapshots = root / "cache/seca-hf/hub/models--charactr--vocos-mel-24khz/snapshots"
                        paths = [root / "delivery/runtime/seca/models/vocos" / part,
                                 *snapshots.glob("*/" + part)]
                        found = next((p for p in paths if p.is_file() and digest(p) == required), None)
                        check(found is not None, f"Missing evaluated Vocos {part}")
                        include(found, dest)
                    check(files[dest]["sha256"] == required, "Vocos differs across TTS conditions")
            include(vocab, vocab_name)
            print(f"{key}: {source}", file=sys.stderr, flush=True)
            sha = digest(source)
            check(expected is None or sha == expected, f"Checkpoint changed after evaluation: {source}")
            filename = key + ".pt"
            target = out / filename
            cached = old.get("models", {}).get(key, {})
            if cached.get("source_sha256") == sha and matches(target, old["files"][filename]):
                params = cached["params"]
            else:
                tmp = out / (filename + ".tmp")
                params = extract(source, task, tmp)
                tmp.replace(target)
            files[filename] = {"sha256": digest(target), "bytes": target.stat().st_size}
            models[key] = dict(meta, file=filename, vocab=vocab_name, params=params, source_sha256=sha)
    doc = dict(schema=1, files=files, models=models)
    temp = out / "manifest.json.tmp"
    temp.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(manifest)
    print("DOWNSTREAM " + json.dumps(doc), flush=True)


def receive(host, out, doc):
    models, files = doc["models"], doc["files"]
    expected = {task + "-" + name for task in ("asr", "tts") for name in NAMES}
    check(set(models) == expected and doc["schema"] == 1, "Incomplete downstream model list")
    allowed = {key + ".pt" for key in expected} | {"vocab.txt", "vocos-config.yaml", "vocos-pytorch_model.bin"}
    for key, model in models.items():
        check(model["file"] == key + ".pt", f"Invalid filename for {key}")
        if key.startswith("asr-"):
            check(re.fullmatch(r"bpe-[0-9a-f]{16}\.model", model["vocab"]), "Invalid ASR vocabulary")
            allowed.add(model["vocab"])
        else:
            check(model["vocab"] == "vocab.txt" and model["params"]["update"] == 200000, "Wrong TTS model")
    check(set(files) == allowed, "Unexpected downstream asset list")
    out.mkdir(parents=True, exist_ok=True)
    commands, pending = [], {}
    for name, spec in files.items():
        check(re.fullmatch("[0-9a-f]{64}", spec["sha256"]) and spec["bytes"] > 0, "Invalid file metadata")
        path = out / name
        if matches(path, spec):
            print("Verified", name)
            continue
        tmp = out / (name + "." + spec["sha256"][:16] + ".part")
        check(not tmp.is_symlink(), f"Refusing symlink: {tmp}")
        if name.startswith("vocos-"):
            local = out.parent / "runtime/seca/models/vocos" / name.removeprefix("vocos-")
            if matches(local, spec):
                shutil.copyfile(local, tmp)
        if not matches(tmp, spec):
            resume = tmp.exists() and tmp.stat().st_size < spec["bytes"]
            commands.append(f"{'reget' if resume else 'get'} {REMOTE}/{name} {tmp.name}")
        pending[name] = tmp
    if commands:
        print(f"Fetching {len(commands)} files via SFTP. Run again to resume.", flush=True)
        result = subprocess.run(["sftp", *OPTIONS, host], cwd=out,
                                input=("\n".join(commands) + "\nbye\n").encode("ascii"))
        if result.returncode:
            print("SFTP disconnected. Checking completed files.", file=sys.stderr)
    missing = []
    for name, tmp in pending.items():
        if matches(tmp, files[name]):
            tmp.replace(out / name)
            print("Verified", name)
        else:
            missing.append(name)
    check(not missing, f"Rerun to resume or repair: {missing}")
    temp = out / "manifest.json.tmp"
    temp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(out / "manifest.json")
    size = sum(f["bytes"] for f in files.values()) / 2**30
    print(f"Verified 4 ASR + 4 TTS models and vocabularies, {size:.2f} GiB: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="SSH alias for the lab host, or --export on that host", nargs="?")
    parser.add_argument("--export", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.export:
        export(Path(ROOT), Path(REMOTE))
        return
    if not args.host or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", args.host):
        parser.error("Give the SSH alias you use to connect to the training server")
    script = Path(__file__).resolve()
    remote = (f"env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
              f"HF_HUB_OFFLINE=1 {PYTHON} -u - --export")
    print("Exporting CPU state dictionaries on", args.host, flush=True)
    result = subprocess.run(["ssh", "-T", *OPTIONS, args.host, remote],
                            input=script.read_bytes(), stdout=subprocess.PIPE, check=True)
    report = next((line for line in result.stdout.splitlines() if line.startswith(b"DOWNSTREAM ")), None)
    check(report, "Remote export did not return a manifest")
    receive(args.host, script.parents[1] / "assets/downstream", json.loads(report.split(b" ", 1)[1]))


if __name__ == "__main__":
    main()
