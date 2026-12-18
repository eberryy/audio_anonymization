"""Prepare a paired LibriTTS train-clean-100 experiment (native 24 kHz)."""

import argparse
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import wave
from pathlib import Path, PurePosixPath

from prepare_f3va_asr import atomic_json, config_guard, digest_file, digest_json, file_identity, validate_archive


F5_REVISION = "e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac"
TRAIN_SPLIT = "train-clean-100"
COUNTS = {TRAIN_SPLIT: 33236, "dev-clean": 5736}
MD5 = {TRAIN_SPLIT: "4a8c202b78fe1bc0c47916a98f3a2ea8", "dev-clean": "0c3076c1e5245bb3f0af7d82087ee207"}
UTTERANCE = re.compile(r"[0-9]+_[0-9]+_[0-9]+_[0-9]+")


def read_records(root, split, expected=None):
    rows = []
    paths = sorted((root / split).glob("*/*/*.wav"))
    expected = COUNTS[split] if expected is None else expected
    if len(paths) != expected:
        raise ValueError(f"Incomplete LibriTTS {split}: {len(paths):,}/{expected:,} WAVs")
    for path in paths:
        if not UTTERANCE.fullmatch(path.stem) or path.stem.split("_")[:2] != [path.parent.parent.name, path.parent.name]:
            raise ValueError(f"Invalid LibriTTS path: {path}")
        text = path.with_suffix(".normalized.txt").read_text(encoding="utf-8").strip()
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (24000, 1, 2):
                raise ValueError(f"Expected 24k mono PCM16: {path}")
            frames = wav.getnframes()
        if not text or "\n" in text or frames <= 0:
            raise ValueError(f"Empty/multiline transcript or audio: {path}")
        rows.append({"id": path.stem, "speaker": path.parent.parent.name, "subset": split,
                     "audio": file_identity(path), "text": text, "frames": frames,
                     "duration": frames / 24000})
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate LibriTTS IDs")
    return rows


def fetch_archive(url, archive, checksum, attempts=8):
    """Compatible with old curl; failed downloads, including TLS 35, keep .part."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        validate_archive(archive, checksum)
        return
    partial = archive.with_suffix(archive.suffix + ".part")
    if partial.exists():
        try:
            validate_archive(partial, checksum)
        except ValueError:
            pass
        else:
            partial.replace(archive)
            return
    for attempt in range(attempts):
        result = subprocess.run(["curl", "-fL", "-C", "-", "--connect-timeout", "30",
                                 "--speed-limit", "1024", "--speed-time", "90",
                                 "-o", str(partial), url])
        if result.returncode == 0:
            validate_archive(partial, checksum)
            partial.replace(archive)
            return
        if attempt + 1 == attempts or result.returncode not in {5, 6, 7, 18, 28, 35, 52, 55, 56, 60, 92}:
            raise subprocess.CalledProcessError(result.returncode, result.args)
        print(f"curl failed ({result.returncode}); preserving {partial}; retry {attempt + 2}/{attempts}", flush=True)
        time.sleep(5)


def extract_split(archive, audio_root, split):
    """Stream a split into one stable layout, independent of the archive wrapper.

    OpenSLR archives may include a leading './', a LibriTTS directory, or
    start directly at the split. Do not pass an assumed member name to tar.
    """
    root = audio_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    prefix, files = None, 0
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as source:
        for member in source:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe archive member: {member.name}")
            if split not in name.parts:
                continue
            index = name.parts.index(split)
            found_prefix = name.parts[:index]
            if prefix is None:
                prefix = found_prefix
                print(f"Archive layout: {'/'.join(name.parts[:index+1])}/ -> {root / split}", flush=True)
            elif prefix != found_prefix:
                raise ValueError(f"Ambiguous split roots in {archive}: {member.name}")
            target = root.joinpath(*name.parts[index:])
            # Also refuse an existing destination symlink that escapes this root.
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"Archive destination escapes audio root: {target}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported archive link/special file: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".extracting")
            with source.extractfile(member) as incoming, temporary.open("wb") as output:
                shutil.copyfileobj(incoming, output, length=1024 * 1024)
            if temporary.stat().st_size != member.size:
                raise ValueError(f"Truncated archive member: {member.name}")
            os.utime(temporary, (member.mtime, member.mtime))
            temporary.replace(target)
            files += 1
            if files % 10000 == 0:
                print(f"Extracted {files:,} files from {split}", flush=True)
    if not files:
        raise ValueError(f"No files for {split} in {archive}; inspect archive member names")
    print(f"Extracted {files:,} files from {split}", flush=True)


def audio(args):
    for split, checksum in MD5.items():
        try:
            rows = read_records(args.audio_root, split)
        except (OSError, ValueError, wave.Error, EOFError):
            archive = args.archives / f"{split}.tar.gz"
            fetch_archive(f"{args.mirror.rstrip('/')}/{archive.name}", archive, checksum)
            extract_split(archive, args.audio_root, split)
            rows = read_records(args.audio_root, split)
        print(f"Ready {split}: {len(rows):,} utterances, {sum(r['duration'] for r in rows)/3600:.2f}h", flush=True)


def selection(args):
    train = read_records(args.audio_root, TRAIN_SPLIT)
    dev = read_records(args.audio_root, "dev-clean")
    if {r["speaker"] for r in train} & {r["speaker"] for r in dev}:
        raise ValueError("Train/dev speaker overlap")
    # Exactly the duration filter used by official prepare_libritts.py.
    selected = [r for r in train if 0.4 <= r["duration"] <= 30]
    if not selected:
        raise ValueError("Empty filtered training set")
    return selected, dev


def code_hashes(names):
    root = Path(__file__).resolve().parent
    return {name: digest_file(root / name) for name in names}


def features(args):
    from prepare_f3va_1024 import extract, prepare_models
    rows, _ = selection(args)
    config = {"schema": 1, "selection": digest_json(rows),
              "code": code_hashes(("prepare_f3va_tts.py", "prepare_f3va_1024.py"))}
    config_guard(args.feature_dir / "config.json", config)
    with exclusive(args.feature_dir / ".lock"):
        output = args.feature_dir / "features"
        output.mkdir(exist_ok=True)
        expected = {r["id"] for r in rows}
        if {p.stem for p in output.glob("*.npz")} - expected:
            raise ValueError("Unexpected feature IDs")
        pending = [r for r in rows if not (output / (r["id"] + ".npz")).is_file()]
        print(f"Features pending {len(pending):,}/{len(rows):,}", flush=True)
        if pending:
            prepare_models(args.root / "models")
            jobs = [dict(r, audio=str(Path(r["audio"]["path"]))) for r in pending]
            extract(jobs, args.audio_root, output, args.root / "models", log_every=100)
        # Validate every NPZ before advertising completion, including resumed files.
        from f3va_data import Features
        dataset = Features(output)
        for i in range(len(dataset)):
            dataset[i]
        atomic_json(args.feature_dir / "complete.json", {"count": len(rows), "config": digest_json(config)})


def exclusive(path):
    from contextlib import contextmanager
    import fcntl

    @contextmanager
    def locked():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
    return locked()


def wav_ready(path, frames):
    try:
        with wave.open(str(path), "rb") as wav:
            return ((wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) ==
                    (24000, 1, 2, frames) and len(wav.readframes(frames)) == frames * 2)
    except (OSError, EOFError, wave.Error):
        return False


def export(args):
    import importlib.metadata
    import torch
    from vocos import Vocos
    from f3va_data import Features, collate_acoustic
    from f3va_models import AcousticFlow, SpeakerFlow, integrate
    from f3va_training import setup_device
    from render_f3va import load_model, utterance_rng

    rows, _ = selection(args)
    feature_config = json.loads((args.feature_dir / "config.json").read_text())
    complete = json.loads((args.feature_dir / "complete.json").read_text())
    if feature_config["selection"] != digest_json(rows) or complete != {
            "count": len(rows), "config": digest_json(feature_config)}:
        raise ValueError("Feature selection changed or incomplete")
    for row in rows:
        row["features"] = file_identity(args.feature_dir / "features" / f"{row['id']}.npz")
    config = {"schema": 1, "selection": digest_json(rows), "sample_rate": 24000,
              "dit_sha256": digest_file(args.dit), "speaker_sha256": digest_file(args.speaker),
              "steps": 16, "weight": -0.5, "seed": 2026, "precision": "fp32",
              "vocos": "charactr/vocos-mel-24khz", "vocos_revision": "e7e2fcf",
              "features_config": digest_json(feature_config),
              "code": code_hashes(("prepare_f3va_tts.py", "f3va_data.py", "f3va_models.py", "f3va_training.py", "render_f3va.py")),
              "packages": {p: importlib.metadata.version(p) for p in ("torch", "torchaudio", "vocos", "numpy")}}
    config_guard(args.export_dir / "export.json", config)
    with exclusive(args.export_dir / ".lock"):
        atomic_json(args.export_dir / "selection.json", rows)
        pending = [r for r in rows if not wav_ready(args.export_dir / "wav" / f"{r['id']}.wav", r["frames"])]
        print(f"Anonymized WAVs pending {len(pending):,}/{len(rows):,}", flush=True)
        if pending:
            device = setup_device("cuda", "fp32")
            model = load_model(args.dit, "dit", AcousticFlow, device)
            speaker = load_model(args.speaker, "speaker", SpeakerFlow, device)
            vocoder = Vocos.from_pretrained(config["vocos"], revision=config["vocos_revision"]).to(device).eval()
            dataset = Features(args.feature_dir / "features")
            dataset.paths = [Path(r["features"]["path"]) for r in pending]
            started = time.monotonic()
            with torch.inference_mode():
                for i, row in enumerate(pending):
                    batch = collate_acoustic([dataset[i]]).to(device)
                    replacement = speaker.anonymize(batch.speaker, -0.5, 16, utterance_rng(device, 2026, row["id"], "speaker"))
                    initial = torch.randn(batch.mel.shape, device=device, generator=utterance_rng(device, 2026, row["id"], "mel"))
                    encoded, mask, _, _, _ = model.encode(batch)
                    def velocity(noisy, t):
                        return model.velocity(noisy, t, encoded, replacement, mask)
                    mel = integrate(velocity, initial, 0, 1, 16)
                    generated = vocoder.decode(mel.transpose(1, 2)).flatten().float()
                    frames = row["frames"]
                    if not generated.numel() or not torch.isfinite(generated).all():
                        raise FloatingPointError(f"Invalid generated audio: {row['id']}")
                    if abs(generated.numel() - frames) > 960:
                        raise ValueError(f"Duration mismatch >40ms: {row['id']}")
                    generated = torch.nn.functional.pad(generated[:frames], (0, max(0, frames - generated.numel())))
                    pcm = (generated.clamp(-1, 1) * 32767).round().cpu().numpy().astype("<i2")
                    output = args.export_dir / "wav" / f"{row['id']}.wav"
                    output.parent.mkdir(parents=True, exist_ok=True)
                    temporary = output.with_suffix(".wav.tmp")
                    with wave.open(str(temporary), "wb") as wav:
                        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                        wav.writeframes(pcm.tobytes())
                    temporary.replace(output)
                    if i < 10 or (i + 1) % 100 == 0 or i + 1 == len(pending):
                        elapsed = time.monotonic() - started
                        print(f"Exported {i+1:,}/{len(pending):,}; elapsed={elapsed:.0f}s ETA={elapsed/(i+1)*(len(pending)-i-1)/3600:.2f}h", flush=True)
        if not all(wav_ready(args.export_dir / "wav" / f"{r['id']}.wav", r["frames"]) for r in rows):
            raise ValueError("Incomplete anonymous export")
        atomic_json(args.export_dir / "complete.json", {"count": len(rows), "config": digest_json(config)})


def paired_rows(rows, export_dir):
    originals, anonymous = [], []
    for row in rows:
        target = export_dir / "wav" / f"{row['id']}.wav"
        if not wav_ready(Path(row["audio"]["path"]), row["frames"]) or not wav_ready(target, row["frames"]):
            raise ValueError(f"Missing/truncated/length-mismatched audio: {row['id']}")
        common = {"id": row["id"], "text": row["text"], "duration": row["duration"]}
        originals.append(dict(common, audio_path=row["audio"]["path"]))
        anonymous.append(dict(common, audio_path=str(target.resolve())))
    return originals, anonymous


def prepare(args):
    from datasets.arrow_writer import ArrowWriter
    rows, dev = selection(args)
    exported = json.loads((args.export_dir / "export.json").read_text())
    complete = json.loads((args.export_dir / "complete.json").read_text())
    if complete != {"count": len(rows), "config": digest_json(exported)}:
        raise ValueError("Incomplete anonymous export")
    saved = json.loads((args.export_dir / "selection.json").read_text())
    if [{k: v for k, v in r.items() if k != "features"} for r in saved] != rows:
        raise ValueError("Current original data differs from anonymous selection")
    originals, anonymous = paired_rows(rows, args.export_dir)
    vocab = sorted({c for row in rows for c in row["text"]} | {" "})
    if vocab[0] != " ":
        raise ValueError("Official tokenizer requires space at index 0")
    config = {"schema": 1, "f5_revision": F5_REVISION, "selection": digest_json(rows),
              "dev_selection": digest_json(dev), "export": digest_json(exported),
              "code": code_hashes(("prepare_f3va_tts.py",)), "filter_seconds": [0.4, 30]}
    config_guard(args.data_dir / "config.json", config)
    with exclusive(args.data_dir / ".lock"):
        for variant, records in (("original", originals), ("anonymized", anonymous)):
            output = args.data_dir / variant
            output.mkdir(exist_ok=True)
            temporary = output / "raw.arrow.tmp"
            with ArrowWriter(path=str(temporary)) as writer:
                for row in records:
                    writer.write(row)
                writer.finalize()
            temporary.replace(output / "raw.arrow")
            atomic_json(output / "duration.json", {"duration": [r["duration"] for r in rows]})
        (args.data_dir / "vocab.txt").write_text("".join(c + "\n" for c in vocab), encoding="utf-8")
        atomic_json(args.data_dir / "dev.json", [r for r in dev if 0.4 <= r["duration"] <= 30])
        atomic_json(args.data_dir / "selection.json", rows)
        manifest = {"count": len(rows), "hours": sum(r["duration"] for r in rows)/3600,
                    "config": digest_json(config), "vocab": digest_file(args.data_dir / "vocab.txt"),
                    "audio_root": str(args.audio_root), "export_dir": str(args.export_dir),
                    "audio_identities": digest_json([
                        [r["id"], file_identity(Path(r["audio"]["path"])),
                         file_identity(args.export_dir / "wav" / f"{r['id']}.wav")] for r in rows]),
                    "files": {f"{v}/{n}": digest_file(args.data_dir / v / n)
                              for v in ("original", "anonymized") for n in ("raw.arrow", "duration.json")} |
                             {n: digest_file(args.data_dir / n) for n in ("dev.json", "selection.json")}}
        atomic_json(args.data_dir / "complete.json", manifest)
        print(json.dumps(manifest, indent=2), flush=True)
        print(f"TTS paired data ready: {args.data_dir}", flush=True)


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audio", "features", "export", "prepare"))
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ROOT", "/data/liaolinghan/audio_anonymization")))
    parser.add_argument("--mirror", default="https://openslr.magicdatatech.com/resources/60")
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--dit", type=Path)
    parser.add_argument("--speaker", type=Path)
    return parser


def main():
    args = parser().parse_args()
    args.root = args.root.resolve()
    defaults = {"audio_root": "datasets/LibriTTS", "archives": "datasets/libritts-archives",
                "feature_dir": "datasets/f3-libritts100", "export_dir": "datasets/tts100-anonymized",
                "data_dir": "datasets/tts100-f5", "dit": "runs/dit-600-joint-vq-500k/best.pt",
                "speaker": "runs/speaker-600-epochs2000/best.pt"}
    for name, relative in defaults.items():
        setattr(args, name, (getattr(args, name) or args.root / relative).resolve())
    globals()[args.action](args)


if __name__ == "__main__":
    main()
