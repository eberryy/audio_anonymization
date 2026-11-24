"""Prepare a paired LibriSpeech-100 downstream ASR experiment (not Table III 960h)."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import wave
from pathlib import Path


ICEFALL_REVISION = "ed16de9534d79252cac51f1729fdcee5699e9758"
COUNTS = {"train-clean-100": 28539, "dev-clean": 2703, "dev-other": 2864,
          "test-clean": 2620, "test-other": 2939}
ARCHIVE_MD5 = {"train-clean-100": "2a93770f6d5c6c964bc36631d331a522",
               "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
               "dev-other": "c8d0bcc9cca99d4f8b62fcc847357931",
               "test-clean": "32fa31d27d2e1cad72775fee3f4849a9",
               "test-other": "fb5a50374b501bb3bac4815ee91d3135"}
EVAL_SPLITS = tuple(name for name in COUNTS if name != "train-clean-100")


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def config_guard(path, config):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Configuration changed; choose a new output directory: {path.parent}")
    else:
        if path.parent.exists() and any(path.parent.iterdir()):
            raise ValueError(f"Untracked output directory; choose an empty directory: {path.parent}")
        atomic_json(path, config)


def file_identity(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def read_records(audio_root, split, expected=None):
    rows, seen = [], set()
    for transcript in sorted((audio_root / split).glob("*/*/*.trans.txt")):
        for line in transcript.read_text(encoding="utf-8").splitlines():
            uid, text = line.split(maxsplit=1)
            parts = uid.split("-")
            if (len(parts) != 3 or not all(part.isdigit() for part in parts)
                    or parts[:2] != [transcript.parent.parent.name, transcript.parent.name]
                    or uid in seen):
                raise ValueError(f"Invalid/duplicate utterance {uid} in {transcript}")
            audio = transcript.parent / f"{uid}.flac"
            if not audio.is_file():
                raise FileNotFoundError(audio)
            seen.add(uid)
            rows.append({"id": uid, "text": text, "speaker": parts[0],
                         "audio": file_identity(audio)})
    if not rows or (expected is not None and len(rows) != expected):
        raise ValueError(f"Incomplete {split}: {len(rows)} utterances, expected {expected}")
    if {path.stem for path in (audio_root / split).glob("*/*/*.flac")} != seen:
        raise ValueError(f"Audio/transcript ID mismatch in {split}")
    return sorted(rows, key=lambda row: row["id"])


def prepare_audio(args):
    for split, count in COUNTS.items():
        try:
            read_records(args.audio_root, split, count)
            print(f"Present: {split}", flush=True)
            continue
        except (OSError, ValueError):
            pass
        archive = args.archives / f"{split}.tar.gz"
        args.archives.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            partial = archive.with_suffix(archive.suffix + ".part")
            for attempt in range(5):
                result = subprocess.run(["curl", "-fL", "-C", "-", "--connect-timeout", "30",
                                         "--speed-limit", "1024", "--speed-time", "90",
                                         "-o", str(partial), f"{args.mirror.rstrip('/')}/{archive.name}"])
                if result.returncode == 0:
                    break
                if attempt == 4:
                    raise subprocess.CalledProcessError(result.returncode, result.args)
                print(f"curl failed ({result.returncode}); retrying, keeping partial file", flush=True)
                time.sleep(5)
            validate_archive(partial, ARCHIVE_MD5[split])
            partial.replace(archive)
        validate_archive(archive, ARCHIVE_MD5[split])
        args.audio_root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(args.audio_root),
                        "--strip-components=1", f"LibriSpeech/{split}"], check=True)
        read_records(args.audio_root, split, count)
        print(f"Ready: {split}", flush=True)


def validate_archive(path, expected):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"OpenSLR MD5 mismatch: {path}; move corrupt file aside before retrying")


def feature_paths(directory, records):
    paths = {}
    for path in directory.rglob("*.npz"):
        if path.stem in paths:
            raise ValueError(f"Duplicate feature ID: {path.stem}")
        paths[path.stem] = path.resolve()
    missing = {row["id"] for row in records} - paths.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} features, e.g. {sorted(missing)[:3]}")
    return [paths[row["id"]] for row in records]


def wav_ready(path, frames=None):
    try:
        with wave.open(str(path), "rb") as audio:
            return (audio.getnchannels() == 1 and audio.getsampwidth() == 2
                    and audio.getframerate() == 16000 and audio.getnframes() > 0
                    and (frames is None or audio.getnframes() == frames)
                    and len(audio.readframes(audio.getnframes())) == audio.getnframes() * 2)
    except (OSError, EOFError, wave.Error):
        return False


def export(args):
    import importlib.metadata
    import soundfile as sf
    import torch
    import torchaudio
    from vocos import Vocos
    from f3va_data import Features, collate_acoustic
    from f3va_models import AcousticFlow, SpeakerFlow, integrate
    from f3va_training import setup_device
    from render_f3va import load_model, utterance_rng

    rows = read_records(args.audio_root, "train-clean-100", COUNTS["train-clean-100"])
    paths = feature_paths(args.features, rows)
    for row, path in zip(rows, paths):
        row["features"] = file_identity(path)
    code_root = Path(__file__).resolve().parent
    config = {"schema": 1, "split": "train-clean-100", "count": len(rows),
              "selection_sha256": digest_json(rows),
              "dit": {"path": str(args.dit), "sha256": digest_file(args.dit)},
              "speaker": {"path": str(args.speaker), "sha256": digest_file(args.speaker)},
              "steps": args.steps, "weight": args.weight, "seed": args.seed,
              "precision": "fp32", "sample_rate": 16000,
              "vocos_model": "charactr/vocos-mel-24khz", "vocos_revision": "e7e2fcf",
              "length_policy": "resample to 16k then pad/crop at most 40ms to source length",
              "code": {name: digest_file(code_root / name) for name in
                       ("prepare_f3va_asr.py", "f3va_data.py", "f3va_models.py",
                        "f3va_training.py", "render_f3va.py")},
              "packages": {name: importlib.metadata.version(name) for name in
                           ("torch", "torchaudio", "vocos", "numpy", "soundfile")}}
    config_guard(args.out_dir / "export.json", config)
    # flock is released automatically even if tmux/process is killed.
    import fcntl
    with (args.out_dir / ".export.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(args.out_dir / "selection.json", rows)
        dataset = Features(args.features)
        dataset.paths = paths
        pending = []
        for index, row in enumerate(rows):
            info = sf.info(row["audio"]["path"])
            if info.samplerate != 16000 or info.channels != 1:
                raise ValueError(f"Expected original 16k mono audio: {row['id']}")
            row["frames"] = info.frames
            output = args.out_dir / "wav" / f"{row['id']}.wav"
            if not wav_ready(output, info.frames):
                pending.append(index)
        print(f"Ready {len(rows) - len(pending):,}/{len(rows):,}; pending {len(pending):,}", flush=True)
        if pending:
            device = setup_device("cuda", "fp32")
            model = load_model(args.dit, "dit", AcousticFlow, device)
            speaker = load_model(args.speaker, "speaker", SpeakerFlow, device)
            vocoder = Vocos.from_pretrained(config["vocos_model"],
                                           revision=config["vocos_revision"]).to(device).eval()
            started, audio_seconds = time.monotonic(), 0.0
            with torch.inference_mode():
                for done, index in enumerate(pending, 1):
                    row = rows[index]
                    batch = collate_acoustic([dataset[index]]).to(device)
                    replacement = speaker.anonymize(
                        batch.speaker, args.weight, args.steps,
                        utterance_rng(device, args.seed, row["id"], "speaker"))
                    initial = torch.randn(batch.mel.shape, device=device,
                                          generator=utterance_rng(device, args.seed, row["id"], "mel"))
                    features, mask, _, _, _ = model.encode(batch)
                    def velocity(noisy, time):
                        return model.velocity(noisy, time, features, replacement, mask)
                    mel = integrate(velocity, initial, 0, 1, args.steps)
                    audio = vocoder.decode(mel.transpose(1, 2)).flatten().float()
                    if not audio.numel() or not torch.isfinite(audio).all():
                        raise FloatingPointError(f"Invalid waveform: {row['id']}")
                    audio = torchaudio.functional.resample(audio, 24000, 16000)
                    frames = row["frames"]
                    if abs(audio.numel() - frames) > 640:
                        raise ValueError(f"Duration mismatch >40ms: {row['id']}")
                    audio = torch.nn.functional.pad(audio[:frames], (0, max(0, frames - audio.numel())))
                    clipped = int((audio.abs() > 1).sum())
                    pcm = (audio.clamp(-1, 1) * 32767).round().cpu().numpy().astype("<i2")
                    output = args.out_dir / "wav" / f"{row['id']}.wav"
                    output.parent.mkdir(parents=True, exist_ok=True)
                    temporary = output.with_suffix(".wav.tmp")
                    with wave.open(str(temporary), "wb") as wav:
                        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        wav.writeframes(pcm.tobytes())
                    temporary.replace(output)
                    audio_seconds += frames / 16000
                    with (args.out_dir / "progress.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"id": row["id"], "clipped": clipped,
                                                 "seconds": frames / 16000}) + "\n")
                    if done <= 10 or done % 100 == 0 or done == len(pending):
                        elapsed = time.monotonic() - started
                        eta = elapsed / done * (len(pending) - done)
                        print(f"Exported {done:,}/{len(pending):,} pending; elapsed={elapsed:.0f}s "
                              f"ETA={eta / 3600:.2f}h RTF={elapsed / audio_seconds:.3f}", flush=True)
        if not all(wav_ready(args.out_dir / "wav" / f"{r['id']}.wav", r["frames"]) for r in rows):
            raise ValueError("Incomplete export")
        atomic_json(args.out_dir / "complete.json", {"count": len(rows), "config_sha256": digest_json(config)})
        print(f"Ready: {len(rows):,} anonymized utterances in {args.out_dir / 'wav'}", flush=True)


def recipe_root(icefall):
    revision = subprocess.check_output(["git", "-C", str(icefall), "rev-parse", "HEAD"], text=True).strip()
    if revision != ICEFALL_REVISION:
        raise ValueError(f"Expected icefall {ICEFALL_REVISION}, got {revision}")
    if subprocess.check_output(["git", "-C", str(icefall), "status", "--porcelain",
                                "--untracked-files=no"], text=True).strip():
        raise ValueError("Tracked icefall files have local modifications")
    return icefall / "egs/librispeech/ASR"


def run_command(command, recipe):
    print("Running: " + " ".join(map(str, command)), flush=True)
    env = dict(os.environ)
    icefall = recipe.parents[2]
    env["PYTHONPATH"] = str(icefall) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(list(map(str, command)), cwd=recipe, env=env, check=True)


def prepare(args):
    import importlib.metadata
    import torch
    from lhotse import CutSet, Fbank, FbankConfig, LilcomChunkyWriter, MonoCut, Recording, SupervisionSegment

    torch.set_num_threads(1)
    recipe = recipe_root(args.icefall)
    exported = json.loads((args.export_dir / "export.json").read_text())
    complete = json.loads((args.export_dir / "complete.json").read_text())
    if complete != {"count": COUNTS["train-clean-100"], "config_sha256": digest_json(exported)}:
        raise ValueError("Export is incomplete or changed")
    datasets = {split: read_records(args.audio_root, split, count) for split, count in COUNTS.items()}
    training = datasets["train-clean-100"]
    selection = json.loads((args.export_dir / "selection.json").read_text())
    if [(r["id"], r["text"], r["audio"]) for r in selection] != [
            (r["id"], r["text"], r["audio"]) for r in training]:
        raise ValueError("Export selection differs from current original training data")
    train_speakers = {r["speaker"] for r in training}
    for split in EVAL_SPLITS:
        if train_speakers & {r["speaker"] for r in datasets[split]}:
            raise ValueError(f"Training/evaluation speakers overlap: {split}")
    config = {"schema": 1, "scope": "LibriSpeech train-clean-100 paired ASR",
              "icefall_revision": ICEFALL_REVISION, "export_sha256": digest_json(exported),
              "source_sha256": digest_json(datasets), "speed_factors": [1, 0.9, 1.1],
              "features": "precomputed 80-bin Fbank at 16kHz, lilcom storage", "musan": False,
              "packages": {name: importlib.metadata.version(name) for name in
                           ("torch", "torchaudio", "lhotse", "lilcom", "sentencepiece")},
              "evaluation": "complete original dev-clean/dev-other/test-clean/test-other"}
    config_guard(args.out_dir / "data.json", config)
    lang = args.out_dir / "lang_bpe_500"
    lang.mkdir(exist_ok=True)
    transcript = lang / "transcript_words.txt"
    transcript.write_text("".join(r["text"] + "\n" for r in training), encoding="utf-8")
    if not (lang / "bpe.model").is_file():
        run_command([sys.executable, recipe / "local/train_bpe_model.py", "--lang-dir", lang,
                     "--vocab-size", 500, "--transcript", transcript], recipe)
    def make_cuts(rows, anonymous=False):
        for row in rows:
            path = args.export_dir / "wav" / f"{row['id']}.wav" if anonymous else Path(row["audio"]["path"])
            if anonymous and not wav_ready(path):
                raise ValueError(f"Invalid anonymous audio: {path}")
            recording = Recording.from_file(path, recording_id=row["id"])
            if recording.sampling_rate != 16000 or recording.num_channels != 1:
                raise ValueError(f"Expected 16k mono audio: {path}")
            supervision = SupervisionSegment(id=row["id"], recording_id=row["id"], start=0,
                                             duration=recording.duration, channel=0, text=row["text"],
                                             language="English", speaker=row["speaker"])
            yield MonoCut(id=row["id"], start=0, duration=recording.duration, channel=0,
                          recording=recording, supervisions=[supervision])
    def save_cuts(path, rows, anonymous=False, training=False):
        if path.exists():
            return
        cuts = CutSet.from_cuts(make_cuts(rows, anonymous))
        if training:
            cuts = cuts + cuts.perturb_speed(0.9) + cuts.perturb_speed(1.1)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Official train.py uses c.num_frames to filter impossible token/frame ratios,
        # so raw audio-only cuts are insufficient even with on-the-fly extraction.
        cuts = cuts.compute_and_store_features(
            extractor=Fbank(FbankConfig(num_mel_bins=80)),
            storage_path=str(path.parent / (path.name.split(".jsonl")[0] + "_features")),
            num_jobs=args.num_jobs, storage_type=LilcomChunkyWriter)
        temporary = path.with_name(path.name.replace(".jsonl.gz", ".tmp.jsonl.gz"))
        cuts.to_file(temporary)
        temporary.replace(path)
        print(f"Prepared {path}", flush=True)
    for variant in ("original", "anonymized"):
        directory = args.out_dir / variant
        save_cuts(directory / "librispeech_cuts_train-clean-100.jsonl.gz", training,
                  anonymous=variant == "anonymized", training=True)
    shared = args.out_dir / "evaluation"
    for split in EVAL_SPLITS:
        source = shared / f"librispeech_cuts_{split}.jsonl.gz"
        save_cuts(source, datasets[split])
        for variant in ("original", "anonymized"):
            target = args.out_dir / variant / source.name
            if target.exists() or target.is_symlink():
                if target.resolve() != source.resolve():
                    raise ValueError(f"Unexpected evaluation manifest: {target}")
            else:
                target.symlink_to(source)
    atomic_json(args.out_dir / "ready.json", {"config_sha256": digest_json(config)})
    print(f"ASR data ready: {args.out_dir}", flush=True)


def audit_features(args):
    """Read every stored training matrix before another expensive training attempt."""
    import numpy as np
    from lhotse import load_manifest_lazy

    path = args.data_dir / args.variant / "librispeech_cuts_train-clean-100.jsonl.gz"
    count, frames = 0, 0
    minimum, maximum = float("inf"), float("-inf")
    for cut in load_manifest_lazy(path):
        features = cut.load_features()
        if (features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != 80
                or not np.isfinite(features).all()):
            raise ValueError(f"Invalid stored Fbank: cut={cut.id}, shape={features.shape}")
        minimum = min(minimum, float(features.min()))
        maximum = max(maximum, float(features.max()))
        count += 1
        frames += features.shape[0]
        if count % 5000 == 0:
            print(f"Audited {count} cuts", flush=True)
    expected = COUNTS["train-clean-100"] * 3
    if count != expected:
        raise ValueError(f"Incomplete training manifest: {count} cuts; expected {expected}")
    print(json.dumps({"variant": args.variant, "cuts": count, "frames": frames,
                      "finite": True, "min": minimum, "max": maximum}), flush=True)


def train_or_decode(args):
    recipe = recipe_root(args.icefall)
    data_config = json.loads((args.data_dir / "data.json").read_text())
    if json.loads((args.data_dir / "ready.json").read_text()) != {"config_sha256": digest_json(data_config)}:
        raise ValueError("ASR data preparation is incomplete")
    experiment = args.exp_dir / args.variant
    bpe = args.data_dir / "lang_bpe_500/bpe.model"
    shared = ["--manifest-dir", args.data_dir / args.variant, "--bpe-model", bpe,
              "--full-libri", 0, "--on-the-fly-feats", 0, "--enable-musan", 0,
              "--num-workers", args.num_workers, "--max-duration", args.max_duration]
    if args.action == "train":
        config = {"schema": 1, "variant": args.variant, "epochs": args.epochs, "seed": args.seed,
                  "max_duration": args.max_duration, "base_lr": args.base_lr,
                  "world_size": 1, "use_fp16": args.precision == "fp16",
                  "icefall_revision": ICEFALL_REVISION, "data_sha256": digest_json(data_config),
                  "bpe_sha256": digest_file(bpe), "model": "default non-streaming Zipformer2 transducer"}
        if args.precision == "bf16":
            config["use_bf16"] = True
        other = args.exp_dir / ("anonymized" if args.variant == "original" else "original") / "experiment.json"
        if other.exists():
            other_config = json.loads(other.read_text())
            if {k: v for k, v in other_config.items() if k != "variant"} != {
                    k: v for k, v in config.items() if k != "variant"}:
                raise ValueError("Paired training configurations differ")
        config_guard(experiment / "experiment.json", config)
        epochs = [int(p.stem.split("-")[1]) for p in experiment.glob("epoch-*.pt")]
        start = max(epochs, default=0) + 1
        if not args.start_batch and start > args.epochs:
            print("Training already complete", flush=True)
            return
        run_command([sys.executable, recipe / "zipformer/train.py", "--world-size", 1,
                     "--num-epochs", args.epochs, "--start-epoch", start,
                     "--start-batch", args.start_batch, "--seed", args.seed,
                     "--base-lr", args.base_lr,
                     "--use-fp16", int(args.precision == "fp16"),
                     "--use-bf16", int(args.precision == "bf16"), "--exp-dir", experiment,
                     "--save-every-n", 2000, "--keep-last-k", 3, *shared], recipe)
    else:
        import torch
        checkpoint = torch.load(experiment / "best-valid-loss.pt", map_location="cpu", weights_only=False)
        epoch = int(checkpoint["cur_epoch"])
        del checkpoint
        if not (experiment / f"epoch-{epoch}.pt").is_file():
            raise FileNotFoundError(experiment / f"epoch-{epoch}.pt")
        atomic_json(experiment / "evaluation.json", {"selection": "best original dev loss",
                    "epoch": epoch, "avg": 1, "use_averaged_model": False,
                    "decoding_method": "modified_beam_search", "beam_size": 4,
                    "test_data": "complete original test-clean and test-other"})
        run_command([sys.executable, recipe / "zipformer/decode.py", "--exp-dir", experiment,
                     "--epoch", epoch, "--avg", 1, "--use-averaged-model", 0,
                     "--decoding-method", "modified_beam_search", "--beam-size", 4, *shared], recipe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    audit_parser = commands.add_parser("audit", help="Check every stored training Fbank for NaN/Inf and shape errors")
    audit_parser.add_argument("--data-dir", type=Path, required=True)
    audit_parser.add_argument("--variant", choices=("original", "anonymized"), default="original")
    audio_parser = commands.add_parser("audio", help="Resume downloads of missing original ASR splits")
    audio_parser.add_argument("--audio-root", type=Path, required=True)
    audio_parser.add_argument("--archives", type=Path, required=True)
    audio_parser.add_argument("--mirror", default="https://openslr.magicdatatech.com/resources/12")
    exporter = commands.add_parser("export", help="Resume deterministic anonymization of train-clean-100")
    exporter.add_argument("--audio-root", type=Path, required=True)
    exporter.add_argument("--features", type=Path, required=True)
    exporter.add_argument("--dit", type=Path, required=True)
    exporter.add_argument("--speaker", type=Path, required=True)
    exporter.add_argument("--out-dir", type=Path, required=True)
    exporter.add_argument("--steps", type=int, default=16)
    exporter.add_argument("--weight", type=float, default=-0.5)
    exporter.add_argument("--seed", type=int, default=2026)
    prepare_parser = commands.add_parser("prepare", help="Prepare paired cuts and one shared tokenizer")
    prepare_parser.add_argument("--audio-root", type=Path, required=True)
    prepare_parser.add_argument("--export-dir", type=Path, required=True)
    prepare_parser.add_argument("--out-dir", type=Path, required=True)
    prepare_parser.add_argument("--icefall", type=Path, required=True)
    prepare_parser.add_argument("--num-jobs", type=int, default=8)
    for action in ("train", "decode"):
        command = commands.add_parser(action)
        command.add_argument("--icefall", type=Path, required=True)
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--exp-dir", type=Path, required=True)
        command.add_argument("--variant", choices=("original", "anonymized"), required=True)
        command.add_argument("--max-duration", type=int, default=200)
        command.add_argument("--num-workers", type=int, default=4)
        if action == "train":
            command.add_argument("--epochs", type=int, default=30)
            command.add_argument("--seed", type=int, default=2026)
            command.add_argument("--start-batch", type=int, default=0)
            command.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16",
                                 help="Training precision; keep paired variants identical and use a new directory when changing it")
            command.add_argument("--base-lr", type=float, default=0.045,
                                 help="Explicit icefall base LR; use the same value for both variants")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.action == "export" and (args.steps < 1 or not -1 <= args.weight <= 1 or args.seed < 0):
        parser.error("Invalid steps, weight or seed")
    if args.action in ("train", "decode") and (args.max_duration < 1 or args.num_workers < 0):
        parser.error("Invalid duration or worker count")
    if args.action == "train" and (args.epochs < 1 or args.start_batch < 0 or args.seed < 0):
        parser.error("Invalid epoch, batch or seed")
    if args.action == "train" and (not math.isfinite(args.base_lr) or args.base_lr <= 0):
        parser.error("base-lr must be finite and positive")
    if args.action == "prepare" and args.num_jobs < 1:
        parser.error("Invalid job count")
    {"audio": prepare_audio, "export": export, "prepare": prepare, "audit": audit_features,
     "train": train_or_decode, "decode": train_or_decode}[args.action](args)


if __name__ == "__main__":
    main()
