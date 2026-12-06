#!/usr/bin/env python3
"""Add paired UTMOS22 scores to existing F3-VA/TTS audio, without regeneration.

Inputs: TTS generated.json (+ config.json), diagnostic.json, or WER JSON with
utterances[*].scores[*].audio. Relative audio paths resolve beside the manifest.
Only stdlib is required for --dry-run; inference requires torch, torchaudio,
soundfile and the dependencies requested by SpeechMOS's torch.hub entry point.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import statistics
from contextlib import contextmanager

REPO = "tarepan/SpeechMOS:v1.2.0"
MODEL = "utmos22_strong"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def manifest_path(path):
    if path.is_file():
        return path.resolve()
    # Generation manifests take precedence over WER, which need not have run.
    for name in ("generated.json", "diagnostic.json", "wer-robust.json", "wer.json"):
        if (path / name).is_file():
            return (path / name).resolve()
    raise ValueError(f"No supported manifest found: {path}")


def discover(root):
    """Find existing full-anonymizer F3-VA evaluations and TTS generation probes.

    Never select by latest mtime or pool different runs into one score.
    Inpainting diagnostics remain available through explicit --input only.
    """
    runs = root / "runs"
    candidates = set(runs.glob("tts100-probe-*"))
    candidates.update((runs / "dit-600-joint-vq-500k").glob("eval-full-anonymizer-*"))
    result = []
    for folder in sorted(candidates):
        if folder.is_dir() and any((folder / name).is_file() for name in
                                  ("generated.json", "wer-robust.json", "wer.json")):
            result.append(manifest_path(folder))
    if not result:
        raise ValueError(f"No evaluation manifests found under {runs}/tts100-probe-* or "
                         f"{runs}/dit-600-joint-vq-500k/eval-full-anonymizer-*. "
                         "Use --input for a run saved elsewhere.")
    return result


def collect(path):
    doc = load(path)
    if "generated_audio" in next(iter(doc.get("rows", [])), {}):
        config = load(path.parent / "config.json")
        if doc.get("config") != json_digest(config) or len(doc["rows"]) != len(config["rows"]):
            raise ValueError("TTS generation is incomplete or config.json changed")
        for row, selected in zip(doc["rows"], config["rows"]):
            if any(row.get(k) != v for k, v in selected.items()):
                raise ValueError("TTS rows differ from fixed selection")
        source_rows, mode = doc["rows"], "tts"
    elif "rows" in doc and "audio" in next(iter(doc["rows"]), {}):
        if doc.get("status") != "completed":
            raise ValueError("Diagnostic generation is incomplete")
        source_rows, mode = doc["rows"], "diagnostic"
    else:
        source_rows, mode = doc.get("utterances", []), "wer"
    if not source_rows:
        raise ValueError("No paired utterances in manifest")
    records, seen, expected = [], set(), {}
    for row in source_rows:
        uid, split = row.get("id", row.get("utterance_id")), row.get("split", "all")
        if not isinstance(uid, str) or not uid or not isinstance(split, str):
            raise ValueError("Missing/invalid utterance ID or split")
        if mode == "tts":
            source = row.get("source_files", {}).get("original_audio")
            if source:
                original = Path(row["original_audio"])
                if not original.is_absolute():
                    original = path.parent / original
                stat = original.stat()
                if {"path": str(original.resolve()), "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns} != source:
                    raise ValueError(f"Original reference audio changed: {original}")
            audio = {"original": {"path": row["original_audio"]},
                     "generated": {"path": row["generated_audio"], "sha256": row["wav_sha256"]}}
        elif mode == "diagnostic":
            audio = row["audio"]
        else:
            audio = {v: {"path": score["audio"]} for v, score in row["scores"].items()}
        if "original" not in audio or len(audio) < 2:
            raise ValueError(f"Need original and at least one comparison for {uid}")
        names = sorted(audio)
        if expected.setdefault(split, names) != names:
            raise ValueError(f"Incomplete variant pairing in split {split}: {uid}")
        for variant, saved in audio.items():
            key = (split, uid, variant)
            if key in seen:
                raise ValueError(f"Duplicate audio key: {key}")
            seen.add(key)
            p = Path(saved["path"]).expanduser()
            p = (path.parent / p).resolve() if not p.is_absolute() else p.resolve()
            identity = digest(p)  # Missing files fail before loading the model.
            if saved.get("sha256") and saved["sha256"] != identity:
                raise ValueError(f"Generated waveform changed: {p}")
            records.append(dict(split=split, id=uid, variant=variant, audio=str(p), sha256=identity))
    return records, mode


def summary(rows):
    groups, originals = {}, {}
    for row in rows:
        if row["variant"] == "original":
            originals[(row["split"], row["id"])] = row["utmos"]
        groups.setdefault((row["split"], row["variant"]), []).append(row)
    result = {}
    for (split, variant), values in sorted(groups.items()):
        scores = [r["utmos"] for r in values]
        deltas = [r["utmos"] - originals[(split, r["id"])] for r in values]
        result.setdefault(split, {})[variant] = dict(
            count=len(scores), mean=statistics.mean(scores),
            std=statistics.stdev(scores) if len(scores) > 1 else None,
            median=statistics.median(scores), min=min(scores), max=max(scores),
            paired_mean_delta_vs_original=statistics.mean(deltas))
    return result


@contextmanager
def output_lock(output):
    import fcntl
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another UTMOS process is using {output}") from None
        yield


def evaluate(args, path, records, mode):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; use --device cpu or select a visible GPU")
    if args.hub_dir:
        torch.hub.set_dir(str(args.hub_dir.resolve()))
    versions = {}
    for name in ("torch", "torchaudio", "soundfile", "numpy", "fairseq", "librosa"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    config = dict(schema=1, model=MODEL, repo=REPO, device=args.device, seed=args.seed,
                  input=str(path), input_sha256=digest(path), records=records,
                  mode=mode, code_sha256=digest(Path(__file__)), versions=versions,
                  preprocessing="mono channel mean; resample whole utterance to 16 kHz; no normalization, trimming, padding or clipping")
    args.output.mkdir(parents=True, exist_ok=True)
    with output_lock(args.output):
        config_path = args.output / "config.json"
        if config_path.exists():
            if load(config_path) != config:
                raise ValueError("Inputs/model/settings changed; choose a fresh --output directory")
        else:
            if any(p.name != ".lock" for p in args.output.iterdir()):
                raise ValueError("Use an empty output directory")
            atomic_json(config_path, config)
        progress_path = args.output / "progress.json"
        rows = load(progress_path) if progress_path.exists() else []
        if len(rows) > len(records):
            raise ValueError("Invalid progress record count")
        for done, planned in zip(rows, records):
            if any(done.get(k) != v for k, v in planned.items()) or not math.isfinite(done["utmos"]):
                raise ValueError("Progress does not match input audio")
        model = None
        if len(rows) < len(records):
            print(f"Loading {REPO}/{MODEL} on {args.device}; first use downloads weights", flush=True)
            # Official SpeechMOS public API: predictor(waves[batch,time], sr).
            model = torch.hub.load(REPO, MODEL, trust_repo=True).to(args.device).eval()
        for record in records[len(rows):]:
            p = Path(record["audio"])
            if digest(p) != record["sha256"]:
                raise ValueError(f"Audio changed during scoring: {p}")
            samples, rate = sf.read(p, dtype="float32", always_2d=True)
            if not samples.size or rate <= 0 or not np.isfinite(samples).all():
                raise ValueError(f"Empty/nonfinite audio: {p}")
            wave = torch.from_numpy(samples.mean(axis=1)).unsqueeze(0)
            if rate != 16000:
                wave = torchaudio.functional.resample(wave, rate, 16000)
            if not torch.isfinite(wave).all():
                raise ValueError(f"Nonfinite resampled audio: {p}")
            # Pair variants with the same ID-derived RNG; eval mode disables dropout.
            seed = int.from_bytes(hashlib.sha256(f"{args.seed}:{record['split']}:{record['id']}".encode()).digest()[:4], "big")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            with torch.inference_mode():
                score = model(wave.to(args.device), 16000).detach().float().cpu().reshape(-1)
            if score.numel() != 1 or not torch.isfinite(score).all():
                raise ValueError(f"Invalid UTMOS prediction for {p}")
            rows.append(dict(record, utmos=float(score.item()), sample_rate=rate,
                             channels=samples.shape[1], seconds=samples.shape[0] / rate,
                             rms=float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))),
                             peak=float(np.abs(samples).max())))
            atomic_json(progress_path, rows)
            print(f"[{len(rows)}/{len(records)}] {record['split']} {record['id']} {record['variant']}: {score.item():.4f}", flush=True)
        result = summary(rows)
        atomic_json(args.output / "utmos.json", dict(config=config, summary=result, utterances=rows,
            scope="Automatic UTMOS22 prediction; not a listening-test MOS. Diagnostic inpainting scores include the copied prefix."))
        csv_path = args.output / "utmos.csv"
        with csv_path.with_suffix(".csv.tmp").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        csv_path.with_suffix(".csv.tmp").replace(csv_path)
        for split, variants in result.items():
            for variant, values in variants.items():
                print(f"{split:8s} {variant:20s} UTMOS {values['mean']:.4f} n={values['count']} delta={values['paired_mean_delta_vs_original']:+.4f}")
        print(f"Report: {args.output / 'utmos.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Existing evaluation directory or manifest JSON")
    source.add_argument("--discover", action="store_true", help="List existing evaluation manifests without scoring")
    source.add_argument("--all-existing", action="store_true", help="Score each discovered F3-VA/TTS evaluation separately")
    parser.add_argument("--root", type=Path, default=Path("/data/liaolinghan/audio_anonymization"))
    parser.add_argument("--output", type=Path, help="Dedicated UTMOS output directory; default: INPUT_DIR/utmos22")
    parser.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:0 (visible GPU index)")
    parser.add_argument("--hub-dir", type=Path, help="Persistent torch.hub cache")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="Validate pairing/files/hashes without model dependencies or writes")
    args = parser.parse_args()
    if args.threads < 1 or args.seed < 0:
        parser.error("threads must be positive; seed must be nonnegative")
    if not args.input and args.output:
        parser.error("--output requires --input; automatic runs each use their own utmos22 directory")
    try:
        paths = [manifest_path(args.input)] if args.input else discover(args.root.resolve())
        if args.discover:
            for path in paths:
                print(path)
            return
        requested_output = args.output
        # Validate every selected run before downloading/loading any model.
        plans = [(path, *collect(path)) for path in paths]
        for path, records, mode in plans:
            args.output = (requested_output or path.parent / "utmos22").resolve()
            print(f"Evaluation input: {path}", flush=True)
            if args.dry_run:
                print(json.dumps(dict(input=str(path), mode=mode, audio_count=len(records),
                                  splits=sorted({r['split'] for r in records}),
                                  variants=sorted({r['variant'] for r in records}),
                                  output=str(args.output)), indent=2))
            else:
                evaluate(args, path, records, mode)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
