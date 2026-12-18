"""Prepare LibriSpeech-600 features and a fixed dev-clean WER subset."""

import argparse
import json
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from prepare_f3va_1024 import DEV, extract, fetch, prepare_models, round_robin


MIRROR = "https://openslr.trmal.net/resources/12"
TRAIN_SPLITS = ("train-clean-100", "train-other-500")
SPLITS = {
    "train-clean-100": (28539, "d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2"),
    "train-other-500": (148688, "ddb22f27f96ec163645d53215559df6aa36515f26e01dd70798188350adcb6d2"),
    "dev-clean": (2703, "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3"),
    "test-clean": (2620, "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"),
    "test-other": (2939, "d09c181bba5cf717b3dee7d4d592af11a3ee3a09e08ae025c5506f6ebe961c29"),
}
DEV_COUNT = 64


def audio_paths(root, split):
    return sorted((root / split).glob("*/*/*.flac"))


def audio_ready(paths, count, split):
    if len(paths) != count:
        return False
    if split in ("dev-clean", "test-clean", "test-other"):
        chapters = {path.parent for path in paths}
        return all((chapter / f"{chapter.parent.name}-{chapter.name}.trans.txt").is_file()
                   for chapter in chapters)
    return True


def prepare_audio(root, archives, split, mirror):
    count, checksum = SPLITS[split]
    paths = audio_paths(root, split)
    if not audio_ready(paths, count, split):
        name = f"{split}.tar.gz"
        archive = archives / name
        print(f"Preparing {split}: {len(paths):,}/{count:,} FLAC files present", flush=True)
        fetch(f"{mirror.rstrip('/')}/{name}", archive, checksum)
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(root),
                        "--strip-components=1", f"LibriSpeech/{split}"], check=True)
        paths = audio_paths(root, split)
    if not audio_ready(paths, count, split):
        raise ValueError(f"Incomplete {split}: found {len(paths):,}/{count:,} FLAC files; check transcripts")
    records = []
    for path in paths:
        uid = path.stem
        chapter, speaker = path.parent.name, path.parent.parent.name
        if (not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", uid)
                or uid.split("-")[:2] != [speaker, chapter]):
            raise ValueError(f"Unexpected LibriSpeech path: {path}")
        records.append(dict(id=uid, speaker=speaker, subset=split,
                            audio=path.relative_to(root).as_posix()))
    return records


def select_dev(records):
    pilot_ids = {path.stem for path in DEV.glob("*.npz")}
    pilot = [row for row in records if row["id"] in pilot_ids]
    if len(pilot_ids) != 8 or len(pilot) != 8:
        raise ValueError("Expected all eight repository pilot IDs in dev-clean")
    rng = random.Random(2026)
    groups = defaultdict(list)
    for row in records:
        if row["id"] not in pilot_ids:
            groups[row["speaker"]].append(row)
    for speaker in sorted(groups):
        rng.shuffle(groups[speaker])
    pilot_speakers = {row["speaker"] for row in pilot}
    remaining = {speaker: rows for speaker, rows in groups.items() if speaker not in pilot_speakers}
    first = [rows.pop(0) for rows in remaining.values()]
    if len(pilot) + len(first) > DEV_COUNT:
        raise ValueError("WER subset is too small to include every dev-clean speaker")
    extra = round_robin(groups, rng)
    return pilot + first + [next(extra) for _ in range(DEV_COUNT - len(pilot) - len(first))]


def feature_jobs(dataset, records):
    output = dataset / "features"
    output.mkdir(parents=True, exist_ok=True)
    expected = {row["id"] for row in records}
    if len(expected) != len(records):
        raise ValueError(f"Duplicate utterance IDs for {dataset}")
    files = list(output.glob("*.npz"))
    present = {path.stem for path in files if path.stat().st_size > 0}
    if {path.stem for path in files} - expected:
        raise ValueError(f"Unexpected features in {output}")
    return output, [row for row in records if row["id"] not in present]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--librispeech-dir", type=Path, help="Existing or new LibriSpeech audio root")
    parser.add_argument("--mirror", default=MIRROR, help="OpenSLR resource-12 mirror URL")
    parser.add_argument("--audio-only", action="store_true", help="Download and unpack audio without using CUDA")
    args = parser.parse_args()
    root = args.data_dir.resolve()
    datasets = root / "datasets"
    audio_root = args.librispeech_dir.resolve() if args.librispeech_dir else datasets / "LibriSpeech"
    splits = {split: prepare_audio(audio_root, datasets / "librispeech-archives", split, args.mirror)
              for split in (*TRAIN_SPLITS, "dev-clean")}
    print(f"LibriSpeech audio ready in {audio_root}", flush=True)
    if args.audio_only:
        return

    train = [row for split in TRAIN_SPLITS for row in splits[split]]
    dev = select_dev(splits["dev-clean"])
    if {row["speaker"] for row in train} & {row["speaker"] for row in dev}:
        raise ValueError("Training and development speakers overlap")
    models = root / "models"
    models_ready = False
    for name, records in (("f3-dev-64", dev), ("f3-train-600", train)):
        dataset = datasets / name
        output, pending = feature_jobs(dataset, records)
        print(f"{name}: {len(pending):,}/{len(records):,} features pending", flush=True)
        if pending:
            if not models_ready:
                prepare_models(models)
                models_ready = True
            extract(pending, audio_root, output, models, log_every=250)
        if feature_jobs(dataset, records)[1]:
            raise ValueError(f"Incomplete extraction in {output}")
        manifest = dataset / "selection.jsonl"
        temporary = manifest.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row) + "\n")
        temporary.replace(manifest)
        print(f"Ready: {len(records):,} features in {output}", flush=True)


if __name__ == "__main__":
    main()
