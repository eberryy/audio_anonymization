"""Prepare and score fixed acoustic ASV protocols."""

import argparse
import json
import random
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path

from evaluate_f3va_speaker import MODEL, REVISION, make_embedder
from evaluate_f3va_wer import UTTERANCE_IDS, iemocap_paths, paired_inputs, read_iemocap_transcripts
from prepare_f3va_1024 import extract, fetch, prepare_models
from prepare_f3va_full import MIRROR, SPLITS, feature_jobs, prepare_audio


SPEAKER_COUNTS = {"librispeech": {"test-clean": 40, "test-other": 33},
                  "libritts": {"test-clean": 39, "test-other": 33}, "iemocap": {"all": 10}}
CORPUS_DIRS = {"librispeech": "LibriSpeech", "libritts": "LibriTTS", "iemocap": "IEMOCAP_full_release"}
LIBRITTS_MIRROR = "https://www.openslr.org/resources/60"
LIBRITTS_SPLITS = {
    "test-clean": (4837, "234ea5b25859102a87024a4b9b86641f5b5aaaf1197335c95090cde04fe9a4f5"),
    "test-other": (5120, "33a5342094f3bba7ccc2e0500b9e72d558f72eb99328ac8debe1d9080402f10d"),
}
# Four trials per anchor.
ENROLLMENT_COUNTS = {"libritts": {"test-clean": 72, "test-other": 66}, "iemocap": {"all": 50}}
VARIANTS = ("original", "original_speaker", "anonymized")


def select_trials(records, genders, duration, seed, split, corpus="librispeech"):
    groups = defaultdict(list)
    for row in records:
        if 5 <= duration(row) <= 15:
            groups[row["speaker"]].append(row)
    speakers = sorted({row["speaker"] for row in records})
    expected = SPEAKER_COUNTS[corpus][split]
    if len(speakers) != expected:
        raise ValueError(f"Expected {expected} {split} speakers, found {len(speakers)}")
    rng = random.Random(seed)
    all_speakers = speakers
    anchors = dict.fromkeys(speakers, 2)
    if corpus in ENROLLMENT_COUNTS:
        # Allocate evenly across eligible speakers while reserving two probes per anchor.
        speakers = [speaker for speaker in speakers if len(groups[speaker]) >= 3]
        required = ENROLLMENT_COUNTS[corpus][split]
        capacity = {speaker: len(groups[speaker]) // 3 for speaker in speakers}
        available = sum(capacity.values())
        if available < required:
            raise ValueError(f"Need {required} {corpus} {split} enrollment utterances, "
                             f"found capacity for {available}")
        anchors = dict.fromkeys(speakers, 1)
        remaining = required - len(speakers)
        while remaining:
            pool = [speaker for speaker in speakers if anchors[speaker] < capacity[speaker]]
            added = rng.sample(pool, min(remaining, len(pool)))
            for speaker in added:
                anchors[speaker] += 1
            remaining -= len(added)
    enrollment, probes = {}, {}
    for speaker in speakers:
        n = anchors[speaker]
        if genders.get(speaker) not in ("M", "F") or len(groups[speaker]) < 3 * n:
            raise ValueError(f"Need a gender label and {3 * n} eligible utterances for {speaker}")
        chosen = rng.sample(sorted(groups[speaker], key=lambda row: row["id"]), 3 * n)
        enrollment[speaker], probes[speaker] = chosen[:n], chosen[n:]

    trials = []
    for speaker in speakers:
        negatives = {}
        for gender in ("M", "F"):
            pool = [row for other in speakers if other != speaker and genders[other] == gender
                    for row in probes[other]]
            negatives[gender] = rng.sample(pool, anchors[speaker])
        for index, anchor in enumerate(enrollment[speaker]):
            targets = probes[speaker][2 * index:2 * index + 2]
            impostors = [negatives[gender][index] for gender in ("M", "F")]
            for label, rows in (("target", targets), ("nontarget", impostors)):
                for row in rows:
                    trials.append(dict(enroll_id=anchor["id"], enroll_speaker=speaker,
                                       probe_id=row["id"], probe_gender=genders[row["speaker"]], label=label))
    return {
        "corpus": corpus, "split": split, "seed": seed, "duration_seconds": [5, 15],
        "excluded_speakers": sorted(set(all_speakers) - set(speakers)),
        "genders": {speaker: genders[speaker] for speaker in speakers},
        "enrollment": enrollment, "probes": [row for rows in probes.values() for row in rows],
        "trials": trials,
    }


def prepare_libritts(audio_root, archives, split, mirror):
    expected, checksum = LIBRITTS_SPLITS[split]
    subset = audio_root / split
    paths = sorted(subset.glob("*/*/[0-9]*.wav"))
    if (len(paths) != expected
            or not all(path.with_suffix(".normalized.txt").is_file() for path in paths)):
        archive = archives / f"{split}.tar.gz"
        print(f"Preparing LibriTTS {split}: {len(paths):,}/{expected:,} WAV files present",
              flush=True)
        fetch(f"{mirror.rstrip('/')}/{archive.name}", archive, checksum)
        # The verified archive already contains the top-level LibriTTS directory.
        audio_root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(audio_root.parent)], check=True)
        paths = sorted(subset.glob("*/*/[0-9]*.wav"))
    if len(paths) != expected:
        raise ValueError(f"Expected {expected:,} WAV files in {subset}, found {len(paths):,}")
    records = []
    for path in paths:
        uid = path.stem
        speaker, chapter = path.parent.parent.name, path.parent.name
        if (not UTTERANCE_IDS["libritts"].fullmatch(uid) or uid.split("_")[:2] != [speaker, chapter]
                or not path.with_suffix(".normalized.txt").is_file()):
            raise ValueError(f"Invalid LibriTTS utterance or missing transcript: {path}")
        records.append(dict(id=uid, speaker=speaker, subset=split,
                            audio=path.relative_to(audio_root).as_posix()))
    return records


def prepare_iemocap(audio_root):
    from whisper.normalizers import EnglishTextNormalizer

    normalize = EnglishTextNormalizer()
    records, genders, transcripts = [], {}, {}
    for session in range(1, 6):
        wav_dir = audio_root / f"Session{session}" / "sentences" / "wav"
        paths = sorted(wav_dir.glob("*/Ses*.wav"))
        if not paths:
            raise FileNotFoundError(f"No IEMOCAP utterance WAVs in {wav_dir}")
        for path in paths:
            uid = path.stem
            match = UTTERANCE_IDS["iemocap"].fullmatch(uid)
            if not match or int(match[1]) != session:
                raise ValueError(f"Unexpected IEMOCAP utterance ID in {path}")
            audio, transcript = iemocap_paths(audio_root, uid)
            if audio != path:
                raise ValueError(f"Expected {audio} for {uid}, found {path}")
            if transcript not in transcripts:
                transcripts[transcript] = read_iemocap_transcripts(transcript)
            if not normalize(transcripts[transcript].get(uid, "")).split():
                continue
            # The suffix identifies who spoke. The dialogue prefix does not.
            speaker = f"Ses0{session}{match[2]}"
            genders[speaker] = match[2]
            records.append(dict(id=uid, speaker=speaker, subset="all",
                                audio=path.relative_to(audio_root).as_posix()))
    return records, genders


def read_genders(audio_root, archives, split, mirror, corpus="librispeech"):
    metadata = audio_root / "SPEAKERS.TXT"
    if corpus == "libritts":
        lowercase = audio_root / "SPEAKERS.txt"
        if lowercase.is_file():
            metadata = lowercase
        elif not metadata.is_file():
            # LibriTTS retains the source LibriSpeech reader IDs.
            datasets = audio_root.parent
            return read_genders(datasets / "LibriSpeech", datasets / "librispeech-archives", split, MIRROR)
    if metadata.is_file():
        lines = metadata.read_bytes().splitlines()
    else:
        name = f"{split}.tar.gz"
        archive = archives / name
        fetch(f"{mirror.rstrip('/')}/{name}", archive, SPLITS[split][1])
        with tarfile.open(archive, "r:gz") as tar:
            with tar.extractfile("LibriSpeech/SPEAKERS.TXT") as member:
                lines = member.read().splitlines()
    genders = {}
    for line in lines:
        stripped = line.strip()
        fields = stripped.split(b"|")
        if len(fields) >= 2 and fields[0].strip().isdigit():
            speaker, gender = (field.strip().decode("ascii") for field in fields[:2])
            genders[speaker] = gender
    return genders


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(args):
    import soundfile

    root = args.data_dir.resolve()
    datasets = root / "datasets"
    audio_root = args.audio_root.resolve() if args.audio_root else datasets / CORPUS_DIRS[args.corpus]
    archives = datasets / f"{args.corpus}-archives"
    if args.corpus == "iemocap":
        records, genders = prepare_iemocap(audio_root)
    else:
        if args.corpus == "libritts":
            mirror = args.mirror or LIBRITTS_MIRROR
            records = prepare_libritts(audio_root, archives, args.split, mirror)
        else:
            mirror = args.mirror or MIRROR
            records = prepare_audio(audio_root, archives, args.split, mirror)
        genders = read_genders(audio_root, archives, args.split, mirror, args.corpus)
    protocol = select_trials(records, genders,
                             lambda row: soundfile.info(audio_root / row["audio"]).duration,
                             args.seed, args.split, args.corpus)
    output, pending = feature_jobs(args.protocol.parent, protocol["probes"])
    if pending:
        models = root / "models"
        prepare_models(models)
        extract(pending, audio_root, output, models)
    if feature_jobs(args.protocol.parent, protocol["probes"])[1]:
        raise ValueError(f"Incomplete feature extraction in {output}")
    write_json(args.protocol, protocol)
    print(f"Ready: {len(protocol['trials'])} trials across {len(protocol['enrollment'])} speakers, "
          f"{len(protocol['probes'])} probe features in {output}")


def equal_error_rate(positive, negative):
    """Interpolate the FAR/FRR crossing, accepting scores >= threshold."""
    if not positive or not negative:
        raise ValueError("EER requires target and nontarget trials")
    score_counts = defaultdict(lambda: [0, 0])
    for score in positive:
        score_counts[score][0] += 1
    for score in negative:
        score_counts[score][1] += 1
    hit = false_accept = 0
    prev_far, prev_frr = 0.0, 1.0
    for threshold in sorted(score_counts, reverse=True):
        targets, nontargets = score_counts[threshold]
        hit += targets
        false_accept += nontargets
        far = false_accept / len(negative)
        frr = (len(positive) - hit) / len(positive)
        if far >= frr:
            fraction = (prev_frr - prev_far) / (far - frr + prev_frr - prev_far)
            return prev_far + fraction * (far - prev_far)
        prev_far, prev_frr = far, frr


def score(args):
    import torch
    from torch.nn.functional import normalize

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    corpus = protocol.get("corpus", "librispeech")
    split = protocol.get("split")
    if split not in SPEAKER_COUNTS.get(corpus, {}):
        raise ValueError(f"Unsupported corpus and split in {args.protocol}: {corpus!r} {split!r}")
    audio_dir = args.audio_root if corpus == "iemocap" else args.audio_root / split
    examples = paired_inputs(args.renders, audio_dir, corpus)
    paths = {uid: variants for uid, _, variants in examples}
    if set(paths) != {row["id"] for row in protocol["probes"]}:
        raise ValueError("Rendered and protocol probe IDs differ")
    if any("anonymized" not in variants for variants in paths.values()):
        raise ValueError("Render with --speaker to obtain anonymized probe WAVs")
    embed = make_embedder(args.cache_dir, args.device)
    templates = {speaker: normalize(torch.stack([
        embed(args.audio_root / row["audio"]) for row in rows
    ]).mean(0), dim=0) for speaker, rows in protocol["enrollment"].items()}

    rows = []
    for trial in protocol["trials"]:
        template = templates[trial["enroll_speaker"]]
        probe_paths = paths[trial["probe_id"]]
        scores = {variant: float(embed(probe_paths[variant]) @ template) for variant in VARIANTS}
        rows.append({**trial, "scores": scores})

    summary = {}
    for variant in VARIANTS:
        pos = [row["scores"][variant] for row in rows if row["label"] == "target"]
        neg = [row["scores"][variant] for row in rows if row["label"] == "nontarget"]
        percent = 100 * equal_error_rate(pos, neg)
        summary[variant] = dict(a_eer_percent=percent, targets=len(pos), nontargets=len(neg))
        print(f"{variant:18s} A-EER {percent:6.2f}% ({len(pos)} target, {len(neg)} nontarget)")

    output = args.renders / "a-eer.json"
    write_json(output, {"corpus": corpus, "split": split, "protocol": str(args.protocol),
                        "enrollment": "original",
                        "model": MODEL, "revision": REVISION, "device": args.device,
                        "summary": summary, "trials": rows})
    print(f"Report: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--data-dir", type=Path, required=True)
    preparation.add_argument("--audio-root", type=Path, help="Override the unpacked corpus root")
    preparation.add_argument("--protocol", type=Path, required=True)
    preparation.add_argument("--corpus", choices=SPEAKER_COUNTS, default="librispeech")
    preparation.add_argument("--split", choices=("test-clean", "test-other", "all"))
    preparation.add_argument("--seed", type=int, default=2026)
    preparation.add_argument("--mirror")
    preparation.set_defaults(action=prepare)
    scoring = commands.add_parser("score")
    scoring.add_argument("--protocol", type=Path, required=True)
    scoring.add_argument("--audio-root", "--librispeech-dir", type=Path, required=True)
    scoring.add_argument("--renders", type=Path, required=True)
    scoring.add_argument("--cache-dir", type=Path, required=True)
    scoring.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    scoring.set_defaults(action=score)
    args = parser.parse_args()
    if args.action is prepare:
        if args.split is None:
            args.split = next(iter(SPEAKER_COUNTS[args.corpus]))
        if args.split not in SPEAKER_COUNTS[args.corpus]:
            preparation.error(f"{args.split} is unavailable for {args.corpus}")
    args.action(args)


if __name__ == "__main__":
    main()
