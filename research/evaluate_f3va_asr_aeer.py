"""Paired ECAPA A-EER on the existing LibriSpeech-100 ASR training export."""

import argparse
import importlib.metadata
import json
import math
import os
import random
import sqlite3
import struct
import tarfile
from collections import defaultdict
from pathlib import Path

from evaluate_f3va_aeer import equal_error_rate
from evaluate_f3va_speaker import MODEL, MODEL_FILES, REVISION, make_embedder
from prepare_f3va_asr import (COUNTS, atomic_json, config_guard, digest_file,
                              digest_json, file_identity, read_records, wav_ready)


SPLIT = "train-clean-100"
EXPECTED_SPEAKERS = 251
HF_MODEL_DIR = "models--speechbrain--spkrec-ecapa-voxceleb"


def read_genders(audio_root, archives):
    metadata = audio_root / "SPEAKERS.TXT"
    if metadata.is_file():
        lines = metadata.read_bytes().splitlines()
    else:
        archive = archives / f"{SPLIT}.tar.gz"
        if not archive.is_file():
            raise FileNotFoundError(f"Need local {metadata} or {archive}; no corpus download is attempted")
        print(f"Reading local speaker metadata from {archive}", flush=True)
        # Stop at the metadata member instead of extracting/downloading any audio.
        with tarfile.open(archive, "r|gz") as stream:
            for member in stream:
                if member.name.lstrip("./") == "LibriSpeech/SPEAKERS.TXT":
                    with stream.extractfile(member) as content:
                        lines = content.read().splitlines()
                    break
            else:
                raise ValueError(f"No LibriSpeech/SPEAKERS.TXT in {archive}")
    genders = {}
    for line in lines:
        fields = line.strip().split(b"|")
        if len(fields) >= 2 and fields[0].strip().isdigit():
            speaker, gender = (part.strip().decode("ascii") for part in fields[:2])
            if gender not in ("M", "F") or (speaker in genders and genders[speaker] != gender):
                raise ValueError(f"Invalid/conflicting gender for {speaker}")
            genders[speaker] = gender
    return genders


def select_protocol(records, genders, seed):
    """One template per speaker, two positives and one negative per gender."""
    groups = defaultdict(list)
    seen = set()
    for row in records:
        if row["id"] in seen:
            raise ValueError(f"Duplicate utterance: {row['id']}")
        seen.add(row["id"])
        if 5 <= row["seconds"] <= 15:
            groups[row["speaker"]].append(row["id"])
    all_speakers = sorted({row["speaker"] for row in records})
    speakers = [speaker for speaker in all_speakers if len(groups[speaker]) >= 3]
    if any(genders.get(speaker) not in ("M", "F") for speaker in speakers):
        raise ValueError("Missing M/F speaker metadata")
    # Every anchor needs a different-speaker impostor of each gender.
    if any(sum(genders[speaker] == gender for speaker in speakers) < 2 for gender in ("M", "F")):
        raise ValueError("Need at least two eligible speakers of each gender")
    rng = random.Random(seed)
    enrollment, probes = {}, {}
    for speaker in speakers:
        candidates = sorted(groups[speaker])
        probes[speaker] = rng.sample(candidates, 2)
        enrollment[speaker] = [uid for uid in candidates if uid not in probes[speaker]]
    trials = []
    for speaker in speakers:
        for uid in probes[speaker]:
            trials.append({"enroll_speaker": speaker, "probe_id": uid, "probe_speaker": speaker,
                           "probe_gender": genders[speaker], "label": "target"})
        for gender in ("M", "F"):
            other = rng.choice([s for s in speakers if s != speaker and genders[s] == gender])
            trials.append({"enroll_speaker": speaker, "probe_id": rng.choice(probes[other]),
                           "probe_speaker": other, "probe_gender": gender, "label": "nontarget"})
    return {"schema": 1, "corpus": "librispeech", "split": SPLIT, "seed": seed,
            "duration_seconds": [5, 15], "enrollment": enrollment, "probes": probes,
            "excluded_speakers": [s for s in all_speakers if s not in speakers],
            "enrollment_policy": "mean all original eligible non-probe embeddings per speaker, then L2 normalize",
            "trial_policy": "one speaker template; 2 targets + 1 male and 1 female impostor",
            "trials": trials}


def normalise(values):
    values = [float(value) for value in values]
    norm = math.hypot(*values)
    if not values or not all(math.isfinite(value) for value in values) or not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid ECAPA embedding")
    return [value / norm for value in values]


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("Embedding dimensions differ")
    return math.fsum(x * y for x, y in zip(a, b))


def mean_template(vectors):
    total, count = None, 0
    for vector in vectors:
        vector = normalise(vector)
        if total is None:
            total = [0.0] * len(vector)
        if len(vector) != len(total):
            raise ValueError("Enrollment embedding dimensions differ")
        total = [a + b for a, b in zip(total, vector)]
        count += 1
    if count == 0:
        raise ValueError("Empty enrollment")
    return normalise(total)


class EmbeddingCache:
    """FP32 vectors keyed by model/runtime identity and audio path/size/mtime."""

    def __init__(self, path, namespace):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.namespace, self.pending = namespace, 0
        self.db.execute("CREATE TABLE IF NOT EXISTS ecapa_v1 (key TEXT PRIMARY KEY, path TEXT, dim INTEGER, vector BLOB)")
        self.db.commit()

    def key(self, path):
        return digest_json({"namespace": self.namespace, "audio": file_identity(path)})

    def get(self, path):
        row = self.db.execute("SELECT dim, vector FROM ecapa_v1 WHERE key=?", (self.key(path),)).fetchone()
        if row is None:
            return None
        dim, blob = row
        if dim < 1 or len(blob) != dim * 4:
            raise ValueError(f"Corrupt embedding cache entry: {path}")
        return list(struct.unpack(f"<{dim}f", blob))

    def put(self, path, values):
        values = normalise(values)
        blob = struct.pack(f"<{len(values)}f", *values)
        self.db.execute("INSERT OR REPLACE INTO ecapa_v1 VALUES (?, ?, ?, ?)",
                        (self.key(path), str(path.resolve()), len(values), blob))
        self.pending += 1
        if self.pending >= 100:
            self.db.commit()
            self.pending = 0
        # Fresh computation and later cache hits use exactly the same FP32 bytes.
        return list(struct.unpack(f"<{len(values)}f", blob))

    def close(self):
        self.db.commit()
        self.db.close()


class CachedEmbedder:
    def __init__(self, cache, factory):
        self.cache, self.factory, self.encoder = cache, factory, None
        self.hits, self.computed = 0, 0

    def __call__(self, path):
        values = self.cache.get(path)
        if values is None:
            if self.encoder is None:
                self.encoder = self.factory()
            value = self.encoder(path)
            values = self.cache.put(path, value.tolist() if hasattr(value, "tolist") else value)
            self.computed += 1
        else:
            self.hits += 1
        return normalise(values)


def find_model_cache(root, explicit=None):
    def complete(cache):
        snapshot = cache / HF_MODEL_DIR / "snapshots" / REVISION
        return all((snapshot / name).is_file() for name in MODEL_FILES)
    if explicit is not None:
        if not complete(explicit):
            raise FileNotFoundError(f"Incomplete local ECAPA snapshot under HF cache root: {explicit}")
        return explicit
    candidates = [root / "cache", Path.home() / ".cache/huggingface/hub"]
    for variable in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(variable):
            candidates.append(Path(os.environ[variable]))
    if os.environ.get("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]) / "hub")
    for parent in (root / "cache", root / "models"):
        if parent.is_dir():
            candidates.extend(path.parents[2] for path in sorted(parent.glob(f"**/{HF_MODEL_DIR}/snapshots/{REVISION}")))
    for cache in candidates:
        if complete(cache):
            return cache.resolve()
    raise FileNotFoundError("No complete local ECAPA snapshot found. Pass --cache-dir with the HF cache root used by prior A-EER evaluation.")


def check_export(records, directory):
    config = json.loads((directory / "export.json").read_text())
    complete = json.loads((directory / "complete.json").read_text())
    selection = json.loads((directory / "selection.json").read_text())
    if complete != {"count": len(records), "config_sha256": digest_json(config)}:
        raise ValueError("Anonymous ASR export is incomplete or changed")
    if config["selection_sha256"] != digest_json(selection):
        raise ValueError("Anonymous export selection fingerprint mismatch")
    fields = lambda rows: [(r["id"], r["speaker"], r["text"], r["audio"]) for r in rows]
    if fields(records) != fields(selection):
        raise ValueError("Original corpus and exported ASR selection differ")
    return config


def score_trials(protocol, templates, embeddings):
    rows = []
    for trial in protocol["trials"]:
        template = templates[trial["enroll_speaker"]]
        scores = {variant: cosine(template, embedding) for variant, embedding in embeddings[trial["probe_id"]].items()}
        rows.append({**trial, "scores": scores})
    summary = {}
    for variant in ("original", "anonymized"):
        positive = [row["scores"][variant] for row in rows if row["label"] == "target"]
        negative = [row["scores"][variant] for row in rows if row["label"] == "nontarget"]
        summary[variant] = {"a_eer_percent": 100 * equal_error_rate(positive, negative),
                            "targets": len(positive), "nontargets": len(negative)}
    return summary, rows


def evaluate(args):
    import soundfile

    audio_root = args.audio_root or args.root / "datasets/LibriSpeech"
    export_dir = args.export_dir or args.root / "datasets/asr100-anonymized"
    model_cache = find_model_cache(args.root, args.cache_dir)
    records = read_records(audio_root, SPLIT, COUNTS[SPLIT])
    if len({row["speaker"] for row in records}) != EXPECTED_SPEAKERS:
        raise ValueError(f"Expected {EXPECTED_SPEAKERS} original train-clean-100 speakers")
    export = check_export(records, export_dir)
    genders = read_genders(audio_root, args.root / "datasets/librispeech-archives")
    for i, row in enumerate(records, 1):
        info = soundfile.info(row["audio"]["path"])
        if info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
            raise ValueError(f"Expected nonempty 16k mono original audio: {row['id']}")
        row["frames"], row["seconds"] = info.frames, info.frames / info.samplerate
        if i % 2000 == 0:
            print(f"Inspected {i:,}/{len(records):,} original audio headers", flush=True)
    by_id = {row["id"]: row for row in records}
    protocol = select_protocol(records, genders, args.seed)
    probe_ids = sorted(uid for values in protocol["probes"].values() for uid in values)
    anonymous = {uid: export_dir / "wav" / f"{uid}.wav" for uid in probe_ids}
    for uid, path in anonymous.items():
        if not wav_ready(path, by_id[uid]["frames"]):
            raise ValueError(f"Missing/invalid anonymous probe WAV or duration mismatch: {path}")
    packages = {name: importlib.metadata.version(name) for name in
                ("torch", "torchaudio", "speechbrain", "soundfile")}
    identity = {"model": MODEL, "revision": REVISION, "sample_rate": 16000,
                "packages": packages, "embedder_sha256": digest_file(Path(__file__).with_name("evaluate_f3va_speaker.py"))}
    config = {"schema": 1, "scope": "Table III style privacy evaluation on LibriSpeech train-clean-100",
              "audio_root": str(audio_root), "export_dir": str(export_dir), "export_config": export,
              "seed": args.seed, "original_records_sha256": digest_json(records),
              "export_sha256": digest_json(export), "protocol_sha256": digest_json(protocol),
              "anonymous_probes_sha256": digest_json([file_identity(anonymous[uid]) for uid in probe_ids]),
              "ecapa": identity, "device": args.device}
    config_guard(args.out_dir / "config.json", config)
    atomic_json(args.out_dir / "protocol.json", protocol)
    total = sum(map(len, protocol["enrollment"].values()))
    print(f"Protocol: {len(protocol['enrollment'])} speakers, {len(probe_ids)} probes, "
          f"{len(protocol['trials'])} trials, {total:,} disjoint original enrollment utterances; "
          f"excluded speakers={protocol['excluded_speakers']}", flush=True)
    print(f"Local ECAPA cache: {model_cache}", flush=True)
    database = args.embedding_cache or args.root / "cache/asr100-aeer-ecapa-v1.sqlite3"
    cache = EmbeddingCache(database, digest_json(identity))
    embed = CachedEmbedder(cache, lambda: make_embedder(model_cache, args.device))
    done = 0

    def enroll_vectors(uids):
        nonlocal done
        for uid in uids:
            yield embed(Path(by_id[uid]["audio"]["path"]))
            done += 1
            if done % 100 == 0 or done == total:
                print(f"Enrollment ECAPA {done:,}/{total:,}; cache hits={embed.hits:,}, computed={embed.computed:,}", flush=True)

    try:
        templates = {speaker: mean_template(enroll_vectors(uids)) for speaker, uids in protocol["enrollment"].items()}
        embeddings = {}
        for i, uid in enumerate(probe_ids, 1):
            embeddings[uid] = {"original": embed(Path(by_id[uid]["audio"]["path"])), "anonymized": embed(anonymous[uid])}
            if i % 100 == 0 or i == len(probe_ids):
                print(f"Probe ECAPA {i}/{len(probe_ids)}; cache hits={embed.hits:,}, computed={embed.computed:,}", flush=True)
        summary, trials = score_trials(protocol, templates, embeddings)
    finally:
        cache.close()
    output = args.out_dir / "a-eer.json"
    atomic_json(output, {"config": config, "enrollment": "original, speaker-level mean, disjoint from probes",
                         "protocol": str(args.out_dir / "protocol.json"), "model_cache": str(model_cache),
                         "embedding_cache": str(database), "summary": summary, "trials": trials})
    for variant, value in summary.items():
        print(f"{variant:12s} A-EER {value['a_eer_percent']:6.2f}% "
              f"({value['targets']} target, {value['nontargets']} nontarget)", flush=True)
    print(f"Report: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, help="Existing HF cache root containing the pinned ECAPA snapshot")
    parser.add_argument("--embedding-cache", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    # Prior A-EER runs already downloaded this pinned model. Avoid a new HF API
    # handshake on the server with intermittent TLS failures.
    os.environ["HF_HUB_OFFLINE"] = "1"
    evaluate(args)


if __name__ == "__main__":
    main()
