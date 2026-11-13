"""Prepare the nested 1,024-utterance LibriSpeech-600 DiT pilot."""

import argparse
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path


HF = "https://huggingface.co"
REVISION = "0dbc87b26bacc0947b5fb1bd1744c167910efad1"
SHARDS = {
    "0000.parquet": "bc919b3e2e4c486972a75337534247e8452dee1ff1b676943876b9bb71d61c1f",
    "0020.parquet": "2092ee6392f646dc10927a879af49bcb891c2065d6afb710fefaa0a4b3abe150",
}
BASELINE = Path("features/f3-train-pilot")
DEV = Path("features/f3-dev-validation/features")


def fetch(url, path, sha256=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        partial = path.with_suffix(path.suffix + ".part")
        command = ["curl", "-fL", "-C", "-", "--connect-timeout", "30",
                   "--speed-limit", "1024", "--speed-time", "90", "-o", str(partial), url]
        for attempt in range(1, 6):
            try:
                subprocess.run(command, check=True)
                break
            except subprocess.CalledProcessError as error:
                if attempt == 5 or error.returncode not in {5, 6, 7, 18, 28, 52, 55, 56, 92}:
                    raise
                offset = partial.stat().st_size if partial.exists() else 0
                print(f"{path.name}: curl exited {error.returncode}; "
                      f"retrying from {offset:,} bytes (attempt {attempt + 1}/5)", flush=True)
                time.sleep(5 * attempt)
        partial.replace(path)
    if sha256:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch for {path}. Move the corrupt file aside and rerun.")


def parquet_rows(path, columns):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
        yield from batch.to_pylist()


def candidates(shards, excluded):
    import soundfile as sf

    seen = set()
    for shard in shards:
        for row in parquet_rows(shard, ["id", "speaker_id", "chapter_id", "text", "audio"]):
            uid = row["id"]
            speaker, chapter = str(row["speaker_id"]), str(row["chapter_id"])
            if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", uid) or uid.split("-")[:2] != [speaker, chapter]:
                raise ValueError(f"Unexpected LibriSpeech ID: {uid}")
            if uid in seen:
                raise ValueError(f"Duplicate LibriSpeech ID: {uid}")
            seen.add(uid)
            if speaker in excluded:
                continue
            audio = row["audio"]["bytes"]
            if not audio or not audio.startswith(b"fLaC"):
                raise ValueError(f"Missing FLAC payload for {uid}")
            info = sf.info(io.BytesIO(audio))
            if info.samplerate <= info.frames <= 8 * info.samplerate:
                yield dict(id=uid, speaker=speaker, chapter=chapter, text=row["text"],
                           audio=f"{speaker}/{chapter}/{uid}.flac", subset="train-other-500",
                           source_shard=shard.name)


def round_robin(groups, rng):
    keys = sorted(groups)
    rng.shuffle(keys)
    queues = deque(iter(groups[key]) for key in keys)
    while queues:
        queue = queues.popleft()
        item = next(queue, None)
        if item is not None:
            yield item
            queues.append(queue)


def select(records, count, seed):
    groups = defaultdict(lambda: defaultdict(list))
    for item in records:
        groups[item["speaker"]][item["chapter"]].append(item)
    rng = random.Random(seed)
    for speaker in sorted(groups):
        for chapter in sorted(groups[speaker]):
            items = groups[speaker][chapter]
            items.sort(key=lambda item: item["id"])
            rng.shuffle(items)
    by_speaker = {speaker: list(round_robin(groups[speaker], rng)) for speaker in sorted(groups)}
    selected = []
    for item in round_robin(by_speaker, rng):
        selected.append(item)
        if len(selected) == count:
            return selected
    raise ValueError(f"Only {len(selected)} eligible new utterances for {count} slots")


def write_audio(shards, records, root):
    missing = {item["id"]: root / item["audio"] for item in records
               if not (root / item["audio"]).is_file()}
    for shard in shards:
        if not missing:
            break
        for row in parquet_rows(shard, ["id", "audio"]):
            path = missing.pop(row["id"], None)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".tmp")
                partial.write_bytes(row["audio"]["bytes"])
                partial.replace(path)
    if missing:
        raise ValueError(f"Missing selected audio: {sorted(missing)}")


def prepare_models(root):
    sources = {
        "3D-Speaker": ("modelscope/3D-Speaker", "065629c313eaf1a01c65c640c46d77e61e9607b4"),
        "rvc": ("RVC-Project/Retrieval-based-Voice-Conversion-WebUI",
                "81eed5e8f68b6bed1789f682fe78cdd324495afc"),
    }
    for name, (repo, revision) in sources.items():
        destination = root / "upstream" / name
        marker = destination / f".speech-repro-{revision}"
        if not marker.is_file():
            archive = destination / "source.tar.gz"
            fetch(f"https://codeload.github.com/{repo}/tar.gz/{revision}", archive)
            subprocess.run(["tar", "-xzf", str(archive), "--strip-components=1",
                            "-C", str(destination)], check=True)
            marker.touch()
    weights = {
        "hubert/config.json": (f"{HF}/facebook/hubert-large-ll60k/resolve/main/config.json",
                               "52e48f7f44bf7f1be327cc3e82368681acf0cc8c5538d757eae9e6685bfe2b16"),
        "hubert/pytorch_model.bin": (
            f"{HF}/facebook/hubert-large-ll60k/resolve/main/pytorch_model.bin",
            "45a299050945479a68cffe2ab7a63fd08931718ba18f05a42dbb86a5164178e0"),
        "rmvpe/rmvpe.pt": (f"{HF}/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
                           "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"),
        "campplus/campplus.pt": (
            "https://modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced"
            "/resolve/master/campplus_cn_en_common.pt",
            "92f29b94e6948786a26778c9e302525d185bb08c8b9f5252ed98776902840199"),
    }
    for name, (url, digest) in weights.items():
        fetch(url, root / "f3" / name, digest)


def extract(records, audio_root, output, models, *, log_every=25):
    # Keep the feature transforms used to generate the original pilot NPZs.
    import numpy as np
    import torch
    import torchaudio
    from torch.nn import functional as F
    from transformers import HubertModel
    from vocos.feature_extractors import MelSpectrogramFeatures

    os.environ.setdefault("RVC_CUDA_GRAPH", "0")
    sys.path[:0] = [str(models / "upstream/rvc"), str(models / "upstream/3D-Speaker")]
    from infer.rmvpe import RMVPE
    from speakerlab.models.campplus.DTDNN import CAMPPlus

    device = "cuda"
    hubert = HubertModel.from_pretrained(models / "f3/hubert", local_files_only=True).eval().to(device)
    pitch_model = RMVPE(str(models / "f3/rmvpe/rmvpe.pt"), is_half=False, device=device)
    camp = CAMPPlus(feat_dim=80, embedding_size=192).eval().to(device)
    camp.load_state_dict(torch.load(models / "f3/campplus/campplus.pt",
                                   map_location="cpu", weights_only=True))
    mel_extractor = MelSpectrogramFeatures(sample_rate=24000, n_fft=1024, hop_length=256,
                                           n_mels=100).eval().to(device)
    with torch.inference_mode():
        for index, item in enumerate(records, 1):
            audio, rate = torchaudio.load(audio_root / item["audio"])
            audio = audio.mean(dim=0, keepdim=True)
            speech = torchaudio.functional.resample(audio, rate, 16000)
            normalized = F.layer_norm(speech, (speech.shape[-1],)).to(device)
            content = hubert(normalized, output_hidden_states=True).hidden_states[24][0]
            f0 = torch.from_numpy(np.asarray(pitch_model.infer_from_audio(
                speech[0].numpy(), thred=0.03), dtype=np.float32))
            voiced = f0 > 0
            pitch = torch.zeros_like(f0)
            if voiced.any():
                semitones = 12 * torch.log2(f0[voiced] / 440)
                pitch[voiced] = semitones - semitones.median()
            fbank = torchaudio.compliance.kaldi.fbank(speech, num_mel_bins=80,
                                                     sample_frequency=16000, dither=0)
            speaker = camp((fbank - fbank.mean(dim=0))[None].to(device))[0]
            wave = torchaudio.functional.resample(audio, rate, 24000).to(device)
            mel = mel_extractor(wave)[0].T
            tensors = dict(mel=mel, content=content, pitch=pitch, speaker=speaker)
            arrays = {key: value.cpu().numpy().astype(np.float32 if key == "speaker" else np.float16)
                      for key, value in tensors.items()}
            if not all(array.size and np.isfinite(array).all() for array in arrays.values()):
                raise ValueError(f"Invalid features for {item['id']}")
            path = output / f"{item['id']}.npz"
            partial = path.with_suffix(".tmp")
            with partial.open("wb") as stream:
                np.savez(stream, **arrays)
            partial.replace(path)
            if index == 1 or index % log_every == 0 or index == len(records):
                print(f"Extracted {index}/{len(records)} pending utterances", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_dir.resolve()
    dataset = root / "datasets/f3-train-1024"
    output = dataset / "features"

    baseline = [dict(json.loads(line), subset="train-clean-100")
                for line in (BASELINE / "selection.jsonl").read_text(encoding="utf-8").splitlines()]
    baseline_ids = {item["id"] for item in baseline}
    if len(baseline) != 128 or len(baseline_ids) != 128:
        raise ValueError("The baseline manifest must contain 128 distinct utterances")
    if {path.stem for path in (BASELINE / "features").glob("*.npz")} != baseline_ids:
        raise ValueError("Baseline manifest and NPZ filenames differ")
    dev_speakers = {path.stem.split("-")[0] for path in DEV.glob("*.npz")}
    if len(dev_speakers) != 8 or dev_speakers.intersection(item["speaker"] for item in baseline):
        raise ValueError("Expected eight development speakers disjoint from the baseline")

    shards = []
    for name, digest in SHARDS.items():
        path = root / "datasets/librispeech-train-other-500" / name
        fetch(f"{HF}/datasets/openslr/librispeech_asr/resolve/{REVISION}/other/train.500/{name}",
              path, digest)
        shards.append(path)
    additions = select(candidates(shards, dev_speakers), count=896, seed=2026)
    selected = baseline + additions
    selected_ids = {item["id"] for item in selected}
    if len(selected_ids) != 1024:
        raise ValueError("Expected exactly 1,024 distinct selected utterances")
    print(f"Selected {len(selected_ids)} utterances from "
          f"{len({item['speaker'] for item in selected})} speakers "
          f"(128 clean, 896 other)", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    existing = {path.stem for path in output.rglob("*.npz")}
    if existing - selected_ids:
        raise ValueError(f"Unexpected NPZs in {output}: {sorted(existing - selected_ids)}")
    for uid in sorted(baseline_ids - existing):
        target = output / f"{uid}.npz"
        partial = target.with_suffix(".tmp")
        shutil.copyfile(BASELINE / "features" / target.name, partial)
        partial.replace(target)
    pending = [item for item in additions if item["id"] not in existing]
    if pending:
        models = root / "models"
        write_audio(shards, pending, dataset / "audio")
        prepare_models(models)
        extract(pending, dataset / "audio", output, models)
    if {path.stem for path in output.rglob("*.npz")} != selected_ids:
        raise ValueError("Extracted feature IDs do not match the selection")
    manifest = dataset / "selection.jsonl"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(item) + "\n" for item in selected), encoding="utf-8")
    temporary.replace(manifest)
    print(f"Ready: 1,024 feature files in {output}", flush=True)


if __name__ == "__main__":
    main()
