"""Download the external models needed by the SECA execution wrapper."""

import json
import shutil
from pathlib import Path

import torchaudio
from huggingface_hub import HfApi, hf_hub_download


def main():
    assets = [
        ("SWivid/F5-TTS", "model", "F5TTS_v1_Base/model_1250000.safetensors", "models/seca/f5-base.safetensors"),
        ("flair/ner-english-large", "model", "pytorch_model.bin", "models/seca/flair-ner-english-large.bin"),
        ("unimelb-nlp/wikiann", "dataset", "en/train-00000-of-00001.parquet", "datasets/wikiann/en-train.parquet"),
    ]
    api = HfApi()
    versions = []
    for repo, kind, name, destination in assets:
        info = api.repo_info(repo, repo_type=kind)
        cached = hf_hub_download(repo, filename=name, repo_type=kind, revision=info.sha)
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
        versions.append(dict(repository=repo, revision=info.sha, file=name, path=destination))
    revision = api.repo_info("charactr/vocos-mel-24khz").sha
    for name in ("config.yaml", "pytorch_model.bin"):
        cached = hf_hub_download("charactr/vocos-mel-24khz", filename=name, revision=revision)
        destination = Path("models/vocos") / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, destination)
    versions.append(dict(repository="charactr/vocos-mel-24khz", revision=revision))
    torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.get_model()
    Path("models/seca/assets.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
    print("SECA assets prepared. Exact downloaded revisions are recorded in models/seca/assets.json.")


if __name__ == "__main__":
    main()
