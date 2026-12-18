"""Run a LibriSpeech WER control using real training-speaker embeddings."""

import argparse
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


LIBRISPEECH_ID = re.compile(r"([0-9]+)-[0-9]+-[0-9]+")


def speaker_id(uid):
    match = LIBRISPEECH_ID.fullmatch(uid)
    if match is None:
        raise ValueError(f"Real-speaker control requires LibriSpeech IDs: {uid!r}")
    return match[1]


def choose_real_speakers(directory, utterance_ids, seed):
    """Choose a speaker uniformly, then one of their utterances, excluding self."""
    groups = defaultdict(list)
    for path in sorted(directory.rglob("*.npz")):
        groups[speaker_id(path.stem)].append(path)
    if not groups:
        raise ValueError(f"No donor NPZs in {directory}")
    speakers = sorted(groups)
    choices = {}
    for uid in utterance_ids:
        candidates = [speaker for speaker in speakers if speaker != speaker_id(uid)]
        if not candidates:
            raise ValueError(f"No different donor speaker for {uid}")
        # A separate RNG per source keeps assignments stable if the subset changes.
        rng = random.Random(f"{seed}:{uid}:real-speaker")
        donor = rng.choice(candidates)
        choices[uid] = rng.choice(groups[donor])
    return choices


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_whisper(model, cache_dir, data_root):
    if Path(model).is_file():
        return str(Path(model).resolve())
    if "/" in model or "\\" in model or model.endswith(".pt"):
        raise FileNotFoundError(f"Missing Whisper weights: {model}")
    roots = [cache_dir] if cache_dir else [Path.home() / ".cache/whisper", data_root,
                                         Path.home() / ".cache"]
    for root in roots:
        if root.is_dir():
            path = next(root.rglob(f"{model}.pt"), None)
            if path is not None:
                return str(path.resolve())
    raise FileNotFoundError(f"Cached {model}.pt not found; pass --whisper-cache or --whisper-model")


def run_control(args):
    reference_dir = args.reference_renders.resolve()
    reference = read_json(reference_dir / "render.json")
    previous_wer = read_json(reference_dir / "wer.json")
    if previous_wer.get("corpus", "librispeech") != "librispeech":
        raise ValueError("This control currently supports LibriSpeech only")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError(f"Choose an empty --out-dir: {args.out_dir}")
    if not Path(reference["dit"]).is_file():
        raise FileNotFoundError(reference["dit"])
    if not args.real_speaker_features.is_dir():
        raise FileNotFoundError(args.real_speaker_features)
    feature_ids = [path.stem for path in sorted(Path(reference["features"]).rglob("*.npz"))]
    if feature_ids[:reference.get("limit")] != reference["utterance_ids"]:
        raise ValueError("Feature subset changed since the reference render")
    if [row["utterance_id"] for row in previous_wer["utterances"]] != reference["utterance_ids"]:
        raise ValueError("Reference render and WER utterance IDs differ")
    audio_dir = Path(previous_wer["utterances"][0]["scores"]["original"]["audio"]).parents[2]
    if not audio_dir.is_dir():
        raise FileNotFoundError(audio_dir)
    whisper = find_whisper(args.whisper_model or previous_wer["asr"]["model"],
                           args.whisper_cache, reference_dir.parents[2])
    script_dir = Path(__file__).resolve().parent

    def run(script, values):
        command = [sys.executable, "-u", str(script_dir / script)]
        for name, value in values.items():
            if value is not None:
                command.extend(("--" + name.replace("_", "-"), str(value)))
        subprocess.run(command, check=True)

    # Reuse every rendering parameter that can affect acoustic reconstruction.
    render_args = {key: reference[key] for key in
                   ("features", "dit", "steps", "weight", "seed", "limit", "device",
                    "precision", "vocos_model", "vocos_revision")}
    render_args.update(out_dir=args.out_dir, real_speaker_features=args.real_speaker_features)
    print(f"Reference: {reference_dir}\nResults: {args.out_dir}", flush=True)
    run("render_f3va.py", render_args)
    run("evaluate_f3va_wer.py", dict(renders=args.out_dir, audio_dir=audio_dir,
                                    corpus="librispeech", model=whisper,
                                    device=reference["device"]))

    result = read_json(args.out_dir / "wer.json")
    current = result["summary"]
    for key in ("package_version", "language", "temperature", "fp16", "normalizer"):
        if result["asr"][key] != previous_wer["asr"][key]:
            raise ValueError(f"ASR setting differs from reference: {key}; compare reports manually")
    if any(score["reference_words"] != current["original"]["reference_words"]
           for score in previous_wer["summary"].values()):
        raise ValueError("Reference word counts differ; compare reports manually")
    comparison = {"reference_renders": str(reference_dir), "summary": dict(current)}
    if "anonymized" in previous_wer["summary"]:
        comparison["summary"]["reference_anonymized"] = previous_wer["summary"]["anonymized"]
    (args.out_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print("\nvariant                     WER", flush=True)
    for name, score in comparison["summary"].items():
        print(f"{name:25s} {score['wer_percent']:6.2f}% "
              f"({score['edits']}/{score['reference_words']})", flush=True)
    print(f"Results: {args.out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-renders", type=Path, required=True)
    parser.add_argument("--real-speaker-features", type=Path, required=True,
                        help="LibriSpeech features used to train the DiT")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--whisper-model", help="Override the cached Whisper model or weight path")
    parser.add_argument("--whisper-cache", type=Path)
    args = parser.parse_args()
    try:
        run_control(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
