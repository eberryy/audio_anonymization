"""Export paired oracle, reconstruction, and generated/real speaker swaps for WER."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import torch

from f3va_data import DEV_DIR, SPEAKER_DIM, Features, collate_acoustic, read_array
from f3va_models import AcousticFlow, SpeakerFlow, integrate
from f3va_training import setup_device
from evaluate_f3va_real_speaker import choose_real_speakers, speaker_id


def load_model(path, stage, model_class, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["stage"] != stage:
        raise ValueError(f"Expected a {stage} checkpoint at {path}")
    model = model_class(**config["model_kwargs"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def utterance_rng(device, seed, utterance_id, kind):
    key = f"{seed}:{utterance_id}:{kind}".encode()
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return torch.Generator(device=device).manual_seed(value)


def write_wav(vocoder, mel, path):
    audio = vocoder.decode(mel.transpose(1, 2)).flatten().float()
    if not audio.numel() or not torch.isfinite(audio).all():
        raise FloatingPointError(f"Empty or nonfinite audio for {path}")
    clipped = (audio.abs() > 1).sum().item()
    pcm = (audio.clamp(-1, 1) * 32767).round().cpu().numpy().astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
    return clipped


@torch.inference_mode()
def render(args):
    try:
        from vocos import Vocos
    except ImportError as error:
        raise SystemExit("Install the optional Vocos dependencies in docs/research/F3VA_REPRODUCTION.md.") from error

    device = setup_device(args.device, args.precision)
    dataset = Features(args.features)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError(f"Choose an empty --out-dir: {args.out_dir}")
    paths = dataset.paths[:args.limit]
    real_speaker_features = getattr(args, "real_speaker_features", None)
    if real_speaker_features and args.speaker:
        raise ValueError("Choose either generated or real speaker replacement")
    donors = (choose_real_speakers(real_speaker_features, [p.stem for p in paths], args.seed)
              if real_speaker_features else {})
    model = load_model(args.dit, "dit", AcousticFlow, device)
    anonymizer = load_model(args.speaker, "speaker", SpeakerFlow, device) if args.speaker else None
    vocoder = Vocos.from_pretrained(args.vocos_model, revision=args.vocos_revision).to(device).eval()
    for index, path in enumerate(paths):
        batch = collate_acoustic([dataset[index]]).to(device)
        initial = torch.randn(batch.mel.shape, device=device,
                              generator=utterance_rng(device, args.seed, path.stem, "mel"))
        variants = {"oracle_mel": batch.mel}
        if anonymizer is not None:
            rng = utterance_rng(device, args.seed, path.stem, "speaker")
            replacement = anonymizer.anonymize(batch.speaker, args.weight, args.steps, rng)
        speakers = {"original_speaker": batch.speaker}
        if anonymizer is not None:
            speakers["anonymized"] = replacement
        if donors:
            # Preserve the exact raw feature scale used during DiT training.
            with np.load(donors[path.stem], allow_pickle=False) as archive:
                donor = read_array(archive, "speaker", (SPEAKER_DIM,), donors[path.stem])
            speakers["real_speaker"] = donor.unsqueeze(0).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            features, mask, _, _, _ = model.encode(batch)
            for name, speaker in speakers.items():
                def velocity(noisy, time):
                    return model.velocity(noisy, time, features, speaker, mask)

                variants[name] = integrate(velocity, initial, 0, 1, args.steps)
        clipped = {name: write_wav(vocoder, mel, args.out_dir / name / f"{path.stem}.wav")
                   for name, mel in variants.items()}
        print(f"{path.stem}: clipped samples {clipped}", flush=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["utterance_ids"] = [path.stem for path in paths]
    if donors:
        config["real_speaker_sources"] = {
            uid: {"speaker_id": speaker_id(path.stem), "utterance_id": path.stem,
                  "features": str(path)} for uid, path in donors.items()
        }
        config["real_speaker_policy"] = "uniform different speaker, then uniform utterance"
    (args.out_dir / "render.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEV_DIR)
    parser.add_argument("--dit", type=Path, required=True)
    replacement = parser.add_mutually_exclusive_group()
    replacement.add_argument("--speaker", type=Path)
    replacement.add_argument("--real-speaker-features", type=Path,
                             help="Use another LibriSpeech speaker's raw training embedding")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--weight", type=float, default=-0.5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--vocos-model", default="charactr/vocos-mel-24khz")
    parser.add_argument("--vocos-revision", default="e7e2fcf")
    args = parser.parse_args()
    if (args.steps < 1 or args.seed < 0 or not -1 <= args.weight <= 1
            or (args.limit is not None and args.limit < 1)):
        parser.error("Steps and limit must be positive, seed nonnegative, and weight in [-1, 1].")
    render(args)


if __name__ == "__main__":
    main()
