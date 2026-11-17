"""Compare speaker similarity for paired F3-VA renders with ECAPA-TDNN."""

import argparse
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

from evaluate_f3va_wer import paired_inputs


MODEL = "speechbrain/spkrec-ecapa-voxceleb"
REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
MODEL_FILES = (
    "hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt",
    "classifier.ckpt", "label_encoder.txt",
)
SAMPLE_RATE = 16000


def prepare_trials(render_dirs, dev_clean, duration):
    runs = {str(path.resolve()): paired_inputs(path, dev_clean) for path in render_dirs}
    if len(runs) != len(render_dirs):
        raise ValueError("Pass each render directory once")
    first = next(iter(runs.values()))
    expected = {uid: reference for uid, reference, _ in first}
    for name, examples in runs.items():
        if {uid: reference for uid, reference, _ in examples} != expected:
            raise ValueError(f"Render run has different evaluation utterances or references: {name}")

    probes = defaultdict(set)
    for uid in expected:
        speaker, chapter, _ = uid.split("-")
        probes[speaker].add(chapter)
    if len(probes) < 2:
        raise ValueError("Need at least two speakers for different-speaker controls")
    enrollment = {}
    for speaker, probe_chapters in sorted(probes.items()):
        candidates = []
        for path in sorted((dev_clean / speaker).glob("*/*.flac")):
            if path.stem in expected:
                continue
            seconds = duration(path)
            if seconds >= 3:
                candidates.append((path.parent.name in probe_chapters, abs(seconds - 6), path))
        if len(candidates) < 2:
            raise ValueError(f"Need two non-probe enrollment recordings >= 3 s for speaker {speaker}")
        enrollment[speaker] = [path for _, _, path in sorted(candidates)[:2]]
    return runs, enrollment


def scores_for(embedding, original, speaker, templates):
    same = float(embedding @ templates[speaker])
    different = {other: float(embedding @ template) for other, template in templates.items()
                 if other != speaker}
    best_other = max(different.values())
    return {
        "same_speaker_cosine": same,
        "different_speaker_cosines": different,
        "same_minus_best_other": same - best_other,
        "source_utterance_cosine": float(embedding @ original),
    }


def summarize(rows):
    scores = [row["scores"] for row in rows]
    summary = {}
    for variant in scores[0]:
        values = [row[variant] for row in scores]
        same = [value["same_speaker_cosine"] for value in values]
        summary[variant] = {
            "same_speaker_mean": mean(same),
            "same_speaker_median": median(same),
            "different_speaker_mean": mean(
                score for value in values for score in value["different_speaker_cosines"].values()
            ),
            "mean_same_minus_best_other": mean(value["same_minus_best_other"] for value in values),
            "source_utterance_mean": mean(value["source_utterance_cosine"] for value in values),
            "top1_correct": sum(value["same_minus_best_other"] > 0 for value in values),
            "probe_count": len(values),
        }
    transitions = [
        ("original", "oracle_mel"), ("oracle_mel", "original_speaker"),
        ("original_speaker", "anonymized"),
    ]
    deltas = {f"{before}_to_{after}": mean(
        row[after]["same_speaker_cosine"] - row[before]["same_speaker_cosine"] for row in scores
    ) for before, after in transitions if after in summary}
    return summary, deltas


def make_embedder(cache_dir, device):
    import soundfile
    import torch
    from huggingface_hub import snapshot_download
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    from torchaudio.functional import resample

    print(f"Loading {MODEL} on {device}", flush=True)
    snapshot = snapshot_download(
        MODEL, revision=REVISION, allow_patterns=list(MODEL_FILES),
        cache_dir=str(cache_dir.resolve()),
    )
    encoder = EncoderClassifier.from_hparams(
        source=snapshot, savedir=snapshot, overrides={"pretrained_path": snapshot},
        local_strategy=LocalStrategy.NO_LINK, run_opts={"device": device},
    )

    @lru_cache(maxsize=1024)
    @torch.inference_mode()
    def embed(path):
        samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
        mono = torch.from_numpy(samples.mean(axis=1))
        if not mono.numel() or not torch.isfinite(mono).all():
            raise ValueError(f"Empty or nonfinite audio: {path}")
        waveform = resample(mono, rate, SAMPLE_RATE).unsqueeze(0)
        vector = encoder.encode_batch(waveform.to(device), normalize=False).flatten().float().cpu()
        norm = float(vector.norm())
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"Invalid speaker embedding: {path}")
        return vector / norm

    return embed


def evaluate(args):
    import soundfile
    import speechbrain
    import torch

    runs, enrollment = prepare_trials(args.renders, args.dev_clean,
                                      lambda path: soundfile.info(path).duration)
    embed = make_embedder(args.cache_dir, args.device)
    templates = {
        speaker: torch.nn.functional.normalize(torch.stack([embed(path) for path in paths]).mean(0), dim=0)
        for speaker, paths in enrollment.items()
    }
    report = {
        "model": MODEL, "revision": REVISION, "speechbrain_version": speechbrain.__version__,
        "sample_rate": SAMPLE_RATE, "device": args.device,
        "enrollment": {speaker: list(map(str, paths)) for speaker, paths in enrollment.items()},
        "runs": {},
    }
    for name, examples in runs.items():
        rows = []
        for uid, _, paths in examples:
            speaker = uid.split("-", 1)[0]
            original = embed(paths["original"])
            scores = {variant: scores_for(embed(path), original, speaker, templates)
                      for variant, path in paths.items()}
            rows.append({"utterance_id": uid, "speaker_id": speaker, "scores": scores})
        summary, deltas = summarize(rows)
        report["runs"][name] = {"summary": summary, "paired_mean_deltas": deltas, "utterances": rows}
        print(f"\n{name}", flush=True)
        print(f"{'variant':18s} {'same':>8s} {'other':>8s} {'margin':>8s} {'source':>8s} {'top1':>8s}")
        for variant, stats in summary.items():
            top1 = f"{stats['top1_correct']}/{stats['probe_count']}"
            print(f"{variant:18s} {stats['same_speaker_mean']:8.4f} "
                  f"{stats['different_speaker_mean']:8.4f} {stats['mean_same_minus_best_other']:8.4f} "
                  f"{stats['source_utterance_mean']:8.4f} {top1:>8s}")
        for transition, delta in deltas.items():
            print(f"{transition}: {delta:+.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Report: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renders", type=Path, nargs="+", required=True)
    parser.add_argument("--dev-clean", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True, help="ECAPA model download cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        evaluate(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
