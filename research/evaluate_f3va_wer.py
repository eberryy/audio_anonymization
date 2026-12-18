"""Score paired F3-VA renders against corpus references with Whisper."""

import argparse
import hashlib
import json
import re
from pathlib import Path


RENDER_VARIANTS = ("oracle_mel", "original_speaker", "anonymized")
UTTERANCE_IDS = {"librispeech": re.compile(r"[0-9]+-[0-9]+-[0-9]+"),
                 "libritts": re.compile(r"[0-9]+_[0-9]+_[0-9]+_[0-9]+"),
                 "iemocap": re.compile(r"Ses0([1-5])[FM]_(?:impro|script)[0-9]+(?:_[A-Za-z0-9]+)*_([FM])[0-9]+")}


def read_transcripts(path):
    transcripts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or fields[0] in transcripts:
            raise ValueError(f"Invalid or duplicate transcript in {path}: {line!r}")
        transcripts[fields[0]] = fields[1]
    return transcripts


def iemocap_paths(root, uid):
    session = root / f"Session{uid[4]}"
    dialogue = uid.rsplit("_", 1)[0]
    return (session / "sentences" / "wav" / dialogue / f"{uid}.wav",
            session / "dialog" / "transcriptions" / f"{dialogue}.txt")


def read_iemocap_transcripts(path):
    transcripts = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(r"(\S+)\s+\[[^\]]+\]\s*:\s*(.*)", line.strip())
        if match:
            uid, text = match.groups()
            if uid in transcripts:
                raise ValueError(f"Duplicate transcript for {uid} in {path}")
            transcripts[uid] = text
    return transcripts


def paired_inputs(renders, audio_dir, corpus="librispeech"):
    metadata = json.loads((renders / "render.json").read_text(encoding="utf-8"))
    ids = metadata.get("utterance_ids")
    if (not isinstance(ids, list) or not ids
            or any(not isinstance(uid, str) or not UTTERANCE_IDS[corpus].fullmatch(uid) for uid in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError(f"render.json must contain unique {corpus} utterance_ids")
    variants = list(RENDER_VARIANTS[:2])
    if metadata.get("speaker"):
        variants.append("anonymized")
    if metadata.get("real_speaker_features"):
        variants.append("real_speaker")

    chapters = {}
    examples = []
    for uid in ids:
        if corpus == "iemocap":
            audio, transcript = iemocap_paths(audio_dir, uid)
            if transcript not in chapters:
                chapters[transcript] = read_iemocap_transcripts(transcript)
            if uid not in chapters[transcript]:
                raise ValueError(f"Reference for {uid} is missing from {transcript}")
            reference = chapters[transcript][uid]
            paths = {"original": audio}
        elif corpus == "libritts":
            speaker, chapter, *_ = uid.split("_")
            folder = audio_dir / speaker / chapter
            reference = (folder / f"{uid}.normalized.txt").read_text(encoding="utf-8").strip()
            paths = {"original": folder / f"{uid}.wav"}
        else:
            speaker, chapter, _ = uid.split("-")
            folder = audio_dir / speaker / chapter
            transcript = folder / f"{speaker}-{chapter}.trans.txt"
            if transcript not in chapters:
                chapters[transcript] = read_transcripts(transcript)
            if uid not in chapters[transcript]:
                raise ValueError(f"Reference for {uid} is missing from {transcript}")
            reference = chapters[transcript][uid]
            paths = {"original": folder / f"{uid}.flac"}
        paths.update({variant: renders / variant / f"{uid}.wav" for variant in variants})
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Missing paired audio for {uid}: {path}")
        examples.append((uid, reference, paths))
    return examples


def word_edits(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for index, word in enumerate(reference, start=1):
        current = [index]
        for column, other in enumerate(hypothesis, start=1):
            current.append(min(previous[column] + 1, current[-1] + 1,
                               previous[column - 1] + (word != other)))
        previous = current
    return previous[-1]


def decoding_options(profile, device):
    options = dict(language="en", task="transcribe", temperature=0.0, fp16=device == "cuda")
    if profile == "robust":
        # transcribe removes best_of at t=0 and beam_size at t>0 before decoding.
        options.update(temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), beam_size=5, best_of=5,
                       condition_on_previous_text=False, compression_ratio_threshold=2.4,
                       logprob_threshold=-1.0, no_speech_threshold=0.6)
    elif profile != "greedy":
        raise ValueError(f"Unknown decoding profile: {profile}")
    return options


def decoding_seed(seed, uid):
    # Share the ASR seed across variants, independent of evaluation order or subset.
    key = f"{seed}:{uid}:whisper".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def report_path(args):
    if getattr(args, "utterance_id", None) and not args.output:
        raise ValueError("Use --output with --utterance-id to preserve the full report")
    if args.output:
        return args.output
    name = "wer-robust.json" if getattr(args, "decode_profile", "greedy") == "robust" else "wer.json"
    return args.renders / name


def select_examples(examples, utterance_ids):
    if not utterance_ids:
        return examples
    wanted = set(utterance_ids)
    missing = wanted - {uid for uid, _, _ in examples}
    if missing:
        raise ValueError(f"Unknown utterance IDs: {sorted(missing)}")
    return [row for row in examples if row[0] in wanted]


def evaluate(args):
    # Check the pairing before importing Whisper or starting a model download.
    output = report_path(args)
    profile = getattr(args, "decode_profile", "greedy")
    options = decoding_options(profile, args.device)
    seed = getattr(args, "seed", 2026)
    if seed < 0:
        raise ValueError("ASR seed must be nonnegative")
    examples = select_examples(paired_inputs(args.renders, args.audio_dir, args.corpus),
                               getattr(args, "utterance_id", None))
    import soundfile
    import torch
    import whisper
    from torchaudio.functional import resample
    from whisper.normalizers import EnglishTextNormalizer

    normalizer = EnglishTextNormalizer()
    normalized_references = [normalizer(reference) for _, reference, _ in examples]
    if any(not reference.split() for reference in normalized_references):
        raise ValueError("At least one reference is empty after normalization")
    cache = str(args.download_root) if args.download_root else None
    print(f"Loading Whisper {args.model} on {args.device} for {len(examples)} paired utterances "
          f"(decode_profile={profile})", flush=True)
    model = whisper.load_model(args.model, device=args.device, download_root=cache)

    totals = {variant: 0 for variant in examples[0][2]}
    rows = []
    for (uid, reference, paths), normalized in zip(examples, normalized_references):
        reference_words = normalized.split()
        scores = {}
        for variant, path in paths.items():
            samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
            waveform = torch.from_numpy(samples.mean(axis=1))
            if not waveform.numel() or not torch.isfinite(waveform).all():
                raise ValueError(f"Empty or nonfinite audio: {path}")
            waveform = resample(waveform, rate, whisper.audio.SAMPLE_RATE)
            rng_devices = [torch.cuda.current_device()] if args.device == "cuda" else []
            with torch.random.fork_rng(devices=rng_devices, enabled=profile == "robust"):
                if profile == "robust":
                    torch.manual_seed(decoding_seed(seed, uid))
                result = model.transcribe(waveform.numpy(), **options)
            hypothesis = result["text"].strip()
            hypothesis_normalized = normalizer(hypothesis)
            edits = word_edits(reference_words, hypothesis_normalized.split())
            totals[variant] += edits
            scores[variant] = {
                "audio": str(path), "hypothesis": hypothesis,
                "hypothesis_normalized": hypothesis_normalized, "edits": edits,
                "duration_seconds": len(waveform) / whisper.audio.SAMPLE_RATE,
                "segments": [{key: segment.get(key) for key in
                              ("start", "end", "text", "temperature", "avg_logprob",
                               "compression_ratio", "no_speech_prob")}
                             for segment in result.get("segments", [])],
            }
        rows.append({
            "utterance_id": uid, "reference": reference, "reference_normalized": normalized,
            "reference_words": len(reference_words), "scores": scores,
        })
        print(f"{uid}: " + ", ".join(f"{name}={score['edits']}/{len(reference_words)}"
                                     for name, score in scores.items()), flush=True)

    reference_words = sum(row["reference_words"] for row in rows)
    summary = {name: {"edits": edits, "reference_words": reference_words,
                      "wer_percent": 100 * edits / reference_words} for name, edits in totals.items()}
    report = {
        "corpus": args.corpus,
        "asr": {"model": args.model, "package_version": whisper.__version__, "device": args.device,
                **options, "decode_profile": profile, "seed": seed if profile == "robust" else None,
                "normalizer": "whisper.EnglishTextNormalizer"},
        "utterance_count": len(rows), "summary": summary, "utterances": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, score in summary.items():
        print(f"{name:18s} WER {score['wer_percent']:7.2f}% ({score['edits']}/{reference_words})")
    print(f"Report: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renders", type=Path, default=Path("runs/wer-pilot"))
    parser.add_argument("--audio-dir", "--dev-clean", type=Path, required=True,
                        help="IEMOCAP release root or path to the unpacked LibriSpeech/LibriTTS split")
    parser.add_argument("--corpus", choices=UTTERANCE_IDS, default="librispeech")
    parser.add_argument("--model", default="large-v3", help="Whisper model name or path to local weights")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--download-root", type=Path, help="Whisper weights cache directory")
    parser.add_argument("--decode-profile", choices=("greedy", "robust"), default="greedy",
                        help="robust: beam search, temperature fallback and no cross-window text prompt")
    parser.add_argument("--seed", type=int, default=2026, help="Per-utterance sampling seed for robust decoding")
    parser.add_argument("--utterance-id", action="append", help="Score only these IDs; repeatable, requires --output")
    parser.add_argument("--output", type=Path,
                        help="JSON report path; defaults to wer.json or wer-robust.json for the chosen profile")
    args = parser.parse_args()
    try:
        evaluate(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
