"""Small held-out TTS generation check; not the full Table III evaluation."""

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

from prepare_f3va_asr import atomic_json, config_guard, digest_file, digest_json, file_identity
from prepare_f3va_tts import F5_REVISION, exclusive


UID = re.compile(r"[0-9]+-[0-9]+-[0-9]+")


def read_pairs(path, audio_root):
    """The pinned official LibriSpeech-PC cross-sentence list, without text edits."""
    rows, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 6:
            raise ValueError("Expected six tab-separated fields in official TTS pair list")
        prompt, _, prompt_text, target, _, text = fields
        if (not UID.fullmatch(prompt) or not UID.fullmatch(target) or prompt == target
                or prompt.split("-")[0] != target.split("-")[0] or target in seen
                or not prompt_text.strip() or not text.strip()):
            raise ValueError(f"Invalid/duplicate cross-sentence pair: {prompt}, {target}")
        seen.add(target)
        def audio(uid):
            speaker, chapter, _ = uid.split("-")
            return audio_root / speaker / chapter / f"{uid}.flac"
        rows.append({"id": target, "speaker": target.split("-")[0], "prompt_id": prompt,
                     "prompt_text": prompt_text, "text": text,
                     "prompt_audio": str(audio(prompt)), "original_audio": str(audio(target))})
    if not rows:
        raise ValueError("Empty official TTS pair list")
    return rows


def select_pairs(rows, limit, seed):
    """Stable hash order, one example per speaker first; never select using WER."""
    if limit < 1 or limit > len(rows):
        raise ValueError(f"--limit must be in [1, {len(rows)}]")
    ordered = sorted(rows, key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).digest())
    first, rest, speakers = [], [], set()
    for row in ordered:
        if row["speaker"] in speakers:
            rest.append(row)
        else:
            first.append(row)
            speakers.add(row["speaker"])
    return (first + rest)[:limit]


def prompt_plan(prompt_text, target_text, ref_frames, sample_rate=24000, hop=256):
    # Match pinned official get_inference_prompt(tokenizer='char', speed=1).
    if not prompt_text or not target_text or ref_frames < 1:
        raise ValueError("Empty conditioning audio/text")
    if len(prompt_text[-1].encode("utf-8")) == 1:
        prompt_text += " "
    target_text = " " + target_text
    total = ref_frames + int(ref_frames / len(prompt_text.encode("utf-8"))
                             * len(target_text.encode("utf-8")))
    if not 3 * sample_rate // hop <= total <= 40 * sample_rate // hop:
        raise ValueError("Prompt-derived duration outside official 3–40 second range")
    text = prompt_text + target_text
    if total <= max(ref_frames, len(text)):
        raise ValueError("Prompt-derived duration is too short for this text")
    return text, total


def ema_weights(checkpoint):
    if "update" not in checkpoint or "ema_model_state_dict" not in checkpoint:
        raise ValueError("Expected our full training checkpoint with EMA and update")
    weights = {}
    for key, value in checkpoint["ema_model_state_dict"].items():
        if key in {"initted", "step"}:
            continue
        if not key.startswith("ema_model."):
            raise ValueError(f"Unexpected EMA key: {key}")
        key = key[len("ema_model."):]
        if key not in {"mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"}:
            weights[key] = value
    if not weights:
        raise ValueError("Empty EMA weights")
    return weights


def generate(args):
    import sys
    from train_f3va_tts import recipe_check
    recipe_check(args.f5)
    sys.path.insert(0, str(args.f5 / "src"))
    import torch
    import torchaudio
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer
    from huggingface_hub import hf_hub_download
    from vocos import Vocos
    from prepare_vocos_cache import MODEL, REVISION, FILES

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU, e.g. CUDA_VISIBLE_DEVICES=1")
    torch.set_num_threads(1)
    train_config = json.loads((args.checkpoint.parent / "config.json").read_text())
    complete = json.loads((args.data_dir / "complete.json").read_text())
    if (train_config["f5_revision"] != F5_REVISION or train_config["data"] != digest_json(complete)
            or complete["vocab"] != digest_file(args.data_dir / "vocab.txt")
            or train_config["official_config"] != digest_file(args.f5 / "src/f5_tts/configs/F5TTS_v1_Small.yaml")):
        raise ValueError("Training architecture, prepared data or vocabulary differs")
    mel = train_config["mel"]
    if mel["target_sample_rate"] != 24000 or mel["hop_length"] != 256 or mel["mel_spec_type"] != "vocos":
        raise ValueError("Expected this experiment's 24 kHz Vocos configuration")
    vocab, size = get_tokenizer(str(args.data_dir / "vocab.txt"), "custom")
    if size != train_config["vocab_size"] or vocab.get(" ") != 0:
        raise ValueError("Wrong custom character vocabulary")
    pair_list = args.f5 / "data/librispeech_pc_test_clean_cross_sentence.lst"
    rows = select_pairs(read_pairs(pair_list, args.audio_root), args.limit, args.seed)
    training_speakers = {str(r["speaker"]) for r in json.loads((args.data_dir / "selection.json").read_text())}
    if training_speakers & {r["speaker"] for r in rows}:
        raise ValueError("Held-out TTS speakers overlap training speakers")
    for row in rows:
        row["source_files"] = {k: file_identity(Path(row[k])) for k in ("prompt_audio", "original_audio")}
        row["unknown_characters"] = sorted(set(row["prompt_text"] + row["text"]) - set(vocab))
        if any(c.isalnum() for c in row["unknown_characters"]):
            raise ValueError(f"Unseen letters/digits for {row['id']}: {row['unknown_characters']}")
    # Never start a download during this check. Reuse the exact Vocos warmed for export.
    vocos_paths = {name: Path(hf_hub_download(repo_id=MODEL, revision=REVISION, filename=name,
                                            local_files_only=True)) for name in FILES}
    with exclusive(args.output / ".probe.lock"):
        # Training writes model_last atomically; its own lock gives hash/update/weights one identity.
        with exclusive(args.checkpoint.parent / ".train.lock"):
            checkpoint_hash = digest_file(args.checkpoint)
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            update = int(checkpoint["update"])
            if args.expected_update is not None and update != args.expected_update:
                raise ValueError(f"Expected update {args.expected_update}, checkpoint is at {update}")
            weights = ema_weights(checkpoint)
            del checkpoint
        config = {"schema": 1, "kind": "fixed generation diagnostic, not full Table III",
                  "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_hash,
                  "update": update, "weights": "EMA", "training_config": train_config,
                  "vocab_sha256": complete["vocab"], "f5_revision": F5_REVISION,
                  "official_pair_list_sha256": digest_file(pair_list), "selection_seed": args.seed,
                  "rows": rows, "generation": {"seed": args.seed, "steps": args.steps,
                  "ode": "euler", "cfg_strength": 2.0, "sway_sampling_coef": -1.0,
                  "duration": "prompt audio/text byte ratio, speed=1; no target duration",
                  "precision": "fp32", "target_rms": 0.1, "prompt_removed": True},
                  "vocos": {"model": MODEL, "revision": REVISION,
                            "files": {n: digest_file(p) for n, p in vocos_paths.items()}},
                  "code_sha256": digest_file(Path(__file__))}
        # The lock file already exists; write initial config only into an otherwise empty output.
        cfg_path = args.output / "config.json"
        if not cfg_path.exists():
            if any(p.name not in {".probe.lock", "generate.log", "score.log"} for p in args.output.iterdir()):
                raise ValueError("Use an empty probe output directory")
            atomic_json(cfg_path, config)
        else:
            config_guard(cfg_path, config)
        model = CFM(transformer=DiT(**train_config["arch"], text_num_embeds=size,
                                    mel_dim=mel["n_mel_channels"]), mel_spec_kwargs=mel,
                    vocab_char_map=vocab, odeint_kwargs={"method": "euler"})
        model.load_state_dict(weights, strict=True)
        del weights
        model = model.to(device="cuda", dtype=torch.float32).eval()
        vocoder = Vocos.from_hparams(str(vocos_paths["config.yaml"]))
        vocoder.load_state_dict(torch.load(vocos_paths["pytorch_model.bin"], map_location="cpu", weights_only=True))
        vocoder = vocoder.to("cuda").eval()
        (args.output / "wav").mkdir(exist_ok=True)
        started, generated_rows = time.monotonic(), []
        for row in rows:
            ref, rate = torchaudio.load(row["prompt_audio"])
            if ref.shape[0] != 1 or not torch.isfinite(ref).all():
                raise ValueError(f"Expected finite mono prompt: {row['id']}")
            rms = float(ref.square().mean().sqrt())
            if not math.isfinite(rms) or rms <= 0:
                raise ValueError("Silent/nonfinite prompt")
            if rms < 0.1:
                ref = ref * (0.1 / rms)
            if rate != 24000:
                ref = torchaudio.functional.resample(ref, rate, 24000)
            with torch.inference_mode():
                ref_mel = model.mel_spec(ref.to("cuda")).permute(0, 2, 1)
                ref_frames = ref_mel.shape[1]
                text, total = prompt_plan(row["prompt_text"], row["text"], ref_frames)
                generated, trajectory = model.sample(cond=ref_mel, text=[text], duration=total,
                    lens=torch.tensor([ref_frames], device="cuda"), steps=args.steps,
                    cfg_strength=2.0, sway_sampling_coef=-1.0, seed=args.seed)
                wave = vocoder.decode(generated[:, ref_frames:total].permute(0, 2, 1).float()).cpu()
                if rms < 0.1:
                    wave *= rms / 0.1
                del generated, trajectory
            if wave.numel() == 0 or not torch.isfinite(wave).all():
                raise ValueError(f"Empty/nonfinite synthesis: {row['id']}")
            path = args.output / "wav" / f"{row['id']}.wav"
            temporary = path.with_suffix(".tmp.wav")
            torchaudio.save(str(temporary), wave, 24000, encoding="PCM_S", bits_per_sample=16)
            temporary.replace(path)
            generated_rows.append(dict(row, generated_audio=str(path), wav_sha256=digest_file(path),
                                       prompt_frames=ref_frames, total_frames=total,
                                       generated_seconds=wave.shape[-1] / 24000))
            print(f"Generated {len(generated_rows)}/{len(rows)}: {row['id']} "
                  f"({wave.shape[-1]/24000:.2f}s, unknown punctuation={row['unknown_characters']})", flush=True)
        atomic_json(args.output / "generated.json", {"config": digest_json(config), "update": update,
                    "elapsed_seconds": time.monotonic() - started, "rows": generated_rows})
        print(f"Generated EMA update {update}: {args.output}", flush=True)


def score(args):
    import soundfile
    import torch
    import whisper
    from torchaudio.functional import resample
    from whisper.normalizers import EnglishTextNormalizer
    from evaluate_f3va_wer import decoding_options, decoding_seed, word_edits

    config = json.loads((args.output / "config.json").read_text())
    generated = json.loads((args.output / "generated.json").read_text())
    if generated["config"] != digest_json(config) or len(generated["rows"]) != len(config["rows"]):
        raise ValueError("Generation is incomplete or its configuration changed")
    for row, selected in zip(generated["rows"], config["rows"]):
        if any(row.get(k) != v for k, v in selected.items()):
            raise ValueError("Generated pairs differ from fixed selection")
        if digest_file(Path(row["generated_audio"])) != row["wav_sha256"]:
            raise ValueError("Generated waveform changed")
        for key, identity in row["source_files"].items():
            if file_identity(Path(row[key])) != identity:
                raise ValueError("Reference audio changed")
    options = decoding_options("robust", args.device)
    normalizer = EnglishTextNormalizer()
    model = whisper.load_model(str(args.whisper_model), device=args.device)
    totals, rows = {"original": 0, "generated": 0}, []
    for row in generated["rows"]:
        reference = normalizer(row["text"])
        if not reference.split():
            raise ValueError("Empty normalized reference")
        scores = {}
        for variant, key in (("original", "original_audio"), ("generated", "generated_audio")):
            samples, rate = soundfile.read(row[key], dtype="float32", always_2d=True)
            audio = torch.from_numpy(samples.mean(axis=1))
            if not audio.numel() or not torch.isfinite(audio).all():
                raise ValueError(f"Invalid scoring audio: {row[key]}")
            audio = resample(audio, rate, 16000)
            devices = [torch.cuda.current_device()] if args.device == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(decoding_seed(args.seed, row["id"]))
                result = model.transcribe(audio.numpy(), **options)
            hypothesis = result["text"].strip()
            edits = word_edits(reference.split(), normalizer(hypothesis).split())
            totals[variant] += edits
            scores[variant] = {"audio": row[key], "hypothesis": hypothesis, "edits": edits,
                "segments": [{k: s.get(k) for k in ("text", "temperature", "avg_logprob", "compression_ratio")}
                             for s in result.get("segments", [])]}
        rows.append({"id": row["id"], "reference": row["text"], "reference_normalized": reference,
                     "reference_words": len(reference.split()), "scores": scores})
        print(f"{row['id']}: " + ", ".join(f"{v}={s['edits']}/{len(reference.split())}"
                                          for v, s in scores.items()), flush=True)
    words = sum(r["reference_words"] for r in rows)
    summary = {v: {"wer_percent": 100 * e / words, "edits": e, "reference_words": words}
               for v, e in totals.items()}
    atomic_json(args.output / "wer-robust.json", {"generation_config": digest_json(config),
        "checkpoint_update": generated["update"], "count": len(rows), "summary": summary, "utterances": rows,
        "asr": {"model": str(args.whisper_model), "sha256": digest_file(args.whisper_model),
                "package": "openai-whisper", "version": whisper.__version__, "options": options,
                "seed": args.seed, "normalizer": "whisper.EnglishTextNormalizer"},
        "scope": "Diagnostic: OpenAI Whisper robust; differs from official faster-whisper scoring; no SECS/UTMOS"})
    for variant, values in summary.items():
        print(f"{variant:12s} WER {values['wer_percent']:.2f}% ({values['edits']}/{words})", flush=True)
    print(f"Report: {args.output / 'wer-robust.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    gen = actions.add_parser("generate")
    for option in ("checkpoint", "data-dir", "f5", "audio-root"):
        gen.add_argument("--" + option, type=Path, required=True)
    gen.add_argument("--expected-update", type=int)
    gen.add_argument("--limit", type=int, default=16)
    gen.add_argument("--steps", type=int, default=32)
    wer = actions.add_parser("score")
    wer.add_argument("--whisper-model", type=Path, required=True)
    wer.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for sub in (gen, wer):
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.seed < 0 or (args.action == "generate" and args.steps < 1):
        parser.error("Seed must be nonnegative and steps positive")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    globals()[args.action](args)


if __name__ == "__main__":
    main()
