"""Check TTS vocoder, EMA and text conditioning without updating the model."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from evaluate_f3va_tts import ema_weights
from prepare_f3va_asr import atomic_json, digest_file, digest_json, file_identity
from prepare_f3va_tts import F5_REVISION, exclusive


def fixed_rows(rows, count, seed):
    candidates = [r for r in rows if 4 <= r["duration"] <= 8]
    candidates.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).digest())
    chosen, speakers = [], set()
    for row in candidates:
        if row["speaker"] not in speakers:
            chosen.append(row)
            speakers.add(row["speaker"])
        if len(chosen) == count:
            return chosen
    raise ValueError(f"Need {count} distinct speakers with 4–8 second utterances")


def shuffled_text(text, seed):
    chars = list(text)
    random.Random(seed).shuffle(chars)
    changed = "".join(chars)
    if changed == text:
        changed = text[1:] + text[:1]
    if changed == text:
        raise ValueError("Cannot construct a different text control")
    return changed


def suffix_bounds(frames):
    prefix = int(frames * 0.4)
    if not 0 < prefix < frames:
        raise ValueError("Audio too short for prefix/suffix diagnostic")
    return prefix, frames


def compare_predictions(torch, model, mel, text, wrong_text, seed):
    """Same x0, t and audio condition; only change the text, with no CFG dropout."""
    frames = mel.shape[1]
    prefix, _ = suffix_bounds(frames)
    cond = mel.clone()
    cond[:, prefix:] = 0
    generator = torch.Generator(device=mel.device).manual_seed(seed)
    noise = torch.randn(mel.shape, dtype=mel.dtype, device=mel.device, generator=generator)
    target = mel - noise
    mask = torch.ones((1, frames), dtype=torch.bool, device=mel.device)
    from f5_tts.model.utils import list_str_to_idx
    correct = list_str_to_idx([text], model.vocab_char_map).to(mel.device)
    shuffled = list_str_to_idx([wrong_text], model.vocab_char_map).to(mel.device)
    output = []
    for value in (0.2, 0.5, 0.8):
        noisy = (1 - value) * noise + value * mel
        timestep = torch.tensor([value], dtype=mel.dtype, device=mel.device)
        predictions = []
        for tokens in (correct, shuffled):
            pred = model.transformer(x=noisy, cond=cond, text=tokens, time=timestep,
                                     mask=mask, drop_audio_cond=False, drop_text=False, cache=False)
            if not torch.isfinite(pred).all():
                raise FloatingPointError("Nonfinite text-control prediction")
            predictions.append(pred[:, prefix:].float())
        real, wrong = predictions
        truth = target[:, prefix:].float()
        real_loss = float((real - truth).square().mean())
        wrong_loss = float((wrong - truth).square().mean())
        rms_difference = float((real - wrong).square().mean().sqrt())
        relative = rms_difference / max(float(real.square().mean().sqrt()), 1e-12)
        output.append({"t": value, "correct_mse": real_loss, "shuffled_mse": wrong_loss,
                       "shuffled_minus_correct_mse": wrong_loss - real_loss,
                       "prediction_relative_change": relative})
    return output


def generate(args):
    from train_f3va_tts import recipe_check
    recipe_check(args.f5)
    import sys
    sys.path.insert(0, str(args.f5 / "src"))
    import torch
    import torch.utils.checkpoint
    import torchaudio
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer
    from huggingface_hub import hf_hub_download
    from vocos import Vocos
    from prepare_vocos_cache import MODEL, REVISION, FILES

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA device; TTS uses physical GPU1")
    torch.set_num_threads(1)
    config = json.loads((args.checkpoint.parent / "config.json").read_text())
    if config["variant"] != "original":
        raise ValueError("This diagnostic uses original training audio; select the original model checkpoint")
    complete = json.loads((args.data_dir / "complete.json").read_text())
    if (config["f5_revision"] != F5_REVISION or config["data"] != digest_json(complete)
            or complete["vocab"] != digest_file(args.data_dir / "vocab.txt")
            or config["official_config"] != digest_file(args.f5 / "src/f5_tts/configs/F5TTS_v1_Small.yaml")):
        raise ValueError("Wrong recipe, training data, architecture or vocabulary")
    sources = {}
    for split, name in (("train", "selection.json"), ("dev", "dev.json")):
        path = args.data_dir / name
        if digest_file(path) != complete["files"][name]:
            raise ValueError(f"Prepared {split} selection changed")
        sources[split] = fixed_rows(json.loads(path.read_text()), args.per_split, args.seed)
    if {r["speaker"] for r in sources["train"]} & {r["speaker"] for r in sources["dev"]}:
        raise ValueError("Train/dev speaker overlap")
    vocab, size = get_tokenizer(str(args.data_dir / "vocab.txt"), "custom")
    if size != config["vocab_size"] or vocab.get(" ") != 0:
        raise ValueError("Custom vocabulary differs")
    vocos_paths = {n: Path(hf_hub_download(repo_id=MODEL, revision=REVISION, filename=n,
                                         local_files_only=True)) for n in FILES}
    with exclusive(args.output / ".diagnostic.lock"):
        report_path = args.output / "diagnostic.json"
        if report_path.exists() or (args.output / "wav").exists():
            raise ValueError("Use a new diagnostic directory; existing results are preserved")
        with exclusive(args.checkpoint.parent / ".train.lock"):
            checkpoint_hash = digest_file(args.checkpoint)
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            update = int(checkpoint["update"])
            if update != args.expected_update:
                raise ValueError(f"Expected update {args.expected_update}, got {update}")
            weights = {"ema": ema_weights(checkpoint), "online": checkpoint["model_state_dict"]}
            del checkpoint
        arch = dict(config["arch"], checkpoint_activations=False)  # inference only; identical parameters
        model = CFM(transformer=DiT(**arch, text_num_embeds=size, mel_dim=config["mel"]["n_mel_channels"]),
                    mel_spec_kwargs=config["mel"], vocab_char_map=vocab,
                    odeint_kwargs={"method": "euler"}).to(device="cuda", dtype=torch.float32).eval()
        if config["mel"]["target_sample_rate"] != 24000:
            raise ValueError("Expected native 24 kHz training data")
        vocoder = Vocos.from_hparams(str(vocos_paths["config.yaml"]))
        vocoder.load_state_dict(torch.load(vocos_paths["pytorch_model.bin"], map_location="cpu", weights_only=True))
        vocoder = vocoder.to("cuda").eval()
        report = {"schema": 1, "checkpoint_sha256": checkpoint_hash, "checkpoint": str(args.checkpoint),
                  "update": update, "training_config": config, "seed": args.seed,
                  "steps": args.steps, "weights": ["ema", "online"], "dtype": "fp32",
                  "purpose": "inference diagnostic; no training or optimizer updates",
                  "generation_task": "same-utterance suffix inpainting; first 40% real mel retained",
                  "generation_settings": {"ode": "euler", "cfg_strength": 2.0, "sway": -1.0},
                  "text_control": "same characters shuffled; identical audio, noise, t, with CFG dropout disabled",
                  "interpretation": "Text sensitivity is not proof of text/audio alignment; inpainting WER includes a copied prefix",
                  "vocos": {"model": MODEL, "revision": REVISION,
                            "files": {n: digest_file(p) for n, p in vocos_paths.items()}},
                  "code_sha256": digest_file(Path(__file__)), "rows": []}
        (args.output / "wav").mkdir()
        started = time.monotonic()

        def save_wave(wave, path):
            wave = wave.detach().float().cpu()
            if not wave.numel() or not torch.isfinite(wave).all():
                raise ValueError(f"Invalid waveform: {path}")
            stats = {"seconds": wave.shape[-1] / 24000, "rms": float(wave.square().mean().sqrt()),
                     "peak": float(wave.abs().max()), "clip_fraction": float((wave.abs() > 1).float().mean())}
            torchaudio.save(str(path), wave, 24000, encoding="PCM_S", bits_per_sample=16)
            return dict(stats, path=str(path), sha256=digest_file(path))

        with torch.inference_mode():
            cached = []
            for split, selected in sources.items():
                for row in selected:
                    source = Path(row["audio"]["path"])
                    if file_identity(source) != row["audio"]:
                        raise ValueError(f"Source audio changed: {source}")
                    if any(c not in vocab for c in row["text"] if c.isalnum()):
                        raise ValueError(f"Unseen letters/digits: {row['id']}")
                    audio, rate = torchaudio.load(str(source))
                    if rate != 24000 or audio.shape[0] != 1 or not torch.isfinite(audio).all():
                        raise ValueError("Expected finite 24 kHz mono training/dev audio")
                    mel = model.mel_spec(audio.to("cuda")).permute(0, 2, 1)
                    prefix, frames = suffix_bounds(mel.shape[1])
                    uid = row["id"]
                    record = {"id": uid, "split": split, "text": row["text"], "source": row["audio"],
                              "mel_frames": frames, "copied_prefix_frames": prefix,
                              "reference_mel": {"min": float(mel.min()), "max": float(mel.max()),
                                                "mean": float(mel.mean()), "std": float(mel.std())},
                              "audio": {"original": save_wave(audio, args.output / "wav" / f"{split}-{uid}-original.wav"),
                                        "vocos_roundtrip": save_wave(vocoder.decode(mel.permute(0, 2, 1)),
                                            args.output / "wav" / f"{split}-{uid}-vocos.wav")}, "controls": {}}
                    cached.append((record, mel))
                    report["rows"].append(record)
            for mode in ("ema", "online"):
                model.load_state_dict(weights.pop(mode), strict=True)
                for record, mel in cached:
                    text = record["text"]
                    wrong = shuffled_text(text, args.seed)
                    controls = compare_predictions(torch, model, mel, text, wrong, args.seed)
                    record["controls"][mode] = {"shuffled_text": wrong, "times": controls}
                    prefix, frames = suffix_bounds(mel.shape[1])
                    generated, trajectory = model.sample(cond=mel[:, :prefix], text=[text], duration=frames,
                        lens=torch.tensor([prefix], device="cuda"), steps=args.steps, cfg_strength=2.0,
                        sway_sampling_coef=-1.0, seed=args.seed)
                    # Decode the whole inpainted utterance. Prefix is copied, suffix is generated.
                    path = args.output / "wav" / f"{record['split']}-{record['id']}-{mode}-inpaint.wav"
                    record["audio"][mode + "_inpaint"] = save_wave(vocoder.decode(generated.permute(0, 2, 1)), path)
                    record["controls"][mode]["generated_suffix_mel"] = {
                        "min": float(generated[:, prefix:].min()), "max": float(generated[:, prefix:].max()),
                        "mean": float(generated[:, prefix:].mean()), "std": float(generated[:, prefix:].std())}
                    del generated, trajectory
                    print(f"{record['split']} {record['id']} {mode}: " + "; ".join(
                        f"t={c['t']} true={c['correct_mse']:.4f} shuffled={c['shuffled_mse']:.4f} "
                        f"pred_change={c['prediction_relative_change']:.4f}" for c in controls), flush=True)
                    atomic_json(report_path, dict(report, status="running"))
        report.update(status="completed", elapsed_seconds=time.monotonic() - started)
        atomic_json(report_path, report)
        print(f"Diagnostic report: {report_path}", flush=True)
        print("Listen to original -> vocos -> ema/online-inpaint. Prefix is real; suffix must be checked.", flush=True)


def score(args):
    import soundfile
    import torch
    import whisper
    from torchaudio.functional import resample
    from whisper.normalizers import EnglishTextNormalizer
    from evaluate_f3va_wer import decoding_options, decoding_seed, word_edits

    diagnostic = json.loads((args.output / "diagnostic.json").read_text())
    if diagnostic["status"] != "completed":
        raise ValueError("Diagnostic generation incomplete")
    if args.seed != diagnostic["seed"]:
        raise ValueError("Use the generation diagnostic's seed")
    options = decoding_options("robust", "cuda")
    normalizer = EnglishTextNormalizer()
    model = whisper.load_model(str(args.whisper_model), device="cuda")
    totals, words, rows = {}, {}, []
    for row in diagnostic["rows"]:
        reference = normalizer(row["text"]).split()
        if not reference:
            raise ValueError("Empty normalized reference")
        scores = {}
        split = row["split"]
        words[split] = words.get(split, 0) + len(reference)
        for variant, saved in row["audio"].items():
            path = Path(saved["path"])
            if digest_file(path) != saved["sha256"]:
                raise ValueError(f"Diagnostic WAV changed: {path}")
            samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
            audio = resample(torch.from_numpy(samples.mean(axis=1)), rate, 16000)
            if not audio.numel() or not torch.isfinite(audio).all():
                raise ValueError(f"Invalid audio: {path}")
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(decoding_seed(args.seed, row["id"]))
                result = model.transcribe(audio.numpy(), **options)
            hypothesis = result["text"].strip()
            edits = word_edits(reference, normalizer(hypothesis).split())
            scores[variant] = {"hypothesis": hypothesis, "edits": edits}
            total = totals.setdefault(split, {})
            total[variant] = total.get(variant, 0) + edits
        rows.append({"split": split, "id": row["id"], "reference": row["text"],
                     "reference_words": len(reference), "scores": scores})
    summary = {s: {v: {"edits": e, "reference_words": words[s], "wer_percent": 100 * e / words[s]}
                   for v, e in total.items()} for s, total in totals.items()}
    report = {"diagnostic": digest_json(diagnostic), "summary": summary, "utterances": rows,
              "asr": {"model": str(args.whisper_model), "sha256": digest_file(args.whisper_model),
                      "version": whisper.__version__, "options": options, "seed": args.seed},
              "warning": "Diagnostic only: inpainting contains a real copied prefix; Whisper may hallucinate on unclear suffixes"}
    atomic_json(args.output / "wer-robust.json", report)
    for split, variants in summary.items():
        for variant, values in variants.items():
            print(f"{split:5s} {variant:18s} WER {values['wer_percent']:.2f}% "
                  f"({values['edits']}/{values['reference_words']})", flush=True)
    print(f"WER report: {args.output / 'wer-robust.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    gen = actions.add_parser("generate")
    for option in ("checkpoint", "data-dir", "f5"):
        gen.add_argument("--" + option, type=Path, required=True)
    gen.add_argument("--expected-update", type=int, default=10000)
    gen.add_argument("--per-split", type=int, default=2)
    gen.add_argument("--steps", type=int, default=32)
    wer = actions.add_parser("score")
    wer.add_argument("--whisper-model", type=Path, required=True)
    for sub in (gen, wer):
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.seed < 0 or (args.action == "generate" and min(args.per_split, args.steps) < 1):
        parser.error("Invalid diagnostic budget or seed")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    globals()[args.action](args)


if __name__ == "__main__":
    main()
