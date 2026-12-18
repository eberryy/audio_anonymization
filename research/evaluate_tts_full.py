"""Full 1,127-pair, four-condition TTS utility evaluation; no TTS training."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import statistics
import sys

from prepare_f3va_asr import atomic_json, digest_file, digest_json, file_identity
from prepare_f3va_tts import F5_REVISION, exclusive
from prepare_seca_asr import read_journal, require_ids

CONDITIONS = ("original", "f3va", "seca", "f3va_seca")
QUALITY = (*CONDITIONS, "real_audio")
PAIR_COUNT = 1127
PAIR_BLOB = "347dbfd284689f2c173305e3fb7008613aaa7661"
GENERATION = {"seed": 2026, "steps": 32, "ode": "euler", "cfg_strength": 2.0,
              "sway_sampling_coef": -1.0, "duration": "prompt audio/text byte ratio, speed=1; no target duration",
              "precision": "fp32", "target_rms": 0.1, "prompt_removed": True}
TRAINING_KEYS = ("arch", "mel", "vocab_size", "epochs", "learning_rate", "warmup_updates", "batch_frames",
                 "accumulation", "max_samples", "seed", "precision", "batches_per_epoch", "total_updates")
HELPERS = ("evaluate_f3va_tts.py", "evaluate_tts_table3.py", "evaluate_f3va_wer.py", "prepare_vocos_cache.py")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def default_models(root):
    base = root / "datasets/tts100-f5"
    runs = root / "runs"
    return {
        "original": {"data": str(base), "checkpoint": str(runs / "tts100-f5-small/original/model_last.pt"),
                     "preview": str(runs / "tts100-probe-original-200k.wx8BuQ"), "slot": "original"},
        "f3va": {"data": str(base), "checkpoint": str(runs / "tts100-f5-small/anonymized/model_last.pt"),
                 "preview": str(runs / "tts100-probe-anonymized-200k.VlxVl1"), "slot": "anonymized"},
        **{v: {"data": str(root / "datasets" / f"tts100-{v.replace('_', '-')}-f5"),
               "checkpoint": str(runs / f"tts100-{v.replace('_', '-')}-f5-small/anonymized/model_last.pt"),
               "preview": str(runs / f"tts100-{v.replace('_', '-')}-f5-small/probe-200000"), "slot": "anonymized"}
           for v in ("seca", "f3va_seca")}}


def validate_training(name, spec, train, complete, data_config, base, base_rows, rows, vocab_hash, official_hash):
    if (train["variant"] != spec["slot"] or train["data"] != digest_json(complete)
            or train["f5_revision"] != F5_REVISION or train["official_config"] != official_hash
            or complete["vocab"] != vocab_hash):
        raise ValueError(f"Wrong model, data, vocabulary or official architecture: {name}")
    if rows != base_rows:
        raise ValueError(f"Different training cohort/order: {name}")
    if name in ("seca", "f3va_seca"):
        if complete.get("condition") != name or data_config.get("baseline") != digest_json(base):
            raise ValueError(f"Treatment namespace or baseline mismatch: {name}")
    elif digest_json(complete) != digest_json(base):
        raise ValueError("Original/F3-VA groups must use their existing shared paired dataset")


def plan(args):
    import torch
    from evaluate_f3va_tts import read_pairs, select_pairs, ema_weights
    from train_f3va_tts import data_check, recipe_check
    recipe_check(args.f5)
    path = args.f5 / "data/librispeech_pc_test_clean_cross_sentence.lst"
    payload = path.read_bytes()
    if hashlib.sha1(f"blob {len(payload)}\0".encode()+payload).hexdigest() != PAIR_BLOB:
        raise ValueError("Official full test list differs from the pinned recipe")
    selected = read_pairs(path, args.audio_root)
    if len(selected) != PAIR_COUNT:
        raise ValueError(f"Expected {PAIR_COUNT} official pairs, got {len(selected)}")
    rows = select_pairs(selected, PAIR_COUNT, 2026)
    models = read(args.models) if args.models else default_models(args.root)
    if set(models) != set(CONDITIONS):
        raise ValueError("Exactly original/f3va/seca/f3va_seca models are required")
    base_path = Path(models["original"]["data"])
    base = data_check(base_path)
    base_rows = read(base_path / "selection.json")
    vocab = set((base_path / "vocab.txt").read_text(encoding="utf-8").splitlines())
    if {str(r["speaker"]) for r in base_rows} & {r["speaker"] for r in rows}:
        raise ValueError("Training and held-out speakers overlap")
    for row in rows:
        row["source_files"] = {k: file_identity(Path(row[k])) for k in ("prompt_audio", "original_audio")}
        row["unknown_characters"] = sorted(set(row["prompt_text"]+row["text"])-vocab)
        if any(c.isalnum() for c in row["unknown_characters"]):
            raise ValueError(f"Unseen letters/digits in full test: {row['id']} {row['unknown_characters']}")
    official_hash = digest_file(args.f5 / "src/f5_tts/configs/F5TTS_v1_Small.yaml")
    training_reference = None
    for name in CONDITIONS:
        spec = models[name]
        for key in ("data", "checkpoint", "preview"):
            spec[key] = str(Path(spec[key]).resolve())
        data = Path(spec["data"])
        complete, train = data_check(data), read(Path(spec["checkpoint"]).parent / "config.json")
        validate_training(name, spec, train, complete, read(data / "config.json"), base, base_rows,
                          read(data / "selection.json"), base["vocab"], official_hash)
        comparable = {k: train[k] for k in TRAINING_KEYS}
        if training_reference is not None and comparable != training_reference:
            raise ValueError(f"Training settings differ: {name}")
        training_reference = comparable
        checkpoint = Path(spec["checkpoint"])
        with exclusive(checkpoint.parent / ".train.lock"):
            spec["sha256"] = digest_file(checkpoint)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if int(saved["update"]) != 200000:
                raise ValueError(f"Need the 200k checkpoint for {name}, found {saved['update']}")
            weights = ema_weights(saved)
            del weights, saved
        spec["training_config"] = train
        print(f"Verified 200k EMA: {name} {checkpoint}", flush=True)
    config = {"schema": 1, "scope": "Full fixed LibriSpeech-PC test list; four 200k TTS models trained on LibriTTS-100 subset",
              "conditions": list(CONDITIONS), "count": len(rows), "speakers": len({r['speaker'] for r in rows}),
              "rows": rows, "models": models, "generation": GENERATION, "update": 200000,
              "pair_list_sha256": digest_file(path), "f5_revision": F5_REVISION,
              "helpers": {n: digest_file(Path(__file__).with_name(n)) for n in HELPERS},
              "code": digest_file(Path(__file__))}
    with exclusive(args.output / ".full.lock"):
        target = args.output / "plan.json"
        if target.exists():
            if read(target) != config:
                raise ValueError("Full-evaluation settings changed; use a fresh output directory")
        else:
            if any(p.name != ".full.lock" for p in args.output.iterdir()):
                raise ValueError("Use an empty full-evaluation output directory")
            atomic_json(target, config)
    print(f"Full TTS evaluation: {len(rows)} pairs, {config['speakers']} speakers; {args.output}", flush=True)


def load_plan(args):
    config = read(args.output / "plan.json")
    if config["code"] != digest_file(Path(__file__)) or config["generation"] != GENERATION:
        raise ValueError("Evaluation code/settings changed; choose a new output directory")
    if any(digest_file(Path(__file__).with_name(n)) != sha for n, sha in config["helpers"].items()):
        raise ValueError("Evaluation helper code changed")
    for row in config["rows"]:
        for key, expected in row["source_files"].items():
            if file_identity(Path(row[key])) != expected:
                raise ValueError(f"Test audio changed: {row['id']}")
    return config


def valid_generated(row, selected):
    path = Path(row.get("generated_audio", ""))
    return (all(row.get(k) == v for k, v in selected.items()) and path.is_file()
            and row.get("wav_sha256") == digest_file(path))


def reusable_preview(directory, spec, rows, pair_hash, vocos):
    if not (directory / "generated.json").exists():
        return {}
    old, generated = read(directory / "config.json"), read(directory / "generated.json")
    if (old["checkpoint_sha256"] != spec["sha256"] or old["training_config"] != spec["training_config"]
            or old["generation"] != GENERATION or old["official_pair_list_sha256"] != pair_hash
            or old["vocos"] != vocos or generated["config"] != digest_json(old) or generated["update"] != 200000):
        raise ValueError(f"Existing preview uses different model/settings: {directory}")
    require_ids(generated["rows"], [r["id"] for r in old["rows"]])
    selected = {r["id"]: r for r in rows}
    output = {}
    for row in generated["rows"]:
        if row["id"] not in selected or not valid_generated(row, selected[row["id"]]):
            raise ValueError("Existing preview waveform or selection changed")
        output[row["id"]] = dict(row, origin="verified existing preview")
    return output


def generation_state(rows, saved, preview):
    expected = {r["id"]: r for r in rows}
    if saved.keys() - expected.keys():
        raise ValueError("Unexpected generation journal IDs")
    saved = dict(saved)
    imported = []
    for uid, row in preview.items():
        if uid not in saved:
            saved[uid] = row
            imported.append(row)
    pending = [r for r in rows if r["id"] not in saved or not valid_generated(saved[r["id"]], r)]
    return saved, imported, pending


def generate(args):
    config = load_plan(args)
    spec = config["models"][args.condition]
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
    from evaluate_f3va_tts import ema_weights, prompt_plan
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose one GPU per full evaluation pipeline")
    torch.set_num_threads(1)
    local = {n: Path(hf_hub_download(MODEL, filename=n, revision=REVISION, local_files_only=True)) for n in FILES}
    vocos = {"model": MODEL, "revision": REVISION, "files": {n: digest_file(p) for n, p in local.items()}}
    directory = args.output / args.condition
    with exclusive(directory / ".generate.lock"):
        journal = directory / "generation-progress.jsonl"
        old = {r["id"]: r for r in read_journal(journal)}
        preview = reusable_preview(Path(spec["preview"]), spec, config["rows"], config["pair_list_sha256"], vocos)
        old, imported, pending = generation_state(config["rows"], old, preview)
        for row in imported:
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
        print(f"{args.condition}: {len(config['rows'])-len(pending)}/{len(config['rows'])} ready; {len(pending)} pending", flush=True)
        if pending:
            checkpoint = Path(spec["checkpoint"])
            with exclusive(checkpoint.parent / ".train.lock"):
                if digest_file(checkpoint) != spec["sha256"]:
                    raise ValueError("Checkpoint changed after full-evaluation planning")
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if int(saved["update"]) != 200000:
                    raise ValueError("Wrong checkpoint update")
                weights = ema_weights(saved)
                del saved
            train = spec["training_config"]
            vocab, size = get_tokenizer(str(Path(spec["data"]) / "vocab.txt"), "custom")
            if size != train["vocab_size"] or vocab.get(" ") != 0:
                raise ValueError("Wrong training character vocabulary")
            model = CFM(transformer=DiT(**train["arch"], text_num_embeds=size, mel_dim=train["mel"]["n_mel_channels"]),
                        mel_spec_kwargs=train["mel"], vocab_char_map=vocab, odeint_kwargs={"method": "euler"})
            model.load_state_dict(weights, strict=True)
            del weights
            model = model.to(device="cuda", dtype=torch.float32).eval()
            vocoder = Vocos.from_hparams(str(local["config.yaml"]))
            vocoder.load_state_dict(torch.load(local["pytorch_model.bin"], map_location="cpu", weights_only=True))
            vocoder = vocoder.to("cuda").eval()
            (directory / "wav").mkdir(exist_ok=True)
            for i, row in enumerate(pending, 1):
                ref, rate = torchaudio.load(row["prompt_audio"])
                if ref.shape[0] != 1 or not torch.isfinite(ref).all():
                    raise ValueError("Expected finite mono prompt")
                rms = float(ref.square().mean().sqrt())
                if not math.isfinite(rms) or rms <= 0:
                    raise ValueError("Silent/nonfinite prompt")
                if rms < 0.1:
                    ref *= 0.1/rms
                if rate != 24000:
                    ref = torchaudio.functional.resample(ref, rate, 24000)
                with torch.inference_mode():
                    mel = model.mel_spec(ref.to("cuda")).permute(0, 2, 1)
                    frames = mel.shape[1]
                    text, total = prompt_plan(row["prompt_text"], row["text"], frames)
                    generated, trajectory = model.sample(cond=mel, text=[text], duration=total,
                        lens=torch.tensor([frames], device="cuda"), steps=32, cfg_strength=2.0,
                        sway_sampling_coef=-1.0, seed=2026)
                    wave = vocoder.decode(generated[:, frames:total].permute(0, 2, 1).float()).cpu()
                    if rms < 0.1:
                        wave *= rms/0.1
                    del generated, trajectory
                if not wave.numel() or not torch.isfinite(wave).all():
                    raise ValueError("Empty/nonfinite synthesis")
                path = directory / "wav" / f"{row['id']}.wav"
                temporary = path.with_suffix(".tmp.wav")
                torchaudio.save(str(temporary), wave, 24000, encoding="PCM_S", bits_per_sample=16)
                temporary.replace(path)
                result = dict(row, generated_audio=str(path), wav_sha256=digest_file(path), prompt_frames=frames,
                              total_frames=total, generated_seconds=wave.shape[-1]/24000, origin="full evaluation")
                with journal.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(result, ensure_ascii=False)+"\n")
                old[row["id"]] = result
                print(f"{args.condition} generated {i}/{len(pending)}: {row['id']}", flush=True)
        ordered = [old[r["id"]] for r in config["rows"]]
        if not all(valid_generated(done, selected) for done, selected in zip(ordered, config["rows"])):
            raise ValueError("Full generation incomplete")
        atomic_json(directory / "generated.json", {"plan": digest_json(config), "condition": args.condition,
                    "checkpoint_sha256": spec["sha256"], "count": len(ordered), "vocos": vocos, "rows": ordered})


def generated_rows(args, config, condition):
    doc = read(args.output / condition / "generated.json")
    if doc["plan"] != digest_json(config) or doc["checkpoint_sha256"] != config["models"][condition]["sha256"]:
        raise ValueError("Generated audio belongs to a different model/protocol")
    require_ids(doc["rows"], [r["id"] for r in config["rows"]])
    if len(doc["rows"]) != len(config["rows"]) or any(
            not valid_generated(a, b) for a, b in zip(doc["rows"], config["rows"])):
        raise ValueError("Incomplete or changed generated audio")
    return doc["rows"]


class ResultCache:
    def __init__(self, path, identity):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60)
        self.identity = identity
        self.db.execute("CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, value TEXT)")
        self.db.commit()

    def get_or_compute(self, uid, path, function):
        key = digest_json({"model": self.identity, "id": uid, "audio_sha256": digest_file(path)})
        saved = self.db.execute("SELECT value FROM results WHERE key=?", (key,)).fetchone()
        if saved:
            return json.loads(saved[0])
        value = function(path, uid)
        self.db.execute("INSERT OR IGNORE INTO results VALUES (?,?)", (key, json.dumps(value, allow_nan=False)))
        self.db.commit()
        return value

    def close(self):
        self.db.close()


def wer(args):
    import torch
    import whisper
    from whisper.normalizers import EnglishTextNormalizer
    from evaluate_f3va_wer import decoding_options, decoding_seed, word_edits
    from evaluate_tts_table3 import audio
    config = load_plan(args)
    rows = generated_rows(args, config, args.condition)
    options = decoding_options("robust", "cuda")
    identity = {"model_sha256": digest_file(args.whisper_model), "version": whisper.__version__, "options": options,
                "seed": 2026, "decoder": digest_file(Path(__file__).with_name("evaluate_f3va_wer.py"))}
    cache = ResultCache(args.root / "cache/tts-full-whisper-v1.sqlite3", identity)
    model, result = None, []
    normalizer = EnglishTextNormalizer()
    def transcribe(path, uid):
        nonlocal model
        if model is None:
            model = whisper.load_model(str(args.whisper_model), device="cuda")
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(decoding_seed(2026, uid))
            output = model.transcribe(audio(path).flatten().numpy(), **options)
        return {"text": output["text"].strip(), "segments": [{k: s.get(k) for k in
                 ("text", "temperature", "avg_logprob", "compression_ratio")} for s in output.get("segments", [])]}
    try:
        for row in rows:
            ref = normalizer(row["text"]).split()
            if not ref:
                raise ValueError("Empty normalized reference")
            scores = {}
            for condition, key in (("real_audio", "original_audio"), (args.condition, "generated_audio")):
                output = cache.get_or_compute(row["id"], Path(row[key]), transcribe)
                edits = word_edits(ref, normalizer(output["text"]).split())
                scores[condition] = {"edits": edits, "hypothesis": output["text"], "audio": row[key]}
            result.append({"id": row["id"], "speaker": row["speaker"], "reference": row["text"], "words": len(ref), "scores": scores})
            if len(result) % 25 == 0 or len(result) == len(rows):
                print(f"WER {args.condition} {len(result)}/{len(rows)}", flush=True)
    finally:
        cache.close()
    words = sum(r["words"] for r in result)
    summary = {v: {"wer_percent": 100*sum(r["scores"][v]["edits"] for r in result)/words,
                  "edits": sum(r["scores"][v]["edits"] for r in result), "reference_words": words, "count": len(result)}
               for v in (args.condition, "real_audio")}
    atomic_json(args.output / args.condition / "wer.json", {"plan": digest_json(config),
                "generation_sha256": digest_file(args.output / args.condition / "generated.json"),
                "asr": identity, "summary": summary, "rows": result})
    print(json.dumps(summary, indent=2), flush=True)


def quality_records(args, config):
    cohorts = {v: generated_rows(args, config, v) for v in CONDITIONS}
    records = []
    for i, row in enumerate(config["rows"]):
        records.append({"id": row["id"], "prompt": row["prompt_audio"], "paths": {
            **{v: cohorts[v][i]["generated_audio"] for v in CONDITIONS}, "real_audio": row["original_audio"]}})
    return records


def generation_identities(args):
    return {v: digest_file(args.output / v / "generated.json") for v in CONDITIONS}


def secs(args):
    import torch
    from evaluate_tts_table3 import wavlm_embedder
    from evaluate_f3va_asr_aeer import EmbeddingCache, CachedEmbedder, cosine
    torch.set_num_threads(1)
    config = load_plan(args)
    records = quality_records(args, config)
    encoder, identity = wavlm_embedder(args)
    cache = EmbeddingCache(args.root / "cache/tts-wavlm-secs-v1.sqlite3", digest_json(identity))
    embed = CachedEmbedder(cache, lambda: encoder)
    result = []
    try:
        for row in records:
            prompt = embed(Path(row["prompt"]))
            result.append({"id": row["id"], "scores": {v: cosine(prompt, embed(Path(row["paths"][v]))) for v in QUALITY}})
            if len(result) % 25 == 0 or len(result) == len(records):
                print(f"SECS {len(result)}/{len(records)}; cache hits={embed.hits}", flush=True)
    finally:
        cache.close()
    summary = {v: {"mean": statistics.mean(r["scores"][v] for r in result), "count": len(result)} for v in QUALITY}
    atomic_json(args.output / "secs.json", {"plan": digest_json(config), "generations": generation_identities(args),
                "model": identity, "summary": summary, "rows": result})


def utmos(args):
    import numpy as np
    import torch
    from evaluate_f3va_utmos import MODEL, REPO
    from evaluate_tts_table3 import audio
    torch.set_num_threads(1)
    torch.hub.set_dir(str(args.utmos_hub))
    config = load_plan(args)
    records = quality_records(args, config)
    identity = {"repo": REPO, "model": MODEL, "seed": 2026,
                "packages": {n: importlib.metadata.version(n) for n in ("torch", "torchaudio", "numpy")}}
    cache = ResultCache(args.root / "cache/tts-full-utmos-v1.sqlite3", identity)
    model, result = None, []
    def predict(path, uid):
        nonlocal model
        if model is None:
            model = torch.hub.load(REPO, MODEL, trust_repo=True).to("cuda").eval()
        seed = int.from_bytes(hashlib.sha256(f"2026:{uid}".encode()).digest()[:4], "big")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with torch.inference_mode():
            value = model(audio(path).to("cuda"), 16000).detach().float().cpu().reshape(-1)
        if value.numel() != 1 or not torch.isfinite(value).all():
            raise ValueError("Invalid UTMOS prediction")
        return float(value.item())
    try:
        for row in records:
            result.append({"id": row["id"], "scores": {v: cache.get_or_compute(row["id"], Path(row["paths"][v]), predict) for v in QUALITY}})
            if len(result) % 25 == 0 or len(result) == len(records):
                print(f"UTMOS {len(result)}/{len(records)}", flush=True)
    finally:
        cache.close()
    summary = {v: {"mean": statistics.mean(r["scores"][v] for r in result), "count": len(result)} for v in QUALITY}
    atomic_json(args.output / "utmos.json", {"plan": digest_json(config), "generations": generation_identities(args),
                "model": identity, "summary": summary, "rows": result})


def paired_differences(rows, repetitions=10000):
    """Resample whole speakers; interval describes this test set, not training-seed variance."""
    if not rows or repetitions < 2 or any(r["words"] <= 0 for r in rows):
        raise ValueError("Need nonempty references and at least two bootstrap samples")
    grouped = {}
    for r in rows:
        g = grouped.setdefault(r["speaker"], {"words": 0, **{v: 0 for v in CONDITIONS}})
        g["words"] += r["words"]
        for v in CONDITIONS:
            g[v] += r["scores"][v]["edits"]
    groups = [grouped[k] for k in sorted(grouped)]
    rng = random.Random(2026)
    draws = [[groups[rng.randrange(len(groups))] for _ in groups] for _ in range(repetitions)]
    output = {}
    for i, left in enumerate(CONDITIONS):
        for right in CONDITIONS[i+1:]:
            delta = 100*sum(r["scores"][right]["edits"]-r["scores"][left]["edits"] for r in rows)/sum(r["words"] for r in rows)
            samples = sorted(100*sum(g[right]-g[left] for g in draw)/sum(g["words"] for g in draw) for draw in draws)
            output[f"{right}_minus_{left}"] = {"delta_wer_percentage_points": delta,
                "speaker_cluster_bootstrap_95_percent_interval": [samples[int(.025*(repetitions-1))], samples[int(.975*(repetitions-1))]],
                "right_better_utterances": sum(r["scores"][right]["edits"] < r["scores"][left]["edits"] for r in rows),
                "right_worse_utterances": sum(r["scores"][right]["edits"] > r["scores"][left]["edits"] for r in rows),
                "equal_utterances": sum(r["scores"][right]["edits"] == r["scores"][left]["edits"] for r in rows)}
    return {"method": "paired speaker-cluster bootstrap, seed=2026, unadjusted 95% intervals; negative delta favors right",
            "repetitions": repetitions, "speakers": len(groups), "pairs": output,
            "limitation": "One trained checkpoint and one synthesis seed per condition; does not estimate training-seed variance"}


def merge_wer(reports, ids):
    for v, doc in reports.items():
        require_ids(doc["rows"], ids)
    maps = {v: {r["id"]: r for r in doc["rows"]} for v, doc in reports.items()}
    result = []
    for uid in ids:
        first = maps["original"][uid]
        for v in CONDITIONS:
            r = maps[v][uid]
            if any(r[k] != first[k] for k in ("words", "reference", "speaker")) or r["scores"]["real_audio"] != first["scores"]["real_audio"]:
                raise ValueError("Full WER references or shared real-audio results differ")
        result.append({"id": uid, "speaker": first["speaker"], "reference": first["reference"], "words": first["words"],
                       "scores": {**{v: maps[v][uid]["scores"][v] for v in CONDITIONS}, "real_audio": first["scores"]["real_audio"]}})
    return result


def summary(args):
    config = load_plan(args)
    # Validate every generation manifest and WAV before combining final scores.
    quality_records(args, config)
    wer_reports = {v: read(args.output / v / "wer.json") for v in CONDITIONS}
    sim, mos = read(args.output / "secs.json"), read(args.output / "utmos.json")
    if any(d["plan"] != digest_json(config) for d in (*wer_reports.values(), sim, mos)):
        raise ValueError("Metric reports refer to a different full evaluation")
    generations = generation_identities(args)
    if (any(doc["generation_sha256"] != generations[v] for v, doc in wer_reports.items())
            or any(doc["generations"] != generations for doc in (sim, mos))):
        raise ValueError("Metric reports refer to different generated waveforms")
    if len({digest_json(d["asr"]) for d in wer_reports.values()}) != 1:
        raise ValueError("Different ASR backends/settings across conditions")
    rows = merge_wer(wer_reports, [r["id"] for r in config["rows"]])
    for doc in (sim, mos):
        require_ids(doc["rows"], [r["id"] for r in rows])
        if any(doc["summary"][v]["count"] != len(rows) for v in QUALITY):
            raise ValueError("Incomplete full quality metrics")
    words = sum(r["words"] for r in rows)
    scores = {v: {"wer_percent": 100*sum(r["scores"][v]["edits"] for r in rows)/words,
                  "edits": sum(r["scores"][v]["edits"] for r in rows), "reference_words": words,
                  "secs": sim["summary"][v]["mean"], "utmos": mos["summary"][v]["mean"], "count": len(rows)} for v in QUALITY}
    comparisons = paired_differences(rows)
    atomic_json(args.output / "paired-differences.json", comparisons)
    atomic_json(args.output / "summary.json", {"scope": config["scope"], "plan": digest_json(config), "update": 200000,
                "pairs": len(rows), "speakers": config["speakers"], "seed": 2026, "summary": scores,
                "privacy": "Training-corpus A/C-EER is separate and unchanged by this held-out test expansion",
                "paired_differences": comparisons})
    fields = ["id", "speaker", "reference_words", *[v+"_edits" for v in QUALITY]]
    with (args.output / "per-utterance.csv.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({"id": r["id"], "speaker": r["speaker"], "reference_words": r["words"],
                             **{v+"_edits": r["scores"][v]["edits"] for v in QUALITY}})
    (args.output / "per-utterance.csv.tmp").replace(args.output / "per-utterance.csv")
    report = ["# Four-condition TTS: complete fixed test list", "",
              f"{len(rows)} pairs; {config['speakers']} speakers; EMA update 200,000; inference seed 2026.", "",
              "| Training condition / reference | WER (%) | SECS | UTMOS | Errors / words |", "| --- | ---: | ---: | ---: | ---: |"]
    report += [f"| {v} | {r['wer_percent']:.2f} | {r['secs']:.4f} | {r['utmos']:.4f} | {r['edits']}/{words} |" for v, r in scores.items()]
    report += ["", "Privacy A-EER/C-EER assesses the training corpus separately and is unaffected by test-list expansion.",
               "Training remains the selected LibriTTS-100 subset. Full-list inference does not imply full paper training or five-seed replication.",
               "See per-utterance.csv and paired-differences.json for paired error comparisons and unadjusted speaker-cluster bootstrap intervals.", ""]
    (args.output / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print("condition             WER      SECS    UTMOS     edits/words", flush=True)
    for v, r in scores.items():
        print(f"{v:18s} {r['wer_percent']:6.2f}% {r['secs']:8.4f} {r['utmos']:8.4f}   {r['edits']}/{words}", flush=True)
    print(f"Full TTS report: {args.output / 'summary.json'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "generate", "wer", "secs", "utmos", "summary"))
    p.add_argument("--root", type=Path, default=Path(os.environ.get("ROOT", "/data/liaolinghan/audio_anonymization")))
    for name in ("output", "f5", "audio-root", "secs-assets", "utmos-hub", "whisper-model", "models"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--condition", choices=CONDITIONS)
    args = p.parse_args()
    args.root = args.root.resolve()
    defaults = {"output": "runs/tts100-full-eval-200k", "f5": "tools/F5-TTS", "audio_root": "datasets/LibriSpeech/test-clean",
                "secs_assets": "models/tts-secs", "utmos_hub": "cache/torch-utmos", "whisper_model": "cache/whisper/large-v3.pt"}
    for name, relative in defaults.items():
        setattr(args, name, (getattr(args, name) or args.root / relative).resolve())
    if args.action in ("generate", "wer") and args.condition is None:
        p.error("--condition is required for generate/wer")
    globals()[args.action](args)


if __name__ == "__main__":
    main()
