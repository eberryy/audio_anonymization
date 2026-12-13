"""TTS probe utility and LibriTTS training-data privacy, with separate protocols."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import statistics
import sys
from types import SimpleNamespace

from prepare_f3va_asr import atomic_json, config_guard, digest_file, digest_json, file_identity
from prepare_f3va_tts import exclusive, wav_ready
from evaluate_f3va_asr_aeer import (CachedEmbedder, EmbeddingCache, find_model_cache, mean_template,
                                   normalise, cosine, read_genders, select_protocol)
from evaluate_f3va_speaker import MODEL, REVISION, make_embedder
from evaluate_seca_asr import content_protocol, verification_scores
from prepare_seca_asr import read_jsonl, require_ids

CONDITIONS = ("original", "f3va")
QUALITY = ("original", "f3va", "real_audio")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def probe(directory):
    config, generated, wer = (read(directory / n) for n in ("config.json", "generated.json", "wer-robust.json"))
    if (generated["config"] != digest_json(config) or wer["generation_config"] != digest_json(config)
            or generated["update"] != 200000 or wer["checkpoint_update"] != 200000):
        raise ValueError("Require completed, matching 200k TTS generation and WER reports")
    rows = generated["rows"]
    if not rows or len(rows) != len(config["rows"]) or len(rows) != wer["count"]:
        raise ValueError("Incomplete TTS generation")
    require_ids(rows, [r["id"] for r in rows])
    require_ids(wer["utterances"], [r["id"] for r in rows])
    scored = {r["id"]: r for r in wer["utterances"]}
    for row, selected in zip(rows, config["rows"]):
        if any(row.get(k) != v for k, v in selected.items()):
            raise ValueError("Generated pairs differ from fixed probe selection")
        if digest_file(Path(row["generated_audio"])) != row["wav_sha256"]:
            raise ValueError("Generated WAV changed")
        for key, identity in row["source_files"].items():
            if file_identity(Path(row[key])) != identity:
                raise ValueError("Original/prompt audio changed")
        for condition, key in (("original", "original_audio"), ("generated", "generated_audio")):
            if Path(scored[row["id"]]["scores"][condition]["audio"]).resolve() != Path(row[key]).resolve():
                raise ValueError("WER report scored different audio")
    return config, rows, wer


def quality_bundle(original, f3va):
    a, ar, aw = probe(original)
    b, br, bw = probe(f3va)
    if a["training_config"]["variant"] != "original" or b["training_config"]["variant"] != "anonymized":
        raise ValueError("Wrong original/F3-VA TTS models")
    if a["rows"] != b["rows"] or a["generation"] != b["generation"]:
        raise ValueError("Both models must use exactly the same fixed prompts, targets and inference settings")
    for name in ("arch", "mel", "vocab_size", "seed", "epochs", "learning_rate", "batch_frames", "accumulation", "data"):
        if a["training_config"][name] != b["training_config"][name]:
            raise ValueError(f"Unmatched TTS training configuration: {name}")
    records = []
    for x, y in zip(ar, br):
        if (str(x["speaker"]) != x["id"].split("-")[0] or x["prompt_id"] == x["id"]
                or x["prompt_id"].split("-")[0] != str(x["speaker"])):
            raise ValueError("Expected different-sentence, same-speaker TTS reference")
        records.append({"id": x["id"], "speaker": x["speaker"], "text": x["text"],
                        "prompt": x["prompt_audio"], "paths": {"original": x["generated_audio"],
                        "f3va": y["generated_audio"], "real_audio": x["original_audio"]}})
    words = aw["summary"]["generated"]["reference_words"]
    if (bw["summary"]["generated"]["reference_words"] != words or
            aw["summary"]["original"] != bw["summary"]["original"]):
        raise ValueError("Unmatched original WER references/results")
    return {"records": records, "wer": {"original": aw["summary"]["generated"],
            "f3va": bw["summary"]["generated"], "real_audio": aw["summary"]["original"]},
            "inputs": {name: {n: digest_file(p / n) for n in ("config.json", "generated.json", "wer-robust.json")}
                       for name, p in (("original", original), ("f3va", f3va))},
            "training_data": a["training_config"]["data"]}


def prepare(args):
    from train_f3va_tts import data_check
    bundle = quality_bundle(args.original_probe, args.f3va_probe)
    complete = data_check(args.base_data)
    if digest_json(complete) != bundle["training_data"]:
        raise ValueError("TTS models and privacy corpus are not from the same prepared dataset")
    config = {"schema": 1, "utility": "paired held-out TTS probe; original=original-data-trained model, f3va=F3-VA-data-trained model",
              "privacy": "LibriTTS training corpus, not synthesized held-out probe audio", "bundle": digest_json(bundle),
              "base_data": str(args.base_data), "training_data": digest_json(complete), "seed": args.seed,
              "code": digest_file(Path(__file__))}
    config_guard(args.output / "config.json", config)
    atomic_json(args.output / "quality.json", bundle)
    print(f"Paired utility: {len(bundle['records'])} utterances; privacy corpus: {complete['count']:,} utterances", flush=True)


def utility(args):
    bundle = quality_bundle(args.original_probe, args.f3va_probe)
    if read(args.output / "config.json")["bundle"] != digest_json(bundle):
        raise ValueError("Prepared quality inputs changed")
    return bundle


def audio(path, rate=16000):
    import soundfile
    import torch
    import torchaudio
    values, sr = soundfile.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(values.mean(axis=1)).unsqueeze(0)
    if not x.numel() or not torch.isfinite(x).all():
        raise ValueError(f"Invalid audio: {path}")
    return torchaudio.functional.resample(x, sr, rate) if sr != rate else x


def wavlm_embedder(args):
    import torch
    from unittest.mock import patch
    from prepare_tts_secs import source_check, SOURCES, S3_REVISION
    from train_f3va_tts import recipe_check
    recipe_check(args.f5)
    assets = read(args.secs_assets / "assets.json")
    if assets["s3prl_revision"] != S3_REVISION or assets["source_git_blobs"] != SOURCES:
        raise ValueError("Wrong WavLM source revision")
    source_check(args.secs_assets / "source")
    for name, sha in assets["weights"].items():
        if digest_file(args.secs_assets / name) != sha:
            raise ValueError("Changed WavLM checkpoint")
    sys.path.insert(0, str(args.secs_assets / "source"))
    from s3prl.upstream.wavlm.expert import UpstreamExpert
    path = args.f5 / "src/f5_tts/eval/ecapa_tdnn.py"
    spec = importlib.util.spec_from_file_location("_tts_official_ecapa", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def local_upstream(repo, model, **kw):
        if model != "wavlm_large":
            raise ValueError("Unexpected official SIM feature extractor")
        return UpstreamExpert(str(args.secs_assets / "wavlm_large.pt"))
    # Supply the same official upstream locally; avoid torch.hub fetching mutable
    # main or the expired Azure URL hardcoded in the original s3prl revision.
    with patch.object(torch.hub, "load", side_effect=local_upstream):
        model = module.ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None)
    state = torch.load(args.secs_assets / "wavlm_large_finetune.pth", map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state["model"], strict=False)
    if set(incompatible.missing_keys) & set(dict(model.named_parameters())):
        raise ValueError(f"Official WavLM SIM checkpoint missed model parameters: {incompatible.missing_keys}")
    del state
    model = model.to("cuda").eval()
    @torch.inference_mode()
    def encode(path):
        return model(audio(path).to("cuda")).flatten().float().cpu().tolist()
    return encode, {"backend": "official F5-TTS WavLM-large + ECAPA SIM", "assets": assets,
                    "wrapper_sha256": digest_file(path), "missing_buffers": incompatible.missing_keys,
                    "packages": {n: importlib.metadata.version(n) for n in ("torch", "torchaudio", "numpy")},
                    "unexpected_keys": incompatible.unexpected_keys}


def secs(args):
    import torch
    torch.set_num_threads(1)
    bundle = utility(args)
    encoder, identity = wavlm_embedder(args)
    cache = EmbeddingCache(args.root / "cache/tts-wavlm-secs-v1.sqlite3", digest_json(identity))
    embed = CachedEmbedder(cache, lambda: encoder)
    results = []
    try:
        for r in bundle["records"]:
            prompt = embed(Path(r["prompt"]))
            results.append({"id": r["id"], "scores": {v: cosine(prompt, embed(Path(r["paths"][v]))) for v in QUALITY}})
            print(f"SECS {len(results)}/{len(bundle['records'])}", flush=True)
    finally:
        cache.close()
    summary = {v: {"mean": statistics.mean(r["scores"][v] for r in results), "count": len(results)} for v in QUALITY}
    atomic_json(args.output / "secs.json", {"model": identity, "quality": digest_json(bundle), "reference": "original same-speaker prompt, different sentence",
                "scope": "same small TTS probe as WER; not full Table III", "summary": summary, "rows": results})
    print(json.dumps(summary, indent=2), flush=True)


def utmos(args):
    import numpy as np
    import torch
    from evaluate_f3va_utmos import MODEL as UTMOS_MODEL, REPO
    torch.set_num_threads(1)
    torch.hub.set_dir(str(args.utmos_hub))
    bundle = utility(args)
    directory = args.output / "utmos"
    config = {"quality": digest_json(bundle), "repo": REPO, "model": UTMOS_MODEL, "seed": args.seed,
              "packages": {n: importlib.metadata.version(n) for n in ("torch", "torchaudio", "numpy")},
              "preprocessing": "mono mean, whole utterance resample to 16k; no gain, trim, padding or clipping"}
    config_guard(directory / "config.json", config)
    with exclusive(directory / ".lock"):
        rows = read(directory / "progress.json") if (directory / "progress.json").exists() else []
        planned = [(r, v) for r in bundle["records"] for v in QUALITY]
        for done, (r, v) in zip(rows, planned):
            if done["id"] != r["id"] or done["variant"] != v or not math.isfinite(done["utmos"]):
                raise ValueError("UTMOS resume records differ")
        if len(rows) > len(planned):
            raise ValueError("Unexpected UTMOS progress")
        model = torch.hub.load(REPO, UTMOS_MODEL, trust_repo=True).to("cuda").eval() if len(rows) < len(planned) else None
        for r, v in planned[len(rows):]:
            seed = int.from_bytes(hashlib.sha256(f"{args.seed}:{r['id']}".encode()).digest()[:4], "big")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            with torch.inference_mode():
                score = model(audio(Path(r["paths"][v])).to("cuda"), 16000).detach().float().cpu().reshape(-1)
            if score.numel() != 1 or not torch.isfinite(score).all():
                raise ValueError("Invalid UTMOS prediction")
            rows.append({"id": r["id"], "variant": v, "utmos": float(score.item())})
            atomic_json(directory / "progress.json", rows)
            print(f"UTMOS {len(rows)}/{len(planned)} {v}: {score.item():.4f}", flush=True)
        summary = {v: {"mean": statistics.mean(r["utmos"] for r in rows if r["variant"] == v),
                       "count": len(bundle["records"])} for v in QUALITY}
        atomic_json(directory / "utmos.json", {"config": config, "scope": "TTS probe UTMOS22, not listening-test MOS",
                                               "summary": summary, "rows": rows})


def privacy_rows(args):
    from train_f3va_tts import data_check
    complete = data_check(args.base_data)
    if digest_json(complete) != read(args.output / "config.json")["training_data"]:
        raise ValueError("Privacy training corpus differs from the TTS models")
    rows = read(args.base_data / "selection.json")
    for r in rows:
        original = Path(r["audio"]["path"])
        anonymous = Path(complete["export_dir"]) / "wav" / f"{r['id']}.wav"
        if not wav_ready(original, r["frames"]) or not wav_ready(anonymous, r["frames"]):
            raise ValueError("Invalid paired 24k training WAV")
        r.update(seconds=r["duration"], paths={"original": str(original), "f3va": str(anonymous)}, edited=False, edited_text=r["text"])
    genders = read_genders(args.root / "datasets/LibriSpeech", args.root / "datasets/librispeech-archives")
    return rows, genders, {"base_complete": digest_json(complete), "corpus": "LibriTTS train-clean-100",
                           "count": len(rows), "conditions": list(CONDITIONS)}


def aeer(args):
    rows, genders, source = privacy_rows(args)
    protocol = select_protocol(rows, genders, args.seed)
    by_id = {r["id"]: r for r in rows}
    identity = {"model": MODEL, "revision": REVISION,
                "packages": {n: importlib.metadata.version(n) for n in ("torch", "torchaudio", "speechbrain", "soundfile")}}
    directory = args.output / "aeer"
    config_guard(directory / "config.json", {"source": source, "protocol": digest_json(protocol), "ecapa": identity})
    atomic_json(directory / "protocol.json", protocol)
    cache = EmbeddingCache(args.root / "cache/tts100-ecapa-aeer-v1.sqlite3", digest_json(identity))
    embed = CachedEmbedder(cache, lambda: make_embedder(find_model_cache(args.root), "cuda"))
    try:
        templates = {}
        for speaker, ids in protocol["enrollment"].items():
            templates[speaker] = mean_template(embed(Path(by_id[uid]["paths"]["original"])) for uid in ids)
            print(f"A-EER enrollment {len(templates)}/{len(protocol['enrollment'])}; cached={embed.hits}, computed={embed.computed}", flush=True)
        probes = sorted(uid for ids in protocol["probes"].values() for uid in ids)
        vectors = {uid: {v: embed(Path(by_id[uid]["paths"][v])) for v in CONDITIONS} for uid in probes}
        summary, trials = verification_scores(protocol, templates, vectors)
    finally:
        cache.close()
    atomic_json(directory / "a-eer.json", {"source": source, "ecapa": identity, "protocol": protocol,
                "scope": "LibriTTS training-data privacy; reconstructed 100-subset trials, not synthesized speech",
                "summary": summary, "trials": trials})
    print(json.dumps(summary, indent=2), flush=True)


def content(args):
    rows, genders, source = privacy_rows(args)
    plans = read_jsonl(args.plans)
    require_ids(plans, [r["id"] for r in rows])
    mapped = {r["id"]: r for r in plans}
    for r in rows:
        p = mapped[r["id"]]
        if p["text"] != r["text"] or p["transcript_source"] != "ground_truth":
            raise ValueError("PII plans differ from LibriTTS ground truth")
        r["pii"] = bool(p.get("detected_entities") or p["edits"])
    protocol = content_protocol(rows, genders, args.seed)
    protocol.update(conditions=list(CONDITIONS), scope="LibriTTS train-clean-100 known-speaker BERT, disjoint fit/dev/enrollment/probes",
                    probe_text="robust Whisper on actual original and F3-VA training audio")
    records = {r["id"]: {k: r[k] for k in ("id", "speaker", "text", "edited_text", "edited", "pii", "paths")} for r in rows}
    directory = args.output / "content"
    config_guard(directory / "config.json", {"source": source, "plans": digest_file(args.plans),
                                             "protocol": digest_json(protocol), "records": digest_json(records)})
    atomic_json(directory / "protocol.json", protocol)
    atomic_json(directory / "records.json", records)
    print(f"C-EER: {len(protocol['enrollment'])} speakers, {len(protocol['trials'])} trials, BERT train/dev={len(protocol['train_ids'])}/{len(protocol['dev_ids'])}", flush=True)


def readback(args):
    import torch
    import whisper
    from whisper.normalizers import EnglishTextNormalizer
    from evaluate_f3va_wer import decoding_options, decoding_seed, word_edits
    from evaluate_seca_ceer import inputs
    directory, protocol, records = inputs(SimpleNamespace(out_dir=args.output))
    options = decoding_options("robust", "cuda")
    identity = {"model": str(args.whisper_model), "sha256": digest_file(args.whisper_model), "version": whisper.__version__,
                "options": options, "seed": args.seed, "decoder": digest_file(Path(__file__).with_name("evaluate_f3va_wer.py"))}
    database = args.root / "cache/tts100-content-whisper-v1.sqlite3"
    database.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(database, timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS transcripts (key TEXT PRIMARY KEY, result TEXT)")
    db.commit()
    ids = sorted(uid for group in protocol["probes"].values() for uid in group)
    model, output = None, {}
    try:
        for uid in ids:
            output[uid] = {}
            for v in CONDITIONS:
                path = Path(records[uid]["paths"][v])
                key = digest_json({"asr": identity, "id": uid, "audio": file_identity(path)})
                cached = db.execute("SELECT result FROM transcripts WHERE key=?", (key,)).fetchone()
                if cached:
                    result = json.loads(cached[0])
                else:
                    if model is None:
                        model = whisper.load_model(str(args.whisper_model), device="cuda")
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        torch.manual_seed(decoding_seed(args.seed, uid))
                        decoded = model.transcribe(audio(path).flatten().numpy(), **options)
                    result = {"text": decoded["text"].strip(), "audio": file_identity(path)}
                    db.execute("INSERT OR REPLACE INTO transcripts VALUES (?,?)", (key, json.dumps(result)))
                    db.commit()
                output[uid][v] = result
            print(f"C-EER Whisper {len(output)}/{len(ids)}", flush=True)
    finally:
        db.close()
    norm = EnglishTextNormalizer()
    quality = {}
    for v in CONDITIONS:
        words = sum(len(norm(records[uid]["text"]).split()) for uid in ids)
        edits = sum(word_edits(norm(records[uid]["text"]).split(), norm(output[uid][v]["text"]).split()) for uid in ids)
        if not words:
            raise ValueError("Empty normalized privacy references")
        quality[v] = {"whisper_wer_percent": 100*edits/words, "reference_words": words, "edits": edits,
                      "empty_transcripts": sum(not output[uid][v]["text"] for uid in ids)}
    atomic_json(directory / "readback.json", {"asr": identity, "protocol": digest_json(protocol), "rows": output, "pii_probe_quality": quality})


def ceer(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from evaluate_seca_ceer import inputs, bert_assets
    directory, protocol, records = inputs(SimpleNamespace(out_dir=args.output))
    attacker = directory / "attacker"
    config, complete = read(attacker / "config.json"), read(attacker / "complete.json")
    if (config["protocol"] != digest_json(protocol)
            or complete != {"config": digest_json(config), "best": digest_file(attacker / "best.pt")}):
        raise ValueError("BERT attacker is incomplete or changed")
    readback = read(directory / "readback.json")
    ids = sorted(uid for group in protocol["probes"].values() for uid in group)
    if readback["protocol"] != digest_json(protocol) or set(readback["rows"]) != set(ids):
        raise ValueError("Wrong or incomplete content readback")
    for uid in ids:
        if set(readback["rows"][uid]) != set(CONDITIONS):
            raise ValueError("Missing content condition")
        for v in CONDITIONS:
            if file_identity(Path(records[uid]["paths"][v])) != readback["rows"][uid][v]["audio"]:
                raise ValueError("Privacy waveform changed after Whisper")
    folder = bert_assets(args)
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    saved = torch.load(attacker / "best.pt", map_location="cpu", weights_only=True)
    if saved["config"] != digest_json(config):
        raise ValueError("Wrong BERT best checkpoint")
    model = AutoModelForSequenceClassification.from_pretrained(str(folder), num_labels=len(saved["labels"]), local_files_only=True)
    model.load_state_dict(saved["model"], strict=True)
    model = model.to("cuda").eval()
    @torch.inference_mode()
    def encode(texts):
        vectors = []
        for start in range(0, len(texts), 32):
            tokens = tokenizer(texts[start:start+32], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
            values = model.base_model(**tokens).pooler_output
            vectors.extend(normalise(v) for v in values.float().cpu().tolist())
        return vectors
    templates = {s: mean_template(encode([records[uid]["text"] for uid in uids])) for s, uids in protocol["enrollment"].items()}
    vectors = {uid: {} for uid in ids}
    for v in CONDITIONS:
        for uid, vector in zip(ids, encode([readback["rows"][uid][v]["text"] for uid in ids])):
            vectors[uid][v] = vector
    summary, trials = verification_scores(protocol, templates, vectors)
    atomic_json(args.output / "c-eer.json", {"scope": protocol["scope"], "source": read(directory / "config.json")["source"],
                "conditions": list(CONDITIONS), "protocol": protocol,
                "bert_config": config, "bert_best_sha256": digest_file(attacker / "best.pt"),
                "classifier_dev_accuracy": saved["dev_accuracy"], "asr": readback["asr"],
                "pii_probe_quality": readback["pii_probe_quality"], "summary": summary, "trials": trials,
                "attacker_warning": "Original content EER is near chance" if summary["original"]["eer_percent"] >= 45 else None,
                "deviations": "Reconstructed LibriTTS train-clean-100 protocol, not paper full-554h trials"})
    print(json.dumps(summary, indent=2), flush=True)


def summary(args):
    bundle = utility(args)
    sim, mos = read(args.output / "secs.json"), read(args.output / "utmos/utmos.json")
    ae, ce = read(args.output / "aeer/a-eer.json"), read(args.output / "c-eer.json")
    if (sim["quality"] != digest_json(bundle) or mos["config"]["quality"] != digest_json(bundle)
            or any(doc["source"]["base_complete"] != bundle["training_data"] for doc in (ae, ce))):
        raise ValueError("Metric reports belong to different quality or training-data inputs")
    if any(doc["summary"][v]["count"] != len(bundle["records"]) for doc in (sim, mos) for v in QUALITY):
        raise ValueError("Incomplete quality scores")
    rows = {}
    for v in QUALITY:
        rows[v] = {"wer_percent": bundle["wer"][v]["wer_percent"], "secs": sim["summary"][v]["mean"],
                   "utmos": mos["summary"][v]["mean"], "quality_utterances": len(bundle["records"]),
                   "a_eer_percent": ae["summary"][v]["eer_percent"] if v in CONDITIONS else None,
                   "c_eer_percent": ce["summary"][v]["eer_percent"] if v in CONDITIONS else None}
    atomic_json(args.output / "summary.json", {"summary": rows,
                "quality_scope": "200k TTS models; fixed small paired probe, not full Table III",
                "privacy_scope": "Original/F3-VA LibriTTS training data; actual-audio ASR for C-EER",
                "reports": {"secs": str(args.output / "secs.json"), "utmos": str(args.output / "utmos/utmos.json"),
                            "aeer": str(args.output / "aeer/a-eer.json"), "ceer": str(args.output / "c-eer.json")}})
    print("condition             WER      SECS    UTMOS    A-EER    C-EER", flush=True)
    for v, r in rows.items():
        privacy = "       —        —" if v == "real_audio" else f"  {r['a_eer_percent']:6.2f}%  {r['c_eer_percent']:6.2f}%"
        print(f"{v:18s} {r['wer_percent']:6.2f}% {r['secs']:8.4f} {r['utmos']:8.4f}{privacy}", flush=True)
    print(f"TTS metrics report: {args.output / 'summary.json'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "secs", "utmos", "aeer", "content", "readback", "ceer", "summary"))
    p.add_argument("--root", type=Path, default=Path(os.environ.get("ROOT", "/data/liaolinghan/audio_anonymization")))
    for name in ("original-probe", "f3va-probe", "output", "base-data", "plans", "f5", "secs-assets", "utmos-hub", "whisper-model"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    args.root = args.root.resolve()
    defaults = {"original_probe": "runs/tts100-probe-original-200k.wx8BuQ", "f3va_probe": "runs/tts100-probe-anonymized-200k.VlxVl1",
                "base_data": "datasets/tts100-f5", "plans": "datasets/tts100-seca-work/plans.jsonl", "f5": "tools/F5-TTS",
                "secs_assets": "models/tts-secs", "utmos_hub": "cache/torch-utmos", "whisper_model": "cache/whisper/large-v3.pt"}
    for name, relative in defaults.items():
        setattr(args, name, (getattr(args, name) or args.root / relative).resolve())
    args.output = (args.output or args.f3va_probe / "table3-metrics").resolve()
    if args.seed != 2026:
        p.error("Use seed 2026 to match the completed models/probes")
    globals()[args.action](args)


if __name__ == "__main__":
    main()
