"""A reproducible 100h BERT content attacker with disjoint fitting and trials."""

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sqlite3

from evaluate_seca_asr import CONDITIONS, verification_scores
from evaluate_f3va_asr_aeer import mean_template, normalise
from prepare_f3va_asr import atomic_json, config_guard, digest_file, digest_json, file_identity
from prepare_f3va_tts import exclusive


BERT_MODEL = "google-bert/bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
BERT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors")


def inputs(args):
    directory = args.out_dir / "content"
    protocol = json.loads((directory / "protocol.json").read_text())
    records = json.loads((directory / "records.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    if config["protocol"] != digest_json(protocol) or config["records"] != digest_json(records):
        raise ValueError("Content protocol changed")
    sets = [set(protocol[k]) for k in ("train_ids", "dev_ids")]
    sets += [{uid for ids in protocol[k].values() for uid in ids} for k in ("enrollment", "probes")]
    if any(sets[i] & sets[j] for i in range(4) for j in range(i)):
        raise ValueError("Classifier fitting/dev/enrollment/probe utterances overlap")
    if any(uid not in records for ids in sets for uid in ids):
        raise ValueError("Missing content records")
    return directory, protocol, records


def bert_assets(args, online=False):
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download(BERT_MODEL, revision=BERT_REVISION,
        allow_patterns=list(BERT_FILES), local_files_only=not online))
    if not all((folder / f).is_file() for f in BERT_FILES):
        raise FileNotFoundError("Incomplete pinned BERT snapshot")
    return folder


def assets(args):
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        folder = bert_assets(args)
    except (LocalEntryNotFoundError, FileNotFoundError):
        folder = bert_assets(args, online=True)
    print(f"Pinned BERT ready: {folder}", flush=True)


def readback(args):
    import soundfile
    import torch
    import whisper
    from torchaudio.functional import resample
    from evaluate_f3va_wer import decoding_options, decoding_seed, word_edits
    from whisper.normalizers import EnglishTextNormalizer
    directory, protocol, records = inputs(args)
    if args.seed != protocol["seed"]:
        raise ValueError("Use the fixed content protocol seed")
    ids = sorted(uid for group in protocol["probes"].values() for uid in group)
    options = decoding_options("robust", "cuda")
    identity = {"model": str(args.whisper_model), "sha256": digest_file(args.whisper_model),
                "version": whisper.__version__, "options": options, "seed": args.seed,
                "decoder_sha256": digest_file(Path(__file__).with_name("evaluate_f3va_wer.py"))}
    cache_path = args.root / "cache/seca-content-whisper-v1.sqlite3"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(cache_path, timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS transcripts (key TEXT PRIMARY KEY, result TEXT)")
    db.commit()
    model, hits, computed, output = None, 0, 0, {}
    try:
        for number, uid in enumerate(ids, 1):
            output[uid] = {}
            for condition in CONDITIONS:
                path = Path(records[uid]["paths"][condition])
                key = digest_json({"asr": identity, "id": uid, "audio": file_identity(path)})
                cached = db.execute("SELECT result FROM transcripts WHERE key=?", (key,)).fetchone()
                if cached:
                    result = json.loads(cached[0])
                    hits += 1
                else:
                    if model is None:
                        print(f"Loading local Whisper for {len(ids)} PII probes x {len(CONDITIONS)} conditions", flush=True)
                        model = whisper.load_model(str(args.whisper_model), device="cuda")
                    data, rate = soundfile.read(path, dtype="float32", always_2d=True)
                    audio = torch.from_numpy(data.mean(axis=1))
                    if not audio.numel() or not torch.isfinite(audio).all():
                        raise ValueError(f"Invalid content probe audio: {path}")
                    audio = resample(audio, rate, 16000)
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        torch.manual_seed(decoding_seed(args.seed, uid))
                        result = model.transcribe(audio.numpy(), **options)
                    result = {"text": result["text"].strip(), "audio": file_identity(path),
                        "segments": [{k: s.get(k) for k in ("text", "temperature", "avg_logprob", "compression_ratio")}
                                     for s in result.get("segments", [])]}
                    db.execute("INSERT OR REPLACE INTO transcripts VALUES (?,?)", (key, json.dumps(result)))
                    db.commit()
                    computed += 1
                output[uid][condition] = result
            if number % 10 == 0 or number == len(ids):
                print(f"C-EER ASR {number}/{len(ids)}; hits={hits}, computed={computed}", flush=True)
    finally:
        db.close()
    normalizer = EnglishTextNormalizer()
    quality = {}
    for condition in CONDITIONS:
        edits, words, empty = 0, 0, 0
        for uid in ids:
            reference = normalizer(records[uid]["text"] if condition in ("original", "f3va")
                                   else records[uid]["edited_text"]).split()
            hypothesis = normalizer(output[uid][condition]["text"]).split()
            edits += word_edits(reference, hypothesis)
            words += len(reference)
            empty += not bool(hypothesis)
        if not words:
            raise ValueError("Empty normalized probe reference set")
        quality[condition] = {"whisper_wer_percent": 100 * edits / words, "reference_words": words,
                              "edits": edits, "empty_transcripts": empty}
    atomic_json(directory / "readback.json", {"asr": identity, "protocol": digest_json(protocol),
                                             "rows": output, "pii_probe_quality": quality})
    print(f"Content ASR report: {directory / 'readback.json'}", flush=True)


def train(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from accelerate.utils import set_seed
    directory, protocol, records = inputs(args)
    if args.epochs < 1:
        raise ValueError("Positive BERT epoch target required")
    folder = bert_assets(args)
    labels = {s: i for i, s in enumerate(sorted({records[uid]["speaker"] for uid in protocol["train_ids"]}))}
    if any(records[uid]["speaker"] not in labels for uid in protocol["dev_ids"]):
        raise ValueError("Classifier development speaker absent from training")
    config = {"protocol": digest_json(protocol), "original_text": digest_json({uid: records[uid]["text"]
              for k in ("train_ids", "dev_ids") for uid in protocol[k]}), "labels": labels,
              "model": BERT_MODEL, "revision": BERT_REVISION,
              "model_files": {name: digest_file(folder / name) for name in BERT_FILES},
              "epochs": args.epochs, "batch_size": 16, "max_length": 128, "learning_rate": 2e-5,
              "precision": "fp32", "seed": args.seed, "selection": "minimum disjoint classifier dev cross entropy",
              "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers")},
              "code": digest_file(Path(__file__))}
    attacker = directory / "attacker"
    config_guard(attacker / "config.json", config)
    with exclusive(attacker / ".lock"):
        if (attacker / "complete.json").exists():
            complete = json.loads((attacker / "complete.json").read_text())
            if complete != {"config": digest_json(config), "best": digest_file(attacker / "best.pt")}:
                raise ValueError("Completed BERT attacker changed")
            print("Reusing complete BERT attacker", flush=True)
            return
        torch.set_num_threads(1)
        set_seed(args.seed)
        tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(folder), num_labels=len(labels),
                                                                  local_files_only=True).to("cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        start, best = 0, float("inf")
        if (attacker / "last.pt").is_file():
            saved = torch.load(attacker / "last.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            start, best = saved["epoch"], saved["best"]
            torch.set_rng_state(saved["rng"])
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
            del saved
        def save(obj, path):
            temporary = path.with_suffix(".tmp.pt")
            torch.save(obj, temporary)
            temporary.replace(path)
        for epoch in range(start, args.epochs):
            ids = list(protocol["train_ids"])
            random.Random(args.seed + epoch).shuffle(ids)
            model.train()
            for offset in range(0, len(ids), 16):
                batch = [records[uid] for uid in ids[offset:offset+16]]
                tokens = tokenizer([r["text"] for r in batch], padding=True, truncation=True,
                                   max_length=128, return_tensors="pt").to("cuda")
                targets = torch.tensor([labels[r["speaker"]] for r in batch], device="cuda")
                optimizer.zero_grad(set_to_none=True)
                loss = model(**tokens, labels=targets).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite BERT classifier loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if (offset // 16) % 100 == 0:
                    print(f"BERT epoch {epoch+1}/{args.epochs}, {offset}/{len(ids)} texts, loss={float(loss.detach()):.4f}", flush=True)
            model.eval()
            dev_loss, correct, count = 0.0, 0, 0
            with torch.inference_mode():
                for offset in range(0, len(protocol["dev_ids"]), 32):
                    batch = [records[uid] for uid in protocol["dev_ids"][offset:offset+32]]
                    tokens = tokenizer([r["text"] for r in batch], padding=True, truncation=True,
                                       max_length=128, return_tensors="pt").to("cuda")
                    targets = torch.tensor([labels[r["speaker"]] for r in batch], device="cuda")
                    output = model(**tokens, labels=targets)
                    dev_loss += float(output.loss) * len(batch)
                    correct += int((output.logits.argmax(1) == targets).sum())
                    count += len(batch)
            if not count or not math.isfinite(dev_loss):
                raise ValueError("Invalid classifier development set/loss")
            dev_loss /= count
            if dev_loss < best:
                best = dev_loss
                save({"model": model.state_dict(), "labels": labels, "epoch": epoch+1,
                      "dev_loss": dev_loss, "dev_accuracy": correct/count, "config": digest_json(config)}, attacker / "best.pt")
            save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "epoch": epoch+1, "best": best, "rng": torch.get_rng_state(),
                  "cuda_rng": torch.cuda.get_rng_state_all()}, attacker / "last.pt")
            atomic_json(attacker / "status.json", {"epoch": epoch+1, "dev_loss": dev_loss,
                                                  "dev_accuracy": correct/count})
            print(f"BERT dev: epoch={epoch+1} loss={dev_loss:.4f} accuracy={correct/count:.4f}", flush=True)
        atomic_json(attacker / "complete.json", {"config": digest_json(config), "best": digest_file(attacker / "best.pt")})


def score(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    directory, protocol, records = inputs(args)
    attacker = directory / "attacker"
    config = json.loads((attacker / "config.json").read_text())
    complete = json.loads((attacker / "complete.json").read_text())
    if complete != {"config": digest_json(config), "best": digest_file(attacker / "best.pt")}:
        raise ValueError("Incomplete or changed BERT attacker")
    readback = json.loads((directory / "readback.json").read_text())
    if readback["protocol"] != digest_json(protocol):
        raise ValueError("Wrong content ASR protocol")
    probe_ids = sorted(uid for ids in protocol["probes"].values() for uid in ids)
    if set(probe_ids) != set(readback["rows"]):
        raise ValueError("Missing paired probe transcripts")
    for uid in probe_ids:
        if set(readback["rows"][uid]) != set(CONDITIONS):
            raise ValueError("Missing content condition")
        for condition, result in readback["rows"][uid].items():
            if file_identity(Path(records[uid]["paths"][condition])) != result["audio"]:
                raise ValueError("Content probe audio changed after ASR")
    folder = bert_assets(args)
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    saved = torch.load(attacker / "best.pt", map_location="cpu", weights_only=True)
    if saved["config"] != digest_json(config):
        raise ValueError("Wrong BERT best checkpoint")
    model = AutoModelForSequenceClassification.from_pretrained(str(folder), num_labels=len(saved["labels"]),
                                                              local_files_only=True)
    model.load_state_dict(saved["model"], strict=True)
    model = model.to("cuda").eval()
    @torch.inference_mode()
    def encode(texts):
        vectors = []
        for offset in range(0, len(texts), 32):
            tokens = tokenizer(texts[offset:offset+32], padding=True, truncation=True,
                               max_length=128, return_tensors="pt").to("cuda")
            values = model.base_model(**tokens).pooler_output
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite BERT embedding")
            vectors.extend(values.float().cpu().tolist())
        return [normalise(v) for v in vectors]
    templates = {}
    for speaker, ids in protocol["enrollment"].items():
        templates[speaker] = mean_template(encode([records[uid]["text"] for uid in ids]))
    vectors = {uid: {} for uid in probe_ids}
    for condition in CONDITIONS:
        encoded = encode([readback["rows"][uid][condition]["text"] for uid in probe_ids])
        for uid, value in zip(probe_ids, encoded):
            vectors[uid][condition] = value
    summary, trials = verification_scores(protocol, templates, vectors)
    output = args.out_dir / "c-eer.json"
    warning = ("Original C-EER is near chance; this attacker provides weak evidence of additional content privacy"
               if summary["original"]["eer_percent"] >= 45 else None)
    atomic_json(output, {"scope": protocol["scope"], "conditions": list(CONDITIONS),
        "protocol": protocol, "bert_config": config, "bert_best_sha256": digest_file(attacker / "best.pt"),
        "classifier_dev_accuracy": saved["dev_accuracy"], "asr": readback["asr"],
        "pii_probe_quality": readback["pii_probe_quality"],
        "pii_probes": len(probe_ids), "edited_probes": sum(records[uid]["edited"] for uid in probe_ids),
        "summary": summary, "trials": trials, "attacker_warning": warning,
        "deviations": "Reconstructed 100h seen-speaker protocol; original GT enrollment, actual-audio Whisper probes; not exact paper trials/hyperparameters"})
    for condition, value in summary.items():
        print(f"{condition:12s} C-EER {value['eer_percent']:.2f}% ({value['targets']} target, {value['nontargets']} nontarget)", flush=True)
    if warning:
        print(warning, flush=True)
    print(f"C-EER report: {output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("assets", "readback", "train", "score"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--whisper-model", type=Path)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    args.whisper_model = args.whisper_model or args.root / "cache/whisper/large-v3.pt"
    if args.seed < 0:
        p.error("Seed must be nonnegative")
    globals()[args.action](args)


if __name__ == "__main__":
    main()

