"""Bridge the pinned SECA implementation to the working LibriSpeech-100 ASR recipe."""

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import wave
from pathlib import Path

from prepare_f3va_asr import (COUNTS, EVAL_SPLITS, atomic_json, config_guard, digest_file,
                             digest_json, file_identity, read_records, recipe_root, wav_ready)
from prepare_f3va_tts import exclusive

SECA_REVISION = "7f8584387b8a23a30faa398f73b9e9fb67939644"
SECA_F5_REVISION = "600e5fdfbf319f84735557aca80a7aaf60d487e6"
VARIANTS = ("seca", "f3va_seca")
ACCEPTED = {"edited", "no_entity", "no_supported_replacement"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    temporary.replace(path)


def read_journal(path):
    """Keep completed records after a crash during the final JSONL write."""
    if not path.exists():
        return []
    data = path.read_text(encoding="utf-8")
    lines = data.splitlines()
    rows = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines)-1 or data.endswith("\n"):
                raise
            path.replace(path.with_name(path.name + f".interrupted-{time.time_ns()}"))
            write_jsonl(path, rows)
    # A valid last object without a newline still needs separation before append.
    if lines and not data.endswith("\n") and len(rows) == len(lines):
        write_jsonl(path, rows)
    return rows


def require_ids(rows, expected):
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError(f"Cohort differs: {len(ids)} rows, {len(set(expected)-set(ids))} missing, {len(set(ids)-set(expected))} extra")


def normalize_asr_text(text):
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})).upper()
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    if any(c.isdigit() or (c.isalpha() and not c.isascii()) for c in text):
        raise ValueError(f"Replacement needs reviewed English spelling/number pronunciation: {text}")
    text = " ".join(re.sub(r"[^A-Z' ]", " ", text).split())
    if not re.search("[A-Z]", text):
        raise ValueError("Empty ASR target")
    return text


def check_seca(source):
    hashes = json.loads((source / "SOURCE_HASHES.json").read_text(encoding="utf-8"))
    for name, digest in hashes.items():
        if digest_file(source / name) != digest:
            raise ValueError(f"SECA source differs from teammate's release: {name}")
    return hashes


def inputs(args):
    import soundfile as sf
    rows = read_records(args.root / "datasets/LibriSpeech", "train-clean-100", COUNTS["train-clean-100"])
    export = args.root / "datasets/asr100-anonymized"
    exported = json.loads((export / "export.json").read_text())
    complete = json.loads((export / "complete.json").read_text())
    if complete != {"count": len(rows), "config_sha256": digest_json(exported)}:
        raise ValueError("Existing F3-VA export is incomplete")
    old = json.loads((export / "selection.json").read_text())
    if [(r["id"], r["text"], r["audio"]) for r in old] != [(r["id"], r["text"], r["audio"]) for r in rows]:
        raise ValueError("F3-VA export and current original corpus differ")
    for row in rows:
        with wave.open(str(export / "wav" / f"{row['id']}.wav"), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"Invalid F3-VA WAV: {row['id']}")
            source_info = sf.info(row["audio"]["path"])
            if source_info.samplerate != 16000 or source_info.channels != 1 or source_info.frames != audio.getnframes():
                raise ValueError(f"Original/F3-VA duration mismatch: {row['id']}")
            if len(audio.readframes(audio.getnframes())) != audio.getnframes() * 2:
                raise ValueError(f"Truncated F3-VA WAV: {row['id']}")
            row["f3_audio"] = file_identity(export / "wav" / f"{row['id']}.wav")
    config = {"schema": 1, "scope": "full LibriSpeech train-clean-100, GT-text SECA",
              "count": len(rows), "selection": digest_json(rows), "f3_export": digest_json(exported),
              "seca_revision": SECA_REVISION, "seca_sources": check_seca(args.seca),
              "seed": 20261125, "render_seed": 2026,
              "combined_order": "F3-VA -> SECA; reuse existing F3-VA WAVs",
              "code": digest_file(Path(__file__))}
    config_guard(args.work / "config.json", config)
    with exclusive(args.work / ".lock"):
        write_jsonl(args.work / "selection.jsonl", rows)
        source = [{"id": r["id"], "speaker": r["speaker"], "text": r["text"],
                   "audio": str(Path(r["audio"]["path"]).relative_to(args.root / "datasets/LibriSpeech"))} for r in rows]
        write_jsonl(args.work / "input.jsonl", source)
    print(f"SECA inputs ready: {len(rows):,}; {args.work}", flush=True)


def load_selection(args):
    config = json.loads((args.work / "config.json").read_text())
    rows = read_jsonl(args.work / "selection.jsonl")
    if config["selection"] != digest_json(rows) or config["seca_sources"] != check_seca(args.seca):
        raise ValueError("Input selection or SECA implementation changed")
    for row in rows:
        if file_identity(Path(row["audio"]["path"])) != row["audio"] or file_identity(Path(row["f3_audio"]["path"])) != row["f3_audio"]:
            raise ValueError(f"Source audio changed: {row['id']}")
    return config, rows


def plan(args):
    _, rows = load_selection(args)
    target = args.work / "plans.jsonl"
    assets = {name: digest_file(args.seca / name) for name in (
        "models/seca/flair-ner-english-large.bin", "datasets/wikiann/en-train.parquet")}
    assets_path = args.work / "plan-assets.json"
    if assets_path.exists() and json.loads(assets_path.read_text()) != assets:
        raise ValueError("NER or WikiAnn assets changed")
    atomic_json(assets_path, assets)
    if not target.exists():
        temporary = args.work / "plans.pending.jsonl"
        if temporary.exists():
            temporary.replace(args.work / f"plans.interrupted-{time.time_ns()}.jsonl")
        subprocess.run([sys.executable, "-u", str(args.seca / "seca_plan.py"),
                        str(args.work / "input.jsonl"), str(temporary), "--include-unedited",
                        "--seed", "20261125", "--batch-size", "8",
                        "--wikiann-parquet", str(args.seca / "datasets/wikiann/en-train.parquet"),
                        "--ner-model", str(args.seca / "models/seca/flair-ner-english-large.bin")], cwd=args.seca, check=True)
        require_ids(read_jsonl(temporary), [r["id"] for r in rows])
        temporary.replace(target)
    plans = read_jsonl(target)
    require_ids(plans, [r["id"] for r in rows])
    print(f"SECA plans: {len(plans):,}; edited={sum(bool(r['edits']) for r in plans):,}; run labels next", flush=True)


def labels(args):
    import sentencepiece as spm
    from seca.seca_plan import apply_edits
    _, rows = load_selection(args)
    plans = read_jsonl(args.work / "plans.jsonl")
    require_ids(plans, [r["id"] for r in rows])
    originals = {r["id"]: r for r in rows}
    sp = spm.SentencePieceProcessor(model_file=str(args.base_data / "lang_bpe_500/bpe.model"))
    failures, targets = [], []
    for row in plans:
        try:
            if row["text"] != originals[row["id"]]["text"] or row["transcript_source"] != "ground_truth":
                raise ValueError("Require corpus GT text, not ASR pseudo-labels")
            target = apply_edits(row["text"], row["edits"])
            if target != row["edited_text"]:
                raise ValueError("Plan edited_text and edits disagree")
            normalized = normalize_asr_text(target)
            if sp.unk_id() in sp.encode(normalized):
                raise ValueError("Edited target contains unknown tokens in the existing BPE")
            targets.append({"id": row["id"], "target_text": target, "text": normalized})
        except (ValueError, KeyError) as error:
            failures.append({"id": row["id"], "error": str(error)})
    atomic_json(args.work / "label-review.json", failures)
    if failures:
        raise ValueError(f"{len(failures)} labels need review before GPU rendering; see {args.work / 'label-review.json'}")
    write_jsonl(args.work / "targets.jsonl", targets)
    atomic_json(args.work / "labels-ok.json", {"plans": digest_file(args.work / "plans.jsonl"),
                "targets": digest_file(args.work / "targets.jsonl"), "bpe": digest_file(args.base_data / "lang_bpe_500/bpe.model")})
    print(f"All {len(targets):,} target labels covered by the unchanged ASR BPE", flush=True)


def get_targets(args):
    info = json.loads((args.work / "labels-ok.json").read_text())
    if info != {"plans": digest_file(args.work / "plans.jsonl"), "targets": digest_file(args.work / "targets.jsonl"),
                "bpe": digest_file(args.base_data / "lang_bpe_500/bpe.model")}:
        raise ValueError("Targets/plans/tokenizer changed; rerun label validation")
    return info, {r["id"]: r for r in read_jsonl(args.work / "targets.jsonl")}


def render(args):
    from importlib.metadata import version
    from importlib.resources import files
    import torch
    import torchaudio
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA device for SECA rendering")
    f5_root = Path(str(files("f5_tts").joinpath("model/cfm.py"))).resolve().parents[3]
    revision = subprocess.check_output(["git", "-C", str(f5_root), "rev-parse", "HEAD"], text=True).strip()
    if revision != SECA_F5_REVISION or subprocess.check_output(
            ["git", "-C", str(f5_root), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("F5-TTS source differs from the pinned SECA editor")
    config, rows = load_selection(args)
    label_config, targets = get_targets(args)
    originals = {r["id"]: r for r in rows}
    plans = read_jsonl(args.work / "plans.jsonl")
    require_ids(plans, originals)
    sys.path.insert(0, str(args.seca))
    implementation = importlib.import_module("seca_render")
    os.chdir(args.seca)  # Editor resolves models/vocos relative to this directory.
    assets = {name: digest_file(args.seca / name) for name in (
        "models/seca/f5-base.safetensors", "models/vocos/config.yaml", "models/vocos/pytorch_model.bin")}
    directory = args.work / args.variant
    render_config = {"input": digest_json(config), "labels": label_config, "assets": assets,
                     "variant": args.variant, "seed": 2026, "f5_revision": revision,
                     "packages": {p: version(p) for p in ("torch", "torchaudio", "transformers", "vocos", "safetensors")}}
    config_guard(directory / "render.json", render_config)
    with exclusive(directory / ".lock"):
        journal = directory / "progress.jsonl"
        old = {r["id"]: r for r in read_journal(journal)}
        if old.keys() - originals.keys():
            raise ValueError("Unexpected IDs in render journal")
        pending = []
        for row in plans:
            cached = old.get(row["id"])
            if cached and cached["status"] in ACCEPTED and Path(cached["audio"]).is_file():
                if file_identity(Path(cached["audio"])) == cached["audio_identity"]:
                    continue
            pending.append(row)
        if args.limit:
            pending.sort(key=lambda r: (not bool(r["edits"]), r["id"]))
            pending = pending[:args.limit]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        aligner = editor = None
        for number, row in enumerate(pending, 1):
            original = originals[row["id"]]
            source = Path(original["audio"]["path"] if args.variant == "seca" else original["f3_audio"]["path"])
            try:
                result = {"id": row["id"], "speaker": original["speaker"], **targets[row["id"]]}
                if row["edits"]:
                    if aligner is None:
                        aligner = implementation.Aligner(device)
                        editor = implementation.Editor(device, args.seca / "models/seca/f5-base.safetensors")
                    audio, rate = torchaudio.load(source)
                    audio = audio.mean(0, keepdim=True)
                    edits = aligner.align(audio, rate, row["text"], row["edits"])
                    generated = editor.render(audio, rate, row["edited_text"], edits, 2026)
                    if not generated.numel() or not torch.isfinite(generated).all():
                        raise ValueError("Empty/nonfinite edited audio")
                    if abs(generated.numel()/editor.sample_rate - audio.numel()/rate) > 0.04:
                        raise ValueError("Edited duration differs by more than 40ms")
                    output = directory / "wav" / f"{row['id']}.wav"
                    output.parent.mkdir(exist_ok=True)
                    temporary = output.with_name(output.stem + ".tmp.wav")
                    torchaudio.save(temporary, generated.reshape(1, -1), editor.sample_rate,
                                   encoding="PCM_S", bits_per_sample=16)
                    temporary.replace(output)
                    result.update(status="edited", audio=str(output), edits=edits)
                else:
                    status = row["plan_status"]
                    if status not in ACCEPTED:
                        raise ValueError(f"Unusable plan disposition: {status}")
                    result.update(status=status, audio=str(source), edits=[])
                result["audio_identity"] = file_identity(Path(result["audio"]))
            except (RuntimeError, ValueError, KeyError) as error:
                with journal.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"id": row["id"], "status": "failed", "error": str(error)}) + "\n")
                raise
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            old[row["id"]] = result
            print(f"{args.variant} {number:,}/{len(pending):,}: {row['id']} {result['status']}", flush=True)
        if set(old) == set(originals) and all(r["status"] in ACCEPTED for r in old.values()):
            manifest = directory / "manifest.jsonl"
            write_jsonl(manifest, [old[key] for key in sorted(old)])
            atomic_json(directory / "complete.json", {"count": len(old), "config": digest_json(render_config),
                        "manifest": digest_file(manifest)})
            print(f"Full {args.variant} export ready: {manifest}", flush=True)
        else:
            print(f"Partial render retained: {len(old):,}/{len(originals):,}; rerun without --limit to finish", flush=True)


def link(source, target):
    if not source.exists():
        raise FileNotFoundError(source)
    if target.exists() or target.is_symlink():
        if target.resolve() != source.resolve():
            raise ValueError(f"Existing path points elsewhere: {target}")
    else:
        target.symlink_to(source, target_is_directory=source.is_dir())


def prepare(args):
    import importlib.metadata
    import torch
    import torchaudio
    from lhotse import CutSet, Fbank, FbankConfig, LilcomChunkyWriter, MonoCut, Recording, SupervisionSegment
    recipe_root(args.icefall)
    torch.set_num_threads(1)
    source_config, source_rows = load_selection(args)
    label_config, _ = get_targets(args)
    base_config = json.loads((args.base_data / "data.json").read_text())
    if json.loads((args.base_data / "ready.json").read_text()) != {"config_sha256": digest_json(base_config)}:
        raise ValueError("Existing baseline ASR data incomplete")
    source = args.work / args.variant
    complete = json.loads((source / "complete.json").read_text())
    manifest = source / "manifest.jsonl"
    if complete != {"count": len(source_rows), "config": digest_json(json.loads((source / "render.json").read_text())),
                    "manifest": digest_file(manifest)}:
        raise ValueError("SECA render is incomplete")
    rows = read_jsonl(manifest)
    require_ids(rows, [r["id"] for r in source_rows])
    for row in rows:
        if row["status"] not in ACCEPTED or file_identity(Path(row["audio"])) != row["audio_identity"]:
            raise ValueError(f"Failed/changed treatment audio: {row['id']}")
    output = args.root / "datasets" / f"asr100-{args.variant.replace('_', '-')}"
    config = {"schema": 1, "condition": args.variant, "input": digest_json(source_config),
              "baseline": digest_json(base_config), "labels": label_config, "export": complete,
              "speed_factors": [1, 0.9, 1.1], "evaluation": "unchanged original dev/test",
              "compatibility_slot": "original", "code": digest_file(Path(__file__)),
              "packages": {p: importlib.metadata.version(p) for p in ("torch", "torchaudio", "lhotse", "lilcom")}}
    config_guard(output / "data.json", config)
    with exclusive(output / ".lock"):
        training = output / "original"
        training.mkdir(exist_ok=True)
        link(args.base_data / "lang_bpe_500", output / "lang_bpe_500")
        link(args.base_data / "evaluation", output / "evaluation")
        for split in EVAL_SPLITS:
            link(args.base_data / "evaluation" / f"librispeech_cuts_{split}.jsonl.gz", training / f"librispeech_cuts_{split}.jsonl.gz")
        destination = training / "librispeech_cuts_train-clean-100.jsonl.gz"
        if not destination.exists():
            cuts = []
            for row in rows:
                path = Path(row["audio"])
                recording = Recording.from_file(path, recording_id=row["id"])
                if recording.num_channels != 1:
                    raise ValueError(f"Expected mono: {path}")
                if recording.sampling_rate != 16000:
                    # Materialize resampling: diagnostic probes intentionally skip speed-transform cuts.
                    target = output / "wav16k" / f"{row['id']}.wav"
                    frames = round(recording.duration * 16000)
                    if not wav_ready(target, frames):
                        audio, rate = torchaudio.load(path)
                        audio = torchaudio.functional.resample(audio, rate, 16000)
                        if abs(audio.shape[-1] - frames) > 1:
                            raise ValueError("Unexpected resampling length")
                        audio = torch.nn.functional.pad(audio[:, :frames], (0, max(0, frames-audio.shape[-1])))
                        target.parent.mkdir(exist_ok=True)
                        temporary = target.with_name(target.stem + ".tmp.wav")
                        torchaudio.save(temporary, audio, 16000, encoding="PCM_S", bits_per_sample=16)
                        temporary.replace(target)
                    recording = Recording.from_file(target, recording_id=row["id"])
                supervision = SupervisionSegment(id=row["id"], recording_id=row["id"], start=0,
                              duration=recording.duration, channel=0, text=row["text"], language="English", speaker=row["speaker"])
                cuts.append(MonoCut(id=row["id"], start=0, duration=recording.duration, channel=0,
                                   recording=recording, supervisions=[supervision]))
            cuts = CutSet.from_cuts(cuts)
            cuts = cuts + cuts.perturb_speed(0.9) + cuts.perturb_speed(1.1)
            cuts = cuts.compute_and_store_features(extractor=Fbank(FbankConfig(num_mel_bins=80)),
                   storage_path=str(training / "train_features"), num_jobs=args.num_jobs, storage_type=LilcomChunkyWriter)
            temporary = destination.with_name("train.tmp.jsonl.gz")
            cuts.to_file(temporary)
            temporary.replace(destination)
        atomic_json(output / "ready.json", {"config_sha256": digest_json(config)})
    print(f"ASR {args.variant} data ready: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inputs", "plan", "labels", "render", "prepare"))
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ROOT", "/data/liaolinghan/audio_anonymization")))
    parser.add_argument("--seca", type=Path, default=Path(__file__).resolve().parent / "seca")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--base-data", type=Path)
    parser.add_argument("--icefall", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="seca")
    parser.add_argument("--limit", type=int, default=0, help="Render at most N additional rows (edits first); 0 finishes all")
    parser.add_argument("--num-jobs", type=int, default=8)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.work = (args.work or args.root / "datasets/asr100-seca-work").resolve()
    args.base_data = (args.base_data or args.root / "datasets/asr100-zipformer").resolve()
    args.icefall = (args.icefall or args.root / "tools/icefall").resolve()
    args.seca = args.seca.resolve()
    if args.limit < 0 or args.num_jobs < 1:
        parser.error("Invalid limit/job count")
    globals()[args.action](args)


if __name__ == "__main__":
    main()
