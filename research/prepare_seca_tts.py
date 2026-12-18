"""Apply shared GT-text SECA plans to the existing paired LibriTTS TTS cohort."""

import argparse
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare_f3va_asr import atomic_json, config_guard, digest_file, digest_json, file_identity
from prepare_f3va_tts import F5_REVISION, UTTERANCE, exclusive, wav_ready
from prepare_seca_asr import (ACCEPTED, SECA_F5_REVISION, SECA_REVISION, VARIANTS,
                             check_seca, link, load_selection,
                             read_journal, read_jsonl, require_ids, validate_plan, write_jsonl)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def base_data(args):
    from train_f3va_tts import data_check
    complete = data_check(args.base_data)
    rows = read_json(args.base_data / "selection.json")
    if len(rows) != 33188 or any(not UTTERANCE.fullmatch(r["id"]) for r in rows):
        raise ValueError("Expected the existing 33,188-row LibriTTS TTS cohort, not LibriSpeech ASR data")
    require_ids(rows, [r["id"] for r in rows])
    if read_json(args.base_data / "config.json").get("condition"):
        raise ValueError("--base-data must be the original/F3-VA paired TTS dataset")
    return complete, rows


def inputs(args):
    complete, rows = base_data(args)
    for row in rows:
        target = Path(complete["export_dir"]) / "wav" / f"{row['id']}.wav"
        if not wav_ready(Path(row["audio"]["path"]), row["frames"]) or not wav_ready(target, row["frames"]):
            raise ValueError(f"Original/F3-VA audio incomplete: {row['id']}")
        row["f3_audio"] = file_identity(target)
    config = {"schema": 1, "scope": "LibriTTS train-clean-100 TTS, GT-text SECA",
              "count": len(rows), "selection": digest_json(rows), "baseline": digest_json(complete),
              "base_data": str(args.base_data), "vocab": complete["vocab"],
              "seca_revision": SECA_REVISION, "seca_sources": check_seca(args.seca),
              "seed": 20261125, "render_seed": 2026,
              "combined_order": "F3-VA -> SECA; reuse existing LibriTTS F3-VA WAVs",
              "code": digest_file(Path(__file__)),
              "helpers": digest_file(Path(__file__).with_name("prepare_seca_asr.py"))}
    config_guard(args.work / "config.json", config)
    with exclusive(args.work / ".lock"):
        write_jsonl(args.work / "selection.jsonl", rows)
        write_jsonl(args.work / "input.jsonl", [
            {"id": r["id"], "speaker": r["speaker"], "text": r["text"], "audio": r["audio"]["path"]}
            for r in rows])
    print(f"TTS SECA inputs: {len(rows):,}; {args.work}", flush=True)


def check_text(text, vocab):
    if not isinstance(text, str) or not text.strip() or "\n" in text or "\r" in text:
        raise ValueError("Empty/multiline TTS transcript")
    unknown = sorted(set(text) - vocab)
    if unknown:
        raise ValueError(f"Characters outside unchanged TTS vocabulary: {unknown}")
    return text


def replacement_ok(text, vocab, words):
    from seca.seca_plan import WORD
    check_text(text, vocab)
    if len(WORD.findall(text)) != words or any(c.isdigit() or (c.isalpha() and not c.isascii()) for c in text):
        raise ValueError("Replacement needs English spelling and the original word count")


def repair_plans(plans, originals, groups, vocab):
    """Reselect unsupported replacement spellings; never change GT text or edit spans."""
    from seca.seca_plan import WORD, apply_edits, normalize
    repaired, changes = [], []
    for row in plans:
        original = originals[row["id"]]
        validate_plan(row, original)
        check_text(row["text"], vocab)
        if (row["edits"] and row["plan_status"] != "planned") or (
                not row["edits"] and row["plan_status"] not in ACCEPTED - {"edited"}):
            raise ValueError(f"Invalid plan disposition: {row['id']}")
        changed = copy.deepcopy(row)
        used = {normalize(e["original"]) for e in row.get("detected_entities", row["edits"])}
        used.update(normalize(e["replacement"]) for e in row["edits"])
        for edit in changed["edits"]:
            words = len(WORD.findall(edit["original"]))
            try:
                replacement_ok(edit["replacement"], vocab, words)
                continue
            except ValueError:
                pass
            options = []
            for candidate in sorted(set(groups.get((edit["label"], words), []))):
                try:
                    replacement_ok(candidate, vocab, words)
                except ValueError:
                    continue
                if normalize(candidate) not in used:
                    options.append(candidate)
            if not options:
                raise ValueError(f"No vocabulary-compatible WikiAnn candidate: {row['id']} {edit['label']}/{words}")
            key = f"20261125:{row['id']}:{edit['start']}:tts-label-repair-v1".encode()
            chosen = options[int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % len(options)]
            changes.append({"id": row["id"], "start": edit["start"], "end": edit["end"],
                            "label": edit["label"], "before": edit["replacement"], "after": chosen})
            edit["replacement"] = chosen
            used.add(normalize(chosen))
        changed["edited_text"] = apply_edits(changed["text"], changed["edits"])
        check_text(validate_plan(changed, original), vocab)
        repaired.append(changed)
    return repaired, changes


def plan(args):
    with exclusive(args.work / ".lock"):
        config, rows = load_selection(args)
        originals = {r["id"]: r for r in rows}
        assets = {name: digest_file(args.seca / name) for name in (
            "models/seca/flair-ner-english-large.bin", "datasets/wikiann/en-train.parquet")}
        assets.update(text_casing="preserve LibriTTS ground-truth casing", code=digest_file(Path(__file__)))
        asset_path = args.work / "plan-assets.json"
        if asset_path.exists() and read_json(asset_path) != assets:
            raise ValueError("Planning assets/code changed")
        atomic_json(asset_path, assets)
        target = args.work / "plans.jsonl"
        if target.exists():
            require_ids(read_jsonl(target), originals)
            print(f"Reuse complete TTS plans: {target}", flush=True)
            return
        from datasets import load_dataset
        from flair.data import Sentence
        from flair.models import SequenceTagger
        from seca.seca_plan import LABELS, apply_edits, choose_edits, entity_pool
        journal = args.work / "plan-progress.jsonl"
        old = {r["id"]: r for r in read_journal(journal)}
        if old.keys() - originals.keys():
            raise ValueError("Unexpected IDs in planning journal")
        for row in old.values():
            validate_plan(row, originals[row["id"]])
        pending = sorted([r for r in rows if r["id"] not in old], key=lambda r: hashlib.sha256(
            f"{config['seed']}:{r['id']}".encode()).digest())
        if pending:
            pool = entity_pool(load_dataset("parquet", data_files=str(args.seca / "datasets/wikiann/en-train.parquet"), split="train"))
            tagger = SequenceTagger.load(str(args.seca / "models/seca/flair-ner-english-large.bin"))
            for offset in range(0, len(pending), 8):
                batch = pending[offset:offset+8]
                # Unlike uppercase LibriSpeech, LibriTTS already has natural case.
                # Keep it for cased NER and retain exact GT character offsets.
                sentences = [Sentence(r["text"]) for r in batch]
                tagger.predict(sentences, mini_batch_size=8)
                with journal.open("a", encoding="utf-8") as stream:
                    for original, sentence in zip(batch, sentences):
                        entities = [(s.start_position, s.end_position, s.tag) for s in sentence.get_spans("ner")]
                        edits = choose_edits(original["text"], entities, pool, config["seed"], original["id"])
                        replaced = {(e["start"], e["end"], e["label"]) for e in edits}
                        detected = [{"start": start, "end": end, "label": label, "original": original["text"][start:end]}
                                    for start, end, label in entities]
                        unresolved = [dict(e, reason="unsupported_type" if e["label"] not in LABELS else "no_candidate")
                                      for e in detected if (e["start"], e["end"], e["label"]) not in replaced]
                        row = {"id": original["id"], "speaker": original["speaker"], "text": original["text"],
                               "audio": original["audio"]["path"], "transcript_source": "ground_truth",
                               "plan_status": "planned" if edits else "no_supported_replacement" if entities else "no_entity",
                               "detected_entities": detected, "unreplaced_entities": unresolved,
                               "edits": edits, "edited_text": apply_edits(original["text"], edits)}
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                        old[row["id"]] = row
                if offset == 0 or (offset+8) % 1000 == 0 or offset+8 >= len(pending):
                    print(f"TTS planning {len(old):,}/{len(rows):,}", flush=True)
        require_ids(list(old.values()), originals)
        write_jsonl(target, [old[r["id"]] for r in rows])
        print(f"TTS plans ready: {len(rows):,}; edited={sum(bool(r['edits']) for r in old.values()):,}", flush=True)


def labels(args):
    from datasets import load_dataset
    from seca.seca_plan import entity_pool
    with exclusive(args.work / ".lock"):
        config, rows = load_selection(args)
        if config["vocab"] != digest_file(args.base_data / "vocab.txt"):
            raise ValueError("Baseline vocabulary changed")
        vocab = set((args.base_data / "vocab.txt").read_text(encoding="utf-8").splitlines())
        raw_path, path = args.work / "plans.jsonl", args.work / "tts-plans.jsonl"
        raw = read_jsonl(raw_path)
        require_ids(raw, [r["id"] for r in rows])
        assets = read_json(args.work / "plan-assets.json")
        wiki = args.seca / "datasets/wikiann/en-train.parquet"
        if assets["datasets/wikiann/en-train.parquet"] != digest_file(wiki):
            raise ValueError("WikiAnn asset changed")
        groups = entity_pool(load_dataset("parquet", data_files=str(wiki), split="train"))
        repaired, changes = repair_plans(raw, {r["id"]: r for r in rows}, groups, vocab)
        targets = [{"id": r["id"], "text": r["edited_text"], "reference_text": r["text"]} for r in repaired]
        seal = {"input_plans": digest_file(raw_path), "plans": digest_json(repaired),
                "targets": digest_json(targets), "vocab": config["vocab"], "assets": assets}
        sealed = args.work / "labels-ok.json"
        if sealed.exists():
            if read_json(sealed) != seal or read_jsonl(path) != repaired or read_jsonl(args.work / "targets.jsonl") != targets:
                raise ValueError("Sealed labels changed; choose a new work directory")
        else:
            if any((args.work / v / "render.json").exists() for v in VARIANTS):
                raise ValueError("Rendering exists without sealed labels; refuse label changes")
            write_jsonl(path, repaired)
            write_jsonl(args.work / "targets.jsonl", targets)
            atomic_json(args.work / "label-repair.json", {"algorithm": "tts-label-repair-v1", "changes": changes,
                        "scope": "replacement spelling only; unchanged entity types, spans and word counts; original vocabulary"})
            atomic_json(sealed, seal)
        print(f"TTS labels ready: {len(targets):,}; spelling repairs={len(changes)}; edited={sum(bool(r['edits']) for r in repaired):,}", flush=True)


def get_plans(args, rows):
    seal = read_json(args.work / "labels-ok.json")
    plans, targets = read_jsonl(args.work / "tts-plans.jsonl"), read_jsonl(args.work / "targets.jsonl")
    if (seal["input_plans"] != digest_file(args.work / "plans.jsonl") or seal["plans"] != digest_json(plans)
            or seal["targets"] != digest_json(targets) or seal["vocab"] != digest_file(args.base_data / "vocab.txt")):
        raise ValueError("Plans, targets or vocabulary changed after validation")
    require_ids(plans, [r["id"] for r in rows])
    require_ids(targets, [r["id"] for r in rows])
    originals = {r["id"]: r for r in rows}
    target_map = {r["id"]: r for r in targets}
    for p in plans:
        if validate_plan(p, originals[p["id"]]) != target_map[p["id"]]["text"]:
            raise ValueError("Plan and training target disagree")
    return seal, plans, target_map


def source_audio(row, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown treatment")
    return Path(row["audio" if variant == "seca" else "f3_audio"]["path"])


def cached_ready(cached, row, target, variant):
    return bool(cached and cached.get("status") in ACCEPTED and cached.get("text") == target["text"]
                and cached.get("source") == file_identity(source_audio(row, variant))
                and Path(cached["audio"]).is_file()
                and file_identity(Path(cached["audio"])) == cached["audio_identity"]
                and wav_ready(Path(cached["audio"]), row["frames"]))


def render(args):
    from importlib.metadata import version
    from importlib.resources import files
    import torch
    import torchaudio
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU for this treatment")
    f5_root = Path(str(files("f5_tts").joinpath("model/cfm.py"))).resolve().parents[3]
    revision = subprocess.check_output(["git", "-C", str(f5_root), "rev-parse", "HEAD"], text=True).strip()
    if revision != SECA_F5_REVISION or subprocess.check_output(
            ["git", "-C", str(f5_root), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Wrong/modified SECA F5 editor source")
    config, rows = load_selection(args)
    seal, plans, targets = get_plans(args, rows)
    originals = {r["id"]: r for r in rows}
    sys.path.insert(0, str(args.seca))
    implementation = importlib.import_module("seca_render")
    os.chdir(args.seca)
    assets = {name: digest_file(args.seca / name) for name in (
        "models/seca/f5-base.safetensors", "models/vocos/config.yaml", "models/vocos/pytorch_model.bin")}
    directory = args.work / args.variant
    render_config = {"input": digest_json(config), "labels": seal, "assets": assets,
                     "condition": args.variant, "seed": 2026, "f5_revision": revision,
                     "code": digest_file(Path(__file__)), "rate": 24000, "exact_original_frames": True,
                     "packages": {p: version(p) for p in ("torch", "torchaudio", "transformers", "vocos", "safetensors")}}
    config_guard(directory / "render.json", render_config)
    with exclusive(directory / ".lock"):
        journal = directory / "progress.jsonl"
        old = {r["id"]: r for r in read_journal(journal)}
        if old.keys() - originals.keys():
            raise ValueError("Unexpected render IDs")
        pending = [p for p in plans if not cached_ready(old.get(p["id"]), originals[p["id"]], targets[p["id"]], args.variant)]
        if args.limit:
            pending = sorted(pending, key=lambda p: (not bool(p["edits"]), p["id"]))[:args.limit]
        aligner = editor = None
        (directory / "wav").mkdir(exist_ok=True)
        for i, p in enumerate(pending, 1):
            row = originals[p["id"]]
            source = source_audio(row, args.variant)
            output = directory / "wav" / f"{row['id']}.wav"
            try:
                result = {**targets[p["id"]], "speaker": row["speaker"], "source": file_identity(source)}
                if p["edits"]:
                    if aligner is None:
                        aligner = implementation.Aligner("cuda")
                        editor = implementation.Editor("cuda", args.seca / "models/seca/f5-base.safetensors")
                    audio, rate = torchaudio.load(source)
                    if rate != 24000 or audio.shape != (1, row["frames"]):
                        raise ValueError("Source is not paired 24 kHz mono audio")
                    edits = aligner.align(audio, rate, p["text"], p["edits"])
                    generated = editor.render(audio, rate, p["edited_text"], edits, 2026).reshape(1, -1)
                    if not generated.numel() or not torch.isfinite(generated).all() or editor.sample_rate != 24000:
                        raise ValueError("Empty/nonfinite/wrong-rate edit")
                    if abs(generated.numel() - row["frames"]) > 960:
                        raise ValueError("Edited duration differs by more than 40 ms")
                    generated = torch.nn.functional.pad(generated[:, :row["frames"]], (0, max(0, row["frames"]-generated.numel())))
                    temporary = output.with_name(output.stem + ".tmp.wav")
                    torchaudio.save(temporary, generated, 24000, encoding="PCM_S", bits_per_sample=16)
                    temporary.replace(output)
                    result.update(status="edited", edits=edits)
                else:
                    link(source, output)
                    result.update(status=p["plan_status"], edits=[])
                if not wav_ready(output, row["frames"]):
                    raise ValueError("Truncated/length-mismatched rendered WAV")
                result.update(audio=str(output), audio_identity=file_identity(output))
            except (RuntimeError, ValueError, KeyError, OSError) as error:
                with journal.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"id": row["id"], "status": "failed", "error": str(error)}) + "\n")
                raise
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            old[row["id"]] = result
            if i <= 10 or i % 100 == 0 or i == len(pending):
                print(f"TTS {args.variant} {i:,}/{len(pending):,}: {row['id']} {result['status']}", flush=True)
        if all(cached_ready(old.get(r["id"]), r, targets[r["id"]], args.variant) for r in rows):
            manifest = directory / "manifest.jsonl"
            write_jsonl(manifest, [old[r["id"]] for r in rows])
            atomic_json(directory / "complete.json", {"count": len(rows), "config": digest_json(render_config),
                                                     "manifest": digest_file(manifest)})
            print(f"Full TTS {args.variant} export ready: {manifest}", flush=True)
        else:
            print("Partial render retained; rerun without --limit to finish", flush=True)


def training_records(rows, rendered, targets):
    require_ids(rendered, [r["id"] for r in rows])
    by_id = {r["id"]: r for r in rendered}
    output = []
    for r in rows:
        edited = by_id[r["id"]]
        if (edited["status"] not in ACCEPTED or edited["text"] != targets[r["id"]]["text"]
                or file_identity(Path(edited["audio"])) != edited["audio_identity"]
                or not wav_ready(Path(edited["audio"]), r["frames"])):
            raise ValueError(f"Treatment audio/text incomplete or changed: {r['id']}")
        output.append({"id": r["id"], "text": edited["text"], "duration": r["duration"], "audio_path": edited["audio"]})
    return output


def prepare(args):
    from datasets.arrow_writer import ArrowWriter
    from train_f3va_tts import data_check
    baseline, base_rows = base_data(args)
    source_config, rows = load_selection(args)
    if source_config["baseline"] != digest_json(baseline):
        raise ValueError("Baseline TTS data changed")
    seal, _, targets = get_plans(args, rows)
    source = args.work / args.variant
    exported, complete = read_json(source / "render.json"), read_json(source / "complete.json")
    if (exported["input"] != digest_json(source_config) or exported["labels"] != seal or exported["condition"] != args.variant
            or complete != {"count": len(rows), "config": digest_json(exported), "manifest": digest_file(source / "manifest.jsonl")}):
        raise ValueError("Incomplete/different SECA treatment export")
    records = training_records(base_rows, read_jsonl(source / "manifest.jsonl"), targets)
    config = {"schema": 1, "f5_revision": F5_REVISION, "selection": digest_json(base_rows),
              "condition": args.variant, "baseline": digest_json(baseline), "export": complete,
              "labels": seal, "training_slot": "anonymized", "evaluation": "unchanged original dev/test",
              "code": digest_file(Path(__file__))}
    output = args.data_dir
    config_guard(output / "config.json", config)
    with exclusive(output / ".lock"):
        if (output / "complete.json").exists():
            data_check(output)
            print(f"Reuse prepared TTS {args.variant} data: {output}", flush=True)
            return
        for name in ("vocab.txt", "dev.json", "selection.json", "original"):
            link(args.base_data / name, output / name)
        treated = output / "anonymized"
        treated.mkdir(exist_ok=True)
        link(args.base_data / "original/duration.json", treated / "duration.json")
        temporary = treated / "raw.arrow.tmp"
        with ArrowWriter(path=str(temporary)) as writer:
            for row in records:
                writer.write(row)
            writer.finalize()
        temporary.replace(treated / "raw.arrow")
        link(source / "manifest.jsonl", output / "treatment.jsonl")
        manifest = {"count": len(rows), "hours": baseline["hours"], "condition": args.variant,
                    "config": digest_json(config), "vocab": baseline["vocab"],
                    "audio_root": baseline["audio_root"], "export_dir": str(source),
                    "audio_identities": digest_json([[r["id"], file_identity(Path(r["audio"]["path"])),
                        file_identity(source / "wav" / f"{r['id']}.wav")] for r in rows]),
                    "files": {name: digest_file(output / name) for name in (
                        "original/raw.arrow", "original/duration.json", "anonymized/raw.arrow", "anonymized/duration.json",
                        "dev.json", "selection.json", "treatment.jsonl")}}
        atomic_json(output / "complete.json", manifest)
        data_check(output)
    print(f"TTS {args.variant} data ready: {output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inputs", "plan", "labels", "render", "prepare"))
    p.add_argument("--root", type=Path, default=Path(os.environ.get("ROOT", "/data/liaolinghan/audio_anonymization")))
    p.add_argument("--base-data", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--seca", type=Path, default=Path(__file__).resolve().parents[1] / "seca")
    p.add_argument("--variant", choices=VARIANTS, default="seca")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if args.limit < 0:
        p.error("--limit must be nonnegative")
    args.root, args.seca = args.root.resolve(), args.seca.resolve()
    args.base_data = (args.base_data or args.root / "datasets/tts100-f5").resolve()
    args.work = (args.work or args.root / "datasets/tts100-seca-work").resolve()
    args.data_dir = (args.data_dir or args.root / "datasets" / ("tts100-" + args.variant.replace("_", "-") + "-f5")).resolve()
    if args.data_dir == args.base_data or args.data_dir == args.work or args.work == args.base_data:
        p.error("Baseline, work and treatment data directories must be separate")
    globals()[args.action](args)


if __name__ == "__main__":
    main()
