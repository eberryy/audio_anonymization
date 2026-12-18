"""Full-test Zipformer WER and matched training-corpus privacy inputs for SECA."""

import argparse
from collections import defaultdict
import importlib.metadata
import json
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from prepare_f3va_asr import atomic_json, config_guard, digest_file, digest_json, file_identity, recipe_root, run_command
from prepare_seca_asr import ACCEPTED, get_targets, load_selection, read_jsonl, require_ids
from evaluate_f3va_asr_aeer import (CachedEmbedder, EmbeddingCache, cosine, find_model_cache,
    mean_template, read_genders, select_protocol)
from evaluate_f3va_aeer import equal_error_rate
from evaluate_f3va_speaker import MODEL, REVISION, make_embedder


CONDITIONS = ("original", "f3va", "seca", "f3va_seca")


def decode_arguments(recipe, output, data_dir, bpe):
    return [sys.executable, recipe / "zipformer/decode.py", "--exp-dir", output,
        "--epoch", 1, "--avg", 1, "--use-averaged-model", 0,
        "--decoding-method", "modified_beam_search", "--beam-size", 4,
        "--manifest-dir", data_dir / "original", "--bpe-model", bpe, "--full-libri", 0,
        "--on-the-fly-feats", 0, "--enable-musan", 0, "--num-workers", 4, "--max-duration", 200]


def load_bundle(root, work):
    args = SimpleNamespace(root=root, work=work, base_data=root / "datasets/asr100-zipformer",
                           seca=Path(__file__).resolve().parents[1] / "seca")
    config, rows = load_selection(args)
    labels, targets = get_targets(args)
    plans = read_jsonl(work / "plans.jsonl")
    require_ids(plans, [r["id"] for r in rows])
    planned = {r["id"]: r for r in plans}
    manifests, fingerprints = {}, {}
    by_id = {r["id"]: r for r in rows}
    for variant in ("seca", "f3va_seca"):
        directory = work / variant
        rendered = json.loads((directory / "render.json").read_text())
        manifest = directory / "manifest.jsonl"
        complete = json.loads((directory / "complete.json").read_text())
        if (rendered["input"] != digest_json(config) or rendered["labels"] != labels
                or rendered["variant"] != variant or complete != {"count": len(rows),
                    "config": digest_json(rendered), "manifest": digest_file(manifest)}):
            raise ValueError(f"Incomplete or changed {variant} render")
        treated = read_jsonl(manifest)
        require_ids(treated, by_id)
        for row in treated:
            uid = row["id"]
            if (row["status"] not in ACCEPTED or row["speaker"] != by_id[uid]["speaker"]
                    or file_identity(Path(row["audio"])) != row["audio_identity"]
                    or any(row[k] != targets[uid][k] for k in ("text", "target_text"))
                    or (row["status"] == "edited") != bool(planned[uid]["edits"])):
                raise ValueError(f"Changed treatment/label: {variant} {uid}")
        manifests[variant] = {r["id"]: r for r in treated}
        fingerprints[variant] = complete
    for row in rows:
        uid = row["id"]
        row["paths"] = {"original": row["audio"]["path"], "f3va": row["f3_audio"]["path"],
                        **{v: manifests[v][uid]["audio"] for v in manifests}}
        row["pii"] = bool(planned[uid].get("detected_entities") or planned[uid]["edits"])
        row["edited"] = bool(planned[uid]["edits"])
        row["edited_text"] = targets[uid]["target_text"]
    identity = {"selection": digest_json(config), "labels": labels, "renders": fingerprints}
    return rows, identity


def verification_scores(protocol, templates, embeddings):
    trials = []
    for trial in protocol["trials"]:
        values = embeddings[trial["probe_id"]]
        trials.append(dict(trial, scores={v: cosine(templates[trial["enroll_speaker"]], x)
                                          for v, x in values.items()}))
    variants = next(iter(embeddings.values())).keys()
    summary = {}
    for variant in variants:
        positive = [r["scores"][variant] for r in trials if r["label"] == "target"]
        negative = [r["scores"][variant] for r in trials if r["label"] == "nontarget"]
        summary[variant] = {"eer_percent": 100 * equal_error_rate(positive, negative),
                            "targets": len(positive), "nontargets": len(negative)}
    return summary, trials


def content_protocol(rows, genders, seed):
    """Hold out ALL PII enrollment/probe texts from BERT fitting and model selection."""
    groups = defaultdict(list)
    for row in rows:
        if row["pii"]:
            groups[row["speaker"]].append(row["id"])
    speakers = sorted(s for s, ids in groups.items() if len(ids) >= 3)
    if any(genders.get(s) not in ("M", "F") for s in speakers):
        raise ValueError("Missing speaker gender")
    if any(sum(genders[s] == g for s in speakers) < 2 for g in ("M", "F")):
        raise ValueError("Need at least two eligible speakers of each gender")
    rng = random.Random(seed)
    probes, enrollment = {}, {}
    for speaker in speakers:
        candidates = sorted(groups[speaker])
        probes[speaker] = rng.sample(candidates, 2)
        enrollment[speaker] = [uid for uid in candidates if uid not in probes[speaker]]
    reserved = {uid for ids in enrollment.values() for uid in ids} | {uid for ids in probes.values() for uid in ids}
    normalized = lambda text: " ".join(text.casefold().split())
    reserved_text = {normalized(r["text"]) for r in rows if r["id"] in reserved}
    fitting = defaultdict(list)
    for row in rows:
        if row["id"] not in reserved and normalized(row["text"]) not in reserved_text:
            fitting[row["speaker"]].append(row["id"])
    train, dev = [], []
    for speaker, ids in sorted(fitting.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        if len(ids) < 2:
            continue
        count = max(1, len(ids) // 10)
        dev.extend(ids[:count])
        train.extend(ids[count:])
    train_set = set(train)
    trained_speakers = {r["speaker"] for r in rows if r["id"] in train_set}
    if set(speakers) - trained_speakers:
        raise ValueError("A verification speaker has no disjoint classifier training examples")
    trials = []
    for speaker in speakers:
        for uid in probes[speaker]:
            trials.append({"enroll_speaker": speaker, "probe_id": uid, "label": "target"})
        for gender in ("M", "F"):
            other = rng.choice([s for s in speakers if s != speaker and genders[s] == gender])
            trials.append({"enroll_speaker": speaker, "probe_id": rng.choice(probes[other]), "label": "nontarget"})
    return {"seed": seed, "train_ids": sorted(train), "dev_ids": sorted(dev),
            "enrollment": enrollment, "probes": probes, "trials": trials,
            "excluded_speakers": sorted({r["speaker"] for r in rows} - set(speakers)),
            "scope": "100h known-speaker BERT study, utterance-disjoint fitting/dev/enrollment/probes",
            "exact_text_overlap_policy": "exclude normalized original enrollment/probe text duplicates from fitting/dev",
            "pii_policy": "all Flair-detected PII, including unreplaced entities; no duration filter",
            "enrollment_text": "original corpus GT; mean all reserved non-probe PII embeddings",
            "probe_text": "robust Whisper on actual original/F3-VA/SECA/F3-VA->SECA audio"}


def wer(args):
    train_dir = args.train_dir
    training = json.loads((train_dir / "diagnostic.json").read_text())
    runtime = json.loads((train_dir / "runtime.json").read_text())
    result = json.loads((train_dir / "result.json").read_text())
    data_dir = args.root / "datasets" / ("asr100-" + args.condition.replace("_", "-"))
    data = json.loads((data_dir / "data.json").read_text())
    if (data["condition"] != args.condition or Path(training["data_dir"]).resolve() != data_dir.resolve()
            or runtime["data_config_sha256"] != digest_file(data_dir / "data.json")
            or json.loads((data_dir / "ready.json").read_text()) != {"config_sha256": digest_json(data)}
            or result["status"] != "complete"):
        raise ValueError("Training incomplete, wrong condition or changed prepared data")
    bpe = data_dir / "lang_bpe_500/bpe.model"
    if digest_file(bpe) != training["bpe_sha256"]:
        raise ValueError("BPE differs from training")
    original_eval = args.root / "datasets/asr100-zipformer/evaluation"
    if (data_dir / "evaluation").resolve() != original_eval.resolve():
        raise ValueError("Expected the shared unmodified original evaluation data")
    checkpoint = train_dir / "best-valid-exact.pt"
    output = args.out_dir / "wer"
    config = {"condition": args.condition, "checkpoint": str(checkpoint), "sha256": digest_file(checkpoint),
              "selection": "exact best full original dev loss", "bpe": digest_file(bpe),
              "test": "full original test-clean/test-other", "epoch_alias": 1,
              "avg": 1, "use_averaged_model": False, "beam": 4}
    config_guard(output / "config.json", config)
    alias = output / "epoch-1.pt"
    if not alias.exists():
        alias.symlink_to(checkpoint)
    elif alias.resolve() != checkpoint.resolve():
        raise ValueError("Wrong evaluation checkpoint link")
    recipe = recipe_root(args.root / "tools/icefall")
    run_command(decode_arguments(recipe, output, data_dir, bpe), recipe)
    summaries = sorted(output.glob("**/wer-summary-*.txt"))
    if len(summaries) < 2:
        raise ValueError("Missing full-test WER summaries")
    scores = {}
    for path in summaries:
        print(path.name + "\n" + path.read_text(), flush=True)
        split = next((s for s in ("test-clean", "test-other") if s in path.name), None)
        match = re.search(r"^modified_beam_search_beam-size-4\s+([0-9.]+)\s*$", path.read_text(), re.M)
        if split and match:
            scores[split] = float(match.group(1))
    if set(scores) != {"test-clean", "test-other"}:
        raise ValueError("Cannot parse both complete-test beam-4 WER summaries")
    atomic_json(output / "wer.json", {"config": config, "wer_percent": scores})


def aeer(args):
    import soundfile
    rows, source = load_bundle(args.root, args.work)
    for row in rows:
        info = soundfile.info(row["paths"]["original"])
        if info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
            raise ValueError("Expected 16 kHz mono original audio")
        row["seconds"] = info.duration
    genders = read_genders(args.root / "datasets/LibriSpeech", args.root / "datasets/librispeech-archives")
    protocol = select_protocol(rows, genders, args.seed)
    by_id = {r["id"]: r for r in rows}
    probes = sorted(uid for ids in protocol["probes"].values() for uid in ids)
    for uid in probes:
        for path in by_id[uid]["paths"].values():
            info = soundfile.info(path)
            if info.channels != 1 or info.frames <= 0 or abs(info.duration - by_id[uid]["seconds"]) > 0.041:
                raise ValueError(f"Invalid paired acoustic probe: {uid}, {path}")
    identity = {"model": MODEL, "revision": REVISION, "sample_rate": 16000,
                "packages": {n: importlib.metadata.version(n) for n in ("torch", "torchaudio", "speechbrain", "soundfile")},
                "embedder_sha256": digest_file(Path(__file__).with_name("evaluate_f3va_speaker.py"))}
    out = args.out_dir / "aeer"
    config_guard(out / "config.json", {"source": source, "protocol": digest_json(protocol), "ecapa": identity})
    atomic_json(out / "protocol.json", protocol)
    cache = EmbeddingCache(args.root / "cache/asr100-aeer-ecapa-v1.sqlite3", digest_json(identity))
    model_cache = find_model_cache(args.root)
    embed = CachedEmbedder(cache, lambda: make_embedder(model_cache, "cuda"))
    total = sum(map(len, protocol["enrollment"].values()))
    progress = 0
    def enrollment_vectors(ids):
        nonlocal progress
        for uid in ids:
            yield embed(Path(by_id[uid]["paths"]["original"]))
            progress += 1
            if progress % 1000 == 0 or progress == total:
                print(f"Enrollment {progress}/{total}; cache hits={embed.hits}, computed={embed.computed}", flush=True)
    try:
        templates = {s: mean_template(enrollment_vectors(ids)) for s, ids in protocol["enrollment"].items()}
        vectors = {}
        for number, uid in enumerate(probes, 1):
            vectors[uid] = {v: embed(Path(p)) for v, p in by_id[uid]["paths"].items()}
            if number % 50 == 0 or number == len(probes):
                print(f"Probes {number}/{len(probes)}; cache hits={embed.hits}, computed={embed.computed}", flush=True)
        summary, trials = verification_scores(protocol, templates, vectors)
    finally:
        cache.close()
    atomic_json(out / "a-eer.json", {"source": source, "ecapa": identity, "summary": summary, "trials": trials})
    for v, stats in summary.items():
        print(f"{v:12s} A-EER {stats['eer_percent']:.2f}% ({stats['targets']} target, {stats['nontargets']} nontarget)", flush=True)
    print(f"A-EER report: {out / 'a-eer.json'}", flush=True)


def content(args):
    rows, source = load_bundle(args.root, args.work)
    genders = read_genders(args.root / "datasets/LibriSpeech", args.root / "datasets/librispeech-archives")
    protocol = content_protocol(rows, genders, args.seed)
    out = args.out_dir / "content"
    records = {r["id"]: {k: r[k] for k in
        ("id", "speaker", "text", "edited_text", "edited", "pii", "paths")} for r in rows}
    config_guard(out / "config.json", {"source": source, "protocol": digest_json(protocol),
                                       "records": digest_json(records), "code": digest_file(Path(__file__))})
    atomic_json(out / "protocol.json", protocol)
    atomic_json(out / "records.json", records)
    print(f"C-EER preparation: {len(protocol['enrollment'])} speakers; "
          f"{sum(map(len, protocol['probes'].values()))} probes, {len(protocol['trials'])} trials; "
          f"BERT train/dev={len(protocol['train_ids'])}/{len(protocol['dev_ids'])}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("wer", "aeer", "content"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--work", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--train-dir", type=Path)
    p.add_argument("--condition", choices=("seca", "f3va_seca"), default="f3va_seca")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if args.action == "wer" and not args.train_dir:
        p.error("WER needs --train-dir")
    if args.seed < 0:
        p.error("Seed must be nonnegative")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    args.work = args.work or args.root / "datasets/asr100-seca-work"
    globals()[args.action](args)


if __name__ == "__main__":
    main()

