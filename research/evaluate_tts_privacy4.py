"""Extend completed LibriTTS privacy trials to SECA and F3-VA->SECA, without retraining."""
import argparse
import copy
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from prepare_f3va_asr import atomic_json, config_guard, digest_file, digest_json, file_identity
from prepare_f3va_tts import exclusive, wav_ready
from prepare_seca_asr import ACCEPTED, read_jsonl, require_ids, validate_plan
from evaluate_f3va_asr_aeer import (CachedEmbedder, EmbeddingCache, find_model_cache,
                                   mean_template, normalise)
from evaluate_seca_asr import verification_scores

CONDITIONS = ("original", "f3va", "seca", "f3va_seca")
ADDED = ("seca", "f3va_seca")
# Exact published LF/CRLF versions with the pre-readback JSON tuple/list bug.
# Resume their input identity unchanged so completed A-EER remains reusable.
PRE_JSON_IDENTITY_FIX = {
    "44b9a2bb8efb820038bb3ef9ba184264f20ce839bc3df67593b07f795a43915d",
    "77154e4475277a283084aeaaa8edf434808e8ef7caa3eff3b438d5c1f9a95f0c",
}
BASE_FILES = ("config.json", "aeer/config.json", "aeer/protocol.json", "aeer/a-eer.json",
              "content/config.json", "content/protocol.json", "content/records.json", "content/readback.json",
              "content/attacker/config.json", "content/attacker/complete.json", "c-eer.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def privacy_config_guard(path, expected):
    if path.exists():
        saved = read(path)
        if saved == expected:
            return saved
        if saved.get("code") in PRE_JSON_IDENTITY_FIX and {
                k: v for k, v in saved.items() if k != "code"} == {
                k: v for k, v in expected.items() if k != "code"}:
            print("Resume known JSON-identity fix; retained original input config and completed A-EER", flush=True)
            return saved
    config_guard(path, expected)
    return expected


def check_readback_identity(previous, identity, protocol):
    if previous["protocol"] != digest_json(protocol):
        raise ValueError("Baseline content trial protocol differs; do not resample it")
    # JSON stores the temperature tuple as a list. Compare the persisted semantic
    # identity exactly as the per-audio cache does; retain all real option checks.
    before = previous["asr"]
    if digest_json(before) != digest_json(identity):
        missing = {"missing": True}
        changed = [k for k in sorted(set(before) | set(identity))
                   if digest_json(before.get(k, missing)) != digest_json(identity.get(k, missing))]
        raise ValueError("Use the same robust Whisper model/settings as the baseline; changed fields: " + ", ".join(changed))


def extend_records(rows, old_records, plans, treatments, identity=file_identity, ready=wav_ready):
    """Check exact cohorts, actual treatment labels and original/F3-VA source routing."""
    require_ids(plans, [r["id"] for r in rows])
    planned = {p["id"]: p for p in plans}
    if set(old_records) != {r["id"] for r in rows}:
        raise ValueError("Prior content records and TTS training cohort differ")
    manifests = {}
    for v in ADDED:
        require_ids(treatments[v], [r["id"] for r in rows])
        manifests[v] = {r["id"]: r for r in treatments[v]}
    result = {}
    for row in rows:
        uid, prior, plan = row["id"], old_records[row["id"]], planned[row["id"]]
        target = validate_plan(plan, row)
        if (prior["speaker"] != row["speaker"] or prior["text"] != row["text"]
                or prior["pii"] != bool(plan.get("detected_entities") or plan["edits"])):
            raise ValueError(f"Original text, speaker or PII cohort changed: {uid}")
        paths = dict(row["paths"])
        for v in ("original", "f3va"):
            if identity(Path(paths[v])) != identity(Path(prior["paths"][v])):
                raise ValueError("Baseline original/F3-VA audio routing changed")
        for v in ADDED:
            treated = manifests[v][uid]
            if (treated["speaker"] != row["speaker"] or treated["text"] != target
                    or treated["reference_text"] != row["text"] or treated["status"] not in ACCEPTED
                    or (treated["status"] == "edited") != bool(plan["edits"])):
                raise ValueError(f"Treatment speaker, label or status differs: {v} {uid}")
            expected_source = paths["original" if v == "seca" else "f3va"]
            if treated["source"] != identity(Path(expected_source)):
                raise ValueError(f"Wrong treatment input audio: {v} {uid}")
            output = Path(treated["audio"])
            if identity(output) != treated["audio_identity"] or not ready(output, row["frames"]):
                raise ValueError(f"Changed/truncated/nonpaired treatment WAV: {v} {uid}")
            paths[v] = str(output)
        result[uid] = {"id": uid, "speaker": row["speaker"], "text": row["text"], "pii": prior["pii"],
                       "frames": row["frames"], "paths": paths,
                       "texts": {"original": row["text"], "f3va": row["text"], "seca": target, "f3va_seca": target},
                       "audio_identities": {v: identity(Path(p)) for v, p in paths.items()}}
    return result


def protocol_ids(protocol):
    return {uid for key in ("enrollment", "probes") for values in protocol[key].values() for uid in values}


def check_protocol(protocol, records, content=False):
    enrollment = {u for values in protocol["enrollment"].values() for u in values}
    probes = {u for values in protocol["probes"].values() for u in values}
    if not enrollment or not probes or enrollment & probes or (enrollment | probes) - records.keys():
        raise ValueError("Missing/overlapping enrollment or probe records")
    if content:
        groups = [set(protocol["train_ids"]), set(protocol["dev_ids"]), enrollment, probes]
        if any(groups[i] & groups[j] for i in range(4) for j in range(i)):
            raise ValueError("BERT fit/dev/enrollment/probe leakage")
        if any(not records[uid]["pii"] for uid in enrollment | probes):
            raise ValueError("Content trial includes a non-PII utterance")
    for trial in protocol["trials"]:
        uid, speaker = trial["probe_id"], trial["enroll_speaker"]
        if uid not in probes or speaker not in protocol["enrollment"]:
            raise ValueError("Trial is outside the frozen enrollment/probe cohort")
        if (trial["label"] == "target") != (records[uid]["speaker"] == speaker):
            raise ValueError("Speaker-verification trial label is wrong")


def prepare(args):
    from train_f3va_tts import data_check
    from evaluate_tts_table3 import privacy_rows
    from evaluate_seca_ceer import inputs
    rows, _, source = privacy_rows(SimpleNamespace(root=args.root, base_data=args.base_data, output=args.base_metrics))
    _, content_protocol, prior = inputs(SimpleNamespace(out_dir=args.base_metrics))
    acoustic = read(args.base_metrics / "aeer/protocol.json")
    ae, ce = read(args.base_metrics / "aeer/a-eer.json"), read(args.base_metrics / "c-eer.json")
    acfg = read(args.base_metrics / "aeer/config.json")
    if (ae["protocol"] != acoustic or acfg["protocol"] != digest_json(acoustic)
            or ce["protocol"] != content_protocol or any(d["source"] != source for d in (ae, ce))):
        raise ValueError("Prior privacy reports do not match their frozen protocols/training data")
    attacker = args.base_metrics / "content/attacker"
    bert_config, complete = read(attacker / "config.json"), read(attacker / "complete.json")
    sha = digest_file(attacker / "best.pt")
    if (bert_config["protocol"] != digest_json(content_protocol) or ce["bert_config"] != bert_config
            or complete != {"config": digest_json(bert_config), "best": sha} or ce["bert_best_sha256"] != sha):
        raise ValueError("Existing LibriTTS BERT attacker is incomplete or changed")
    full_plan = read(args.full_eval / "plan.json")
    base = data_check(args.base_data)
    manifests, datasets = {}, {}
    for v in CONDITIONS:
        spec = full_plan["models"][v]
        directory = Path(spec["data"])
        prepared = data_check(directory)
        if spec["training_config"]["data"] != digest_json(prepared):
            raise ValueError(f"Privacy data differs from the evaluated TTS model: {v}")
        datasets[v] = {"directory": str(directory), "complete": digest_json(prepared)}
        if read(directory / "selection.json") != read(args.base_data / "selection.json"):
            raise ValueError("Treatment training cohort differs from baseline")
        if v in ADDED:
            if prepared.get("condition") != v or read(directory / "config.json")["baseline"] != digest_json(base):
                raise ValueError("Wrong treatment dataset identity")
            manifests[v] = read_jsonl(directory / "treatment.jsonl")
        elif prepared != base:
            raise ValueError("Wrong original/F3-VA paired dataset")
    records = extend_records(rows, prior, read_jsonl(args.plans), manifests)
    check_protocol(acoustic, records)
    check_protocol(content_protocol, records, content=True)
    config = {"schema": 1, "scope": "Four-condition LibriTTS TTS training-data privacy; frozen original two-condition trials",
              "conditions": list(CONDITIONS), "base_metrics": str(args.base_metrics), "datasets": datasets,
              "base_files": {n: digest_file(args.base_metrics / n) for n in BASE_FILES},
              "attacker_sha256": sha, "plans_sha256": digest_file(args.plans), "full_plan": digest_file(args.full_eval / "plan.json"),
              "records": digest_json(records), "source": source, "seed": 2026, "code": digest_file(Path(__file__))}
    config = privacy_config_guard(args.output / "config.json", config)
    with exclusive(args.output / ".lock"):
        if config["code"] in PRE_JSON_IDENTITY_FIX:
            atomic_json(args.output / "code-compatibility.json", {
                "reason": "JSON-equivalent tuple/list comparison fix; data/model/protocol identity unchanged",
                "preserved_input_config": digest_json(config), "original_code": config["code"],
                "executed_code": digest_file(Path(__file__))})
        atomic_json(args.output / "records.json", records)
        atomic_json(args.output / "aeer-protocol.json", acoustic)
        atomic_json(args.output / "content-protocol.json", content_protocol)
    print(f"Frozen TTS privacy: {len(records):,} training utterances; A trials={len(acoustic['trials'])}, C trials={len(content_protocol['trials'])}; reuse BERT best", flush=True)


def inputs(args):
    config, records = read(args.output / "config.json"), read(args.output / "records.json")
    if (config["code"] not in PRE_JSON_IDENTITY_FIX | {digest_file(Path(__file__))}
            or config["records"] != digest_json(records)):
        raise ValueError("Privacy input/configuration changed")
    if any(digest_file(args.base_metrics / n) != sha for n, sha in config["base_files"].items()):
        raise ValueError("A frozen baseline report/protocol/attacker config changed")
    if digest_file(args.full_eval / "plan.json") != config["full_plan"]:
        raise ValueError("The matched full-evaluation model/data plan changed")
    for data in config["datasets"].values():
        directory = Path(data["directory"])
        complete = read(directory / "complete.json")
        if digest_json(complete) != data["complete"] or complete["config"] != digest_json(read(directory / "config.json")):
            raise ValueError("Prepared TTS training-data identity changed")
    acoustic, content = read(args.output / "aeer-protocol.json"), read(args.output / "content-protocol.json")
    if acoustic != read(args.base_metrics / "aeer/protocol.json") or content != read(args.base_metrics / "content/protocol.json"):
        raise ValueError("Do not resample existing acoustic/content trials")
    check_protocol(acoustic, records)
    check_protocol(content, records, content=True)
    for uid in protocol_ids(acoustic) | protocol_ids(content):
        row = records[uid]
        for v in CONDITIONS:
            if file_identity(Path(row["paths"][v])) != row["audio_identities"][v]:
                raise ValueError(f"Privacy waveform changed: {v} {uid}")
    return config, records, acoustic, content


def match_baseline(baseline, summary, trials, tolerance=1e-5):
    if len(baseline["trials"]) != len(trials):
        raise ValueError("Baseline trial count changed")
    for before, after in zip(baseline["trials"], trials):
        if {k: v for k, v in before.items() if k != "scores"} != {k: v for k, v in after.items() if k != "scores"}:
            raise ValueError("Frozen trial ordering/metadata changed")
        for v in ("original", "f3va"):
            if not math.isfinite(after["scores"][v]) or abs(before["scores"][v]-after["scores"][v]) > tolerance:
                raise ValueError(f"Baseline {v} verification scores changed; do not merge the new results")
    for v in ("original", "f3va"):
        if abs(baseline["summary"][v]["eer_percent"]-summary[v]["eer_percent"]) > 1e-6:
            raise ValueError(f"Baseline {v} EER no longer matches")


def aeer(args):
    from evaluate_f3va_speaker import make_embedder
    config, records, protocol, _ = inputs(args)
    baseline = read(args.base_metrics / "aeer/a-eer.json")
    identity = baseline["ecapa"]
    if any(importlib.metadata.version(p) != version for p, version in identity["packages"].items()):
        raise ValueError("Use the same ECAPA evaluation environment as the completed baseline")
    cache = EmbeddingCache(args.root / "cache/tts100-ecapa-aeer-v1.sqlite3", digest_json(identity))
    embed = CachedEmbedder(cache, lambda: make_embedder(find_model_cache(args.root), "cuda"))
    try:
        templates = {}
        for speaker, ids in protocol["enrollment"].items():
            templates[speaker] = mean_template(embed(Path(records[uid]["paths"]["original"])) for uid in ids)
            print(f"Cached enrollment {len(templates)}/{len(protocol['enrollment'])}; hits={embed.hits}, computed={embed.computed}", flush=True)
        ids = sorted(uid for group in protocol["probes"].values() for uid in group)
        vectors = {}
        for uid in ids:
            vectors[uid] = {v: embed(Path(records[uid]["paths"][v])) for v in CONDITIONS}
            if len(vectors) % 50 == 0 or len(vectors) == len(ids):
                print(f"A-EER probes {len(vectors)}/{len(ids)}; hits={embed.hits}, computed={embed.computed}", flush=True)
        summary, trials = verification_scores(protocol, templates, vectors)
    finally:
        cache.close()
    match_baseline(baseline, summary, trials)
    atomic_json(args.output / "a-eer.json", {"input": digest_json(config), "corpus": "LibriTTS train-clean-100",
                "protocol": protocol, "ecapa": identity, "summary": summary, "trials": trials,
                "protocol_label_note": "Exact inherited baseline trials; actual corpus is LibriTTS even if the generic legacy protocol carries a LibriSpeech label",
                "baseline_reproduced": True, "enrollment": "unchanged original training utterances"})
    print(json.dumps(summary, indent=2), flush=True)


def merge_readback(old, added, records, ids):
    if set(old) != set(ids) or set(added) != set(ids):
        raise ValueError("Missing paired content transcripts")
    output = {}
    for uid in ids:
        if set(old[uid]) != {"original", "f3va"} or set(added[uid]) != set(ADDED):
            raise ValueError("Wrong content condition set")
        output[uid] = {**copy.deepcopy(old[uid]), **added[uid]}
        for v in CONDITIONS:
            if output[uid][v]["audio"] != file_identity(Path(records[uid]["paths"][v])):
                raise ValueError("Transcript was computed on different audio")
    return output


def readback(args):
    import torch
    import whisper
    from whisper.normalizers import EnglishTextNormalizer
    from evaluate_f3va_wer import decoding_options, decoding_seed, word_edits
    from evaluate_tts_table3 import audio
    config, records, _, protocol = inputs(args)
    old = read(args.base_metrics / "content/readback.json")
    options = decoding_options("robust", "cuda")
    identity = {"model": str(args.whisper_model), "sha256": digest_file(args.whisper_model), "version": whisper.__version__,
                "options": options, "seed": 2026, "decoder": digest_file(Path(__file__).with_name("evaluate_f3va_wer.py"))}
    check_readback_identity(old, identity, protocol)
    ids = sorted(uid for group in protocol["probes"].values() for uid in group)
    db = sqlite3.connect(args.root / "cache/tts100-content-whisper-v1.sqlite3", timeout=60)
    db.execute("CREATE TABLE IF NOT EXISTS transcripts (key TEXT PRIMARY KEY, result TEXT)")
    db.commit()
    model, added, hits, computed = None, {}, 0, 0
    try:
        for uid in ids:
            added[uid] = {}
            for v in ADDED:
                path = Path(records[uid]["paths"][v])
                key = digest_json({"asr": identity, "id": uid, "audio": file_identity(path)})
                cached = db.execute("SELECT result FROM transcripts WHERE key=?", (key,)).fetchone()
                if cached:
                    result = json.loads(cached[0])
                    hits += 1
                else:
                    if model is None:
                        model = whisper.load_model(str(args.whisper_model), device="cuda")
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        torch.manual_seed(decoding_seed(2026, uid))
                        decoded = model.transcribe(audio(path).flatten().numpy(), **options)
                    result = {"text": decoded["text"].strip(), "audio": file_identity(path)}
                    db.execute("INSERT OR REPLACE INTO transcripts VALUES (?,?)", (key, json.dumps(result)))
                    db.commit()
                    computed += 1
                added[uid][v] = result
            if len(added) % 10 == 0 or len(added) == len(ids):
                print(f"New content readback {len(added)}/{len(ids)}; hits={hits}, computed={computed}", flush=True)
    finally:
        db.close()
    output = merge_readback(old["rows"], added, records, ids)
    norm, quality = EnglishTextNormalizer(), {}
    for v in CONDITIONS:
        words = sum(len(norm(records[uid]["texts"][v]).split()) for uid in ids)
        errors = sum(word_edits(norm(records[uid]["texts"][v]).split(), norm(output[uid][v]["text"]).split()) for uid in ids)
        if not words:
            raise ValueError("Empty normalized content references")
        quality[v] = {"whisper_wer_percent": 100*errors/words, "reference_words": words, "edits": errors,
                      "empty_transcripts": sum(not output[uid][v]["text"] for uid in ids)}
    if any(quality[v] != old["pii_probe_quality"][v] for v in ("original", "f3va")):
        raise ValueError("Existing content readback quality changed")
    atomic_json(args.output / "readback.json", {"input": digest_json(config), "protocol": digest_json(protocol),
                "asr": identity, "rows": output, "pii_probe_quality": quality,
                "implementation_code": digest_file(Path(__file__)),
                "baseline_transcripts": "reused unchanged", "new_transcripts": list(ADDED)})


def ceer(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from evaluate_seca_ceer import bert_assets
    config, records, _, protocol = inputs(args)
    baseline = read(args.base_metrics / "c-eer.json")
    attacker = args.base_metrics / "content/attacker"
    bert_config = read(attacker / "config.json")
    if any(importlib.metadata.version(p) != version for p, version in bert_config["packages"].items()):
        raise ValueError("Use the same BERT environment as the baseline")
    if digest_file(attacker / "best.pt") != config["attacker_sha256"]:
        raise ValueError("Do not replace/retrain the frozen LibriTTS BERT attacker")
    readback = read(args.output / "readback.json")
    if readback["input"] != digest_json(config) or readback["protocol"] != digest_json(protocol):
        raise ValueError("Wrong four-condition readback")
    ids = sorted(uid for group in protocol["probes"].values() for uid in group)
    merge_readback({uid: {v: r[v] for v in ("original", "f3va")} for uid, r in readback["rows"].items()},
                   {uid: {v: r[v] for v in ADDED} for uid, r in readback["rows"].items()}, records, ids)
    folder = bert_assets(args)
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    saved = torch.load(attacker / "best.pt", map_location="cpu", weights_only=True)
    if saved["config"] != digest_json(bert_config) or bert_config["protocol"] != digest_json(protocol):
        raise ValueError("Wrong BERT training protocol/configuration")
    model = AutoModelForSequenceClassification.from_pretrained(str(folder), num_labels=len(saved["labels"]), local_files_only=True)
    model.load_state_dict(saved["model"], strict=True)
    model = model.to("cuda").eval()
    @torch.inference_mode()
    def encode(texts):
        vectors = []
        for start in range(0, len(texts), 32):
            tokens = tokenizer(texts[start:start+32], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
            vectors.extend(normalise(v) for v in model.base_model(**tokens).pooler_output.float().cpu().tolist())
        return vectors
    templates = {s: mean_template(encode([records[uid]["text"] for uid in uids])) for s, uids in protocol["enrollment"].items()}
    vectors = {uid: {} for uid in ids}
    for v in CONDITIONS:
        for uid, vector in zip(ids, encode([readback["rows"][uid][v]["text"] for uid in ids])):
            vectors[uid][v] = vector
    summary, trials = verification_scores(protocol, templates, vectors)
    match_baseline(baseline, summary, trials)
    atomic_json(args.output / "c-eer.json", {"input": digest_json(config), "protocol": protocol, "conditions": list(CONDITIONS),
                "implementation_code": digest_file(Path(__file__)),
                "bert_config": bert_config, "bert_best_sha256": config["attacker_sha256"],
                "classifier_dev_accuracy": saved["dev_accuracy"], "asr": readback["asr"],
                "pii_probe_quality": readback["pii_probe_quality"], "summary": summary, "trials": trials,
                "attacker_warning": "Original content EER is near chance" if summary["original"]["eer_percent"] >= 45 else None,
                "baseline_reproduced": True, "training": "reused original LibriTTS BERT attacker; no new training"})
    print(json.dumps(summary, indent=2), flush=True)


def summary(args):
    config, _, _, _ = inputs(args)
    ae, ce = read(args.output / "a-eer.json"), read(args.output / "c-eer.json")
    if any(doc["input"] != digest_json(config) or not doc["baseline_reproduced"] for doc in (ae, ce)):
        raise ValueError("Missing/mismatched completed privacy metrics")
    rows = {v: {"a_eer_percent": ae["summary"][v]["eer_percent"], "c_eer_percent": ce["summary"][v]["eer_percent"],
                "a_trials": {k: ae["summary"][v][k] for k in ("targets", "nontargets")},
                "c_trials": {k: ce["summary"][v][k] for k in ("targets", "nontargets")}} for v in CONDITIONS}
    atomic_json(args.output / "summary.json", {"scope": config["scope"], "summary": rows,
                "baseline": str(args.base_metrics), "attacker_retrained": False})
    lines = ["# TTS training-data privacy: matched four-condition evaluation", "", "| Condition | A-EER (%) ↑ | C-EER (%) ↑ |",
             "| --- | ---: | ---: |"]
    for v, r in rows.items():
        print(f"{v:14s} A-EER {r['a_eer_percent']:.2f}%  C-EER {r['c_eer_percent']:.2f}%", flush=True)
        lines.append(f"| {v} | {r['a_eer_percent']:.2f} | {r['c_eer_percent']:.2f} |")
    lines += ["", "Same LibriTTS training cohort, original enrollment, exact baseline trials and existing BERT best; no TTS/BERT retraining.", ""]
    (args.output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    utility = read(args.full_eval / "summary.json")
    if utility["plan"] != digest_json(read(args.full_eval / "plan.json")):
        raise ValueError("Full utility report/plan mismatch")
    joined = {}
    table = ["# TTS Table III-style results: complete utility test list + matched training-data privacy", "",
             "| Condition / reference | WER (%) ↓ | SECS ↑ | UTMOS ↑ | A-EER (%) ↑ | C-EER (%) ↑ |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for v in (*CONDITIONS, "real_audio"):
        r = dict(utility["summary"][v], **rows[v]) if v in rows else dict(utility["summary"][v], a_eer_percent=None, c_eer_percent=None)
        joined[v] = r
        privacy = f"{r['a_eer_percent']:.2f} | {r['c_eer_percent']:.2f}" if v in rows else "— | —"
        table.append(f"| {v} | {r['wer_percent']:.2f} | {r['secs']:.4f} | {r['utmos']:.4f} | {privacy} |")
    table += ["", "Utility: full 1,127-pair held-out test list. Privacy: separate LibriTTS training-corpus trials; not the synthesized test clips.",
              "Training remains the selected LibriTTS-100 subset, 200k updates and one synthesis seed; not the paper full-554h/five-seed setting.", ""]
    (args.output / "table3-complete.md").write_text("\n".join(table), encoding="utf-8")
    atomic_json(args.output / "table3-complete.json", {"summary": joined, "utility_report": str(args.full_eval / "summary.json"),
                "privacy_report": str(args.output / "summary.json"), "privacy_attacker_retrained": False})
    print(f"Four-condition privacy report: {args.output / 'summary.json'}", flush=True)
    print(f"Joined TTS table: {args.output / 'table3-complete.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "aeer", "readback", "ceer", "summary"))
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ROOT", "/data/liaolinghan/audio_anonymization")))
    for name in ("base-metrics", "base-data", "full-eval", "plans", "output", "whisper-model"):
        parser.add_argument("--"+name, type=Path)
    args = parser.parse_args()
    args.root = args.root.resolve()
    defaults = {"base_metrics": "runs/tts100-probe-anonymized-200k.VlxVl1/table3-metrics", "base_data": "datasets/tts100-f5",
                "full_eval": "runs/tts100-full-eval-200k", "plans": "datasets/tts100-seca-work/tts-plans.jsonl",
                "output": "runs/tts100-privacy-four", "whisper_model": "cache/whisper/large-v3.pt"}
    for key, relative in defaults.items():
        setattr(args, key, (getattr(args, key) or args.root / relative).resolve())
    if args.output in (args.base_metrics, args.full_eval):
        parser.error("Write new privacy results into a separate output directory")
    globals()[args.action](args)


if __name__ == "__main__":
    main()
