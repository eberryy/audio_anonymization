"""Score original and SECA audio using references anchored to corpus transcripts."""

import argparse
import hashlib
import json
from difflib import SequenceMatcher
from pathlib import Path

import torch
import torchaudio

from seca_check import Recognizer, distance, words
from seca_plan import WORD, apply_edits
from seca_summarize import contains, index, read_jsonl


def corpus_target(row):
    source = row.get("reference_text", row["text"])
    if row["status"] != "edited":
        return source
    if source == row["text"]:
        return apply_edits(source, row["edits"])
    recognized = list(WORD.finditer(row["text"]))
    reference = list(WORD.finditer(source))
    matcher = SequenceMatcher(a=[m.group().casefold() for m in recognized],
                              b=[m.group().casefold() for m in reference], autojunk=False)
    mapping = {i + k: j + k for i, j, n in matcher.get_matching_blocks() for k in range(n)}
    adjusted = []
    for edit in row["edits"]:
        selected = [i for i, m in enumerate(recognized)
                    if m.start() < edit["end"] and edit["start"] < m.end()]
        indices = [mapping.get(i) for i in selected]
        if (not indices or None in indices
                or indices != list(range(indices[0], indices[0] + len(indices)))):
            return None
        adjusted.append({**edit, "start": reference[indices[0]].start(),
                         "end": reference[indices[-1]].end()})
    return apply_edits(source, adjusted)


def audio_path(status, row, directory, audio_root):
    if status == "edited":
        return directory / row["output_audio"]
    if status in {"original", "no_entity", "no_supported_replacement"}:
        return audio_root / row["audio"]
    return None


def audio_at_16k(path):
    waveform, rate = torchaudio.load(path)
    return torchaudio.functional.resample(waveform.mean(0), rate, 16000)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio_root", type=Path)
    p.add_argument("gt_results", type=Path)
    p.add_argument("asr_results", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--whisper", type=Path)
    p.add_argument("--utmos-repo", type=Path)
    p.add_argument("--wav2vec", action="store_true", help="Run the smaller ASR diagnostic")
    p.add_argument("--limit", type=int)
    p.add_argument("--resume-from", type=Path,
                   help="Copy completed utterances from a compatible partial JSONL before continuing")
    p.add_argument("--reuse-original-scores", type=Path,
                   help="Reuse original-audio predictions from an identical corpus and evaluator setup")
    args = p.parse_args()
    if args.whisper and args.wav2vec:
        p.error("Choose one ASR backend")
    if not args.whisper and not args.utmos_repo and not args.wav2vec:
        p.error("Supply a Whisper checkpoint or a local SpeechMOS checkout")
    gt, asr = index(read_jsonl(args.gt_results)), index(read_jsonl(args.asr_results))
    if gt.keys() != asr.keys():
        raise ValueError("GT and ASR cohorts differ")
    keys = list(gt)[:args.limit]
    original_cache = {}
    if args.reuse_original_scores:
        original_cache = index([row for row in read_jsonl(args.reuse_original_scores)
                                if row["variant"] == "original"])
        for key in keys:
            if key not in original_cache or original_cache[key]["reference"] != gt[key]["text"]:
                raise ValueError(f"Original score scope differs for {key}")
    existing = {}
    if args.resume_from:
        if args.resume_from.resolve() == args.output.resolve():
            p.error("Resume into a separate file")
        for row in read_jsonl(args.resume_from):
            existing.setdefault(row["id"], {})[row["variant"]] = row
        if not existing.keys() <= gt.keys():
            raise ValueError("Partial results contain IDs outside the requested cohort")
    modes = {"original", "gt", "asr"}
    complete = {key for key, rows in existing.items() if rows.keys() == modes}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.whisper:
        import whisper
        from whisper.normalizers import EnglishTextNormalizer

        model = whisper.load_model(str(args.whisper), device=device)
        normalize = EnglishTextNormalizer()

        def wer_words(text):
            return normalize(text).split()
    else:
        model = None
        wer_words = words
    recognizer = Recognizer() if args.wav2vec else None
    mos = None
    if args.utmos_repo:
        mos = torch.hub.load(str(args.utmos_repo), "utmos22_strong", source="local", pretrained=False)
        weights = Path(torch.hub.get_dir()) / "checkpoints/utmos22_strong_step7459_v1.pt"
        mos.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        mos = mos.to(device).eval()
    def bundle(key):
        return [("original", gt[key], args.gt_results.parent),
                ("gt", gt[key], args.gt_results.parent),
                ("asr", asr[key], args.asr_results.parent)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for key in keys:
            if key in complete:
                for variant in ("original", "gt", "asr"):
                    stream.write(json.dumps(existing[key][variant], ensure_ascii=False) + "\n")
        for key in keys:
            if key in complete:
                continue
            cached = {}
            if key in original_cache:
                old = original_cache[key]
                prediction = {}
                if model is not None or recognizer is not None:
                    prediction["text"] = old["hypothesis"]
                if mos is not None:
                    prediction["utmos"] = old["utmos"]
                cached[args.audio_root / gt[key]["audio"]] = prediction
            for variant, row, directory in bundle(key):
                status = "original" if variant == "original" else row["status"]
                target = row["text"] if variant == "original" else corpus_target(row)
                out = dict(id=key, variant=variant, status=status, reference=target)
                path = audio_path(status, row, directory, args.audio_root)
                if path is not None:
                    if path not in cached:
                        prediction = {}
                        if model is not None or mos is not None:
                            wave = audio_at_16k(path)
                        if model is not None:
                            rng = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
                            torch.manual_seed(rng)
                            prediction["text"] = model.transcribe(
                                wave.numpy(), language="en", temperature=0.0, beam_size=5,
                                condition_on_previous_text=False, fp16=device == "cuda")["text"].strip()
                        elif recognizer is not None:
                            prediction["text"] = recognizer.predict(path)
                        if mos is not None:
                            with torch.inference_mode():
                                prediction["utmos"] = float(mos(wave[None].to(device), 16000).item())
                        cached[path] = prediction
                    prediction = cached[path]
                    if "text" in prediction:
                        text = prediction["text"]
                        out.update(hypothesis=text)
                        if target is not None:
                            ref_tokens = wer_words(target)
                            out.update(errors=distance(ref_tokens, wer_words(text)), words=len(ref_tokens))
                        if status == "edited":
                            out["readback"] = [dict(original=e["original"], replacement=e["replacement"],
                                                   original_found=contains(text, e["original"]),
                                                   replacement_found=contains(text, e["replacement"]))
                                               for e in row["edits"]]
                    if "utmos" in prediction:
                        out["utmos"] = prediction["utmos"]
                stream.write(json.dumps(out, ensure_ascii=False) + "\n")
                stream.flush()
            print(key, flush=True)
    totals = {}
    paired = {}
    for row in read_jsonl(args.output):
        variant = row["variant"]
        paired.setdefault(row["id"], {})[variant] = row
        entry = totals.setdefault(variant, dict(rows=0, scored_rows=0, unaligned_edits=0,
                                                words=0, errors=0, mos_sum=0, mos_count=0))
        entry["rows"] += 1
        entry["scored_rows"] += "errors" in row
        entry["unaligned_edits"] += row["status"] == "edited" and row["reference"] is None
        entry["words"] += row.get("words", 0)
        entry["errors"] += row.get("errors", 0)
        if "utmos" in row:
            entry["mos_sum"] += row["utmos"]
            entry["mos_count"] += 1
    for entry in totals.values():
        entry["wer"] = entry["errors"] / entry["words"] if entry["words"] else None
        entry["utmos"] = entry["mos_sum"] / entry["mos_count"] if entry["mos_count"] else None
    edited_pairs = {variant: [] for variant in ("original", "gt", "asr")}
    for rows in paired.values():
        if all(rows[mode]["status"] == "edited" and rows[mode]["reference"] is not None
               for mode in ("gt", "asr")):
            for variant, row in rows.items():
                edited_pairs[variant].append(row)
    matched = {}
    for variant, rows in edited_pairs.items():
        tokens = sum(row.get("words", 0) for row in rows)
        mos_values = [row["utmos"] for row in rows if "utmos" in row]
        matched[variant] = dict(rows=len(rows),
                                wer=sum(row.get("errors", 0) for row in rows) / tokens if tokens else None,
                                utmos=sum(mos_values) / len(mos_values) if mos_values else None)
    backend = "whisper-large-v3" if args.whisper else "wav2vec2-base-960h" if args.wav2vec else None
    summary = dict(asr=backend, all_inputs=totals, matched_edited_inputs=matched)
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                        encoding="utf-8")


if __name__ == "__main__":
    main()
