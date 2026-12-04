"""Build deterministic SECA text edits from WikiAnn and Flair."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
LABELS = {"PER", "LOC", "ORG"}


def normalize(text):
    return " ".join(WORD.findall(text)).casefold()


def entity_pool(rows):
    pool = defaultdict(set)
    for row in rows:
        for span in row["spans"]:
            label, sep, text = span.partition(":")
            text = text.strip()
            length = len(WORD.findall(text))
            if sep and label in LABELS and length:
                pool[label, length].add(text)
    return {key: sorted(values) for key, values in pool.items()}


def choose_edits(text, entities, pool, seed, utterance_id):
    edits = []
    used = {normalize(text[start:end]) for start, end, _ in entities}
    for start, end, label in sorted(entities):
        original = text[start:end]
        size = len(WORD.findall(original))
        options = [
            candidate for candidate in pool.get((label, size), ())
            if normalize(candidate) not in used
        ]
        if not options:
            continue
        digest = hashlib.sha256(f"{seed}:{utterance_id}:{start}".encode()).digest()
        replacement = options[int.from_bytes(digest[:8], "big") % len(options)]
        used.add(normalize(replacement))
        edits.append({"start": start, "end": end, "label": label,
                      "original": original, "replacement": replacement})
    return edits


def apply_edits(text, edits):
    for edit in reversed(edits):
        text = text[:edit["start"]] + edit["replacement"] + text[edit["end"]:]
    return text


def main():
    from datasets import load_dataset
    from flair.data import Sentence
    from flair.models import SequenceTagger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="Maximum records; 0 processes the full input")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--wikiann-parquet", type=Path)
    parser.add_argument("--ner-model", default="flair/ner-english-large")
    parser.add_argument("--asr-audio-root", type=Path, help="Recognize audio before NER")
    parser.add_argument("--include-unedited", action="store_true",
                        help="Write a disposition for each of the first --limit input records")
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size < 1:
        parser.error("limit must be nonnegative and batch size positive")

    if args.wikiann_parquet:
        rows = load_dataset("parquet", data_files=str(args.wikiann_parquet), split="train")
    else:
        rows = load_dataset("unimelb-nlp/wikiann", "en", split="train")
    pool = entity_pool(rows)
    tagger = SequenceTagger.load(args.ner_model)
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Input IDs must be unique")
    if any(not isinstance(key, str) or key in {"", ".", ".."} or "/" in key or "\\" in key for key in ids):
        raise ValueError("Input IDs must be safe single file names")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    records.sort(key=lambda record: hashlib.sha256(
        f"{args.seed}:{record['id']}".encode()).digest())
    if args.include_unedited:
        records = records[:args.limit or None]

    recognizer = None
    if args.asr_audio_root:
        from seca_check import Recognizer
        recognizer = Recognizer()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        for offset in range(0, len(records), args.batch_size):
            batch = records[offset:offset + args.batch_size]
            if recognizer is not None:
                batch = [{**record, "reference_text": record["text"],
                          "text": recognizer.predict(args.asr_audio_root / record["audio"])}
                         for record in batch]
                for record in batch:
                    if args.include_unedited and not record["text"].strip():
                        output.write(json.dumps({
                            **record, "transcript_source": "asr", "plan_status": "empty_asr",
                            "edited_text": None, "edits": [],
                        }, ensure_ascii=False) + "\n")
                batch = [record for record in batch if record["text"].strip()]
                if not batch:
                    continue
            # LibriSpeech transcriptions are uppercase. Sentence case is a
            # documented heuristic for the English cased NER model.
            sentences = [Sentence(record["text"].capitalize()) for record in batch]
            tagger.predict(sentences, mini_batch_size=args.batch_size)
            for record, sentence in zip(batch, sentences):
                entities = [(span.start_position, span.end_position, span.tag)
                            for span in sentence.get_spans("ner")]
                edits = choose_edits(record["text"], entities, pool, args.seed, record["id"])
                replaced_spans = {(edit["start"], edit["end"], edit["label"]) for edit in edits}
                detected = [
                    dict(start=start, end=end, label=label, original=record["text"][start:end])
                    for start, end, label in entities
                ]
                unresolved = [
                    dict(entity, reason="unsupported_type" if entity["label"] not in LABELS else "no_candidate")
                    for entity in detected
                    if (entity["start"], entity["end"], entity["label"]) not in replaced_spans
                ]
                if edits or args.include_unedited:
                    status = ("planned" if edits else "no_supported_replacement" if entities else "no_entity")
                    output.write(json.dumps({
                        **record, "transcript_source": "asr" if recognizer else "ground_truth",
                        "plan_status": status,
                        "detected_entities": detected, "unreplaced_entities": unresolved,
                        "edited_text": apply_edits(record["text"], edits), "edits": edits,
                    }, ensure_ascii=False) + "\n")
                if edits:
                    count += 1
                    if not args.include_unedited and args.limit and count == args.limit:
                        print(f"Wrote {count} edit plans")
                        return
    print(f"Wrote {count} edit plans from {len(records)} utterances")
    if not count and not args.include_unedited:
        raise SystemExit("No replaceable entities detected")


if __name__ == "__main__":
    main()
