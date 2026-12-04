"""Build a stable JSONL manifest from an extracted LibriSpeech split."""

import argparse
import json
from pathlib import Path


def prepare(split: Path, output: Path) -> int:
    transcripts = sorted(split.rglob("*.trans.txt"))
    if not transcripts:
        raise ValueError(f"No LibriSpeech transcripts in {split}")

    records = {}
    for transcript in transcripts:
        for line in transcript.read_text(encoding="utf-8").splitlines():
            utterance_id, text = line.split(maxsplit=1)
            speaker, chapter, _ = utterance_id.split("-")
            audio = transcript.with_name(f"{utterance_id}.flac")
            if not audio.is_file():
                raise FileNotFoundError(audio)
            if utterance_id in records:
                raise ValueError(f"Duplicate utterance: {utterance_id}")
            records[utterance_id] = {
                "id": utterance_id,
                "speaker": speaker,
                "chapter": chapter,
                "audio": audio.relative_to(split).as_posix(),
                "text": text,
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for utterance_id in sorted(records):
            stream.write(json.dumps(records[utterance_id], ensure_ascii=False) + "\n")
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Wrote {prepare(args.split, args.output)} records to {args.output}")
