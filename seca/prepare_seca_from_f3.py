"""Point a SECA input manifest at already rendered F3-VA speech."""

import argparse
import json
from pathlib import Path


def prepare(source: Path, anonymized: Path, output: Path) -> int:
    records = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        utterance_id = record["id"]
        if utterance_id in records:
            raise ValueError(f"Duplicate input ID: {utterance_id}")
        if not record["text"].strip():
            raise ValueError(f"Empty transcript for {utterance_id}")
        records[utterance_id] = record

    rendered = sorted(anonymized.glob("*.wav"))
    if not rendered:
        raise ValueError(f"No rendered WAVs in {anonymized}")
    unknown = sorted({wav.stem for wav in rendered} - records.keys())
    if unknown:
        raise ValueError(f"Rendered IDs missing from source manifest: {', '.join(unknown[:8])}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for wav in rendered:
            original = records[wav.stem]
            record = {**original, "source_audio": original["audio"], "audio": wav.name}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("anonymized_wav_dir", type=Path)
    parser.add_argument("output_manifest", type=Path)
    args = parser.parse_args()
    print(f"Wrote {prepare(args.source_manifest, args.anonymized_wav_dir, args.output_manifest)} paired records")
