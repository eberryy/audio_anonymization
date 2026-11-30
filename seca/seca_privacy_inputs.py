"""Join paired SECA hypotheses with LibriSpeech speaker metadata."""

import argparse
import json
from pathlib import Path

from seca_summarize import index, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("speaker_metadata", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    genders = {}
    for line in args.speaker_metadata.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith(";") or "|" not in line:
            continue
        speaker, gender, *_ = (field.strip() for field in line.split("|"))
        genders[speaker] = gender
    by_id = index(read_jsonl(args.manifest))
    indexed = {}
    for row in read_jsonl(args.evaluation):
        key = row["id"], row["variant"]
        if key in indexed:
            raise ValueError(f"Duplicate score {key}")
        indexed[key] = row
    count = 0
    with args.output.open("x", encoding="utf-8") as stream:
        for key, source in by_id.items():
            gt = indexed.get((key, "gt"))
            if gt is None or gt["status"] != "edited":
                continue
            paired = {variant: indexed.get((key, variant), {}).get("hypothesis")
                      for variant in ("original", "gt", "asr")}
            if not all(paired.values()):
                continue
            speaker = str(source["speaker"])
            stream.write(json.dumps(dict(id=key, speaker=speaker, gender=genders[speaker], **paired)) + "\n")
            count += 1
    print(f"Matched {count} probes with an edit in the human-transcript condition", flush=True)


if __name__ == "__main__":
    main()
