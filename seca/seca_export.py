"""Export successfully processed and pass-through SECA audio for downstream ASR."""

import argparse
import json
import shutil
from pathlib import Path

from seca_compare import corpus_target
from seca_summarize import index, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("audio_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--review-references", type=Path)
    args = parser.parse_args()
    rows = index(read_jsonl(args.results))
    review = (json.loads(args.review_references.read_text(encoding="utf-8"))
              if args.review_references else {})
    if not review.keys() <= rows.keys():
        raise ValueError("Reference review includes IDs outside the result manifest")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "audio").mkdir()
    exported = []
    excluded = []
    for key, row in rows.items():
        if Path(key).name != key or key in {".", ".."}:
            raise ValueError(f"Invalid utterance ID {key!r}")
        status = row["status"]
        if status not in {"edited", "no_entity", "no_supported_replacement"}:
            excluded.append(dict(id=key, reason=status))
            continue
        target = review[key]["target"] if key in review else corpus_target(row)
        if not target:
            excluded.append(dict(id=key, reason="requires_reference_review"))
            continue
        source = (args.results.parent / row["output_audio"] if status == "edited"
                  else args.audio_root / row["audio"])
        if not source.is_file():
            raise FileNotFoundError(source)
        relative = Path("audio") / (key + source.suffix.lower())
        shutil.copyfile(source, args.output / relative)
        exported.append(dict(id=key, speaker=row.get("speaker"), audio=relative.as_posix(),
                             text=target, status=status, source_audio=row["audio"]))
    (args.output / "manifest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in exported), encoding="utf-8")
    summary = dict(input=len(rows), exported=len(exported), excluded=excluded,
                   incomplete=bool(excluded), audio_root=".")
    (args.output / "export.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    if excluded:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
