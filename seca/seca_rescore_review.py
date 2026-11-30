"""Rescore existing Whisper hypotheses using reviewed fallback references."""

import argparse
import json
from pathlib import Path

from whisper.normalizers import EnglishTextNormalizer

from seca_check import distance
from seca_summarize import read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hypotheses", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    normalize = EnglishTextNormalizer()
    review = json.loads(args.review.read_text(encoding="utf-8"))
    variants = {}
    for row in read_jsonl(args.hypotheses):
        variants.setdefault(row["variant"], {})[row["id"]] = row
    asr = variants["asr"]
    unresolved = {key for key, row in asr.items()
                  if row["status"] == "edited" and row["reference"] is None}
    if unresolved != set(review):
        raise ValueError("The reviewed IDs must exactly match the unresolved ASR edits")
    for key in unresolved:
        row = asr[key]
        target = review[key]["target"]
        ref = normalize(target).split()
        hyp = normalize(row["hypothesis"]).split()
        asr[key] = dict(row, reference=target, words=len(ref), errors=distance(ref, hyp))
    matched = {key for key, row in asr.items() if row["status"] == "edited"
               and variants["gt"][key]["status"] == "edited"}

    def scores(ids, mode):
        rows = [row for key, row in variants[mode].items() if key in ids and "errors" in row]
        words = sum(row["words"] for row in rows)
        errors = sum(row["errors"] for row in rows)
        return dict(rows=len(rows), words=words, errors=errors, wer=errors / words if words else None)

    result = dict(reviewed_references=len(review),
                  all_inputs={mode: scores(set(asr), mode) for mode in variants},
                  matched_edited_inputs={mode: scores(matched, mode) for mode in variants})
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
