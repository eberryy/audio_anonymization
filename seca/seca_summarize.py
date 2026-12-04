"""Summarize edits, samples without plans, and ASR readback for a SECA run."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def index(rows):
    result = {}
    for row in rows:
        if row["id"] in result:
            raise ValueError(f"Duplicate ID: {row['id']}")
        result[row["id"]] = row
    return result


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tokens(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower())


def contains(text, phrase):
    seen, target = tokens(text), tokens(phrase)
    return bool(target) and any(seen[i:i + len(target)] == target
                                for i in range(len(seen) - len(target) + 1))


def summarize(results, evaluation):
    rows = index(results)
    scored = index(evaluation["samples"])
    edited = {key for key, row in rows.items() if row["status"] == "edited"}
    if edited != scored.keys():
        raise ValueError("WER results do not cover exactly the successfully edited IDs")
    counts = Counter()
    edits = []
    for key in sorted(edited):
        for edit in rows[key]["edits"]:
            sample = scored[key]
            seen_before = contains(sample["original_asr"], edit["original"])
            seen_after = contains(sample["edited_asr"], edit["original"])
            target_matches = contains(sample["edited_asr"], edit["replacement"])
            counts["edits"] += 1
            counts["target_matches"] += target_matches
            counts["original_matches_before"] += seen_before
            counts["original_matches_after"] += seen_after
            counts["original_matches_after_given_seen_before"] += seen_before and seen_after
            edits.append(dict(id=key, original=edit["original"], replacement=edit["replacement"],
                              original_read_before=seen_before, original_read_after=seen_after,
                              target_read_after=target_matches))
    return dict(sample_count=len(rows), status_counts=dict(Counter(r["status"] for r in rows.values())),
                wer=evaluation["scores"], asr_readback=dict(counts), edits=edits,
                interpretation="Exact phrase matches in ASR hypotheses. Not human labels or proof of PII removal.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(read_jsonl(args.results), json.loads(args.evaluation.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "edits"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
