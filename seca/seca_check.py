"""Compare source and edited speech with a frozen CTC recognizer."""

import argparse
import json
import re
from itertools import groupby
from pathlib import Path

import torch
import torchaudio


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower())


def distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for row, target in enumerate(reference, 1):
        current = [row]
        for i, actual in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[i] + 1,
                               previous[i - 1] + (target != actual)))
        previous = current
    return previous[-1]


class Recognizer:
    def __init__(self):
        self.bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.bundle.get_model().eval().to(self.device)
        self.labels = self.bundle.get_labels()

    @torch.inference_mode()
    def predict(self, path):
        waveform, rate = torchaudio.load(path)
        waveform = torchaudio.functional.resample(waveform.mean(0, keepdim=True),
                                                    rate, self.bundle.sample_rate)
        output, _ = self.model(waveform.to(self.device))
        return "".join(self.labels[token] for token, _ in groupby(output[0].argmax(-1).tolist())
                       if token != 0).replace("|", " ").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("audio_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-no-edits", action="store_true")
    args = parser.parse_args()
    candidates = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines()]
    edited_rows = [item for item in candidates if item["status"] == "edited"]
    if not edited_rows and not args.allow_no_edits:
        raise ValueError("No edited audio in results")
    recognizer = Recognizer() if edited_rows else None
    records = []
    for item in edited_rows:
        original = recognizer.predict(args.audio_root / item["audio"])
        edited = recognizer.predict(args.results.parent / item["output_audio"])
        records.append(dict(id=item["id"], original_reference=item.get("reference_text", item["text"]),
                            edited_reference=item["edited_text"], original_asr=original,
                            edited_asr=edited))
    totals = {}
    for key in ("original", "edited"):
        references = [words(row[f"{key}_reference"]) for row in records]
        hypotheses = [words(row[f"{key}_asr"]) for row in records]
        word_count = sum(map(len, references))
        totals[f"{key}_wer"] = (
            sum(distance(ref, hyp) for ref, hyp in zip(references, hypotheses)) / word_count
            if word_count else None
        )
    args.output.write_text(json.dumps({"scores": totals, "samples": records}, indent=2) + "\n", encoding="utf-8")
    print(totals)


if __name__ == "__main__":
    main()
