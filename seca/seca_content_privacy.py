"""Train a text speaker classifier and score held-out content verification trials."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from seca_summarize import read_jsonl


def build_trials(rows, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["speaker"]].append(row)
    groups = {key: sorted(items, key=lambda row: row["id"])
              for key, items in groups.items() if len(items) >= 3}
    enroll = {}
    candidates = {}
    for speaker, items in sorted(groups.items()):
        rng.shuffle(items)
        enrollment_count = min(2, len(items) - 2)
        enroll[speaker] = [row["id"] for row in items[:enrollment_count]]
        candidates[speaker] = items[enrollment_count:]
    trials = []
    for speaker in sorted(groups):
        opposite = [row for other, group in candidates.items() if other != speaker for row in group]
        pools = [[row for row in opposite if row["gender"] == gender] for gender in ("M", "F")]
        if not all(pools):
            continue
        same = rng.sample(candidates[speaker], 2)
        for candidate in same + [rng.choice(pool) for pool in pools]:
            trials.append((speaker, candidate["id"], candidate["speaker"] == speaker))
    return enroll, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("probes", type=Path, help="JSONL with id, speaker, gender, original, gt, asr")
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seen-speaker-study", action="store_true",
                        help="Allow known speaker IDs with disjoint training and probe utterances")
    parser.add_argument("--trial-seeds", type=int, default=1,
                        help="Repeat the trial sampling with consecutive seeds starting at 2026")
    parser.add_argument("--extra-condition", action="append", default=[],
                        help="Score an additional transcript field from the same probe rows")
    args = parser.parse_args()
    train = read_jsonl(args.training)
    probes = read_jsonl(args.probes)
    if len({r["id"] for r in probes}) != len(probes):
        raise ValueError("Duplicate probes")
    if {r["id"] for r in train}.intersection(r["id"] for r in probes):
        raise ValueError("Training and probe utterances overlap")
    labels = {speaker: index for index, speaker in enumerate(sorted({r["speaker"] for r in train}))}
    if not args.seen_speaker_study and set(labels).intersection(r["speaker"] for r in probes):
        raise ValueError("Training and evaluation speakers overlap")
    if args.trial_seeds < 1:
        parser.error("--trial-seeds must be positive")
    protocols = [build_trials(probes, 2026 + offset) for offset in range(args.trial_seeds)]
    if any(not trials for _, trials in protocols):
        raise ValueError("Too few eligible PII utterances for gender-balanced verification trials")
    torch.manual_seed(2026)
    rng = random.Random(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), local_files_only=True).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    for epoch in range(args.epochs):
        rng.shuffle(train)
        hits = 0
        for start in range(0, len(train), 16):
            batch = train[start:start + 16]
            data = tokenizer([r["text"] for r in batch], padding=True, truncation=True,
                             max_length=128, return_tensors="pt").to(device)
            target = torch.tensor([labels[r["speaker"]] for r in batch], device=device)
            optim.zero_grad()
            prediction = model(**data, labels=target)
            prediction.loss.backward()
            optim.step()
            hits += int((prediction.logits.argmax(1) == target).sum())
        print(f"epoch={epoch+1} train_accuracy={hits/len(train):.4f}", flush=True)
    model.eval()

    @torch.inference_mode()
    def embed(field):
        all_vectors = {}
        for start in range(0, len(probes), 32):
            rows = probes[start:start + 32]
            data = tokenizer([r[field] for r in rows], padding=True, truncation=True,
                             max_length=128, return_tensors="pt").to(device)
            vectors = F.normalize(model.base_model(**data).pooler_output, dim=-1).cpu()
            all_vectors.update({row["id"]: vector for row, vector in zip(rows, vectors)})
        return all_vectors

    fields = tuple(dict.fromkeys(("original", "gt", "asr", *args.extra_condition)))
    vectors = {field: embed(field) for field in fields}
    repeats = []
    for offset, (enrollment, trials) in enumerate(protocols):
        original = vectors["original"]
        enrolled = {speaker: F.normalize(torch.stack([original[key] for key in keys]).mean(0), dim=0)
                    for speaker, keys in enrollment.items()}
        scores = {}
        for field in fields:
            candidate = vectors[field]
            values = [float(enrolled[a] @ candidate[b]) for a, b, _ in trials]
            fpr, tpr, _ = roc_curve([label for _, _, label in trials], values)
            idx = np.argmin(np.abs(fpr + tpr - 1))
            scores[field] = dict(eer=float((fpr[idx] + 1 - tpr[idx]) / 2), similarities=values)
        repeats.append(dict(seed=2026 + offset, enrollment=enrollment, trials=trials, scores=scores))
    enrollment, trials = protocols[0]
    scores = repeats[0]["scores"]
    mean_eer = {field: float(np.mean([rep["scores"][field]["eer"] for rep in repeats]))
                for field in fields}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(method="BERT classifier with pooled embeddings and disjoint enrollment utterances",
                                          seen_speaker_study=args.seen_speaker_study,
                                          train_count=len(train), train_speakers=len(labels),
                                          evaluated_speakers=len({speaker for speaker, _, _ in trials}),
                                          enrollment=enrollment, trials=trials,
                                          scores=scores, mean_eer=mean_eer, repeats=repeats),
                                      indent=2) + "\n", encoding="utf-8")
    print(mean_eer, flush=True)


if __name__ == "__main__":
    main()
