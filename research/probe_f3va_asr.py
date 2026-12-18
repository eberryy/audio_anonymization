"""Probe decoded ASR checkpoints with real, zero and mismatched audio features."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from statistics import mean

from evaluate_f3va_wer import word_edits
from prepare_f3va_asr import digest_file, recipe_root


def donor_indices(count):
    if count < 2:
        raise ValueError("The shuffled control needs at least two utterances")
    return [(i - 1) % count for i in range(count)]


def configure_probe_decoding(params):
    # decode.main() normally adds these fields; training checkpoints do not.
    # This diagnostic intentionally uses the standard decoder without context biasing.
    params.has_contexts = False
    params.context_score = 0.0
    params.beam_size = 4
    params.max_sym_per_frame = 1


def summarize(references, hypotheses):
    if len(references) != len(hypotheses):
        raise ValueError("Reference/hypothesis counts differ")
    words = sum(len(r) for r in references)
    if not words:
        raise ValueError("Empty references")
    return {"wer_percent": 100 * sum(word_edits(r, h) for r, h in zip(references, hypotheses)) / words,
            "reference_words": words, "hypothesis_words": sum(len(h) for h in hypotheses)}


def manifest_path(data_dir, split, variant):
    folder = variant if split == "train-clean-100" else "evaluation"
    return data_dir / folder / f"librispeech_cuts_{split}.jsonl.gz"


def alignment_order(expected, actual):
    if len(set(expected)) != len(expected) or len(set(actual)) != len(actual) or set(expected) != set(actual):
        raise ValueError("Stored/recomputed utterance IDs do not match uniquely")
    positions = {uid: i for i, uid in enumerate(actual)}
    return [positions[uid] for uid in expected]


def prepare_probe_batch(data_dir, split, variant, limit, recompute):
    import torch
    from lhotse import CutSet, Fbank, FbankConfig, load_manifest_lazy
    from lhotse.dataset import K2SpeechRecognitionDataset
    from lhotse.dataset.input_strategies import OnTheFlyFeatures

    selected, speakers = [], set()
    for cut in load_manifest_lazy(manifest_path(data_dir, split, variant)):
        if not 5 <= cut.duration <= 15:
            continue
        if split == "train-clean-100":
            # Select native-speed examples from distinct speakers, not a single chapter.
            if getattr(cut.recording, "transforms", None):
                continue
            speaker = cut.supervisions[0].speaker or cut.id.split("-")[0]
            if speaker in speakers:
                continue
            speakers.add(speaker)
        selected.append(cut)
        if len(selected) == limit:
            break
    donor_indices(len(selected))
    cuts = CutSet.from_cuts(selected)
    batch = K2SpeechRecognitionDataset(return_cuts=True)[cuts]
    ids = [c.id for c in batch["supervisions"]["cut"]]
    features = batch["inputs"]
    if not bool(torch.isfinite(features).all()):
        raise ValueError("Nonfinite stored features")
    fresh, metrics = None, None
    if recompute:
        strategy = OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80)))
        raw = K2SpeechRecognitionDataset(input_strategy=strategy, return_cuts=True)[cuts]
        order = alignment_order(ids, [c.id for c in raw["supervisions"]["cut"]])
        fresh = (raw["inputs"][order], raw["supervisions"]["num_frames"][order])
        if not bool(torch.isfinite(fresh[0]).all()):
            raise ValueError("Nonfinite recomputed features")
        rows = []
        for i, uid in enumerate(ids):
            stored_n, raw_n = int(batch["supervisions"]["num_frames"][i]), int(fresh[1][i])
            n = min(stored_n, raw_n)
            if n <= 0:
                raise ValueError(f"Empty features: {uid}")
            diff = (features[i, :n] - fresh[0][i, :n]).abs()
            rows.append({"id": uid, "mae": float(diff.mean()), "max_abs_diff": float(diff.max()),
                         "stored_frames": stored_n, "recomputed_frames": raw_n})
        metrics = {"variant": variant, "split": split, "utterances": len(ids),
                   "mean_mae": mean(r["mae"] for r in rows),
                   "max_abs_diff": max(r["max_abs_diff"] for r in rows),
                   "length_mismatches": sum(r["stored_frames"] != r["recomputed_frames"] for r in rows),
                   "worst": max(rows, key=lambda r: r["mae"])}
    return batch, fresh, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icefall", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--exp-dir", type=Path, required=True, help="Parent of original/anonymized experiments")
    parser.add_argument("--split", choices=("train-clean-100", "test-clean", "test-other"), default="test-other")
    parser.add_argument("--recompute-features", action="store_true",
                        help="Compare stored Fbank with fresh extraction from the recorded audio; does not rewrite features")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    if args.limit < 2:
        parser.error("limit must be at least 2")
    recipe = recipe_root(args.icefall.resolve())
    sys.path[:0] = [str(recipe / "zipformer"), str(recipe), str(args.icefall.resolve())]
    import torch
    import sentencepiece as spm
    import train

    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    spec = importlib.util.spec_from_file_location("f3va_probe_decode", recipe / "zipformer/decode.py")
    decode = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = decode
    spec.loader.exec_module(decode)
    bpe = args.data_dir / "lang_bpe_500/bpe.model"
    sp = spm.SentencePieceProcessor(model_file=str(bpe))
    reports = []
    for variant in ("original", "anonymized"):
        experiment = args.exp_dir / variant
        selection = experiment / "evaluation.json"
        if not selection.exists():
            print(f"SKIP {variant}: no {selection}", flush=True)
            continue
        batch, fresh, feature_metrics = prepare_probe_batch(
            args.data_dir, args.split, variant, args.limit, args.recompute_features)
        ids = [c.id for c in batch["supervisions"]["cut"]]
        references = [s.split() for s in batch["supervisions"]["text"]]
        donors = donor_indices(len(ids))
        features, lengths = batch["inputs"], batch["supervisions"]["num_frames"]
        if feature_metrics:
            print("FEATURE " + json.dumps(feature_metrics), flush=True)
        epoch = int(json.loads(selection.read_text())["epoch"])
        path = experiment / f"epoch-{epoch}.pt"
        config = json.loads((experiment / "experiment.json").read_text())
        if config["bpe_sha256"] != digest_file(bpe):
            raise ValueError(f"Tokenizer fingerprint mismatch: {experiment}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        params = train.get_params()
        params.update(vars(train.get_parser().parse_args([])))
        reserved = {"model", "model_avg", "optimizer", "scheduler", "sampler", "grad_scaler"}
        params.update({k: v for k, v in checkpoint.items() if k not in reserved})
        if params.vocab_size != sp.get_piece_size() or params.blank_id != sp.piece_to_id("<blk>"):
            raise ValueError(f"Tokenizer IDs/vocabulary mismatch: {path}")
        configure_probe_decoding(params)
        model = train.get_model(params).cuda().eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        metadata = {"variant": variant, "checkpoint": str(path), "epoch": epoch,
                    "best_valid_loss": checkpoint.get("best_valid_loss"), "split": args.split,
                    "ids": ids, "bpe_sha256": digest_file(bpe), "precision": "fp32",
                    "audio_domain": variant if args.split == "train-clean-100" else "original"}
        del checkpoint
        print("MODEL " + json.dumps(metadata), flush=True)
        hypotheses = {}
        with torch.no_grad():
            modes = ["real", "zero", "shuffled", "real_greedy"]
            if fresh is not None:
                modes.insert(1, "recomputed")
            for mode in modes:
                x = torch.zeros_like(features) if mode == "zero" else features
                n = lengths
                if mode == "shuffled":
                    x, n = features[donors], lengths[donors]
                elif mode == "recomputed":
                    x, n = fresh
                modified = {**batch, "inputs": x.clone(),
                            "supervisions": {**batch["supervisions"], "num_frames": n.clone()}}
                params.decoding_method = "greedy_search" if mode == "real_greedy" else "modified_beam_search"
                output = decode.decode_one_batch(params, model, sp, modified)
                if len(output) != 1:
                    raise ValueError(f"Unexpected decoder settings: {list(output)}")
                hyp = next(iter(output.values()))
                hypotheses[mode] = hyp
                summary = {"variant": variant, "split": args.split, "mode": mode, **summarize(references, hyp)}
                if mode != "real":
                    summary["same_as_real"] = sum(a == b for a, b in zip(hyp, hypotheses["real"]))
                if mode == "shuffled":
                    summary["same_as_donor_real"] = sum(hyp[i] == hypotheses["real"][j] for i, j in enumerate(donors))
                print("SUMMARY " + json.dumps(summary), flush=True)
        examples = [{"id": uid, "ref": references[i],
                     **{mode: hyps[i] for mode, hyps in hypotheses.items()},
                     "donor_id": ids[donors[i]]} for i, uid in enumerate(ids)]
        for row in examples[:2]:
            print("EXAMPLE " + json.dumps({"variant": variant, **row}), flush=True)
        reports.append({**metadata, "feature_audit": feature_metrics, "utterances": examples})
        del model
        torch.cuda.empty_cache()
    if not reports:
        raise FileNotFoundError("No decoded experiments found; check --exp-dir")
    # Full report is printed for optional capture. No checkpoints/manifests are modified.
    print("REPORT " + json.dumps(reports), flush=True)


if __name__ == "__main__":
    main()
