"""Audit saved Adam state and one text-conditioned backward pass; no optimizer step."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from prepare_f3va_asr import atomic_json, digest_file, digest_json
from prepare_f3va_tts import F5_REVISION, exclusive


def optimizer_mapping(names, saved):
    # Pinned Trainer constructs one AdamW group from model.parameters(), in this order.
    groups = saved["param_groups"]
    if len(groups) != 1:
        raise ValueError("Cannot infer parameter names for a nonstandard optimizer grouping")
    ids = groups[0]["params"]
    if len(ids) != len(names) or len(set(ids)) != len(ids) or len(set(names)) != len(names):
        raise ValueError("Saved optimizer parameter order/count does not match the pinned model")
    return dict(zip(names, ids))


def choose_rows(rows):
    selected, speakers = [], set()
    for row in sorted(rows, key=lambda r: r["id"]):
        if 4 <= row["duration"] <= 8 and row["speaker"] not in speakers:
            selected.append(row)
            speakers.add(row["speaker"])
        if len(selected) == 2:
            return selected
    raise ValueError("Need two training utterances from distinct speakers, 4�C8 seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ROOT", "/data/liaolinghan/audio_anonymization")))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--f5", type=Path)
    parser.add_argument("--expected-update", type=int, default=10000)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.checkpoint = (args.checkpoint or args.root / "runs/tts100-f5-small/original/model_last.pt").resolve()
    args.data_dir = (args.data_dir or args.root / "datasets/tts100-f5").resolve()
    args.f5 = (args.f5 or args.root / "tools/F5-TTS").resolve()
    from train_f3va_tts import recipe_check
    recipe_check(args.f5)
    import sys
    sys.path.insert(0, str(args.f5 / "src"))
    import torch
    import torch.utils.checkpoint
    from accelerate.utils import set_seed
    from f5_tts.model import CFM, DiT
    from f5_tts.model.dataset import CustomDataset, collate_fn
    from f5_tts.model.utils import get_tokenizer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA device (TTS: physical GPU1)")
    torch.set_num_threads(1)
    set_seed(2026)
    config = json.loads((args.checkpoint.parent / "config.json").read_text())
    complete = json.loads((args.data_dir / "complete.json").read_text())
    if (config["variant"] != "original" or config["f5_revision"] != F5_REVISION
            or config["data"] != digest_json(complete)
            or digest_file(args.data_dir / "vocab.txt") != complete["vocab"]
            or digest_file(args.data_dir / "selection.json") != complete["files"]["selection.json"]
            or digest_file(args.f5 / "src/f5_tts/configs/F5TTS_v1_Small.yaml") != config["official_config"]):
        raise ValueError("Checkpoint and original training data/vocabulary/architecture differ")
    with exclusive(args.checkpoint.parent / ".train.lock"):
        checkpoint_hash = digest_file(args.checkpoint)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if int(checkpoint["update"]) != args.expected_update:
        raise ValueError(f"Expected update {args.expected_update}, got {checkpoint['update']}")
    vocab, size = get_tokenizer(str(args.data_dir / "vocab.txt"), "custom")
    if size != config["vocab_size"] or vocab.get(" ") != 0:
        raise ValueError("Wrong character vocabulary")
    model = CFM(transformer=DiT(**config["arch"], text_num_embeds=size,
                               mel_dim=config["mel"]["n_mel_channels"]),
                mel_spec_kwargs=config["mel"], vocab_char_map=vocab,
                audio_drop_prob=0.0, cond_drop_prob=0.0)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    saved_optimizer = checkpoint["optimizer_state_dict"]
    del checkpoint
    named = list(model.named_parameters())
    mapping = optimizer_mapping([name for name, _ in named], saved_optimizer)

    def norm64(value):
        if value is None:
            return None
        return float(value.detach().double().square().sum().sqrt().item())

    prefixes = ("transformer.text_embed.", "transformer.input_embed.", "transformer.proj_out.")
    before = {}
    for name, parameter in named:
        if not name.startswith(prefixes):
            continue
        state = saved_optimizer["state"].get(mapping[name], {})
        before[name] = {"optimizer_id": mapping[name], "requires_grad": parameter.requires_grad,
                        "adam_state_present": bool(state), "adam_step": float(state.get("step", 0)),
                        "exp_avg_norm64": norm64(state.get("exp_avg")),
                        "exp_avg_sq_norm64": norm64(state.get("exp_avg_sq")),
                        "parameter_norm64": norm64(parameter)}
    saved_lr = saved_optimizer["param_groups"][0]["lr"]
    del saved_optimizer
    rows = choose_rows(json.loads((args.data_dir / "selection.json").read_text()))
    for row in rows:
        if any(c not in vocab for c in row["text"]):
            raise ValueError(f"Training text has unknown characters: {row['id']}")
    dataset = CustomDataset([dict(r, audio_path=r["audio"]["path"]) for r in rows], **config["mel"])
    batch = collate_fn([dataset[i] for i in range(len(dataset))])
    model = model.to("cuda").train()
    model.zero_grad(set_to_none=True)
    # Use the saved training precision and activation checkpointing. Disable only
    # conditioning dropout, so this particular audit definitely tests text gradients.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["precision"] == "bf16"):
        loss, _, _ = model(batch["mel"].permute(0, 2, 1).to("cuda"), text=batch["text"],
                           lens=batch["mel_lengths"].to("cuda"))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite audit loss")
    loss.backward()
    named = list(model.named_parameters())
    for name, parameter in named:
        if name in before:
            grad = parameter.grad
            before[name].update(gradient_present=grad is not None, gradient_norm64=norm64(grad),
                                gradient_finite=bool(torch.isfinite(grad).all()) if grad is not None else None)
    summary = {}
    for prefix in prefixes:
        records = [r for name, r in before.items() if name.startswith(prefix)]
        summary[prefix] = {"parameters": len(records),
            "gradients_present": sum(r["gradient_present"] for r in records),
            "nonzero_gradients": sum((r["gradient_norm64"] or 0) > 0 for r in records),
            "nonfinite_gradients": sum(r["gradient_finite"] is False for r in records),
            "gradient_norm64": sum((r["gradient_norm64"] or 0) ** 2 for r in records) ** 0.5,
            "adam_states_present": sum(r["adam_state_present"] for r in records),
            "adam_step_min": min(r["adam_step"] for r in records),
            "adam_step_max": max(r["adam_step"] for r in records),
            "nonzero_saved_first_moments": sum((r["exp_avg_norm64"] or 0) > 0 for r in records)}
        print("GRAD_AUDIT " + json.dumps({"module": prefix, **summary[prefix]}), flush=True)
    token_weight = "transformer.text_embed.text_embed.weight"
    if token_weight not in before:
        raise ValueError("Pinned model character embedding parameter was not found")
    print("TOKEN_EMBEDDING " + json.dumps(before[token_weight]), flush=True)
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_hash,
              "update": args.expected_update, "saved_learning_rate": saved_lr,
              "precision": config["precision"], "activation_checkpointing": config["arch"]["checkpoint_activations"],
              "loss": float(loss.detach()), "utterances": [{"id": r["id"], "text": r["text"]} for r in rows],
              "summary": summary, "parameters": before,
              "procedure": "one conditional forward/backward, no gradient clipping, no optimizer step, no checkpoint write",
              "interpretation": "Nonzero gradients/state establish a live text branch, not learned text/audio alignment"}
    directory = Path(tempfile.mkdtemp(prefix="tts100-grad-audit.", dir=args.root / "runs"))
    atomic_json(directory / "audit.json", report)
    print(f"Saved LR: {saved_lr}; audit loss: {float(loss.detach()):.6f}", flush=True)
    print(f"Report: {directory / 'audit.json'}", flush=True)


if __name__ == "__main__":
    main()

