"""Wire paired data to the pinned, unmodified official F5-TTS CFM and Trainer."""

import argparse
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

from prepare_f3va_asr import atomic_json, config_guard, digest_file, digest_json, file_identity
from prepare_f3va_tts import F5_REVISION, exclusive


class PlannedStop(Exception):
    pass


# Exact LF/CRLF source hashes of the published trainer that fails before update 1.
PRE_CLIP_FIX_CODES = {
    "57137f1940f0210d063b26555cbf1a5a82991690f43b4438fcec58da6a7a74be",
    "5abc296c142f8b6f5c51d40183590a205bbd41089e5ba636285bc0fa3639e2f0",
}


def checked_gradient_clip(clip, parameters, max_norm, **kwargs):
    # Accelerate 1.2.1 accepts norm_type, but not Torch's error_if_nonfinite.
    # Keep its own unscale/clipping path and reject its returned norm before step().
    norm = clip(parameters, max_norm, **kwargs)
    if norm is None or not math.isfinite(float(norm)):
        raise FloatingPointError("Nonfinite/missing gradient norm before optimizer update")
    return norm


def training_config_guard(path, config):
    """Migrate only this known zero-update failure; never relax resume matching."""
    if not path.exists() or json.loads(path.read_text()) == config:
        config_guard(path, config)
        return
    with exclusive(path.parent / ".train.lock"):
        before = path.read_bytes()
        previous = json.loads(before)
        if previous == config:
            return
        if previous.get("code") not in PRE_CLIP_FIX_CODES or {
                k: v for k, v in previous.items() if k != "code"} != {
                k: v for k, v in config.items() if k != "code"}:
            raise ValueError("Training configuration changed; choose a new experiment directory")
        backup = path.with_name("config.before-accelerate-clip-fix.json")
        history = path.with_name("config-migration.json")
        allowed = {path.name, ".train.lock", backup.name, history.name}
        unexpected = [p.name for p in path.parent.iterdir() if p.name not in allowed]
        if unexpected:
            raise ValueError(f"Cannot migrate an experiment with training artifacts: {unexpected}")
        if backup.exists():
            if backup.read_bytes() != before:
                raise ValueError("Existing zero-step configuration backup differs")
        else:
            with backup.open("xb") as stream:
                stream.write(before)
        record = {"reason": "Accelerate clip_grad_norm_ keyword compatibility fix before first update",
                  "update": 0, "old_code": previous["code"], "new_code": config["code"],
                  "backup": backup.name, "status": "prepared"}
        atomic_json(history, record)
        atomic_json(path, config)
        atomic_json(history, dict(record, status="applied"))
        print("Updated known zero-step trainer configuration; original config backed up", flush=True)


def recipe_check(root):
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != F5_REVISION:
        raise ValueError(f"Expected F5-TTS {F5_REVISION}, got {revision}")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Tracked F5-TTS files were modified")


def data_check(root):
    complete = json.loads((root / "complete.json").read_text())
    config = json.loads((root / "config.json").read_text())
    if complete["config"] != digest_json(config) or config["f5_revision"] != F5_REVISION:
        raise ValueError("Incomplete data or different recipe revision")
    if complete["vocab"] != digest_file(root / "vocab.txt"):
        raise ValueError("Vocabulary changed")
    for name, digest in complete["files"].items():
        if digest_file(root / name) != digest:
            raise ValueError(f"Prepared data changed: {name}")
    # Duration/order/token sequence must be identical for both groups.
    original = json.loads((root / "original/duration.json").read_text())
    anonymous = json.loads((root / "anonymized/duration.json").read_text())
    if original != anonymous or len(original["duration"]) != complete["count"]:
        raise ValueError("Unpaired duration lists")
    selection = json.loads((root / "selection.json").read_text())
    if digest_json(selection) != config["selection"] or len(selection) != complete["count"]:
        raise ValueError("Selection changed")
    identities = [[r["id"], file_identity(Path(r["audio"]["path"])),
                   file_identity(Path(complete["export_dir"]) / "wav" / f"{r['id']}.wav")] for r in selection]
    if digest_json(identities) != complete["audio_identities"]:
        raise ValueError("Training waveform files changed after preparation")
    return complete


def planned_updates(batch_count, accumulation, epochs, warmup):
    if min(batch_count, accumulation, epochs, warmup) <= 0:
        raise ValueError("Empty data or nonpositive schedule configuration")
    total = math.ceil(batch_count / accumulation) * epochs
    if total <= warmup:
        raise ValueError(f"Warmup {warmup} must be smaller than total updates {total}")
    return total


def validate_resume(checkpoint):
    required = {"model_state_dict", "optimizer_state_dict", "ema_model_state_dict", "scheduler_state_dict", "update", "reproduction_rng"}
    if not required <= checkpoint.keys() or checkpoint["update"] < 0:
        raise ValueError("Expected this experiment's full training checkpoint, not pretrained/model-only weights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("original", "anonymized"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--f5", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=686)
    parser.add_argument("--learning-rate", type=float, default=7.5e-5)
    parser.add_argument("--warmup-updates", type=int, default=2000)
    parser.add_argument("--batch-frames", type=int, default=6000)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--precision", choices=("no", "bf16"), default="bf16")
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--last-every", type=int, default=500)
    parser.add_argument("--stop-after-updates", type=int, default=0,
                        help="Absolute update budget for this invocation; 0 runs to target epochs; LR target never changes")
    args = parser.parse_args()
    for name in ("f5", "data_dir", "exp_dir"):
        setattr(args, name, getattr(args, name).resolve())
    recipe_check(args.f5)
    data = data_check(args.data_dir)
    if args.num_workers < 1 or min(args.save_every, args.last_every, args.max_samples) < 1:
        raise ValueError("Workers and checkpoint intervals must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if args.stop_after_updates < 0 or (args.stop_after_updates and args.stop_after_updates % args.last_every):
        raise ValueError("Stop budget must be a multiple of --last-every")
    import sys
    sys.path.insert(0, str(args.f5 / "src"))
    import importlib.metadata
    import numpy as np
    import torch
    import torch.utils.checkpoint
    import yaml
    from accelerate.utils import set_seed
    from torch.utils.data import SequentialSampler
    from f5_tts.model import CFM, DiT, Trainer
    from f5_tts.model.dataset import DynamicBatchSampler, load_dataset
    from f5_tts.model.utils import get_tokenizer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA device, e.g. CUDA_VISIBLE_DEVICES=2")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("Selected GPU does not support BF16; use --precision no with a new experiment directory")
    set_seed(args.seed)
    torch.set_num_threads(1)
    official_path = args.f5 / "src/f5_tts/configs/F5TTS_v1_Small.yaml"
    official = yaml.safe_load(official_path.read_text())
    arch = dict(official["model"]["arch"], checkpoint_activations=True)
    mel_config = official["model"]["mel_spec"]
    vocab, size = get_tokenizer(str(args.data_dir / "vocab.txt"), "custom")
    if vocab.get(" ") != 0:
        raise ValueError("Space must be tokenizer index 0")
    dataset = load_dataset(str(args.data_dir / args.variant), tokenizer="char", dataset_type="CustomDatasetPath", mel_spec_kwargs=mel_config)
    if len(dataset) != data["count"]:
        raise ValueError("Arrow row count mismatch")
    # Official sampler silently discards an utterance larger than its frame budget.
    # Fail instead of letting the original/anonymous experiment lose those IDs.
    if max(dataset.get_frame_len(i) for i in range(len(dataset))) > args.batch_frames:
        raise ValueError("--batch-frames would discard long utterances; increase it")
    batches = DynamicBatchSampler(SequentialSampler(dataset), args.batch_frames,
                                  max_samples=args.max_samples, random_seed=args.seed, drop_residual=False)
    total = planned_updates(len(batches), args.accumulation, args.epochs, args.warmup_updates)
    if sum(map(len, batches.batches)) != len(dataset):
        raise ValueError("Official batching does not cover the complete dataset")
    config = {"schema": 1, "variant": args.variant, "data": digest_json(data),
              "f5_revision": F5_REVISION, "official_config": digest_file(official_path),
              "arch": arch, "mel": mel_config, "vocab_size": size,
              "epochs": args.epochs, "learning_rate": args.learning_rate,
              "warmup_updates": args.warmup_updates, "batch_frames": args.batch_frames,
              "accumulation": args.accumulation, "max_samples": args.max_samples,
              "seed": args.seed, "precision": args.precision, "num_workers": args.num_workers,
              "batches_per_epoch": len(batches), "total_updates": total,
              "last_every": args.last_every, "save_every": args.save_every,
              "initialization": "random (no pretrained F5-TTS weights)",
              "code": digest_file(Path(__file__)),
              "packages": {p: importlib.metadata.version(p) for p in
                           ("torch", "torchaudio", "accelerate", "datasets", "ema-pytorch", "x-transformers")}}
    exp = args.exp_dir / args.variant
    training_config_guard(exp / "config.json", config)

    # A fixed, small original-dev probe. This monitors CFM generalization;
    # it is not a replacement for downstream generation WER/SECS/UTMOS.
    dev_records = json.loads((args.data_dir / "dev.json").read_text())
    candidates = sorted([r for r in dev_records if 4 <= r["duration"] <= 10], key=lambda r: r["id"])
    dev_rows = random.Random(args.seed).sample(candidates, min(16, len(candidates)))
    if not dev_rows:
        raise ValueError("No held-out development utterances")
    from f5_tts.model.dataset import CustomDataset, collate_fn
    dev_dataset = CustomDataset([dict(r, audio_path=r["audio"]["path"]) for r in dev_rows], **mel_config)

    def rng_state():
        n = np.random.get_state()
        return {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
                "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}

    def restore_rng(state):
        random.setstate(state["python"])
        n = state["numpy"]
        np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state_all(state["cuda"])

    class CheckedTrainer(Trainer):
        def load_checkpoint(self, batches_per_epoch=None):
            checkpoint_path = exp / "model_last.pt"
            candidates = list(exp.glob("*.pt")) + list(exp.glob("*.safetensors"))
            if candidates and not checkpoint_path.is_file():
                raise ValueError("Restore model_last.pt explicitly; refuse ambiguous/pretrained weights")
            saved = None
            if checkpoint_path.exists():
                saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                validate_resume(saved)
            update = super().load_checkpoint(batches_per_epoch)
            if saved is not None:
                restore_rng(saved["reproduction_rng"])
            self.start_update = update
            if args.stop_after_updates and update >= args.stop_after_updates:
                raise PlannedStop(f"Already at update {update}; increase --stop-after-updates or use 0")
            return update

        def save_checkpoint(self, update, last=False):
            dev_loss = None
            if last:
                state = rng_state()
                was_training = self.model.training
                try:
                    set_seed(args.seed + 1)
                    self.model.eval()
                    losses = []
                    with torch.inference_mode(), self.accelerator.autocast():
                        for i in range(len(dev_dataset)):
                            batch = collate_fn([dev_dataset[i]])
                            mel = batch["mel"].permute(0, 2, 1).to(self.accelerator.device)
                            loss, _, _ = self.model(mel, text=batch["text"], lens=batch["mel_lengths"].to(self.accelerator.device))
                            losses.append(float(loss))
                    dev_loss = sum(losses) / len(losses)
                finally:
                    self.model.train(was_training)
                    restore_rng(state)
            super().save_checkpoint(update, last)
            atomic_json(exp / "status.json", {"status": "running", "update": update,
                                              "target_updates": total, "dev_loss": dev_loss,
                                              "elapsed": time.monotonic() - started})
            if dev_loss is not None:
                record = {"update": update, "dev_loss": dev_loss, "utterances": len(dev_rows)}
                with (exp / "dev-loss.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                print(f"Dev CFM: update={update} loss={dev_loss:.6f} ({len(dev_rows)} fixed original-dev utterances)", flush=True)
                elapsed = time.monotonic() - started
                done = max(1, update - getattr(self, "start_update", 0))
                print(f"Timing: {elapsed/done:.2f}s/update; remaining ETA={(total-update)*elapsed/done/3600:.1f}h", flush=True)
            if last and args.stop_after_updates and update >= args.stop_after_updates:
                raise PlannedStop(f"Paused at {update}/{total}; same command resumes when stop budget increases")

    with exclusive(exp / ".train.lock"):
        set_seed(args.seed)
        model = CFM(transformer=DiT(**arch, text_num_embeds=size, mel_dim=mel_config["n_mel_channels"]),
                    mel_spec_kwargs=mel_config, vocab_char_map=vocab)
        def check_forward(module, inputs, output):
            if not torch.isfinite(output[0]).all():
                raise FloatingPointError("Nonfinite CFM loss before backward/update")
        model.register_forward_hook(check_forward)
        trainer = CheckedTrainer(model, epochs=args.epochs, learning_rate=args.learning_rate,
                                 num_warmup_updates=args.warmup_updates, checkpoint_path=str(exp),
                                 batch_size_per_gpu=args.batch_frames, batch_size_type="frame", max_samples=args.max_samples,
                                 grad_accumulation_steps=args.accumulation, max_grad_norm=1.0,
                                 save_per_updates=args.save_every, last_per_updates=args.last_every,
                                 keep_last_n_checkpoints=3, logger=None, log_samples=False,
                                 accelerate_kwargs={"mixed_precision": args.precision})
        save = trainer.accelerator.save
        clip = trainer.accelerator.clip_grad_norm_
        started = time.monotonic()
        latest = {"step": -1}

        def atomic_checkpoint(obj, path, *a, **kw):
            path = Path(path)
            obj = dict(obj, reproduction_rng=rng_state())
            temporary = path.with_suffix(".pt.tmp")
            save(obj, str(temporary), *a, **kw)
            temporary.replace(path)

        def checked_clip(parameters, max_norm, **kw):
            norm = checked_gradient_clip(clip, parameters, max_norm, **kw)
            latest["grad_norm"] = float(norm)
            return norm

        def log(values, step=None, **kw):
            if not math.isfinite(float(values.get("loss", 0))):
                raise FloatingPointError(f"Nonfinite training loss at update {step}")
            if step and step != latest["step"] and step % 50 == 0:
                elapsed = time.monotonic() - started
                done = max(1, step - getattr(trainer, "start_update", 0))
                record = dict(values, update=step, elapsed=elapsed, target_updates=total,
                              grad_norm=latest.get("grad_norm"),
                              eta_hours=(total-step)*elapsed/done/3600)
                with (exp / "loss.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                latest["step"] = step

        trainer.accelerator.save = atomic_checkpoint
        trainer.accelerator.clip_grad_norm_ = checked_clip
        trainer.accelerator.log = log
        print(json.dumps(config, indent=2), flush=True)
        try:
            trainer.train(dataset, num_workers=args.num_workers, resumable_with_seed=args.seed)
        except PlannedStop as pause:
            print(str(pause), flush=True)
            status = json.loads((exp / "status.json").read_text()) if (exp / "status.json").exists() else {}
            atomic_json(exp / "status.json", dict(status, status="paused", reason=str(pause)))
            trainer.accelerator.end_training()
        else:
            atomic_json(exp / "status.json", {"status": "completed", "update": total})
        print(f"TTS results: {exp}", flush=True)


if __name__ == "__main__":
    main()
