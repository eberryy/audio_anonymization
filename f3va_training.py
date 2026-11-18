"""Single-device training, fixed-draw validation, and headless loss plots."""

import argparse
import csv
import json
import math
import shutil
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from f3va_data import DEV_DIR, TRAIN_DIR, Features, collate_acoustic
from f3va_models import AcousticFlow, DIT_CONFIG, SpeakerFlow, flow_sample, masked_frame_error


class EpochSampler:
    """Regenerate an epoch's permutation and resume at its next unseen example."""

    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = 0
        self.offset = 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator).tolist()
        return iter(order[self.offset:])

    def __len__(self):
        return self.size - self.offset

    def advance(self, count):
        self.offset += count
        if self.offset == self.size:
            self.epoch += 1
            self.offset = 0


def add_common_arguments(parser, stage):
    acoustic = stage == "dit"
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--dev-dir", type=Path, default=DEV_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("runs") / stage)
    parser.add_argument("--batch-size", type=int, default=2 if acoustic else 128)
    parser.add_argument("--max-lr", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-draws", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16" if acoustic else "fp32")
    parser.add_argument("--stop-after", type=int, help="End early while keeping the full OneCycle schedule")
    if acoustic:
        parser.add_argument("--steps", type=int, default=500_000, help="Planned optimizer updates")
        parser.add_argument("--grad-accum", type=int, default=4, help="Microbatches per optimizer update")
        parser.add_argument("--activation-checkpointing", action="store_true")
    else:
        parser.add_argument("--epochs", type=int, default=5000)
    parser.set_defaults(stage=stage)


def add_checkpoint_arguments(parser):
    parser.add_argument("--snapshot-step", type=int, action="append", default=[],
                        help="Keep step-N.pt at this update (speaker runs also keep best weights and a loss plot)")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save resumable training state every N updates; 0 disables it")
    parser.add_argument("--resume", type=Path, help="Resume from a training-state checkpoint")


def setup_device(name, precision):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Check the NVIDIA driver and the installed PyTorch wheel.")
    if precision == "bf16" and (name != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 requires a supported CUDA GPU. Use --precision fp32 on CPU.")
    return torch.device(name)


@torch.no_grad()
def initialize_codebook(model, dataset, seed):
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), min(128, len(dataset)), replace=False)
    frames = torch.cat([dataset[int(index)][1] for index in indices])
    count = model.codebook.num_embeddings
    selected = rng.choice(len(frames), count, replace=len(frames) < count)
    model.codebook.weight.copy_(frames[selected])


def loss_sums(model, batch, acoustic, generator=None):
    if acoustic:
        return model(batch, generator)
    noisy, time_value, target = flow_sample(batch, generator)
    return (model(noisy, time_value).float() - target).square().mean(dim=-1).sum(), None, None, None


def batch_counts(batch, acoustic):
    return batch.counts if acoustic else (len(batch), 0)


def autocast_for(args):
    return torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.precision == "bf16")


@torch.no_grad()
def validate(model, loader, device, args):
    acoustic = args.stage == "dit"
    model.eval()
    rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    flow_sum, vq_sum, flow_count, vq_count = 0.0, 0.0, 0, 0
    seen = torch.zeros(DIT_CONFIG["codes"], device=device, dtype=torch.bool) if acoustic else None
    for batch in loader:
        flow_n, vq_n = batch_counts(batch, acoustic)
        batch = batch.to(device)
        with autocast_for(args):
            if acoustic:
                features, mask, vq, ids, content_mask = model.encode(batch)
                seen[ids[content_mask]] = True
                vq_sum += vq.item()
                vq_count += vq_n
                for _ in range(args.eval_draws):
                    noisy, t, target = flow_sample(batch.mel, rng)
                    prediction = model.velocity(noisy, t, features, batch.speaker, mask)
                    flow_sum += masked_frame_error(prediction, target, mask).item()
            else:
                for _ in range(args.eval_draws):
                    flow_sum += loss_sums(model, batch, acoustic, rng)[0].item()
        flow_count += flow_n * args.eval_draws
    flow = flow_sum / flow_count
    vq = vq_sum / vq_count if acoustic else 0.0
    if not math.isfinite(flow + vq):
        raise FloatingPointError("Nonfinite validation loss")
    return flow, vq, int(seen.sum()) if acoustic else None


def plot_history(history, path, acoustic):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = ("total", "flow", "vq") if acoustic else ("flow",)
    figure, axes = plt.subplots(len(fields), 1, sharex=True, squeeze=False,
                                figsize=(9, 2.6 * len(fields) + 0.8), layout="constrained")
    for field, (axis,) in zip(fields, axes):
        for split, color, alpha, marker in (("train", "#225d9f", 0.42, None), ("dev", "#a43b25", 1, "o")):
            rows = [row for row in history if row["split"] == split]
            axis.plot([row["step"] for row in rows], [row[field] for row in rows],
                      label=split, color=color, alpha=alpha, marker=marker, markersize=3, linewidth=1.2)
        axis.set_ylabel({"total": "Flow + VQ", "flow": "Flow MSE", "vq": "VQ MSE"}[field])
        axis.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("Optimizer update")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_weights(path, model, config, step, dev_loss):
    save_atomic(path, {"model": model.state_dict(), "config": config, "step": step, "dev_loss": dev_loss})


def save_atomic(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_history(path, step):
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["step"] and int(row["step"]) <= step and None not in row.values():
                yield {**row, "step": int(row["step"]), "total": float(row["total"]),
                       "flow": float(row["flow"]), "vq": float(row["vq"]) if row["vq"] else None}


def train(args, *, flow_updates_codebook=False):
    acoustic = args.stage == "dit"
    accumulation = args.grad_accum if acoustic else 1
    plan = args.steps if acoustic else args.epochs
    if (min(args.batch_size, args.eval_every, args.eval_draws, accumulation, plan) < 1
            or args.workers < 0 or args.seed < 0 or not math.isfinite(args.max_lr) or args.max_lr <= 0):
        raise ValueError("Training sizes and max LR must be positive; seed and workers must be nonnegative.")
    device = setup_device(args.device, args.precision)
    torch.manual_seed(args.seed)
    checkpoint_every = getattr(args, "checkpoint_every", 0)
    resume = getattr(args, "resume", None)
    snapshots = set(getattr(args, "snapshot_step", ()))
    if checkpoint_every < 0 or (resume and not checkpoint_every):
        raise ValueError("Use --checkpoint-every N with N > 0 when resuming")
    preload = getattr(args, "preload_embeddings", False)
    if preload:
        loading_started = time.monotonic()
        print("Preloading speaker embeddings into CPU memory", flush=True)
    train_set = Features(args.train_dir, speaker_only=not acoustic, preload_speakers=preload)
    dev_set = Features(args.dev_dir, speaker_only=not acoustic, preload_speakers=preload)
    if preload:
        print(f"Preloaded {len(train_set):,} train and {len(dev_set):,} dev embeddings "
              f"in {time.monotonic() - loading_started:.1f}s", flush=True)
    overlap = train_set.ids & dev_set.ids
    if overlap:
        raise ValueError(f"Train/dev utterance overlap: {sorted(overlap)[:5]}")
    speaker_overlap = ({uid.split("-")[0] for uid in train_set.ids}
                       & {uid.split("-")[0] for uid in dev_set.ids})
    if speaker_overlap:
        print(f"Warning: {len(speaker_overlap)} LibriSpeech speaker IDs overlap across train and dev.", flush=True)
    collate = collate_acoustic if acoustic else None
    sampler = EpochSampler(len(train_set), args.seed) if checkpoint_every else None
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                              generator=torch.Generator().manual_seed(args.seed),
                              collate_fn=collate, num_workers=args.workers,
                              persistent_workers=args.workers > 0)
    dev_loader = DataLoader(dev_set, batch_size=1 if acoustic else 128, collate_fn=collate,
                            generator=torch.Generator().manual_seed(args.seed + 2))
    total_steps = plan if acoustic else plan * len(train_loader)
    final_step = total_steps if args.stop_after is None else args.stop_after
    if not 1 <= final_step <= total_steps:
        raise ValueError("--stop-after must be between 1 and the planned update count.")
    if any(not 1 <= step <= total_steps for step in snapshots):
        raise ValueError("Snapshot steps must be between 1 and the planned update count")
    if total_steps <= 10:
        raise ValueError("Use a plan above 10 updates for OneCycleLR pct_start=0.1 and --stop-after for a smoke test.")
    if resume and resume.resolve() != (args.out_dir / "resume.pt").resolve():
        raise ValueError("Use the same --out-dir as the run containing resume.pt")
    if not resume and args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError(f"Choose an empty --out-dir: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if acoustic:
        model = AcousticFlow(**DIT_CONFIG, activation_checkpointing=args.activation_checkpointing,
                             flow_updates_codebook=flow_updates_codebook)
        if not resume:
            initialize_codebook(model, train_set, args.seed)
    else:
        model = SpeakerFlow()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.max_lr,
                                                    total_steps=total_steps, pct_start=0.1)
    config = {
        **vars(args), "model_kwargs": DIT_CONFIG if acoustic else {},
        "total_steps": total_steps, "pct_start": 0.1,
        "train_examples": len(train_set), "dev_examples": len(dev_set),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "torch_version": str(torch.__version__),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }
    if acoustic:
        config["flow_updates_codebook"] = flow_updates_codebook
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    metrics_path = args.out_dir / "metrics.csv"
    history = []
    # Keep full metrics on disk, with bounded training points for long speaker plots.
    plot_stride = 1 if acoustic else max(1, math.ceil(total_steps / 10_000))

    def remember_for_plot(row):
        if row["split"] == "dev" or row["step"] % plot_stride == 0:
            history.append(row)

    best, step = math.inf, 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        keys = ("stage", "train_dir", "dev_dir", "train_examples", "dev_examples", "model_kwargs",
                "total_steps", "batch_size", "seed", "max_lr", "precision", "device", "eval_draws")
        if acoustic:
            keys += ("grad_accum", "flow_updates_codebook")
        for key in keys:
            if config[key] != state["config"][key]:
                raise ValueError(f"Resume requires the original {key}: {state['config'][key]}")
        step, best = state["step"], state["best"]
        if step >= final_step:
            raise ValueError(f"Requested stop {final_step} must follow saved update {step}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        sampler.epoch, sampler.offset = state["epoch"], state["offset"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
    else:
        (args.out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"{args.stage}: {config['parameters']:,} parameters on {config['device_name']}; "
          f"train={len(train_set)} dev={len(dev_set)} updates={final_step}/{total_steps}", flush=True)

    if resume:
        print(f"Resuming after update {step} from {resume}", flush=True)
    started = time.monotonic()
    fields = ("step", "split", "total", "flow", "vq", "codes_used", "lr")
    if resume:
        temporary = metrics_path.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in read_history(metrics_path, step):
                writer.writerow(row)
                remember_for_plot(row)
        temporary.replace(metrics_path)
    with metrics_path.open("a" if resume else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not resume:
            writer.writeheader()

        def log(split, flow, vq, lr=None, codes=None):
            row = dict(step=step, split=split, total=flow + vq, flow=flow,
                       vq=vq if acoustic else None, codes_used=codes, lr=lr)
            writer.writerow(row)
            stream.flush()
            remember_for_plot(row)
            return row["total"]

        try:
            if not resume:
                flow, vq, codes = validate(model, dev_loader, device, args)
                log("dev", flow, vq, codes=codes)
                print(f"step 0 dev={flow + vq:.6f}", flush=True)
            while step < final_step:
                batches = iter(train_loader)
                while step < final_step:
                    group = list(islice(batches, accumulation))
                    if not group:
                        break
                    model.train()
                    flow_count, vq_count = map(sum, zip(*(batch_counts(batch, acoustic) for batch in group)))
                    optimizer.zero_grad(set_to_none=True)
                    flow_sum, vq_sum = 0.0, 0.0
                    lr = optimizer.param_groups[0]["lr"]
                    for batch in group:
                        with autocast_for(args):
                            flow, vq, _, _ = loss_sums(model, batch.to(device), acoustic)
                            loss = flow / flow_count
                            if acoustic:
                                loss = loss + vq / vq_count
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Nonfinite training loss before update {step + 1}")
                        loss.backward()
                        flow_sum += flow.item()
                        if acoustic:
                            vq_sum += vq.item()
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    if sampler is not None:
                        sampler.advance(sum(len(batch.mel if acoustic else batch) for batch in group))
                    train_loss = log("train", flow_sum / flow_count,
                                     vq_sum / vq_count if acoustic else 0.0, lr=lr)
                    if step % args.eval_every == 0 or step == final_step or step in snapshots:
                        flow, vq, codes = validate(model, dev_loader, device, args)
                        log("dev", flow, vq, codes=codes)
                        print(f"step {step}/{final_step} train={train_loss:.6f} "
                              f"dev={flow + vq:.6f} flow={flow:.6f} vq={vq:.6f} "
                              f"codes={codes} elapsed={time.monotonic() - started:.1f}s", flush=True)
                        save_weights(args.out_dir / "last.pt", model, config, step, flow + vq)
                        if flow + vq < best:
                            best = flow + vq
                            save_weights(args.out_dir / "best.pt", model, config, step, best)
                        if step in snapshots:
                            snapshot = args.out_dir / f"step-{step}.pt"
                            save_weights(snapshot, model, config, step, flow + vq)
                            print(f"Saved evaluation snapshot: {snapshot}", flush=True)
                            if not acoustic:
                                best_snapshot = args.out_dir / f"best-through-step-{step}.pt"
                                temporary = best_snapshot.with_suffix(".tmp")
                                shutil.copyfile(args.out_dir / "best.pt", temporary)
                                temporary.replace(best_snapshot)
                                loss_snapshot = args.out_dir / f"loss-step-{step}.png"
                                plot_history(history, loss_snapshot, acoustic)
                                print(f"Saved {best_snapshot.name} and {loss_snapshot.name}", flush=True)
                        if acoustic or not snapshots:
                            plot_history(history, args.out_dir / "loss.png", acoustic)
                    if checkpoint_every and (step % checkpoint_every == 0 or step == final_step or step in snapshots):
                        save_atomic(args.out_dir / "resume.pt", {
                            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(), "config": config, "step": step, "best": best,
                            "epoch": sampler.epoch, "offset": sampler.offset, "cpu_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                        })
        finally:
            if history:
                plot_history(history, args.out_dir / "loss.png", acoustic)
    if device.type == "cuda":
        print(f"Peak CUDA allocation: {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB", flush=True)
