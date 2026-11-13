"""Single-device training, fixed-draw validation, and headless loss plots."""

import argparse
import csv
import json
import math
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from f3va_data import DEV_DIR, TRAIN_DIR, Features, collate_acoustic
from f3va_models import AcousticFlow, DIT_CONFIG, SpeakerFlow, flow_sample, masked_frame_error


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
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "config": config, "step": step, "dev_loss": dev_loss}, temporary)
    temporary.replace(path)


def train(args, *, flow_updates_codebook=False):
    acoustic = args.stage == "dit"
    accumulation = args.grad_accum if acoustic else 1
    plan = args.steps if acoustic else args.epochs
    if (min(args.batch_size, args.eval_every, args.eval_draws, accumulation, plan) < 1
            or args.workers < 0 or args.seed < 0 or not math.isfinite(args.max_lr) or args.max_lr <= 0):
        raise ValueError("Training sizes and max LR must be positive; seed and workers must be nonnegative.")
    device = setup_device(args.device, args.precision)
    torch.manual_seed(args.seed)
    train_set = Features(args.train_dir, speaker_only=not acoustic)
    dev_set = Features(args.dev_dir, speaker_only=not acoustic)
    overlap = train_set.ids & dev_set.ids
    if overlap:
        raise ValueError(f"Train/dev utterance overlap: {sorted(overlap)[:5]}")
    speaker_overlap = ({uid.split("-")[0] for uid in train_set.ids}
                       & {uid.split("-")[0] for uid in dev_set.ids})
    if speaker_overlap:
        print(f"Warning: {len(speaker_overlap)} LibriSpeech speaker IDs overlap across train and dev.", flush=True)
    collate = collate_acoustic if acoustic else None
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed),
                              collate_fn=collate, num_workers=args.workers,
                              persistent_workers=args.workers > 0)
    dev_loader = DataLoader(dev_set, batch_size=1 if acoustic else 128, collate_fn=collate,
                            generator=torch.Generator().manual_seed(args.seed + 2))
    total_steps = plan if acoustic else plan * len(train_loader)
    final_step = total_steps if args.stop_after is None else args.stop_after
    if not 1 <= final_step <= total_steps:
        raise ValueError("--stop-after must be between 1 and the planned update count.")
    if total_steps <= 10:
        raise ValueError("Use a plan above 10 updates for OneCycleLR pct_start=0.1 and --stop-after for a smoke test.")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError(f"Choose an empty --out-dir: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if acoustic:
        model = AcousticFlow(**DIT_CONFIG, activation_checkpointing=args.activation_checkpointing,
                             flow_updates_codebook=flow_updates_codebook)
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
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"{args.stage}: {config['parameters']:,} parameters on {config['device_name']}; "
          f"train={len(train_set)} dev={len(dev_set)} updates={final_step}/{total_steps}", flush=True)

    history = []
    best, step = math.inf, 0
    started = time.monotonic()
    with (args.out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("step", "split", "total", "flow", "vq", "codes_used", "lr"))
        writer.writeheader()

        def log(split, flow, vq, lr=None, codes=None):
            row = dict(step=step, split=split, total=flow + vq, flow=flow,
                       vq=vq if acoustic else None, codes_used=codes, lr=lr)
            writer.writerow(row)
            stream.flush()
            history.append(row)

        try:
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
                    log("train", flow_sum / flow_count, vq_sum / vq_count if acoustic else 0.0, lr=lr)
                    if step % args.eval_every == 0 or step == final_step:
                        flow, vq, codes = validate(model, dev_loader, device, args)
                        log("dev", flow, vq, codes=codes)
                        print(f"step {step}/{final_step} train={history[-2]['total']:.6f} "
                              f"dev={flow + vq:.6f} flow={flow:.6f} vq={vq:.6f} "
                              f"codes={codes} elapsed={time.monotonic() - started:.1f}s", flush=True)
                        save_weights(args.out_dir / "last.pt", model, config, step, flow + vq)
                        if flow + vq < best:
                            best = flow + vq
                            save_weights(args.out_dir / "best.pt", model, config, step, best)
                        plot_history(history, args.out_dir / "loss.png", acoustic)
        finally:
            if history:
                plot_history(history, args.out_dir / "loss.png", acoustic)
    if device.type == "cuda":
        print(f"Peak CUDA allocation: {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB", flush=True)
