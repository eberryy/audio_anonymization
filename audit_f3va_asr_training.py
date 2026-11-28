"""Bounded diagnostics around the pinned upstream Zipformer training loop.

No edits to icefall, production manifests, or existing checkpoints. CUDA required.
"""

import argparse
import importlib.util
import json
import math
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from prepare_f3va_asr import ICEFALL_REVISION, atomic_json, digest_file, recipe_root
from probe_f3va_asr import configure_probe_decoding, prepare_probe_batch, summarize


class DiagnosticStop(Exception):
    pass


class ObservedLoader:
    """Call after_step only after upstream has finished consuming each batch."""

    def __init__(self, source, after_step, fixed_batch=None):
        self.source, self.after_step, self.fixed_batch = source, after_step, fixed_batch
        self.sampler, self.dataset = source.sampler, source.dataset

    def __iter__(self):
        if self.fixed_batch is not None:
            while True:
                yield self.fixed_batch
                self.after_step()
        else:
            for batch in self.source:
                yield batch
                self.after_step()


def checkpoint_plan(experiment, epochs):
    available, missing = [], []
    for epoch in epochs:
        path = experiment / f"epoch-{epoch}.pt"
        (available if path.is_file() else missing).append(path)
    return available, missing


def validate_resume(checkpoint, config, previous_runtime, args):
    """Reject weight-only or incompatible resumes before starting the GPU model."""
    if config["action"] not in ("short", "continue", "train"):
        raise ValueError("Only a short/full training run can be resumed")
    variant = getattr(args, "variant", "original")
    if config.get("variant", "original") != variant:
        raise ValueError("Resume training variant mismatch")
    expected = {"base_lr": args.base_lr, "seed": args.seed,
                "bpe_sha256": digest_file(args.data_dir / "lang_bpe_500/bpe.model")}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Resume configuration mismatch: {key}")
    if previous_runtime["data_config_sha256"] != digest_file(args.data_dir / "data.json"):
        raise ValueError("Resume data fingerprint mismatch")
    current_runtime = json.loads((args.out_dir / "runtime.json").read_text())
    if previous_runtime["packages"] != current_runtime["packages"]:
        raise ValueError("Resume dependency versions differ from the saved run")
    for key in ("optimizer", "scheduler", "sampler", "model_avg"):
        if not checkpoint.get(key):
            raise ValueError(f"Missing {key}; use the official checkpoint-12000.pt, not the old diagnostic last.pt")
    if not checkpoint["optimizer"].get("state"):
        raise ValueError("Optimizer checkpoint contains no accumulated state")
    step, epoch = int(checkpoint["batch_idx_train"]), int(checkpoint["cur_epoch"])
    if step < 1 or not 1 <= epoch <= args.num_epochs:
        raise ValueError("Resume step/epoch is outside the requested training target")
    cap = getattr(args, "max_steps", None)
    if cap is not None and cap <= step:
        raise ValueError("A global step cap must exceed the restored step")
    if "batch" in checkpoint["scheduler"] and checkpoint["scheduler"]["batch"] != step:
        raise ValueError("Scheduler and checkpoint update counts differ")
    for key, value in {"base_lr": args.base_lr, "world_size": 1, "use_fp16": False,
                       "use_bf16": False, "max_duration": 200, "full_libri": False,
                       "enable_spec_aug": True, "enable_musan": False}.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Resume checkpoint parameter mismatch: {key}")
    if Path(checkpoint["manifest_dir"]).resolve() != (args.data_dir / variant).resolve():
        raise ValueError("Resume must use the same training manifest")
    return step, epoch


def stage_resume(args, torch):
    source = args.resume
    config = json.loads((source.parent / "diagnostic.json").read_text())
    previous_runtime = json.loads((source.parent / "runtime.json").read_text())
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    step, epoch = validate_resume(checkpoint, config, previous_runtime, args)
    del checkpoint
    destination = args.out_dir / f"checkpoint-{step}.pt"
    temporary = destination.with_suffix(".pt.tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)
    args.resume_step = step
    info = {"source": str(source), "sha256": digest_file(destination),
            "step": step, "epoch": epoch, "loader": "official icefall mid-epoch resume",
            "restored": ["model", "model_avg", "optimizer", "scheduler", "sampler", "grad_scaler"],
            "variant": getattr(args, "variant", "original"),
            "validation": "reset best loss; continuation uses full original dev-clean + dev-other"}
    atomic_json(args.out_dir / "resume.json", info)
    emit(args.out_dir, "RESUME", info)


def gate(real, zero, same, count, target_wer):
    # A small diagnostic screen, not a statistical utility/privacy claim.
    return (real["wer_percent"] <= target_wer
            and zero["wer_percent"] - real["wer_percent"] >= 20
            and same <= count / 2)


def load_runtime(icefall):
    recipe = recipe_root(icefall)
    sys.path[:0] = [str(recipe / "zipformer"), str(recipe), str(icefall)]
    import torch
    import train
    import sentencepiece as spm
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    spec = importlib.util.spec_from_file_location("f3va_audit_decode", recipe / "zipformer/decode.py")
    decode = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = decode
    spec.loader.exec_module(decode)
    return torch, train, decode, spm


def emit(out, tag, value):
    line = tag + " " + json.dumps(value, allow_nan=False)
    print(line, flush=True)
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


@contextmanager
def preserve_rng(torch):
    # Probe forwards (and train-mode gradient probes) must not alter training RNG.
    import random
    import numpy as np
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def controls(torch, decode, params, model, sp, batch):
    was_training = model.training
    configure_probe_decoding(params)
    params.decoding_method = "modified_beam_search"
    hypotheses = {}
    try:
        with preserve_rng(torch), torch.no_grad():
            model.eval()
            for mode in ("real", "zero"):
                hypotheses[mode] = []
                # 64 dev cuts need not fit into one GPU batch on a 24-GiB card.
                for start in range(0, len(batch["supervisions"]["text"]), 8):
                    lengths = batch["supervisions"]["num_frames"][start:start + 8].clone()
                    # Zipformer's subsampler requires T == max(lengths).
                    # Slicing N alone retains padding from the original batch.
                    features = batch["inputs"][start:start + 8, :int(lengths.max().item())]
                    modified = {**batch, "inputs": features.clone() if mode == "real" else torch.zeros_like(features),
                                "supervisions": {**batch["supervisions"],
                                                 "num_frames": lengths}}
                    output = decode.decode_one_batch(params, model, sp, modified)
                    if len(output) != 1:
                        raise ValueError(f"Unexpected decoder outputs: {list(output)}")
                    hypotheses[mode].extend(next(iter(output.values())))
    finally:
        model.train(was_training)
    refs = [text.split() for text in batch["supervisions"]["text"]]
    ids = [cut.id for cut in batch["supervisions"]["cut"]]
    same = sum(a == b for a, b in zip(hypotheses["real"], hypotheses["zero"]))
    return {"real": summarize(refs, hypotheses["real"]),
            "zero": summarize(refs, hypotheses["zero"]), "same_as_real": same,
            "count": len(ids), "utterances": [
                {"id": uid, "ref": refs[i], "real": hypotheses["real"][i], "zero": hypotheses["zero"][i]}
                for i, uid in enumerate(ids)]}


def gradient_stats(torch, model):
    rows = []
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        g = param.grad.detach()
        norm = float(g.double().norm())
        rows.append({"name": name, "norm64": norm if math.isfinite(norm) else None,
                     "finite": bool(torch.isfinite(g).all()),
                     "sumsq32_finite": bool(torch.isfinite(g.float().square().sum()))})
    good = all(row["finite"] and row["norm64"] is not None for row in rows)
    total = math.hypot(*(row["norm64"] for row in rows)) if good else None
    rows.sort(key=lambda row: row["norm64"] if row["norm64"] is not None else math.inf, reverse=True)
    return {"norm64": total, "finite": good, "largest": rows[:5],
            "fp32_square_overflows": sum(not row["sumsq32_finite"] for row in rows)}


def load_params(train, checkpoint):
    params = train.get_params()
    params.update(vars(train.get_parser().parse_args([])))
    reserved = {"model", "model_avg", "optimizer", "scheduler", "sampler", "grad_scaler"}
    params.update({k: v for k, v in checkpoint.items() if k not in reserved})
    return params


def check_tokenizer(params, sp):
    if params.vocab_size != sp.get_piece_size() or params.blank_id != sp.piece_to_id("<blk>"):
        raise ValueError("Checkpoint/tokenizer IDs or vocabulary do not match")


def sweep(args, runtime):
    torch, train, decode, spm = runtime
    from lhotse.utils import fix_random_seed
    bpe = args.data_dir / "lang_bpe_500/bpe.model"
    sp = spm.SentencePieceProcessor(model_file=str(bpe))
    results = []
    for variant in ("original", "anonymized"):
        experiment = args.exp_dir / variant
        config = json.loads((experiment / "experiment.json").read_text())
        if config["bpe_sha256"] != digest_file(bpe):
            raise ValueError(f"Tokenizer fingerprint mismatch: {experiment}")
        paths, missing = checkpoint_plan(experiment, args.epochs)
        for path in missing:
            emit(args.out_dir, "SKIP", {"checkpoint": str(path), "reason": "not present; no fallback substitution"})
        batch, _, _ = prepare_probe_batch(args.data_dir, "train-clean-100", variant, args.limit, False)
        for path in paths:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            params = load_params(train, checkpoint)
            check_tokenizer(params, sp)
            model = train.get_model(params).cuda()
            model.load_state_dict(checkpoint["model"], strict=True)
            train.set_batch_count(model, train.get_adjusted_batch_count(params))
            del checkpoint
            result = {"variant": variant, "checkpoint": str(path),
                      "step": params.batch_idx_train, "epoch": params.cur_epoch,
                      **controls(torch, decode, params, model, sp, batch)}
            # Same fixed train batch and seed for every epoch; no optimizer updates.
            with preserve_rng(torch):
                fix_random_seed(args.seed)
                model.train()
                model.zero_grad(set_to_none=True)
                loss, _ = train.compute_loss(params, model, sp, batch, is_training=True)
                if bool(torch.isfinite(loss)):
                    loss.backward()
                    result["gradient"] = gradient_stats(torch, model)
                else:
                    result["gradient"] = {"finite": False, "reason": "nonfinite loss"}
            emit(args.out_dir, "SWEEP", result)
            results.append(result)
            del model, loss
            torch.cuda.empty_cache()
    if not results:
        raise FileNotFoundError("None of the requested checkpoints exists")
    return {"status": "complete", "checkpoints": results}


def upstream_arguments(args):
    """Keep full-data short training on the same official recipe as prior runs."""
    return ["--world-size", "1", "--num-epochs", str(getattr(args, "num_epochs", 30)), "--start-epoch", "1",
            "--start-batch", str(getattr(args, "resume_step", 0)), "--seed", str(args.seed), "--base-lr", str(args.base_lr),
            "--use-fp16", "0", "--use-bf16", "0", "--tensorboard", "0",
            "--exp-dir", str(args.out_dir), "--save-every-n", "2000", "--keep-last-k", "3",
            "--manifest-dir", str(args.data_dir / getattr(args, "variant", "original")),
            "--bpe-model", str(args.data_dir / "lang_bpe_500/bpe.model"),
            "--full-libri", "0", "--on-the-fly-feats", "0", "--enable-musan", "0",
            "--num-workers", "0" if args.action == "overfit" else "4", "--max-duration", "200",
            "--enable-spec-aug", "0" if args.action == "overfit" else "1"]


def bounded_train(args, runtime):
    torch, train, decode, spm = runtime
    from lhotse.utils import fix_random_seed
    variant = getattr(args, "variant", "original")
    train_batch, _, _ = prepare_probe_batch(args.data_dir, "train-clean-100", variant, args.limit, False)
    dev_batch, _, _ = prepare_probe_batch(args.data_dir, "dev-clean", "original", args.dev_limit, False)
    # Separate instances prevent probes from mutating the training batch or its labels.
    overfit = args.action == "overfit"
    continuing = args.action == "continue"
    full_training = args.action in ("continue", "train")
    target = 5.0 if overfit else 40.0
    state = {"status": "running" if full_training else "budget_exhausted", "variant": variant,
             "step": 0, "best_wer": None,
             "target_wer": target, "note": "Diagnostic thresholds; not final Table III evaluation"}
    raw_get_params, raw_epoch = train.get_params, train.train_one_epoch
    raw_compute = train.compute_loss
    raw_validation = getattr(train, "compute_validation_loss", None)
    raw_scan = getattr(train, "scan_pessimistic_batches_for_oom", None)
    current = {}
    initially_assessed = False
    started = time.monotonic()

    def get_params():
        params = raw_get_params()
        # Replace expensive full-dev loss with fixed train/dev WER checks below.
        if not full_training:
            params.valid_interval = 10**12
        return params

    def save(name):
        temporary = args.out_dir / (name + ".tmp")
        train.save_checkpoint_impl(filename=temporary, model=current["model"],
                                   model_avg=current.get("model_avg"),
                                   params=current["params"], optimizer=current["optimizer"],
                                   scheduler=current["scheduler"], sampler=current["train_dl"].sampler,
                                   scaler=current["scaler"], rank=0)
        temporary.replace(args.out_dir / name)

    def assess():
        model, params, sp = current["model"], current["params"], current["sp"]
        # Keep data-order and augmentation random states intact around observations.
        row = {"step": params.batch_idx_train, "epoch": params.cur_epoch,
               "elapsed_seconds": time.monotonic() - started,
               "train": controls(torch, decode, params, model, sp, train_batch)}
        if not overfit:
            row["dev_clean_subset"] = controls(torch, decode, params, model, sp, dev_batch)
        selected = row["train"] if overfit else row["dev_clean_subset"]
        wer = selected["real"]["wer_percent"]
        state["last_evaluation"] = row
        if state["best_wer"] is None or wer < state["best_wer"]:
            state["best_wer"] = wer
            save("best-probe-wer.pt")  # Exact observed weights, not epoch-end weights.
        passed = gate(selected["real"], selected["zero"], selected["same_as_real"], selected["count"], target)
        emit(args.out_dir, "EVAL", row)
        save("last.pt")
        atomic_json(args.out_dir / "result.json", state)
        return passed

    def after_step():
        params = current["params"]
        state["step"] = params.batch_idx_train
        step = params.batch_idx_train
        at_budget = args.max_steps is not None and step >= args.max_steps
        learning_check = args.action == "train" and step == 12000
        if step % args.eval_every == 0 or at_budget or learning_check:
            passed = assess()
            if learning_check and not passed:
                state["status"] = "needs_review"
                raise DiagnosticStop("12000-step learning screen not met; checkpoint retained for review")
            if overfit and passed:
                state["status"] = "passed"
                raise DiagnosticStop("Fixed training examples learned with audio dependence")
            # Full-data short test must span the old ~10k-step failure window.
            if at_budget:
                state["status"] = "passed" if passed else "budget_exhausted"
                raise DiagnosticStop("Hard diagnostic step budget reached")

    def compute_loss(*positional, **kw):
        loss, info = raw_compute(*positional, **kw)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Diagnostic stopped: nonfinite loss")
        return loss, info

    def one_epoch(**kw):
        nonlocal initially_assessed
        current.update(kw)
        params, optimizer = kw["params"], kw["optimizer"]
        if not initially_assessed:
            if continuing:
                if params.batch_idx_train != args.resume_step:
                    raise ValueError("Upstream did not restore the requested global step")
                # The diagnostic's one-batch validation loss is not comparable
                # to full-dev loss. Start a new full-dev selection history.
                params.best_valid_loss, params.best_valid_epoch = float("inf"), -1
                train.set_batch_count(kw["model"], train.get_adjusted_batch_count(params))
                state["step"] = params.batch_idx_train
            assess()
            initially_assessed = True
        original_step = optimizer.step

        def checked_step(*positional, **keywords):
            step = params.batch_idx_train
            if step == 1 or step % args.grad_every == 0:
                stats = gradient_stats(torch, kw["model"])
                emit(args.out_dir, "GRAD", {"step": step, **stats})
                if (not stats["finite"] or stats["norm64"] is None
                        or stats["norm64"] > args.max_grad_norm or stats["fp32_square_overflows"]):
                    raise RuntimeError("Diagnostic stopped before optimizer update: gradient guard")
            return original_step(*positional, **keywords)

        optimizer.step = checked_step
        kw["train_dl"] = ObservedLoader(kw["train_dl"], after_step, train_batch if overfit else None)
        # Upstream always validates at batch_idx=0, even with a huge interval.
        # Keep that call cheap and deterministic rather than traversing full dev.
        if not full_training:
            kw["valid_dl"] = [dev_batch]
        try:
            return raw_epoch(**kw)
        finally:
            optimizer.step = original_step

    def validation(params, model, sp, valid_dl, world_size=1):
        previous = params.best_valid_loss
        info = raw_validation(params, model, sp, valid_dl, world_size)
        value = info["loss"] / info["frames"]
        improved = params.best_valid_loss < previous
        if improved:
            save("best-valid-exact.pt")
        emit(args.out_dir, "VALID", {"step": params.batch_idx_train,
             "epoch": params.cur_epoch, "full_dev_loss": value, "improved": improved})
        return info

    train.get_params, train.train_one_epoch, train.compute_loss = get_params, one_epoch, compute_loss
    if full_training:
        train.compute_validation_loss = validation
    if continuing:
        # Same model/batch already ran on this GPU. Do not let another sampler
        # scan disturb the restored mid-epoch sampling progress.
        train.scan_pessimistic_batches_for_oom = lambda **kw: None
    parser = train.get_parser()
    train.LibriSpeechAsrDataModule.add_arguments(parser)
    official_args = parser.parse_args(upstream_arguments(args))
    # upstream main() performs this conversion before calling run().
    official_args.exp_dir = Path(official_args.exp_dir)
    atomic_json(args.out_dir / "official_arguments.json", {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(official_args).items()})
    try:
        fix_random_seed(args.seed)
        train.run(rank=0, world_size=1, args=official_args)
    except DiagnosticStop as error:
        state["reason"] = str(error)
    except Exception as error:
        state["status"], state["reason"] = "failed", repr(error)
        if current:
            state["step"] = current["params"].batch_idx_train
            save("last.pt")
        atomic_json(args.out_dir / "result.json", state)
        raise
    else:
        if current and state.get("last_evaluation", {}).get("step") != current["params"].batch_idx_train:
            state["step"] = current["params"].batch_idx_train
            assess()
        state["status"], state["reason"] = "complete", "Target epochs completed"
    finally:
        train.get_params, train.train_one_epoch, train.compute_loss = raw_get_params, raw_epoch, raw_compute
        if full_training:
            train.compute_validation_loss = raw_validation
        if continuing:
            train.scan_pessimistic_batches_for_oom = raw_scan
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sweep", "overfit", "short", "continue", "train"))
    parser.add_argument("--variant", choices=("original", "anonymized"), default="original")
    parser.add_argument("--icefall", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory; existing results are never overwritten")
    parser.add_argument("--exp-dir", type=Path, help="Existing paired experiments, required for sweep")
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 5, 11, 30])
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--dev-limit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", type=Path, help="Official mid-epoch checkpoint from a short/continued run")
    parser.add_argument("--num-epochs", type=int, default=30, help="Total epoch target including completed training")
    parser.add_argument("--base-lr", type=float)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--grad-every", type=int, default=50)
    parser.add_argument("--max-grad-norm", type=float, default=1e10,
                        help="Raw norm64 guard, not gradient clipping; diagnostic heuristic")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.action == "sweep" and args.exp_dir is None:
        parser.error("sweep requires --exp-dir")
    if (args.action == "continue") != (args.resume is not None):
        parser.error("continue requires --resume; other actions start fresh")
    if min(args.limit, args.dev_limit) < 2 or args.seed < 0 or min(args.epochs) < 1:
        parser.error("Need at least two probe examples and a nonnegative seed")
    args.base_lr = args.base_lr if args.base_lr is not None else (0.005 if args.action == "overfit" else 0.015)
    if args.action not in ("continue", "train") and args.max_steps is None:
        args.max_steps = 800 if args.action == "overfit" else 12000
    args.eval_every = args.eval_every if args.eval_every is not None else (100 if args.action == "overfit" else 1000)
    if min(args.eval_every, args.grad_every, args.num_epochs) < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Step limits/intervals must be positive")
    if not all(math.isfinite(v) and v > 0 for v in (args.base_lr, args.max_grad_norm)):
        parser.error("Learning rate and gradient guard must be positive and finite")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(icefall_revision=ICEFALL_REVISION, script_sha256=digest_file(Path(__file__)),
                  bpe_sha256=digest_file(args.data_dir / "lang_bpe_500/bpe.model"))
    atomic_json(args.out_dir / "diagnostic.json", config)
    runtime = load_runtime(args.icefall)
    import importlib.metadata
    atomic_json(args.out_dir / "runtime.json", {
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchaudio", "k2", "lhotse", "lilcom", "sentencepiece")},
        "data_config_sha256": digest_file(args.data_dir / "data.json"),
        "probe_sha256": digest_file(Path(__file__).with_name("probe_f3va_asr.py")),
        "device": runtime[0].cuda.get_device_name(0)})
    if args.resume is not None:
        stage_resume(args, runtime[0])
    result = sweep(args, runtime) if args.action == "sweep" else bounded_train(args, runtime)
    atomic_json(args.out_dir / "result.json", result)
    print("RESULT " + json.dumps(result, allow_nan=False), flush=True)
    print(f"Results: {args.out_dir}", flush=True)
    if result["status"] not in ("passed", "complete"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

