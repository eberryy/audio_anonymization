"""Replay one saved icefall batch without optimizer updates or training-state writes."""

import argparse
import importlib.util
import json
import math
import sys
import traceback
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from prepare_f3va_asr import recipe_root


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def emit(value):
    print(json.dumps(json_safe(value), allow_nan=False), flush=True)


def replay_state(model, saved_state, fresh):
    if fresh:
        return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(saved_state, strict=True)
    return saved_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icefall", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fresh", action="store_true",
                        help="Use fresh random weights; retain saved configuration, batch and schedule position")
    args = parser.parse_args()
    recipe = recipe_root(args.icefall.resolve())
    sys.path[:0] = [str(recipe / "zipformer"), str(recipe), str(args.icefall.resolve())]

    import torch
    import sentencepiece as spm
    import scaling
    from lhotse.utils import fix_random_seed

    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for saved-batch replay")
    spec = importlib.util.spec_from_file_location("f3va_diagnostic_train", recipe / "zipformer/train.py")
    train = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = train
    spec.loader.exec_module(train)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    batch = torch.load(args.batch, map_location="cpu", weights_only=False)
    params = train.get_params()
    params.update(vars(train.get_parser().parse_args([])))
    reserved = {"model", "model_avg", "optimizer", "scheduler", "sampler", "grad_scaler"}
    params.update({k: v for k, v in checkpoint.items() if k not in reserved})
    norms = []
    for state in (checkpoint.get("optimizer") or {}).get("state", {}).values():
        if "model_norms" in state:
            x = state["model_norms"].double()
            norms.append({"count": x.numel(), "nonfinite": int((~torch.isfinite(x)).sum()),
                          "median": float(x.median())})
    state = checkpoint["model"]
    embed = []
    for name, x in state.items():
        if name.startswith("encoder_embed.") and x.is_floating_point():
            embed.append({"name": name, "rms64": float(x.double().square().mean().sqrt()),
                          "max_abs": float(x.abs().max()), "finite": bool(torch.isfinite(x).all())})
    emit({"checkpoint": str(args.checkpoint), "batch": str(args.batch),
          "epoch": params.get("cur_epoch"), "global_batch": params.get("batch_idx_train"),
          "optimizer_norm_history": norms, "encoder_embed_weights": embed,
          "weights_to_replay": "fresh" if args.fresh else "checkpoint",
          "note": "Saved batch and weights; fixed diagnostic seed, not the original RNG state. No optimizer step."})
    sp = spm.SentencePieceProcessor(model_file=str(params.bpe_model))
    # Drop optimizer/averaged tensors before allocating the GPU model.
    del checkpoint
    features = batch["inputs"]
    emit({"input_shape": list(features.shape), "input_finite": bool(torch.isfinite(features).all()),
          "input_min": float(features.min()), "input_max": float(features.max())})
    fix_random_seed(args.seed)
    model = train.get_model(params).cuda()
    state = replay_state(model, state, args.fresh)
    train.set_batch_count(model, train.get_adjusted_batch_count(params))

    for precision, bypass in (("fp32", False), ("bf16", False), ("fp32", True), ("bf16", True)):
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            emit({"precision": precision, "skipped": "BF16 not supported"})
            continue
        fix_random_seed(args.seed)
        model.load_state_dict(state, strict=True)
        model.train()
        model.zero_grad(set_to_none=True)
        # Whiten changes its probability during backward. Reset it for each trial.
        for module in model.modules():
            if isinstance(module, scaling.Whiten):
                module.prob = module.max_prob
        captured = []
        handles = []
        def make_hook(name):
            def hook(module, inputs, output):
                with torch.no_grad():
                    x = inputs[0].detach().double()
                    axis = module.channel_dim % x.ndim
                    shape = [1] * x.ndim
                    shape[axis] = module.bias.numel()
                    variance = (x - module.bias.detach().double().reshape(shape)).square().mean(dim=axis)
                    captured.append({"name": name, "min_mean_square64": float(variance.min()),
                                     "log_scale": float(module.log_scale.detach()),
                                     "input_finite": bool(torch.isfinite(x).all()),
                                     "output_finite": bool(torch.isfinite(output).all())})
            return hook
        for name, module in model.named_modules():
            if isinstance(module, scaling.BiasNorm):
                handles.append(module.register_forward_hook(make_hook(name)))
        label = {"precision": precision, "bypass_whiten_balancer": bypass, "fresh": args.fresh}
        emit({"starting_trial": label})
        try:
            with ExitStack() as stack:
                if bypass:
                    # Both modules are identities in forward, but modify backward.
                    for cls in (scaling.Whiten, scaling.Balancer):
                        stack.enter_context(patch.object(cls, "forward", lambda self, x: x))
                with torch.autocast("cuda", enabled=precision == "bf16", dtype=torch.bfloat16):
                    loss, info = train.compute_loss(params, model, sp, batch, is_training=True)
                loss.backward()  # Raw gradients: no GradScaler and no optimizer step.
            rows, sum64, nonfinite = [], 0.0, []
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                grad = parameter.grad.detach()
                good = bool(torch.isfinite(grad).all())
                norm64 = float(grad.double().square().sum().sqrt())
                sum64 += norm64 ** 2
                if not good:
                    nonfinite.append(name)
                rows.append({"name": name, "finite": good, "norm64": norm64,
                             "sumsq32_finite": bool(torch.isfinite(grad.float().square().sum())),
                             "max_abs": float(grad.abs().max()),
                             "param_rms64": float(parameter.detach().double().square().mean().sqrt())})
            rows.sort(key=lambda r: r["norm64"] if math.isfinite(r["norm64"]) else float("inf"), reverse=True)
            emit({**label, "loss_sum": float(loss.detach()), "grad_norm64": math.sqrt(sum64),
                  "nonfinite_gradients": nonfinite, "largest_gradients": rows[:12],
                  "bias_norms": captured})
            print("SUMMARY " + json.dumps(json_safe({**label, "loss": float(loss.detach()),
                  "grad_norm": math.sqrt(sum64), "nonfinite_count": len(nonfinite)}), allow_nan=False), flush=True)
            del loss, info
        except Exception:
            emit({**label, "error": traceback.format_exc(), "bias_norms": captured})
            print("SUMMARY " + json.dumps({**label, "error": traceback.format_exc()}), flush=True)
        finally:
            for handle in handles:
                handle.remove()
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
