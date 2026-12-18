# Bounded Zipformer diagnostics

These diagnostics investigate the failed LibriSpeech-100 ASR runs. They do not
produce final Table III results or modify the existing data/experiments.

Run `bash research/scripts/run_f3va_asr_diagnostics.sh all` from the submission repository root. The wrapper creates a new `runs/asr100-diagnostics.XXXXXX`
directory and prints its location, including on failure. It defaults to physical
GPU 2 and the existing `f3va-asr` environment. `ROOT`, `ASR_PY`, `ICE`, and
`ASR_AUDIT_EXP` can override their usual locations.

The `all` action runs these stages sequentially:

| Stage | Configuration | Output / stopping rule |
| --- | --- | --- |
| `sweep` | Both old FP32 .035 experiments; epochs 1, 2, 5, 11, 30; identical 8 native-speed training cuts per variant | Real/zero beam-4 WER, complete hypotheses, raw FP64 gradient norms and largest modules. Missing epochs are explicitly skipped, never replaced with another file. |
| `overfit` | Fresh default Zipformer2; FP32; 8 fixed original cuts; no SpecAugment, speed changes, or MUSAN; ScaledAdam/Eden; LR .005 | Evaluate every 100 updates; at most 800. Stop early only if training WER <=5%, zero-input WER is >=20 points worse, and at most half the hypotheses are unchanged by zero input. |
| `short` | Fresh original-100h training; FP32; batch-duration 200; LR .015; other training defaults match the previous run, including SpecAugment and the three-speed manifest | Evaluate the same 8 training and 64 dev-clean cuts every 1000 updates; hard stop at 12000, beyond the prior approximately 10000-update failure window. |

If overfit fails its screen or exhausts its budget, `all` **does not launch short**.
Not passing 800 updates is an inconclusive bounded learning check, not proof that
the pipeline is broken. Its very small batch/LR does not establish the correct
full-data learning rate.

The short screen passes only at its final budget, with dev-subset WER <=40%, a
>=20-point real/zero WER gap, and at most half identical hypotheses. These are
explicit diagnostic heuristics. The dev subset is deterministic and small; a
pass does not authorize or automatically launch a full 30-epoch experiment.
Review its trajectory and the sweep before deciding the next experiment. There
is no matched fresh .035 arm in this script; comparison with historical .035
runs narrows the hypothesis but does not prove learning-rate causality.

Training still calls the pinned official `train.run` / `train_one_epoch`, loss,
ScaledAdam and Eden. The wrapper observes completed batches and enforces a hard
step budget. It replaces full-dev loss traversals with one fixed small dev batch;
the full-data short run's training data order, model architecture, and loss are
unchanged. Observation preserves Python/NumPy/CPU/CUDA RNG states. Dev decoding is
split into batches of at most 8 to bound GPU memory. No upstream files are edited.

Every 50 updates, before ScaledAdam's own clipping, raw gradient norms are checked
in FP64. Nonfinite loss/gradient, FP32 square-sum overflow, or raw norm >1e10 stops
the diagnostic. The 1e10 cap is a conservative diagnostic heuristic, not a
mathematical stability boundary or a new gradient clipping rule. It can be
overridden explicitly using `--max-grad-norm` for an individual stage.

Each stage writes:

- `diagnostic.json`, `runtime.json`: arguments, source/tokenizer/data fingerprints,
  dependency versions, and GPU model.
- `metrics.jsonl`: `SWEEP`, `EVAL`, and `GRAD` records, including per-utterance refs
  and hypotheses. `result.json` contains status, best/last probe results, and stop reason.
- Training stages also write exact observed `best-probe-wer.pt` and `last.pt`
  weights, plus the usual official periodic/epoch files. These diagnostic
  checkpoints are not wired into the production resume/decode wrapper.
- Sibling `sweep.log`, `overfit.log`, `short.log` capture stdout and stderr.

Stages can be run individually, each into a new result directory:

```bash
bash research/scripts/run_f3va_asr_diagnostics.sh sweep
bash research/scripts/run_f3va_asr_diagnostics.sh overfit --max-steps 800
bash research/scripts/run_f3va_asr_diagnostics.sh short --base-lr 0.015 --max-steps 12000
```

The `overfit` and `short` stages always start fresh. They do not resume old failed
weights, overwrite old checkpoints, rebuild features, or rerun anonymization.

## Continue the healthy original-data run

After a successful short run, continue from its official periodic checkpoint:

```bash
bash research/scripts/run_f3va_asr_diagnostics.sh continue \
  --resume /path/to/the/successful/short/checkpoint-12000.pt \
  --num-epochs 30 --base-lr 0.015
```

This creates a new `runs/asr100-continued.XXXXXX/continue` experiment, preserving
the short run. The target is **30 total epochs**, including prior training.
There is no default 12000-step cap for `continue`. Optional `--max-steps N` means
an absolute global-step cap, including updates already completed.

The source is copied into the new directory under the filename required by the
official `--start-batch` loader. The official loader restores model, averaged
model, ScaledAdam moments/norm history, Eden position, scaler and sampler state.
Use `checkpoint-12000.pt`, which includes the averaged model, rather than the
original short run's diagnostic `last.pt`, which omitted the averaged model.
Tokenizer/data fingerprints, package versions, precision, LR and batch setup are
checked before creating the GPU model. These checks fail rather than silently
falling back to fresh training or weight-only initialization.

This follows upstream mid-epoch resume semantics. The original checkpoint did
not store all process RNG or prefetched worker batches, so a bit-for-bit match
to uninterrupted training is not promised. A redundant OOM sampler scan is
disabled when resuming the already tested model/batch combination.

Continuation keeps the 1000-update train/dev WER probes and gradient guard, and
restores official full original dev-clean + dev-other loss validation. Full-dev
loss selection starts a fresh history because the short run validated loss on
one small batch. `best-valid-exact.pt` saves the precise weights at an improved
full-dev validation, while `best-probe-wer.pt` tracks the small WER subset. Final
evaluation should use the full-dev selection and report full test-set WER.
`last.pt`, official periodic and epoch checkpoints remain available as well.

`resume.json` records the source hash, epoch, step, and restored state categories.
The first `EVAL` is performed at the restored global step before any new update.
At normal completion `result.json` has `status=complete`. To recover from a later
interruption, use the latest official `checkpoint-N.pt` in the continuation
directory as a new `--resume` source; this creates another separate experiment.

Local verification covers parser compatibility against the actual pinned
upstream source, bounded iteration, exact-step checkpoint selection, stage gates,
and existing preparation/probe regression tests. CUDA execution requires the
server; no successful GPU result is implied by these local checks.

## Train the anonymous-data comparison

After evaluating the healthy original model on complete original test-clean and
test-other, train an independent ASR model from random initialization:

```bash
bash research/scripts/run_f3va_asr_diagnostics.sh train-anonymized \
  --base-lr 0.015 --num-epochs 30 --eval-every 1000
```

This uses the existing `asr100-zipformer/anonymized` three-speed training manifest,
the same shared tokenizer, default Zipformer2 architecture, seed 2026, FP32,
ScaledAdam/Eden, batch-duration 200, and 30-epoch target. No original ASR weights
are loaded and no anonymous audio or Fbank is regenerated. The training probe
uses anonymous training audio; dev probes and full dev loss use original audio,
matching the original model's evaluation domain and selection rule.

The output is a new `runs/asr100-anonymized.XXXXXX/train` experiment, with the
usual WER/gradient monitoring and `best-valid-exact.pt` selection. Fresh full
training has no default diagnostic step cap. At update 12000 it checks the same
small-dev learning screen as the original short run (WER <=40%, real/zero gap
>=20 points, no more than half identical hypotheses). If the screen is not met,
it stops with `status=needs_review`, retaining the periodic checkpoint. Passing
continues automatically to the epoch target. This is a diagnostic heuristic,
not a claim that a paused run cannot eventually learn. To resume it later, use `continue
--variant anonymized --resume /path/to/train/checkpoint-N.pt`; checkpoints from
the other training variant are rejected.

