# ASR numerical stability comparison

FP16 original training with base LR 0.045, 0.04 and 0.035 failed with
nonfinite gradients and grad_scale below 1e-5. Last reported positions:
epoch 1 batch 4950, epoch 2 batch 600, epoch 2 batch 1100.
These are per-epoch counters, not the same global batch.
Lowering LR delayed failure but did not resolve it.

The next comparison uses upstream BF16 AMP while keeping LR 0.035,
max-duration 200, model, seed and 30 epochs unchanged. BF16 has a wider
exponent range; this does not guarantee it fixes optimization instability.
Both paired runs must use identical precision. Use a new experiment directory.

First run:
    bash research/scripts/run_f3va_asr.sh audit --variant original

This reads all 85,617 stored training Fbank matrices and rejects unreadable
storage, invalid dimensions, NaN/Inf and incomplete manifests. It does not
rewrite or recompute features, inspect augmented inputs or model activations,
or exclude every possible data problem.

Then, with CUDA_VISIBLE_DEVICES=2:
    export ASR_EXP_DIR=/data/liaolinghan/audio_anonymization/runs/asr100-zipformer-bf16-lr0035
    export ASR_LOG_DIR=/data/liaolinghan/audio_anonymization/runs/asr100-logs-bf16-lr0035
    bash research/scripts/run_f3va_asr.sh train-original --base-lr 0.035 --precision bf16
    bash research/scripts/run_f3va_asr.sh train-anonymized --base-lr 0.035 --precision bf16
    bash research/scripts/run_f3va_asr.sh decode-original
    bash research/scripts/run_f3va_asr.sh decode-anonymized

Use set -euo pipefail when chaining commands so a failure stops the sequence.
Startup should report Using dtype=torch.bfloat16 and Use AMP=True.
The pinned upstream version also uses GradScaler for BF16; a grad_scale
field in the log does not mean it is using FP16. Upstream checks GPU support.

--precision accepts fp16 (default), bf16 and fp32. Configuration guards reject
precision changes on resume or mismatched paired runs. Existing FP16 configs
remain compatible. Decoding uses upstream default precision.
Old failed runs remain untouched; no bad-model checkpoint is loaded here.

Local checks cover BF16/FP16 flags, pairing/resume guards and feature-audit
failure paths. Full data auditing and GPU stability need server validation.
If failure persists, retain the logs/checkpoints and investigate the first
instability. Do not remove the gradient-scale exit guard.

Upstream:
https://github.com/k2-fsa/icefall/blob/ed16de9534d79252cac51f1729fdcee5699e9758/egs/librispeech/ASR/zipformer/train.py