# SECA and F3-VA → SECA downstream TTS

These two conditions extend the existing Original/F3-VA LibriTTS experiment.
They do not reuse LibriSpeech ASR training audio or labels. GPU1's F3-VA-only
training source, prepared dataset and experiment directory are unchanged.

| Setting | Value |
| --- | --- |
| Cohort | Existing `tts100-f5/selection.json`: 33,188 LibriTTS train-clean-100 utterances, about 53.7 h after the 0.4–30 s filter |
| SECA input | Original 24 kHz WAVs |
| Combined input | Existing `tts100-anonymized/wav` F3-VA WAVs; then SECA |
| Text | Corpus ground truth → Flair/WikiAnn entity edits; training targets are the edited text |
| Plan sharing | Identical replacements in the two conditions; separate forced alignment on each condition's actual input audio |
| Planning seed | 20261125, matching the ASR adapter |
| NER casing | Preserve LibriTTS's natural GT casing; do not apply the uppercase LibriSpeech sentence-case heuristic |
| Rendering | Teammate's pinned SECA source; pretrained F5 v1 Base editor, 32 steps, CFG 2, sway −1, seed 2026, local Vocos |
| Vocabulary | Exact existing TTS character vocabulary; incompatible replacement spellings are deterministically reselected within the same WikiAnn entity type and word count |
| No-edit disposition | Retain original or F3-VA input respectively; do not drop utterances; unresolved entities remain recorded in the plans |
| Audio length | Original frame count; only up to 40 ms of vocoder rounding is trimmed/padded; larger differences stop the pipeline |
| Downstream model | Existing unmodified `research/train_f3va_tts.py`, pinned F5 v1 Small, random initialization; no editor/original/F3-VA model weights initialize it |
| Training | One GPU per condition; BF16, seed 2026, LR 7.5e-5, 2000-update warmup, 6000 frames × accumulation 8, max 16 samples |
| Schedule | Same 686-epoch / 315,560-update LR target as the original experiment; pause at 200,000 updates by default |
| Validation | Shared unchanged original dev set; after training, same 16-example EMA probe on original held-out text/audio |

The 16-example probe is a convergence check, not the full Table III TTS result.
Keeping the same eligible IDs, exact lengths, vocabulary, random seed and batch
settings preserves the original sampler's 460 updates/epoch. Entity text changes
are intentional; labels must follow the edited audio. Neither downstream model
is pretrained, although the *dataset editor* uses pretrained F5 weights.

## Server start

Run from the submission repository root.

```bash
cd ~/src/audio_anonymization
export ROOT=/data/liaolinghan/audio_anonymization
bash research/scripts/start_seca_tts_parallel.sh
tmux attach -t tts-seca-prep
```

The detached `tts-seca-prep` session validates existing assets, runs planning on
GPU0, validates/reselects unsupported replacement spellings, then starts:

| Session | GPU | Prepared data | Checkpoint |
| --- | --- | --- | --- |
| `tts-seca` | 0 | `$ROOT/datasets/tts100-seca-f5` | `$ROOT/runs/tts100-seca-f5-small/anonymized/model_last.pt` |
| `tts-f3va-seca` | 2 | `$ROOT/datasets/tts100-f3va-seca-f5` | `$ROOT/runs/tts100-f3va-seca-f5-small/anonymized/model_last.pt` |

Detach with Ctrl-b, d. Attach with `tmux attach -t tts-seca` or
`tmux attach -t tts-f3va-seca`. Both sessions retain a shell after completion or
failure. The preparatory session also retains its shell. The launchers refuse
existing session names, so rerunning cannot start a duplicate of an active job.
Logs persist under `$ROOT/runs/seca-tts-logs`. Each final probe is under its own
experiment root as `probe-200000/wer-robust.json`.

No setup/download is performed: reuse the existing `f3va`, `f3va-seca` and
`f3va-tts` environments and cached assets. Runtime is offline. Planning uses the
same existing Flair model, WikiAnn Parquet and editor cache as ASR. Do not set
`F5` to `F5-TTS-seca`: downstream training uses `tools/F5-TTS`, while rendering
imports the separate editor revision from the SECA environment.

## Recovery / individual stages

After a server restart, rerun the launch command: cached plans, successful WAVs,
prepared Arrow files and each model's full training state are reused. No
completed rendering/training is deliberately repeated. A crash may lose work
after the last atomic checkpoint (normally at most 499 updates). If a tmux
session is still present, attach to its retained shell and restart only that job:

```bash
CUDA_VISIBLE_DEVICES=0 bash research/scripts/run_seca_tts.sh all-seca
# or, in the other session
CUDA_VISIBLE_DEVICES=2 bash research/scripts/run_seca_tts.sh all-f3va-seca
```

`research/scripts/run_seca_tts.sh` also exposes `inputs`, `plan`, `labels`,
`render-{seca,f3va-seca}`, `prepare-{seca,f3va-seca}`,
`train-{seca,f3va-seca}`, and `probe-{seca,f3va-seca}`. Render-only stages accept
`--limit N` for an explicitly requested smoke test; a partial render cannot be
prepared/trained. For `all-*`, use environment overrides rather than extra CLI
flags: `TTS_STOP_AFTER_UPDATES`, `SECA_TTS_WORK`, `SECA_TTS_BASE`,
`SECA_TTS_DATA_DIR`, `SECA_TTS_EXP_DIR`. The automatic launcher forwards ROOT and
the update budget; use the individual wrapper for custom paths/environments.

The prepared data follows the old trainer's `original`/`anonymized` storage
interface. `original` is a read-only link to the native original baseline;
`anonymized` contains **this condition's treated audio and edited labels**.
Actual condition names, plan hashes, audio identities, source revisions and
baseline fingerprint are recorded in `config.json`, `complete.json` and
`treatment.jsonl`. No original group is retrained by these commands.

Input/configuration changes fail rather than silently mixing experiments.
An interrupted journal tail is recovered, failed rows are retried, and labels
are sealed before GPU rendering. Do not edit plans in place after rendering.

Validation: CPU tests cover cohort/condition routing, unchanged baseline and
vocabulary, edited-label pairing, partial/truncated export rejection, sealed
label tampering, resume cache invalidation and compatibility with the unchanged
trainer's data validator. GPU editor/training must run on the server.
