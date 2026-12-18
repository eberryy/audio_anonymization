# Full fixed-list TTS evaluation: all four existing 200k models

The pinned official F5-TTS list
`data/librispeech_pc_test_clean_cross_sentence.lst` has **1,127 pairs and 39 speakers**.
The evaluator uses every pair. It does not sample another 16-example probe or
change the original prompt, target text, test speaker or reference recording.

| Condition | 200k EMA checkpoint | Prepared training data |
| --- | --- | --- |
| Original | `runs/tts100-f5-small/original/model_last.pt` | `datasets/tts100-f5` |
| F3-VA | `runs/tts100-f5-small/anonymized/model_last.pt` | `datasets/tts100-f5` |
| SECA | `runs/tts100-seca-f5-small/anonymized/model_last.pt` | `datasets/tts100-seca-f5` |
| F3-VA → SECA | `runs/tts100-f3va-seca-f5-small/anonymized/model_last.pt` | `datasets/tts100-f3va-seca-f5` |

Paths are relative to `/data/liaolinghan/audio_anonymization`. All checkpoints
must actually contain update 200000 and the original full EMA/training state.
Preflight checks all four before GPU generation: recipe revision and clean source,
character vocabulary, baseline data fingerprints, treatment condition names,
identical training cohort/order and matching schedule/architecture settings.

## Pipeline

```bash
cd ~/src/audio_anonymization
export ROOT=/data/liaolinghan/audio_anonymization
export CUDA_VISIBLE_DEVICES=1
bash research/scripts/run_tts_full.sh all
```

Run inside tmux. The pipeline uses one GPU sequentially:

1. Validate/fingerprint the four checkpoints and complete official test list.
2. Generate all target continuations using the existing EMA inference:
   FP32, Euler 32, CFG 2, sway −1, seed 2026, original prompt RMS target 0.1,
   prompt-derived duration (no target length), pinned Vocos, reference prefix removed.
3. Score full-test WER using the same local Whisper large-v3, robust decoding and
   English normalization as the previous probe. Real reference recordings are
   transcribed once and shared by all four conditions.
4. Score all four conditions and real target recordings using the already prepared
   official WavLM SECS model and existing UTMOS22 model. No new asset downloads.
5. Write aggregate metrics and per-utterance paired error comparisons.

The existing 16 generated samples in each reported probe are reused **only**
when checkpoint hash, entire training config, inference settings, official-list
hash, Vocos hashes, selected prompt/target identities and WAV hashes all match.
The remaining 1,111 targets per condition are then generated. No prior waveform
or small-probe report is overwritten. A missing old preview simply causes all
1,127 targets for that model to be generated; a changed/incompatible preview stops
the run instead of silently mixing settings.

## Resume

Every successful generated WAV is atomically written and added to a JSONL journal.
An interrupted journal tail is recovered; missing or hash-mismatched audio alone
is regenerated. A final generation manifest is written only after the complete
cohort validates. Original/F3-VA/SECA/combined data and TTS training source are read only.

Whisper and UTMOS use per-audio SQLite caches with model/settings and audio-content
hashes. WavLM reuses the speaker-embedding cache from prior SECS evaluation. Metric
reports are tied to both the full plan and exact generation-manifest hashes;
regenerating different audio invalidates older scores.

Rerun `bash research/scripts/run_tts_full.sh all` after interruption, or use individual stages:
`plan`, `generate`, `wer`, `secs`, `utmos`, `summary`. The wrapper refuses a second
pipeline on the same output directory. Checkpoint changes require restoring the
intended 200k model or using a new evaluation configuration/directory.

Default output: `$ROOT/runs/tts100-full-eval-200k`.

| File | Purpose |
| --- | --- |
| `summary.json`, `summary.md` | Four trained models + real recordings, WER/SECS/UTMOS |
| `per-utterance.csv` | Reference word count and all five error counts per utterance |
| `paired-differences.json` | Six pairwise WER differences, wins/ties/losses, speaker-cluster bootstrap intervals |
| `CONDITION/generated.json` | Exact completed full-list audio manifest |
| `CONDITION/generation-progress.jsonl` | Recoverable per-audio generation journal |
| `CONDITION/wer.json` | Full normalized references, hypotheses and errors |
| `secs.json`, `utmos.json` | Full-list per-audio scores and model identities |
| `logs/` | Persistent stage logs |

The paired analysis resamples the 39 speakers, keeping each speaker's utterances
together, with 10,000 bootstrap replicates and seed 2026. Reported 95% intervals
are unadjusted exploratory comparisons across six model pairs. They describe test
sampling uncertainty for these particular checkpoints; they do not establish
variation across independently retrained models or synthesis seeds.

## Scope

Training-corpus A-EER/C-EER does not depend on the held-out TTS test-list size.
Existing original/F3-VA privacy reports remain valid and are not recomputed here.
This command does not create SECA/combined training privacy values that have not
yet been evaluated. It expands **utility evaluation** to the complete standard
test list; training remains the existing selected LibriTTS-100 subset and one
inference seed, rather than the paper's full-554h/five-seed experiment.

Overrides: `TTS_FULL_OUT`, `F5`, `TTS_EVAL_AUDIO`, `TTS_SECS_ASSETS`,
`UTMOS_HUB_DIR`, `WHISPER_MODEL`. Optional `TTS_FULL_MODELS` points to a JSON object
with exactly the four condition keys above; each value contains absolute `data`,
`checkpoint`, `preview` paths and the `slot` (`original` for Original, otherwise
`anonymized`). This supports an explicitly saved 200k checkpoint if model_last
has subsequently advanced, without selecting another training step by accident.

Validation is CPU-only: cohort/model routing, preview reuse safeguards, partial
resume decisions, shared reference caching, paired report assembly and bootstrap
direction/protocol. CUDA generation and full inference are executed on the server.
