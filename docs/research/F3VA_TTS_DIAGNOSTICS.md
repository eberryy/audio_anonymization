# Diagnose unclear early TTS generation

Use this while training is paused. It loads the existing checkpoint and makes no
optimizer updates. Default: physical GPU1, the original model's update 10,000,
two fixed 4–8 second training utterances and two fixed development utterances.
Both groups use **original** audio for this original-model diagnostic.

```bash
CUDA_VISIBLE_DEVICES=1 bash research/scripts/run_f3va_tts_diagnostics.sh
```

The script uses the pinned official F5-TTS source, the checkpoint's recorded
architecture/custom vocabulary, and cached Vocos e7e2fcf. No models or audio are
downloaded. Training and data preparation scripts are not changed.

The new directory printed under `$ROOT/runs/tts100-diagnostic.*` contains:

- `diagnostic.json`: checkpoint identity, source identities, model settings,
  fixed utterances, audio statistics, correct/shuffled-text prediction controls.
- `wav/*-original.wav`: original source waveform.
- `wav/*-vocos.wav`: original mel passed directly through Vocos, without the TTS transformer.
- `wav/*-ema-inpaint.wav`, `wav/*-online-inpaint.wav`: same-utterance suffix generation
  with EMA and current weights respectively. The **first 40% of mel is real**;
  the remainder must be generated from the full utterance transcript.
- `wer-robust.json`: all four conditions recognized in one Whisper process,
  with separate training/development summaries. Includes per-utterance hypotheses.
- `generate.log`, `score.log`.

Interpret the controls together with listening:

| Observation | What it suggests / next check |
| --- | --- |
| Original clear, Vocos roundtrip unclear | Investigate mel/vocoder compatibility or signal handling before more training. |
| Vocos clear, EMA unclear, online substantially clearer | Investigate EMA state and averaging; the current model may be ahead of its EMA. |
| Training suffixes clear, held-out suffixes unclear | Investigate generalization; four utterances cannot establish its overall extent. |
| Both weights give unclear train/dev suffixes | Text-to-audio generation has not passed this easier task. This alone cannot distinguish undertraining from a training defect. |
| Correct and shuffled text give nearly identical predictions/losses across the probes | Weak observable use of text in these conditions; inspect text learning before committing to long training. |
| Correct text performs better than shuffled text | Evidence the network uses text here, not proof that alignment or intelligibility is adequate. |

Text controls hold audio conditioning, noise and timestep fixed and disable CFG
condition dropout. They compare suffix flow MSE at t=0.2/0.5/0.8. Shuffling keeps
the same characters and length, but deliberately destroys the linguistic order;
it is a diagnostic perturbation, not a natural speech evaluation protocol.
`prediction_relative_change` is the correct/shuffled prediction RMS difference
divided by the correct prediction RMS. There is no hard pass threshold.

Suffix generation uses the exact source mel length, a 40% prefix, Euler, 32 steps,
CFG=2, sway=-1, and FP32. Ground-truth length and a copied prefix make this an
**easier inpainting diagnostic**, not the held-out cross-sentence TTS evaluation.
Its whole-utterance WER benefits from the copied prefix; do not report it as a
Table III result. Whisper may still hallucinate over unclear generated audio.

If scoring is interrupted, reuse the printed directory:

```bash
CUDA_VISIBLE_DEVICES=1 \
TTS_DIAGNOSTIC_DIR=/data/liaolinghan/audio_anonymization/runs/tts100-diagnostic.XXXXXX \
  bash research/scripts/run_f3va_tts_diagnostics.sh score
```

Generation requires a fresh output directory to preserve previous diagnostic
results. To inspect another checkpoint, set `TTS_CHECKPOINT` and
`TTS_EXPECTED_UPDATE` together. Changing this diagnostic never changes the
existing training schedule or its resume configuration.
