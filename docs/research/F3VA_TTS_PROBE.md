# TTS checkpoint generation diagnostic

Run this before committing to the full 315,560-update training budget. A decreasing
CFM validation loss does not establish speech intelligibility.

The original and anonymized models are trained separately from random weights on
the paired LibriTTS train-clean-100 subset. This check supports either model and
never modifies its training configuration, optimizer, LR schedule or checkpoint.

```bash
cd ~/src/audio_anonymization
CUDA_VISIBLE_DEVICES=1 TTS_VARIANT=original TTS_EXPECTED_UPDATE=10000 \
  bash research/scripts/run_f3va_tts_probe.sh
```

The runner prints a new directory under `$ROOT/runs/tts100-probe-original.*`.
It uses the existing `f3va-tts` Python for generation, releases that process and
GPU memory, then uses `f3va` Python with the existing local Whisper large-v3 for WER.
The default `HF_HOME=$ROOT/cache/seca-hf` must contain the pinned Vocos `e7e2fcf`
already used during TTS data export. Everything runs offline. If necessary, warm
that cache using the existing `research/scripts/run_f3va_tts.sh vocos` stage first.

`model_last.pt` is the default checkpoint: stopping inside its save hook can happen
before a same-update numbered checkpoint is written. `TTS_EXPECTED_UPDATE` rejects
an accidentally newer checkpoint. `TTS_CHECKPOINT` can explicitly select a saved
file; its sibling `config.json` must be the matching training configuration.
The model is reconstructed from that architecture/mel config and the verified
custom character vocabulary, then strictly loads only EMA weights. The training
lock is held while identifying/loading the checkpoint; pause training first.

The 16 default pairs come from the pinned official F5-TTS
`data/librispeech_pc_test_clean_cross_sentence.lst`, using existing LibriSpeech
test-clean audio. Selection uses a fixed seed and gives different speakers
priority. Prompt and target are different utterances from the same held-out
speaker. Exact punctuation/case are retained. Unseen punctuation maps to the
official tokenizer's space/unknown index and is recorded; unseen letters/digits
abort rather than quietly changing the test texts. Training-speaker overlap is
rejected. The list, selected sources, training config, checkpoint, vocabulary
and vocoder identities are recorded.

Generation follows official char-tokenized evaluation preprocessing: reference
RMS target 0.1, 24 kHz, prompt/text byte-ratio duration at speed 1, Euler, 32 steps,
CFG 2, sway -1, seed 2026. Ground-truth target audio/duration is not given to the
generator. The prompt mel is removed before Vocos synthesis; `wav/*.wav` contains
only the requested new sentence. This diagnostic uses FP32 inference explicitly.

Outputs:

- `config.json`: checkpoint update/SHA, architecture, fixed pairs and settings.
- `generated.json`: generated WAV hashes, lengths and timings.
- `wav/*.wav`: the 16 generated target utterances, for listening.
- `wer-robust.json`: paired real-target/generated WER and per-utterance transcripts.
- `generate.log`, `score.log`: persistent logs.

Scoring reuses this project's OpenAI Whisper robust beam/fallback decoder and
English normalizer with the same per-utterance ASR seed for both conditions.
It scores **only the generated sentence**, without supplying its target text to
Whisper. Inspect individual transcripts and listen to the WAVs as well as reading
aggregate WER. Whisper can still hallucinate; robust decoding reduces the earlier
repetition failure, but does not guarantee its absence.

This is a generation sanity check, **not a formal Table III result**. Official
F5-TTS evaluation uses faster-whisper and a different normalization procedure;
this small check reports neither SECS nor UTMOS. Do not tune checkpoint selection
repeatedly against these test examples. Keep dev CFM for training monitoring and
reserve the full held-out protocol for final evaluation.

After a scoring-only interruption, reuse the printed directory:

```bash
CUDA_VISIBLE_DEVICES=1 \
TTS_PROBE_DIR=/data/liaolinghan/audio_anonymization/runs/tts100-probe-original.XXXXXX \
  bash research/scripts/run_f3va_tts_probe.sh score
```

Rerunning `all` into the same directory must use the identical checkpoint and
settings. It regenerates the same 16 samples; it does not change the cohort or
silently reuse old WAVs from another checkpoint.
