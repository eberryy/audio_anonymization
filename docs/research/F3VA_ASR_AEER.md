# Acoustic privacy of the LibriSpeech-100 ASR training data

The ASR WER experiment measures utility after training a Zipformer on anonymous
audio. This separate experiment measures acoustic identity leakage in that
training audio, using the same pinned ECAPA-TDNN as the earlier Table IV tests.
It does not probe Zipformer embeddings and does not train or modify ASR models.

Run from the submission repository root.

```bash
CUDA_VISIBLE_DEVICES=2 bash research/scripts/run_f3va_asr_aeer.sh
```

Defaults use the original F3-VA environment, original LibriSpeech train-clean-100
audio, and existing `datasets/asr100-anonymized/wav` export. No anonymous audio,
Fbank, ASR model, or corpus archive is regenerated/downloaded. Export completion,
selection identities and original/probe WAV durations are checked before scoring.

## Explicit protocol

- Scope: the complete original train-clean-100 selection (28,539 utterances,
  251 speakers) and its existing anonymous counterpart.
- Original candidate utterances must be mono 16 kHz and 5--15 seconds long.
- A speaker needs at least three eligible utterances. Excluded speakers are
  listed in `protocol.json`; they are not silently counted as evaluated.
- With seed 2026, choose two distinct probes per eligible speaker.
- Compute one **original** enrollment template per speaker, averaging normalized
  ECAPA embeddings of **all remaining eligible original utterances**, then
  normalizing the template. Every probe utterance is excluded from enrollment.
- Each template has two same-speaker target trials, one male different-speaker
  impostor, and one female different-speaker impostor. Impostor speaker selection
  is uniform within gender, followed by uniform selection of one of their probes.
- Score exactly the same trial list twice: original enrollment vs original probe,
  and original enrollment vs anonymous version of that same probe ID.
- Cosine similarity is the score. EER uses the existing grouped-score FAR/FRR
  crossing interpolation; ties are processed together.
- If every speaker qualifies, this produces **1004 trials: 502 target and 502
  nontarget**, using 502 distinct probes.

This is an explicitly reconstructed **100h** protocol inspired by Table III.
The paper's training-corpus trials were on LibriSpeech-960, and its exact trial
list is unavailable. This result is not the earlier test-clean/test-other A-EER,
nor a reproduction of the paper's exact trial list or five-inference-seed mean.
The anonymous export is the single already generated realization used for ASR.

## Model reuse and interruption recovery

The model is `speechbrain/spkrec-ecapa-voxceleb`, revision
`0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`. The script searches existing complete
snapshots under `ROOT/cache`, `ROOT/models`, standard HF cache and HF cache
environment overrides. Hugging Face offline mode avoids a new API handshake.
If discovery fails, pass the **HF cache root** used in earlier A-EER evaluations:

```bash
bash research/scripts/run_f3va_asr_aeer.sh --cache-dir /path/to/existing/hf-cache
```

Normalized FP32 embeddings persist in
`ROOT/cache/asr100-aeer-ecapa-v1.sqlite3`. Cache keys include model revision,
runtime versions, embedder code identity, and audio path/size/mtime. Batches of
100 new vectors are committed. Rerunning reuses completed embeddings even if
the prior process was interrupted. All eligible original enrollment recordings
must be embedded, so this takes longer than a small test-clean trial run.

The wrapper creates `ROOT/runs/asr100-aeer.XXXXXX` containing:

- `a-eer.log`: progress and final summary.
- `eval/protocol.json`: enrollment/probe IDs, excluded speakers, and fixed trials.
- `eval/config.json`: original/export/model fingerprints and protocol settings.
- `eval/a-eer.json`: original/anonymous A-EER, all paired trial scores and provenance.

To reuse the same output directory after interruption, set `ASR_AEER_OUT` to the
printed parent directory. Changed input fingerprints require a new output
directory; the persistent embedding database can still be reused.

No `original_speaker` column is produced: that reconstruction was not exported
for the downstream ASR training corpus. C-EER is a separate text-based assessment
and is not computed here.
