# WER, A-EER and C-EER after SECA downstream ASR training

Run on GPU2 in tmux, independently of TTS on GPU1. No audio, Fbank or Zipformer is
regenerated or retrained by these commands.

```bash
cd ~/src/audio_anonymization
export ASR_TRAIN_DIR=/absolute/path/to/completed/asr100-f3va-seca.RUN/train
export SECA_ASR_EVAL_OUT=/data/liaolinghan/audio_anonymization/runs/asr100-f3va-seca-evaluation
CUDA_VISIBLE_DEVICES=2 bash research/scripts/run_seca_asr_eval.sh all
```

Use a new `SECA_ASR_EVAL_OUT` for a new training run/protocol. Keep that value to
resume interrupted stages. By default `SECA_EVAL_CONDITION=f3va_seca`; set it to
`seca` when evaluating a SECA-only Zipformer. The provided train directory is
validated against its recorded data directory, data hash and BPE hash.

Stages can also be run independently:

```bash
bash research/scripts/run_seca_asr_eval.sh wer
bash research/scripts/run_seca_asr_eval.sh aeer
bash research/scripts/run_seca_asr_eval.sh ceer
```

`ceer` performs content preparation, BERT asset preparation/training, actual-audio
Whisper readback and content verification. It does not need `ASR_TRAIN_DIR`.
It does require both completed `asr100-seca-work/seca` and `f3va_seca` render
manifests, plus the original and F3-VA audio used by this paired experiment.

## WER: downstream utility

The official pinned icefall decoder loads **best-valid-exact.pt**, the precise
weights at minimum full original dev loss. It is linked as `wer/epoch-1.pt` only
to use the upstream loader; epoch 1 is an alias, not the checkpoint's true epoch.
No fallback to last.pt, an epoch-end best-loss alias or averaged weights is used.
Beam search is modified_beam_search, beam 4, avg 1, averaged-model disabled.
Evaluation is the complete original test-clean and test-other with the same BPE
and original evaluation manifests used by the previous original/F3-VA models.

Native error/transcript files and WER summaries remain under `wer/`; `wer/wer.json`
records the source checkpoint SHA and both full-test WERs. This WER measures a
Zipformer trained on treated data; it is not Whisper WER of treated recordings.

## A-EER: acoustic privacy of training audio

The original 100h protocol and original-speaker enrollment templates are reused:
5–15 second original recordings, two probes per eligible speaker, all remaining
eligible original recordings as enrollment, two same-speaker trials plus one male
and one female impostor. All four conditions share exactly the same IDs/trials:
original, F3-VA, SECA, F3-VA->SECA. Pinned ECAPA and the existing
`cache/asr100-aeer-ecapa-v1.sqlite3` identity are unchanged, allowing previous
original/F3-VA embeddings to be reused. Newly edited probe embeddings are added
to the same cache. Edited 24 kHz audio is resampled by the existing ECAPA loader.
The complete export markers, audio identities, paired durations and labels are
validated; failed renders are not silently omitted.

Output: `aeer/protocol.json`, `aeer/config.json`, `aeer/a-eer.json`.

## C-EER: content privacy of training audio

This is a reconstructed **100h known-speaker** study, not the paper's exact
LibriSpeech/LibriTTS attacker training or unpublished trial list. The paper
specifies a BERT speaker classifier, PII-bearing transcripts, speaker-level
mean enrollment and cosine scores, but does not publish all attacker training
hyperparameters, a full split or the exact representation selection.

This implementation uses:

- Pinned `google-bert/bert-base-uncased` revision
  `86b5e0934494bd15c9632b12f734a8a67f723594`, about 440 MB of model weights.
- LibriSpeech train-clean-100 original transcripts for fitting. Known speaker
  labels are deliberate; **utterances** are disjoint among classifier fitting,
  classifier dev, verification enrollment and verification probes.
- Eligibility from all original Flair-detected PII, including unsupported or
  unreplaced entities, with no acoustic duration filter. Speakers need at least
  three PII utterances and disjoint classifier fitting data.
- Two PII probes per eligible speaker; all remaining PII utterances are reserved
  for original-GT enrollment. All these IDs are excluded from classifier fitting
  and dev. Normalized exact original transcript duplicates are also excluded.
- Nonreserved original transcripts split within speaker into fitting and about
  10% dev. No ASR hypotheses or edited targets are used as classifier labels.
- Three epochs, FP32 AdamW LR 2e-5, batch 16, max 128 WordPieces, grad clip 1,
  seed 2026; select minimum classifier-dev cross entropy. Best and last attacker
  checkpoints are saved; interruption resumes from the last completed epoch.
- Normalized BERT `pooler_output`, speaker-level mean normalized original-GT
  enrollment, cosine similarity, grouped-score interpolated EER.
- Original, F3-VA, SECA and F3-VA->SECA probes transcribed from **actual audio**
  with the existing local OpenAI Whisper large-v3 robust decoder, paired ASR seed.
  Planned edited text is not treated as proof of acoustic replacement success.
- One fixed verification seed and the single existing audio realization; this is
  not five independently generated anonymization runs.

The GT-enrollment/ASR-probe choice, 100h fitting corpus, representation and
hyperparameters are explicit reconstruction decisions. A C-EER improvement is
interpretable only alongside a sufficiently capable original-content attacker;
the report includes classifier dev accuracy, original C-EER, trial counts,
edited-probe coverage and a warning if original C-EER is already near chance.
Books/chapters may still provide content linkage, as in this corpus setup.
The readback and C-EER reports also include auxiliary Whisper WER/empty-transcript
counts on these PII probes, against original or edited GT as appropriate. These
help detect apparent privacy gains caused by unintelligible audio; they are
separate from full-test downstream Zipformer WER.

First-time BERT preparation uses resumable curl GET requests to the HF mirror
by default, bypassing Hub HEAD/API metadata requirements that some mirrors omit.
Override `HF_ENDPOINT` if needed. It downloads only the five pinned model/tokenizer
files, supports older curl without `--retry-all-errors`, preserves partial files
on TLS failures, and promotes only validated files. The model SHA256 is checked
against the official pinned file page; small files are checked for BERT dimensions,
uncased tokenizer settings, special-token IDs and complete fast/slow vocabulary
mapping consistency. The actual five hashes and provenance are recorded in
`seca-curl-verified.json` next to the snapshot cache. Existing valid files or
Hub weight partials can be reused. Curl receives no HF token. Other stages run
offline through the original unchanged C-EER loader. Whisper readbacks are committed
utterance by utterance to `cache/seca-content-whisper-v1.sqlite3`, keyed by audio
identity, recognizer identity and decoder settings. Identical bypass recordings
can share cached transcripts across conditions.

Outputs: `content/protocol.json`, `content/records.json`, `content/readback.json`,
`content/attacker/{config.json,best.pt,last.pt,complete.json}`, `c-eer.json`.
Stage logs are under `logs/`. No classifier is recovered from a Zipformer model;
the BERT attacker is an independent evaluation model trained once for all four
conditions.

Individual recovery stages (with the same `SECA_ASR_EVAL_OUT`):

```bash
bash research/scripts/run_seca_asr_eval.sh assets        # complete interrupted BERT model download
bash research/scripts/run_seca_asr_eval.sh bert          # finish/reuse three-epoch attacker
bash research/scripts/run_seca_asr_eval.sh readback      # cached audio transcription
bash research/scripts/run_seca_asr_eval.sh score-content # final content verification only
```

If WER and A-EER already completed and BERT resource preparation failed, use the
same output directory and run `bash research/scripts/run_seca_asr_eval.sh ceer`. It does not repeat
either completed metric. The download fix changes neither content preparation
fingerprints nor the BERT training/evaluation source fingerprint.

Paper: https://arxiv.org/html/2604.17000v1 , Section V-A and Table III.
Model identity: https://huggingface.co/google-bert/bert-base-uncased .

