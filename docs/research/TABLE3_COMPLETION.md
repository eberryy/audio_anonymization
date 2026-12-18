# Finish the existing Table III ASR experiment

Use the `submission` checkout and Python environments. No new
corpus/model downloads or anonymous waveform rendering are scheduled.

```bash
cd ~/src/audio_anonymization
/data/liaolinghan/envs/f3va/bin/python research/complete_table3_asr.py show
```

`show` reads the original/F3-VA full-test WER summaries, SECA-condition WER JSONs,
four-condition privacy summaries, actual training configurations/results and TTS
saved status. Training folders are classified by their recorded data path and
configuration, not their name. It does not load models or use a GPU.

Start the completion command inside tmux on GPU2:

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES=2 /data/liaolinghan/envs/f3va/bin/python -u \
  research/complete_table3_asr.py run 2>&1 \
  | tee -a /data/liaolinghan/audio_anonymization/runs/table3-asr-completion.log
```

For F3-VA->SECA, then SECA-only:

- Reuse a completed compatible training run and its exact best full-dev weights.
- Reuse WER only when the saved condition, checkpoint path and SHA256 match.
- Decode a completed model if WER is missing. Do not retrain it.
- Resume interrupted compatible training in a new output directory, preserving
  the source checkpoint; the existing trainer verifies data, packages and full
  optimizer/scheduler/sampler/averaged-model state before accepting the resume.
- With no compatible training, prepare missing Fbank/manifests from the existing
  SECA waveform export and train from scratch: FP32, ScaledAdam/Eden, LR .015,
  seed 2026, 30 total epochs. The existing 12k-step learning gate is retained.
- Decode complete original test-clean/test-other with modified beam search,
  beam 4, no checkpoint averaging, through `research/scripts/run_seca_asr_eval.sh wer`.

A live ASR trainer prevents launching another ASR GPU job. Runs marked failed or
needs_review are printed and require diagnosis; the command does not silently
bypass gradient or learning guards. Existing privacy results are displayed but
not recomputed. An already running native decode is not covered by the training
process check; run only one completion command and wait for any other GPU2
evaluation to finish first.

TTS on GPU1 is read-only in this tool; inspect its log/status before resuming.
IEMOCAP/SER is excluded from the current requested plan. Neither TTS convergence
nor unperformed TTS/SER evaluation is represented as completed by this command.

Validation: CPU unit tests cover provenance-based discovery, reuse without GPU
work, exact checkpoint/hash matching, decode-only completion, fresh preparation,
interrupted resume, active-process refusal and preservation of existing assets.
Server training/decoding is not executed by local validation.
