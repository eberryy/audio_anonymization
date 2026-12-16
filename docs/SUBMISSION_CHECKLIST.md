# Submission checklist

Completed:

- [x] Unified README, example browser, results charts, CLI and live GPU inference.
- [x] Original runtime exported and verified; omitted NER tokenizer identified and
  supplemented. Updated bundler includes it before archiving.
- [x] Windows RTX 4060 Laptop 8GB actual four-condition inference completed.
- [x] Live HTTP upload, processing, status, and ZIP download completed locally.
- [x] 14 automated tests passed; see VALIDATION.md for measured scope.

Remaining:

- [ ] Publish the final runtime archive, SHA256, URL and extraction instructions.
  An old 459-file archive needs the documented one-time tokenizer completion.
- [ ] Check installation in a genuinely fresh GPU environment.
- [ ] Listen to newly generated clips and review the actual replacement word.
- [ ] Complete and record the required Huawei Cloud deployment.
- [ ] Review the submission branch before making it the default delivery branch.

Research branches and existing experiment assets remain available. The current
checks do not replace complete ASR/TTS retraining or formal privacy evaluation.
