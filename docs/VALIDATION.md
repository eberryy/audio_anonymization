# Validation record

## Repository layout check, 2026-12-18

The Windows test suite passed 202 tests with `python -m unittest discover -s tests -q`.
Both local bundles passed manifest verification.
Both Python environments passed the CUDA probe. The CLI processed the 6.33 s
sample in all four conditions, producing four 24 kHz files of 151,919 frames each.
The plan selected Tumulty → Suhungmung. The run measured 100.45 s for the model
stages, excluding bundle verification. The plan records the intended edit.
Confirming pronunciation requires a listening check.

## Windows downstream UI, 2026-12-18

The local RTX 4060 Laptop ran all eight exported checkpoints. The stored
LibriSpeech examples took 9.41 s for the four ASR models and 29.3 s for the
four TTS models, including process startup. A browser test uploaded a different
ASR input and changed the TTS target. Both requests returned new reports and
downloadable ZIPs. The same ASR example produced identical text on CPU.
The offline and server pages were also checked in Chromium at 375 and 1360 px.

The web ASR adapter uses a PyTorch inference subset of the pinned icefall
Zipformer recipe (see submission_app/zipformer/LICENSE), TorchAudio Kaldi
80-bin features and single-utterance modified beam search with beam 4.
The research run used stored Lhotse features and icefall decoding.
The web TTS adapter reuses the installed SECA F5 library at 600e5fdf,
loading the four Small 200k EMA dictionaries strictly in FP32. Training
used e37d1844. The prompt duration rule, seed 2026, 32 Euler steps, CFG 2,
sway -1 and Vocos weights follow the full evaluation. Bitwise equivalence
with the original Linux recipes has not been established.

## Windows CPU core pipeline, 2026-12-17

With CUDA hidden, four threads on the Core Ultra 5 125H processed the 6.33 s
Tumulty example in 374.09 s including verification. Normalization took 5.11 s,
F3-VA 37.72 s, planning 22.61 s, SECA 146.48 s and the combined edit 155.58 s.
The plan replaced Tumulty with Suhungmung. Peak sampled process-tree RSS was
7300.4 MiB. This run used CUDA-enabled wheels on CPU. It does not establish
cloud latency or CPU-only wheel compatibility.

## Windows RTX 4060 Laptop, 2026-12-16

Actual model inference passed on a local RTX 4060 Laptop GPU (8,188 MiB),
Windows, Python 3.10.19, torch/torchaudio 2.5.1+cu121, Transformers 4.51.3.
Two child virtual environments reused an existing torch installation; this is
not a clean-machine installation certification.

The input was the bundled 6.32996-second, 24 kHz example. All four outputs were
newly generated from the input WAV; the pipeline did not copy the precomputed
processed examples. Model workers ran sequentially and offline.

| Stage | Seconds |
| --- | ---: |
| Normalize | 2.906 |
| F3-VA feature extraction and synthesis | 15.188 |
| NER / replacement plan | 22.875 |
| SECA on original audio | 18.109 |
| SECA on F3-VA audio | 17.328 |
| Pipeline total | 76.406 |
| Wall time including checksum validation and profiling overhead | 83.235 |

Whole-device memory sampled with `nvidia-smi` approximately once per second:
peak **2,281 MiB (2.23 GiB)**; minimum free **5,676 MiB**. This includes other
device allocations and is not a PyTorch allocation measurement. It does not
establish a minimum GPU requirement or guarantee memory use for longer clips.

Checks:

- All runtime files passed SHA256 verification against the manifest.
- `doctor --probe`: both configured interpreter paths and CUDA checks passed.
- Native Torchaudio CUDA forced alignment passed, including the actual SECA run.
- All four outputs: mono PCM16, 24 kHz, exactly 151,919 frames, finite/non-silent.
- The live edit plan selected **Tumulty → Suhungmung**. Both edited branches
  used that shared plan and independently aligned their source waveform.
- Separate greedy readback with the bundled Wav2Vec2 CTC model recovered the
  sentence in all four conditions and changed the name in both SECA branches.
  It spelled the edited name approximately as “Tungmung” / “Chungmung”; this is
  a sanity check, not formal WER evaluation or proof of exact pronunciation.
- HuBERT loading with Transformers 4.51.3 reported no missing, unexpected or
  mismatched parameters.

Local evidence is retained under `runs/windows4060-all-20261216-225932/`:
`result.json`, four WAVs, `result.zip`, `pipeline.log`, `profile.json`,
`gpu-memory.csv`, and `ctc-readback.json`. These generated local files are ignored
by Git; no new sample audio has been published with the code fixes.

## Automated and interface checks

- `python -m unittest tests.test_review -q`: **14 passed in the initial review suite**. Covers
  example integrity, result scopes, corrupt assets, input limits, path handling,
  shared plan and stage ordering, writable scratch caches, HTTP access, and
  surfacing failures without substituting prerecorded outputs.
- `node --check submission_app/web/app.js` passed during the initial submission.
- The example browser and results charts were previously opened in the browser.
- The live Windows HTTP upload/job/download flow also completed actual four-stage
  model processing through `/api/infer`, `/api/jobs/<id>`, and the result ZIP route.
  The downloaded ZIP contains four new WAVs and `result.json`.
- The Windows PowerShell setup script passed a syntax parse. Actual environment
  installation and the pinned F5-TTS editable install also completed locally.

## Earlier server smoke test

The server passed the CUDA import checks. F3-VA inference failed because another process occupied
approximately 23 GiB on the selected GPU. That attempt does not count as a
successful server inference test. The Windows run above supplies the actual
inference evidence.

Virtual-environment interpreter paths now retain symlinks rather than resolving
to a parent interpreter. Worker failures include the stage traceback.

## Remaining delivery checks

Fresh-machine installation, longer inputs, listening review of the new edited words, and Huawei Cloud
deployment remain separate checks. The packaged inference smoke test does not
rerun or independently validate the full ASR/TTS research results.
