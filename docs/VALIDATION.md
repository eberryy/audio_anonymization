# Validation record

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

- Runtime manifest: all **463 files** passed SHA256 validation after completing
  the old 459-file bundle with pinned XLM-R tokenizer metadata.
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
  mismatched parameters. The old 4.44.2 setup emitted positional-convolution
  weight-normalization key warnings and is no longer the recommended version.

Local evidence is retained under `runs/windows4060-all-20261216-225932/`:
`result.json`, four WAVs, `result.zip`, `pipeline.log`, `profile.json`,
`gpu-memory.csv`, and `ctc-readback.json`. These generated local files are ignored
by Git; no new sample audio has been published with the code fixes.

## Automated and interface checks

- `python -m unittest discover -s tests_submission -q`: **14 passed**. Covers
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

The original server export was 5.58 GiB / 459 files. Its CUDA import probes
passed, but first F3-VA inference failed because another process occupied
approximately 23 GiB on the selected GPU. That attempt does not count as a
successful server inference test. The Windows run above supplies the actual
inference evidence.

Virtual-environment interpreter paths now retain symlinks rather than resolving
to a parent interpreter. Worker failures include the stage traceback.

## Remaining delivery checks

Publish the final runtime download link/checksum; the original archive still
needs the documented tokenizer completion step. Fresh-machine installation,
longer inputs, listening review of the new edited words, and Huawei Cloud
deployment remain separate checks. The packaged inference smoke test does not
rerun or independently validate the full ASR/TTS research results.
