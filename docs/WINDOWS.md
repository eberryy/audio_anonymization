# Windows GPU inference

The model workers run natively on Windows; WSL is not required. Use Python 3.10
and matched CUDA builds of PyTorch/Torchaudio 2.5.1. The web UI only needs Python.

## Installation

From a PowerShell terminal in the repository:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_submission.ps1 -Python C:\path\to\python310\python.exe
```

The script creates `.venv-f3-win` and `.venv-seca-win`, installs CUDA 12.1 wheels,
and checks out the same pinned F5-TTS source as the Linux setup. It does not
overwrite `configs/local.json` if it exists. If the supplied Python already has
working torch/torchaudio 2.5.1 CUDA packages, `-ReuseTorch` creates child virtual
environments with system site packages instead of downloading those wheels.
Other dependencies are installed in the child environments.

Extract the runtime archive so `assets/runtime/manifest.json` exists. The original
459-file export omitted the tokenizer used by the Flair NER checkpoint. Complete
that old bundle once while online:

```powershell
.venv-f3-win\Scripts\python.exe scripts/complete_runtime_assets.py --runtime assets/runtime
.venv-f3-win\Scripts\python.exe -m submission_app doctor --probe
```

This adds four small metadata/tokenizer files (no additional neural weights) and
updates the manifest. The original archive remains unchanged. New server exports
run this completion step before creating their archive and therefore need network
access to the pinned Hugging Face tokenizer revision during packaging.

## Run

```powershell
.venv-f3-win\Scripts\python.exe -m submission_app infer `
  --audio examples/tumulty-savage/01_ground_truth.wav `
  --text "Failing to secure this, she went daily to mr Tumulty's office asking if he himself would not intercede for her." `
  --mode all --output runs/windows-first
.venv-f3-win\Scripts\python.exe -m submission_app serve
```

Each inference needs a fresh output directory. Model stages run sequentially in
separate processes. The workers use the bundled model cache in offline mode and
put writable dataset/Flair scratch caches beside the job directories.

## Compatibility details

- F3-VA now pins Transformers 4.51.3. With PyTorch 2.5.1, the previous 4.44.2
  installation reported missing HuBERT positional-convolution weight-normalization
  parameters. The corrected loader was checked with `output_loading_info=True`:
  no missing, unexpected or mismatched keys.
- The native CUDA `torchaudio.functional.forced_align` operation was tested.
- A missing ffmpeg warning from pydub does not prevent the PCM16 WAV path tested
  here. Install ffmpeg separately if using other tools or formats that need it.
- Installation was validated using child environments sharing an existing Python
  3.10 / torch CUDA installation. The PowerShell script was syntax checked; a
  completely clean Windows machine installation has not been independently tested.

See [VALIDATION.md](VALIDATION.md) for actual GPU measurements and their scope.
