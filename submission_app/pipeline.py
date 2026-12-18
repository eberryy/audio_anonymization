"""Run existing model stages in isolated, sequential subprocesses."""
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from .core import CONDITIONS, REPO, load_config, read_json, sha256, verify_bundle, wav_info, write_json


def run_pipeline(audio, text, mode, job, config_path, notify=lambda stage: None):
    if mode not in ('f3va', 'seca', 'f3va_seca', 'all'):
        raise ValueError('Unknown processing mode')
    if mode != 'f3va' and (not isinstance(text, str) or not text.strip() or len(text) > 3000):
        raise ValueError('GT-text SECA requires the correct English transcript, up to 3000 characters')
    config = load_config(config_path)
    wav_info(audio, config['max_seconds'], allow_stereo=True)
    notify('Checking runtime asset checksums')
    manifest = verify_bundle(config['asset_root'])
    job = Path(job).resolve()
    job.mkdir(parents=True, exist_ok=True)
    if (job / 'request.json').exists():
        raise ValueError('Choose a fresh output directory')
    write_json(job / 'runtime.json', config)
    write_json(job / 'request.json', {'input': str(Path(audio).resolve()), 'text': text, 'mode': mode})
    cache = job.parent / '.model-cache'
    # Model metadata is shipped with the bundle; Arrow/NER scratch caches are writable.
    hub_cache = str(Path(config['asset_root']) / 'huggingface/hub')
    cpu = config['device'] == 'cpu'
    threads = str(config['cpu_threads']) if cpu else '1'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1' if cpu else str(config['gpu']), HF_HUB_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', HF_DATASETS_OFFLINE='1', WANDB_MODE='disabled',
               DO_NOT_TRACK='1', OTEL_SDK_DISABLED='true', FLAIR_DEVICE='cpu' if cpu else '0',
               TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
               OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               TORCH_HOME=str(Path(config['asset_root']) / 'torch'),
               HF_HOME=str(cache / 'huggingface'), HF_HUB_CACHE=hub_cache,
               HUGGINGFACE_HUB_CACHE=hub_cache, TRANSFORMERS_CACHE=hub_cache,
               HF_DATASETS_CACHE=str(cache / 'datasets'), FLAIR_CACHE_ROOT=str(cache / 'flair'))
    started = time.monotonic()
    timings = {}

    def stage(name, interpreter):
        notify(name)
        begin = time.monotonic()
        with (job / 'pipeline.log').open('ab') as log:
            log.write(f'\n--- stage: {name}; interpreter: {interpreter} ---\n'.encode())
            log.flush()
            try:
                subprocess.run([interpreter, '-u', '-m', 'submission_app.worker', name, str(job)],
                               cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=config['timeout_seconds'])
            except subprocess.SubprocessError as error:
                log.flush()
                tail = '\n'.join((job / 'pipeline.log').read_text(encoding='utf-8', errors='replace').splitlines()[-60:])
                raise RuntimeError(f'Stage {name} failed: {error}\n{tail}') from error
        timings[name] = time.monotonic() - begin

    stage('normalise', config['seca_python'] if mode == 'seca' else config['f3_python'])
    if mode in ('f3va', 'f3va_seca', 'all'):
        stage('f3va', config['f3_python'])
    edits, edited_text, status = [], text, 'not_requested'
    if mode in ('seca', 'f3va_seca', 'all'):
        stage('plan', config['seca_python'])
        plan = read_json(job / 'plan.json')
        edits, edited_text, status = plan['edits'], plan['edited_text'], plan['status']
        if mode in ('seca', 'all'):
            stage('seca', config['seca_python'])
        if mode in ('f3va_seca', 'all'):
            stage('f3va_seca', config['seca_python'])
    conditions = {}
    for variant in CONDITIONS:
        path = job / (variant + '.wav')
        if path.is_file():
            conditions[variant] = {'file': path.name, 'sha256': sha256(path),
                                   'reference': edited_text if variant in ('seca','f3va_seca') else text,
                                   **wav_info(path, config['max_seconds'] + 1)}
    result = {'scope': 'New GT-text preprocessing inference; no per-clip EER is computed',
              'mode': mode, 'device': config['device'], 'cpu_threads': int(threads) if cpu else None,
              'edits': edits, 'text': text, 'edited_text': edited_text,
              'edit_status': status, 'conditions': conditions, 'seconds': time.monotonic()-started,
              'stage_seconds': timings, 'seed': config['seed'], 'steps': config['steps'],
              'weight': config['weight'], 'asset_manifest_sha256': sha256(Path(config['asset_root']) / 'manifest.json')}
    write_json(job / 'result.json', result)
    with zipfile.ZipFile(job / 'result.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(job / 'result.json', 'result.json')
        for variant in conditions:
            archive.write(job / (variant+'.wav'), variant+'.wav')
    notify('completed')
    return result
