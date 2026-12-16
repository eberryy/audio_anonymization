"""Export a portable inference asset bundle on the existing GPU server.

Run with the F3-VA environment. Source assets are only read. An existing output
directory is never overwritten. No training datasets/optimizer logs are copied.
"""
import argparse
import json
import shutil
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from submission_app.core import sha256, verify_bundle, write_json


def choose(paths, label):
    for path in paths:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError(f'{label}: none found at ' + ', '.join(str(p) for p in paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Existing experiment asset root')
    parser.add_argument('--output', type=Path, required=True, help='New export directory, outside source assets')
    parser.add_argument('--dit', type=Path)
    parser.add_argument('--speaker', type=Path)
    parser.add_argument('--torch-home', type=Path)
    parser.add_argument('--archive', action='store_true', help='Also create a portable runtime.tar.gz')
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    if out.exists():
        parser.error('Output already exists; choose a fresh directory')
    dit = args.dit or root / 'runs/dit-600-joint-vq-500k/best.pt'
    speaker = args.speaker or root / 'runs/speaker-600-epochs2000/best.pt'
    seca = choose([root / 'seca-assets', REPO / 'seca'], 'SECA asset root')
    torch_home = (args.torch_home or root / 'cache/torch').resolve()
    required = {
        'checkpoints/dit-best.pt': dit,
        'checkpoints/speaker-best.pt': speaker,
        'models/f3/hubert/config.json': root / 'models/f3/hubert/config.json',
        'models/f3/hubert/pytorch_model.bin': root / 'models/f3/hubert/pytorch_model.bin',
        'models/f3/rmvpe/rmvpe.pt': root / 'models/f3/rmvpe/rmvpe.pt',
        'models/f3/campplus/campplus.pt': root / 'models/f3/campplus/campplus.pt',
        'seca/models/seca/f5-base.safetensors': seca / 'models/seca/f5-base.safetensors',
        'seca/models/seca/flair-ner-english-large.bin': seca / 'models/seca/flair-ner-english-large.bin',
        'seca/models/vocos/config.yaml': seca / 'models/vocos/config.yaml',
        'seca/models/vocos/pytorch_model.bin': seca / 'models/vocos/pytorch_model.bin',
        'seca/datasets/wikiann/en-train.parquet': seca / 'datasets/wikiann/en-train.parquet',
        'torch/hub/checkpoints/wav2vec2_fairseq_base_ls960_asr_ls960.pth':
            torch_home / 'hub/checkpoints/wav2vec2_fairseq_base_ls960_asr_ls960.pth',
    }
    missing = [str(p) for p in required.values() if not p.is_file()]
    upstream = {name: root / 'models/upstream' / name for name in ('rvc','3D-Speaker')}
    missing.extend(str(p) for p in upstream.values() if not p.is_dir())
    if missing:
        raise SystemExit('Missing source assets; no export created:\n' + '\n'.join(missing))
    protected = [root / 'models', seca / 'models', seca / 'datasets', torch_home,
                 dit.resolve().parent, speaker.resolve().parent]
    if any(out.is_relative_to(p.resolve()) for p in protected):
        raise ValueError('Export output must be outside model, dataset, cache and checkpoint source directories')
    # Validate intended trained checkpoints before copying gigabytes of files.
    import torch
    selected = {}
    for name, path, stage, expected in (
            ('dit', dit, 'dit', 379000), ('speaker', speaker, 'speaker', 470900)):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['config']['stage'] != stage or int(checkpoint['step']) != expected:
            raise ValueError(f'{name}: require the validated {stage} best checkpoint at step {expected}')
        selected[name] = {'step': int(checkpoint['step']), 'source_sha256': sha256(path)}
        del checkpoint
    # Allow only upstream code/config/license files; do not collect unrelated caches or weights.
    allowed = {'.py','.json','.yaml','.yml','.txt','.md','.toml','.cfg','.ini'}
    for name, directory in upstream.items():
        for path in directory.rglob('*'):
            relative = path.relative_to(directory)
            if any(part in ('.git','__pycache__','.venv','node_modules') for part in relative.parts):
                continue
            if path.is_file() and (path.suffix.lower() in allowed or path.name.upper().startswith(('LICENSE','COPYING'))):
                required['models/upstream/' + name + '/' + relative.as_posix()] = path
    out.mkdir(parents=True)
    manifest = {'schema': 1, 'purpose': 'F3-VA + GT-text SECA inference; no ASR/TTS retraining assets',
                'source_code': 'f64c34a73a92c8b07ec49e93cbb32ffe85088957',
                'selected_checkpoints': selected, 'files': {}}
    for relative, source in sorted(required.items()):
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        manifest['files'][relative] = {'bytes': target.stat().st_size, 'sha256': sha256(target)}
        print(relative, flush=True)
    write_json(out / 'manifest.json', manifest)
    verify_bundle(out)
    # The Flair pickle contains weights but still resolves XLM-R tokenizer metadata.
    # Export it explicitly so a fresh machine does not depend on a server HF cache.
    from complete_runtime_assets import complete
    manifest = complete(out)
    if args.archive:
        archive = out.parent / (out.name + '.tar.gz')
        if archive.exists():
            raise FileExistsError(f'Archive exists; export is retained at {out}')
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(out, arcname='runtime')
        archive.with_name(archive.name + '.sha256').write_text(sha256(archive) + '  ' + archive.name + '\n', encoding='ascii')
        print(f'Archive: {archive}', flush=True)
    print(f'Verified bundle: {out}; {sum(s["bytes"] for s in manifest["files"].values())/1024**3:.2f} GiB')


if __name__ == '__main__':
    main()
