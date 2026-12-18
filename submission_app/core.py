"""Small CPU-only helpers shared by the CLI, HTTP server and asset tools."""
import hashlib
import html
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONDITIONS = ('original', 'f3va', 'seca', 'f3va_seca')
DEFAULT_CONFIG = REPO / 'configs/local.json'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_under(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Path is outside its data directory')
    return path


def wav_info(path, max_seconds=30, *, allow_stereo=False):
    layout = 'mono or stereo' if allow_stereo else 'mono'
    try:
        with wave.open(str(path) if isinstance(path, os.PathLike) else path, 'rb') as audio:
            frames, rate = audio.getnframes(), audio.getframerate()
            channels = audio.getnchannels()
            if (audio.getcomptype() != 'NONE' or audio.getsampwidth() != 2
                    or channels not in ((1, 2) if allow_stereo else (1,)) or not 8000 <= rate <= 96000
                    or frames < rate / 2 or frames > rate * max_seconds):
                raise ValueError(f'Use {layout} PCM16 WAV, 0.5-{max_seconds:g} seconds, 8-96 kHz. '
                                 f'Got {channels} channel(s), {audio.getsampwidth()*8} bit, '
                                 f'{rate} Hz, {frames/rate:.2f} seconds.')
            if len(audio.readframes(frames)) != frames * channels * 2:
                raise ValueError('Truncated WAV file')
            return {'sample_rate': rate, 'frames': frames, 'seconds': frames / rate}
    except (wave.Error, EOFError) as error:
        raise ValueError(f'Input must be an uncompressed {layout} PCM16 WAV') from error


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError('No inference config. Copy configs/inference.example.json to configs/local.json and set asset/interpreter paths.')
    config = read_json(path)
    for name in ('asset_root', 'f3_python', 'seca_python'):
        value = Path(os.path.expandvars(config[name])).expanduser()
        absolute = value if value.is_absolute() else path.parent / value
        # A venv's bin/python is often a symlink to another environment's Python.
        # Python locates pyvenv.cfg from the invoked path; resolving the symlink
        # here silently changes sys.prefix and loses that venv's packages.
        config[name] = (str(absolute.resolve()) if name == 'asset_root'
                        else os.path.abspath(os.fspath(absolute)))
    config.setdefault('seed', 2026)
    config.setdefault('steps', 16)
    config.setdefault('weight', -0.5)
    config.setdefault('device', 'cuda')
    config.setdefault('cpu_threads', 4)
    if config['device'] not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    if type(config['cpu_threads']) is not int or config['cpu_threads'] < 1:
        raise ValueError('cpu_threads must be a positive integer')
    config.setdefault('max_seconds', 30)
    config.setdefault('timeout_seconds', 1800)
    config.setdefault('gpu', '0')
    if (not 1 <= config['steps'] <= 64 or not -1 <= config['weight'] <= 1
            or not 0.5 <= config['max_seconds'] <= 120 or config['timeout_seconds'] < 1):
        raise ValueError('Invalid inference limits')
    return config


def demo_catalog():
    catalog = read_json(REPO / 'examples/catalog.json')
    return catalog


def verify_demo():
    checked = []
    for sample in demo_catalog()['samples']:
        for condition in CONDITIONS:
            item = sample['conditions'][condition]
            path = resolve_under(REPO / 'examples', item['file'])
            if sha256(path) != item['sha256']:
                raise ValueError(f'Demo checksum differs: {item["file"]}')
            checked.append({'file': item['file'], **wav_info(path)})
    return checked


def highlight(text, edits, replacement=False):
    """Escape corpus text before marking entity spans; offsets refer to original text."""
    parts, cursor = [], 0
    for edit in sorted(edits, key=lambda e: e['start']):
        start, end = edit['start'], edit['end']
        if not cursor <= start < end <= len(text) or text[start:end] != edit['original']:
            raise ValueError('Entity offsets differ from the original transcript')
        parts.extend((html.escape(text[cursor:start]), '<mark>',
                      html.escape(edit['replacement'] if replacement else edit['original']), '</mark>'))
        cursor = end
    return ''.join(parts) + html.escape(text[cursor:])


def verify_bundle(root):
    root = Path(root).resolve()
    manifest = read_json(root / 'manifest.json')
    if manifest.get('schema') != 1 or not manifest.get('files'):
        raise ValueError('Missing/unsupported runtime asset manifest')
    for relative, spec in manifest['files'].items():
        path = resolve_under(root, relative)
        if not path.is_file() or path.stat().st_size != spec['bytes'] or sha256(path) != spec['sha256']:
            raise ValueError(f'Missing or changed runtime asset: {relative}')
    return manifest


def doctor(config_path=DEFAULT_CONFIG, probe=False):
    checks = [{'name': 'sample audio and checksums', 'ok': True, 'detail': f'{len(verify_demo())} WAVs'}]
    assets_ok = False
    try:
        config = load_config(config_path)
        for key in ('f3_python', 'seca_python'):
            checks.append({'name': key, 'ok': Path(config[key]).is_file(), 'detail': config[key]})
        manifest = verify_bundle(config['asset_root'])
        checks.append({'name': 'runtime asset checksums', 'ok': True, 'detail': f'{len(manifest["files"])} files'})
        assets_ok = all(c['ok'] for c in checks)
        if probe and assets_ok:
            code = ('import json,sys,torch,torchaudio; '
                    'print(json.dumps({"torch":torch.__version__,"torchaudio":torchaudio.__version__, '
                    '"cuda":torch.cuda.is_available(),"executable":sys.executable,"prefix":sys.prefix}))')
            cpu = config['device'] == 'cpu'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1' if cpu else str(config['gpu']))
            for name in ('f3_python','seca_python'):
                label = name + ' ' + config['device'].upper() + ' probe'
                completed = subprocess.run([config[name], '-c', code], capture_output=True, text=True,
                                           env=env, timeout=60)
                if completed.returncode:
                    checks.append({'name': label, 'ok': False, 'detail': completed.stderr[-1500:]})
                    continue
                spec = json.loads(completed.stdout.strip().splitlines()[-1])
                ok = (spec['cuda'] == (not cpu) and spec['torch'].split('+')[0] == '2.5.1'
                      and spec['torchaudio'].split('+')[0] == '2.5.1')
                checks.append({'name': label, 'ok': ok, 'detail': spec})
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        checks.append({'name': 'Inference configuration', 'ok': False, 'detail': str(error)})
    return {'python': sys.version.split()[0], 'checks': checks, 'assets_ready': assets_ok,
            'gpu_probed': probe and assets_ok and config['device'] == 'cuda',
            'inference_ready': probe and assets_ok and all(c['ok'] for c in checks)}
