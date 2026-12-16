"""Add the pinned XLM-R tokenizer omitted from the first runtime export.

No additional neural network weights are needed: Flair embeds the NER weights.
Run once online; subsequent pipeline execution stays offline.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from submission_app.core import sha256, verify_bundle, write_json

REVISION = 'c23d21b0620b635a76227c604d44e43a9f0ee389'
FILES = ('config.json', 'tokenizer.json', 'tokenizer_config.json')


def complete(runtime):
    runtime = Path(runtime).resolve()
    manifest = verify_bundle(runtime)
    cache = runtime / 'huggingface/hub/models--xlm-roberta-large'
    snapshot = cache / 'snapshots' / REVISION
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = snapshot / name
        if not path.is_file():
            url = f'https://huggingface.co/FacebookAI/xlm-roberta-large/resolve/{REVISION}/{name}'
            partial = path.with_suffix(path.suffix + '.part')
            with urllib.request.urlopen(url, timeout=90) as source, partial.open('wb') as target:
                import shutil
                shutil.copyfileobj(source, target)
            json.loads(partial.read_text(encoding='utf-8'))
            partial.replace(path)
        print(f'Tokenizer: {name}', flush=True)
    ref = cache / 'refs/main'
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(REVISION, encoding='ascii')
    for path in (*[snapshot / name for name in FILES], ref):
        manifest['files'][path.relative_to(runtime).as_posix()] = {
            'bytes': path.stat().st_size, 'sha256': sha256(path)}
    manifest['ner_tokenizer'] = {'repository': 'FacebookAI/xlm-roberta-large', 'revision': REVISION}
    write_json(runtime / 'manifest.json', manifest)
    verify_bundle(runtime)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    complete(parser.parse_args().runtime)
