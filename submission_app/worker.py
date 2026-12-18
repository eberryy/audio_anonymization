"""Executed by the configured model environment, never imported by the web UI."""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "research")]


def normalise(job, config):
    import torch
    import torchaudio
    spec = json.loads((job / 'request.json').read_text(encoding='utf-8'))
    audio, rate = torchaudio.load(spec['input'])
    audio = torchaudio.functional.resample(audio.mean(0, keepdim=True), rate, 24000)
    if not torch.isfinite(audio).all() or audio.square().mean().sqrt() < 1e-6:
        raise ValueError('Input is silent or nonfinite')
    torchaudio.save(job / 'original.wav', audio, 24000, encoding='PCM_S', bits_per_sample=16)


def f3va(job, config):
    import torch
    import torchaudio
    from vocos import Vocos
    from prepare_f3va_1024 import extract
    from f3va_data import Features, collate_acoustic
    from f3va_models import AcousticFlow, SpeakerFlow, integrate
    from render_f3va import load_model, utterance_rng

    device = config['device']
    assets = Path(config['asset_root'])
    features = job / 'features'
    features.mkdir()
    # Reuse the frozen feature extraction transforms. No downloads in inference.
    extract([{'id': 'input', 'audio': 'original.wav'}], job, features, assets / 'models', device=device)
    model = load_model(assets / 'checkpoints/dit-best.pt', 'dit', AcousticFlow, device)
    speaker = load_model(assets / 'checkpoints/speaker-best.pt', 'speaker', SpeakerFlow, device)
    vocos_dir = assets / 'seca/models/vocos'
    vocoder = Vocos.from_hparams(str(vocos_dir / 'config.yaml'))
    vocoder.load_state_dict(torch.load(vocos_dir / 'pytorch_model.bin', map_location='cpu', weights_only=True))
    vocoder = vocoder.eval().to(device)
    with torch.inference_mode():
        batch = collate_acoustic([Features(features)[0]]).to(device)
        replacement = speaker.anonymize(batch.speaker, config['weight'], config['steps'],
                                        utterance_rng(device, config['seed'], 'input', 'speaker'))
        initial = torch.randn(batch.mel.shape, device=device,
                              generator=utterance_rng(device, config['seed'], 'input', 'mel'))
        encoded, mask, _, _, _ = model.encode(batch)
        mel = integrate(lambda noisy, time: model.velocity(noisy, time, encoded, replacement, mask),
                        initial, 0, 1, config['steps'])
        audio = vocoder.decode(mel.transpose(1, 2)).reshape(1, -1).float().cpu()
    with __import__('wave').open(str(job / 'original.wav'), 'rb') as wav:
        expected = wav.getnframes()
    if not torch.isfinite(audio).all() or abs(audio.shape[-1] - expected) > 960:
        raise ValueError('Generated F3-VA audio is nonfinite or differs in duration by more than 40ms')
    audio = torch.nn.functional.pad(audio, (0, max(0, expected-audio.shape[-1])))[:, :expected]
    torchaudio.save(job / 'f3va.wav', audio.clamp(-1, 1), 24000, encoding='PCM_S', bits_per_sample=16)


def plan(job, config):
    from datasets import load_dataset
    from flair.data import Sentence
    from flair.models import SequenceTagger
    from seca.seca_plan import apply_edits, choose_edits, entity_pool

    assets = Path(config['asset_root']) / 'seca'
    spec = json.loads((job / 'request.json').read_text(encoding='utf-8'))
    text = spec['text']
    pool = entity_pool(load_dataset('parquet', data_files=str(assets / 'datasets/wikiann/en-train.parquet'), split='train'))
    tagger = SequenceTagger.load(str(assets / 'models/seca/flair-ner-english-large.bin'))
    sentence = Sentence(text)
    tagger.predict(sentence)
    entities = [(s.start_position, s.end_position, s.tag) for s in sentence.get_spans('ner')]
    edits = choose_edits(text, entities, pool, 20261125, 'input')
    # Use the same English/same-word-count spelling rules as the TTS bridge.
    from seca.seca_plan import WORD
    for edit in edits:
        replacement = edit['replacement']
        if any(c.isdigit() or (c.isalpha() and not c.isascii()) for c in replacement):
            raise ValueError('Selected WikiAnn spelling is not supported by the English editor; use another sample')
        if len(WORD.findall(replacement)) != len(WORD.findall(edit['original'])):
            raise ValueError('Replacement word count differs')
    (job / 'plan.json').write_text(json.dumps({
        'text': text, 'edited_text': apply_edits(text, edits), 'edits': edits,
        'detected_entities': [{'start': a, 'end': b, 'label': c, 'original': text[a:b]} for a,b,c in entities],
        'status': 'planned' if edits else 'no_supported_replacement' if entities else 'no_entity',
    }, ensure_ascii=False, indent=2), encoding='utf-8')


def seca(job, config, variant):
    import shutil
    import torch
    import torchaudio
    from seca.seca_render import Aligner, Editor
    assets = Path(config['asset_root']) / 'seca'
    spec = json.loads((job / 'plan.json').read_text(encoding='utf-8'))
    source = job / ('f3va.wav' if variant == 'f3va_seca' else 'original.wav')
    target = job / (variant + '.wav')
    if not spec['edits']:
        shutil.copyfile(source, target)
        return
    device = config['device']
    # The unchanged SECA editor resolves its Vocos path relative to cwd.
    os.chdir(assets)
    audio, rate = torchaudio.load(source)
    aligned = Aligner(device).align(audio, rate, spec['text'], spec['edits'])
    editor = Editor(device, assets / 'models/seca/f5-base.safetensors')
    with torch.inference_mode():
        generated = editor.render(audio, rate, spec['edited_text'], aligned, config['seed']).reshape(1, -1)
    if not generated.numel() or not torch.isfinite(generated).all() or abs(generated.shape[-1]-audio.shape[-1]) > 960:
        raise ValueError('Edited audio invalid or duration differs by more than 40ms')
    generated = torch.nn.functional.pad(generated, (0, max(0, audio.shape[-1]-generated.shape[-1])))[:, :audio.shape[-1]]
    torchaudio.save(target, generated.cpu().clamp(-1, 1), editor.sample_rate, encoding='PCM_S', bits_per_sample=16)
    (job / (variant + '-alignment.json')).write_text(json.dumps(aligned, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('normalise', 'f3va', 'plan', 'seca', 'f3va_seca'))
    parser.add_argument('job', type=Path)
    args = parser.parse_args()
    job = args.job.resolve()
    config = json.loads((job / 'runtime.json').read_text(encoding='utf-8'))
    import torch
    cuda = torch.cuda.is_available()
    print(f"device={config['device']} cuda_available={cuda} torch_threads={torch.get_num_threads()}")
    if config['device'] == 'cuda' and not cuda:
        raise RuntimeError('CUDA unavailable. Check the GPU configuration or set device to cpu.')
    if config['device'] == 'cpu' and cuda:
        raise RuntimeError('CPU worker expects CUDA devices to be hidden')
    if args.stage in ('seca', 'f3va_seca'):
        seca(job, config, args.stage)
    else:
        {'normalise': normalise, 'f3va': f3va, 'plan': plan}[args.stage](job, config)


if __name__ == '__main__':
    main()
