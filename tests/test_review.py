import base64
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave
from pathlib import Path
from unittest.mock import patch

from submission_app.core import (REPO, CONDITIONS, demo_catalog, doctor, highlight, read_json,
                                 load_config, resolve_under, sha256, verify_bundle, verify_demo, wav_info, write_json)
from submission_app.pipeline import run_pipeline
from submission_app.server import ReviewServer


class ReviewTests(unittest.TestCase):
    def test_actual_demo_checksums_and_paired_labels(self):
        clips = verify_demo()
        self.assertEqual(len(clips), 4)
        self.assertEqual(len({c['frames'] for c in clips}), 1)
        sample = demo_catalog()['samples'][0]
        self.assertIn('Tumulty', sample['conditions']['original']['asr'])
        self.assertIn('Savage', sample['conditions']['seca']['asr'])
        self.assertIn('Savage', sample['conditions']['f3va_seca']['asr'])

    def test_path_escape_and_html_entity_spans(self):
        with self.assertRaises(ValueError):
            resolve_under(REPO / 'examples', '../README.md')
        text = '<b> Alice & Bob'
        html = highlight(text, [{'start':4,'end':9,'original':'Alice','replacement':'<Jane>'}], True)
        self.assertEqual(html, '&lt;b&gt; <mark>&lt;Jane&gt;</mark> &amp; Bob')

    def test_no_config_is_not_inference_ready(self):
        result = doctor(REPO / 'configs/does-not-exist.json')
        self.assertFalse(result['inference_ready'])
        self.assertFalse(result['assets_ready'])

    def test_venv_interpreter_aliases_are_not_resolved(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            config = root / 'config.json'
            f3 = root / 'env-f3/bin/python'
            seca = root / 'env-seca/bin/python'
            shared = root / 'shared-python'
            write_json(config, {'asset_root':'assets','f3_python':str(f3),'seca_python':'env-seca/bin/python'})
            original = Path.resolve
            def resolve(path, *args, **kwargs):
                if path in (f3, seca):
                    return shared
                return original(path, *args, **kwargs)
            # Model the POSIX venv symlink layout without needing symlink creation
            # privileges on Windows; the old implementation collapses both aliases.
            with patch.object(Path, 'resolve', autospec=True, side_effect=resolve):
                loaded = load_config(config)
            self.assertEqual(loaded['f3_python'], str(f3))
            self.assertEqual(loaded['seca_python'], str(seca))

    def test_asset_corruption_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'model').write_bytes(b'test')
            write_json(root/'manifest.json', {'schema':1,'files':{'model':{'bytes':4,'sha256':sha256(root/'model')}}})
            verify_bundle(root)
            (root/'model').write_bytes(b'fail')
            with self.assertRaisesRegex(ValueError, 'changed'):
                verify_bundle(root)

    def test_wav_duration_and_truncation_limits(self):
        source = REPO / 'examples/tumulty-savage/01_ground_truth.wav'
        with self.assertRaises(ValueError):
            wav_info(source, max_seconds=1)
        with tempfile.TemporaryDirectory() as d:
            damaged = Path(d)/'bad.wav'
            damaged.write_bytes(source.read_bytes()[:-100])
            with self.assertRaisesRegex(ValueError,'Truncated'):
                wav_info(damaged)

    def test_results_scope_and_pairwise_differences(self):
        r = read_json(REPO/'results/published.json')
        self.assertEqual(set(r['table3_tts']),set(CONDITIONS))
        combo = r['table3_tts']['f3va_seca']['wer']
        original = r['table3_tts']['original']['wer']
        difference = next(p for p in r['bootstrap']['pairs'] if p['label']=='Combined - Original')
        self.assertAlmostEqual(combo-original,difference['delta'],places=2)
        self.assertLess(difference['low'],0)
        self.assertGreater(difference['high'],0)
        self.assertEqual(r['real_audio_tts']['wer'],2.10)

    def test_stereo_input_preserves_frame_duration_and_detects_truncation(self):
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as audio:
            audio.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
            audio.writeframes(b'\x01\x00\x02\x00' * 48000)
        raw = buf.getvalue()
        self.assertEqual(wav_info(io.BytesIO(raw), allow_stereo=True)['seconds'], 1.0)
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            wav_info(io.BytesIO(raw[:-2]), allow_stereo=True)
        # Paired examples and generated files are still required to be mono.
        with self.assertRaisesRegex(ValueError, 'mono'):
            wav_info(io.BytesIO(raw))

    def test_all_pipeline_shares_plan_and_orders_sources(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            bundle=root/'assets';bundle.mkdir()
            (bundle/'weight').write_bytes(b'x')
            write_json(bundle/'manifest.json',{'schema':1,'files':{'weight':{'bytes':1,'sha256':sha256(bundle/'weight')}}})
            config=root/'config.json'
            write_json(config,{'asset_root':str(bundle),'f3_python':sys.executable,'seca_python':sys.executable})
            self.assertEqual(load_config(config)['device'], 'cuda')
            write_json(config, dict(read_json(config), device='cpu', cpu_threads=3))
            job=root/'job';stages=[]
            source=REPO/'examples/tumulty-savage/01_ground_truth.wav'
            def execute(command,**kwargs):
                # Inherited global caches may be unwritable on another machine.
                self.assertEqual(Path(kwargs['env']['HF_DATASETS_CACHE']), root/'.model-cache/datasets')
                self.assertEqual(Path(kwargs['env']['HF_HUB_CACHE']), bundle/'huggingface/hub')
                self.assertEqual(kwargs['env']['PYTHONIOENCODING'], 'utf-8')
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '-1')
                self.assertEqual(kwargs['env']['FLAIR_DEVICE'], 'cpu')
                self.assertEqual(kwargs['env']['OMP_NUM_THREADS'], '3')
                stage=command[-2];stages.append(stage)
                if stage=='plan':
                    write_json(job/'plan.json',{'text':'Alice spoke.','edited_text':'Jane spoke.',
                                              'edits':[{'start':0,'end':5,'original':'Alice','replacement':'Jane'}],
                                              'status':'planned'})
                else:
                    if stage=='f3va_seca':self.assertTrue((job/'f3va.wav').is_file())
                    shutil.copyfile(source,job/('original.wav' if stage=='normalise' else stage+'.wav'))
            with patch('submission_app.pipeline.subprocess.run',side_effect=execute):
                result=run_pipeline(source,'Alice spoke.','all',job,config)
            self.assertEqual(stages,['normalise','f3va','plan','seca','f3va_seca'])
            self.assertEqual(result['device'], 'cpu')
            self.assertEqual(result['cpu_threads'], 3)
            self.assertEqual(result['conditions']['seca']['reference'],'Jane spoke.')
            self.assertEqual(result['conditions']['f3va']['reference'],'Alice spoke.')
            self.assertTrue((job/'result.zip').is_file())
            with self.assertRaisesRegex(ValueError,'fresh'):
                run_pipeline(source,'Alice spoke.','all',job,config)

    def test_cpu_benchmark_keeps_local_config_and_requires_real_edits(self):
        from scripts import benchmark_cpu
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = root / 'local.json'
            write_json(config, dict(asset_root='../assets', f3_python=sys.executable,
                                    seca_python=sys.executable, device='cuda'))
            def simulate(audio, text, mode, job, local_config, progress):
                self.assertEqual(load_config(local_config)['device'], 'cpu')
                self.assertEqual(mode, 'all')
                progress('plan')
                return dict(device='cpu', edits=[], edited_text=text,
                            conditions={key: {'sha256': key} for key in CONDITIONS})
            with patch.object(benchmark_cpu, 'REPO', root), patch('builtins.print'), \
                    patch.object(benchmark_cpu, 'run_pipeline', side_effect=simulate), \
                    patch.object(sys, 'argv', ['benchmark_cpu.py', '--config', str(config)]):
                with self.assertRaisesRegex(RuntimeError, 'No text replacement'):
                    benchmark_cpu.main()
            self.assertEqual(load_config(config)['device'], 'cuda')
            stats = read_json(next((root / 'runs').glob('cpu-review-*/profile.json')))
            self.assertFalse(stats['passed'])
            self.assertEqual(stats['events'][0]['stage'], 'plan')

    def test_missing_transcript_rejected_before_model_execution(self):
        with self.assertRaisesRegex(ValueError,'transcript'):
            run_pipeline('missing.wav','','seca','unused','missing.json')

    def test_worker_failure_surfaces_stage_traceback_without_result(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);bundle=root/'assets';bundle.mkdir()
            (bundle/'weight').write_bytes(b'x')
            write_json(bundle/'manifest.json',{'schema':1,'files':{'weight':{'bytes':1,'sha256':sha256(bundle/'weight')}}})
            config=root/'config.json'
            write_json(config,{'asset_root':str(bundle),'f3_python':sys.executable,'seca_python':sys.executable})
            job=root/'job'
            def fail(command, **kwargs):
                kwargs['stdout'].write(b'ModuleNotFoundError: missing_test_dependency\n')
                raise subprocess.CalledProcessError(1, command)
            with patch('submission_app.pipeline.subprocess.run',side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'missing_test_dependency'):
                    run_pipeline(REPO/'examples/tumulty-savage/01_ground_truth.wav','Alice spoke.','all',job,config)
            self.assertIn('stage: normalise', (job/'pipeline.log').read_text())
            self.assertFalse((job/'result.json').exists())


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.server = ReviewServer(('127.0.0.1',0), REPO/'configs/missing.json', cls.temp.name)
        cls.url = 'http://127.0.0.1:'+str(cls.server.server_port)
        cls.thread = threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.temp.cleanup()

    def test_pages_data_and_actual_wav(self):
        for path in ('/','/static/app.js','/static/style.css','/api/catalog','/api/results',
                     '/examples/tumulty-savage/03_seca.wav'):
            with urllib.request.urlopen(self.url+path) as response:
                self.assertEqual(response.status,200)
                self.assertTrue(response.read())

    def test_no_arbitrary_file_or_unknown_job_download(self):
        for path in ('/examples/../README.md','/jobs/unknown/result.json'):
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(self.url+path)

    def test_cross_origin_inference_rejected(self):
        req=urllib.request.Request(self.url+'/api/infer',b'{}',headers={
            'Content-Type':'application/json','Origin':'http://unrelated.example'},method='POST')
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(req)
        self.assertEqual(raised.exception.code,400)

    def test_failed_gpu_job_does_not_substitute_demo(self):
        source=REPO/'examples/tumulty-savage/01_ground_truth.wav'
        req=urllib.request.Request(self.url+'/api/infer',json.dumps({
            'mode':'all','text':'Alice spoke.','audio':base64.b64encode(source.read_bytes()).decode()
        }).encode(),headers={'Content-Type':'application/json'},method='POST')
        with urllib.request.urlopen(req) as response:
            uid=json.load(response)['id']
        import time
        for _ in range(100):
            state=self.server.jobs[uid]
            if state['status']!='running':break
            time.sleep(.01)
        self.assertEqual(state['status'],'failed')
        self.assertNotIn('result',state)
        self.assertFalse((Path(self.temp.name)/uid/'result.zip').exists())

    def test_rejected_upload_leaves_no_recording(self):
        initial = set(self.server.output.iterdir())
        req = urllib.request.Request(self.url+'/api/infer', json.dumps({
            'mode':'f3va', 'audio':base64.b64encode(b'x' * 100).decode()
        }).encode(), headers={'Content-Type':'application/json'})
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(req)
        self.assertEqual(raised.exception.code, 400)
        self.assertIn('PCM16', json.load(raised.exception)['error'])
        self.assertEqual(set(self.server.output.iterdir()), initial)


if __name__=='__main__':unittest.main()
