import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from submission_app.core import CONDITIONS, REPO, read_json, sha256, wav_info, write_json
from submission_app.downstream import compare, inputs, run_job, synthesis_plan, verify
from scripts.export_demo import build


class DownstreamTests(unittest.TestCase):
    def run_simulation(self, root, exits, cpu_only=False):
        source = REPO / 'examples/downstream/6930-75918-0002.wav'
        (root / 'input.wav').write_bytes(source.read_bytes())
        write_json(root / 'downstream/manifest.json', {})
        write_json(root / 'config.json', dict(device='cuda', asset_root=str(root / 'runtime'),
                                               f3_python='f3', seca_python='seca'))
        self.history = []
        self.commands = []
        exits = iter(exits)

        class Worker:
            def __enter__(worker):
                return worker

            def __exit__(worker, *args):
                pass

            def poll(worker):
                return worker.returncode

        def start(cmd, **options):
            self.commands.append((cmd, options['env']))
            worker = Worker()
            worker.returncode = next(exits)
            write_json(root / 'stage.json', {'stage': 'original'})
            options['stdout'].write(b'tts original cuda\n')
            if not worker.returncode:
                write_json(root / 'result.json', {})
                for name in CONDITIONS:
                    (root / (name + '.wav')).write_bytes(source.read_bytes())
            elif worker.returncode == 1:
                options['stdout'].write(b'ValueError: invalid duration\n')
            return worker

        with patch('submission_app.downstream.subprocess.Popen', side_effect=start):
            return run_job(root, root / 'config.json', inputs('tts', 'Hello', 'World'),
                           self.history.append, cpu_only=cpu_only)

    def test_native_cuda_failure_retries_once_with_a_new_process(self):
        with tempfile.TemporaryDirectory() as d:
            result = self.run_simulation(Path(d), [0xC0000409, 0])
            self.assertEqual([a['exit_code'] for a in result['attempts']], ['0xC0000409', '0x00000000'])
            self.assertIn('retry:loading', self.history)
            self.assertEqual(len(self.commands), 2)
            self.assertEqual(self.commands[1][1]['CUDA_LAUNCH_BLOCKING'], '1')
            self.assertIn('0xC0000409', (Path(d)/'pipeline.log').read_text())

    def test_second_failure_reports_stage_and_code(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, 'TTS / original .*0xC0000409'):
                self.run_simulation(Path(d), [-1073740791, 0xC0000409])
            self.assertEqual(len(self.commands), 2)
            self.assertFalse((Path(d)/'result.zip').exists())

    def test_python_errors_do_not_retry_and_cpu_override_is_local(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, 'ValueError: invalid duration'):
                self.run_simulation(Path(d), [1], cpu_only=True)
            self.assertEqual(len(self.commands), 1)
            self.assertEqual(self.commands[0][0][-1], 'cpu')
            self.assertEqual(self.commands[0][1]['CUDA_VISIBLE_DEVICES'], '-1')
            self.assertEqual(read_json(Path(d)/'config.json')['device'], 'cuda')

    def test_alignment(self):
        self.assertIsNone(compare("", "without a reference"))
        a = compare("Don't stop! It is you.", "DON’T GO IT IS")
        self.assertEqual((a["edits"], a["words"], a["wer"]), (2, 5, 40.0))
        self.assertEqual([x[0] for x in a["alignment"]], ["ok", "sub", "ok", "ok", "del"])
        self.assertEqual(compare("I", "Yes I did")["wer"], 200)
        self.assertEqual(compare("hello", "")["wer"], 100)

    def test_input_contract(self):
        self.assertEqual(inputs("asr", "", "ignored")["target"], "")
        self.assertEqual(inputs("tts", " It’s me. ", "Hi!")["text"], "It's me.")
        for pair in [("", "Hello"), ("Hello", ""), ("Hi", "12"), ("a" * 601, "Test")]:
            with self.assertRaises(ValueError):
                inputs("tts", *pair)

    def test_tts_duration_changes_only_the_generated_segment(self):
        prompt, target = "A" * 112, "B" * 38
        text, total = synthesis_plan(prompt, target, 787)
        self.assertEqual(text, prompt + "  " + target)
        self.assertEqual(total - 787, 271)
        self.assertEqual(synthesis_plan(prompt, target, 787, 1.2), (text, 787 + 325))
        self.assertEqual(synthesis_plan(prompt, target, 787, 1.4), (text, 787 + 379))
        self.assertEqual(synthesis_plan(prompt, "B" * 50, 787)[1] - 787, 355)
        with self.assertRaisesRegex(ValueError, "40"):
            synthesis_plan("Hello", "World", 1800, 1.4)

    def test_tts_duration_input(self):
        self.assertEqual(inputs("tts", "Hello", "World")["duration_scale"], 1)
        for bad in (True, "1.2", None, 0, -1, 2, float("nan")):
            with self.assertRaises(ValueError):
                inputs("tts", "Hello", "World", bad)

    def test_assets_checked_before_loading(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "weights"
            path.write_bytes(b"a")
            manifest = {"files": {"weights": {"sha256": sha256(path), "bytes": 1}}}
            self.assertEqual(verify(root, manifest, path.name), path)
            path.write_bytes(b"b")
            with self.assertRaises(ValueError):
                verify(root, manifest, path.name)
            with self.assertRaises(ValueError):
                verify(root, manifest, "../outside")

    def test_saved_asr_and_audio(self):
        root = REPO / "examples/downstream"
        for task in ["tts", "asr"]:
            info = read_json(root / (task + ".json"))
            self.assertEqual(info["task"], task)
            self.assertEqual(tuple(info["conditions"]), CONDITIONS)
            self.assertEqual(wav_info(root / info["input"])["sample_rate"], 16000)
            self.assertEqual(len({c["weights_sha256"] for c in info["conditions"].values()}), 4)
            if task == "asr":
                for item in info["conditions"].values():
                    self.assertEqual(item["score"], compare(info["text"], item["transcript"]))
            else:
                paths = [root / c["file"] for c in info["conditions"].values()]
                self.assertEqual(len({sha256(p) for p in paths}), 4)
                for path in paths:
                    self.assertEqual(wav_info(path)["sample_rate"], 24000)

    def test_offline_demo(self):
        html = build()
        self.assertIn('data-tab="asr"', html)
        self.assertIn('data-tab="tts"', html)
        self.assertNotIn('data-tab="infer"', html)
        self.assertNotIn('src="/static/', html)
        self.assertEqual(html.count("data:audio/wav;base64,"), 10)
