import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import evaluate_f3va_utmos as u


class Tensor:
    def __init__(self, x): self.x = np.asarray(x)
    def unsqueeze(self, dim): return Tensor(np.expand_dims(self.x, dim))
    def to(self, device): return self
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def reshape(self, *shape): return Tensor(self.x.reshape(*shape))
    def numel(self): return self.x.size
    def all(self): return self.x.all()
    def item(self): return self.x.item()


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("original", "anonymized"):
            (self.root / f"{name}.wav").write_bytes(name.encode())

    def write(self, name, value):
        path = self.root / name
        u.atomic_json(path, value)
        return path

    def wer(self):
        return self.write("wer-robust.json", {"utterances": [
            {"utterance_id": "1-2-3", "scores": {
                v: {"audio": f"{v}.wav"} for v in ("original", "anonymized")}}]})

    def test_output_lock_blocks_competitors_then_releases(self):
        with u.output_lock(self.root):
            with self.assertRaisesRegex(ValueError, "Another UTMOS"):
                with u.output_lock(self.root):
                    self.fail("Concurrent writer acquired lock")
        with u.output_lock(self.root):
            pass

    def test_wer_relative_paths_and_missing(self):
        path = self.wer()
        rows, mode = u.collect(path)
        self.assertEqual(mode, "wer")
        self.assertEqual(rows[0]["audio"], str(self.root / "original.wav"))
        (self.root / "anonymized.wav").unlink()
        with self.assertRaises(FileNotFoundError): u.collect(path)

    def test_duplicate_and_incomplete_pairs_rejected(self):
        path = self.wer()
        doc = u.load(path)
        doc["utterances"] *= 2
        u.atomic_json(path, doc)
        with self.assertRaisesRegex(ValueError, "Duplicate"): u.collect(path)
        doc["utterances"][1] = {"utterance_id": "4-5-6", "scores": {"original": {"audio": "original.wav"}}}
        u.atomic_json(path, doc)
        with self.assertRaisesRegex(ValueError, "Table IV requires"): u.collect(path)

    def test_tts_manifests_rejected(self):
        row = {"id": "1-2-3", "original_audio": "original.wav"}
        path = self.write("generated.json", {"rows": [dict(row, generated_audio="anonymized.wav")]})
        with self.assertRaisesRegex(ValueError, "Table IV"): u.collect(path)
        with self.assertRaisesRegex(ValueError, "No supported manifest"): u.manifest_path(self.root)

    def test_diagnostic_manifest_rejected(self):
        path = self.write("diagnostic.json", {"status": "completed", "rows": [
            {"id": "1", "split": split, "audio": {v: {"path": f"{v}.wav"}
             for v in ("original", "anonymized")}} for split in ("train", "dev")]})
        with self.assertRaisesRegex(ValueError, "Table IV"): u.collect(path)

    def test_summary_is_paired_and_split_specific(self):
        rows = [dict(id=uid, split=split, variant=v, utmos=score)
                for uid, split, v, score in [("a", "train", "original", 4),
                    ("b", "train", "original", 3), ("a", "train", "generated", 2),
                    ("b", "train", "generated", 3), ("c", "dev", "original", 5),
                    ("c", "dev", "generated", 1)]]
        s = u.summary(rows)
        self.assertEqual(s["train"]["generated"]["mean"], 2.5)
        self.assertEqual(s["train"]["generated"]["paired_mean_delta_vs_original"], -1)
        self.assertEqual(s["dev"]["generated"]["paired_mean_delta_vs_original"], -4)
        self.assertIsNone(s["dev"]["generated"]["std"])

    def test_discovery_uses_existing_manifests_without_selecting_latest(self):
        tts = self.root / "runs/tts100-probe-original.abc"
        f3 = self.root / "runs/dit-600-joint-vq-500k/eval-full-anonymizer-test-clean.xyz"
        diagnostic = self.root / "runs/tts100-diagnostic.abc"
        empty = self.root / "runs/tts100-probe-original.empty"
        for path in (tts, f3, diagnostic, empty): path.mkdir(parents=True)
        (tts / "generated.json").write_text("{}")
        (tts / "wer-robust.json").write_text("{}")
        (f3 / "wer.json").write_text("{}")
        (f3 / "wer-robust.json").write_text("{}")
        (diagnostic / "diagnostic.json").write_text("{}")
        wanted = {f3 / "wer-robust.json"}
        for subset in ("test-other", "libritts-test-clean", "libritts-test-other"):
            folder = f3.parent / f"eval-full-anonymizer-{subset}.xyz"
            folder.mkdir()
            (folder / "wer.json").write_text("{}")
            wanted.add(folder / "wer.json")
        control = f3.parent / "eval-full-anonymizer-test-clean-w0.xyz"
        control.mkdir()
        (control / "wer.json").write_text("{}")
        self.assertEqual(set(u.discover(self.root)), wanted)
        with self.assertRaisesRegex(ValueError, "No evaluation manifests"):
            u.discover(self.root / "missing")

    def test_inference_orchestration_and_resume_with_fake_backend(self):
        # This verifies orchestration, not the real model or audio decoder.
        path = self.wer()
        rows, mode = u.collect(path)
        calls, rates, channels = [], [], []
        class Model:
            def to(self, device): return self
            def eval(self): return self
            def __call__(self, wave, rate):
                calls.append(rate)
                channels.append(wave.x.shape[0])
                return Tensor([4.0 - len(calls)])
        def resample(wave, source, target):
            rates.append((source, target))
            return wave
        torch = types.SimpleNamespace(set_num_threads=lambda n: None,
            cuda=types.SimpleNamespace(is_available=lambda: False),
            hub=types.SimpleNamespace(load=lambda *a, **k: Model()),
            from_numpy=Tensor, isfinite=lambda x: Tensor(np.isfinite(x.x)),
            manual_seed=lambda s: None, inference_mode=contextlib.nullcontext)
        sf = types.SimpleNamespace(read=lambda *a, **k: (np.ones((240, 2), dtype=np.float32), 24000))
        ta = types.SimpleNamespace(functional=types.SimpleNamespace(resample=resample))
        args = argparse.Namespace(threads=1, device="cpu", hub_dir=None, seed=2026, output=self.root / "output")
        with patch.dict("sys.modules", {"torch": torch, "torchaudio": ta, "soundfile": sf}), contextlib.redirect_stdout(io.StringIO()):
            u.evaluate(args, path, rows, mode)
            self.assertEqual(len(calls), 2)
            self.assertEqual(rates, [(24000, 16000)] * 2)
            self.assertEqual(channels, [1, 1])
            # Simulate an interruption after the first audio's saved score.
            u.atomic_json(args.output / "progress.json", u.load(args.output / "progress.json")[:1])
            u.evaluate(args, path, rows, mode)
            self.assertEqual(len(calls), 3)
            u.evaluate(args, path, rows, mode)
            self.assertEqual(len(calls), 3)
            self.assertTrue((args.output / "utmos.csv").is_file())
            args.seed = 42
            with self.assertRaisesRegex(ValueError, "settings changed"):
                u.evaluate(args, path, rows, mode)


if __name__ == "__main__":
    unittest.main()
