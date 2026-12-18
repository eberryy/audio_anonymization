"""Checks for ASR pairing, data integrity and safe resumption without GPU packages."""

import argparse
import json
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import prepare_f3va_asr as asr


class ASRPreparationTests(unittest.TestCase):
    def setUp(self):
        workspace = Path(__file__).resolve().parent
        self.temporary = tempfile.TemporaryDirectory(dir=workspace)
        self.root = Path(self.temporary.name).resolve()
        assert self.root.is_relative_to(workspace)
        self.addCleanup(self.temporary.cleanup)

    def make_source(self):
        chapter = self.root / "audio/train-clean-100/1/2"
        chapter.mkdir(parents=True)
        (chapter / "1-2-0001.flac").write_bytes(b"test")
        transcript = chapter / "1-2.trans.txt"
        transcript.write_text("1-2-0001 HELLO WORLD\n", encoding="utf-8")
        return chapter, transcript

    def test_transcript_pairing_and_incomplete_audio_fail_before_export(self):
        chapter, transcript = self.make_source()
        rows = asr.read_records(self.root / "audio", "train-clean-100", 1)
        self.assertEqual([(r["id"], r["text"]) for r in rows], [("1-2-0001", "HELLO WORLD")])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            asr.read_records(self.root / "audio", "train-clean-100", 2)
        transcript.write_text("1-2-0001 HELLO\n1-2-0001 WORLD\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            asr.read_records(self.root / "audio", "train-clean-100", 1)
        transcript.write_text("1-2-0001 HELLO\n")
        (chapter / "1-2-0002.flac").touch()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            asr.read_records(self.root / "audio", "train-clean-100", 1)

    def test_select_features_by_audio_ids_instead_of_sorted_prefix(self):
        directory = self.root / "features"
        directory.mkdir()
        for uid in ("1-2-0001", "1-2-0002", "9-8-0001"):
            (directory / f"{uid}.npz").touch()
        rows = [{"id": "9-8-0001"}, {"id": "1-2-0001"}]
        self.assertEqual([p.stem for p in asr.feature_paths(directory, rows)], [r["id"] for r in rows])
        with self.assertRaisesRegex(ValueError, "Missing"):
            asr.feature_paths(directory, [{"id": "7-8-0001"}])

    def test_resume_rejects_changed_weights_seed_or_data_and_untracked_output(self):
        path = self.root / "export/export.json"
        config = {"seed": 2026, "checkpoint": "hash-one", "selection": "first"}
        asr.config_guard(path, config)
        asr.config_guard(path, dict(config))
        for key in config:
            with self.assertRaisesRegex(ValueError, "Configuration changed"):
                asr.config_guard(path, {**config, key: "different"})
        untracked = self.root / "untracked"
        untracked.mkdir()
        (untracked / "existing.wav").touch()
        with self.assertRaisesRegex(ValueError, "Untracked"):
            asr.config_guard(untracked / "export.json", config)

    def test_truncated_wav_is_not_treated_as_completed(self):
        path = self.root / "sample.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 160)
        self.assertTrue(asr.wav_ready(path, 160))
        self.assertFalse(asr.wav_ready(path, 161))
        path.write_bytes(path.read_bytes()[:-2])
        self.assertFalse(asr.wav_ready(path, 160))

    def training_args(self, variant):
        data = self.root / "data"
        data.mkdir(exist_ok=True)
        asr.atomic_json(data / "data.json", {"selection": "paired", "musan": False})
        asr.atomic_json(data / "ready.json", {"config_sha256": asr.digest_json({"selection": "paired", "musan": False})})
        lang = data / "lang_bpe_500"
        lang.mkdir(exist_ok=True)
        (lang / "bpe.model").write_bytes(b"shared-tokenizer")
        return argparse.Namespace(action="train", icefall=self.root / "icefall", data_dir=data,
                                  exp_dir=self.root / "experiments", variant=variant, epochs=30,
                                  seed=2026, max_duration=200, num_workers=4, start_batch=0,
                                  base_lr=0.045, precision="fp16")

    @patch.object(asr, "run_command")
    @patch.object(asr, "recipe_root")
    def test_training_resumes_and_paired_config_cannot_silently_change(self, root, run):
        root.return_value = self.root / "icefall/egs/librispeech/ASR"
        args = self.training_args("original")
        asr.train_or_decode(args)
        experiment = args.exp_dir / args.variant
        (experiment / "epoch-2.pt").touch()
        (experiment / "epoch-9.pt").touch()
        asr.train_or_decode(args)
        command = run.call_args[0][0]
        self.assertEqual(command[command.index("--start-epoch") + 1], 10)
        self.assertEqual(command[command.index("--full-libri") + 1], 0)
        self.assertEqual(command[command.index("--on-the-fly-feats") + 1], 0)
        self.assertEqual(command[command.index("--base-lr") + 1], 0.045)
        anonymous = self.training_args("anonymized")
        asr.train_or_decode(anonymous)
        anonymous.max_duration = 100
        with self.assertRaisesRegex(ValueError, "Paired training configurations differ"):
            asr.train_or_decode(anonymous)
        args.start_batch = 12345
        asr.train_or_decode(args)
        command = run.call_args[0][0]
        self.assertEqual(command[command.index("--start-batch") + 1], 12345)

    @patch.object(asr, "run_command")
    @patch.object(asr, "recipe_root")
    def test_lower_lr_is_recorded_and_must_match_between_variants(self, root, run):
        root.return_value = self.root / "icefall/egs/librispeech/ASR"
        args = self.training_args("original")
        args.base_lr = 0.04
        asr.train_or_decode(args)
        command = run.call_args[0][0]
        self.assertEqual(command[command.index("--base-lr") + 1], 0.04)
        saved = json.loads((args.exp_dir / "original/experiment.json").read_text())
        self.assertEqual(saved["base_lr"], 0.04)
        other = self.training_args("anonymized")
        with self.assertRaisesRegex(ValueError, "Paired training configurations differ"):
            asr.train_or_decode(other)
        other.base_lr = 0.04
        asr.train_or_decode(other)
        args.base_lr = 0.035
        with self.assertRaisesRegex(ValueError, "Paired training configurations differ"):
            asr.train_or_decode(args)

    @patch.object(asr, "run_command")
    @patch.object(asr, "recipe_root")
    def test_bf16_flags_and_resume_pairing_guards(self, root, run):
        root.return_value = self.root / "icefall/egs/librispeech/ASR"
        args = self.training_args("original")
        args.precision = "bf16"
        args.base_lr = 0.035
        asr.train_or_decode(args)
        command = run.call_args[0][0]
        self.assertEqual(command[command.index("--use-fp16") + 1], 0)
        self.assertEqual(command[command.index("--use-bf16") + 1], 1)
        self.assertEqual(command[command.index("--base-lr") + 1], 0.035)
        saved = json.loads((args.exp_dir / "original/experiment.json").read_text())
        self.assertFalse(saved["use_fp16"])
        self.assertTrue(saved["use_bf16"])
        other = self.training_args("anonymized")
        other.base_lr = args.base_lr
        with self.assertRaisesRegex(ValueError, "Paired training configurations differ"):
            asr.train_or_decode(other)
        other.precision = "bf16"
        asr.train_or_decode(other)
        other.precision = "fp32"
        with self.assertRaisesRegex(ValueError, "Paired training configurations differ"):
            asr.train_or_decode(other)
        # Even without a paired run, a precision change cannot resume an old optimizer.
        (args.exp_dir / "anonymized/experiment.json").unlink()
        args.precision = "fp16"
        with self.assertRaisesRegex(ValueError, "Configuration changed"):
            asr.train_or_decode(args)

    def test_download_checksum_rejects_corrupt_archive(self):
        archive = self.root / "download.part"
        archive.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
            asr.validate_archive(archive, asr.ARCHIVE_MD5["dev-other"])

    def test_feature_audit_rejects_nonfinite_and_incomplete_input(self):
        args = argparse.Namespace(data_dir=self.root, variant="original")
        class Matrix:
            ndim, shape = 2, (10, 80)
            def min(self): return -20
            def max(self): return 15
        features = Matrix()
        cut = types.SimpleNamespace(id="bad-cut", load_features=lambda: features)
        fake_numpy = types.SimpleNamespace(isfinite=lambda x: types.SimpleNamespace(all=lambda: False))
        fake_lhotse = types.SimpleNamespace(load_manifest_lazy=lambda p: [cut])
        with patch.dict("sys.modules", {"numpy": fake_numpy, "lhotse": fake_lhotse}):
            with self.assertRaisesRegex(ValueError, "bad-cut"):
                asr.audit_features(args)
            fake_numpy.isfinite = lambda x: types.SimpleNamespace(all=lambda: True)
            with self.assertRaisesRegex(ValueError, "Incomplete training manifest"):
                asr.audit_features(args)
            with patch.dict(asr.COUNTS, {"train-clean-100": 1}):
                fake_lhotse.load_manifest_lazy = lambda p: [cut, cut, cut]
                asr.audit_features(args)

    @patch.object(asr, "run_command")
    @patch.object(asr, "recipe_root")
    def test_decode_selects_dev_best_epoch_and_disables_averaging(self, root, run):
        root.return_value = self.root / "icefall/egs/librispeech/ASR"
        args = self.training_args("anonymized")
        args.action = "decode"
        experiment = args.exp_dir / args.variant
        experiment.mkdir(parents=True)
        (experiment / "epoch-7.pt").touch()
        fake_torch = types.SimpleNamespace(load=lambda *a, **k: {"cur_epoch": 7})
        with patch.dict("sys.modules", {"torch": fake_torch}):
            asr.train_or_decode(args)
        command = run.call_args[0][0]
        self.assertEqual(command[command.index("--epoch") + 1], 7)
        self.assertEqual(command[command.index("--avg") + 1], 1)
        self.assertEqual(command[command.index("--use-averaged-model") + 1], 0)
        self.assertEqual(command[command.index("--manifest-dir") + 1], args.data_dir / "anonymized")


if __name__ == "__main__":
    unittest.main()
