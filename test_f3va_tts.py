"""CPU checks for dataset pairing, interrupted downloads and schedule/resume guards."""

import hashlib
import io
import json
import math
import subprocess
import tarfile
import tempfile
import unittest
import wave
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from prepare_f3va_asr import atomic_json, config_guard, digest_file, digest_json, file_identity
from prepare_f3va_tts import F5_REVISION, audio, extract_split, fetch_archive, paired_rows, read_records, wav_ready
from train_f3va_tts import (PRE_CLIP_FIX_CODES, checked_gradient_clip, data_check,
                            planned_updates, training_config_guard, validate_resume)


def write_wav(path, frames=24000, rate=24000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * frames)


class TTSTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def original(self):
        path = self.root / "LibriTTS/train-clean-100/10/20/10_20_000001_000001.wav"
        write_wav(path)
        path.with_suffix(".normalized.txt").write_text("Hello, world.", encoding="utf-8")
        return path

    def test_native_tts_text_and_exact_paired_durations(self):
        self.original()
        rows = read_records(self.root / "LibriTTS", "train-clean-100", expected=1)
        target = self.root / "export/wav" / f"{rows[0]['id']}.wav"
        write_wav(target)
        original, anonymous = paired_rows(rows, self.root / "export")
        self.assertEqual(original[0]["text"], "Hello, world.")
        self.assertEqual(original[0]["duration"], 1)
        self.assertEqual({k: v for k, v in original[0].items() if k != "audio_path"},
                         {k: v for k, v in anonymous[0].items() if k != "audio_path"})
        write_wav(target, frames=23999)
        with self.assertRaisesRegex(ValueError, "length-mismatched"):
            paired_rows(rows, self.root / "export")

    def test_audio_preparation_accepts_archive_wrappers_and_dot_prefix(self):
        original = self.original()
        split = "train-clean-100"
        uid = original.stem
        for i, wrapper in enumerate(("LibriTTS/", "./LibriTTS/", "", "./")):
            with self.subTest(wrapper=wrapper):
                archives = self.root / f"archives{i}"
                archives.mkdir()
                archive = archives / f"{split}.tar.gz"
                with tarfile.open(archive, "w:gz") as writer:
                    # No explicit directory members: selection must work for files too.
                    writer.add(original, arcname=f"{wrapper}{split}/10/20/{uid}.wav", recursive=False)
                    writer.add(original.with_suffix(".normalized.txt"),
                               arcname=f"{wrapper}{split}/10/20/{uid}.normalized.txt", recursive=False)
                    other = tarfile.TarInfo(f"{wrapper}test-clean/ignored.txt")
                    other.size = 1
                    writer.addfile(other, io.BytesIO(b"x"))
                checksum = hashlib.md5(archive.read_bytes()).hexdigest()
                output = self.root / f"output{i}"
                args = SimpleNamespace(audio_root=output, archives=archives, mirror="https://unused.test")
                with patch("prepare_f3va_tts.MD5", {split: checksum}), patch("prepare_f3va_tts.COUNTS", {split: 1}), patch("prepare_f3va_tts.subprocess.run") as run:
                    audio(args)
                    audio(args)  # Existing complete data must not be downloaded/extracted again.
                run.assert_not_called()
                self.assertEqual(read_records(output, split, expected=1)[0]["text"], "Hello, world.")
                self.assertFalse((output / "LibriTTS").exists())
                self.assertFalse((output / "test-clean").exists())

    def test_archive_traversal_is_rejected(self):
        archive = self.root / "unsafe.tar.gz"
        with tarfile.open(archive, "w:gz") as writer:
            item = tarfile.TarInfo("LibriTTS/train-clean-100/../../outside.txt")
            item.size = 1
            writer.addfile(item, io.BytesIO(b"x"))
        with self.assertRaisesRegex(ValueError, "Unsafe archive member"):
            extract_split(archive, self.root / "output", "train-clean-100")
        self.assertFalse((self.root / "outside.txt").exists())

    def test_reject_asr_rate_or_truncated_wave(self):
        path = self.original()
        write_wav(path, rate=16000)
        with self.assertRaisesRegex(ValueError, "24k"):
            read_records(self.root / "LibriTTS", "train-clean-100", expected=1)
        write_wav(path)
        path.write_bytes(path.read_bytes()[:-2])
        self.assertFalse(wav_ready(path, 24000))

    def test_missing_transcript_and_incomplete_split_fail(self):
        path = self.original()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            read_records(self.root / "LibriTTS", "train-clean-100", expected=2)
        path.with_suffix(".normalized.txt").unlink()
        with self.assertRaises(FileNotFoundError):
            read_records(self.root / "LibriTTS", "train-clean-100", expected=1)

    def test_tls_failure_resumes_and_verifies_before_rename(self):
        archive = self.root / "train.tar.gz"
        partial = archive.with_suffix(".gz.part")
        partial.write_bytes(b"prefix")
        commands = []
        def run(command):
            commands.append(command)
            if len(commands) == 1:
                self.assertEqual(partial.read_bytes(), b"prefix")
                return subprocess.CompletedProcess(command, 35)
            partial.write_bytes(b"prefix-suffix")
            return subprocess.CompletedProcess(command, 0)
        with patch("prepare_f3va_tts.subprocess.run", side_effect=run), patch("prepare_f3va_tts.time.sleep"):
            fetch_archive("https://example.test/train.tar.gz", archive, hashlib.md5(b"prefix-suffix").hexdigest())
        self.assertEqual(archive.read_bytes(), b"prefix-suffix")
        self.assertFalse(partial.exists())
        self.assertEqual(commands[0][commands[0].index("-C") + 1], "-")
        self.assertNotIn("--retry-all-errors", commands[0])

    def test_corrupt_completed_transfer_keeps_partial(self):
        archive = self.root / "train.tar.gz"
        partial = archive.with_suffix(".gz.part")
        partial.write_bytes(b"bad")
        with patch("prepare_f3va_tts.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
                fetch_archive("https://example.test/archive", archive, hashlib.md5(b"good").hexdigest())
        self.assertFalse(archive.exists())
        self.assertTrue(partial.exists())

    def test_already_complete_partial_is_promoted_without_network(self):
        archive = self.root / "train.tar.gz"
        partial = archive.with_suffix(".gz.part")
        partial.write_bytes(b"complete")
        with patch("prepare_f3va_tts.subprocess.run") as run:
            fetch_archive("https://example.test/archive", archive, hashlib.md5(b"complete").hexdigest())
        run.assert_not_called()
        self.assertEqual(archive.read_bytes(), b"complete")

    def test_fixed_target_schedule_includes_partial_accumulation(self):
        self.assertEqual(planned_updates(101, 8, 686, 2000), 13 * 686)
        with self.assertRaisesRegex(ValueError, "Warmup"):
            planned_updates(10, 8, 1, 2000)

    def test_pretrained_or_model_only_resume_is_refused(self):
        with self.assertRaises(ValueError):
            validate_resume({"ema_model_state_dict": {}})
        good = dict.fromkeys(("model_state_dict", "optimizer_state_dict", "ema_model_state_dict",
                              "scheduler_state_dict", "reproduction_rng"), {})
        validate_resume(dict(good, update=1000))

    def test_changed_training_target_is_refused(self):
        path = self.root / "experiment/config.json"
        config_guard(path, {"epochs": 686})
        config_guard(path, {"epochs": 686})
        with self.assertRaisesRegex(ValueError, "Configuration changed"):
            config_guard(path, {"epochs": 1000})

    def test_clip_uses_legacy_accelerate_signature_and_retains_return_value(self):
        calls = []
        def clip(parameters, max_norm, norm_type=2):
            calls.append((parameters, max_norm, norm_type))
            return 3.5
        parameters = iter(["parameter"])
        self.assertEqual(checked_gradient_clip(clip, parameters, 1.0, norm_type=2), 3.5)
        self.assertEqual(calls, [(parameters, 1.0, 2)])

    def test_nonfinite_norm_stops_before_optimizer_step(self):
        for value in (math.inf, -math.inf, math.nan, None):
            with self.subTest(norm=value):
                optimizer = SimpleNamespace(step=lambda: self.fail("Optimizer must not update"))
                with self.assertRaises(FloatingPointError):
                    checked_gradient_clip(lambda p, n: value, [], 1.0)
                    optimizer.step()

    def failed_zero_step_config(self):
        path = self.root / "experiment/config.json"
        old = {"code": sorted(PRE_CLIP_FIX_CODES)[0], "epochs": 686, "data": "fixed-data", "precision": "bf16"}
        new = dict(old, code="fixed-trainer-code")
        atomic_json(path, old)
        return path, old, new

    def migrate_config(self, path, config):
        with patch("train_f3va_tts.exclusive", side_effect=lambda p: nullcontext()):
            training_config_guard(path, config)

    def test_known_zero_step_config_is_backed_up_and_migrated(self):
        path, old, new = self.failed_zero_step_config()
        before = path.read_bytes()
        self.migrate_config(path, new)
        self.assertEqual(json.loads(path.read_text()), new)
        self.assertEqual((path.parent / "config.before-accelerate-clip-fix.json").read_bytes(), before)
        self.assertEqual(json.loads((path.parent / "config-migration.json").read_text())["update"], 0)
        self.migrate_config(path, new)
        self.assertEqual(json.loads(path.read_text()), new)

    def test_zero_step_migration_does_not_allow_changed_epochs_or_data(self):
        path, old, new = self.failed_zero_step_config()
        for key, value in (("epochs", 100), ("data", "different-data"), ("precision", "no")):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "configuration changed"):
                self.migrate_config(path, dict(new, **{key: value}))
        self.assertEqual(json.loads(path.read_text()), old)

    def test_zero_step_migration_rejects_unknown_source_code(self):
        path, old, new = self.failed_zero_step_config()
        atomic_json(path, dict(old, code="unrecognized-trainer"))
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            self.migrate_config(path, new)

    def test_zero_step_migration_rejects_checkpoint_or_training_progress(self):
        for name in ("model_last.pt", "model_500.pt.tmp", "loss.jsonl", "dev-loss.jsonl", "status.json"):
            with self.subTest(artifact=name):
                path, old, new = self.failed_zero_step_config()
                artifact = path.parent / name
                artifact.write_text("training artifact")
                with self.assertRaisesRegex(ValueError, "training artifacts"):
                    self.migrate_config(path, new)
                self.assertEqual(json.loads(path.read_text()), old)
                artifact.unlink()

    def test_training_data_checks_detect_waveform_replacement(self):
        source = self.original()
        rows = read_records(self.root / "LibriTTS", "train-clean-100", expected=1)
        export = self.root / "export"
        target = export / "wav" / f"{rows[0]['id']}.wav"
        write_wav(target)
        output = self.root / "prepared"
        output.mkdir()
        for variant in ("original", "anonymized"):
            atomic_json(output / variant / "duration.json", {"duration": [1]})
        (output / "vocab.txt").write_text(" \nH\n", encoding="utf-8")
        atomic_json(output / "selection.json", rows)
        config = {"f5_revision": F5_REVISION, "selection": digest_json(rows)}
        atomic_json(output / "config.json", config)
        complete = {"config": digest_json(config), "count": 1, "files": {},
                    "vocab": digest_file(output / "vocab.txt"), "export_dir": str(export),
                    "audio_identities": digest_json([[rows[0]["id"], file_identity(source), file_identity(target)]])}
        atomic_json(output / "complete.json", complete)
        data_check(output)
        write_wav(target, frames=25000)
        with self.assertRaisesRegex(ValueError, "waveform files changed"):
            data_check(output)


if __name__ == "__main__":
    unittest.main()
