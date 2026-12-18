import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import complete_table3_asr as completion


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "runs").mkdir()
        self.repo = self.root / "repo"
        self.repo.mkdir()

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def run_fixture(self, name, condition="seca", status="complete", step=100, lr=0.015):
        directory = self.root / "runs" / name / "train"
        self.write(directory / "diagnostic.json", {
            "action": "train", "variant": "original", "base_lr": lr, "seed": 2026,
            "num_epochs": 30, "data_dir": str(self.root / "datasets" / ("asr100-" + condition.replace("_", "-")))})
        self.write(directory / "result.json", {"status": status, "step": step})
        (directory / "best-valid-exact.pt").write_bytes(b"exact-best")
        return directory

    def wer_fixture(self, directory, condition, checkpoint):
        path = directory / "wer/wer.json"
        self.write(path, {"config": {"condition": condition, "checkpoint": str(checkpoint),
                                    "sha256": completion.digest_file(checkpoint)},
                          "wer_percent": {"test-clean": 8.0, "test-other": 21.0}})
        return path

    def test_discovers_by_actual_data_not_misleading_directory_name(self):
        wanted = self.run_fixture("asr100-f3va-seca.misnamed", condition="seca")
        self.run_fixture("asr100-seca.wrong", condition="f3va_seca", step=900)
        self.run_fixture("asr100-seca.old-lr", lr=0.035)
        rows = completion.training_runs(self.root, "seca")
        self.assertEqual([r["directory"] for r in rows], [wanted])

    def test_complete_run_is_preferred_over_newer_incomplete_attempt(self):
        wanted = self.run_fixture("asr100-seca.complete", step=500)
        self.run_fixture("asr100-seca.interrupted", status="running", step=700)
        self.assertEqual(completion.select_training(completion.training_runs(self.root, "seca"))["directory"], wanted)

    def test_missing_exact_best_is_error_not_fresh_retraining(self):
        directory = self.run_fixture("asr100-seca.missing")
        (directory / "best-valid-exact.pt").unlink()
        with patch.object(completion.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "missing exact best"):
                completion.finish_condition(self.root, "seca", self.repo, "python")
        run.assert_not_called()

    def test_cached_wer_reuses_correct_condition_exact_checkpoint_and_hash(self):
        directory = self.run_fixture("asr100-seca.done")
        checkpoint = directory / "best-valid-exact.pt"
        expected = self.wer_fixture(self.root / "runs/asr100-seca-eval.saved", "seca", checkpoint)
        self.wer_fixture(self.root / "runs/asr100-seca-eval.foreign", "f3va_seca", checkpoint)
        with patch.object(completion.subprocess, "run") as run, patch.object(completion, "require_idle_asr") as idle:
            actual = completion.finish_condition(self.root, "seca", self.repo, "python")
        self.assertEqual(actual, expected)
        run.assert_not_called()
        idle.assert_not_called()
        checkpoint.write_bytes(b"changed")
        self.assertIsNone(completion.cached_wer(self.root, "seca", checkpoint))

    def test_missing_wer_decodes_without_training_or_preparing(self):
        directory = self.run_fixture("asr100-f3va-seca.done", condition="f3va_seca")
        calls = []
        def run(command, **kw):
            calls.append((command, kw["env"]))
            env = kw["env"]
            self.wer_fixture(Path(env["SECA_ASR_EVAL_OUT"]), env["SECA_EVAL_CONDITION"], directory / "best-valid-exact.pt")
        with patch.object(completion.subprocess, "run", side_effect=run), patch.object(completion, "require_idle_asr"):
            completion.finish_condition(self.root, "f3va_seca", self.repo, "python")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][-1], "wer")
        self.assertEqual(calls[0][1]["ASR_TRAIN_DIR"], str(directory))

    def test_review_or_failed_runs_are_not_silently_resumed(self):
        for status in ("failed", "needs_review", "budget_exhausted"):
            row = {"directory": self.root, "result": {"status": status}}
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, "needs diagnosis"):
                completion.resume_checkpoint(row)

    def test_resume_uses_last_or_highest_official_step_not_best_weights(self):
        directory = self.run_fixture("asr100-seca.partial", status="running")
        row = completion.training_runs(self.root, "seca")[0]
        for step in (2000, 10000):
            (directory / f"checkpoint-{step}.pt").write_bytes(b"state")
        self.assertEqual(completion.resume_checkpoint(row).name, "checkpoint-10000.pt")
        (directory / "last.pt").write_bytes(b"newest-state")
        self.assertEqual(completion.resume_checkpoint(row).name, "last.pt")

    def test_active_asr_process_prevents_another_gpu_training(self):
        with patch.object(completion.subprocess, "check_output", return_value="123 python audit_f3va_asr_training.py train\n"):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                completion.require_idle_asr()

    def test_fresh_and_interrupted_runs_finish_then_decode_without_regenerating_audio(self):
        for resume in (False, True):
            with self.subTest(resume=resume), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "runs").mkdir()
                data = root / "datasets/asr100-seca"
                previous = root / "runs/asr100-seca.previous/train"
                config = {"action": "train", "variant": "original", "base_lr": 0.015,
                          "seed": 2026, "num_epochs": 30, "data_dir": str(data)}
                if resume:
                    self.write(previous / "diagnostic.json", config)
                    self.write(previous / "result.json", {"status": "running", "step": 10000})
                    (previous / "last.pt").write_bytes(b"original-state")
                calls = []
                def run(command, **kw):
                    calls.append(command)
                    if command[-1] == "prepare-seca":
                        self.write(data / "ready.json", {})
                    elif "--out-dir" in command:
                        out = Path(command[command.index("--out-dir") + 1])
                        self.write(out / "diagnostic.json", dict(config, action=command[3]))
                        self.write(out / "result.json", {"status": "complete", "step": 20000})
                        (out / "best-valid-exact.pt").write_bytes(b"trained-best")
                        self.assertEqual(command[3], "continue" if resume else "train")
                        self.assertEqual("--resume" in command, resume)
                    else:
                        env = kw["env"]
                        self.wer_fixture(Path(env["SECA_ASR_EVAL_OUT"]), "seca", Path(env["ASR_TRAIN_DIR"]) / "best-valid-exact.pt")
                with patch.object(completion.subprocess, "run", side_effect=run), \
                     patch.object(completion.subprocess, "check_output", return_value="/cuda/lib\n"), \
                     patch.object(completion, "require_idle_asr"):
                    path = completion.finish_condition(root, "seca", self.repo, "python")
                self.assertTrue(path.exists())
                self.assertEqual(len(calls), 2 if resume else 3)
                self.assertFalse(any(any("render-" in arg for arg in command) for command in calls))
                if resume:
                    self.assertEqual((previous / "last.pt").read_bytes(), b"original-state")


if __name__ == "__main__":
    unittest.main()
