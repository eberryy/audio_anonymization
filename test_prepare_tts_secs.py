"""Exercise actual transfer recovery decisions with tiny local fixtures, no network."""
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import prepare_tts_secs as assets


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.content = b"legacy-serialization-fixture-with-no-zip-header"
        self.name = "wavlm_large.pt"
        self.spec = {"repo": "provider/model", "revision": "fixed-commit", "bytes": len(self.content),
                     "sha256": hashlib.sha256(self.content).hexdigest()}

    def test_hash_verified_old_format_is_not_rejected_for_lacking_zip(self):
        path = self.root / self.name
        path.write_bytes(self.content)
        with patch.dict(assets.WEIGHTS, {self.name: self.spec}):
            self.assertTrue(assets.weights_ready(path, minimum_bytes=0))
            path.write_bytes(self.content[:-1])
            self.assertFalse(assets.matches_download(path, self.spec))

    def test_interrupted_curl_switches_endpoint_and_resumes_exact_same_partial(self):
        partial = self.root / (self.name + ".hf.part")
        calls = []
        def curl(command):
            self.assertIn("-C", command)
            self.assertNotIn("--retry-all-errors", command)
            self.assertNotIn("-k", command)
            calls.append(command)
            if len(calls) == 1:
                partial.write_bytes(self.content[:11])
                return SimpleNamespace(returncode=35)
            self.assertEqual(partial.read_bytes(), self.content[:11])
            partial.write_bytes(self.content)
            return SimpleNamespace(returncode=0)
        with patch.object(assets.subprocess, "run", side_effect=curl), patch.object(assets.time, "sleep"):
            result = assets.fetch_weight(self.root, self.name, self.spec, "https://hf-mirror.com", attempts=2)
        self.assertEqual((self.root / self.name).read_bytes(), self.content)
        self.assertEqual(result["sha256"], self.spec["sha256"])
        self.assertTrue(calls[0][-1].startswith("https://hf-mirror.com/"))
        self.assertTrue(calls[1][-1].startswith("https://huggingface.co/"))

    def test_old_google_drive_partial_is_preserved_not_appended_to_hf_stream(self):
        old = self.root / (self.name + ".part")
        old.write_bytes(b"unverified-google-drive-bytes")
        def curl(command):
            target = Path(command[command.index("-o")+1])
            self.assertNotEqual(target, old)
            target.write_bytes(self.content)
            return SimpleNamespace(returncode=0)
        with patch.object(assets.subprocess, "run", side_effect=curl):
            assets.fetch_weight(self.root, self.name, self.spec, "https://hf-mirror.com", attempts=1)
        self.assertEqual(old.read_bytes(), b"unverified-google-drive-bytes")

    def test_completed_hf_partial_is_promoted_without_another_request_or_416(self):
        (self.root / (self.name + ".hf.part")).write_bytes(self.content)
        with patch.object(assets.subprocess, "run") as call:
            assets.fetch_weight(self.root, self.name, self.spec, "https://hf-mirror.com", attempts=1)
        call.assert_not_called()
        self.assertEqual((self.root / self.name).read_bytes(), self.content)

    def test_full_wrong_hash_is_backed_up_and_clean_retry_never_mixes_bytes(self):
        partial = self.root / (self.name + ".hf.part")
        bad = b"x" * len(self.content)
        partial.write_bytes(bad)
        def curl(command):
            self.assertFalse(partial.exists())
            partial.write_bytes(self.content)
            return SimpleNamespace(returncode=0)
        with patch.object(assets.subprocess, "run", side_effect=curl):
            assets.fetch_weight(self.root, self.name, self.spec, "https://hf-mirror.com", attempts=1)
        self.assertEqual(next(self.root.glob("*.invalid-*")).read_bytes(), bad)

    def test_http_200_error_page_is_not_accepted_and_is_preserved(self):
        partial = self.root / (self.name + ".hf.part")
        def curl(command):
            partial.write_bytes(b"<html>quota</html>")
            return SimpleNamespace(returncode=0)
        with patch.object(assets.subprocess, "run", side_effect=curl):
            with self.assertRaisesRegex(RuntimeError, "resumable HF partial"):
                assets.fetch_weight(self.root, self.name, self.spec, "https://hf-mirror.com", attempts=1)
        self.assertFalse((self.root / self.name).exists())
        self.assertEqual(next(self.root.glob("*.invalid-*")).read_bytes(), b"<html>quota</html>")

    def test_failed_connection_keeps_resumable_bytes(self):
        partial = self.root / (self.name + ".hf.part")
        partial.write_bytes(self.content[:9])
        with patch.object(assets.subprocess, "run", return_value=SimpleNamespace(returncode=35)):
            with self.assertRaises(RuntimeError):
                assets.fetch_weight(self.root, self.name, self.spec, "https://hf-mirror.com", attempts=1)
        self.assertEqual(partial.read_bytes(), self.content[:9])


if __name__ == "__main__":
    unittest.main()
