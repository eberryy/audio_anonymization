import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import prepare_seca_bert as preparation


class BERTCacheTests(unittest.TestCase):
    def test_complete_partial_promotes_without_request_including_previous_416_case(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            partial = path.with_name(path.name + ".curl.part")
            body = b"verified-model"
            partial.write_bytes(body)
            digest = hashlib.sha256(body).hexdigest()
            with patch.object(preparation.subprocess, "run") as run:
                preparation.fetch_file(path, path.name, "https://example.test", weights_sha256=digest)
            run.assert_not_called()
            self.assertEqual(path.read_bytes(), body)
            self.assertFalse(partial.exists())

    def test_tls_failure_reuses_partial_and_never_uses_unsupported_retry_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            calls = []
            body = b"complete-model"
            def run(command):
                calls.append(command)
                partial = Path(command[command.index("-o")+1])
                if len(calls) == 1:
                    partial.write_bytes(body[:4])
                    return SimpleNamespace(returncode=35)
                self.assertEqual(partial.read_bytes(), body[:4])
                partial.write_bytes(body)
                return SimpleNamespace(returncode=0)
            with patch.object(preparation.subprocess, "run", side_effect=run), \
                 patch.object(preparation.time, "sleep"):
                preparation.fetch_file(path, path.name, "https://mirror.test", attempts=2,
                                       weights_sha256=hashlib.sha256(body).hexdigest())
            self.assertEqual(path.read_bytes(), body)
            self.assertEqual(len(calls), 2)
            self.assertTrue(all("--retry-all-errors" not in c and "-C" in c for c in calls))
            self.assertTrue(all(preparation.REVISION in c[-1] for c in calls))
            self.assertTrue(all("Authorization" not in " ".join(c) for c in calls))

    def test_corrupt_completed_response_is_never_promoted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            def run(command):
                Path(command[command.index("-o")+1]).write_bytes(b"wrong-weights")
                return SimpleNamespace(returncode=0)
            with patch.object(preparation.subprocess, "run", side_effect=run):
                with self.assertRaises(RuntimeError):
                    preparation.fetch_file(path, path.name, "https://example.test", attempts=1)
            self.assertFalse(path.exists())
            self.assertEqual(len(list(path.parent.glob("*.invalid-*"))), 1)

    def test_valid_existing_model_is_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            body = b"model"
            path.write_bytes(body)
            with patch.object(preparation.subprocess, "run") as run:
                preparation.fetch_file(path, path.name, "https://example.test",
                                       weights_sha256=hashlib.sha256(body).hexdigest())
            run.assert_not_called()

    def test_metadata_rejects_html_truncation_and_wrong_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt"):
                path = root / name
                path.write_text("<html>blocked</html>")
                self.assertFalse(preparation.is_valid(path, name))
            config = {"model_type": "bert", "hidden_size": 768, "num_hidden_layers": 12,
                      "num_attention_heads": 12, "vocab_size": 30522}
            path = root / "config.json"
            path.write_text(json.dumps(config))
            self.assertTrue(preparation.is_valid(path, path.name))
            path.write_text(json.dumps(dict(config, hidden_size=1024)))
            self.assertFalse(preparation.is_valid(path, path.name))
            vocab = [f"token-{i}" for i in range(30522)]
            for word, i in preparation.SPECIAL.items():
                vocab[i] = word
            path = root / "vocab.txt"
            path.write_text("\n".join(vocab) + "\n")
            self.assertTrue(preparation.is_valid(path, path.name))
            path.write_text("\n".join(vocab[:-1]))
            self.assertFalse(preparation.is_valid(path, path.name))


if __name__ == "__main__":
    unittest.main()

