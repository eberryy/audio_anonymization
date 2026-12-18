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
    def test_git_blob_digest_matches_git_and_known_empty_blob(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            path.write_bytes(b"")
            self.assertEqual(preparation.git_blob_sha1(path), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
            path.write_bytes(b'{"model":{"vocab":{"[UNK]":100}}}\n')
            expected = subprocess.check_output(["git", "hash-object", "--no-filters", str(path)], text=True).strip()
            self.assertEqual(preparation.git_blob_sha1(path), expected)

    def test_tokenizer_uses_pinned_bytes_without_requiring_model_type_field(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            # Synthetic legacy-format fixture, deliberately lacking model.type.
            body = b'{"model":{"unk_token":"[UNK]","vocab":{"[UNK]":100}}}\n'
            path.write_bytes(body)
            expected = subprocess.check_output(["git", "hash-object", "--no-filters", str(path)], text=True).strip()
            with patch.object(preparation, "TOKENIZER_BLOB_SHA1", expected):
                preparation.verify_file(path, path.name)
                path.write_bytes(body[:-3])
                self.assertFalse(preparation.is_valid(path, path.name))
                path.write_bytes(body.replace(b"100", b"101"))
                self.assertFalse(preparation.is_valid(path, path.name))

    def test_recovers_previously_quarantined_tokenizer_without_request(self):
        for suffix in (".invalid-1", ".curl.part.invalid-1"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "tokenizer.json"
                retained = path.with_name(path.name + suffix)
                retained.write_bytes(b'{"model":{"vocab":{"[UNK]":100}}}\n')
                expected = subprocess.check_output(["git", "hash-object", "--no-filters", str(retained)], text=True).strip()
                partial = path.with_name(path.name + ".curl.part")
                partial.write_bytes(b"incomplete")
                corrupt = path.with_name(path.name + ".curl.part.invalid-0")
                corrupt.write_bytes(b"<html>blocked</html>")
                body = retained.read_bytes()
                with patch.object(preparation, "TOKENIZER_BLOB_SHA1", expected), \
                     patch.object(preparation.subprocess, "run") as run:
                    preparation.fetch_file(path, path.name, "https://example.test")
                run.assert_not_called()
                self.assertEqual(path.read_bytes(), body)
                self.assertEqual(partial.read_bytes(), b"incomplete")
                self.assertTrue(corrupt.exists())

    def test_curl_zero_validation_failure_reports_actual_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            def run(command):
                Path(command[command.index("-o")+1]).write_bytes(b"<html>blocked</html>")
                return SimpleNamespace(returncode=0)
            with patch.object(preparation.subprocess, "run", side_effect=run):
                with self.assertRaisesRegex(RuntimeError, "curl=0; validation=BERT tokenizer Git blob mismatch"):
                    preparation.fetch_file(path, path.name, "https://example.test", attempts=1)
            self.assertFalse(path.exists())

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
