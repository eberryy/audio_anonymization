"""CPU tests: quality/control identity, data privacy protocols and report provenance."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import evaluate_tts_table3 as metrics
from evaluate_seca_ceer import inputs as content_inputs
from prepare_tts_secs import git_blob, weights_ready


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a, self.b = self.root / "original-probe", self.root / "f3va-probe"
        self.baseline = {"fixture": "paired-original-f3va-data", "count": 2}
        self.data_sha = metrics.digest_json(self.baseline)
        self.rows = []
        for i in range(2):
            uid = f"{i+100}-200-0001"
            prompt, target = self.root / f"prompt{i}.flac", self.root / f"target{i}.flac"
            prompt.write_bytes(f"original-prompt-{i}".encode())
            target.write_bytes(f"original-target-{i}".encode())
            self.rows.append({"id": uid, "speaker": str(i+100), "prompt_id": f"{i+100}-200-0000",
                              "text": "A short phrase.", "prompt_text": "A different sentence.",
                              "prompt_audio": str(prompt), "original_audio": str(target),
                              "source_files": {"prompt_audio": metrics.file_identity(prompt), "original_audio": metrics.file_identity(target)}})
        self.write_probe(self.a, "original", edits=2)
        self.write_probe(self.b, "anonymized", edits=3)
        self.args = SimpleNamespace(root=self.root, original_probe=self.a, f3va_probe=self.b,
                                    base_data=self.root / "base", output=self.root / "metrics", seed=2026)

    def write_probe(self, directory, variant, edits):
        directory.mkdir()
        training = {k: "same" for k in ("arch", "mel", "vocab_size", "seed", "epochs", "learning_rate", "batch_frames", "accumulation")}
        training.update(variant=variant, data=self.data_sha)
        config = {"rows": self.rows, "training_config": training, "generation": {"steps": 32, "seed": 2026}}
        generated, scored = [], []
        for r in self.rows:
            audio = directory / f"{r['id']}.wav"
            audio.write_bytes((r["id"] + variant).encode())
            generated.append(dict(r, generated_audio=str(audio), wav_sha256=metrics.digest_file(audio)))
            scored.append({"id": r["id"], "scores": {"original": {"audio": r["original_audio"]}, "generated": {"audio": str(audio)}}})
        self.save(directory / "config.json", config)
        self.save(directory / "generated.json", {"config": metrics.digest_json(config), "update": 200000, "rows": generated})
        self.save(directory / "wer-robust.json", {"generation_config": metrics.digest_json(config), "checkpoint_update": 200000,
                  "count": 2, "utterances": scored, "summary": {"original": {"wer_percent": 0, "edits": 0, "reference_words": 6},
                  "generated": {"wer_percent": 100*edits/6, "edits": edits, "reference_words": 6}}})

    def save(self, path, value): metrics.atomic_json(path, value)

    def rewrite(self, path, change):
        value = metrics.read(path)
        change(value)
        self.save(path, value)

    def test_original_control_is_trained_model_and_real_recording_stays_separate(self):
        result = metrics.quality_bundle(self.a, self.b)
        first = result["records"][0]
        self.assertEqual(first["prompt"], self.rows[0]["prompt_audio"])
        self.assertEqual(first["paths"]["real_audio"], self.rows[0]["original_audio"])
        self.assertTrue(first["paths"]["original"].startswith(str(self.a)))
        self.assertTrue(first["paths"]["f3va"].startswith(str(self.b)))
        self.assertEqual(result["wer"]["original"]["edits"], 2)
        self.assertEqual(result["wer"]["f3va"]["edits"], 3)
        self.assertEqual(result["wer"]["real_audio"]["edits"], 0)

    def test_mutated_waveform_or_wer_audio_is_rejected_before_model_loading(self):
        audio = self.b / (self.rows[0]["id"] + ".wav")
        original = audio.read_bytes()
        audio.write_bytes(b"different-waveform")
        with self.assertRaisesRegex(ValueError, "WAV changed"):
            metrics.quality_bundle(self.a, self.b)
        audio.write_bytes(original)
        self.rewrite(self.b / "wer-robust.json", lambda r: r["utterances"][0]["scores"]["generated"].update(audio="wrong.wav"))
        with self.assertRaisesRegex(ValueError, "different audio"):
            metrics.quality_bundle(self.a, self.b)

    def test_reference_identity_and_update_are_verified(self):
        self.rewrite(self.b / "generated.json", lambda r: r.update(update=100000))
        with self.assertRaisesRegex(ValueError, "200k"):
            metrics.quality_bundle(self.a, self.b)
        self.rewrite(self.b / "generated.json", lambda r: r.update(update=200000))
        Path(self.rows[0]["prompt_audio"]).write_bytes(b"new-source")
        with self.assertRaisesRegex(ValueError, "audio changed"):
            metrics.quality_bundle(self.a, self.b)

    def test_unmatched_training_configuration_or_probe_list_rejected(self):
        config = metrics.read(self.b / "config.json")
        config["training_config"]["seed"] = "other"
        self.save(self.b / "config.json", config)
        self.rewrite(self.b / "generated.json", lambda r: r.update(config=metrics.digest_json(config)))
        self.rewrite(self.b / "wer-robust.json", lambda r: r.update(generation_config=metrics.digest_json(config)))
        with self.assertRaisesRegex(ValueError, "configuration: seed"):
            metrics.quality_bundle(self.a, self.b)

    def test_prepare_requires_actual_training_dataset_and_reuses_without_touching_probes(self):
        snapshot = {p: p.read_bytes() for d in (self.a, self.b) for p in d.iterdir()}
        with patch("train_f3va_tts.data_check", return_value={"different": "corpus"}):
            with self.assertRaisesRegex(ValueError, "same prepared dataset"):
                metrics.prepare(self.args)
        with patch("train_f3va_tts.data_check", return_value=self.baseline):
            metrics.prepare(self.args)
            metrics.prepare(self.args)
        self.assertEqual(metrics.read(self.args.output / "config.json")["training_data"], self.data_sha)
        self.assertEqual(snapshot, {p: p.read_bytes() for d in (self.a, self.b) for p in d.iterdir()})

    def test_content_protocol_is_libritts_train_pii_and_disjoint_from_fitting(self):
        rows, plans, genders = [], [], {}
        for s in range(4):
            speaker = str(s+1000)
            genders[speaker] = "M" if s < 2 else "F"
            for i in range(9):
                uid = f"{speaker}_001_00000{i}_000000"
                text = f"Speaker {speaker} passage {i}."
                rows.append({"id": uid, "speaker": speaker, "text": text, "edited_text": text, "edited": False,
                             "paths": {"original": "native.wav", "f3va": "anonymous.wav"}})
                plans.append({"id": uid, "text": text, "transcript_source": "ground_truth",
                              "detected_entities": [{"label": "PER"}] if i < 3 else [], "edits": []})
        path = self.root / "plans.jsonl"
        path.write_text("".join(json.dumps(p) + "\n" for p in plans), encoding="utf-8")
        self.args.output.mkdir()
        self.args.plans = path
        source = {"base_complete": self.data_sha, "corpus": "LibriTTS train-clean-100"}
        with patch.object(metrics, "privacy_rows", return_value=(rows, genders, source)):
            metrics.content(self.args)
        _, protocol, records = content_inputs(SimpleNamespace(out_dir=self.args.output))
        self.assertEqual(protocol["conditions"], ["original", "f3va"])
        probes = {uid for ids in protocol["probes"].values() for uid in ids}
        self.assertEqual(len(probes), 8)
        self.assertEqual(len(protocol["trials"]), 16)
        self.assertFalse(probes & set(protocol["train_ids"]))
        self.assertFalse(probes & set(protocol["dev_ids"]))
        self.assertTrue(all(records[uid]["pii"] for uid in probes))
        self.assertTrue(all(set(r["paths"]) == {"original", "f3va"} for r in records.values()))
        self.assertFalse(probes & {r["id"] for r in self.rows})

    def report_fixture(self):
        with patch("train_f3va_tts.data_check", return_value=self.baseline):
            metrics.prepare(self.args)
        bundle = metrics.utility(self.args)
        score = {v: {"mean": 0.5, "count": 2} for v in metrics.QUALITY}
        self.save(self.args.output / "secs.json", {"quality": metrics.digest_json(bundle), "summary": score})
        self.save(self.args.output / "utmos/utmos.json", {"config": {"quality": metrics.digest_json(bundle)}, "summary": score})
        for name in ("aeer/a-eer.json", "c-eer.json"):
            self.save(self.args.output / name, {"source": {"base_complete": self.data_sha},
                       "summary": {"original": {"eer_percent": 1.0}, "f3va": {"eer_percent": 55.0}}})

    def test_summary_does_not_assign_training_privacy_to_real_test_audio(self):
        self.report_fixture()
        metrics.summary(self.args)
        result = metrics.read(self.args.output / "summary.json")
        self.assertEqual(result["summary"]["original"]["a_eer_percent"], 1)
        self.assertEqual(result["summary"]["f3va"]["a_eer_percent"], 55)
        self.assertIsNone(result["summary"]["real_audio"]["a_eer_percent"])
        self.assertIsNone(result["summary"]["real_audio"]["c_eer_percent"])
        self.assertEqual(result["summary"]["f3va"]["quality_utterances"], 2)

    def test_summary_rejects_foreign_corpus_or_incomplete_metric(self):
        self.report_fixture()
        self.rewrite(self.args.output / "c-eer.json", lambda r: r["source"].update(base_complete="asr100"))
        with self.assertRaisesRegex(ValueError, "different quality or training-data"):
            metrics.summary(self.args)
        self.rewrite(self.args.output / "c-eer.json", lambda r: r["source"].update(base_complete=self.data_sha))
        self.rewrite(self.args.output / "secs.json", lambda r: r["summary"]["f3va"].update(count=1))
        with self.assertRaisesRegex(ValueError, "Incomplete quality"):
            metrics.summary(self.args)

    def test_asset_integrity_rejects_html_and_truncated_zip(self):
        path = self.root / "weights.pth"
        path.write_bytes(b"<html>failed transfer</html>")
        self.assertFalse(weights_ready(path, minimum_bytes=0))
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("archive/data.pkl", b"fixture")
        self.assertTrue(weights_ready(path, minimum_bytes=0))
        path.write_bytes(path.read_bytes()[:-12])
        self.assertFalse(weights_ready(path, minimum_bytes=0))
        path.write_bytes(b"hello\n")
        self.assertEqual(git_blob(path), "ce013625030ba8dba906f756967f9e9ca394464a")


if __name__ == "__main__":
    unittest.main()
