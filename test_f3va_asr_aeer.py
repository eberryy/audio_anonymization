import copy
import io
import json
import tarfile
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import evaluate_f3va_asr_aeer as aeer


class ASRAEERTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        assert self.root.resolve().is_relative_to(Path(__file__).parent.resolve())

    @staticmethod
    def records():
        return [{"id": f"{speaker}-1-{i:04d}", "speaker": str(speaker), "seconds": seconds}
                for speaker in range(1, 5) for i, seconds in enumerate((5, 6, 10, 15, 4.9, 15.1))]

    @staticmethod
    def genders():
        return {"1": "M", "2": "M", "3": "F", "4": "F"}

    def test_deterministic_paired_trials_have_disjoint_enrollment_and_gender_balance(self):
        records = self.records()
        p = aeer.select_protocol(records, self.genders(), 2026)
        self.assertEqual(p, aeer.select_protocol(list(reversed(records)), self.genders(), 2026))
        all_probes = {uid for ids in p["probes"].values() for uid in ids}
        all_enrollment = {uid for ids in p["enrollment"].values() for uid in ids}
        self.assertFalse(all_probes & all_enrollment)
        self.assertEqual(len(all_probes), 8)
        self.assertEqual(len(all_enrollment), 8)
        self.assertEqual(len(p["trials"]), 16)
        seconds = {r["id"]: r["seconds"] for r in records}
        self.assertTrue(all(5 <= seconds[uid] <= 15 for uid in all_probes | all_enrollment))
        for speaker in p["enrollment"]:
            trials = [r for r in p["trials"] if r["enroll_speaker"] == speaker]
            positives = [r for r in trials if r["label"] == "target"]
            negatives = [r for r in trials if r["label"] == "nontarget"]
            self.assertEqual({r["probe_id"] for r in positives}, set(p["probes"][speaker]))
            self.assertEqual({r["probe_gender"] for r in negatives}, {"M", "F"})
            self.assertTrue(all(r["probe_speaker"] != speaker for r in negatives))

    def test_protocol_rejects_duplicate_ids_and_missing_gender(self):
        with self.assertRaises(ValueError):
            aeer.select_protocol(self.records() + self.records()[:1], self.genders(), 1)
        with self.assertRaises(ValueError):
            aeer.select_protocol(self.records(), self.genders() | {"1": "?"}, 1)
        with self.assertRaises(ValueError):
            aeer.select_protocol(self.records(), self.genders() | {"2": "F"}, 1)

    def test_mean_pooling_and_eer_keep_direction_and_ties(self):
        self.assertEqual(aeer.mean_template([[1, 0], [0, 2]]), aeer.normalise([1, 1]))
        for values in ([], [[0, 0]], [[1, 0], [-1, 0]]):
            with self.assertRaises(ValueError):
                aeer.mean_template(values)
        self.assertEqual(aeer.equal_error_rate([1], [0]), 0)
        self.assertEqual(aeer.equal_error_rate([0], [1]), 1)
        self.assertEqual(aeer.equal_error_rate([0], [0]), .5)

    def test_paired_scoring_reuses_the_same_trials_and_original_templates(self):
        p = aeer.select_protocol(self.records(), self.genders(), 3)
        templates = {str(s): [float(i == s - 1) for i in range(4)] for s in range(1, 5)}
        embeddings = {uid: {"original": templates[s], "anonymized": [1, 0, 0, 0]}
                      for s, uids in p["probes"].items() for uid in uids}
        summary, rows = aeer.score_trials(p, templates, embeddings)
        self.assertEqual(summary["original"]["a_eer_percent"], 0)
        self.assertEqual(summary["anonymized"]["a_eer_percent"], 50)
        self.assertEqual(summary["original"]["targets"], 8)
        self.assertEqual(summary["anonymized"]["nontargets"], 8)
        self.assertEqual([{k: v for k, v in r.items() if k != "scores"} for r in rows], p["trials"])

    def test_embedding_cache_resumes_without_loading_model_and_invalidates_changed_audio(self):
        audio = self.root / "sample.wav"
        audio.write_bytes(b"first audio")
        db = self.root / "cache.sqlite3"
        cache = aeer.EmbeddingCache(db, "model-a")
        factory = Mock(return_value=lambda path: [.3, .4])
        embed = aeer.CachedEmbedder(cache, factory)
        first = embed(audio)
        self.assertEqual(first, embed(audio))
        self.assertEqual((embed.computed, embed.hits), (1, 1))
        cache.close()
        cache = aeer.EmbeddingCache(db, "model-a")
        try:
            never = Mock(side_effect=AssertionError("Model should not load on a cache hit"))
            self.assertEqual(aeer.CachedEmbedder(cache, never)(audio), first)
            audio.write_bytes(b"changed audio with different size")
            self.assertIsNone(cache.get(audio))
        finally:
            cache.close()
        other = aeer.EmbeddingCache(db, "model-b")
        try:
            self.assertIsNone(other.get(audio))
        finally:
            other.close()

    def test_local_snapshot_detection_requires_every_pinned_model_file(self):
        cache = self.root / "cache/ecapa"
        snapshot = cache / aeer.HF_MODEL_DIR / "snapshots" / aeer.REVISION
        snapshot.mkdir(parents=True)
        for name in aeer.MODEL_FILES:
            (snapshot / name).touch()
        self.assertEqual(aeer.find_model_cache(self.root), cache.resolve())
        (snapshot / aeer.MODEL_FILES[-1]).unlink()
        with self.assertRaises(FileNotFoundError):
            aeer.find_model_cache(self.root, cache)

    def test_gender_metadata_can_be_read_from_an_existing_archive_without_extraction(self):
        archives = self.root / "archives"
        archives.mkdir()
        payload = b"; comment\n1 | M | train-clean-100\n2 | F | train-clean-100\n"
        with tarfile.open(archives / "train-clean-100.tar.gz", "w:gz") as archive:
            member = tarfile.TarInfo("LibriSpeech/SPEAKERS.TXT")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        self.assertEqual(aeer.read_genders(self.root / "unpacked", archives), {"1": "M", "2": "F"})
        self.assertFalse((self.root / "unpacked").exists())

    def test_complete_miniature_export_scores_and_second_run_reuses_every_embedding(self):
        audio_root, export_dir = self.root / "LibriSpeech", self.root / "export"
        (export_dir / "wav").mkdir(parents=True)
        for speaker in range(1, 5):
            chapter = audio_root / "train-clean-100" / str(speaker) / "1"
            chapter.mkdir(parents=True)
            texts = []
            for i in range(4):
                uid = f"{speaker}-1-{i:04d}"
                (chapter / f"{uid}.flac").write_bytes(b"original audio")
                texts.append(f"{uid} HELLO WORLD\n")
                with wave.open(str(export_dir / "wav" / f"{uid}.wav"), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(b"\0\0" * 160000)
            (chapter / f"{speaker}-1.trans.txt").write_text("".join(texts))
        (audio_root / "SPEAKERS.TXT").write_text("1 | M\n2 | M\n3 | F\n4 | F\n")
        records = aeer.read_records(audio_root, aeer.SPLIT, 16)
        original = copy.deepcopy(records)
        config = {"selection_sha256": aeer.digest_json(records)}
        for name, value in (("export.json", config), ("selection.json", records),
                            ("complete.json", {"count": 16, "config_sha256": aeer.digest_json(config)})):
            (export_dir / name).write_text(json.dumps(value))
        snapshot = self.root / "cache/ecapa" / aeer.HF_MODEL_DIR / "snapshots" / aeer.REVISION
        snapshot.mkdir(parents=True)
        for name in aeer.MODEL_FILES:
            (snapshot / name).touch()
        args = SimpleNamespace(root=self.root, audio_root=audio_root, export_dir=export_dir,
                               out_dir=self.root / "result", cache_dir=None, embedding_cache=None,
                               seed=2026, device="cpu")
        factory = Mock(return_value=lambda path: [float(i == int(path.stem.split("-")[0]) - 1) for i in range(4)])
        sf = SimpleNamespace(info=lambda path: SimpleNamespace(samplerate=16000, channels=1, frames=160000))
        with patch.dict("sys.modules", {"soundfile": sf}), patch.dict(aeer.COUNTS, {aeer.SPLIT: 16}), \
                patch.object(aeer, "EXPECTED_SPEAKERS", 4), patch.object(aeer.importlib.metadata, "version", return_value="test"), \
                patch.object(aeer, "make_embedder", factory), redirect_stdout(io.StringIO()):
            aeer.evaluate(args)
            first = json.loads((args.out_dir / "a-eer.json").read_text())
            aeer.evaluate(args)
            second = json.loads((args.out_dir / "a-eer.json").read_text())
        factory.assert_called_once()
        self.assertEqual(first, second)
        self.assertEqual(first["summary"]["original"]["a_eer_percent"], 0)
        self.assertEqual(aeer.read_records(audio_root, aeer.SPLIT, 16), original)


if __name__ == "__main__":
    unittest.main()
