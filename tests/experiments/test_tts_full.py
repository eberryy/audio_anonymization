"""Full-test orchestration contracts with tiny fixtures; no CUDA or model downloads."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import evaluate_tts_full as full


class FullTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = [{"id": f"{100+i}-200-0001", "speaker": str(100+i), "text": "A sentence.", "prompt_text": "A prompt."}
                     for i in range(3)]
        self.generated = {}
        for row in self.rows:
            path = self.root / f"{row['id']}.wav"
            path.write_bytes(row["id"].encode())
            self.generated[row["id"]] = dict(row, generated_audio=str(path), wav_sha256=full.digest_file(path))

    def test_default_models_do_not_route_seca_to_original_or_asr_data(self):
        specs = full.default_models(self.root)
        self.assertEqual(set(specs), set(full.CONDITIONS))
        self.assertEqual(len({s["checkpoint"] for s in specs.values()}), 4)
        self.assertEqual(specs["original"]["slot"], "original")
        self.assertEqual(specs["seca"]["slot"], "anonymized")
        self.assertTrue(specs["seca"]["data"].endswith("tts100-seca-f5"))
        self.assertTrue(specs["f3va_seca"]["data"].endswith("tts100-f3va-seca-f5"))
        self.assertFalse(any("asr100" in s["data"] for s in specs.values()))
        self.assertEqual(full.PAIR_COUNT, 1127)

    def test_validate_treatment_identity_cohort_and_shared_original_baseline(self):
        base = {"vocab": "vocab-hash"}
        complete = {"vocab": "vocab-hash", "condition": "seca"}
        spec = {"slot": "anonymized"}
        train = {"variant": "anonymized", "data": full.digest_json(complete),
                 "f5_revision": full.F5_REVISION, "official_config": "official-hash"}
        config = {"baseline": full.digest_json(base)}
        full.validate_training("seca", spec, train, complete, config, base, self.rows, self.rows, "vocab-hash", "official-hash")
        with self.assertRaisesRegex(ValueError, "baseline mismatch"):
            full.validate_training("f3va_seca", spec, train, complete, config, base, self.rows, self.rows, "vocab-hash", "official-hash")
        with self.assertRaisesRegex(ValueError, "cohort/order"):
            full.validate_training("seca", spec, train, complete, config, base, self.rows, self.rows[::-1], "vocab-hash", "official-hash")

    def preview(self):
        directory = self.root / "preview"
        spec = {"sha256": "200k-ema", "training_config": {"variant": "anonymized"}}
        config = {"checkpoint_sha256": "200k-ema", "training_config": spec["training_config"],
                  "generation": full.GENERATION, "official_pair_list_sha256": "fixed-list", "vocos": {"pin": "vocos"},
                  "rows": self.rows[:1]}
        full.atomic_json(directory / "config.json", config)
        full.atomic_json(directory / "generated.json", {"config": full.digest_json(config), "update": 200000,
                                                       "rows": [self.generated[self.rows[0]["id"]]]})
        return directory, spec, config

    def test_existing_probe_reused_only_for_identical_weights_generation_and_full_subset(self):
        directory, spec, config = self.preview()
        actual = full.reusable_preview(directory, spec, self.rows, "fixed-list", {"pin": "vocos"})
        self.assertEqual(set(actual), {self.rows[0]["id"]})
        with self.assertRaisesRegex(ValueError, "different model/settings"):
            full.reusable_preview(directory, dict(spec, sha256="other-checkpoint"), self.rows, "fixed-list", {"pin": "vocos"})
        with self.assertRaisesRegex(ValueError, "different model/settings"):
            full.reusable_preview(directory, spec, self.rows, "fixed-list", {"pin": "different-vocoder"})
        self.rows[0]["text"] = "A changed target."
        with self.assertRaisesRegex(ValueError, "selection changed"):
            full.reusable_preview(directory, spec, self.rows, "fixed-list", {"pin": "vocos"})

    def test_resume_imports_missing_preview_and_rerenders_only_corrupt_or_missing_audio(self):
        first, second, third = [r["id"] for r in self.rows]
        old = {first: self.generated[first]}
        preview = {second: self.generated[second]}
        saved, imported, pending = full.generation_state(self.rows, old, preview)
        self.assertEqual([r["id"] for r in imported], [second])
        self.assertEqual([r["id"] for r in pending], [third])
        Path(saved[first]["generated_audio"]).write_bytes(b"corrupted")
        _, imported, pending = full.generation_state(self.rows, saved, preview)
        self.assertEqual(imported, [])
        self.assertEqual([r["id"] for r in pending], [first, third])
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            full.generation_state(self.rows, {"foreign": {}}, {})

    def test_content_cache_shares_real_recordings_across_conditions_and_invalidates_audio_or_backend(self):
        path = self.root / "shared.flac"
        path.write_bytes(b"reference")
        calls = []
        def infer(audio, uid):
            calls.append((audio.read_bytes(), uid))
            return {"text": audio.read_text()}
        cache = full.ResultCache(self.root / "cache.sqlite3", {"model": "fixed", "seed": 2026})
        try:
            for _ in full.CONDITIONS:
                self.assertEqual(cache.get_or_compute("100-1-1", path, infer), {"text": "reference"})
            self.assertEqual(len(calls), 1)
            path.write_bytes(b"changed")
            cache.get_or_compute("100-1-1", path, infer)
            self.assertEqual(len(calls), 2)
        finally:
            cache.close()
        another = full.ResultCache(self.root / "cache.sqlite3", {"model": "different", "seed": 2026})
        try:
            another.get_or_compute("100-1-1", path, infer)
            self.assertEqual(len(calls), 3)
        finally:
            another.close()

    def wer_reports(self):
        reports = {}
        for v, edits in zip(full.CONDITIONS, (3, 4, 2, 1)):
            rows = []
            for r in self.rows:
                rows.append({"id": r["id"], "speaker": r["speaker"], "reference": r["text"], "words": 10,
                             "scores": {v: {"edits": edits}, "real_audio": {"edits": 0, "audio": r["id"]+".flac"}}})
            reports[v] = {"rows": rows[::-1]}
        return reports

    def test_wer_merge_matches_by_id_and_rejects_changed_references_or_partial_conditions(self):
        reports = self.wer_reports()
        merged = full.merge_wer(reports, [r["id"] for r in self.rows])
        self.assertEqual([r["id"] for r in merged], [r["id"] for r in self.rows])
        self.assertEqual(merged[0]["scores"]["f3va_seca"]["edits"], 1)
        reports["seca"]["rows"][0]["words"] = 11
        with self.assertRaisesRegex(ValueError, "references"):
            full.merge_wer(reports, [r["id"] for r in self.rows])
        reports = self.wer_reports()
        reports["f3va"]["rows"].pop()
        with self.assertRaisesRegex(ValueError, "Cohort differs"):
            full.merge_wer(reports, [r["id"] for r in self.rows])

    def test_paired_bootstrap_resamples_speakers_and_reports_direction_and_utterance_wins(self):
        rows = full.merge_wer(self.wer_reports(), [r["id"] for r in self.rows])
        # Two utterances of the same reader still count as one bootstrap cluster.
        rows[1]["speaker"] = rows[0]["speaker"]
        result = full.paired_differences(rows, repetitions=100)
        self.assertEqual(result["speakers"], 2)
        pair = result["pairs"]["f3va_seca_minus_original"]
        self.assertEqual(pair["delta_wer_percentage_points"], -20)
        self.assertEqual(pair["speaker_cluster_bootstrap_95_percent_interval"], [-20, -20])
        self.assertEqual(pair["right_better_utterances"], 3)
        self.assertEqual(result, full.paired_differences(rows, repetitions=100))
        with self.assertRaises(ValueError):
            full.paired_differences([], repetitions=100)

    def summary_fixture(self):
        args = SimpleNamespace(output=self.root / "full")
        config = {"rows": self.rows, "speakers": 3, "scope": "fixture full utility"}
        reports = self.wer_reports()
        for v in full.CONDITIONS:
            full.atomic_json(args.output / v / "generated.json", {"condition": v})
        generations = full.generation_identities(args)
        for v in full.CONDITIONS:
            full.atomic_json(args.output / v / "wer.json", dict(reports[v], plan=full.digest_json(config),
                asr={"backend": "fixed"}, generation_sha256=generations[v]))
        for metric in ("secs", "utmos"):
            full.atomic_json(args.output / (metric+".json"), {"plan": full.digest_json(config), "generations": generations,
                "rows": [{"id": r["id"]} for r in self.rows],
                "summary": {v: {"mean": .5, "count": 3} for v in full.QUALITY}})
        return args, config

    def test_summary_preserves_all_five_quality_rows_and_does_not_recompute_training_privacy(self):
        args, config = self.summary_fixture()
        with patch.object(full, "load_plan", return_value=config), patch.object(full, "quality_records"):
            full.summary(args)
        result = full.read(args.output / "summary.json")
        self.assertEqual(set(result["summary"]), set(full.QUALITY))
        self.assertEqual(result["summary"]["f3va_seca"]["edits"], 3)
        self.assertEqual(result["pairs"], 3)
        self.assertTrue((args.output / "per-utterance.csv").is_file())
        self.assertIn("separate", result["privacy"])

    def test_summary_refuses_stale_scores_after_regeneration(self):
        args, config = self.summary_fixture()
        full.atomic_json(args.output / "seca/generated.json", {"changed": "waveforms"})
        with patch.object(full, "load_plan", return_value=config), patch.object(full, "quality_records"):
            with self.assertRaisesRegex(ValueError, "different generated waveforms"):
                full.summary(args)


if __name__ == "__main__":
    unittest.main()
