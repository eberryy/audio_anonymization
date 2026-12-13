"""Paired four-condition privacy extension contracts; CPU fixtures only."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import evaluate_tts_privacy4 as privacy


class PrivacyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows, self.prior, self.plans = [], {}, []
        self.treatments = {v: [] for v in privacy.ADDED}
        for speaker in ("100", "200"):
            for i in range(4):
                uid = f"{speaker}_300_00000{i}_000000"
                paths = {}
                for v in privacy.CONDITIONS:
                    path = self.root / v / f"{uid}.wav"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with wave.open(str(path), "wb") as out:
                        out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                        out.writeframes(b"\0\0"*128)
                    paths[v] = str(path)
                text, edited = "Alice said hi.", "Grace said hi."
                edits = [{"start": 0, "end": 5, "label": "PER", "original": "Alice", "replacement": "Grace"}]
                self.rows.append({"id": uid, "speaker": speaker, "text": text, "frames": 128,
                                  "paths": {v: paths[v] for v in ("original", "f3va")}})
                self.prior[uid] = {"id": uid, "speaker": speaker, "text": text, "pii": True,
                                   "paths": {v: paths[v] for v in ("original", "f3va")}}
                self.plans.append({"id": uid, "text": text, "transcript_source": "ground_truth",
                                   "edits": edits, "edited_text": edited, "detected_entities": [{"label": "PER"}]})
                for v in privacy.ADDED:
                    self.treatments[v].append({"id": uid, "speaker": speaker, "text": edited, "reference_text": text,
                        "status": "edited", "source": privacy.file_identity(Path(paths["original" if v == "seca" else "f3va"])),
                        "audio": paths[v], "audio_identity": privacy.file_identity(Path(paths[v]))})

    def records(self):
        return privacy.extend_records(self.rows, self.prior, self.plans, self.treatments)

    def protocol(self):
        speakers = ("100", "200")
        ids = {s: [r["id"] for r in self.rows if r["speaker"] == s] for s in speakers}
        return {"train_ids": [ids[s][0] for s in speakers], "dev_ids": [ids[s][1] for s in speakers],
                "enrollment": {s: [ids[s][2]] for s in speakers}, "probes": {s: [ids[s][3]] for s in speakers},
                "trials": [{"enroll_speaker": s, "probe_id": ids[t][3], "label": "target" if s == t else "nontarget"}
                           for s in speakers for t in speakers]}

    def test_all_four_routes_and_edited_labels_match_actual_treatment(self):
        records = self.records()
        first = records[self.rows[0]["id"]]
        self.assertEqual(set(first["paths"]), set(privacy.CONDITIONS))
        self.assertEqual(first["texts"]["f3va"], "Alice said hi.")
        self.assertEqual(first["texts"]["seca"], "Grace said hi.")
        self.assertEqual(first["texts"]["f3va_seca"], first["texts"]["seca"])
        self.assertEqual(len(records), len(self.rows))

    def test_whisper_identity_survives_actual_decoding_options_json_roundtrip(self):
        from evaluate_f3va_wer import decoding_options
        protocol = self.protocol()
        identity = {"model": "large-v3.pt", "sha256": "same-weights", "version": "same-version",
                    "options": decoding_options("robust", "cuda"), "seed": 2026, "decoder": "same-code"}
        saved = json.loads(json.dumps({"protocol": privacy.digest_json(protocol), "asr": identity}))
        self.assertNotEqual(saved["asr"], identity)
        privacy.check_readback_identity(saved, identity, protocol)
        for field, value in (("sha256", "other-weights"), ("version", "other-version"), ("seed", 7), ("decoder", "other-code")):
            changed = copy.deepcopy(identity)
            changed[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                privacy.check_readback_identity(saved, changed, protocol)
        changed = copy.deepcopy(identity)
        changed["options"]["temperature"] = (0.0, 0.5)
        with self.assertRaisesRegex(ValueError, "options"):
            privacy.check_readback_identity(saved, changed, protocol)
        with self.assertRaisesRegex(ValueError, "protocol differs"):
            privacy.check_readback_identity(saved, identity, dict(protocol, seed=9))

    def test_known_fix_preserves_existing_config_hash_and_finished_aeer_bytes(self):
        directory = self.root / "resume"
        config = {"code": sorted(privacy.PRE_JSON_IDENTITY_FIX)[0], "records": "same-records", "seed": 2026,
                  "attacker_sha256": "same-attacker", "source": {"dataset": "same"}}
        path = directory / "config.json"
        privacy.atomic_json(path, config)
        result = directory / "a-eer.json"
        result.write_text('{"input":"' + privacy.digest_json(config) + '","baseline_reproduced":true}', encoding="utf-8")
        before = path.read_bytes(), result.read_bytes()
        expected = dict(config, code=privacy.digest_file(Path(privacy.__file__)))
        retained = privacy.privacy_config_guard(path, expected)
        self.assertEqual(retained, config)
        self.assertEqual(before, (path.read_bytes(), result.read_bytes()))
        self.assertEqual(privacy.digest_json(retained), json.loads(result.read_text())["input"])
        for change in (dict(expected, seed=1), dict(expected, records="different"), dict(expected, attacker_sha256="different")):
            with self.assertRaisesRegex(ValueError, "Configuration changed"):
                privacy.privacy_config_guard(path, change)
        privacy.atomic_json(path, dict(config, code="unknown-previous-version"))
        with self.assertRaisesRegex(ValueError, "Configuration changed"):
            privacy.privacy_config_guard(path, expected)

    def test_wrong_source_speaker_target_or_incomplete_export_is_refused(self):
        for error in ("source", "speaker", "text", "missing", "status"):
            with self.subTest(error=error):
                changed = copy.deepcopy(self.treatments)
                first = changed["f3va_seca"][0]
                if error == "source":
                    first["source"] = privacy.file_identity(Path(self.rows[0]["paths"]["original"]))
                elif error == "speaker": first["speaker"] = "wrong"
                elif error == "text": first["text"] = "Alice said hi."
                elif error == "missing": changed["f3va_seca"].pop()
                else: first["status"] = "failed"
                with self.assertRaises(ValueError):
                    privacy.extend_records(self.rows, self.prior, self.plans, changed)

    def test_pii_or_gt_drift_cannot_silently_select_different_trials(self):
        prior = copy.deepcopy(self.prior)
        prior[self.rows[0]["id"]]["pii"] = False
        with self.assertRaisesRegex(ValueError, "PII cohort changed"):
            privacy.extend_records(self.rows, prior, self.plans, self.treatments)
        plans = copy.deepcopy(self.plans)
        plans[0]["transcript_source"] = "asr"
        with self.assertRaises(ValueError):
            privacy.extend_records(self.rows, self.prior, plans, self.treatments)

    def test_frozen_enrollment_probes_and_bert_fit_are_disjoint(self):
        records, protocol = self.records(), self.protocol()
        privacy.check_protocol(protocol, records, content=True)
        protocol["train_ids"].append(next(iter(protocol["probes"].values()))[0])
        with self.assertRaisesRegex(ValueError, "leakage"):
            privacy.check_protocol(protocol, records, content=True)

    def test_wrong_target_label_or_non_pii_probe_is_rejected(self):
        records, protocol = self.records(), self.protocol()
        protocol["trials"][0]["label"] = "nontarget"
        with self.assertRaisesRegex(ValueError, "label is wrong"):
            privacy.check_protocol(protocol, records, content=True)
        protocol = self.protocol()
        records[protocol["trials"][0]["probe_id"]]["pii"] = False
        with self.assertRaisesRegex(ValueError, "non-PII"):
            privacy.check_protocol(protocol, records, content=True)

    def baseline(self):
        protocol = self.protocol()
        trials = [dict(t, scores={"original": .9 if t["label"] == "target" else .1,
                                  "f3va": .2 if t["label"] == "target" else .8}) for t in protocol["trials"]]
        summary = {"original": {"eer_percent": 0}, "f3va": {"eer_percent": 100}}
        return {"trials": trials, "summary": summary}

    def test_baseline_trial_scores_must_reproduce_before_new_scores_can_be_published(self):
        baseline = self.baseline()
        trials = [dict(t, scores=dict(t["scores"], seca=.5, f3va_seca=.6)) for t in baseline["trials"]]
        summary = dict(baseline["summary"], seca={"eer_percent": 50}, f3va_seca={"eer_percent": 50})
        privacy.match_baseline(baseline, summary, trials)
        trials[0]["scores"]["original"] += .01
        with self.assertRaisesRegex(ValueError, "scores changed"):
            privacy.match_baseline(baseline, summary, trials)
        trials = copy.deepcopy(baseline["trials"])
        summary["f3va"] = {"eer_percent": 99}
        with self.assertRaisesRegex(ValueError, "EER no longer matches"):
            privacy.match_baseline(baseline, summary, trials)

    def test_existing_transcripts_are_reused_unchanged_and_only_new_conditions_are_added(self):
        records, protocol = self.records(), self.protocol()
        ids = sorted(uid for group in protocol["probes"].values() for uid in group)
        old, new = {}, {}
        for uid in ids:
            old[uid] = {v: {"text": "original hypothesis", "audio": privacy.file_identity(Path(records[uid]["paths"][v]))}
                        for v in ("original", "f3va")}
            new[uid] = {v: {"text": "edited hypothesis", "audio": privacy.file_identity(Path(records[uid]["paths"][v]))}
                        for v in privacy.ADDED}
        unchanged = copy.deepcopy(old)
        merged = privacy.merge_readback(old, new, records, ids)
        self.assertEqual(old, unchanged)
        self.assertEqual(merged[ids[0]]["original"], unchanged[ids[0]]["original"])
        self.assertEqual(set(merged[ids[0]]), set(privacy.CONDITIONS))
        new[ids[0]]["seca"]["audio"] = old[ids[0]]["original"]["audio"]
        with self.assertRaisesRegex(ValueError, "different audio"):
            privacy.merge_readback(old, new, records, ids)

    def test_summary_fills_only_measured_privacy_and_joins_existing_full_utility(self):
        output, full = self.root / "new-results", self.root / "full-results"
        args = SimpleNamespace(output=output, full_eval=full, base_metrics=self.root / "old-results")
        config = {"scope": "fixture matched training privacy"}
        scores = {v: {"eer_percent": i*10.0, "targets": 2, "nontargets": 2} for i, v in enumerate(privacy.CONDITIONS)}
        for filename in ("a-eer.json", "c-eer.json"):
            privacy.atomic_json(output / filename, {"input": privacy.digest_json(config), "baseline_reproduced": True, "summary": scores})
        plan = {"kind": "full utility fixture"}
        privacy.atomic_json(full / "plan.json", plan)
        privacy.atomic_json(full / "summary.json", {"plan": privacy.digest_json(plan), "summary": {
            v: {"wer_percent": 12, "secs": .4, "utmos": 3.8} for v in (*privacy.CONDITIONS, "real_audio")}})
        with patch.object(privacy, "inputs", return_value=(config, {}, {}, {})):
            privacy.summary(args)
        result = privacy.read(output / "table3-complete.json")
        self.assertEqual(result["summary"]["seca"]["a_eer_percent"], 20)
        self.assertEqual(result["summary"]["f3va_seca"]["c_eer_percent"], 30)
        self.assertIsNone(result["summary"]["real_audio"]["a_eer_percent"])
        self.assertFalse(result["privacy_attacker_retrained"])
        self.assertTrue((output / "table3-complete.md").is_file())


if __name__ == "__main__":
    unittest.main()
