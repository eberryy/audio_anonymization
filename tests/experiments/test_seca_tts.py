"""CPU contract tests for the LibriTTS SECA bridge; no model downloads."""

from contextlib import nullcontext
import copy
import json
from pathlib import Path
import shutil
import tempfile
import types
import unittest
from unittest.mock import patch
import wave

import prepare_seca_tts as bridge
from train_f3va_tts import data_check


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / "base"
        self.work = self.root / "work"
        self.base.mkdir()
        self.work.mkdir()
        self.rows = []
        for i, text in enumerate(("Alice went home.", "A quiet day.")):
            uid = f"100_200_00000{i}_000000"
            path = self.root / "audio" / f"{uid}.wav"
            self.wav(path)
            self.rows.append({"id": uid, "speaker": "100", "text": text, "frames": 24000,
                              "duration": 1.0, "audio": bridge.file_identity(path)})
        self.originals = {r["id"]: r for r in self.rows}
        self.plan_rows = [dict(r, transcript_source="ground_truth", plan_status="planned" if i == 0 else "no_entity",
                              edits=[{"start": 0, "end": 5, "label": "PER", "original": "Alice", "replacement": "Grace"}] if i == 0 else [],
                              edited_text="Grace went home." if i == 0 else r["text"])
                          for i, r in enumerate(self.rows)]
        self.vocab = set(" ".join(r["text"] for r in self.rows) + "GraceJohn")

    def wav(self, path, frames=24000, rate=24000):
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            stream.writeframes(b"\0\0" * frames)

    def test_condition_selects_native_or_f3va_audio_and_refuses_unknown(self):
        row = dict(self.rows[0], f3_audio={"path": "f3va.wav"})
        self.assertEqual(bridge.source_audio(row, "seca"), Path(row["audio"]["path"]))
        self.assertEqual(bridge.source_audio(row, "f3va_seca"), Path("f3va.wav"))
        with self.assertRaises(ValueError):
            bridge.source_audio(row, "anonymized")

    def test_labels_preserve_valid_replacements_gt_offsets_and_case(self):
        original = copy.deepcopy(self.plan_rows)
        actual, changes = bridge.repair_plans(original, self.originals, {}, self.vocab)
        self.assertEqual(actual, original)
        self.assertEqual(changes, [])
        self.assertEqual(actual[0]["edited_text"], "Grace went home.")

    def test_repair_only_unsupported_surface_deterministically_without_dropping_edits(self):
        original = copy.deepcopy(self.plan_rows)
        original[0]["edits"][0]["replacement"] = "José"
        original[0]["edited_text"] = "José went home."
        groups = {("PER", 1): ["John", "Grace", "123", "José", "Alice"], ("LOC", 1): ["Wrong"]}
        actual, changes = bridge.repair_plans(original, self.originals, groups, self.vocab)
        again, _ = bridge.repair_plans(original, self.originals, groups, self.vocab)
        self.assertEqual(actual, again)
        self.assertEqual(len(actual), 2)
        self.assertEqual(len(actual[0]["edits"]), 1)
        edit = actual[0]["edits"][0]
        self.assertEqual((edit["start"], edit["end"], edit["label"], edit["original"]), (0, 5, "PER", "Alice"))
        self.assertIn(edit["replacement"], ("John", "Grace"))
        self.assertEqual(actual[0]["text"], self.rows[0]["text"])
        self.assertEqual(len(changes), 1)
        self.assertEqual(original[0]["edits"][0]["replacement"], "José")

    def test_invalid_span_unreviewed_text_and_no_candidate_stop_before_render(self):
        for mode in ("span", "target", "source", "candidate", "status"):
            plans = copy.deepcopy(self.plan_rows)
            if mode == "span":
                plans[0]["edits"][0]["start"] = 1
            elif mode == "target":
                plans[0]["edited_text"] = "stale truth"
            elif mode == "source":
                plans[0]["transcript_source"] = "asr"
            elif mode == "candidate":
                plans[0]["edits"][0]["replacement"] = "José"
                plans[0]["edited_text"] = "José went home."
            else:
                plans[1]["plan_status"] = "failed"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                bridge.repair_plans(plans, self.originals, {}, self.vocab)

    def treatment(self):
        result = []
        for r, p in zip(self.rows, self.plan_rows):
            output = self.work / "seca/wav" / f"{r['id']}.wav"
            self.wav(output)
            result.append({"id": r["id"], "speaker": r["speaker"], "text": p["edited_text"],
                           "reference_text": r["text"], "status": "edited" if p["edits"] else "no_entity",
                           "audio": str(output), "audio_identity": bridge.file_identity(output),
                           "source": r["audio"]})
        return result

    def test_training_uses_edited_labels_in_baseline_order_not_stale_reference(self):
        rendered = self.treatment()[::-1]
        targets = {r["id"]: {"text": p["edited_text"]} for r, p in zip(self.rows, self.plan_rows)}
        records = bridge.training_records(self.rows, rendered, targets)
        self.assertEqual([r["id"] for r in records], [r["id"] for r in self.rows])
        self.assertEqual(records[0]["text"], "Grace went home.")
        self.assertNotEqual(records[0]["text"], self.rows[0]["text"])
        self.assertEqual([r["duration"] for r in records], [1.0, 1.0])

    def test_partial_failed_stale_label_or_truncated_audio_cannot_be_trained(self):
        targets = {r["id"]: {"text": p["edited_text"]} for r, p in zip(self.rows, self.plan_rows)}
        for mode in ("partial", "duplicate", "failure", "label", "truncated", "rate"):
            rendered = self.treatment()
            if mode == "partial":
                rendered.pop()
            elif mode == "duplicate":
                rendered.append(rendered[0])
            elif mode == "failure":
                rendered[0]["status"] = "failed"
            elif mode == "label":
                rendered[0]["text"] = self.rows[0]["text"]
            else:
                self.wav(Path(rendered[0]["audio"]), frames=23999 if mode == "truncated" else 24000,
                         rate=16000 if mode == "rate" else 24000)
                rendered[0]["audio_identity"] = bridge.file_identity(Path(rendered[0]["audio"]))
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                bridge.training_records(self.rows, rendered, targets)

    def test_resume_cache_invalidates_changed_audio_target_source_or_failed_record(self):
        rendered = self.treatment()[0]
        row = dict(self.rows[0], f3_audio=self.rows[1]["audio"])
        target = {"text": self.plan_rows[0]["edited_text"]}
        self.assertTrue(bridge.cached_ready(rendered, row, target, "seca"))
        self.assertFalse(bridge.cached_ready(rendered, row, target, "f3va_seca"))
        self.assertFalse(bridge.cached_ready(dict(rendered, status="failed"), row, target, "seca"))
        self.assertFalse(bridge.cached_ready(rendered, row, {"text": "changed"}, "seca"))
        self.wav(Path(rendered["audio"]), 23999)
        self.assertFalse(bridge.cached_ready(rendered, row, target, "seca"))

    def test_plan_seal_rejects_modified_target_or_missing_utterance(self):
        vocab_path = self.base / "vocab.txt"
        vocab_path.write_text("".join(c + "\n" for c in sorted(self.vocab)), encoding="utf-8")
        targets = [{"id": p["id"], "text": p["edited_text"]} for p in self.plan_rows]
        bridge.write_jsonl(self.work / "plans.jsonl", self.plan_rows)
        bridge.write_jsonl(self.work / "tts-plans.jsonl", self.plan_rows)
        bridge.write_jsonl(self.work / "targets.jsonl", targets)
        bridge.atomic_json(self.work / "labels-ok.json", {
            "input_plans": bridge.digest_file(self.work / "plans.jsonl"), "plans": bridge.digest_json(self.plan_rows),
            "targets": bridge.digest_json(targets), "vocab": bridge.digest_file(vocab_path)})
        args = types.SimpleNamespace(work=self.work, base_data=self.base)
        self.assertEqual(bridge.get_plans(args, self.rows)[2][targets[0]["id"]]["text"], "Grace went home.")
        targets[0]["text"] = "stale truth"
        bridge.write_jsonl(self.work / "targets.jsonl", targets)
        with self.assertRaisesRegex(ValueError, "after validation"):
            bridge.get_plans(args, self.rows)

    def test_planning_preserves_natural_case_and_resumes_interrupted_journal(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["text"] = "I saw Alice."
        seca = self.root / "seca"
        for name in ("models/seca/flair-ner-english-large.bin", "datasets/wikiann/en-train.parquet"):
            path = seca / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"local-asset")
        observed = []
        class Sentence:
            def __init__(self, text): self.text = text
            def get_spans(self, kind):
                return ([types.SimpleNamespace(start_position=6, end_position=11, tag="PER")]
                        if self.text == "I saw Alice." else [])
        class Tagger:
            @staticmethod
            def load(path): return Tagger()
            def predict(self, sentences, mini_batch_size): observed.extend(s.text for s in sentences)
        dataset = types.ModuleType("datasets")
        dataset.load_dataset = lambda *a, **kw: [{"spans": ["PER:Grace"]}]
        data, models = types.ModuleType("flair.data"), types.ModuleType("flair.models")
        data.Sentence, models.SequenceTagger = Sentence, Tagger
        args = types.SimpleNamespace(work=self.work, seca=seca)
        with patch.dict("sys.modules", {"datasets": dataset, "flair.data": data, "flair.models": models}), \
             patch.object(bridge, "exclusive", return_value=nullcontext()), \
             patch.object(bridge, "load_selection", return_value=({"seed": 20261125}, rows)):
            bridge.plan(args)
            result = bridge.read_jsonl(self.work / "plans.jsonl")
            self.assertEqual(result[0]["text"], "I saw Alice.")
            self.assertEqual(result[0]["edited_text"], "I saw Grace.")
            self.assertIn("I saw Alice.", observed)
            observed.clear()
            bridge.plan(args)
            self.assertEqual(observed, [])
            # Simulate an interrupted final record: keep one durable full plan.
            (self.work / "plans.jsonl").unlink()
            (self.work / "plan-progress.jsonl").write_text(json.dumps(result[0]) + '\n{"id":', encoding="utf-8")
            bridge.plan(args)
            self.assertEqual(observed, [rows[1]["text"]])
            self.assertEqual(bridge.read_jsonl(self.work / "plans.jsonl"), result)
            self.assertEqual(len(list(self.work.glob("plan-progress.jsonl.interrupted-*"))), 1)

    def test_libriSpeech_and_small_cohorts_cannot_replace_full_tts_inputs(self):
        args = types.SimpleNamespace(base_data=self.base)
        bridge.atomic_json(self.base / "selection.json", self.rows)
        with patch("train_f3va_tts.data_check", return_value={}):
            with self.assertRaisesRegex(ValueError, "LibriTTS"):
                bridge.base_data(args)

    def test_prepared_adapter_passes_unchanged_trainer_guard_and_reuses_without_rewriting(self):
        # Fake Arrow serialization only: audio, identities, JSON manifests and the
        # trainer's complete-data guard are real. CUDA/model loading is not used.
        rendered = self.treatment()
        targets = {r["id"]: {"text": p["edited_text"]} for r, p in zip(self.rows, self.plan_rows)}
        for variant in ("original", "anonymized"):
            (self.base / variant).mkdir()
            (self.base / variant / "raw.arrow").write_bytes(b"baseline-arrow")
            bridge.atomic_json(self.base / variant / "duration.json", {"duration": [1.0, 1.0]})
        (self.base / "vocab.txt").write_text("".join(c + "\n" for c in sorted(self.vocab)), encoding="utf-8")
        bridge.atomic_json(self.base / "selection.json", self.rows)
        bridge.atomic_json(self.base / "dev.json", [])
        baseline = {"hours": 2/3600, "vocab": bridge.digest_file(self.base / "vocab.txt"), "audio_root": str(self.root / "audio")}
        source_rows = [dict(r, f3_audio=r["audio"]) for r in self.rows]
        source_config = {"baseline": bridge.digest_json(baseline)}
        source = self.work / "seca"
        seal = {"sealed": True}
        export = {"input": bridge.digest_json(source_config), "labels": seal, "condition": "seca"}
        bridge.atomic_json(source / "render.json", export)
        bridge.write_jsonl(source / "manifest.jsonl", rendered)
        bridge.atomic_json(source / "complete.json", {"count": 2, "config": bridge.digest_json(export),
                                                     "manifest": bridge.digest_file(source / "manifest.jsonl")})
        output = self.root / "prepared"
        args = types.SimpleNamespace(base_data=self.base, work=self.work, variant="seca", data_dir=output)
        before = {str(p.relative_to(self.base)): p.read_bytes() for p in self.base.rglob("*") if p.is_file()}
        class Writer:
            def __init__(self, path): self.path, self.rows = Path(path), []
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def write(self, row): self.rows.append(row)
            def finalize(self): self.path.write_text(json.dumps(self.rows), encoding="utf-8")
        def portable_link(src, dst):
            if dst.exists(): return
            if src.is_dir(): shutil.copytree(src, dst)
            else: shutil.copy2(src, dst)
        module = types.ModuleType("datasets.arrow_writer")
        module.ArrowWriter = Writer
        with patch.dict("sys.modules", {"datasets.arrow_writer": module}), \
             patch.object(bridge, "base_data", return_value=(baseline, self.rows)), \
             patch.object(bridge, "load_selection", return_value=(source_config, source_rows)), \
             patch.object(bridge, "get_plans", return_value=(seal, self.plan_rows, targets)), \
             patch.object(bridge, "exclusive", return_value=nullcontext()), patch.object(bridge, "link", side_effect=portable_link):
            bridge.prepare(args)
            first = {str(p.relative_to(output)): (p.read_bytes(), p.stat().st_mtime_ns) for p in output.rglob("*") if p.is_file()}
            bridge.prepare(args)
            self.assertEqual(first, {str(p.relative_to(output)): (p.read_bytes(), p.stat().st_mtime_ns) for p in output.rglob("*") if p.is_file()})
        complete = data_check(output)
        self.assertEqual(complete["condition"], "seca")
        self.assertEqual(complete["vocab"], baseline["vocab"])
        self.assertEqual(json.loads((output / "anonymized/raw.arrow").read_text())[0]["text"], "Grace went home.")
        self.assertEqual(before, {str(p.relative_to(self.base)): p.read_bytes() for p in self.base.rglob("*") if p.is_file()})
        (output / "anonymized/raw.arrow").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "data changed"):
            data_check(output)


if __name__ == "__main__":
    unittest.main()
