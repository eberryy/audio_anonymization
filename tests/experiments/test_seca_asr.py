"""CPU checks for the SECA/F3-VA/ASR contracts; no inference mocked as a result."""

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from prepare_f3va_asr import atomic_json
from prepare_seca_asr import (check_seca, get_targets, labels, normalize_asr_text,
                              read_journal, read_jsonl, repair_labels, reselect_invalid_plans,
                              require_ids, write_jsonl)
from seca.prepare_seca_from_f3 import prepare as teammate_f3_input


class FakeSentencePiece:
    def __init__(self, **kw):
        pass

    def unk_id(self):
        return 0

    def encode(self, text):
        return [0] if "UNKNOWN" in text or any(c.islower() for c in text) else [1]


class SECAContractTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_teammate_release_hashes_match(self):
        self.assertGreater(len(check_seca(Path(__file__).resolve().parents[2] / "seca")), 20)

    def test_normalizes_case_accents_and_curly_apostrophes(self):
        self.assertEqual(normalize_asr_text("I met José O’Neill, in Paris."), "I MET JOSE O'NEILL IN PARIS")
        self.assertEqual(normalize_asr_text("'TIS MY PILGRIM'S STAFF"), "'TIS MY PILGRIM'S STAFF")

    def test_numbers_or_nonlatin_names_require_review(self):
        for text in ("I VISITED AREA 51", "I MET 王伟", "...", "I PAID ½"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                normalize_asr_text(text)

    def test_exact_full_id_cohort_required(self):
        require_ids([{"id": "a"}, {"id": "b"}], ["b", "a"])
        for rows in ([{"id": "a"}], [{"id": "a"}, {"id": "a"}], [{"id": "a"}, {"id": "c"}]):
            with self.assertRaises(ValueError):
                require_ids(rows, ["a", "b"])

    def test_teammate_f3_helper_allows_subset_but_bridge_refuses_it(self):
        source = self.root / "source.jsonl"
        write_jsonl(source, [{"id": "a", "audio": "a.flac", "text": "ONE"},
                             {"id": "b", "audio": "b.flac", "text": "TWO"}])
        waves = self.root / "wav"
        waves.mkdir()
        (waves / "a.wav").write_bytes(b"placeholder")
        output = self.root / "input.jsonl"
        self.assertEqual(teammate_f3_input(source, waves, output), 1)
        with self.assertRaisesRegex(ValueError, "1 missing"):
            require_ids(read_jsonl(output), ["a", "b"])

    def label_fixture(self):
        work = self.root / "work"
        work.mkdir()
        base = self.root / "base"
        (base / "lang_bpe_500").mkdir(parents=True)
        (base / "lang_bpe_500/bpe.model").write_bytes(b"fixed-tokenizer")
        rows = [{"id": "a", "text": "I MET ALICE"}, {"id": "b", "text": "NO PRIVATE WORDS"}]
        plans = [dict(rows[0], transcript_source="ground_truth", edited_text="I MET Bob",
                      edits=[{"start": 6, "end": 11, "original": "ALICE", "replacement": "Bob", "label": "PER"}]),
                 dict(rows[1], transcript_source="ground_truth", edited_text=rows[1]["text"], edits=[])]
        write_jsonl(work / "plans.jsonl", plans)
        args = SimpleNamespace(work=work, base_data=base)
        return args, rows, plans

    def run_labels(self, args, rows):
        with patch("prepare_seca_asr.load_selection", return_value=({}, rows)), patch.dict(
                sys.modules, {"sentencepiece": SimpleNamespace(SentencePieceProcessor=FakeSentencePiece)}):
            labels(args)

    def test_export_targets_use_replacement_not_original_or_pseudotranscript(self):
        args, rows, _ = self.label_fixture()
        self.run_labels(args, rows)
        _, targets = get_targets(args)
        self.assertEqual(targets["a"]["target_text"], "I MET Bob")
        self.assertEqual(targets["a"]["text"], "I MET BOB")
        self.assertEqual(targets["b"]["text"], rows[1]["text"])

    def test_pseudo_labels_and_inconsistent_edited_text_are_refused(self):
        args, rows, plans = self.label_fixture()
        plans[0]["transcript_source"] = "asr"
        plans[1]["edited_text"] = "A DIFFERENT SENTENCE"
        write_jsonl(args.work / "plans.jsonl", plans)
        with self.assertRaisesRegex(ValueError, "2 labels need review"):
            self.run_labels(args, rows)
        self.assertFalse((args.work / "labels-ok.json").exists())

    def test_unknown_replacement_never_becomes_unk_training_label(self):
        args, rows, plans = self.label_fixture()
        plans[0]["edits"][0]["replacement"] = "UNKNOWN"
        plans[0]["edited_text"] = "I MET UNKNOWN"
        write_jsonl(args.work / "plans.jsonl", plans)
        with self.assertRaisesRegex(ValueError, "1 labels need review"):
            self.run_labels(args, rows)

    def test_changed_tokenizer_invalidates_label_approval(self):
        args, rows, _ = self.label_fixture()
        self.run_labels(args, rows)
        (args.base_data / "lang_bpe_500/bpe.model").write_bytes(b"different-tokenizer")
        with self.assertRaisesRegex(ValueError, "tokenizer changed"):
            get_targets(args)

    def invalid_replacement_fixture(self):
        args, rows, plans = self.label_fixture()
        plans[0]["edits"][0]["replacement"] = "Area 51"
        plans[0]["edited_text"] = "I MET Area 51"
        write_jsonl(args.work / "plans.jsonl", plans)
        groups = {("PER", 1): ["Area 51", "王伟", "ALICE", "UNKNOWN", "Two Words", "Bob"]}
        return args, rows, plans, groups

    def test_reselects_only_invalid_wikiann_replacement_without_changing_ner(self):
        _, rows, plans, groups = self.invalid_replacement_fixture()
        before = json.dumps(plans, ensure_ascii=False)
        fixed, changes, unresolved = reselect_invalid_plans(plans, {r["id"]: r for r in rows}, groups, FakeSentencePiece())
        self.assertFalse(unresolved)
        self.assertEqual(len(changes), 1)
        self.assertEqual(fixed[0]["edited_text"], "I MET Bob")
        self.assertEqual(fixed[0]["edits"][0], {**plans[0]["edits"][0], "replacement": "Bob"})
        self.assertEqual(fixed[1], plans[1])
        self.assertEqual(fixed[0]["text"], plans[0]["text"])
        self.assertEqual([r["id"] for r in fixed], [r["id"] for r in plans])
        self.assertEqual(json.dumps(plans, ensure_ascii=False), before)

    def test_reselection_is_deterministic_and_keeps_entity_word_count(self):
        _, rows, plans, _ = self.invalid_replacement_fixture()
        options = ["Charlie", "Dana", "Bob", "Two Words"]
        first = reselect_invalid_plans(plans, {r["id"]: r for r in rows}, {("PER", 1): options}, FakeSentencePiece())
        second = reselect_invalid_plans(plans, {r["id"]: r for r in rows}, {("PER", 1): options[::-1]}, FakeSentencePiece())
        self.assertEqual(first, second)
        self.assertNotEqual(first[0][0]["edits"][0]["replacement"], "Two Words")

    def test_unaffected_edit_within_same_sentence_is_preserved(self):
        text = "I MET ALICE AND BOB"
        plan = {"id": "x", "text": text, "transcript_source": "ground_truth", "edited_text": "I MET Carol AND Area 51",
                "edits": [{"start": 6, "end": 11, "original": "ALICE", "replacement": "Carol", "label": "PER"},
                          {"start": 16, "end": 19, "original": "BOB", "replacement": "Area 51", "label": "PER"}]}
        fixed, changes, failures = reselect_invalid_plans([plan], {"x": {"text": text}},
            {("PER", 1): ["ALICE", "BOB", "Carol", "Dave"]}, FakeSentencePiece())
        self.assertFalse(failures)
        self.assertEqual(fixed[0]["edited_text"], "I MET Carol AND Dave")
        self.assertEqual(len(changes[0]["replacements"]), 1)

    def test_candidate_cannot_equal_original_after_accent_normalization(self):
        row = {"id": "x", "text": "I MET JOSE", "transcript_source": "ground_truth", "edited_text": "I MET Area 51",
               "edits": [{"start": 6, "end": 10, "original": "JOSE", "replacement": "Area 51", "label": "PER"}]}
        fixed, _, failures = reselect_invalid_plans([row], {"x": row}, {("PER", 1): ["José", "Bob"]}, FakeSentencePiece())
        self.assertFalse(failures)
        self.assertEqual(fixed[0]["edited_text"], "I MET Bob")

    def test_never_repairs_original_transcript_or_drops_unfixable_rows(self):
        _, rows, plans, _ = self.invalid_replacement_fixture()
        fixed, changes, failures = reselect_invalid_plans(plans, {r["id"]: r for r in rows}, {}, FakeSentencePiece())
        self.assertEqual(fixed, plans)
        self.assertFalse(changes)
        self.assertEqual(failures[0]["id"], "a")
        plan = {"id": "x", "text": "AREA 51", "edited_text": "AREA 51", "transcript_source": "ground_truth", "edits": []}
        fixed, changes, failures = reselect_invalid_plans([plan], {"x": plan}, {("PER", 1): ["Bob"]}, FakeSentencePiece())
        self.assertEqual(fixed, [plan])
        self.assertFalse(changes)
        self.assertEqual(len(failures), 1)

    def repair_fixture(self):
        args, rows, plans, groups = self.invalid_replacement_fixture()
        atomic_json(args.work / "plan-assets.json", {"datasets/wikiann/en-train.parquet": "pinned-pool"})
        atomic_json(args.work / "wikiann-pool.json", {"wikiann_sha256": "pinned-pool", "groups": [
            {"label": label, "length": length, "candidates": choices} for (label, length), choices in groups.items()]})
        return args, rows, plans

    def run_repair(self, args, rows):
        with patch("prepare_seca_asr.load_selection", return_value=({}, rows)), patch.dict(
                sys.modules, {"sentencepiece": SimpleNamespace(SentencePieceProcessor=FakeSentencePiece)}), patch(
                "prepare_seca_asr.exclusive", side_effect=lambda path: nullcontext()):
            repair_labels(args)

    def test_applied_repair_backs_up_plans_and_revalidates_all_labels(self):
        args, rows, plans = self.repair_fixture()
        original_bytes = (args.work / "plans.jsonl").read_bytes()
        self.run_repair(args, rows)
        report = json.loads((args.work / "label-repair.json").read_text())
        self.assertEqual(report["status"], "applied")
        self.assertEqual(Path(report["backup"]).read_bytes(), original_bytes)
        _, targets = get_targets(args)
        self.assertEqual(targets["a"]["text"], "I MET BOB")
        self.assertEqual(targets["b"]["text"], rows[1]["text"])
        self.run_repair(args, rows)
        self.assertEqual(json.loads((args.work / "label-repair.json").read_text()), report)

    def test_does_not_apply_partial_repairs_when_one_source_label_is_invalid(self):
        args, rows, plans = self.repair_fixture()
        rows[1]["text"] = plans[1]["text"] = plans[1]["edited_text"] = "AREA 51"
        write_jsonl(args.work / "plans.jsonl", plans)
        before = (args.work / "plans.jsonl").read_bytes()
        with self.assertRaisesRegex(ValueError, "original plans retained"):
            self.run_repair(args, rows)
        self.assertEqual((args.work / "plans.jsonl").read_bytes(), before)
        self.assertFalse((args.work / "labels-ok.json").exists())
        report = json.loads((args.work / "label-repair-attempt.json").read_text())
        self.assertEqual(report["status"], "not_applied")
        self.assertEqual(len(report["changes"]), 1)
        self.assertEqual(len(report["unresolved"]), 1)

    def test_repair_is_refused_after_rendering_started(self):
        args, rows, _ = self.repair_fixture()
        write_jsonl(args.work / "seca/progress.jsonl", [{"id": "a", "status": "edited"}])
        before = (args.work / "plans.jsonl").read_bytes()
        with self.assertRaisesRegex(ValueError, "Rendering already started"):
            self.run_repair(args, rows)
        self.assertEqual((args.work / "plans.jsonl").read_bytes(), before)

    def test_truncated_final_journal_line_is_preserved_and_repaired(self):
        journal = self.root / "progress.jsonl"
        journal.write_text('{"id":"a","status":"edited"}\n{"id":', encoding="utf-8")
        self.assertEqual(read_journal(journal), [{"id": "a", "status": "edited"}])
        self.assertEqual(len(list(self.root.glob("progress.jsonl.interrupted-*"))), 1)
        with journal.open("a", encoding="utf-8") as stream:
            stream.write('{"id":"b","status":"no_entity"}\n')
        self.assertEqual(len(read_journal(journal)), 2)

    def test_malformed_completed_journal_record_is_not_silently_ignored(self):
        journal = self.root / "progress.jsonl"
        journal.write_text('{"id":\n{"id":"b"}\n', encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            read_journal(journal)

    def test_valid_unterminated_journal_record_gets_newline_before_append(self):
        journal = self.root / "progress.jsonl"
        journal.write_text('{"id":"a"}', encoding="utf-8")
        self.assertEqual(read_journal(journal), [{"id": "a"}])
        self.assertTrue(journal.read_text().endswith("\n"))


if __name__ == "__main__":
    unittest.main()
