"""CPU checks for the SECA/F3-VA/ASR contracts; no inference mocked as a result."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from prepare_f3va_asr import atomic_json
from prepare_seca_asr import (check_seca, get_targets, labels, normalize_asr_text,
                              read_journal, read_jsonl, require_ids, write_jsonl)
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
        self.assertGreater(len(check_seca(Path(__file__).parent / "seca")), 20)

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
