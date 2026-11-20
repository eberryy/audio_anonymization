"""Check repeatable ASR decoding setup and preservation of existing WER reports."""

import argparse
import unittest
from pathlib import Path

from evaluate_f3va_wer import decoding_options, decoding_seed, report_path, select_examples


class WhisperEvaluationTests(unittest.TestCase):
    def test_robust_decoding_retries_repetition_and_disables_cross_window_prompt(self):
        options = decoding_options("robust", "cuda")
        self.assertEqual(options["temperature"][0], 0.0)
        self.assertTrue(any(value > 0 for value in options["temperature"]))
        self.assertFalse(options["condition_on_previous_text"])
        self.assertEqual(options["compression_ratio_threshold"], 2.4)
        self.assertGreater(options["beam_size"], 1)
        self.assertGreater(options["best_of"], 1)
        # Preserve the original zero-temperature evaluation when not opted in.
        self.assertEqual(decoding_options("greedy", "cpu"),
                         dict(language="en", task="transcribe", temperature=0.0, fp16=False))

    def test_diagnostic_subsets_cannot_overwrite_the_full_report_by_default(self):
        args = argparse.Namespace(renders=Path("run"), output=None,
                                  utterance_id=["908-31957-0022"], decode_profile="robust")
        with self.assertRaisesRegex(ValueError, "Use --output"):
            report_path(args)
        args.output = Path("run/wer-one-robust.json")
        self.assertEqual(report_path(args), args.output)
        args.output, args.utterance_id = None, None
        self.assertEqual(report_path(args), Path("run/wer-robust.json"))
        args.decode_profile = "greedy"
        self.assertEqual(report_path(args), Path("run/wer.json"))

    def test_selected_utterances_keep_order_and_seeds_match_full_evaluation(self):
        examples = [("a", "A", {}), ("b", "B", {}), ("c", "C", {})]
        selected = select_examples(examples, ["c", "a"])
        self.assertEqual([row[0] for row in selected], ["a", "c"])
        full_seeds = {uid: decoding_seed(2026, uid) for uid, _, _ in examples}
        for uid, _, _ in selected:
            self.assertEqual(decoding_seed(2026, uid), full_seeds[uid])
        self.assertNotEqual(decoding_seed(2026, "a"), decoding_seed(2026, "b"))
        with self.assertRaisesRegex(ValueError, "Unknown utterance"):
            select_examples(examples, ["unknown"])


if __name__ == "__main__":
    unittest.main()
