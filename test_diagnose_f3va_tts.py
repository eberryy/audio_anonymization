import unittest

from diagnose_f3va_tts import fixed_rows, shuffled_text, suffix_bounds


class TTSDiagnosticTests(unittest.TestCase):
    def test_fixed_rows_are_duration_filtered_speaker_diverse_and_order_independent(self):
        rows = [{"id": str(i), "speaker": str(i // 2), "duration": 5} for i in range(8)]
        rows.append({"id": "short", "speaker": "100", "duration": 0.5})
        chosen = fixed_rows(rows, 3, 2026)
        self.assertEqual(chosen, fixed_rows(list(reversed(rows)), 3, 2026))
        self.assertEqual(len({r["speaker"] for r in chosen}), 3)
        self.assertTrue(all(r["id"] != "short" for r in chosen))
        with self.assertRaises(ValueError):
            fixed_rows(rows, 5, 2026)

    def test_text_control_keeps_length_and_token_counts(self):
        text = "A word, another word!"
        wrong = shuffled_text(text, 2026)
        self.assertEqual(wrong, shuffled_text(text, 2026))
        self.assertEqual(sorted(text), sorted(wrong))
        self.assertNotEqual(text, wrong)
        with self.assertRaises(ValueError):
            shuffled_text("aaaa", 2026)

    def test_prefix_and_generated_suffix_are_nonempty(self):
        self.assertEqual(suffix_bounds(1000), (400, 1000))
        for length in (0, 1):
            with self.assertRaises(ValueError):
                suffix_bounds(length)


if __name__ == "__main__":
    unittest.main()
