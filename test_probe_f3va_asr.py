import unittest

from probe_f3va_asr import donor_indices, summarize


class AudioProbeTests(unittest.TestCase):
    def test_donors_have_no_fixed_points_and_preserve_all_sources(self):
        for count in (2, 3, 8):
            donors = donor_indices(count)
            self.assertEqual(sorted(donors), list(range(count)))
            self.assertTrue(all(i != j for i, j in enumerate(donors)))
        with self.assertRaises(ValueError):
            donor_indices(1)

    def test_short_hypotheses_show_deletions_in_wer_and_word_count(self):
        result = summarize([["A", "B", "C"], ["D", "E"]], [["A"], []])
        self.assertEqual(result, {"wer_percent": 80.0, "reference_words": 5, "hypothesis_words": 1})
        with self.assertRaises(ValueError):
            summarize([["A"]], [])


if __name__ == "__main__":
    unittest.main()
