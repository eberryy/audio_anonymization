import unittest

from audit_f3va_tts_gradients import choose_rows, optimizer_mapping


class TTSGradientAuditTests(unittest.TestCase):
    def test_optimizer_mapping_keeps_saved_parameter_order(self):
        state = {"param_groups": [{"params": [19, 3, 27]}]}
        self.assertEqual(optimizer_mapping(["a", "b", "c"], state), {"a": 19, "b": 3, "c": 27})
        for bad in ({"param_groups": []}, {"param_groups": [{"params": [0]}]},
                    {"param_groups": [{"params": [0, 0, 2]}]},
                    {"param_groups": [{"params": [0]}, {"params": [1, 2]}]}):
            with self.assertRaises(ValueError):
                optimizer_mapping(["a", "b", "c"], bad)

    def test_selects_two_actual_training_rows_with_distinct_speakers(self):
        rows = [{"id": str(i), "speaker": str(i // 2), "duration": 6} for i in range(4)]
        selected = choose_rows(list(reversed(rows)))
        self.assertEqual([r["id"] for r in selected], ["0", "2"])
        with self.assertRaises(ValueError):
            choose_rows(rows[:2])
        with self.assertRaises(ValueError):
            choose_rows([dict(r, duration=1) for r in rows])


if __name__ == "__main__":
    unittest.main()

