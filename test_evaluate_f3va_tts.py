"""CPU protocol checks for the TTS checkpoint generation diagnostic."""

import tempfile
import unittest
from pathlib import Path

from evaluate_f3va_tts import ema_weights, prompt_plan, read_pairs, select_pairs


class TTSProbeTests(unittest.TestCase):
    def test_official_pair_paths_and_unmodified_text(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pair_list = root / "pairs.lst"
            pair_list.write_text('42-1-0000\t3.0\tHello, Bill!\t42-2-0001\t9999\tWhat happened?\n')
            row, = read_pairs(pair_list, root)
            self.assertEqual(row["prompt_text"], "Hello, Bill!")
            self.assertEqual(row["text"], "What happened?")
            self.assertEqual(row["original_audio"], str(root / "42/2/42-2-0001.flac"))
            # List target duration is not supplied to synthesis.
            self.assertNotIn("duration", row)

    def test_cross_sentence_same_speaker_and_unique_targets_required(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pairs.lst"
            for line in ('1-2-3\t3\tHi\t2-2-4\t3\tBye',
                         '1-2-3\t3\tHi\t1-2-3\t3\tBye',
                         '1-2-3\t3\tHi\t1-2-4\t3\tBye\n1-2-5\t3\tX\t1-2-4\t3\tY'):
                path.write_text(line)
                with self.assertRaises(ValueError):
                    read_pairs(path, Path(folder))

    def test_selection_stable_and_speaker_diverse(self):
        rows = [{"id": f"{s}-1-{u}", "speaker": str(s)} for s in range(6) for u in range(8)]
        selected = select_pairs(rows, 6, 2026)
        self.assertEqual(len({r["speaker"] for r in selected}), 6)
        self.assertEqual(selected, select_pairs(list(reversed(rows)), 6, 2026))
        self.assertEqual(select_pairs(rows, 16, 2026)[:6], selected)
        for limit in (0, 49):
            with self.assertRaises(ValueError):
                select_pairs(rows, limit, 2026)

    def test_official_prompt_spacing_and_byte_ratio(self):
        # ASCII prompt gets one space; target gets the official leading space too.
        text, total = prompt_plan("Hello world.", "A new sentence.", 400)
        self.assertEqual(text, "Hello world.  A new sentence.")
        self.assertEqual(total, 400 + int(400 / len("Hello world. ".encode())
                                        * len(" A new sentence.".encode())))
        # Multi-byte punctuation does not gain the extra ASCII prompt space.
        text, total = prompt_plan("Hello。", "A sentence.", 400)
        self.assertEqual(text, "Hello。 A sentence.")
        self.assertEqual(total, 400 + int(400 / len("Hello。".encode())
                                        * len(" A sentence.".encode())))

    def test_duration_guard(self):
        for prompt, target, frames in (("", "text", 400), ("a", "b" * 800, 400), ("a", "b", 1)):
            with self.assertRaises(ValueError):
                prompt_plan(prompt, target, frames)

    def test_ema_only_and_strict_prefix(self):
        value = object()
        checkpoint = {"update": 10000, "model_state_dict": {"wrong": "online"},
                      "ema_model_state_dict": {"initted": True, "step": 10000,
                       "ema_model.transformer.weight": value,
                       "ema_model.mel_spec.mel_stft.spectrogram.window": "old buffer"}}
        self.assertEqual(ema_weights(checkpoint), {"transformer.weight": value})
        for bad in ({"model_state_dict": {}},
                    {"update": 10000, "ema_model_state_dict": {}},
                    {"update": 10000, "ema_model_state_dict": {"online_model.x": value}}):
            with self.assertRaises(ValueError):
                ema_weights(bad)


if __name__ == "__main__":
    unittest.main()
