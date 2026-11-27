import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from probe_f3va_asr import alignment_order, configure_probe_decoding, donor_indices, manifest_path, summarize


class AudioProbeTests(unittest.TestCase):
    def test_training_uses_each_variants_own_audio_and_tests_use_original_audio(self):
        data = Path("data")
        self.assertEqual(manifest_path(data, "train-clean-100", "original"),
                         data / "original/librispeech_cuts_train-clean-100.jsonl.gz")
        self.assertEqual(manifest_path(data, "train-clean-100", "anonymized"),
                         data / "anonymized/librispeech_cuts_train-clean-100.jsonl.gz")
        self.assertEqual(manifest_path(data, "test-other", "anonymized"),
                         data / "evaluation/librispeech_cuts_test-other.jsonl.gz")

    def test_recomputed_features_are_aligned_by_id_and_mismatch_fails(self):
        self.assertEqual(alignment_order(["a", "b", "c"], ["c", "a", "b"]), [1, 2, 0])
        for actual in (["a", "b", "d"], ["a", "b", "b"]):
            with self.assertRaises(ValueError):
                alignment_order(["a", "b", "c"], actual)

    def test_actual_upstream_decoder_beam_and_greedy_paths_without_cuda(self):
        # Execute the pinned upstream function with lightweight tensor/decoder doubles.
        # This exercises its return path, where has_contexts was previously missing.
        source = Path(__file__).parent / "test_fixtures/icefall_decode_one_batch.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "decode_one_batch")
        function.returns = None
        function.decorator_list = []
        for node in ast.walk(function):
            if isinstance(node, ast.arg):
                node.annotation = None
        module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
        beam, greedy = Mock(return_value=[[7]]), Mock(return_value=[[7]])
        namespace = {"modified_beam_search": beam, "greedy_search_batch": greedy}
        exec(compile(module, str(source), "exec"), namespace)
        tensor = Mock(ndim=3)
        tensor.to.return_value = tensor
        model = Mock()
        model.parameters.side_effect = lambda: iter([SimpleNamespace(device="cpu")])
        model.forward_encoder.return_value = (tensor, tensor)
        sp = Mock()
        sp.decode.return_value = ["HELLO WORLD"]
        batch = {"inputs": tensor, "supervisions": {"num_frames": tensor}}
        params = SimpleNamespace(causal=False, decoding_method="modified_beam_search", beam_size=4)
        decode = namespace["decode_one_batch"]
        with self.assertRaisesRegex(AttributeError, "has_contexts"):
            decode(params, model, sp, batch)
        configure_probe_decoding(params)
        self.assertEqual(decode(params, model, sp, batch),
                         {"modified_beam_search_beam-size-4": [["HELLO", "WORLD"]]})
        self.assertIsNone(beam.call_args.kwargs["context_graph"])
        self.assertEqual(beam.call_args.kwargs["beam"], 4)
        params.decoding_method = "greedy_search"
        self.assertEqual(decode(params, model, sp, batch), {"greedy_search": [["HELLO", "WORLD"]]})
        greedy.assert_called_once()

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
