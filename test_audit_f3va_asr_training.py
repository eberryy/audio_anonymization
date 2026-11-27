import tempfile
import ast
import json
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import audit_f3va_asr_training as audit
from audit_f3va_asr_training import (DiagnosticStop, ObservedLoader, checkpoint_plan,
                                      gate, upstream_arguments)


class BoundedASRTests(unittest.TestCase):
    def test_real_upstream_decoder_receives_trimmed_full_and_tail_chunks(self):
        # Shape-only CPU tensors exercise the actual pinned decoder and the
        # subsampling length assertion that failed on the server (737 vs 669).
        class Tensor:
            ndim = 3

            def __init__(self, shape):
                self.shape = shape

            def __getitem__(self, key):
                keys = key if isinstance(key, tuple) else (key,)
                shape = list(self.shape)
                for i, selection in enumerate(keys):
                    shape[i] = len(range(*selection.indices(shape[i])))
                return Tensor(tuple(shape))

            def size(self, axis):
                return self.shape[axis]

            def clone(self):
                return Tensor(self.shape)

            def to(self, device):
                return self

        class Lengths:
            def __init__(self, values):
                self.values = values

            def __getitem__(self, selection):
                return Lengths(self.values[selection])

            def max(self):
                return SimpleNamespace(item=lambda: max(self.values))

            def clone(self):
                return Lengths(self.values[:])

            def to(self, device):
                return self

        source = Path(__file__).parent / "test_fixtures/icefall_decode_one_batch.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "decode_one_batch")
        function.returns, function.decorator_list = None, []
        for node in ast.walk(function):
            if isinstance(node, ast.arg):
                node.annotation = None
        namespace = {"modified_beam_search": lambda **kw: [[7]] * kw["encoder_out"].size(0)}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(source), "exec"), namespace)
        model = Mock(training=True)
        model.parameters.side_effect = lambda: iter([SimpleNamespace(device="cpu")])
        seen = []

        def encoder(x, lengths):
            actual = (x.size(1) - 7) // 2
            expected = (max(lengths.values) - 7) // 2
            self.assertEqual(actual, expected)
            seen.append((x.size(0), x.size(1)))
            return x, lengths

        model.forward_encoder.side_effect = encoder
        sp = Mock()
        sp.decode.side_effect = lambda tokens: ["HELLO"] * len(tokens)
        batch = {"inputs": Tensor((18, 1481, 80)), "supervisions": {
            "num_frames": Lengths([1481] * 8 + [1345, 1200, 1100, 1000, 900, 800, 750, 700] + [900, 800]),
            "text": ["HELLO"] * 18, "cut": [SimpleNamespace(id=str(i)) for i in range(18)]}}
        torch = SimpleNamespace(no_grad=nullcontext, zeros_like=lambda x: Tensor(x.shape))
        decoder = SimpleNamespace(decode_one_batch=namespace["decode_one_batch"])
        with patch.object(audit, "preserve_rng", return_value=nullcontext()):
            result = audit.controls(torch, decoder, SimpleNamespace(causal=False), model, sp, batch)
        self.assertEqual(seen, [(8, 1481), (8, 1345), (2, 900)] * 2)
        self.assertEqual(result["count"], 18)
        self.assertEqual(result["real"]["wer_percent"], 0)
        self.assertEqual([r["id"] for r in result["utterances"]], list(map(str, range(18))))
        self.assertEqual(batch["inputs"].shape, (18, 1481, 80))
        model.train.assert_called_once_with(True)

    def test_observer_runs_after_update_and_stops_before_another_batch(self):
        source = SimpleNamespace(sampler=object(), dataset=object())
        updates = []

        def after_step():
            self.assertEqual(updates[-1], "optimizer completed")
            if len(updates) == 3:
                raise DiagnosticStop()

        iterator = iter(ObservedLoader(source, after_step, fixed_batch={"id": "fixed"}))
        for _ in range(3):
            self.assertEqual(next(iterator), {"id": "fixed"})
            updates.append("optimizer completed")
        with self.assertRaises(DiagnosticStop):
            next(iterator)
        self.assertEqual(len(updates), 3)

    def test_real_loader_order_and_sampler_are_preserved_across_epochs(self):
        class Source:
            sampler, dataset = object(), object()

            def __iter__(self):
                return iter(["one", "two"])

        source, observed = Source(), []
        loader = ObservedLoader(source, lambda: observed.append("finished"))
        self.assertIs(loader.sampler, source.sampler)
        self.assertEqual(list(loader), ["one", "two"])
        self.assertEqual(list(loader), ["one", "two"])
        self.assertEqual(len(observed), 4)

    def test_missing_epochs_are_reported_and_never_replaced_with_last(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            (root / "epoch-2.pt").touch()
            (root / "last.pt").touch()
            available, missing = checkpoint_plan(root, [1, 2, 5])
            self.assertEqual([p.name for p in available], ["epoch-2.pt"])
            self.assertEqual([p.name for p in missing], ["epoch-1.pt", "epoch-5.pt"])

    def test_low_wer_without_audio_dependence_does_not_pass(self):
        self.assertFalse(gate({"wer_percent": 4}, {"wer_percent": 5}, 8, 8, 5))
        self.assertFalse(gate({"wer_percent": 80}, {"wer_percent": 100}, 0, 8, 40))
        self.assertTrue(gate({"wer_percent": 3}, {"wer_percent": 95}, 0, 8, 5))

    def test_short_uses_original_fp32_and_unchanged_augmentation(self):
        args = SimpleNamespace(action="short", seed=2026, base_lr=0.015,
                               data_dir=Path("data"), out_dir=Path("fresh-run"))
        def flags(args):
            values = upstream_arguments(args)
            return dict(zip(values[::2], values[1::2]))
        short = flags(args)
        self.assertEqual(short["--manifest-dir"], str(Path("data/original")))
        self.assertEqual(short["--use-fp16"], "0")
        self.assertEqual(short["--use-bf16"], "0")
        self.assertEqual(short["--enable-spec-aug"], "1")
        self.assertEqual(short["--start-epoch"], "1")
        args.action = "overfit"
        small = flags(args)
        self.assertEqual(small["--enable-spec-aug"], "0")
        self.assertEqual(small["--num-workers"], "0")

    def test_training_adapter_probes_saves_exact_step_and_obeys_both_gates(self):
        class Params(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        class Source:
            sampler, dataset = Mock(), Mock()

            def __iter__(self):
                return iter(range(10))

        for action, expected_step in (("overfit", 2), ("short", 3)):
            with self.subTest(action=action), tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
                out = Path(folder)
                args = SimpleNamespace(action=action, seed=2026, base_lr=.015, data_dir=out,
                                       out_dir=out, limit=8, dev_limit=64, max_steps=3,
                                       eval_every=1, grad_every=1, max_grad_norm=1e10)
                optimizer = SimpleNamespace(step=Mock())
                captured = {}

                def original_epoch(**kw):
                    self.assertEqual(len(kw["valid_dl"]), 1)
                    for batch in kw["train_dl"]:
                        kw["params"].batch_idx_train += 1
                        train.compute_loss(is_training=True)
                        kw["optimizer"].step()

                def run(**kw):
                    self.assertIsInstance(kw["args"].exp_dir, Path)
                    params = train.get_params()
                    params.update(batch_idx_train=0, cur_epoch=1)
                    captured["params"] = params
                    train.train_one_epoch(params=params, model=Mock(), sp=Mock(),
                                          optimizer=optimizer, scheduler=Mock(), scaler=Mock(),
                                          train_dl=Source(), valid_dl=[1, 2, 3])

                def control(torch, decode, params, model, sp, batch):
                    wer = 90 if params.batch_idx_train < 2 else 3
                    return {"real": {"wer_percent": wer}, "zero": {"wer_percent": 100},
                            "same_as_real": 0, "count": 8, "utterances": []}

                saved = []

                def save(**kw):
                    saved.append((kw["filename"].name, kw["params"].batch_idx_train))
                    kw["filename"].write_text("checkpoint")

                fake_parser = Mock()
                fake_parser.parse_args.return_value = SimpleNamespace(exp_dir=str(out), manifest_dir=out)
                train = SimpleNamespace(get_params=lambda: Params(), train_one_epoch=original_epoch,
                                        compute_loss=lambda **kw: (1.0, {}), run=run,
                                        get_parser=lambda: fake_parser,
                                        LibriSpeechAsrDataModule=SimpleNamespace(add_arguments=Mock()),
                                        save_checkpoint_impl=save)
                runtime = (SimpleNamespace(isfinite=lambda x: True), train, Mock(), Mock())
                modules = {"lhotse": Mock(), "lhotse.utils": SimpleNamespace(fix_random_seed=Mock())}
                with patch.dict(sys.modules, modules), patch.object(audit, "prepare_probe_batch", return_value=({}, None, None)), \
                        patch.object(audit, "controls", side_effect=control), patch.object(audit, "gradient_stats", return_value={
                            "finite": True, "norm64": 10, "fp32_square_overflows": 0}):
                    result = audit.bounded_train(args, runtime)
                self.assertEqual(result["status"], "passed")
                self.assertEqual(result["step"], expected_step)
                self.assertEqual(optimizer.step.call_count, expected_step)
                self.assertIn(("best-probe-wer.pt.tmp", 2), saved)
                self.assertTrue((out / "last.pt").is_file())
                self.assertIs(train.train_one_epoch, original_epoch)
                self.assertEqual(json.loads((out / "official_arguments.json").read_text())["exp_dir"], str(out))


if __name__ == "__main__":
    unittest.main()
