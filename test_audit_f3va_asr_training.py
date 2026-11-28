import tempfile
import ast
import copy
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

    def test_fresh_anonymous_training_changes_only_training_manifest(self):
        args = SimpleNamespace(action="train", seed=2026, base_lr=.015,
                               data_dir=Path("data"), out_dir=Path("fresh-run"),
                               num_epochs=30, variant="original")
        def flags():
            values = audit.upstream_arguments(args)
            return dict(zip(values[::2], values[1::2]))
        original = flags()
        args.variant = "anonymized"
        anonymous = flags()
        self.assertEqual(anonymous["--manifest-dir"], str(Path("data/anonymized")))
        self.assertEqual({k: v for k, v in original.items() if k != "--manifest-dir"},
                         {k: v for k, v in anonymous.items() if k != "--manifest-dir"})
        self.assertEqual(anonymous["--start-batch"], "0")
        self.assertEqual(anonymous["--start-epoch"], "1")
        self.assertEqual(anonymous["--num-epochs"], "30")
        self.assertEqual(anonymous["--enable-spec-aug"], "1")

    def test_resume_preserves_official_state_and_rejects_incompatible_runs(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            data, previous, out = root / "data", root / "previous", root / "out"
            for path in (data / "lang_bpe_500", previous, out):
                path.mkdir(parents=True)
            (data / "lang_bpe_500/bpe.model").write_bytes(b"same tokenizer")
            (data / "data.json").write_text("{}")
            args = SimpleNamespace(action="continue", data_dir=data, out_dir=out, base_lr=.015,
                                   seed=2026, num_epochs=30, resume=previous / "checkpoint-12000.pt")
            args.resume.write_bytes(b"original checkpoint data")
            config = {"action": "short", "base_lr": .015, "seed": 2026,
                      "bpe_sha256": audit.digest_file(data / "lang_bpe_500/bpe.model")}
            runtime = {"data_config_sha256": audit.digest_file(data / "data.json"),
                       "packages": {"torch": "same build"}}
            (previous / "diagnostic.json").write_text(json.dumps(config))
            for path in (previous / "runtime.json", out / "runtime.json"):
                path.write_text(json.dumps(runtime))
            checkpoint = {"batch_idx_train": 12000, "cur_epoch": 3,
                          "optimizer": {"state": {1: {"step": 12000}}},
                          "scheduler": {"batch": 12000, "epoch": 2},
                          "sampler": {"progress": 400}, "model_avg": {"weights": "saved"},
                          "grad_scaler": {}, "base_lr": .015, "world_size": 1,
                          "use_fp16": False, "use_bf16": False, "max_duration": 200,
                          "full_libri": False, "enable_spec_aug": True, "enable_musan": False,
                          "manifest_dir": data / "original"}
            self.assertEqual(audit.validate_resume(checkpoint, config, runtime, args), (12000, 3))
            for field, bad_value in (("optimizer", None), ("model_avg", None), ("use_fp16", True),
                                     ("scheduler", {"batch": 11999}), ("cur_epoch", 31)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    audit.validate_resume(checkpoint | {field: bad_value}, config, runtime, args)
            with self.assertRaises(ValueError):
                audit.validate_resume(checkpoint, config | {"action": "overfit"}, runtime, args)
            with self.assertRaises(ValueError):
                audit.validate_resume(checkpoint, config | {"variant": "anonymized"}, runtime, args)
            args.variant = "anonymized"
            anonymous_checkpoint = checkpoint | {"manifest_dir": data / "anonymized"}
            self.assertEqual(audit.validate_resume(anonymous_checkpoint, config | {
                "action": "train", "variant": "anonymized"}, runtime, args), (12000, 3))
            args.variant = "original"
            with self.assertRaises(ValueError):
                audit.validate_resume(checkpoint, config | {"bpe_sha256": "wrong"}, runtime, args)
            with self.assertRaises(ValueError):
                audit.validate_resume(checkpoint, config, runtime | {"packages": {"torch": "changed"}}, args)
            saved = copy.deepcopy(checkpoint)
            torch = SimpleNamespace(load=Mock(return_value=checkpoint))
            with patch.object(audit, "emit"):
                audit.stage_resume(args, torch)
            self.assertEqual(checkpoint, saved)
            self.assertEqual(args.resume_step, 12000)
            self.assertEqual((out / "checkpoint-12000.pt").read_bytes(), args.resume.read_bytes())
            flags = audit.upstream_arguments(args)
            pairs = dict(zip(flags[::2], flags[1::2]))
            self.assertEqual(pairs["--start-batch"], "12000")
            self.assertEqual(pairs["--num-epochs"], "30")
            self.assertIn("sampler", json.loads((out / "resume.json").read_text())["restored"])

    def test_training_adapter_probes_saves_exact_step_and_obeys_both_gates(self):
        class Params(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        class Source:
            sampler, dataset = Mock(), Mock()

            def __iter__(self):
                return iter(range(10))

        cases = (("overfit", 2, False), ("short", 3, False), ("continue", 22, False),
                 ("train", 10, False), ("train", 12000, True))
        for action, expected_step, stalled in cases:
            with self.subTest(action=action, stalled=stalled), tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
                out = Path(folder)
                args = SimpleNamespace(action=action, seed=2026, base_lr=.015, data_dir=out,
                                       out_dir=out, limit=8, dev_limit=64,
                                       variant="anonymized" if action == "train" else "original",
                                       max_steps=None if action in ("continue", "train") else 3,
                                       resume_step=12 if action == "continue" else 0,
                                       eval_every=1, grad_every=1, max_grad_norm=1e10)
                optimizer = SimpleNamespace(step=Mock())
                captured = {}

                def original_epoch(**kw):
                    self.assertEqual(len(kw["valid_dl"]), 3 if action in ("continue", "train") else 1)
                    for batch in kw["train_dl"]:
                        kw["params"].batch_idx_train += 1
                        train.compute_loss(is_training=True)
                        kw["optimizer"].step()
                        if action in ("continue", "train") and batch == 0:
                            train.compute_validation_loss(kw["params"], kw["model"], kw["sp"], kw["valid_dl"])

                def original_validation(params, model, sp, valid_dl, world_size):
                    self.assertEqual(params.best_valid_loss, float("inf"))
                    params.best_valid_loss, params.best_valid_epoch = .2, params.cur_epoch
                    return {"loss": 2.0, "frames": 10}

                def run(**kw):
                    self.assertIsInstance(kw["args"].exp_dir, Path)
                    params = train.get_params()
                    params.update(batch_idx_train=11999 if stalled else args.resume_step,
                                  cur_epoch=3 if action == "continue" else 1,
                                  best_valid_loss=float("inf") if action == "train" else .1, best_valid_epoch=2)
                    captured["params"] = params
                    train.train_one_epoch(params=params, model=Mock(), sp=Mock(),
                                          optimizer=optimizer, scheduler=Mock(), scaler=Mock(),
                                          train_dl=Source(), valid_dl=[1, 2, 3])

                def control(torch, decode, params, model, sp, batch):
                    wer = 95 if stalled else (90 if params.batch_idx_train < 2 else 3)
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
                                        compute_validation_loss=original_validation,
                                        scan_pessimistic_batches_for_oom=Mock(),
                                        set_batch_count=Mock(), get_adjusted_batch_count=lambda params: params.batch_idx_train / 3,
                                        LibriSpeechAsrDataModule=SimpleNamespace(add_arguments=Mock()),
                                        save_checkpoint_impl=save)
                runtime = (SimpleNamespace(isfinite=lambda x: True), train, Mock(), Mock())
                modules = {"lhotse": Mock(), "lhotse.utils": SimpleNamespace(fix_random_seed=Mock())}
                with patch.dict(sys.modules, modules), patch.object(audit, "emit"), \
                        patch.object(audit, "prepare_probe_batch", return_value=({}, None, None)) as prepare, \
                        patch.object(audit, "controls", side_effect=control), patch.object(audit, "gradient_stats", return_value={
                            "finite": True, "norm64": 10, "fp32_square_overflows": 0}):
                    result = audit.bounded_train(args, runtime)
                expected_status = "needs_review" if stalled else ("complete" if action in ("continue", "train") else "passed")
                self.assertEqual(result["status"], expected_status)
                self.assertEqual(prepare.call_args_list[0].args[2], args.variant)
                self.assertEqual(prepare.call_args_list[1].args[2], "original")
                self.assertEqual(result["variant"], args.variant)
                self.assertEqual(result["step"], expected_step)
                self.assertEqual(optimizer.step.call_count, 1 if stalled else expected_step - args.resume_step)
                if action == "continue":
                    self.assertIn(("best-valid-exact.pt.tmp", 13), saved)
                    self.assertIs(train.compute_validation_loss, original_validation)
                    train.set_batch_count.assert_called_once()
                elif action == "train":
                    self.assertIn(("best-valid-exact.pt.tmp", 12000 if stalled else 1), saved)
                    self.assertIs(train.compute_validation_loss, original_validation)
                    train.set_batch_count.assert_not_called()
                else:
                    self.assertIn(("best-probe-wer.pt.tmp", 2), saved)
                self.assertTrue((out / "last.pt").is_file())
                self.assertIs(train.train_one_epoch, original_epoch)
                self.assertEqual(json.loads((out / "official_arguments.json").read_text())["exp_dir"], str(out))


if __name__ == "__main__":
    unittest.main()

