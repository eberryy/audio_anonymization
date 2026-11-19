"""CPU checks for donor selection and WER-control pairing; no model downloads."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate_f3va_real_speaker as control
from evaluate_f3va_wer import paired_inputs


class RealSpeakerControlTests(unittest.TestCase):
    def setUp(self):
        workspace = Path(__file__).resolve().parent
        self.temporary = tempfile.TemporaryDirectory(dir=workspace)
        self.root = Path(self.temporary.name).resolve()
        assert self.root.is_relative_to(workspace)
        self.addCleanup(self.temporary.cleanup)
        self.pool = self.root / "pool"
        self.pool.mkdir()
        for uid in ("1-10-0001", "1-10-0002", "2-20-0001", "3-30-0001"):
            (self.pool / f"{uid}.npz").touch()

    def test_donors_exclude_source_and_do_not_depend_on_subset_order(self):
        ids = ["1-90-0001", "2-90-0002", "9-90-0003"]
        choices = control.choose_real_speakers(self.pool, ids, 2026)
        self.assertEqual(choices, control.choose_real_speakers(self.pool, ids[::-1], 2026))
        for uid, path in choices.items():
            self.assertNotEqual(control.speaker_id(uid), control.speaker_id(path.stem))
            self.assertTrue(path.is_file())
        single = self.root / "single"
        single.mkdir()
        (single / "1-10-0001.npz").touch()
        with self.assertRaisesRegex(ValueError, "No different donor"):
            control.choose_real_speakers(single, ids[:1], 2026)

    def test_wer_pairing_retains_legacy_variants_and_names_real_control(self):
        uid = "1-90-0001"
        audio = self.root / "LibriSpeech/test-clean"
        chapter = audio / "1/90"
        chapter.mkdir(parents=True)
        (chapter / f"{uid}.flac").touch()
        (chapter / "1-90.trans.txt").write_text(f"{uid} HELLO WORLD\n", encoding="utf-8")
        renders = self.root / "paired"
        renders.mkdir()
        base = {"original", "oracle_mel", "original_speaker"}
        for name in ("oracle_mel", "original_speaker", "anonymized", "real_speaker"):
            (renders / name).mkdir()
            (renders / name / f"{uid}.wav").touch()
        for metadata, extra in (({}, set()), ({"speaker": "old.pt"}, {"anonymized"}),
                                ({"real_speaker_features": str(self.pool)}, {"real_speaker"})):
            (renders / "render.json").write_text(json.dumps({"utterance_ids": [uid], **metadata}))
            self.assertEqual(set(paired_inputs(renders, audio)[0][2]), base | extra)

    def test_runner_reuses_acoustic_parameters_without_anonymizer(self):
        uid = "1-90-0001"
        reference = self.root / "runs/dit/reference"
        reference.mkdir(parents=True)
        features = self.root / "features"
        features.mkdir()
        (features / f"{uid}.npz").touch()
        checkpoint, whisper = self.root / "best.pt", self.root / "large-v3.pt"
        checkpoint.touch()
        whisper.touch()
        audio = self.root / "LibriSpeech/test-clean"
        audio.mkdir(parents=True)
        config = dict(features=str(features), dit=str(checkpoint), speaker="speaker.pt", steps=16,
                      weight=-0.5, seed=2026, limit=None, device="cuda", precision="fp32",
                      vocos_model="vocos", vocos_revision="fixed", utterance_ids=[uid])
        score = dict(edits=0, reference_words=2, wer_percent=0.0)
        asr = dict(model=str(whisper), package_version="fixed", language="en", temperature=0.0,
                   fp16=True, normalizer="whisper.EnglishTextNormalizer")
        report = dict(corpus="librispeech", asr=asr,
                      summary={key: score for key in ("original", "original_speaker", "anonymized")},
                      utterances=[dict(utterance_id=uid, scores={"original": {
                          "audio": str(audio / "1/90" / f"{uid}.flac")}})])
        (reference / "render.json").write_text(json.dumps(config))
        (reference / "wer.json").write_text(json.dumps(report))
        output = self.root / "output"

        def fake_run(command, check):
            self.assertTrue(check)
            if command[2].endswith("render_f3va.py"):
                output.mkdir()
            else:
                result = {**report, "summary": {key: score for key in
                          ("original", "original_speaker", "real_speaker")}}
                (output / "wer.json").write_text(json.dumps(result))

        args = argparse.Namespace(reference_renders=reference, real_speaker_features=self.pool,
                                  out_dir=output, whisper_model=None, whisper_cache=None)
        with patch.object(control.subprocess, "run", side_effect=fake_run) as run:
            control.run_control(args)
        self.assertEqual(run.call_count, 2)
        command = run.call_args_list[0].args[0]
        self.assertNotIn("--speaker", command)
        for key in ("features", "dit", "steps", "seed", "precision", "vocos_model", "vocos_revision"):
            self.assertEqual(command[command.index("--" + key.replace("_", "-")) + 1], str(config[key]))
        self.assertEqual(command[command.index("--real-speaker-features") + 1], str(self.pool))


if __name__ == "__main__":
    unittest.main()
