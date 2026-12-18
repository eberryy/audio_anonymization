import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import evaluate_seca_asr as evaluation
from evaluate_seca_ceer import inputs
from prepare_f3va_asr import atomic_json, digest_file, digest_json, file_identity
from prepare_seca_asr import write_jsonl


def corpus():
    return [{"id": f"{speaker}-1-{i:04d}", "speaker": str(speaker), "seconds": 10,
             "text": f"speaker {speaker} sentence {i}", "edited_text": f"edited {speaker} sentence {i}",
             "pii": i < 6, "edited": 0 < i < 6}
            for speaker in range(10, 16) for i in range(12)]


class SECAEvaluationTests(unittest.TestCase):
    def test_decode_keeps_exact_weights_and_original_full_tests(self):
        command = evaluation.decode_arguments(Path("recipe"), Path("new-evaluation"), Path("paired-data"), Path("bpe"))
        arguments = command[2:]
        options = {arguments[i]: str(arguments[i+1]) for i in range(0, len(arguments), 2)}
        self.assertEqual(options["--avg"], "1")
        self.assertEqual(options["--use-averaged-model"], "0")
        self.assertEqual(options["--decoding-method"], "modified_beam_search")
        self.assertEqual(options["--beam-size"], "4")
        self.assertEqual(Path(options["--manifest-dir"]), Path("paired-data/original"))

    def test_content_protocol_has_disjoint_splits_and_pii_only_trials(self):
        rows = corpus()
        genders = {str(i): "M" if i < 13 else "F" for i in range(10, 16)}
        protocol = evaluation.content_protocol(rows, genders, 2026)
        train, dev = set(protocol["train_ids"]), set(protocol["dev_ids"])
        enroll = {uid for ids in protocol["enrollment"].values() for uid in ids}
        probes = {uid for ids in protocol["probes"].values() for uid in ids}
        groups = [train, dev, enroll, probes]
        for i in range(4):
            for j in range(i):
                self.assertFalse(groups[i] & groups[j])
        pii = {r["id"] for r in rows if r["pii"]}
        self.assertEqual(enroll | probes, pii)
        self.assertEqual(len(probes), 12)
        self.assertEqual(len(protocol["trials"]), 24)
        self.assertEqual(protocol, evaluation.content_protocol(list(reversed(rows)), genders, 2026))
        by_id = {r["id"]: r for r in rows}
        for speaker in protocol["enrollment"]:
            trials = [t for t in protocol["trials"] if t["enroll_speaker"] == speaker]
            targets = [t for t in trials if t["label"] == "target"]
            negatives = [t for t in trials if t["label"] == "nontarget"]
            self.assertEqual(len(targets), 2)
            self.assertTrue(all(by_id[t["probe_id"]]["speaker"] == speaker for t in targets))
            self.assertTrue(all(by_id[t["probe_id"]]["speaker"] != speaker for t in negatives))
            self.assertEqual({genders[by_id[t["probe_id"]]["speaker"]] for t in negatives}, {"M", "F"})

    def test_normalized_exact_text_overlap_is_excluded_from_classifier_fitting(self):
        rows = corpus()
        rows[-1]["text"] = rows[0]["text"].upper() + "   "
        genders = {str(i): "M" if i < 13 else "F" for i in range(10, 16)}
        protocol = evaluation.content_protocol(rows, genders, 2026)
        self.assertNotIn(rows[-1]["id"], protocol["train_ids"] + protocol["dev_ids"])

    def test_weak_or_unbalanced_content_protocol_fails(self):
        rows = corpus()
        with self.assertRaises(ValueError):
            evaluation.content_protocol(rows, {str(i): "M" for i in range(10, 16)}, 2026)
        with self.assertRaises(ValueError):
            evaluation.content_protocol(rows, {}, 2026)
        for row in rows:
            row["pii"] = True
        with self.assertRaises(ValueError):
            evaluation.content_protocol(rows, {str(i): "M" if i < 13 else "F" for i in range(10, 16)}, 2026)

    def test_shared_trials_score_all_conditions_without_flipping_eer(self):
        rows = corpus()
        genders = {str(i): "M" if i < 13 else "F" for i in range(10, 16)}
        protocol = evaluation.content_protocol(rows, genders, 2026)
        basis = {str(s): [float(i == s - 10) for i in range(6)] for s in range(10, 16)}
        by_id = {r["id"]: r for r in rows}
        vectors = {}
        for ids in protocol["probes"].values():
            for uid in ids:
                real = basis[by_id[uid]["speaker"]]
                vectors[uid] = {"original": real, "f3va": [-x for x in real],
                                "seca": real, "f3va_seca": [-x for x in real]}
        summary, scored = evaluation.verification_scores(protocol, basis, vectors)
        self.assertEqual(summary["original"]["eer_percent"], 0)
        self.assertEqual(summary["f3va"]["eer_percent"], 100)
        self.assertEqual(summary["seca"]["eer_percent"], 0)
        self.assertTrue(all(set(r["scores"]) == set(evaluation.CONDITIONS) for r in scored))
        self.assertEqual([{k: r[k] for k in t} for r, t in zip(scored, protocol["trials"])], protocol["trials"])

    def test_content_input_rejects_tampered_records_or_overlapping_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            content = output / "content"
            rows = corpus()
            protocol = evaluation.content_protocol(rows, {str(i): "M" if i < 13 else "F" for i in range(10, 16)}, 2026)
            records = {r["id"]: r for r in rows}
            atomic_json(content / "protocol.json", protocol)
            atomic_json(content / "records.json", records)
            atomic_json(content / "config.json", {"protocol": digest_json(protocol), "records": digest_json(records)})
            self.assertEqual(inputs(SimpleNamespace(out_dir=output))[1], protocol)
            records[rows[0]["id"]]["text"] = "changed"
            atomic_json(content / "records.json", records)
            with self.assertRaises(ValueError):
                inputs(SimpleNamespace(out_dir=output))
            protocol["dev_ids"].append(protocol["train_ids"][0])
            atomic_json(content / "protocol.json", protocol)
            atomic_json(content / "config.json", {"protocol": digest_json(protocol), "records": digest_json(records)})
            with self.assertRaises(ValueError):
                inputs(SimpleNamespace(out_dir=output))

    def test_bundle_validates_completed_renders_actual_audio_and_changed_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "work"
            work.mkdir()
            audio = root / "original.wav"
            audio.write_bytes(b"fake-audio-header-validation-belongs-to-acoustic-stage")
            rows = [{"id": "10-1-0000", "speaker": "10", "text": "A NAME", "audio": file_identity(audio),
                     "f3_audio": file_identity(audio)}]
            targets = {rows[0]["id"]: {"text": "A PERSON", "target_text": "A Person"}}
            plan = {"id": rows[0]["id"], "edits": [{"original": "NAME"}], "detected_entities": [{"label": "PER"}]}
            write_jsonl(work / "plans.jsonl", [plan])
            config, labels = {"source": "checked"}, {"labels": "checked"}
            for variant in ("seca", "f3va_seca"):
                directory = work / variant
                directory.mkdir()
                render = {"input": digest_json(config), "labels": labels, "variant": variant}
                row = {"id": rows[0]["id"], "speaker": "10", **targets[rows[0]["id"]],
                       "audio": str(audio), "audio_identity": file_identity(audio), "status": "edited"}
                atomic_json(directory / "render.json", render)
                write_jsonl(directory / "manifest.jsonl", [row])
                atomic_json(directory / "complete.json", {"count": 1, "config": digest_json(render),
                                                          "manifest": digest_file(directory / "manifest.jsonl")})
            with patch.object(evaluation, "load_selection", side_effect=lambda _: (config, copy.deepcopy(rows))), \
                 patch.object(evaluation, "get_targets", return_value=(labels, targets)):
                actual, _ = evaluation.load_bundle(root, work)
                self.assertEqual(set(actual[0]["paths"]), set(evaluation.CONDITIONS))
                self.assertTrue(actual[0]["pii"])
                audio.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    evaluation.load_bundle(root, work)


if __name__ == "__main__":
    unittest.main()

