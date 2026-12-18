"""Read completed Table III ASR results; finish missing SECA-only/combined WER."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from prepare_f3va_asr import digest_file


CONDITIONS = ("f3va_seca", "seca")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_runs(root, condition):
    expected = (root / "datasets" / ("asr100-" + condition.replace("_", "-"))).resolve()
    rows = []
    for path in sorted((root / "runs").glob("asr100-*/*/diagnostic.json")):
        config = read_json(path)
        if Path(config.get("data_dir", ".")).resolve() != expected:
            continue
        if (config.get("action") not in ("train", "continue")
                or config.get("variant", "original") != "original"
                or config.get("base_lr") != 0.015 or config.get("seed") != 2026
                or config.get("num_epochs") != 30):
            print(f"Ignoring different training configuration: {path}", flush=True)
            continue
        result_path = path.parent / "result.json"
        result = read_json(result_path) if result_path.exists() else {"status": "interrupted", "step": 0}
        rows.append({"directory": path.parent, "result": result, "config": config,
                     "mtime": path.stat().st_mtime_ns})
    return rows


def select_training(rows):
    complete = [r for r in rows if r["result"].get("status") == "complete"]
    selected = max(complete or rows, key=lambda r: (r["result"].get("step", 0), r["mtime"]), default=None)
    if selected and selected["result"].get("status") == "complete":
        if not (selected["directory"] / "best-valid-exact.pt").is_file():
            raise ValueError(f"Completed run missing exact best checkpoint: {selected['directory']}")
    return selected


def resume_checkpoint(row):
    status = row["result"].get("status")
    if status in ("failed", "needs_review", "budget_exhausted"):
        raise ValueError(f"Previous run needs diagnosis before more training: {row['directory']}: {row['result'].get('reason', status)}")
    last = row["directory"] / "last.pt"
    if last.is_file():
        return last
    checkpoints = list(row["directory"].glob("checkpoint-*.pt"))
    checkpoints = [p for p in checkpoints if p.stem.removeprefix("checkpoint-").isdigit()]
    if not checkpoints:
        raise ValueError(f"Existing incomplete run has no resumable checkpoint: {row['directory']}")
    return max(checkpoints, key=lambda p: int(p.stem.split("-")[-1]))


def cached_wer(root, condition, checkpoint):
    expected_sha = None
    for path in sorted((root / "runs").glob("asr100-*/wer/wer.json")):
        report = read_json(path)
        config = report.get("config", {})
        if (config.get("condition") != condition
                or Path(config.get("checkpoint", ".")).resolve() != checkpoint.resolve()):
            continue
        if expected_sha is None:
            expected_sha = digest_file(checkpoint)
        if config.get("sha256") != expected_sha:
            continue
        values = report.get("wer_percent", {})
        if set(values) == {"test-clean", "test-other"} and all(
                isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values.values()):
            return path
    return None


def show(root):
    print("=== Existing full-test downstream ASR summaries ===", flush=True)
    for pattern in ("asr100-original-eval.*", "asr100-anonymized-eval.*"):
        for directory in sorted((root / "runs").glob(pattern)):
            for path in sorted(directory.rglob("wer-summary-*.txt")):
                print(f"\n{path}\n{path.read_text(encoding='utf-8').strip()}", flush=True)
    for path in sorted((root / "runs").glob("asr100-*/wer/wer.json")):
        print(f"\n{path}\n{json.dumps(read_json(path), indent=2)}", flush=True)
    print("\n=== SECA training inventory (matched by data_dir/config, not folder name) ===", flush=True)
    for condition in CONDITIONS:
        rows = training_runs(root, condition)
        if not rows:
            print(f"{condition}: no matching 30-epoch LR=.015 training run", flush=True)
        for row in rows:
            r = row["result"]
            print(f"{condition}: {row['directory']} status={r.get('status')} step={r.get('step')} reason={r.get('reason')}", flush=True)
    for directory in sorted((root / "runs").glob("asr100-*")):
        for relative in ("aeer/a-eer.json", "c-eer.json"):
            path = directory / relative
            if path.is_file():
                print(f"\n{path}\n{json.dumps(read_json(path)['summary'], indent=2)}", flush=True)
    print("\n=== TTS state (read only; no GPU1 training is launched) ===", flush=True)
    for variant in ("original", "anonymized"):
        directory = root / "runs/tts100-f5-small" / variant
        status = directory / "status.json"
        print(f"{variant}: {status}\n{status.read_text(encoding='utf-8') if status.exists() else 'No saved status'}", flush=True)


def require_idle_asr():
    # Do not start another GPU2 job while an upstream/audit ASR trainer is live.
    output = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
    active = [line.split(maxsplit=1)[0] for line in output.splitlines()
              if "audit_f3va_asr_training.py" in line or "zipformer/train.py" in line]
    if active:
        raise RuntimeError(f"ASR trainer already running (PIDs {', '.join(active)}); keep that job and rerun this command after it finishes")


def finish_condition(root, condition, repo, asr_python):
    selected = select_training(training_runs(root, condition))
    if not selected or selected["result"].get("status") != "complete":
        require_idle_asr()
        environment = os.environ.copy()
        environment.setdefault("CUDA_VISIBLE_DEVICES", "2")
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment["PYTHONUNBUFFERED"] = "1"
        cuda_dirs = subprocess.check_output([asr_python, str(repo / "f3va_asr_runtime.py")], text=True).strip()
        environment["LD_LIBRARY_PATH"] = cuda_dirs + (":" + environment["LD_LIBRARY_PATH"] if environment.get("LD_LIBRARY_PATH") else "")
        data = root / "datasets" / ("asr100-" + condition.replace("_", "-"))
        if not selected and not (data / "ready.json").is_file():
            subprocess.run(["bash", str(repo / "scripts/run_seca_asr.sh"), "prepare-" + condition.replace("_", "-")],
                           cwd=repo, env=environment, check=True)
        checkpoint = resume_checkpoint(selected) if selected else None
        parent = Path(tempfile.mkdtemp(prefix="asr100-" + condition.replace("_", "-") + ".", dir=root / "runs"))
        output = parent / "train"
        command = [asr_python, "-u", str(repo / "audit_f3va_asr_training.py"),
                   "continue" if checkpoint else "train", "--variant", "original",
                   "--icefall", str(root / "tools/icefall"), "--data-dir", str(data),
                   "--out-dir", str(output), "--base-lr", "0.015", "--num-epochs", "30", "--seed", "2026"]
        if checkpoint:
            command += ["--resume", str(checkpoint)]
        print(f"{condition}: {'resume ' + str(checkpoint) if checkpoint else 'fresh training'} -> {output}", flush=True)
        subprocess.run(command, cwd=repo, env=environment, check=True)
        selected = select_training(training_runs(root, condition))
        if not selected or selected["result"].get("status") != "complete":
            raise ValueError(f"{condition}: training did not complete; check the retained result.json")
    checkpoint = selected["directory"] / "best-valid-exact.pt"
    cached = cached_wer(root, condition, checkpoint)
    if cached:
        print(f"Reuse completed WER: {cached}\n{json.dumps(read_json(cached), indent=2)}", flush=True)
        return cached
    require_idle_asr()
    out = Path(tempfile.mkdtemp(prefix="asr100-" + condition.replace("_", "-") + "-eval.", dir=root / "runs"))
    environment = dict(os.environ, ROOT=str(root), ASR_PY=asr_python, ASR_TRAIN_DIR=str(selected["directory"]),
                       SECA_ASR_EVAL_OUT=str(out), SECA_EVAL_CONDITION=condition)
    environment.setdefault("CUDA_VISIBLE_DEVICES", "2")
    subprocess.run(["bash", str(repo / "scripts/run_seca_asr_eval.sh"), "wer"], cwd=repo, env=environment, check=True)
    path = out / "wer/wer.json"
    print(f"Completed WER: {path}\n{json.dumps(read_json(path), indent=2)}", flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("show", "run"))
    p.add_argument("--root", type=Path, default=Path(os.environ.get("ROOT", "/data/liaolinghan/audio_anonymization")))
    p.add_argument("--asr-python", default=os.environ.get("ASR_PY", "/data/liaolinghan/envs/f3va-asr/bin/python"))
    args = p.parse_args()
    root, repo = args.root.resolve(), Path(__file__).resolve().parent
    show(root)
    if args.action == "run":
        from prepare_f3va_tts import exclusive
        with exclusive(root / "runs/.complete-table3-asr.lock"):
            for condition in CONDITIONS:
                finish_condition(root, condition, repo, args.asr_python)


if __name__ == "__main__":
    main()
